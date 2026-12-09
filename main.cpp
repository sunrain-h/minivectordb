#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <variant>

#include "distance.hpp"
#include "log.hpp"
#include "protocol.hpp"
#include "quantized_cache.hpp"
#include "tiled_scan.hpp"
#include "ball_index.hpp"
#include "disk_distance.hpp"
#include "disk_gate.hpp"

#ifndef MVDB_BALL_FILTER_FLOAT_MAX
#define MVDB_BALL_FILTER_FLOAT_MAX 0
#endif
#include "row_index.hpp"
#include "sql.hpp"

#ifndef MVDB_ROUTE_INDEX_MAX
#define MVDB_ROUTE_INDEX_MAX 65536
#endif

#ifndef MVDB_ANN_QUANT_CUTOFF
#define MVDB_ANN_QUANT_CUTOFF 1000
#endif

static_assert(MVDB_ANN_QUANT_CUTOFF > 0 && MVDB_ANN_QUANT_CUTOFF <= 1000);

#ifndef MVDB_REUSE_INSERT_VECTOR
#define MVDB_REUSE_INSERT_VECTOR 1
#endif

#ifndef MVDB_QUANT_LIMIT_RATIO
#define MVDB_QUANT_LIMIT_RATIO 16
#endif

#ifndef MVDB_WAL_ALIGNMENT
#define MVDB_WAL_ALIGNMENT 0
#endif

namespace {

template <class T>
T load(const char* data) {
    T value;
    std::memcpy(&value, data, sizeof value);
    return value;
}

template <class T>
void put(std::string& out, T value) {
    out.append(reinterpret_cast<const char*>(&value), sizeof value);
}

void put_string(std::string& out, View value) {
    require(value.size() <= UINT32_MAX, "VALUE_TOO_LARGE");
    put(out, static_cast<uint32_t>(value.size()));
    out.append(value);
}

struct Reader {
    const char* data;
    const char* end;

    template <class T> T get() {
        if (end - data < static_cast<ptrdiff_t>(sizeof(T))) throw std::runtime_error("bad log record");
        const T value = load<T>(data);
        data += sizeof(T);
        return value;
    }

    View string() {
        const auto size = get<uint32_t>();
        if (size > end - data) throw std::runtime_error("bad log string");
        const View value(data, size);
        data += size;
        return value;
    }
};

enum class Kind : uint8_t { integer, text, vector };
struct Column {
    std::string name;
    Kind kind;
    uint32_t length;
};

struct Table {
    std::vector<Column> columns;
    int pk = -1;
    int vec = -1;
    RowIndex rows;
    std::set<std::string> indexes;

    int column(View name) const {
        for (size_t i = 0; i < columns.size(); ++i)
            if (columns[i].name == name) return static_cast<int>(i);
        throw SqlError("UNKNOWN_COLUMN");
    }

    size_t vector_size() const { return vec < 0 ? 0 : columns[vec].length; }
};

using Value = std::variant<int64_t, std::string, std::vector<float>>;
using Key = std::variant<int64_t, View, double>;
using StoredRow = compact_vector::Row;

Value literal(Sql& sql, const Column& column) {
    switch (column.kind) {
        case Kind::integer:
            return sql.integer<int64_t>();
        case Kind::text: {
            auto value = sql.string();
            require(unicode_length(value) <= column.length, "VARCHAR_TOO_LONG");
            return value;
        }
        case Kind::vector: {
            auto value = sql.vector_literal(column.length);
            require(value.size() == column.length, "VECTOR_DIMENSION");
            return value;
        }
    }
    throw std::logic_error("invalid column kind");
}

Key scalar(StoredRow row, const Table& table, int64_t id, int column) {
    if (column == table.pk) return id;
    const char* field = row.data + compact_vector::stored_size(row, table.vector_size());
    for (int i = 0; i < column; ++i) {
        if (i == table.pk || i == table.vec) continue;
        field += table.columns[i].kind == Kind::integer
            ? sizeof(int64_t) : sizeof(uint32_t) + load<uint32_t>(field);
    }
    if (table.columns[column].kind == Kind::integer) return load<int64_t>(field);
    return View(field + sizeof(uint32_t), load<uint32_t>(field));
}

bool put_vector(std::string& out, const Value& value) {
    return compact_vector::append(out, std::get<std::vector<float>>(value));
}

void put_scalar(std::string& out, const Value& value) {
    if (const auto* number = std::get_if<int64_t>(&value)) put(out, *number);
    else put_string(out, std::get<std::string>(value));
}

struct Condition {
    int column;
    char comparison;
    Value value;
};

std::vector<Condition> conditions(Sql& sql, const Table& table) {
    std::vector<Condition> result;
    if (!sql.keyword("where")) return result;
    do {
        const int column = table.column(sql.name());
        require(column != table.vec, "UNSUPPORTED_COMPARISON");
        char comparison = sql.peek();
        require(comparison == '=' || comparison == '<' || comparison == '>', "SYNTAX_ERROR");
        sql.expect(comparison);
        if (comparison != '=' && sql.take('=')) comparison = comparison == '<' ? 'l' : 'g';
        Value value = table.columns[column].kind == Kind::integer
            ? Value(sql.integer<int64_t>()) : Value(sql.string());
        if (const auto* string = std::get_if<std::string>(&value)) unicode_length(*string);
        result.push_back({column, comparison, std::move(value)});
    } while (sql.keyword("and"));
    return result;
}

bool matches(const std::vector<Condition>& filters, const Table& table, int64_t id, StoredRow row) {
    for (const auto& filter : filters) {
        const auto left = scalar(row, table, id, filter.column);
        const auto right = filter.value.index() == 0
            ? Key(std::get<int64_t>(filter.value)) : Key(View(std::get<std::string>(filter.value)));
        switch (filter.comparison) {
            case '=': if (left != right) return false; break;
            case '<': if (left >= right) return false; break;
            case '>': if (left <= right) return false; break;
            case 'l': if (left > right) return false; break;
            case 'g': if (left < right) return false; break;
        }
    }
    return true;
}

template <class Visitor>
void scan(const Table& table, const char* base, const std::vector<Condition>& filters,
          Visitor visit, bool reverse = false) {
    int64_t low = INT64_MIN;
    int64_t high = INT64_MAX;
    for (const auto& filter : filters) {
        if (filter.column != table.pk) continue;
        const auto id = std::get<int64_t>(filter.value);
        switch (filter.comparison) {
            case '=': low = std::max(low, id); high = std::min(high, id); break;
            case '<': if (id == INT64_MIN) return; high = std::min(high, id - 1); break;
            case '>': if (id == INT64_MAX) return; low = std::max(low, id + 1); break;
            case 'l': high = std::min(high, id); break;
            case 'g': low = std::max(low, id); break;
        }
    }
    if (low > high) return;
    if (low == high) {
        const auto offset = table.rows.lookup(low);
        if (offset) {
            const auto row = compact_vector::from_offset(base, offset);
            if (matches(filters, table, low, row)) visit(low, row);
        }
        return;
    }
    table.rows.each([&](int64_t id, uint64_t offset) {
        const auto row = compact_vector::from_offset(base, offset);
        return !matches(filters, table, id, row) || visit(id, row);
    }, low, high, reverse);
}

const auto distance_kernel = choose_distance_kernel();
const auto fast_distance_kernel = choose_fast_distance_kernel();

double distance_squared(const char* data, const std::vector<float>& target) {
    return distance_kernel(data, target.data(), target.size());
}

int compare_stored_distances(double left, double right, StoredRow a, StoredRow b,
                             const std::vector<float>& target) {
    if (!a.packed && !b.packed)
        return compare_distances(left, right, a.data, b.data, target.data(), target.size());
    const double scale = std::max(left, right);
    const double error = 8 * std::numeric_limits<double>::epsilon() * target.size() * scale;
    if (std::abs(left - right) > error) return (left > right) - (left < right);
    if (scale == 0) return 0;
    compact_vector::Scratch left_scratch, right_scratch;
    const auto* left_data = compact_vector::vector_data(a, target.size(), left_scratch);
    const auto* right_data = compact_vector::vector_data(b, target.size(), right_scratch);
    return compare_exact_distances(left_data, right_data, target.data(), target.size());
}

void json_key(std::string& out, const Key& key) {
    std::visit([&](auto value) {
        using T = decltype(value);
        if constexpr (std::is_same_v<T, View>) json_string(out, value);
        else json_number(out, value);
    }, key);
}

std::string affected(size_t count) { return ",\"affected_rows\":" + std::to_string(count); }

struct Distance {
    std::string column;
    std::vector<float> target;
    bool operator==(const Distance&) const = default;
};
struct Expression {
    std::string name;
    std::string alias;
    std::optional<Distance> distance;
    int column = -1;
};

Expression expression(Sql& sql, bool projection) {
    Expression result;
    if (sql.keyword("l2_distance")) {
        sql.expect('(');
        result.distance = Distance{sql.name(), {}};
        sql.expect(',');
        result.distance->target = sql.vector_literal();
        sql.expect(')');
        result.name = "L2_DISTANCE";
    } else {
        result.name = sql.name();
    }
    if (projection && sql.keyword("as")) result.alias = sql.name(false);
    return result;
}

struct Match {
    int64_t id;
    StoredRow row;
    std::vector<Key> keys;
    double first_distance = 0;
};

struct Ordering {
    Expression expr;
    bool descending;
};

enum class Op : uint8_t { create, index, upsert, erase, upsert_mixed, upsert_tiled, upsert_columns };
enum class Frame : uint8_t { autocommit, pending, commit, aligned_autocommit };

class Database {
public:
    explicit Database(const std::filesystem::path& directory) : log_(directory) { recover(); }

    std::string execute(View statement, SearchMode mode, Reply& reply) {
        Sql sql(statement);
        if (sql.keyword("create")) {
            if (sql.keyword("table")) return create(sql);
            if (sql.keyword("vector")) return create_index(sql);
            throw SqlError("UNSUPPORTED_STATEMENT");
        }
        if (sql.keyword("insert")) return insert(sql);
        if (sql.keyword("select")) return select(sql, mode, reply);
        if (sql.keyword("update")) return modify(sql, false);
        if (sql.keyword("delete")) return modify(sql, true);
        if (sql.keyword("begin")) {
            sql.keyword("transaction");
            sql.finish();
            require(!transaction_, "TRANSACTION_ACTIVE");
            transaction_ = log_.size();
            return {};
        }
        if (sql.keyword("commit")) {
            sql.finish();
            require(transaction_.has_value(), "NO_TRANSACTION");
            if (log_.size() != *transaction_) persist(frame(Frame::commit), true);
            transaction_.reset();
            undo_.clear();
            return {};
        }
        if (sql.keyword("rollback")) {
            sql.finish();
            require(transaction_.has_value(), "NO_TRANSACTION");
            rollback();
            return {};
        }
        throw SqlError("UNSUPPORTED_STATEMENT");
    }

    void finish() {
        rollback();
        log_.trim_reserve();
    }

    void rollback() {
        if (!transaction_) return;
        filter_table_ = nullptr;
        quantized_.invalidate();
        tiled_.invalidate();
        balls_.invalidate();
        for (auto it = undo_.rbegin(); it != undo_.rend(); ++it) {
            if (it->op == Op::create) tables_.erase(it->name);
            else if (it->op == Op::index) it->table->indexes.erase(it->name);
            else if (it->offset) it->table->rows.set(it->id, it->offset);
            else it->table->rows.erase(it->id);
        }
        if (log_.size() != *transaction_) log_.truncate(*transaction_);
        transaction_.reset();
        undo_.clear();
    }

private:
    static constexpr uint64_t frame_cookie = 0xc6e56f442e736e1b;
    struct Undo {
        Op op;
        Table* table = nullptr;
        int64_t id = 0;
        uint64_t offset = 0;
        std::string name;
    };

    static std::string frame(Frame kind) {
        std::string result(sizeof(uint64_t), '\0');
        put(result, kind);
        return result;
    }

    std::string statement(Op op, View table) const {
        auto result = frame(transaction_ ? Frame::pending : Frame::autocommit);
        put(result, op);
        put_string(result, table);
        return result;
    }

    void persist(std::string bytes, bool sync) {
        const size_t payload_end = bytes.size();
        const size_t alignment = log_.frame_alignment() ? log_.frame_alignment() : MVDB_WAL_ALIGNMENT;
        if (alignment && sync && !transaction_ && bytes.size() >= 8192) {
            // Move the next durable batch to a page boundary to avoid
            // rewriting the previous batch's last partial page.
            const uint64_t end = log_.size() + bytes.size() + sizeof(uint16_t) + sizeof(uint64_t);
            const auto padding = static_cast<uint16_t>(-end & (alignment - 1));
            bytes[sizeof(uint64_t)] = static_cast<char>(Frame::aligned_autocommit);
            bytes.append(padding, '\0');
            put(bytes, padding);
        }
        const uint64_t length = bytes.size() - sizeof(uint64_t);
        std::memcpy(bytes.data(), &length, sizeof length);
        put(bytes, length ^ frame_cookie);
        const uint64_t start = log_.size() + sizeof(uint64_t);
        if (sync && !transaction_) {
            log_.append_synced(bytes.data(), bytes.size());
        } else {
            log_.append(bytes.data(), bytes.size());
            if (sync) log_.sync();
        }
        const char* payload = bytes.data() + sizeof(uint64_t);
        if (load<Frame>(payload) != Frame::commit)
            apply({payload + 1, bytes.data() + payload_end}, start + 1, transaction_.has_value());
    }

    uint64_t frame_end(const char* base, uint64_t position) const {
        constexpr size_t overhead = 2 * sizeof(uint64_t);
        if (log_.size() - position < overhead + 1) return 0;
        const uint64_t length = load<uint64_t>(base + position);
        if (length < 1 || length > log_.size() - position - overhead) return 0;
        const uint64_t end = position + sizeof(uint64_t) + length;
        return load<uint64_t>(base + end) == (length ^ frame_cookie) ? end + sizeof(uint64_t) : 0;
    }

    void replay(const char* base, uint64_t position, uint64_t end) {
        const auto payload = position + sizeof(uint64_t) + sizeof(Frame);
        const char* finish = base + end - sizeof(uint64_t);
        if (load<Frame>(base + payload - sizeof(Frame)) == Frame::aligned_autocommit) {
            const size_t length = finish - (base + payload);
            if (length < sizeof(uint16_t)) throw std::runtime_error("invalid aligned frame");
            const auto padding = load<uint16_t>(finish - sizeof(uint16_t));
            if (padding > length - sizeof(uint16_t)) throw std::runtime_error("invalid frame padding");
            finish -= sizeof(uint16_t) + padding;
        }
        apply({base + payload, finish}, payload, false, true);
    }

    void recover() {
        const char* base = log_.bytes();
        uint64_t position = 0;
        uint64_t durable = 0;
        while (const uint64_t end = frame_end(base, position)) {
            const auto kind = load<Frame>(base + position + sizeof(uint64_t));
            if (kind == Frame::autocommit || kind == Frame::aligned_autocommit) {
                if (position != durable) throw std::runtime_error("autocommit inside pending transaction");
                replay(base, position, end);
                durable = end;
            } else if (kind == Frame::commit) {
                if (end - position != 2 * sizeof(uint64_t) + sizeof(Frame))
                    throw std::runtime_error("invalid commit frame");
                while (durable < position) {
                    const auto next = frame_end(base, durable);
                    replay(base, durable, next);
                    durable = next;
                }
                durable = end;
            } else if (kind != Frame::pending) {
                throw std::runtime_error("invalid log frame");
            }
            position = end;
        }
        if (durable != log_.size()) log_.truncate(durable);
    }

    void apply(Reader reader, uint64_t offset, bool undo, bool replaying = false) {
        filter_table_ = nullptr;
        quantized_.invalidate();
        tiled_.invalidate();
        balls_.invalidate();
        const char* origin = reader.data;
        const auto op = reader.get<Op>();
        const std::string name(reader.string());
        if (op == Op::create) {
            Table table;
            table.pk = reader.get<int32_t>();
            table.vec = reader.get<int32_t>();
            while (reader.data < reader.end) {
                const auto kind = reader.get<Kind>();
                const auto length = reader.get<uint32_t>();
                table.columns.push_back({std::string(reader.string()), kind, length});
            }
            tables_.emplace(name, std::move(table));
            if (undo) undo_.push_back({op, nullptr, 0, 0, name});
            return;
        }

        Table& table = tables_.at(name);
        if (op == Op::index) {
            const std::string index(reader.string());
            table.indexes.insert(index);
            if (undo) undo_.push_back({op, &table, 0, 0, index});
            return;
        }
        const char* tile_first = nullptr;
        const char* tile_end = nullptr;
        unsigned tile_mode = packed_tile::invalid_mode;
        const char* column_descriptor = nullptr;
        size_t packed_column_size = 0;
        if (op == Op::upsert_tiled) {
            tile_mode = reader.get<uint8_t>();
            const auto bytes = reader.get<uint32_t>();
            if (!packed_tile::valid_mode(tile_mode) || table.vector_size() != packed_tile::dimension ||
                !bytes || bytes > reader.end-reader.data || bytes % packed_tile::block_bytes(tile_mode))
                throw std::runtime_error("bad tiled frame");
            tile_first = reader.data;
            reader.data += bytes;
            tile_end = reader.data;
        } else if (op == Op::upsert_columns) {
            const size_t dim = table.vector_size();
            const size_t bytes = column_for::descriptor_bytes(dim);
            if (!column_for::supported(dim) || bytes > static_cast<size_t>(reader.end - reader.data))
                throw std::runtime_error("bad column descriptor");
            column_descriptor = reader.data;
            packed_column_size = column_for::reference_size(column_descriptor, dim);
            if (!packed_column_size) throw std::runtime_error("bad column widths");
            reader.data += bytes;
        }
        const char* batch_anchor = nullptr;
        bool first_row = true;
        while (reader.data < reader.end) {
            const auto id = reader.get<int64_t>();
            if (undo) {
                undo_.push_back({op, &table, id, table.rows.lookup(id), {}});
            }
            if (op == Op::erase) {
                table.rows.erase(id);
            } else if (op == Op::upsert || op == Op::upsert_mixed || op == Op::upsert_tiled || op == Op::upsert_columns) {
                const unsigned encoding = op == Op::upsert_tiled || op == Op::upsert_columns ? 1
                    : op == Op::upsert_mixed ? reader.get<uint8_t>() : 0;
                const auto length = reader.get<uint32_t>();
                if (length > reader.end - reader.data || encoding > 1)
                    throw std::runtime_error("bad row length or encoding");
                if (op == Op::upsert_tiled) {
                    if (!packed_tile::valid(reader.data,length,tile_mode,tile_first,tile_end))
                        throw std::runtime_error("bad tile reference");
                } else if (column_descriptor) {
                    if (!column_for::valid(reader.data, length, table.vector_size(), packed_column_size,
                                           column_descriptor, replaying))
                        throw std::runtime_error("bad column vector");
                } else if (encoding && replaying && !compact_vector::valid(reader.data,length,table.vector_size(),batch_anchor)) {
                    throw std::runtime_error("bad packed vector");
                } else if (first_row && replaying && !encoding && length >= table.vector_size() * sizeof(float)) {
                    batch_anchor = reader.data;
                }
                const uint64_t row_offset = offset + (reader.data - origin);
                table.rows.set(id, encoding ? row_offset | compact_vector::tag : row_offset);
                reader.data += length;
            } else throw std::runtime_error("invalid log operation");
            first_row = false;
        }
    }

    Table& find_table(View name) {
        const auto it = tables_.find(name);
        require(it != tables_.end(), "UNKNOWN_TABLE");
        return it->second;
    }

    std::string create(Sql& sql) {
        auto name = sql.name();
        require(!tables_.contains(name), "TABLE_EXISTS");
        sql.expect('(');
        std::vector<Column> columns;
        std::optional<std::string> primary;
        int vec = -1;
        do {
            if (sql.keyword("primary")) {
                sql.expect("key");
                sql.expect('(');
                require(!primary, "MULTIPLE_PRIMARY_KEYS");
                primary = sql.name();
                sql.expect(')');
                continue;
            }
            auto column = sql.name();
            for (const auto& old : columns) require(old.name != column, "DUPLICATE_COLUMN");
            Kind kind = Kind::integer;
            uint32_t length = 0;
            if (!sql.keyword("bigint")) {
                if (sql.keyword("varchar")) kind = Kind::text;
                else {
                    sql.expect("vector");
                    require(vec < 0, "MULTIPLE_VECTOR_COLUMNS");
                    vec = static_cast<int>(columns.size());
                    kind = Kind::vector;
                }
                sql.expect('(');
                length = sql.integer<uint32_t>();
                require(length > 0, "INVALID_COLUMN_LENGTH");
                sql.expect(')');
            }
            if (sql.keyword("primary")) {
                sql.expect("key");
                require(!primary, "MULTIPLE_PRIMARY_KEYS");
                primary = column;
            }
            columns.push_back({std::move(column), kind, length});
        } while (sql.take(','));
        sql.expect(')');
        sql.finish();
        int pk = -1;
        if (primary) {
            for (size_t i = 0; i < columns.size(); ++i)
                if (columns[i].name == *primary && columns[i].kind == Kind::integer) pk = static_cast<int>(i);
        }
        require(pk >= 0, "REQUIRED_BIGINT_PRIMARY_KEY");
        auto bytes = statement(Op::create, name);
        put(bytes, int32_t(pk));
        put(bytes, int32_t(vec));
        for (const auto& column : columns) {
            put(bytes, column.kind);
            put(bytes, column.length);
            put_string(bytes, column.name);
        }
        persist(std::move(bytes), !transaction_);
        return {};
    }

    std::string create_index(Sql& sql) {
        sql.expect("index");
        const auto index = sql.name();
        sql.expect("on");
        const auto name = sql.name();
        const Table& table = find_table(name);
        sql.expect('(');
        require(table.column(sql.name()) == table.vec, "EXPECTED_VECTOR_COLUMN");
        sql.expect(')');
        sql.finish();
        require(!table.indexes.contains(index), "INDEX_EXISTS");
        auto bytes = statement(Op::index, name);
        put_string(bytes, index);
        persist(std::move(bytes), !transaction_);
        return {};
    }

    std::string insert(Sql& sql) {
        sql.expect("into");
        const auto name = sql.name();
        const Table& table = find_table(name);
        std::vector<int> order;
        if (sql.take('(')) {
            do {
                const int column = table.column(sql.name());
                require(std::find(order.begin(), order.end(), column) == order.end(), "DUPLICATE_COLUMN");
                order.push_back(column);
            } while (sql.take(','));
            sql.expect(')');
            require(order.size() == table.columns.size(), "MISSING_COLUMN");
        } else {
            for (size_t i = 0; i < table.columns.size(); ++i) order.push_back(static_cast<int>(i));
        }
        sql.expect("values");
        auto bytes = statement(Op::upsert, name);
        const size_t prefix = bytes.size();
        disk_gate::InsertCodec codec(table.vector_size());
        batch_delta::Basis basis;
        std::string packed;
        std::set<int64_t> ids;
        std::vector<Value> row(order.size());
        do {
            sql.expect('(');
            for (size_t i = 0; i < order.size(); ++i) {
                if (i) sql.expect(',');
                const int column = order[i];
#if MVDB_REUSE_INSERT_VECTOR
                if (auto* vector = std::get_if<std::vector<float>>(&row[column])) {
                    sql.read_vector(*vector, table.vector_size());
                    require(vector->size() == table.vector_size(), "VECTOR_DIMENSION");
                    continue;
                }
#endif
                row[column] = literal(sql, table.columns[column]);
            }
            sql.expect(')');
            const auto id = std::get<int64_t>(row[table.pk]);
            require(!table.rows.lookup(id) && ids.insert(id).second, "DUPLICATE_KEY");
            const auto* vector = table.vec < 0 ? nullptr : &std::get<std::vector<float>>(row[table.vec]);
            const size_t packed_bytes = vector ? codec.encode(*vector, packed, basis) : 0;
            if (packed_bytes) {
                if (!codec.mixed()) basis.relocated();
                codec.prepare(bytes);
            }
            else codec.note_row(bytes.size());
            put(bytes, id);
            if (codec.mixed()) put(bytes, static_cast<uint8_t>(packed_bytes != 0));
            const size_t position = bytes.size();
            put(bytes, uint32_t(0));
            if (packed_bytes) {
                if (!batch_delta::is_delta(packed.data()) || basis.point(packed, bytes.size())) {
                    bytes.append(packed);
                } else {
                    bytes[position - 1] = 0;
                    bytes.append(reinterpret_cast<const char*>(vector->data()), vector->size() * sizeof(float));
                }
            } else if (vector) {
                if (ids.size() == 1 && codec.use_delta()) basis.record(*vector, bytes.size());
                bytes.append(reinterpret_cast<const char*>(vector->data()), vector->size() * sizeof(float));
            }
            for (size_t i = 0; i < row.size(); ++i)
                if (int(i) != table.pk && int(i) != table.vec) put_scalar(bytes, row[i]);
            set_row_length(bytes, position);
        } while (sql.take(','));
        sql.finish();
        if (codec.mixed()) {
            bytes[sizeof(uint64_t) + sizeof(Frame)] = static_cast<char>(Op::upsert_mixed);
        }
        auto packed_columns = pack_columns(table.vector_size(), bytes, prefix, ids.size(), codec.mixed());
        if (!packed_columns.empty()) bytes.swap(packed_columns);
        else if (codec.mixed()) {
            auto tiled = pack_tiles(table, bytes, prefix, ids.size());
            if (!tiled.empty()) bytes.swap(tiled);
        }
        persist(std::move(bytes), !transaction_);
        return affected(ids.size());
    }

    static std::string pack_columns(size_t dim, const std::string& wire, size_t prefix, size_t count, bool mixed) {
        static const unsigned group = disk_gate::read_parameter("MVDB_COLUMN_FOR_GROUP", 0, 8);
        if ((group != 1 && group != 4 && group != 8) || !column_for::supported(dim) ||
            count < 16 || count > 512 || wire.size() > UINT32_MAX)
            return {};
        static const unsigned probe = std::max(4U, disk_gate::read_parameter("MVDB_COLUMN_FOR_PROBE", 8, 16));
        static const unsigned saving = std::max(1U, disk_gate::read_parameter("MVDB_COLUMN_FOR_SAVING", 12, 95));
        struct InsertVector {
            int64_t pk;
            compact_vector::Row row;
            size_t vector_bytes;
            size_t scalar_bytes;
        };
        std::vector<InsertVector> rows;
        rows.reserve(count);
        size_t previous = 0;
        Reader reader{wire.data() + prefix, wire.data() + wire.size()};
        while (reader.data < reader.end) {
            const auto pk = reader.get<int64_t>();
            const bool encoded = mixed && reader.get<uint8_t>() == 1;
            const auto length = reader.get<uint32_t>();
            const compact_vector::Row row{reader.data, encoded};
            const auto vector_bytes = compact_vector::stored_size(row, dim);
            rows.push_back({pk, row, vector_bytes, length - vector_bytes});
            reader.data += length;
            previous += vector_bytes + static_cast<size_t>(mixed);
        }
        column_for::Plan plan(dim, group);
        compact_vector::Scratch scratch;
        for (size_t i = 0; i < probe; ++i)
            plan.observe(compact_vector::vector_data(rows[i].row, dim, scratch));
        const size_t budget = previous * (100 - saving) / 100;
        if (column_for::descriptor_bytes(dim) + plan.row_bytes() * count > budget) return {};
        for (size_t i = probe; i < count; ++i)
            plan.observe(compact_vector::vector_data(rows[i].row, dim, scratch));
        const size_t row_bytes = plan.row_bytes();
        if (column_for::descriptor_bytes(dim) + row_bytes * count > budget) return {};

        std::string packed(wire.data(), prefix);
        packed[sizeof(uint64_t) + sizeof(Frame)] = static_cast<char>(Op::upsert_columns);
        packed.reserve(wire.size() - previous + column_for::descriptor_bytes(dim) + row_bytes * count);
        const size_t descriptor = packed.size();
        plan.append_descriptor(packed);
        for (const auto& item : rows) {
            put(packed, item.pk);
            put(packed, static_cast<uint32_t>(row_bytes + item.scalar_bytes));
            plan.append_row(packed, descriptor, compact_vector::vector_data(item.row, dim, scratch));
            packed.append(item.row.data + item.vector_bytes, item.scalar_bytes);
        }
        return packed;
    }

    static std::string pack_tiles(const Table& table, const std::string& wire, size_t prefix, size_t count) {
        if (table.vector_size() != packed_tile::dimension || count<32 || count>1024 ||
            !tile_option("MVDB_TILE_WRITE")) return {};
#if defined(MVDB_X86_DISPATCH)
        if (!__builtin_cpu_supports("avxvnni") && !tile_option("MVDB_TILE_PORTABLE_WRITE",false))
            return {};
#else
        return {};
#endif
        struct InsertRow {
            int64_t pk;
            const char* bytes;
            uint32_t len;
            size_t vector_len;
        };
        std::vector<InsertRow> rows;
        rows.reserve(count);
        Reader reader{wire.data()+prefix,wire.data()+wire.size()};
        unsigned mode = packed_tile::invalid_mode;
        while (reader.data < reader.end) {
            const auto pk = reader.get<int64_t>();
            if (reader.get<uint8_t>() != 1) return {};
            const auto size = reader.get<uint32_t>();
            const auto* const row = reader.data;
            const auto len = compact_vector::packed_size(row);
            const auto selected = packed_tile::identify(row);
            if (mode == packed_tile::invalid_mode) mode = selected;
            if (mode != selected || mode == packed_tile::invalid_mode) return {};
            rows.push_back({pk,row,size,len});
            reader.data += size;
        }
        if (rows.size() != count) return {};
        if (tile_option("MVDB_TILE_SORT")) {
            // Co-locate rows for a low-cardinality scalar column in a tile.
            // Ordering by the BIGINT primary key remains a RowIndex concern.
            int column = -1;
            for (size_t c=0;c<table.columns.size();++c) {
                if (int(c)!=table.pk && int(c)!=table.vec) {
                    column = static_cast<int>(c);
                    break;
                }
            }
            if (column >= 0) {
                std::vector<Key> values;
                for (const auto& row : rows) {
                    auto key = scalar({row.bytes,true},table,row.pk,column);
                    if (std::find(values.begin(),values.end(),key) == values.end()) values.push_back(key);
                    if (values.size()>=32 || values.size()>count/4) break;
                }
                if (values.size()>1 && values.size()<32 && values.size()<=count/4) {
                    std::stable_sort(rows.begin(),rows.end(),[&](const InsertRow& a,const InsertRow& b) {
                        return scalar({a.bytes,true},table,a.pk,column) < scalar({b.bytes,true},table,b.pk,column);
                    });
                }
            }
        }
        std::string result(wire.data(),prefix);
        result[sizeof(uint64_t)+sizeof(Frame)] = static_cast<char>(Op::upsert_tiled);
        const unsigned wire_mode = mode | packed_tile::tuned_flag;
        put(result,static_cast<uint8_t>(wire_mode));
        const size_t block_bytes = packed_tile::block_bytes(wire_mode);
        const size_t section_bytes = ((count+packed_tile::lanes-1)/packed_tile::lanes)*block_bytes;
        put(result,static_cast<uint32_t>(section_bytes));
        const size_t start = result.size();
        result.resize(start+section_bytes);
        packed_tile::Numerators integers;
        for (size_t i=0;i<count;++i) {
            const auto& row = rows[i];
            const size_t tile = start+(i/packed_tile::lanes)*block_bytes;
            const size_t lane = i%packed_tile::lanes;
            packed_tile::read_numerators(row.bytes,mode,integers);
            if (!packed_tile::pack(result.data()+tile,mode,lane,integers)) return {};
            put(result,row.pk);
            const auto rest = row.len-row.vector_len;
            put(result,static_cast<uint32_t>(rest+packed_tile::reference_bytes));
            packed_tile::link(result,tile,wire_mode,lane);
            result.append(row.bytes+row.vector_len,rest);
        }
        return result.size() <= wire.size()*108/100 ? result : std::string{};
    }

    static bool tile_option(const char* key, bool fallback=true) {
        const char* value = std::getenv(key);
        return value ? *value != '0' : fallback;
    }

    static void set_row_length(std::string& bytes, size_t position) {
        const auto length = bytes.size() - position - sizeof(uint32_t);
        require(length <= UINT32_MAX, "ROW_TOO_LARGE");
        const uint32_t row_size = static_cast<uint32_t>(length);
        std::memcpy(bytes.data() + position, &row_size, sizeof row_size);
    }

    std::string modify(Sql& sql, bool erase) {
        if (erase) sql.expect("from");
        const auto name = sql.name();
        const Table& table = find_table(name);
        std::vector<std::optional<Value>> updates(table.columns.size());
        if (!erase) {
            sql.expect("set");
            do {
                const int column = table.column(sql.name());
                require(column != table.pk, "PRIMARY_KEY_UPDATE");
                require(!updates[column], "DUPLICATE_COLUMN");
                sql.expect('=');
                updates[column] = literal(sql, table.columns[column]);
            } while (sql.take(','));
        }
        const auto filters = conditions(sql, table);
        sql.finish();
        const bool mixed = compact_vector::can_pack(table.vector_size());
        auto bytes = statement(erase ? Op::erase : mixed ? Op::upsert_mixed : Op::upsert, name);
        size_t count = 0;
        const uint64_t start = log_.size();
        try {
            scan(table, log_.bytes(), filters, [&](int64_t id, StoredRow row) {
                ++count;
                put(bytes, id);
                if (!erase) {
                    const size_t encoding = bytes.size();
                    if (mixed) put(bytes, uint8_t(0));
                    const size_t position = bytes.size();
                    put(bytes, uint32_t(0));
                    if (table.vec >= 0) {
                        if (updates[table.vec]) {
                            if (put_vector(bytes, *updates[table.vec])) bytes[encoding] = 1;
                        } else if (!row.packed || (mixed && !packed_tile::is_tiled(row.data) &&
                                   !batch_delta::is_delta(row.data) && compact_vector::byte(row.data + 3) != column_for::tag)) {
                            bytes.append(row.data, compact_vector::stored_size(row, table.vector_size()));
                            if (row.packed) bytes[encoding] = 1;
                        } else {
                            compact_vector::Scratch scratch;
                            const auto* vector = compact_vector::vector_data(row, table.vector_size(), scratch);
                            bytes.append(vector, table.vector_size() * sizeof(float));
                        }
                    }
                    for (size_t i = 0; i < table.columns.size(); ++i) {
                        if (int(i) == table.pk || int(i) == table.vec) continue;
                        if (updates[i]) put_scalar(bytes, *updates[i]);
                        else {
                            const Key old = scalar(row, table, id, static_cast<int>(i));
                            if (const auto* integer = std::get_if<int64_t>(&old)) put(bytes, *integer);
                            else put_string(bytes, std::get<View>(old));
                        }
                    }
                    set_row_length(bytes, position);
                }
                if (bytes.size() >= 1024 * 1024) {
                    log_.append(bytes.data(), bytes.size());
                    bytes.clear();
                }
                return true;
            });
        } catch (const SqlError&) {
            if (log_.size() != start) log_.truncate(start);
            throw;
        }
        if (log_.size() != start) {
            log_.append(bytes.data(), bytes.size());
            const uint64_t length = log_.size() - start - sizeof(uint64_t);
            const uint64_t trailer = length ^ frame_cookie;
            log_.write_at(start, reinterpret_cast<const char*>(&length), sizeof length);
            log_.append(reinterpret_cast<const char*>(&trailer), sizeof trailer);
            if (!transaction_) log_.sync();
            const char* base = log_.bytes();
            const uint64_t payload = start + sizeof(uint64_t) + sizeof(Frame);
            apply({base + payload, base + start + sizeof(uint64_t) + length},
                  payload, transaction_.has_value());
        } else if (count) persist(std::move(bytes), !transaction_);
        return affected(count);
    }

    static void resolve(Expression& expr, const Table& table) {
        if (expr.distance) {
            require(table.column(expr.distance->column) == table.vec, "EXPECTED_VECTOR_COLUMN");
            require(expr.distance->target.size() == table.vector_size(), "VECTOR_DIMENSION");
        } else expr.column = table.column(expr.name);
    }


    static bool rows_have_packed(const RowIndex& rows, const char* base) {
        (void)base;
        // Probe a small prefix and stop at the first packed row. Decisions are
        // invariant while the logical table is unchanged. Raw-only data still
        // benefits from the original transposed cache.
        size_t visited = 0;
        bool packed = false;
        rows.each([&](int64_t, uint64_t offset) {
            packed = (offset & compact_vector::tag) != 0;
            return !packed && ++visited < 8;
        }, INT64_MIN, INT64_MAX, false);
        return packed;
    }

    struct FilterLookup {
        const EqualityGroup* group = nullptr;
        bool indexed = false;
    };

    FilterLookup lookup_filter_group(const Table& table, const char* base,
                                     const std::vector<Condition>& filters) {
        if (table.rows.size() < 64 || table.rows.size() > memory_budget::group_rows()) return {};
        const Condition* equality = nullptr;
        for (const auto& filter : filters) {
            if (filter.column == table.pk) return {};
            if (filter.comparison == '=' && !equality) equality = &filter;
        }
        if (!equality) return {};

        if (filter_table_ != &table || filter_column_ != equality->column) {
            filter_rows_.clear();
            ++filter_generation_;
            filter_enabled_ = true;
            filter_table_ = &table;
            filter_column_ = equality->column;
            const size_t byte_limit = memory_budget::groups();
            size_t bytes = 0;
            table.rows.each([&](int64_t id, uint64_t offset) {
                const Key value = scalar(compact_vector::from_offset(base, offset), table, id, filter_column_);
                const size_t string_size = value.index() == 1 ? std::get<View>(value).size() : 0;
                // Account conservatively for vector spare capacity and map nodes.
                const size_t cost = 2 * sizeof(std::pair<int64_t, uint64_t>) + 128 + string_size;
                if (cost > byte_limit - bytes) {
                    filter_enabled_ = false;
                    return false;
                }
                const EqualityKey key = value.index() == 0
                    ? EqualityKey(std::get<int64_t>(value)) : EqualityKey(std::string(std::get<View>(value)));
                auto [bucket, inserted] = filter_rows_.try_emplace(key);
                bucket->second.rows.emplace_back(id, offset);
                bytes += 2 * sizeof(std::pair<int64_t, uint64_t>);
                if (inserted) {
                    bucket->second.index = filter_rows_.size() - 1;
                    bytes += 128 + string_size;
                }
                return true;
            }, INT64_MIN, INT64_MAX, false);
            if (!filter_enabled_) filter_rows_.clear();
        }
        if (!filter_enabled_) return {};

        const EqualityKey key = equality->value.index() == 0
            ? EqualityKey(std::get<int64_t>(equality->value)) : EqualityKey(std::get<std::string>(equality->value));
        const auto found = filter_rows_.find(key);
        return {found == filter_rows_.end() ? nullptr : &found->second, true};
    }

    std::string select(Sql& sql, SearchMode mode, Reply& reply) {
        std::vector<Expression> projection;
        const bool star = sql.take('*');
        if (!star) {
            do { projection.push_back(expression(sql, true)); } while (sql.take(','));
        }
        sql.expect("from");
        const Table& table = find_table(sql.name());
        if (star) {
            for (const auto& col : table.columns) projection.push_back({col.name, {}, {}, -1});
        }
        for (auto& expr : projection) resolve(expr, table);
        const auto filters = conditions(sql, table);
        std::vector<Ordering> orders;
        if (sql.keyword("order")) {
            sql.expect("by");
            do {
                auto expr = expression(sql, false);
                if (!expr.distance) {
                    for (const auto& selected : projection) {
                        if (!selected.alias.empty() && equal_alias(selected.alias, expr.name)) {
                            expr = selected;
                            break;
                        }
                    }
                }
                resolve(expr, table);
                require(expr.distance || expr.column != table.vec, "UNSUPPORTED_ORDER");
                const bool descending = sql.keyword("desc");
                if (!descending) sql.keyword("asc");
                orders.push_back({std::move(expr), descending});
            } while (sql.take(','));
        }
        const auto limit = sql.keyword("limit") ? sql.integer<size_t>() : SIZE_MAX;
        sql.finish();

        const auto better = [&](const Match& left, const Match& right) {
            for (size_t i = 0; i < orders.size(); ++i) {
                const auto& order = orders[i];
                const size_t key_index = i - (i > 0 && orders[0].expr.distance ? 1 : 0);
                if (order.expr.distance) {
                    const auto& target = order.expr.distance->target;
                    const double a = i == 0 ? left.first_distance : std::get<double>(left.keys[key_index]);
                    const double b = i == 0 ? right.first_distance : std::get<double>(right.keys[key_index]);
                    const int cmp = compare_stored_distances(a, b, left.row, right.row, target);
                    if (cmp) return order.descending ? cmp > 0 : cmp < 0;
                } else if (left.keys[key_index] != right.keys[key_index]) {
                    return order.descending ? left.keys[key_index] > right.keys[key_index]
                                            : left.keys[key_index] < right.keys[key_index];
                }
            }
            return left.id < right.id;
        };
        const bool primary_order = !orders.empty() && orders[0].expr.column == table.pk;
        const bool ordered_scan = orders.empty() || primary_order;
        const bool heap = !ordered_scan && limit < table.rows.size();
        std::vector<Match> best;
        if (!ordered_scan && limit != SIZE_MAX) best.reserve(std::min(limit, table.rows.size()));

        std::string out = ",\"columns\":[";
        for (size_t i = 0; i < projection.size(); ++i) {
            if (i) out += ',';
            const auto& expr = projection[i];
            json_string(out, expr.alias.empty() ? expr.name : expr.alias);
        }
        out += "],\"rows\":[";
        size_t count = 0;
        auto emit = [&](int64_t id, StoredRow row, const Match* match) {
            compact_vector::Scratch scratch;
            const char* decoded = nullptr;
            const auto vector = [&] {
                if (!decoded) decoded = compact_vector::vector_data(row, table.vector_size(), scratch);
                return decoded;
            };
            if (count++) out += ',';
            out += '[';
            for (size_t i = 0; i < projection.size(); ++i) {
                if (i) out += ',';
                const auto& expr = projection[i];
                if (expr.distance) {
                    const double squared = match && orders[0].expr.distance == expr.distance
                        ? match->first_distance : distance_squared(vector(), expr.distance->target);
                    json_number(out, std::sqrt(squared));
                } else if (expr.column == table.vec) {
                    out += '[';
                    for (size_t dim = 0; dim < table.vector_size(); ++dim) {
                        if (dim) out += ',';
                        json_number(out, static_cast<double>(load<float>(vector() + dim * sizeof(float))));
                    }
                    out += ']';
                } else json_key(out, scalar(row, table, id, expr.column));
            }
            out += ']';
            if (out.size() >= 64 * 1024) {
                reply.write(out);
                out.clear();
            }
        };

        const size_t dim = orders.empty() || !orders[0].expr.distance
            ? 0 : orders[0].expr.distance->target.size();
        // Bound float subtraction, squaring and nonnegative summation errors.
        // The absolute term also covers subnormal rounding. Non-finite estimates
        // always use the double kernel, so valid large float32 values are retained.
        const double rounding = 8 * std::numeric_limits<float>::epsilon() * (dim + 1);
        const bool quick_bound = heap && orders.size() == 1 && orders[0].expr.distance &&
                                 !orders[0].descending && dim >= 32 && rounding < 0.5 &&
                                 fast_distance_kernel;
        const double relative_bound = quick_bound ? rounding / (1 - rounding) : 0;
        const double absolute_bound = 4 * double(dim + 1) * std::numeric_limits<float>::denorm_min();
        double reject_above = std::numeric_limits<double>::infinity();

        disk_distance::Query disk_query;
        fixed_narrow::Query narrow_query;
        if (quick_bound) narrow_query.prepare(orders[0].expr.distance->target);
        if (quick_bound) disk_query.prepare(orders[0].expr.distance->target);
        const auto visit = [&](int64_t id, StoredRow row) {
            if (ordered_scan) {
                emit(id, row, nullptr);
                return count < limit;
            }
            compact_vector::Scratch scratch;
            const char* decoded = nullptr;
            const auto vector = [&] {
                if (!decoded) decoded = compact_vector::vector_data(row, table.vector_size(), scratch);
                return decoded;
            };
            if (quick_bound && best.size() == limit) {
                const auto& target = orders[0].expr.distance->target;
                const bool packed_bound = disk_query.applicable(row);
                if (packed_bound && disk_query.rejects(row, reject_above)) return true;
                const bool narrow_bound = row.packed && narrow_query.applicable(row.data);
                if (narrow_bound && narrow_query.rejects(row.data, reject_above)) return true;
                if (!packed_bound && !narrow_bound) {
                    const float estimate = fast_distance_kernel(vector(), target.data(), dim);
                    if (std::isfinite(estimate) && double(estimate) > reject_above) return true;
                }
            }
            Match candidate{id, row, {}, 0};
            for (size_t i = 0; i < orders.size(); ++i) {
                const auto& expr = orders[i].expr;
                if (expr.distance) {
                    const auto squared = distance_squared(vector(), expr.distance->target);
                    if (i == 0) candidate.first_distance = squared;
                    else candidate.keys.emplace_back(squared);
                } else candidate.keys.push_back(scalar(row, table, id, expr.column));
            }
            if (heap && best.size() == limit) {
                if (!better(candidate, best.front())) return true;
                std::pop_heap(best.begin(), best.end(), better);
                best.back() = std::move(candidate);
            } else best.push_back(std::move(candidate));
            if (heap) {
                std::push_heap(best.begin(), best.end(), better);
                if (quick_bound && best.size() == limit)
                    reject_above = best.front().first_distance * (1 + relative_bound) + absolute_bound;
            }
            return true;
        };
        if (limit) {
            const auto base = log_.bytes();
            const auto worst = [&] {
                return heap && best.size() == limit ? best.front().first_distance
                                                   : std::numeric_limits<double>::infinity();
            };
            const bool pruned = quick_bound && filters.empty() && !table.indexes.empty() &&
                balls_.scan(table.rows, base, orders[0].expr.distance->target, limit, visit, worst);
            if (!pruned) {
                const auto filter = heap ? lookup_filter_group(table, base, filters) : FilterLookup{};
                if (!filter.indexed || filter.group) {
                    const size_t rows = filter.group ? filter.group->rows.size() : table.rows.size();
                    const auto* groups = filter_enabled_ && filter_table_ == &table ? &filter_rows_ : nullptr;
                    // Only an indexed, unfiltered ANN query can relax the squared-distance bound.
                    const double cutoff = mode == SearchMode::ann && filters.empty() && !table.indexes.empty()
                        ? MVDB_ANN_QUANT_CUTOFF / 1000.0 : 1.0;

                    const bool tiled = quick_bound && (filters.empty() || (filters.size()==1 && filter.group)) &&
                        limit <= rows/MVDB_QUANT_LIMIT_RATIO &&
                        tiled_.scan(table.rows,base,orders[0].expr.distance->target,groups,
                                    filter_generation_,filter.group,visit,worst);
                    const bool screened = tiled || (quick_bound &&
                        (!MVDB_DISK_NO_DUPLICATE || !rows_have_packed(table.rows, base)) &&
                        (!filter.group || rows > MVDB_BALL_FILTER_FLOAT_MAX || !balls_.active(table.rows)) &&
                        (filters.empty() || (filters.size() == 1 && filter.group)) &&
                        limit <= rows / MVDB_QUANT_LIMIT_RATIO &&
                        quantized_.scan(table.rows, base, orders[0].expr.distance->target, groups,
                                        filter_generation_, filter.group, visit, worst, cutoff));
                    if (!screened) {
                        if (filter.group) {
                            for (const auto& [id, offset] : filter.group->rows) {
                                const auto row = compact_vector::from_offset(base, offset);
                                if ((filters.size() == 1 || matches(filters, table, id, row)) && !visit(id, row)) break;
                            }
                        } else scan(table, base, filters, visit, primary_order && orders[0].descending);
                    }
                }
            }
        }
        if (heap) std::sort_heap(best.begin(), best.end(), better);
        else if (!ordered_scan) std::sort(best.begin(), best.end(), better);
        for (const auto& match : best) emit(match.id, match.row, &match);
        out += "]";
        return out;
    }

    static bool equal_alias(View alias, View folded) {
        if (alias.size() != folded.size()) return false;
        for (size_t i = 0; i < alias.size(); ++i) if (lower(alias[i]) != lower(folded[i])) return false;
        return true;
    }

    EqualityGroups filter_rows_;
    const Table* filter_table_ = nullptr;
    int filter_column_ = -1;
    bool filter_enabled_ = false;
    uint64_t filter_generation_ = 0;
    QuantizedCache quantized_;
    TiledScan tiled_;
    BallIndex balls_;
    Log log_;
    std::map<std::string, Table, std::less<>> tables_;
    std::optional<uint64_t> transaction_;
    std::vector<Undo> undo_;
};

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc > 2) {
        std::cerr << "usage: minivectordb [data-directory]\n";
        return 2;
    }
    try {
        std::optional<Database> db(std::in_place, argc == 2 ? argv[1] : "/data");
        run_protocol(db, std::cin, std::cout);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
