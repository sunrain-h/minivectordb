#pragma once

#include <istream>
#include <ostream>
#include <optional>

#include "json_reader.hpp"
#include "stdin_fd.hpp"

#ifndef MVDB_JSON_KEY_MASK
#define MVDB_JSON_KEY_MASK 0
#endif

enum class SearchMode { exact, ann };

inline void json_string(std::string& out, View text) {
    out += '"';
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    constexpr char digits[] = "0123456789abcdef";
                    out += "\\u00";
                    out += digits[c >> 4];
                    out += digits[c & 15];
                } else out += static_cast<char>(c);
                break;
        }
    }
    out += '"';
}

template <class Number>
void json_number(std::string& out, Number value) {
    char buffer[64];
    const auto parsed = std::to_chars(buffer, buffer + sizeof(buffer), value);
    out.append(buffer, parsed.ptr);
}

inline View wire_error(View code) {
    if (code == "DUPLICATE_KEY") return "duplicate_key";
    if (code == "UNSUPPORTED_STATEMENT") return "unsupported_sql";
    if (code == "VECTOR_DIMENSION") return "dimension_mismatch";
    return code;
}

class Reply {
public:
    Reply(std::ostream& output, View id) : output_(output), id_(id) {}

    void write(View fields) {
        if (!started_) {
            output_ << "{\"id\":" << id_ << ",\"ok\":true";
            started_ = true;
        }
        output_ << fields;
    }

    void success(View fields = {}) {
        write(fields);
        output_ << "}\n" << std::flush;
    }

    void error(View code) {
        if (started_) throw std::runtime_error("SQL error after response started");
        const auto name = wire_error(code);
        std::string body;
        json_string(body, name);
        output_ << "{\"id\":" << id_ << ",\"ok\":false,\"error\":{\"code\":" << body
                << ",\"message\":" << body << "}}\n" << std::flush;
    }

private:
    std::ostream& output_;
    View id_;
    bool started_ = false;
};

struct Request {
    View id = "null";
    View op;
    View sql;
    View search_mode = "exact";
    bool has_id = false;
    bool has_sql = false;
    std::string op_text;
    std::string sql_text;
    std::string mode_text;

    void read(View line) {
        JsonReader json(line);
        std::set<std::string> keys;
#if MVDB_JSON_KEY_MASK
        unsigned key_mask = 0;
#endif
        json.expect('{');
        if (!json.take('}')) {
            do {
                std::string decoded;
                const View key = json.string(decoded);
#if MVDB_JSON_KEY_MASK
                const unsigned bit = key == "id" ? 1 : key == "op" ? 2 : key == "sql" ? 4 : key == "search_mode" ? 8 : 0;
                if (bit) {
                    require(!(key_mask & bit), "INVALID_JSON");
                    key_mask |= bit;
                } else
#endif
                require(keys.emplace(key).second, "INVALID_JSON");
                json.expect(':');
                if (key == "id") {
                    id = json.raw_value();
                    has_id = true;
                } else if (key == "op" && json.peek() == '"') op = json.string(op_text);
                else if (key == "sql" && json.peek() == '"') {
                    sql = json.string(sql_text);
                    has_sql = true;
                } else if (key == "search_mode") {
                    search_mode = json.peek() == '"' ? json.string(mode_text) : json.raw_value();
                } else json.raw_value();
            } while (json.take(','));
            json.expect('}');
        }
        json.finish();
        require(has_id, "INVALID_REQUEST");
    }
};

template <class Database>
void run_protocol(std::optional<Database>& db, std::istream& input, std::ostream& output) {
    output << "{\"type\":\"ready\"}\n" << std::flush;
    if (!output) throw std::runtime_error("stdout write failed");
    (void)input;
    FdLines lines(STDIN_FILENO);
    View line;
    unsigned after = 0;
    while (lines.next(line, after)) {
        after = 0;
        Request request;
        try {
            request.read(line);
        } catch (const SqlError& error) {
            Reply(output, request.id).error(error.what());
            if (!output) throw std::runtime_error("stdout write failed");
            continue;
        }
        Reply reply(output, request.id);
        try {
            if (request.op == "shutdown") {
                db->finish();
                db.reset();
                reply.success();
                if (!output) throw std::runtime_error("stdout write failed");
                return;
            }
            require(request.op == "execute", "UNSUPPORTED_OP");
            require(request.has_sql, "INVALID_REQUEST");
            require(request.search_mode == "exact" || request.search_mode == "ann", "INVALID_SEARCH_MODE");
            const auto mode = request.search_mode == "ann" ? SearchMode::ann : SearchMode::exact;
            reply.success(db->execute(request.sql, mode, reply));
            View contents = request.sql;
            while (!contents.empty() && space(contents.front())) contents.remove_prefix(1);
            const auto command = contents.substr(0,6);
            if (equal_keyword(command,"select")) after = 1;
            else if (equal_keyword(command,"insert") || equal_keyword(command,"update") ||
                     equal_keyword(command,"delete") || equal_keyword(command,"commit")) after = 2;
        } catch (const SqlError& error) {
            reply.error(error.what());
        }
        if (!output) throw std::runtime_error("stdout write failed");
    }
    db->finish();
    db.reset();
}
