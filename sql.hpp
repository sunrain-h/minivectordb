#pragma once

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using View = std::string_view;

struct SqlError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void require(bool condition, const char* message) {
    if (!condition) throw SqlError(message);
}

inline char lower(char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; }
inline bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
inline bool letter(char c) { return (lower(c) >= 'a' && lower(c) <= 'z') || c == '_'; }
inline bool digit(char c) { return c >= '0' && c <= '9'; }

#ifndef MVDB_DECIMAL_FAST
#define MVDB_DECIMAL_FAST 0
#endif

#ifndef MVDB_DECIMAL_MAX_DIGITS
#define MVDB_DECIMAL_MAX_DIGITS 12
#endif

#if MVDB_DECIMAL_FAST
inline bool short_decimal(View& text, float& result) {
    const bool negative = !text.empty() && text.front() == '-';
    const View unsigned_text = text.substr(negative);
    if (unsigned_text.size() < 4 || !digit(unsigned_text[0]) || unsigned_text[1] != '.') return false;
    const auto fraction = unsigned_text.substr(2);
    uint64_t mantissa = unsigned_text[0] - '0';
    size_t places = 0;
    if constexpr (MVDB_DECIMAL_FAST >= 2 && std::endian::native == std::endian::little) {
        if (fraction.size() >= 8) {
            uint64_t digits;
            std::memcpy(&digits, fraction.data(), sizeof(digits));
            constexpr uint64_t zeros = 0x3030303030303030;
            if ((digits & 0xf0f0f0f0f0f0f0f0) == zeros &&
                ((digits + 0x4646464646464646) & 0x8080808080808080) == 0) {
                digits -= zeros;
                constexpr uint64_t byte = 0x00ff00ff00ff00ff;
                constexpr uint64_t word = 0x0000ffff0000ffff;
                const uint64_t pairs = (digits & byte) * 10 + ((digits >> 8) & byte);
                const uint64_t quads = (pairs & word) * 100 + ((pairs >> 16) & word);
                mantissa = mantissa * 100000000 + uint32_t(quads) * 10000 + (quads >> 32);
                places = 8;
            }
        }
    }
    static_assert(MVDB_DECIMAL_MAX_DIGITS >= 8 && MVDB_DECIMAL_MAX_DIGITS <= 12);
    while (places < MVDB_DECIMAL_MAX_DIGITS && places < fraction.size() && digit(fraction[places])) {
        mantissa = mantissa * 10 + fraction[places] - '0';
        ++places;
    }
    if (!places || places == fraction.size()) return false;
    const char end = fraction[places];
    if (end != ',' && end != ']' && !space(end)) return false;

    constexpr auto powers = [] {
        std::array<double, 13> values{1};
        for (size_t i = 1; i < values.size(); ++i) values[i] = values[i - 1] * 10;
        return values;
    }();
    // A decimal with d <= 12 fractional digits is either exactly a binary32
    // midpoint or at least 1/5^d of a float half-ulp away. This exceeds the
    // binary64 rounding error, and a true midpoint is represented exactly.
    double value;
    if constexpr (MVDB_DECIMAL_FAST == 3) {
        constexpr auto reciprocals = [powers] {
            auto values = powers;
            for (double& entry : values) entry = 1 / entry;
            return values;
        }();
        value = double(mantissa) * reciprocals[places];
        const uint64_t low = std::bit_cast<uint64_t>(value) & ((uint64_t{1} << 29) - 1);
        // The multiply can move the rounded binary64 value by at most one
        // ulp. Resolve every nearby binary32 midpoint with exact division.
        if (low - ((uint64_t{1} << 28) - 2) <= 4) value = double(mantissa) / powers[places];
    } else value = double(mantissa) / powers[places];
    result = static_cast<float>(negative ? -value : value);
    text.remove_prefix(negative + 2 + places);
    return true;
}
#endif

inline bool equal_keyword(View token, View keyword) {
    if (token.size() != keyword.size()) return false;
    for (size_t i = 0; i < token.size(); ++i)
        if (lower(token[i]) != keyword[i]) return false;
    return true;
}

class Sql {
public:
    explicit Sql(View text) : text_(text) {}

    char peek() {
        while (!text_.empty() && space(text_.front())) text_.remove_prefix(1);
        return text_.empty() ? '\0' : text_.front();
    }

    bool take(char c) {
        if (peek() != c) return false;
        text_.remove_prefix(1);
        return true;
    }

    bool keyword(View word) {
        peek();
        if (!equal_keyword(text_.substr(0, word.size()), word)) return false;
        if (text_.size() > word.size() && identifier_char(text_[word.size()])) return false;
        text_.remove_prefix(word.size());
        return true;
    }

    void expect(char c) { require(take(c), "SYNTAX_ERROR"); }
    void expect(View word) { require(keyword(word), "SYNTAX_ERROR"); }

    void finish() {
        take(';');
        require(peek() == '\0' && text_.empty(), "SYNTAX_ERROR");
    }

    std::string name(bool fold = true) {
        if (take('`')) {
            const size_t end = text_.find('`');
            require(end != View::npos && end > 0, "SYNTAX_ERROR");
            std::string out(text_.substr(0, end));
            text_.remove_prefix(end + 1);
            if (fold) for (char& c : out) c = lower(c);
            return out;
        }
        require(letter(peek()), "SYNTAX_ERROR");
        size_t end = 1;
        while (end < text_.size() && identifier_char(text_[end])) ++end;
        std::string out(text_.substr(0, end));
        text_.remove_prefix(end);
        if (fold) for (char& c : out) c = lower(c);
        return out;
    }

    template <class Number>
    Number integer() {
        peek();
        if (!text_.empty() && text_.front() == '+') {
            text_.remove_prefix(1);
            require(!text_.empty() && digit(text_.front()), "INVALID_INTEGER");
        }
        require(!text_.empty(), "INVALID_INTEGER");
        Number result{};
        const auto end = text_.data() + text_.size();
        const auto parsed = std::from_chars(text_.data(), end, result);
        require(parsed.ec == std::errc{}, "INVALID_INTEGER");
        text_.remove_prefix(parsed.ptr - text_.data());
        return result;
    }

    std::string string() {
        const char quote = peek();
        require(quote == '\'' || quote == '"', "EXPECTED_STRING");
        text_.remove_prefix(1);
        std::string out;
        while (!text_.empty()) {
            const size_t end = text_.find_first_of(quote == '\'' ? "'\\" : "\"\\");
            require(end != View::npos, "UNTERMINATED_STRING");
            out.append(text_.substr(0, end));
            text_.remove_prefix(end);
            const char c = text_.front();
            text_.remove_prefix(1);
            if (c == quote) {
                if (text_.empty() || text_.front() != quote) return out;
                out += quote;
            } else {
                require(!text_.empty(), "UNTERMINATED_STRING");
                switch (text_.front()) {
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case '0': out += '\0'; break;
                    default: out += text_.front(); break;
                }
            }
            text_.remove_prefix(1);
        }
        throw SqlError("UNTERMINATED_STRING");
    }

    std::vector<float> vector_literal(size_t expected = 0) {
        std::vector<float> result;
        read_vector(result, expected);
        return result;
    }

    void read_vector(std::vector<float>& result, size_t expected) {
        const char quote = peek();
        const bool quoted = quote == '\'' || quote == '"';
        if (quoted) text_.remove_prefix(1);
        expect('[');
        result.clear();
        if (expected <= 4096) result.reserve(expected);
        if (!take(']')) {
            do {
                peek();
                if (!text_.empty() && text_.front() == '+') {
                    text_.remove_prefix(1);
                    require(!text_.empty() && (digit(text_.front()) || text_.front() == '.'),
                            "INVALID_VECTOR");
                }
                require(!text_.empty(), "INVALID_VECTOR");
                float value;
#if MVDB_DECIMAL_FAST
                if (short_decimal(text_, value)) {
                    result.push_back(value);
                    continue;
                }
#endif
                const auto start = text_.data();
                const auto end = start + text_.size();
                const auto parsed = std::from_chars(start, end, value);
                if (parsed.ec == std::errc::result_out_of_range) {
                    // strtof distinguishes underflow to a finite value from overflow.
                    const std::string token(start, parsed.ptr);
                    value = std::strtof(token.c_str(), nullptr);
                    require(std::isfinite(value), "INVALID_VECTOR");
                } else {
                    require(parsed.ec == std::errc{} && std::isfinite(value), "INVALID_VECTOR");
                }
                text_.remove_prefix(parsed.ptr - start);
                result.push_back(value);
            } while (take(','));
            expect(']');
        }
        if (quoted) expect(quote);
    }

private:
    static bool identifier_char(char c) { return letter(c) || digit(c) || c == '$'; }
    View text_;
};

inline size_t unicode_length(View text) {
    size_t length = 0;
    for (size_t i = 0; i < text.size(); ++length) {
        const auto lead = static_cast<unsigned char>(text[i++]);
        if (lead < 0x80) continue;
        const int tail = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        require(lead >= 0xc2 && lead <= 0xf4 && i + tail <= text.size(), "INVALID_UTF8");
        uint32_t cp = lead & (0x7f >> (tail + 1));
        for (int n = 0; n < tail; ++n) {
            const auto next = static_cast<unsigned char>(text[i++]);
            require((next & 0xc0) == 0x80, "INVALID_UTF8");
            cp = (cp << 6) | (next & 0x3f);
        }
        constexpr uint32_t minimum[] = {0, 0x80, 0x800, 0x10000};
        require(cp >= minimum[tail] && cp <= 0x10ffff && (cp < 0xd800 || cp > 0xdfff),
                "INVALID_UTF8");
    }
    return length;
}
