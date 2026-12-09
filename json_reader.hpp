#pragma once

#include <bit>
#include <set>

#include "sql.hpp"

#ifndef MVDB_SIMD_JSON_PREFIX
#define MVDB_SIMD_JSON_PREFIX 1
#endif

#if defined(__x86_64__) && MVDB_SIMD_JSON_PREFIX
#include <emmintrin.h>
#endif

class JsonReader {
public:
    explicit JsonReader(View text) : text_(text) {}

    char peek() {
        while (!text_.empty() && space(text_.front())) text_.remove_prefix(1);
        return text_.empty() ? '\0' : text_.front();
    }

    bool take(char c) {
        if (peek() != c || text_.empty()) return false;
        text_.remove_prefix(1);
        return true;
    }

    void expect(char c) { require(take(c), "INVALID_JSON"); }
    void finish() {
        peek();
        require(text_.empty(), "INVALID_JSON");
    }

    View string(std::string& decoded) {
        expect('"');
        size_t start = 0;
        bool escaped = false;
        bool non_ascii = false;
        decoded.clear();
        for (size_t i = ascii_prefix(text_); i < text_.size(); ++i) {
            const auto c = static_cast<unsigned char>(text_[i]);
            if (c == '"') {
                const View part = text_.substr(start, i - start);
                if (escaped) decoded.append(part);
                const View result = escaped ? View(decoded) : part;
                if (non_ascii) unicode_length(result);
                text_.remove_prefix(i + 1);
                return result;
            }
            require(c >= 0x20, "INVALID_JSON");
            non_ascii |= c >= 0x80;
            if (c != '\\') continue;
            escaped = true;
            decoded.append(text_.substr(start, i - start));
            require(++i < text_.size(), "INVALID_JSON");
            switch (text_[i]) {
                case '"': case '\\': case '/': decoded += text_[i]; break;
                case 'b': decoded += '\b'; break;
                case 'f': decoded += '\f'; break;
                case 'n': decoded += '\n'; break;
                case 'r': decoded += '\r'; break;
                case 't': decoded += '\t'; break;
                case 'u': {
                    uint32_t cp = hex(i + 1);
                    i += 4;
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        require(text_.substr(i + 1, 2) == "\\u", "INVALID_JSON");
                        const uint32_t low = hex(i + 3);
                        require(low >= 0xdc00 && low <= 0xdfff, "INVALID_JSON");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                        i += 6;
                    }
                    require(cp < 0xd800 || cp > 0xdfff, "INVALID_JSON");
                    append_utf8(decoded, cp);
                    break;
                }
                default: throw SqlError("INVALID_JSON");
            }
            start = i + 1;
        }
        throw SqlError("INVALID_JSON");
    }

    View raw_value() {
        peek();
        const View start = text_;
        value(0);
        return start.substr(0, start.size() - text_.size());
    }

private:
    static size_t ascii_prefix(View text) {
#if defined(__x86_64__) && MVDB_SIMD_JSON_PREFIX
        size_t i = 0;
        for (; text.size() - i >= 16; i += 16) {
            const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(text.data() + i));
            // Signed comparison also catches every byte with its high bit set.
            const auto special = _mm_or_si128(_mm_cmplt_epi8(bytes, _mm_set1_epi8(0x20)),
                _mm_or_si128(_mm_cmpeq_epi8(bytes, _mm_set1_epi8('"')),
                             _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\'))));
            const auto mask = static_cast<unsigned>(_mm_movemask_epi8(special));
            if (mask) return i + std::countr_zero(mask);
        }
        return i;
#else
        (void)text;
        return 0;
#endif
    }

    uint32_t hex(size_t start) const {
        require(start + 4 <= text_.size(), "INVALID_JSON");
        uint32_t result = 0;
        for (const char c : text_.substr(start, 4)) {
            if (digit(c)) result = (result << 4) + (c - '0');
            else {
                require(lower(c) >= 'a' && lower(c) <= 'f', "INVALID_JSON");
                result = (result << 4) + (lower(c) - 'a' + 10);
            }
        }
        return result;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xc0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 63));
        } else {
            if (cp < 0x10000) out += static_cast<char>(0xe0 | (cp >> 12));
            else {
                out += static_cast<char>(0xf0 | (cp >> 18));
                out += static_cast<char>(0x80 | ((cp >> 12) & 63));
            }
            out += static_cast<char>(0x80 | ((cp >> 6) & 63));
            out += static_cast<char>(0x80 | (cp & 63));
        }
    }

    void value(unsigned depth) {
        require(depth < 64, "INVALID_JSON");
        if (peek() == '"') {
            std::string decoded;
            string(decoded);
        } else if (take('{')) {
            std::set<std::string> keys;
            if (!take('}')) {
                do {
                    std::string decoded;
                    require(keys.emplace(string(decoded)).second, "INVALID_JSON");
                    expect(':');
                    value(depth + 1);
                } while (take(','));
                expect('}');
            }
        } else if (take('[')) {
            if (!take(']')) {
                do { value(depth + 1); } while (take(','));
                expect(']');
            }
        } else if (text_.starts_with("true")) text_.remove_prefix(4);
        else if (text_.starts_with("false")) text_.remove_prefix(5);
        else if (text_.starts_with("null")) text_.remove_prefix(4);
        else number();
    }

    void number() {
        if (!text_.empty() && text_.front() == '-') text_.remove_prefix(1);
        require(!text_.empty() && digit(text_.front()), "INVALID_JSON");
        if (text_.front() == '0') text_.remove_prefix(1);
        else digits();
        if (!text_.empty() && text_.front() == '.') {
            text_.remove_prefix(1);
            digits();
        }
        if (!text_.empty() && lower(text_.front()) == 'e') {
            text_.remove_prefix(1);
            if (!text_.empty() && (text_.front() == '+' || text_.front() == '-'))
                text_.remove_prefix(1);
            digits();
        }
    }

    void digits() {
        require(!text_.empty() && digit(text_.front()), "INVALID_JSON");
        do { text_.remove_prefix(1); } while (!text_.empty() && digit(text_.front()));
    }

    View text_;
};
