#include "http_auth.hpp"
#include "http_codec.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <strings.h>
#endif

namespace extensa::server {

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        if (ch >= 'A' && ch <= 'Z') out.push_back(static_cast<char>(ch - 'A' + 'a'));
        else out.push_back(ch);
    }
    return out;
}

bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

bool constant_time_eq(std::string_view a, std::string_view b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile uint32_t diff = static_cast<uint32_t>(a.size() ^ b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff = diff | static_cast<uint32_t>(ca ^ cb);
    }
    return diff == 0u;
}

bool has_configured_auth(const ServerConfig& cfg) {
    if (!cfg.api_key.empty()) return true;
    for (const auto& k : cfg.api_keys) {
        if (!k.empty()) return true;
    }
    return false;
}

std::string sanitize_header_value(std::string_view v) {
    std::string out;
    out.reserve(v.size());
    for (char c : v) {
        if (c == '\r' || c == '\n' || c == '\0') continue;
        out.push_back(c);
    }
    return out;
}

std::string build_security_and_cors_headers(std::string_view cors_origin) {
    std::string out = "X-Content-Type-Options: nosniff\r\n";
    if (!cors_origin.empty()) {
        const std::string safe_origin = sanitize_header_value(cors_origin);
        if (!safe_origin.empty()) {
            out += "Access-Control-Allow-Origin: " + safe_origin + "\r\n";
            if (safe_origin != "*") {
                out += "Vary: Origin\r\n";
            }
            out += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, x-goog-api-key, x-goog-api-client\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        }
    }
    return out;
}

bool allowed_loopback_host(std::string_view value) {
    const auto colon = value.find(':');
    const auto name = value.substr(0, colon);
    if (name != "127.0.0.1" && to_lower_ascii(name) != "localhost") return false;
    if (colon == std::string_view::npos) return true;
    const auto digits = value.substr(colon + 1);
    size_t port = 0;
    return digits.find_first_not_of("0123456789") == std::string_view::npos &&
           parse_decimal_size(digits, port) && port > 0 && port <= 65535;
}

bool is_public_unauthenticated_endpoint(const HttpRequest& req) {
    if (req.method == "OPTIONS") return true;
    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) return true;
    if (req.method == "GET" && req.path == "/dashboard") return true;
    return false;
}

void secure_wipe_string(std::string& s) {
    if (!s.empty()) {
#ifdef _WIN32
        ::SecureZeroMemory(s.data(), s.size());
#elif defined(__GLIBC__) || defined(__linux__) || defined(__FreeBSD__) || defined(__OpenBSD__)
        ::explicit_bzero(s.data(), s.size());
#else
        volatile char* p = const_cast<volatile char*>(s.data());
        for (size_t i = 0; i < s.size(); ++i) p[i] = 0;
#endif
    }
    s.clear();
}

bool is_http_authorized(const HttpRequest& req, const ServerConfig& cfg) {
    if (!has_configured_auth(cfg)) return true;

    std::string_view bearer_tok;
    bool has_bearer = false;
    if (req.authorization.size() > 7u &&
        iequals_ascii(std::string_view(req.authorization).substr(0, 7u), "Bearer ")) {
        bearer_tok = std::string_view(req.authorization).substr(7u);
        has_bearer = true;
    }

    bool matched = false;
    auto check_key = [&](std::string_view key) {
        if (key.empty()) return;
        if (has_bearer && constant_time_eq(bearer_tok, key)) matched = true;
        if (req.path.starts_with("/v1beta/")) {
            if (!req.x_goog_api_key.empty() && constant_time_eq(req.x_goog_api_key, key)) matched = true;
            if (!req.query_key.empty() && constant_time_eq(req.query_key, key)) matched = true;
        }
        if (!req.x_api_key.empty() && constant_time_eq(req.x_api_key, key)) matched = true;
    };
    check_key(cfg.api_key);
    for (const auto& k : cfg.api_keys) {
        check_key(k);
    }
    return matched;
}

}  // namespace extensa::server
