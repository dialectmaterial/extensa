#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/ops/grammar_mask.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "../support/temp_dir.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

using extensa::server::JsonGrammarRunner;
using extensa::server::JsonSchemaGrammar;
using State = JsonSchemaGrammar::State;

constexpr int32_t kEot = 248044;
constexpr int32_t kEos = 248046;
constexpr int32_t kTailSpecial = 248330;  // vocab 248331: 11 live bits in the last word

std::string b64(const std::string& raw) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i < raw.size()) {
        const uint32_t a = static_cast<uint8_t>(raw[i++]);
        const bool has_b = i < raw.size();
        const uint32_t b = has_b ? static_cast<uint8_t>(raw[i++]) : 0u;
        const bool has_c = i < raw.size();
        const uint32_t c = has_c ? static_cast<uint8_t>(raw[i++]) : 0u;
        const uint32_t v = (a << 16) | (b << 8) | c;
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back(has_b ? kTab[(v >> 6) & 63u] : '=');
        out.push_back(has_c ? kTab[v & 63u] : '=');
    }
    return out;
}

// 256 byte tokens, JSON-shaped multi-byte tokens, reserved specials and a trailing
// special that makes vocab_size % 32 != 0.
void write_synthetic_tokenizer(const std::filesystem::path& dir) {
    std::vector<std::string> extra = {
        "{\"", "\"}", "\":", "\":\"", "\",\"", "\",", ",\"", "\"name", "name", "\"age\":", "age",
        "true", "false", "null", "ull", "rue", "alse", "tr", "nu", "fa", "-1", "0.", ".5", "e+", "E-",
        "1e", "\\\"", "\\n", "\\\\", "\\u", "\\u00", "00", "ab\"", "x\\", " \"", "  ", "\n  ", "\n", " ",
        "\t", "{}", "[]", "]}", "}]", "}}", "[1", "1,", ", ", "[\"", "\"]", "admin", "\"admin\"", "user",
        "\"user\"", "adm", "us", "role", "tags", "meta", "active", "note", "hello", " world", "\"\n",
        "a\x01", "\xC3\xA9", "caf\xC3\xA9", "\",\"age\":", "\"role\":\"", "\"}}", "\"]}", " }", " ]",
        ",\n", ":\"", ": ", "\": ", "{\"name\":\"", "}\n", "\"a", "a\"", "\"\"", "\\\"\"", "9\"", "1]",
        "3}", "0}", "1.5", "2e", "ol", "\"active\":", "\"note\":", "\"tags\":[", "\"meta\":{",
    };
    for (int n = 0; n < 1000; ++n) extra.push_back(std::to_string(n));
    std::set<std::string> seen;
    std::ofstream mf(dir / "tiktoken.model");
    EXTENSA_ASSERT(mf.is_open());
    for (uint32_t b = 0; b < 256u; ++b) {
        const std::string s(1, static_cast<char>(b));
        seen.insert(s);
        mf << b64(s) << ' ' << b << '\n';
    }
    uint32_t rank = 256u;
    for (const auto& t : extra) {
        if (!seen.insert(t).second) continue;
        mf << b64(t) << ' ' << rank++ << '\n';
    }
    std::ofstream cf(dir / "tokenizer_config.json");
    EXTENSA_ASSERT(cf.is_open());
    cf << R"({"added_tokens_decoder":{"248044":{"content":"<|endoftext|>"},"248046":{"content":"<|im_end|>"},)"
       << R"("248330":{"content":"<|tail_pad|>"}}})";
}

JsonSchemaGrammar compile(const char* schema) {
    const auto parsed = extensa::json::parse(schema);
    EXTENSA_ASSERT(parsed.ok);
    JsonSchemaGrammar g;
    std::string err;
    EXTENSA_ASSERT_MSG(JsonSchemaGrammar::from_json_schema(parsed.value, g, err), err.c_str());
    return g;
}

bool bit(const std::vector<uint32_t>& words, uint32_t id) {
    return (words[id >> 5] >> (id & 31u)) & 1u;
}

// Every token id in [0, vocab) against is_token_allowed, plus zero padding (including
// two extra caller words past the required size).
void expect_exact(const JsonGrammarRunner& runner, const State& st) {
    const uint32_t vocab = runner.vocab_size();
    const uint32_t words = runner.bitmask_words();
    std::vector<uint32_t> mask(words + 2u, 0xA5A5A5A5u);
    EXTENSA_ASSERT(runner.fill_allowed_bitmask_for_state(st, mask.data(), words + 2u));
    for (uint32_t id = 0; id < vocab; ++id) {
        if (bit(mask, id) != runner.is_token_allowed(st, static_cast<int32_t>(id))) {
            std::fprintf(stderr, "bitmask mismatch at token %u (mask=%d)\n", id, bit(mask, id) ? 1 : 0);
            EXTENSA_ASSERT(false);
        }
    }
    for (uint32_t id = vocab; id < (words + 2u) * 32u; ++id) EXTENSA_ASSERT(!bit(mask, id));
}

// Walk `doc` byte by byte and check the mask at each distinct prefix state.
size_t expect_exact_along(const JsonGrammarRunner& runner, const JsonSchemaGrammar& g, const std::string& doc) {
    State st = g.initial_state();
    std::vector<State> seen;
    size_t checked = 0;
    auto check = [&] {
        for (const auto& s : seen) {
            if (s.stack == st.stack) return;
        }
        seen.push_back(st);
        expect_exact(runner, st);
        ++checked;
    };
    check();
    for (unsigned char ch : doc) {
        EXTENSA_ASSERT_MSG(g.step_byte(st, ch), doc.c_str());
        check();
    }
    EXTENSA_ASSERT(st.is_complete());
    return checked;
}

const char* kProfileSchema = R"({
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "role": {"enum": ["admin", "user", "auditor"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "score": {"type": "number"},
        "meta": {
            "type": "object",
            "properties": {
                "active": {"type": "boolean"},
                "note": {"type": ["string", "null"]},
                "parent": {"anyOf": [{"type": "integer"}, {"type": "null"}]}
            },
            "required": ["active", "note"],
            "additionalProperties": false
        }
    },
    "required": ["name", "age", "role", "tags", "meta"],
    "additionalProperties": false
})";

std::string model_dir() {
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') return env_dir;
    if (const char* home = extensa::compat::user_home_dir()) {
        return std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    return {};
}

}  // namespace

void test_xgrammar_batch() {
    using namespace extensa;
    using namespace extensa::ops;

    // Word math, including the overflow-free top end.
    EXTENSA_ASSERT(grammar_bitmask_words(0u) == 0u);
    EXTENSA_ASSERT(grammar_bitmask_words(1u) == 1u);
    EXTENSA_ASSERT(grammar_bitmask_words(31u) == 1u);
    EXTENSA_ASSERT(grammar_bitmask_words(32u) == 1u);
    EXTENSA_ASSERT(grammar_bitmask_words(33u) == 2u);
    EXTENSA_ASSERT(grammar_bitmask_words(248320u) == 7760u);
    EXTENSA_ASSERT(grammar_bitmask_words(248331u) == 7761u);
    EXTENSA_ASSERT(grammar_bitmask_words(UINT32_MAX) == 0x08000000u);
    static_assert(grammar_bitmask_words(64u) == 2u);

    const tests::TempDir temp("extensa-xgrammar-batch");
    write_synthetic_tokenizer(temp.path());
    tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(temp.path().string(), err), err.c_str());
    EXTENSA_ASSERT(tok.vocab_size() == static_cast<uint32_t>(kTailSpecial) + 1u);
    EXTENSA_ASSERT(tok.eos_token_id() == kEos && tok.eot_token_id() == kEot);

    const auto profile = compile(kProfileSchema);
    const auto object = JsonSchemaGrammar::make_json_object();
    const auto int_array = compile(R"({"type": "array", "items": {"type": "integer"}})");
    const auto nullable_bool = compile(R"({"type": ["boolean", "null"]})");
    const auto number_root = compile(R"({"type": "number"})");
    const auto optional_only = compile(R"({
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"const": "x\"y"}},
        "additionalProperties": false
    })");

    // 1. Exhaustive bit-exactness at every distinct prefix state of each document.
    size_t states = 0;
    const auto t_exact = std::chrono::steady_clock::now();
    {
        JsonGrammarRunner r(profile, &tok, kEos, kEot);
        states += expect_exact_along(r, profile,
            "{\"name\": \"caf\\u00e9 \\\"x\\\"\", \"age\":-12, \"role\":\"auditor\", \"tags\": [\"a\", \"\"],"
            " \"meta\": {\"active\": true, \"note\": null, \"parent\": 0}, \"score\": 1.5e-3}");
        states += expect_exact_along(r, profile,
            "{\"name\":\"\",\"age\":7,\"role\":\"admin\",\"tags\":[],\"meta\":{\"active\":false,\"note\":\"n\"}}");
    }
    {
        JsonGrammarRunner r(object, &tok, kEos, kEot);
        states += expect_exact_along(r, object,
            "{\"a\": [1, -0.5, 2E+8, true, false, null, {\"b\": {}}], \"c\\n\": \"\\t\", \"d\": []}");
    }
    {
        JsonGrammarRunner r(int_array, &tok, kEos, kEot);
        states += expect_exact_along(r, int_array, "[0, 12, -3,45 ]");
    }
    {
        JsonGrammarRunner r(nullable_bool, &tok, kEos, kEot);
        states += expect_exact_along(r, nullable_bool, "null");
        states += expect_exact_along(r, nullable_bool, " true");
    }
    {
        JsonGrammarRunner r(number_root, &tok, kEos, kEot);
        states += expect_exact_along(r, number_root, "-0.25e10 ");
    }
    {
        JsonGrammarRunner r(optional_only, &tok, kEos, kEot);
        states += expect_exact_along(r, optional_only, "{\"a\":\"q\",\"b\":\"x\\\"y\"}");
        states += expect_exact_along(r, optional_only, "{}");
    }
    const double exact_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_exact).count();

    // 2. Word boundaries, bit order, EOS/EOT, inactive state and padding.
    {
        JsonGrammarRunner r(object, &tok, kEos, kEot);
        const uint32_t words = r.bitmask_words();
        EXTENSA_ASSERT(words == 7761u);
        std::vector<uint32_t> m(words);
        EXTENSA_ASSERT(!r.fill_allowed_bitmask(m.data(), words - 1u));
        EXTENSA_ASSERT(!r.fill_allowed_bitmask(nullptr, words));
        EXTENSA_ASSERT(r.fill_allowed_bitmask(m.data(), words));
        // Initial free object: only `{` (byte token 123 -> word 3, bit 27) and ws-led `{` tokens.
        EXTENSA_ASSERT(m[3] & (1u << 27));
        EXTENSA_ASSERT(bit(m, ' ') && bit(m, '\n') && !bit(m, 'a') && !bit(m, '['));
        EXTENSA_ASSERT(!bit(m, 0u) && !bit(m, 31u) && bit(m, 32u));
        EXTENSA_ASSERT(!bit(m, static_cast<uint32_t>(kEos)) && !bit(m, static_cast<uint32_t>(kEot)));
        EXTENSA_ASSERT(!bit(m, r.vocab_size() - 1u));
        EXTENSA_ASSERT((m[words - 1u] >> 11) == 0u);

        // Inside a string body: reserved specials (plain bytes) are legal, control bytes are not.
        auto st = object.initial_state();
        EXTENSA_ASSERT(object.step_bytes(st, "{\"k\":\""));
        EXTENSA_ASSERT(r.fill_allowed_bitmask_for_state(st, m.data(), words));
        EXTENSA_ASSERT(bit(m, 32u) && !bit(m, 31u) && !bit(m, 0u));
        EXTENSA_ASSERT(bit(m, r.vocab_size() - 1u) == r.is_token_allowed(st, kTailSpecial));
        EXTENSA_ASSERT(bit(m, r.vocab_size() - 1u));
        EXTENSA_ASSERT(!bit(m, static_cast<uint32_t>(kEos)));

        // Complete: exactly EOS and EOT.
        EXTENSA_ASSERT(object.step_bytes(st, "v\"}"));
        EXTENSA_ASSERT(st.is_complete());
        EXTENSA_ASSERT(r.fill_allowed_bitmask_for_state(st, m.data(), words));
        uint32_t popcount = 0;
        for (auto w : m) popcount += static_cast<uint32_t>(std::popcount(w));
        EXTENSA_ASSERT(popcount == 2u && bit(m, kEos) && bit(m, kEot));
        expect_exact(r, st);

        // Inactive (pass-through) runner: every live bit set, padding zero.
        JsonGrammarRunner passthrough(object, &tok, kEos, kEot);
        passthrough.set_activate_after(kTailSpecial);
        EXTENSA_ASSERT(passthrough.fill_allowed_bitmask(m.data(), words));
        for (uint32_t w = 0; w + 1u < words; ++w) EXTENSA_ASSERT(m[w] == UINT32_MAX);
        EXTENSA_ASSERT(m[words - 1u] == (1u << 11) - 1u);
        expect_exact(passthrough, passthrough.state());

        // Empty vocabulary: zero words, always succeeds.
        JsonGrammarRunner none(object, nullptr, kEos, kEot);
        EXTENSA_ASSERT(none.bitmask_words() == 0u);
        uint32_t spare[2] = {7u, 7u};
        EXTENSA_ASSERT(none.fill_allowed_bitmask(spare, 2u) && spare[0] == 0u && spare[1] == 0u);
    }

    // 3. Cross-grammar cache: an equal schema compiled separately reuses masks; a
    //    different schema does not.
    {
        const char* schema = R"({"type":"object","properties":{"cache_probe":{"type":"integer"}},
                                 "required":["cache_probe"],"additionalProperties":false})";
        const auto g1 = compile(schema);
        const auto g2 = compile(schema);
        JsonGrammarRunner a(g1, &tok, kEos, kEot);
        std::vector<uint32_t> m1(a.bitmask_words()), m2(a.bitmask_words());
        const uint64_t before = a.bitmask_cache_hits();
        EXTENSA_ASSERT(a.fill_allowed_bitmask(m1.data(), a.bitmask_words()));
        JsonGrammarRunner b(g2, &tok, kEos, kEot);
        EXTENSA_ASSERT(b.bitmask_cache_hits() == before);
        EXTENSA_ASSERT(b.fill_allowed_bitmask(m2.data(), b.bitmask_words()));
        EXTENSA_ASSERT(b.bitmask_cache_hits() == before + 1u);
        EXTENSA_ASSERT(a.bitmask_cache_hits() == b.bitmask_cache_hits());
        EXTENSA_ASSERT(m1 == m2);

        JsonGrammarRunner other(int_array, &tok, kEos, kEot);
        const uint64_t other_hits = other.bitmask_cache_hits();
        auto fresh = int_array.initial_state();
        EXTENSA_ASSERT(int_array.step_bytes(fresh, "[   9"));
        EXTENSA_ASSERT(other.fill_allowed_bitmask_for_state(fresh, m1.data(), other.bitmask_words()));
        EXTENSA_ASSERT(other.bitmask_cache_hits() == other_hits);
        EXTENSA_ASSERT(a.bitmask_cache_hits() == before + 1u);

        // Copies share the cache and stay exact.
        JsonGrammarRunner copy = a;
        expect_exact(copy, copy.state());
        JsonGrammarRunner moved = std::move(copy);
        expect_exact(moved, moved.state());
    }

    // 4. Build timing: cold build (PDA checks only for boundary tokens) and warm fill.
    double cold_ms = 0.0, warm_us = 0.0;
    {
        const auto g = compile(R"({"type":"object","properties":{"timing_probe":{"type":"string"}},
                                   "required":["timing_probe"],"additionalProperties":false})");
        JsonGrammarRunner r(g, &tok, kEos, kEot);
        auto st = g.initial_state();
        EXTENSA_ASSERT(g.step_bytes(st, "{\"timing_probe\":\"ab"));
        std::vector<uint32_t> m(r.bitmask_words());
        auto t0 = std::chrono::steady_clock::now();
        EXTENSA_ASSERT(r.fill_allowed_bitmask_for_state(st, m.data(), r.bitmask_words()));
        cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        constexpr int kReps = 64;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) {
            EXTENSA_ASSERT(r.fill_allowed_bitmask_for_state(st, m.data(), r.bitmask_words()));
        }
        warm_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
        EXTENSA_ASSERT_MSG(warm_us < 1000.0, "cached bitmask fill must be sub-millisecond");
        expect_exact(r, st);
    }

    // 5. select_best_allowed_full_vocab matches a brute-force argmax over allowed tokens.
    {
        JsonGrammarRunner r(profile, &tok, kEos, kEot);
        std::mt19937 rng(1234u);
        std::normal_distribution<float> dist(0.0f, 3.0f);
        std::vector<float> logits(r.vocab_size());
        const std::string doc = "{\"name\":\"a\\\"b\",\"age\":10,\"role\":\"us";
        auto st = profile.initial_state();
        for (size_t i = 0; i <= doc.size(); ++i) {
            for (auto& v : logits) v = dist(rng);
            int32_t want = -1;
            float best = -std::numeric_limits<float>::max();
            for (uint32_t id = 0; id < r.vocab_size(); ++id) {
                if (logits[id] > best && r.is_token_allowed(st, static_cast<int32_t>(id))) {
                    best = logits[id];
                    want = static_cast<int32_t>(id);
                }
            }
            EXTENSA_ASSERT(want >= 0);
            EXTENSA_ASSERT(r.select_best_allowed_full_vocab_state(st, logits.data(), r.vocab_size()) == want);
            // Greedy argmax legal -> fast path returns it directly.
            logits[static_cast<size_t>(want)] = 1e9f;
            EXTENSA_ASSERT(r.select_best_allowed_full_vocab_state(st, logits.data(), r.vocab_size()) == want);
            if (i < doc.size()) EXTENSA_ASSERT(profile.step_byte(st, static_cast<uint8_t>(doc[i])));
        }
    }

    // 6. Async prefetch: hit, mismatch, disabled, invalid token, rapid destroy.
    {
        const auto g = compile(R"({"type":"object","properties":{"async_probe":{"type":"array",
                                   "items":{"type":"boolean"}}},"required":["async_probe"],
                                   "additionalProperties":false})");
        JsonGrammarRunner r(g, &tok, kEos, kEot);
        r.set_async_enabled(true);
        EXTENSA_ASSERT(r.async_enabled());
        JsonGrammarRunner ref(g, &tok, kEos, kEot);
        ref.set_async_enabled(false);
        std::vector<uint32_t> got(r.bitmask_words()), want(r.bitmask_words());

        // Walk the forced prefix `{"async_probe":` token by token with prefetch.
        const auto prefix = tok.encode("{\"async_probe\":", false);
        EXTENSA_ASSERT(!prefix.empty());
        for (int32_t id : prefix) {
            r.prefetch_next_bitmask_async(id);
            EXTENSA_ASSERT(r.accept_token(id) && ref.accept_token(id));
            EXTENSA_ASSERT(r.fill_allowed_bitmask(got.data(), r.bitmask_words()));
            EXTENSA_ASSERT(ref.fill_allowed_bitmask(want.data(), ref.bitmask_words()));
            EXTENSA_ASSERT(got == want);
        }
        // Hit: give the worker time, then the fill is served from the prepared mask.
        const int32_t t_open = '[';
        r.prefetch_next_bitmask_async(t_open);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const uint64_t hits = r.bitmask_cache_hits();
        EXTENSA_ASSERT(r.accept_token(t_open) && ref.accept_token(t_open));
        EXTENSA_ASSERT(r.fill_allowed_bitmask(got.data(), r.bitmask_words()));
        EXTENSA_ASSERT(r.bitmask_cache_hits() == hits + 1u);
        EXTENSA_ASSERT(ref.fill_allowed_bitmask(want.data(), ref.bitmask_words()));
        EXTENSA_ASSERT(got == want);
        expect_exact(r, r.state());

        // Mismatch: predict `]`, accept `t` -> exact synchronous mask for the real state.
        const int32_t t_close = ']';
        const int32_t t_start = 't';
        r.prefetch_next_bitmask_async(t_close);
        EXTENSA_ASSERT(r.accept_token(t_start) && ref.accept_token(t_start));
        EXTENSA_ASSERT(r.fill_allowed_bitmask(got.data(), r.bitmask_words()));
        EXTENSA_ASSERT(ref.fill_allowed_bitmask(want.data(), ref.bitmask_words()));
        EXTENSA_ASSERT(got == want);
        expect_exact(r, r.state());

        // Illegal speculative token and EOS are ignored without touching state.
        const auto before = r.state().stack;
        r.prefetch_next_bitmask_async('}');
        r.prefetch_next_bitmask_async(kEos);
        r.prefetch_next_bitmask_async(-5);
        EXTENSA_ASSERT(r.state().stack == before);
        r.set_async_enabled(false);
        r.prefetch_next_bitmask_async('r');
        EXTENSA_ASSERT(r.fill_allowed_bitmask(got.data(), r.bitmask_words()));
        EXTENSA_ASSERT(got == want);

        // Rapid create/prefetch/destroy: workers join cleanly with pending work.
        for (int i = 0; i < 200; ++i) {
            JsonGrammarRunner tmp(g, &tok, kEos, kEot);
            tmp.set_async_enabled(true);
            tmp.prefetch_next_bitmask_async('{');
            if (i & 1) {
                EXTENSA_ASSERT(tmp.accept_token('{'));
                EXTENSA_ASSERT(tmp.fill_allowed_bitmask(got.data(), tmp.bitmask_words()));
            }
        }
        // Concurrent runners sharing one schema cache.
        std::vector<std::thread> pool;
        for (int t = 0; t < 4; ++t) {
            pool.emplace_back([&, t] {
                JsonGrammarRunner w(g, &tok, kEos, kEot);
                w.set_async_enabled(true);
                std::vector<uint32_t> m(w.bitmask_words());
                for (int32_t id : prefix) {
                    w.prefetch_next_bitmask_async(id);
                    EXTENSA_ASSERT(w.accept_token(id));
                    EXTENSA_ASSERT(w.fill_allowed_bitmask(m.data(), w.bitmask_words()));
                    EXTENSA_ASSERT(bit(m, t & 1 ? ']' : 't') == w.is_token_allowed(w.state(), t & 1 ? ']' : 't'));
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // 7. Jump-forward: forced runs, never past completion, never EOS/EOT.
    size_t jumped = 0;
    {
        JsonGrammarRunner r(profile, &tok, kEos, kEot);
        auto decode = [&](const std::vector<int32_t>& ids) {
            std::string s;
            for (int32_t id : ids) s += tok.decode_token(id);
            return s;
        };
        auto jf = r.jump_forward_tokens(64);
        EXTENSA_ASSERT(decode(jf) == "{\"name\":\"");
        EXTENSA_ASSERT(r.jump_forward_tokens(0).empty());
        const auto capped = r.jump_forward_tokens(1);
        EXTENSA_ASSERT(capped.size() == 1u && capped[0] == jf[0]);
        for (int32_t id : jf) EXTENSA_ASSERT(r.accept_token(id));
        jumped += jf.size();
        EXTENSA_ASSERT(r.jump_forward_tokens(64).empty());  // free string body

        auto feed = [&](const std::string& s) {
            for (int32_t id : tok.encode(s, false)) EXTENSA_ASSERT(r.accept_token(id));
        };
        feed("bob\"");
        jf = r.jump_forward_tokens(64);
        EXTENSA_ASSERT(decode(jf) == ",\"age\":");
        for (int32_t id : jf) EXTENSA_ASSERT(r.accept_token(id));
        jumped += jf.size();
        feed("3");
        EXTENSA_ASSERT(r.jump_forward_tokens(64).empty());  // more digits or `,`
        feed(",");
        jf = r.jump_forward_tokens(64);
        EXTENSA_ASSERT(decode(jf) == "\"role\":\"");
        for (int32_t id : jf) EXTENSA_ASSERT(r.accept_token(id));
        feed("aud");
        jf = r.jump_forward_tokens(64);  // unique enum completion + next key
        EXTENSA_ASSERT(decode(jf) == "itor\",\"tags\":[");
        for (int32_t id : jf) EXTENSA_ASSERT(r.accept_token(id));
        feed("]");
        jf = r.jump_forward_tokens(64);
        EXTENSA_ASSERT(decode(jf) == ",\"meta\":{\"active\":");
        for (int32_t id : jf) EXTENSA_ASSERT(r.accept_token(id));
        feed("t");
        jf = r.jump_forward_tokens(64);
        EXTENSA_ASSERT(decode(jf) == "rue,\"note\":");
        for (int32_t id : jf) EXTENSA_ASSERT(r.accept_token(id));
        feed("null");
        // After the last required key the object may close or take `parent`, then the
        // root may close or take `score`: nothing is forced.
        EXTENSA_ASSERT(r.jump_forward_tokens(64).empty());
        feed("}}");
        EXTENSA_ASSERT(r.is_complete());
        EXTENSA_ASSERT(r.jump_forward_tokens(64).empty());
        for (int32_t id : r.jump_forward_tokens(64)) EXTENSA_ASSERT(id != kEos && id != kEot);

        // Forced close of the root ends the run at completion (EOS is left to the sampler).
        const auto closing = compile(R"({"type":"object","properties":{"x":{"type":"null"}},
                                          "required":["x"],"additionalProperties":false})");
        JsonGrammarRunner c(closing, &tok, kEos, kEot);
        jf = c.jump_forward_tokens(64);
        EXTENSA_ASSERT(decode(jf) == "{\"x\":null}");
        for (int32_t id : jf) EXTENSA_ASSERT(id != kEos && id != kEot && c.accept_token(id));
        EXTENSA_ASSERT(c.is_complete());
        jumped += jf.size();

        JsonGrammarRunner inactive(closing, &tok, kEos, kEot);
        inactive.set_activate_after(kTailSpecial);
        EXTENSA_ASSERT(inactive.jump_forward_tokens(64).empty());
    }

    // 8. CPU reference of the packed GPU masking contract (row_active skip, padding ignored).
    {
        constexpr uint32_t kVocab = 70u, kBatch = 3u;
        const uint32_t words = grammar_bitmask_words(kVocab);
        std::vector<uint32_t> packed(kBatch * words, 0u);
        packed[0 * words + 0] = 1u << 5;
        packed[0 * words + 2] = (1u << 5) | 0xFFFFFFC0u;  // token 69 + garbage above vocab
        packed[1 * words + 1] = UINT32_MAX;
        const uint8_t active[kBatch] = {1u, 1u, 0u};
        std::vector<float> logits(kBatch * kVocab, 1.0f);
        for (uint32_t b = 0; b < kBatch; ++b) {
            if (!active[b]) continue;
            for (uint32_t t = 0; t < kVocab; ++t) {
                if (!((packed[b * words + (t >> 5)] >> (t & 31u)) & 1u)) logits[b * kVocab + t] = -INFINITY;
            }
        }
        EXTENSA_ASSERT(logits[5] == 1.0f && logits[69] == 1.0f && std::isinf(logits[6]));
        EXTENSA_ASSERT(std::isinf(logits[kVocab + 0]) && logits[kVocab + 32] == 1.0f && logits[kVocab + 63] == 1.0f);
        for (uint32_t t = 0; t < kVocab; ++t) EXTENSA_ASSERT(logits[2 * kVocab + t] == 1.0f);
    }

    // 9. Real Qwen4 vocabulary (248,320 tokens), when available.
    size_t real_states = 0;
    double real_cold_ms = 0.0;
    if (const auto dir = model_dir(); !dir.empty() && std::filesystem::exists(dir + "/tiktoken.model")) {
        tokenizer::Qwen4Tokenizer real;
        EXTENSA_ASSERT_MSG(real.load(dir, err), err.c_str());
        JsonGrammarRunner r(profile, &real, real.eos_token_id(), real.eot_token_id());
        r.set_async_enabled(false);
        const std::string doc =
            "{\"name\":\"Ada \\\"L\\\"\",\"age\":36,\"role\":\"admin\",\"tags\":[\"x\"],"
            "\"meta\":{\"active\":false,\"note\":null}}";
        auto st = profile.initial_state();
        std::vector<uint32_t> m(r.bitmask_words());
        const std::vector<size_t> probes = {0, 1, 9, 12, 14, 20, 27, 30, 36, 45, 52, 60, 70, 80, doc.size()};
        size_t at = 0;
        for (size_t p : probes) {
            for (; at < p; ++at) EXTENSA_ASSERT(profile.step_byte(st, static_cast<uint8_t>(doc[at])));
            const auto t0 = std::chrono::steady_clock::now();
            EXTENSA_ASSERT(r.fill_allowed_bitmask_for_state(st, m.data(), r.bitmask_words()));
            real_cold_ms = std::max(
                real_cold_ms,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            expect_exact(r, st);
            ++real_states;
        }
        EXTENSA_ASSERT(st.is_complete());
    }

    std::printf("[PASS] xgrammar_batch (%zu synthetic + %zu real-vocab states exact in %.0f ms, "
                "cold build %.2f ms, warm fill %.1f us, real cold max %.2f ms, jump-forward %zu toks)\n",
                states, real_states, exact_ms, cold_ms, warm_us, real_cold_ms, jumped);
}
