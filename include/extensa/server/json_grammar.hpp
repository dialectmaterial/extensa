#pragma once

#include "extensa/core/json.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::server {

// Compiled JSON / JSON-Schema Pushdown Automaton (PDA) with deterministic forced-token speculation.
// Supports OpenAI `response_format`:
//   - {"type": "json_object"}
//   - {"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}
// Supports: object (properties, required, additionalProperties), array (items), string (enum, const),
// integer, number, boolean, null, and nullable/union types (type: ["string", "null"] / anyOf).
class JsonSchemaGrammar {
public:
    enum class Kind : uint8_t {
        AnyValue,
        Object,
        Array,
        String,
        StringEnum,
        Integer,
        Number,
        Boolean,
        Null,
    };

    struct PropSpec {
        bool operator==(const PropSpec&) const = default;
        std::string name;
        int32_t schema_idx{-1};
        bool required{false};
    };

    struct SchemaNode {
        bool operator==(const SchemaNode&) const = default;
        Kind kind{Kind::AnyValue};
        bool nullable{false};
        bool allow_additional{true};
        std::vector<PropSpec> props;         // Object properties (required first, then optional)
        int32_t item_schema{-1};             // Array items schema index (-1 -> AnyValue)
        std::vector<std::string> enum_vals;  // Exact JSON-encoded string literals (without outer quotes)
    };

    enum class FramePhase : uint8_t {
        ExpectValue,       // Ready for value of schema_idx (skips leading ws)
        Literal,           // Matching exact literal bytes (e.g. "true", "false", "null", or `"key":`)
        StringBody,        // Inside `"..."`
        StringEscape,      // Saw `\` inside string
        StringUnicode,     // Reading 4 hex digits after `\u` (sub_idx = 0..3)
        EnumBody,          // Inside `"..."` matching one of enum_vals
        NumberSign,        // Just saw `-`, must see digit
        NumberZero,        // Saw leading `0`, can see `.`, `e`/`E`, or end
        NumberInt,         // Saw `[1-9][0-9]*`, can see digit, `.`, `e`/`E`, or end
        NumberDot,         // Saw `.`, must see digit
        NumberFrac,        // Saw `.digit+`, can see digit, `e`/`E`, or end
        NumberExpSign,     // Saw `e`/`E`, can see `+`/`-` or digit
        NumberExpDigit,    // Saw `e[+-]`, must see digit
        NumberExp,         // Saw `e[+-]?digit+`, can see digit or end
        ObjFreeStart,      // After `{` in free object: `}` or `"`
        ObjFreeColon,      // After key string: `:`
        ObjFreeAfterVal,   // After value: `,` or `}`
        ObjFreeNeedKey,    // After `,`: `"`
        ObjSchemaNext,     // In schema object: next prop at prop_idx (0 = after `{`, >0 = after `,` or value)
        ObjSchemaAfterVal, // After schema property value: `,` (if more props) or `}` (if all required done)
        ArrStart,          // After `[`: `]` or item value
        ArrAfterVal,       // After item value: `,` or `]`
        Done,              // Complete valid root JSON value (trailing ws + EOS allowed)
    };

    struct Frame {
        bool operator==(const Frame&) const = default;
        int32_t schema_idx{0};
        FramePhase phase{FramePhase::ExpectValue};
        uint16_t prop_idx{0};
        uint16_t sub_idx{0};
        uint8_t allow_decimal{1};
        std::string literal;  // For Literal phase or accumulated prefix in EnumBody
    };

    struct State {
        std::vector<Frame> stack;
        bool is_complete() const {
            return stack.size() == 1u && stack[0].phase == FramePhase::Done;
        }
    };

    // Build generic {"type": "json_object"} grammar.
    static JsonSchemaGrammar make_json_object();

    // Compile OpenAI JSON Schema object. Returns false on invalid schema.
    static bool from_json_schema(const json::Value& schema_val, JsonSchemaGrammar& out, std::string& err);

    State initial_state() const;

    // Advance `st` by one UTF-8 byte. Returns false if `ch` is rejected by the grammar.
    bool step_byte(State& st, uint8_t ch) const;

    // Advance `st` by all bytes of `s`. Returns false if any byte is rejected (leaving `st` unchanged).
    bool step_bytes(State& st, std::string_view s) const;

    // If the next 1+ bytes are 100% deterministic (e.g. `{"name":"`, `,"age":`, `rue`, `}`),
    // returns the longest forced literal string! Otherwise returns empty string.
    std::string forced_literal(const State& st) const;

private:
    friend class JsonGrammarRunner;
    static constexpr int kMaxSchemaDepth = 32;
    static constexpr size_t kMaxGrammarNodes = 4096;

    int32_t compile_node(const json::Value& v, std::string& err, int depth = 0);
    bool finish_value(State& st) const;
    bool step_byte_impl(State& st, uint8_t ch) const;

    std::vector<SchemaNode> nodes_;
    int32_t root_idx_{0};
};

// Runtime grammar controller attached to a single chat request (concrete, zero virtual overhead).
// Bridges JsonSchemaGrammar <-> Qwen4Tokenizer <-> Qwen4Engine speculative decoding!
class JsonGrammarRunner {
public:
    JsonGrammarRunner(JsonSchemaGrammar grammar, const tokenizer::Qwen4Tokenizer* tok, int32_t eos_id, int32_t eot_id);

    // Check if emitting `token_id` from `st` is valid under the grammar (including EOS when complete!).
    bool is_token_allowed(const JsonSchemaGrammar::State& st, int32_t token_id) const;

    // Advance internal state by `token_id` (returns false only if token was invalid).
    bool accept_token(int32_t token_id);

    // Advance a caller-supplied scratch state by `token_id`.
    bool advance_state(JsonSchemaGrammar::State& st, int32_t token_id) const;

    // Grammar-Guided Speculation: return 0..max_k exact forced token IDs from current or arbitrary state!
    std::vector<int32_t> forced_draft_tokens(uint32_t max_k) const;
    std::vector<int32_t> forced_draft_tokens_from(const JsonSchemaGrammar::State& st, uint32_t max_k) const;

    // Fast fallback: find the highest-logit grammar-valid token across the full vocabulary [0..vocab_size).
    int32_t select_best_allowed_full_vocab(const float* logits, uint32_t vocab_size) const;
    int32_t select_best_allowed_full_vocab_state(const JsonSchemaGrammar::State& st,
                                                 const float* logits,
                                                 uint32_t vocab_size) const;

    const JsonSchemaGrammar::State& state() const { return state_; }
    bool is_complete() const { return active_ && state_.is_complete(); }
    bool is_active() const { return active_; }
    int32_t activate_after_tok() const { return activate_after_tok_; }
    void set_activate_after(int32_t tok_id) {
        activate_after_tok_ = tok_id;
        active_ = (tok_id < 0);
    }
    int32_t eos_id() const { return eos_id_; }
    uint64_t forced_tokens_emitted() const { return forced_tokens_emitted_; }
    void add_forced_tokens_emitted(uint64_t n) { forced_tokens_emitted_ += n; }

    // Batched XGrammar-2 bitmask & zero-rollback Jump-Forward hooks (C=1..32).
    uint32_t vocab_size() const noexcept;
    uint32_t bitmask_words() const noexcept;
    bool fill_allowed_bitmask(uint32_t* out_words, uint32_t num_words) const;
    bool fill_allowed_bitmask_for_state(const JsonSchemaGrammar::State& st,
                                        uint32_t* out_words,
                                        uint32_t num_words) const;
    // Bitmask output is bit-exact with is_token_allowed() for every id in [0, vocab_size());
    // padding bits above vocab_size are zero. Masks are built from a per-tokenizer token
    // classification (shared by all runners of one tokenizer) plus a per-schema LRU of
    // masks keyed by the exact PDA stack.
    ~JsonGrammarRunner();
    JsonGrammarRunner(const JsonGrammarRunner&);
    JsonGrammarRunner(JsonGrammarRunner&&) noexcept;
    JsonGrammarRunner& operator=(const JsonGrammarRunner&);
    JsonGrammarRunner& operator=(JsonGrammarRunner&&) noexcept;
    // Enables 1-step-ahead background mask preparation (default: EXTENSA_XGRAMMAR_ASYNC).
    void set_async_enabled(bool enabled);
    bool async_enabled() const noexcept { return async_enabled_; }
    // Number of bitmask requests served from the cross-grammar mask cache for this schema.
    uint64_t bitmask_cache_hits() const;
    // Starts building the mask for the state after `speculative_token` on a worker thread.
    // A later fill for that state copies the prepared mask; any other state is built inline.
    void prefetch_next_bitmask_async(int32_t speculative_token);
    // Longest grammar-forced token run from the current state, never including EOS/EOT.
    std::vector<int32_t> jump_forward_tokens(uint32_t max_k) const;

private:
    struct CrossGrammarCache;
    struct AsyncPreparation;
    std::shared_ptr<CrossGrammarCache> cache_;
    std::shared_ptr<AsyncPreparation> async_;
    bool async_enabled_{true};
    JsonSchemaGrammar grammar_;
    const tokenizer::Qwen4Tokenizer* tok_{nullptr};
    int32_t eos_id_{248046};
    int32_t eot_id_{248044};
    int32_t activate_after_tok_{-1};
    bool active_{true};
    JsonSchemaGrammar::State state_;
    uint64_t forced_tokens_emitted_{0};
};

}  // namespace extensa::server
