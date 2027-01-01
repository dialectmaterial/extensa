#pragma once

#include "extensa/core/runtime_config.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tokenizer {
class TiktokenTokenizer;
}  // namespace extensa::tokenizer

namespace extensa::kit {

// Zero-virtual C++20 concept for CPU token lookup drafters (suffix, cycle, numeric-step, table-column).
// Supports verify windows up to B <= 32 (up to 31 drafted tokens + 1 anchor).
template <typename T>
concept LookupDrafterConcept = requires(T& d,
                                        std::span<const int32_t> history,
                                        int32_t anchor,
                                        std::span<int32_t> out,
                                        uint32_t drafted,
                                        uint32_t accepted) {
    { d.clear() } -> std::same_as<void>;
    { d.draft(history, anchor, out) } -> std::same_as<uint32_t>;
    { d.report(drafted, accepted) } -> std::same_as<void>;
};

// Which lookup strategy produced a draft (reported through LookupDrafter::draft's out_strategy
// and fed back through record_outcome).
enum class LookupStrategy : uint8_t {
    kNone = 0,
    kSuffix = 1,  // exact multi-length suffix match (n = 16..3, longest first), chained
    kCycle = 2,   // periodic cycle, period 2..128 with >= 2 consecutive repetitions
    kTable = 3,   // delimited-row column template + numeric/alpha step, periodic row stride
                  // P in {1,2,3,4,5,6,8} with multi-row chained lookahead (needs vocab codec)
};

// Row strides probed by the table strategy, smallest first.
constexpr int kTablePeriods[] = {1, 2, 3, 4, 5, 6, 8};
constexpr int kTableNumPeriods = 7;
constexpr int kTableMaxPeriod = 8;

// Greedy pattern / suffix / cycle / numeric-step lookup drafter (B <= 32).
// All buffers are pre-allocated; draft() performs zero allocations. Single-threaded per decode stream.
class LookupDrafter {
public:
    static constexpr int kMaxDraft = 31;         // matches a B = 32 verify window
    static constexpr int kMaxMatch = 32;         // longest suffix match considered
    static constexpr uint32_t kMaxPeriod = 128;  // longest cycle period detected

    explicit LookupDrafter(size_t ring_capacity = 65536, size_t table_capacity = 262144);

    void reset();
    void feed_prompt(const int32_t* tokens, size_t n);
    void feed_token(int32_t tok);

    void set_vocab_codec(std::function<std::string_view(int32_t)> decode,
                         std::function<bool(std::string_view, std::vector<int32_t>&)> encode);
    bool has_vocab_codec() const { return static_cast<bool>(decode_) && static_cast<bool>(encode_); }

    int draft(int max_draft, int32_t* out_tokens, uint8_t* out_strategy = nullptr,
              int* out_score = nullptr) const;
    void record_outcome(int proposed, int accepted, uint8_t strategy);

    int budget() const { return kBudget[level_]; }
    float strategy_ema(uint8_t strategy) const;
    size_t context_size() const { return count_; }

private:
    static constexpr int kBudget[4] = {4, 16, 31, 31};
    static constexpr uint64_t kHashBase = 0x9E3779B97F4A7C15ull;
    static constexpr uint32_t kInvalidPos = 0xFFFFFFFFu;

    struct Entry {
        uint64_t key;
        uint32_t q0;
        uint32_t q1;
    };

    int32_t at(size_t abs, size_t end, const int32_t* draft_buf) const;
    static uint64_t mix_key(uint64_t h, uint32_t n);

    int draft_suffix(int budget, int32_t* out, int& score) const;
    int draft_cycle(int budget, int32_t* out, int& score) const;
    int draft_table(int budget, int32_t* out, int& score) const;

    std::vector<int32_t> ring_;
    size_t mask_{0};
    size_t fed_{0};
    size_t count_{0};
    size_t ring_start_{0};
    std::array<uint64_t, 17> roll_{};

    std::vector<Entry> table_;
    size_t table_mask_{0};

    std::function<std::string_view(int32_t)> decode_;
    std::function<bool(std::string_view, std::vector<int32_t>&)> encode_;

    float ema_[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    int level_{0};
    int ok_streak_{0};
    int fail_streak_{0};
    int min_match_{4};
    int cycle_min_evidence_{6};
    int table_min_items_{3};
    mutable int table_period_{0};

    mutable int32_t scratch_a_[kMaxDraft];
    mutable int32_t scratch_b_[kMaxDraft];
    mutable int32_t table_best_[kMaxDraft];
    mutable std::string text_;
    mutable std::string pred_text_;
    mutable std::string expected_;
    mutable std::vector<size_t> tok_off_;
    mutable std::vector<int32_t> enc_scratch_;
};

// Lightweight hash-map suffix drafter (no virtual dispatch).
class SuffixDrafter final {
public:
    static constexpr uint32_t kGram = 4;

    void clear();
    uint32_t draft(std::span<const int32_t> history, int32_t anchor, std::span<int32_t> out);
    void report(uint32_t drafted, uint32_t accepted);

private:
    std::unordered_map<uint64_t, uint32_t> next_;
    size_t indexed_{0};
    uint32_t min_match_{kGram};
};
static_assert(LookupDrafterConcept<SuffixDrafter>);

// Concrete zero-virtual incremental adapter around LookupDrafter (replaces virtual TokenLookupDrafter).
class LookupDrafterAdapter final {
public:
    explicit LookupDrafterAdapter(size_t ring_capacity = 65536, size_t table_capacity = 262144)
        : inner_(ring_capacity, table_capacity) {}

    LookupDrafter& inner() { return inner_; }
    const LookupDrafter& inner() const { return inner_; }

    void set_vocab_codec(std::function<std::string_view(int32_t)> decode,
                         std::function<bool(std::string_view, std::vector<int32_t>&)> encode) {
        inner_.set_vocab_codec(std::move(decode), std::move(encode));
    }
    bool has_vocab_codec() const { return inner_.has_vocab_codec(); }

    uint8_t last_strategy() const { return last_strategy_; }
    uint32_t last_match_score() const { return last_match_score_; }

    void clear() {
        inner_.reset();
        fed_ = 0;
        last_tok_ = 0;
        last_strategy_ = 0;
        last_match_score_ = 0u;
    }

    uint32_t draft(std::span<const int32_t> history, int32_t anchor, std::span<int32_t> out) {
        if (out.empty()) return 0;
        const size_t n = history.size();
        const bool diverged =
            (fed_ > n + 1) ||
            (fed_ == n + 1 && anchor != last_tok_) ||
            (fed_ > 0 && fed_ <= n && history[fed_ - 1] != last_tok_);
        if (diverged) {
            inner_.reset();
            fed_ = 0;
        }
        if (fed_ == 0) {
            if (n > 0) inner_.feed_prompt(history.data(), n);
            inner_.feed_token(anchor);
            fed_ = n + 1;
            last_tok_ = anchor;
        } else if (fed_ <= n) {
            for (size_t i = fed_; i < n; ++i) inner_.feed_token(history[i]);
            inner_.feed_token(anchor);
            fed_ = n + 1;
            last_tok_ = anchor;
        }
        const int cap = static_cast<int>(
            out.size() < static_cast<size_t>(LookupDrafter::kMaxDraft)
                ? out.size()
                : static_cast<size_t>(LookupDrafter::kMaxDraft));
        uint8_t strat = 0;
        int score = 0;
        const int k = inner_.draft(cap, out.data(), &strat, &score);
        last_strategy_ = strat;
        last_match_score_ = (k > 0 && score > 0) ? static_cast<uint32_t>(score) : 0u;
        return k > 0 ? static_cast<uint32_t>(k) : 0u;
    }

    void report(uint32_t drafted, uint32_t accepted) {
        inner_.record_outcome(static_cast<int>(drafted), static_cast<int>(accepted), last_strategy_);
    }

private:
    LookupDrafter inner_;
    size_t fed_{0};
    int32_t last_tok_{0};
    uint8_t last_strategy_{0};
    uint32_t last_match_score_{0u};
};
static_assert(LookupDrafterConcept<LookupDrafterAdapter>);

// Installs a precomputed Tekken token<->text codec on the adapter so LookupStrategy::kTable fires.
bool attach_tekken_vocab_codec(LookupDrafterAdapter& adapter,
                               const tokenizer::TiktokenTokenizer& tok,
                               std::string& err);
bool attach_tekken_vocab_codec(LookupDrafterAdapter& adapter,
                               const std::string& model_dir,
                               std::string& err);

// Mistral Tekken pins </s> at id 2 (serves as both EOS and EOT).
constexpr int32_t kTekkenStopTokenId = 2;

// Truncates a multi-token speculative emission at the first stop token (inclusive).
inline size_t truncate_emission_at_stop(std::vector<int32_t>& out, int32_t stop_id) {
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] == stop_id) {
            out.resize(i + 1);
            break;
        }
    }
    return out.size();
}

// Zero-VRAM O(1) amortized Online Suffix Automaton (SAM) over committed token history.
// Finds the exact longest repeated suffix of arbitrary length in O(1) amortized time.
class OnlineSam final {
public:
    OnlineSam() { clear(); }

    void clear();
    void reserve_for_tokens(size_t token_count);
    void extend(int32_t tok, int32_t pos);
    void index_range(const std::vector<int32_t>& history, size_t begin_idx, size_t end_idx);
    void rebuild(const std::vector<int32_t>& history);
    void shrink_if_large();

    bool query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    bool query_suffix_after(int32_t anchor_tok,
                            int32_t next_tok,
                            int32_t& out_match_pos,
                            uint32_t& out_match_len) const;

    size_t node_count() const { return nodes_.size(); }

private:
    struct State {
        int32_t link{-1};
        int32_t len{0};
        int32_t last_pos{-1};
        int32_t k0{-1}, v0{-1};
        int32_t k1{-1}, v1{-1};
        int32_t overflow{-1};
    };

    int32_t find_edge(int32_t state, int32_t tok) const;
    void set_edge(int32_t state, int32_t tok, int32_t dst);

    std::vector<State> nodes_;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> overflow_;
    int32_t last_{0};
};

// Cross-request 4-way set-associative suffix ring cache (~2.25 MiB lazily allocated).
// O(1) 4-way LRU lookup over windows 8 and 4, thread-safe, strictly lossless at T=0 and T>0.
// Toggle via EXTENSA_SUFFIX_CACHE=1/0 (default 1).
//
// Disk persistence via EXTENSA_SUFFIX_CACHE_PATH / --suffix-cache-path (binary format
// "EXSC0001" + version + model fingerprint + FNV64 checksum + ring contents; atomic
// tmp+rename write; warn-and-start-empty on mismatch/corrupt, never crash).
// Repo seeding via EXTENSA_SUFFIX_SEED_DIR / --suffix-seed-dir (scans source files,
// skips .git/build/node_modules/target/binaries/>256 KiB, caps at 2 MiB / <250 ms).
class CrossRequestSuffixCache {
public:
    static constexpr std::array<uint32_t, 2> kWindows{8u, 4u};
    static constexpr size_t kCapacity = 65536u;
    static constexpr size_t kMask = kCapacity - 1u;
    static constexpr int32_t kSentinel = -1;
    static constexpr size_t kSets = 16384u;
    static constexpr size_t kWays = 4u;
    static constexpr size_t kMatchFloor = 8u;
    static constexpr size_t kMatchLimit = 128u;
    static constexpr double kDecay = 0.9;
    static constexpr double kPriorHits = 1.0;
    static constexpr double kPriorMisses = 4.0;
    static constexpr double kMinProb = 0.01;
    static constexpr double kMaxProb = 0.97;

    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "kCapacity must be a power of 2");
    static_assert((kSets & (kSets - 1u)) == 0u, "kSets must be a power of 2");

    struct Proposal {
        uint32_t count{0u};
        uint32_t match_len{0u};
        int32_t window_idx{-1};
        float token_prob{0.0f};
        float expected_accepted{0.0f};
    };

    static bool env_enabled() {
        return extensa::env::parse_env_bool("EXTENSA_SUFFIX_CACHE", true);
    }

    // Disk persistence path (EXTENSA_SUFFIX_CACHE_PATH or --suffix-cache-path). Empty = disabled.
    static std::string env_cache_path() {
        return extensa::env::parse_env_string("EXTENSA_SUFFIX_CACHE_PATH");
    }

    // Repo/workspace seeding directory (EXTENSA_SUFFIX_SEED_DIR or --suffix-seed-dir). Empty = disabled.
    static std::string env_seed_dir() {
        return extensa::env::parse_env_string("EXTENSA_SUFFIX_SEED_DIR");
    }

    // Periodic save interval: save when dirty after this many record_output calls (0 = only on
    // explicit flush/shutdown). Default 64 requests, capped so disk I/O never stalls decode.
    static uint32_t env_save_interval() {
        return static_cast<uint32_t>(
            extensa::env::parse_env_i64("EXTENSA_SUFFIX_CACHE_SAVE_INTERVAL", 64, 0, 100000, /*clamp=*/true));
    }

    static double expected_accepted_for(double p, size_t count) noexcept {
        double sum = 0.0;
        double run = 1.0;
        for (size_t i = 0u; i < count; ++i) {
            run *= p;
            sum += run;
        }
        return sum;
    }

    void cache_env_setting();
    void set_enabled_override(int mode) noexcept;
    bool is_enabled() const noexcept;
    void clear();

    void record_output(const int32_t* tokens, size_t count);
    void record_output(const std::vector<int32_t>& tokens) {
        record_output(tokens.data(), tokens.size());
    }

    Proposal propose(const int32_t* context,
                     size_t length,
                     int32_t* out_tokens,
                     uint32_t max_out,
                     int32_t eos_id = -1,
                     int32_t eot_id = -1);

    void observe(const int32_t* committed, uint32_t committed_count);

    uint64_t total_recorded() const noexcept;
    uint64_t total_proposals() const noexcept;
    uint64_t total_accepted() const noexcept;

    // --- Disk persistence (implemented in suffix_cache_persist.cpp) ---
    void set_model_fingerprint(uint64_t fingerprint) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        model_fingerprint_ = fingerprint;
    }

    uint64_t model_fingerprint() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return model_fingerprint_;
    }

    bool save_to_file(const std::string& path, std::string& err);
    bool load_from_file(const std::string& path, std::string& err);

    bool is_dirty() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return dirty_;
    }

    void mark_clean() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        dirty_ = false;
        requests_since_save_ = 0u;
    }

    bool note_request_completed(uint32_t save_interval) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!dirty_) return false;
        ++requests_since_save_;
        return save_interval > 0u && requests_since_save_ >= save_interval;
    }

    void seed_tokens(const int32_t* tokens, size_t count);
    void seed_tokens(const std::vector<int32_t>& tokens) {
        seed_tokens(tokens.data(), tokens.size());
    }

    // SPEC-RL multi-slot shared rollout suffix cache hooks (n=K parallel rollouts sharing group_id).
    void record_group_tokens(uint32_t group_id, uint32_t slot_id, const int32_t* tokens, size_t count);
    Proposal propose_for_group(uint32_t group_id,
                               const int32_t* context,
                               size_t length,
                               int32_t* out_tokens,
                               uint32_t max_out,
                               int32_t eos_id = -1,
                               int32_t eot_id = -1);
    void clear_group(uint32_t group_id);

private:
    // Interleaved slots share ring space, but each has its own chain. A null link
    // is a hard boundary even when siblings alternate one token at a time.
    struct RolloutGroup {
        static constexpr uint16_t end = UINT16_MAX;
        struct Entry {
            int32_t token{kSentinel};
            uint32_t slot{};
            uint16_t prev{end}, next{end};
            uint32_t suffix_hash{};
        };
        std::array<Entry, 4096> ring{};  // 64 KiB per group
        uint32_t id{};
        uint16_t cursor{};
        uint64_t used{};
    };
    static constexpr size_t kMaxGroups = 64u;
    RolloutGroup* find_group_unlocked(uint32_t group_id) noexcept;
    // At most kMaxGroups live groups (4 MiB), least recently used evicted first.
    std::vector<std::unique_ptr<RolloutGroup>> groups_;
    uint64_t group_clock_{};

    struct HistoryTable {
        struct Slot {
            uint64_t key{0ull};
            uint64_t end1{0ull};
        };
        std::vector<Slot> slots;

        void ensure_allocated();
        void insert(uint64_t key, uint64_t end);
        uint64_t find(uint64_t key) const noexcept;
    };

    struct Estimate {
        double hits{0.0};
        double misses{0.0};
    };

    static uint64_t window_hash(const int32_t* tokens, uint32_t length) noexcept;
    static double compute_probability(double hits, double misses, size_t match) noexcept;
    bool is_enabled_unlocked() const noexcept;

    mutable std::mutex mu_;
    int enabled_override_{-1};
    int env_mode_{-1};
    std::vector<int32_t> ring_;
    uint64_t pos_{0ull};
    std::array<HistoryTable, kWindows.size()> tables_{};
    std::array<Estimate, kWindows.size()> estimates_{};
    std::vector<int32_t> last_proposal_;
    int32_t last_window_{-1};
    uint64_t total_recorded_{0ull};
    uint64_t total_proposals_{0ull};
    uint64_t total_accepted_{0ull};
    uint64_t model_fingerprint_{0ull};
    bool dirty_{false};
    uint32_t requests_since_save_{0u};
};

// Scan `dir` for source files (skipping .git/build/node_modules/target, binary files, and
// files > 256 KiB; capped at 2 MiB total / 4096 files / 250 ms wall-clock), tokenize them
// with `tokenizer`, and feed the token IDs into `cache` via seed_tokens(). Returns the
// number of files seeded, or -1 with `err` set on failure. Implemented in suffix_cache_persist.cpp.
int64_t seed_suffix_cache_from_directory(CrossRequestSuffixCache& cache,
                                          const extensa::tokenizer::TiktokenTokenizer& tokenizer,
                                          const std::string& dir,
                                          std::string& err);

}  // namespace extensa::kit
