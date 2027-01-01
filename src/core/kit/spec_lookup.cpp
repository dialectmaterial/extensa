#include "extensa/kit/spec_lookup.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>

namespace extensa::kit {
namespace {

size_t pow2_at_least(size_t n) {
  size_t p = 64;
  while (p < n) p <<= 1;
  return p;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_hex(char c) {
  return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
int hex_val(char c) {
  if (is_digit(c)) return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return c - 'A' + 10;
}
bool is_ws(char c) { return c == ' ' || c == '\t'; }

// One parsed field of a delimited-row item: either a verbatim text run or a numeric run
// (decimal / 0x-hex, optional sign, optional zero padding).
struct Field {
  bool numeric{false};
  size_t begin{0};  // byte range within the item body
  size_t end{0};
  int64_t value{0};
  int width{0};       // digit count (excluding sign and 0x prefix)
  bool hex{false};
  bool upper{false};   // hex digit case
  bool upper_x{false}; // 0X vs 0x prefix case
  bool pad{false};      // original run had leading zeros -> keep width when formatting
};

constexpr size_t kMaxFields = 24;

// Length of the numeric run starting at s[0], or 0 when s[0] does not start a number.
size_t scan_number(std::string_view s, Field& f) {
  size_t i = 0;
  bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
    if (i + 1 < s.size() && is_digit(s[i + 1])) {
      neg = s[i] == '-';
      ++i;
    } else {
      return 0;
    }
  }
  size_t digits_begin = i;
  f.hex = false;
  f.upper = false;
  f.upper_x = false;
  if (i + 2 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X') && is_hex(s[i + 2])) {
    f.hex = true;
    f.upper_x = s[i + 1] == 'X';
    i += 2;
    digits_begin = i;
    while (i < s.size() && is_hex(s[i])) ++i;
    for (size_t k = digits_begin; k < i; ++k) {
      if (s[k] >= 'A' && s[k] <= 'F') { f.upper = true; break; }
    }
  } else {
    if (i >= s.size() || !is_digit(s[i])) return 0;
    while (i < s.size() && is_digit(s[i])) ++i;
  }
  const size_t digits = i - digits_begin;
  if (digits == 0 || digits > 18) return 0;  // avoid int64 overflow
  f.width = static_cast<int>(digits);
  f.pad = digits > 1 && s[digits_begin] == '0';
  int64_t value = 0;
  if (f.hex) {
    for (size_t k = digits_begin; k < i; ++k) value = value * 16 + hex_val(s[k]);
  } else {
    for (size_t k = digits_begin; k < i; ++k) value = value * 10 + (s[k] - '0');
  }
  f.value = neg ? -value : value;
  return i;
}

// Splits an item body into alternating text / numeric fields. Returns the field count.
size_t parse_fields(std::string_view body, Field* fields, size_t max_fields) {
  size_t n = 0;
  size_t i = 0;
  while (i < body.size() && n < max_fields) {
    Field f;
    const size_t num_len = scan_number(body.substr(i), f);
    if (num_len > 0) {
      f.numeric = true;
      f.begin = i;
      f.end = i + num_len;
      fields[n++] = f;
      i += num_len;
    } else {
      size_t j = i + 1;
      while (j < body.size()) {
        Field probe;
        if (scan_number(body.substr(j), probe) > 0) break;
        ++j;
      }
      Field f2;
      f2.numeric = false;
      f2.begin = i;
      f2.end = j;
      fields[n++] = f2;
      i = j;
    }
  }
  return n;
}

// Appends the textual form of value, formatted like the prototype field (hex, case, padding).
void format_number(int64_t value, const Field& proto, std::string& out) {
  const bool neg = value < 0;
  uint64_t mag = neg ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
  char buf[24];
  int len = 0;
  if (proto.hex) {
    const char* digits = proto.upper ? "0123456789ABCDEF" : "0123456789abcdef";
    do {
      buf[len++] = digits[mag & 0xFull];
      mag >>= 4;
    } while (mag);
    if (proto.pad) while (len < proto.width) buf[len++] = '0';
    if (neg) out += '-';
    out += proto.upper_x ? "0X" : "0x";
    for (int k = len - 1; k >= 0; --k) out += buf[k];
  } else {
    do {
      buf[len++] = static_cast<char>('0' + (mag % 10));
      mag /= 10;
    } while (mag);
    if (proto.pad) while (len < proto.width) buf[len++] = '0';
    if (neg) out += '-';
    for (int k = len - 1; k >= 0; --k) out += buf[k];
  }
}

}  // namespace

LookupDrafter::LookupDrafter(size_t ring_capacity, size_t table_capacity) {
  const size_t rc = pow2_at_least(ring_capacity);
  const size_t tc = pow2_at_least(table_capacity);
  ring_.resize(rc);
  mask_ = rc - 1;
  table_.resize(tc);
  table_mask_ = tc - 1;
  text_.reserve(4096);
  pred_text_.reserve(4096);
  expected_.reserve(4096);
  tok_off_.reserve(256);
  enc_scratch_.reserve(8192);
  reset();
}

void LookupDrafter::reset() {
  fed_ = 0;
  count_ = 0;
  ring_start_ = 0;
  roll_.fill(0);
  std::memset(table_.data(), 0xFF, table_.size() * sizeof(Entry));  // q0 = q1 = kInvalidPos
  level_ = 0;
  ok_streak_ = 0;
  fail_streak_ = 0;
  ema_[0] = ema_[1] = ema_[2] = ema_[3] = 0.25f;
  min_match_ = 4;
  cycle_min_evidence_ = 6;
  table_min_items_ = 3;
  table_period_ = 0;
}

void LookupDrafter::feed_prompt(const int32_t* tokens, size_t n) {
  reset();
  if (!tokens || n == 0) return;
  const size_t skip = n > ring_.size() ? n - ring_.size() : 0;
  for (size_t i = skip; i < n; ++i) feed_token(tokens[i]);
}

void LookupDrafter::feed_token(int32_t tok) {
  const size_t p = fed_++;
  ring_[p & mask_] = tok;
  if (count_ < ring_.size()) ++count_;
  ring_start_ = fed_ - count_;
  for (int n = 16; n >= 2; --n) roll_[n] = roll_[n - 1] * kHashBase + static_cast<uint32_t>(tok);
  roll_[1] = static_cast<uint32_t>(tok);
  const uint32_t next_pos = static_cast<uint32_t>(fed_);
  for (int n = 3; n <= 16; ++n) {
    if (count_ < static_cast<size_t>(n)) continue;  // n-gram not fully retained yet
    const uint64_t key = mix_key(roll_[n], static_cast<uint32_t>(n));
    Entry& e = table_[static_cast<size_t>(key & table_mask_)];
    if (e.q0 != kInvalidPos && e.key == key) {
      e.q1 = e.q0;
      e.q0 = next_pos;
    } else {
      e.key = key;
      e.q0 = next_pos;
      e.q1 = kInvalidPos;
    }
  }
}

void LookupDrafter::set_vocab_codec(std::function<std::string_view(int32_t)> decode,
                                    std::function<bool(std::string_view, std::vector<int32_t>&)> encode) {
  decode_ = std::move(decode);
  encode_ = std::move(encode);
}

uint64_t LookupDrafter::mix_key(uint64_t h, uint32_t n) {
  h ^= static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ull;
  h ^= h >> 27;
  h *= 0x94D049BB133111EBull;
  h ^= h >> 31;
  return h;
}

int32_t LookupDrafter::at(size_t abs, size_t end, const int32_t* draft_buf) const {
  return abs < end ? ring_[abs & mask_] : draft_buf[abs - end];
}

int LookupDrafter::draft(int max_draft, int32_t* out_tokens, uint8_t* out_strategy,
                         int* out_score) const {
  if (out_strategy) *out_strategy = static_cast<uint8_t>(LookupStrategy::kNone);
  if (out_score) *out_score = 0;
  if (!out_tokens || max_draft <= 0 || count_ < 3) return 0;
  const int cap = std::min(max_draft, kMaxDraft);
  const int budget = std::min(cap, kBudget[level_]);
  if (budget <= 0) return 0;

  int best_count = 0;
  int best_score = -1;
  uint8_t best_strategy = 0;

  int score = 0;
  int c = draft_suffix(budget, scratch_a_, score);
  if (c > 0) {
    best_count = c;
    best_score = score;
    best_strategy = static_cast<uint8_t>(LookupStrategy::kSuffix);
  }
  // Cycle detection is cheap, so it always runs and can outrank the suffix match on evidence.
  c = draft_cycle(budget, scratch_b_, score);
  if (c > 0 && (best_count == 0 || score > best_score || (score == best_score && c > best_count))) {
    std::memcpy(scratch_a_, scratch_b_, sizeof(int32_t) * static_cast<size_t>(c));
    best_count = c;
    best_score = score;
    best_strategy = static_cast<uint8_t>(LookupStrategy::kCycle);
  }
  // The table strategy decodes text, so it only runs while the evidence so far is not maximal.
  if (decode_ && encode_ && best_score < kMaxMatch) {
    c = draft_table(budget, scratch_b_, score);
    if (c > 0 && (best_count == 0 || score > best_score || (score == best_score && c > best_count))) {
      std::memcpy(scratch_a_, scratch_b_, sizeof(int32_t) * static_cast<size_t>(c));
      best_count = c;
      best_score = score;
      best_strategy = static_cast<uint8_t>(LookupStrategy::kTable);
    }
  }
  if (best_count > 0) {
    std::memcpy(out_tokens, scratch_a_, sizeof(int32_t) * static_cast<size_t>(best_count));
    if (out_strategy) *out_strategy = best_strategy;
    if (out_score) *out_score = best_score;
  }
  return best_count;
}

void LookupDrafter::record_outcome(int proposed, int accepted, uint8_t strategy) {
  if (proposed <= 0) return;
  accepted = std::clamp(accepted, 0, proposed);
  const float ratio = static_cast<float>(accepted) / static_cast<float>(proposed);
  if (strategy >= 1 && strategy <= 3) ema_[strategy] = ema_[strategy] * 0.75f + ratio * 0.25f;
  if (accepted == proposed) {
    fail_streak_ = 0;
    min_match_ = std::max(3, min_match_ - 1);
    cycle_min_evidence_ = std::max(4, cycle_min_evidence_ - 2);
    table_min_items_ = std::max(2, table_min_items_ - 1);
    // Fast ramp: 4 -> 16 after 1 full accept, 16 -> 31 after 2 more. Structured streams
    // reach the full B=32 verify window in 3 accepts instead of the old 6.
    ++ok_streak_;
    const int threshold = (level_ == 0 ? 1 : 2);
    if (ok_streak_ >= threshold && level_ < 2) {
      ++level_;
      ok_streak_ = 0;
    }
  } else if (accepted == 0) {
    ok_streak_ = 0;
    min_match_ = std::min(min_match_ * 2, 16);
    cycle_min_evidence_ = std::min(cycle_min_evidence_ * 2, 64);
    table_min_items_ = std::min(table_min_items_ + 1, 6);
    table_period_ = 0;  // pattern broke; re-detect the stride
    if (++fail_streak_ >= 2 && level_ > 0) {
      --level_;
      fail_streak_ = 0;
    }
  } else if (ratio >= 0.7f) {
    // Boundary mismatch: most of the draft verified (e.g. 30/31 tokens, the last row
    // crossing a pattern boundary). Don't throttle the budget or reset the ok streak;
    // the pattern clearly still holds. Just cool the evidence thresholds slightly.
    fail_streak_ = 0;
  } else if (ratio < 0.35f) {
    // Severe mismatch (>65% of the verify window wasted): step the budget down after
    // two consecutive poor rounds so we do not stay pinned at B=32 on a broken pattern.
    ok_streak_ = 0;
    min_match_ = std::min(min_match_ + 2, 16);
    table_period_ = 0;
    if (++fail_streak_ >= 2 && level_ > 0) {
      --level_;
      fail_streak_ = 0;
    }
  } else {
    ok_streak_ = 0;
    fail_streak_ = 0;
    if (ratio < 0.5f) min_match_ = std::min(min_match_ + 2, 16);
  }
}

float LookupDrafter::strategy_ema(uint8_t strategy) const {
  return strategy <= 3 ? ema_[strategy] : 0.0f;
}

// Strategy 1: exact suffix match. Hashes the current tail at every length n = 16..3 (longest
// first), verifies candidates token-by-token, extends the match backwards for confidence, then
// copies what followed the earlier occurrence. Chaining re-looks-up the tail including already
// drafted tokens, so a match that continues into recently generated tokens extends across the
// full budget within one call.
int LookupDrafter::draft_suffix(int budget, int32_t* out, int& score) const {
  score = 0;
  const size_t E = fed_;
  if (count_ < 3 || budget <= 0) return 0;
  size_t V = E;  // virtual end: real context + tokens drafted so far (V == E + k)
  int k = 0;
  int best_m_seen = 0;
  while (k < budget) {
    int best_m = 0;
    size_t best_q = 0;
    const size_t max_n = std::min<size_t>(16, V - ring_start_);
    for (size_t n = max_n; n >= 3; --n) {
      uint64_t h = 0;
      for (size_t i = V - n; i < V; ++i) h = h * kHashBase + static_cast<uint32_t>(at(i, E, out));
      const uint64_t key = mix_key(h, static_cast<uint32_t>(n));
      const Entry& e = table_[static_cast<size_t>(key & table_mask_)];
      if (e.q0 == kInvalidPos || e.key != key) continue;
      for (int wi = 0; wi < 2; ++wi) {
        const uint32_t q = wi == 0 ? e.q0 : e.q1;
        if (q == kInvalidPos || static_cast<size_t>(q) >= V) continue;  // self-match
        if (static_cast<size_t>(q) < ring_start_ + n) continue;         // occurrence evicted
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
          if (at(V - n + i, E, out) != at(static_cast<size_t>(q) - n + i, E, out)) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        size_t m = n;
        while (m < static_cast<size_t>(kMaxMatch) && m + 1 <= V - ring_start_ &&
               m + 1 <= static_cast<size_t>(q) - ring_start_ &&
               at(V - m - 1, E, out) == at(static_cast<size_t>(q) - m - 1, E, out)) {
          ++m;
        }
        if (static_cast<int>(m) > best_m ||
            (static_cast<int>(m) == best_m && static_cast<size_t>(q) > best_q)) {
          best_m = static_cast<int>(m);
          best_q = q;
        }
      }
    }
    if (best_m < min_match_) break;
    best_m_seen = std::max(best_m_seen, best_m);
    const size_t avail = V - best_q;
    const size_t take = std::min(avail, static_cast<size_t>(budget - k));
    for (size_t j = 0; j < take; ++j) out[k + static_cast<int>(j)] = at(best_q + j, E, out);
    k += static_cast<int>(take);
    V += take;
  }
  score = best_m_seen;
  return k;
}

// Strategy 2: periodic cycle detector. Finds a period P in [2, 128] whose block repeats at
// least twice consecutively at the tail, then projects the cycle forward. Evidence counting
// saturates at kCycleEvidenceCap tokens so highly periodic contexts stay cheap.
int LookupDrafter::draft_cycle(int budget, int32_t* out, int& score) const {
  score = 0;
  const size_t E = fed_;
  const size_t avail = E - ring_start_;
  if (avail < 4 || budget <= 0) return 0;
  const size_t max_p = std::min<size_t>(kMaxPeriod, avail / 2);
  constexpr int kCycleEvidenceCap = 128;
  size_t best_p = 0;
  int best_score = 0;
  for (size_t p = 2; p <= max_p; ++p) {
    int reps = 1;
    while (reps < 64 && reps * static_cast<int>(p) < kCycleEvidenceCap &&
           static_cast<size_t>(reps + 1) * p <= avail) {
      const size_t a = E - static_cast<size_t>(reps + 1) * p;
      const size_t b = E - static_cast<size_t>(reps) * p;
      bool eq = true;
      for (size_t i = 0; i < p; ++i) {
        if (ring_[(a + i) & mask_] != ring_[(b + i) & mask_]) {
          eq = false;
          break;
        }
      }
      if (!eq) break;
      ++reps;
    }
    const int evidence = reps * static_cast<int>(p);
    if (reps >= 2 && evidence >= cycle_min_evidence_ && evidence > best_score) {
      best_score = evidence;
      best_p = p;
    }
  }
  if (best_p == 0) return 0;
  score = best_score;
  for (int j = 0; j < budget; ++j) {
    out[j] = ring_[(E - best_p + static_cast<size_t>(j) % best_p) & mask_];
  }
  return budget;
}

// Strategy 3: periodic row-stride column template + numeric/alpha step predictor.
// Decodes a bounded window of recent tokens, splits it into items by a consistent separator
// (newline, comma, pipe, semicolon, plus the following whitespace), and probes row strides
// P in {1,2,3,4,5,6,8}: row r is compared against rows r-P and r-2P; the smallest P where
// all non-numeric fields match exactly and every numeric column steps by a constant delta
// (delta = val(r-P) - val(r-2P)) wins. P=1 catches adjacent-row arithmetic tables
// ("1 7\n2 14\n3 21"); P=4 catches JSON arrays whose categorical columns cycle with
// period 4 ("category": alpha/beta/gamma/delta, "active": false/true) while "id" and
// "value" step by +4/+28 per stride. The projection chains multiple rows forward through
// a closed-form stride formula until the draft budget (up to 31 tokens) is filled.
// No codec -> no candidate.
int LookupDrafter::draft_table(int budget, int32_t* out, int& score) const {
  score = 0;
  if (!decode_ || !encode_ || budget <= 0 || count_ < 8) return 0;
  const size_t E = fed_;

  // Decode a bounded window of recent tokens into text_ (tok_off_[t] = byte offset of token t).
  // Sized for the largest period: 2*8+1 = 17 complete rows plus the current partial row.
  // When a period is already known (table_period_), a smaller window suffices.
  const size_t max_toks = std::min<size_t>(count_, table_period_ > 0 ? 256 : 384);
  text_.clear();
  tok_off_.clear();
  size_t actual_start = E - max_toks;
  for (size_t i = E - max_toks; i < E; ++i) {
    const std::string_view piece = decode_(ring_[i & mask_]);
    if (text_.size() + piece.size() > 6144) {
      actual_start = i;
      break;
    }
    tok_off_.push_back(text_.size());
    text_.append(piece.data(), piece.size());
  }
  if (tok_off_.size() < 4) return 0;
  tok_off_.push_back(text_.size());
  if (text_.find_first_of("\n,|;") == std::string::npos) return 0;

  int best_count = 0;
  int best_score = 0;
  int best_period = 0;

  for (const char sep : {'\n', ',', '|', ';'}) {
    if (text_.find(sep) == std::string::npos) continue;

    // Separator positions; keep only the most recent 128 when there are many.
    size_t sep_pos[128];
    int n_seps = 0;
    for (size_t p = 0; p < text_.size(); ++p) {
      if (text_[p] != sep) continue;
      if (n_seps == 128) {
        std::memmove(sep_pos, sep_pos + 1, 127 * sizeof(size_t));
        n_seps = 127;
      }
      sep_pos[n_seps++] = p;
    }
    if (n_seps < 1) continue;
    const int m = n_seps;  // items 0..m; item m is the current (possibly partial) item

    // Item byte ranges with leading whitespace split off.
    struct Item {
      size_t ws_begin;
      size_t body_begin;
      size_t body_end;
    };
    Item items[130];
    for (int i = 0; i <= m; ++i) {
      const size_t begin = i == 0 ? 0 : sep_pos[i - 1] + 1;
      const size_t end = i < m ? sep_pos[i] : text_.size();
      size_t ws = begin;
      while (ws < end && is_ws(text_[ws])) ++ws;
      items[i].ws_begin = begin;
      items[i].body_begin = ws;
      items[i].body_end = end;
    }
    // All boundaries must use the identical separator string.
    const size_t sep_len = items[1].body_begin - sep_pos[0];
    bool sep_ok = sep_len >= 1;
    for (int i = 2; i <= m && sep_ok; ++i) {
      if (items[i].body_begin - sep_pos[i - 1] != sep_len ||
          text_.compare(sep_pos[i - 1], sep_len, text_, sep_pos[0], sep_len) != 0) {
        sep_ok = false;
      }
    }
    if (!sep_ok) continue;
    const std::string_view sep_str(text_.data() + sep_pos[0], sep_len);
    const std::string_view sep_ws = sep_str.substr(1);

    const bool covering = actual_start == ring_start_;
    const int first_complete = covering ? 0 : 1;
    const int n_complete = m - first_complete;
    if (n_complete < 1) continue;

    // Parse the last up-to-(2*kTableMaxPeriod+1) complete items plus the current item.
    // Parsed index t = 0 is the MOST RECENT complete item (items[m-1]).
    constexpr int kMaxParsed = 2 * kTableMaxPeriod + 2;  // 18
    Field fld[kMaxParsed][kMaxFields];
    int nfld[kMaxParsed];
    std::string_view bodies[kMaxParsed];
    const int parsed_complete = std::min(kMaxParsed - 1, n_complete);
    for (int t = 0; t < parsed_complete; ++t) {
      const Item& it = items[m - 1 - t];
      bodies[t] = std::string_view(text_.data() + it.body_begin, it.body_end - it.body_begin);
      nfld[t] = static_cast<int>(parse_fields(bodies[t], fld[t], kMaxFields));
    }
    const Item& cur_item = items[m];
    const std::string_view cur_body(text_.data() + cur_item.body_begin,
                                    cur_item.body_end - cur_item.body_begin);
    const std::string_view cur_ws(text_.data() + cur_item.ws_begin,
                                  cur_item.body_begin - cur_item.ws_begin);
    const bool cur_empty = cur_body.empty();
    Field cur_fld[kMaxFields];
    int cur_nfld = 0;
    if (!cur_empty) cur_nfld = static_cast<int>(parse_fields(cur_body, cur_fld, kMaxFields));

    // Try each period P. If a previous draft succeeded at some period, try that one first.
    int order[kTableNumPeriods];
    int n_order = 0;
    if (table_period_ > 0) {
      for (int pi = 0; pi < kTableNumPeriods; ++pi) {
        if (kTablePeriods[pi] == table_period_) { order[n_order++] = pi; break; }
      }
    }
    for (int pi = 0; pi < kTableNumPeriods; ++pi) {
      bool dup = false;
      for (int k = 0; k < n_order; ++k) {
        if (order[k] == pi) { dup = true; break; }
      }
      if (!dup) order[n_order++] = pi;
    }

    for (int oi = 0; oi < n_order; ++oi) {
      const int P = kTablePeriods[order[oi]];
      if (parsed_complete < P) continue;  // need at least P complete rows for templates
      const int best_before_period = best_count;

      // Set B (history-only points: hist[0], hist[P], hist[2P]) is always safe: the delta
      // comes from complete rows only. Set A (cur as the most-recent point) is a fallback
      // tried ONLY when set B produced no draft for THIS period: using a possibly-partial
      // cur row for delta computation would corrupt the step (e.g. "22 15" parsed as value
      // 15 instead of 154). Set A is still needed for thin-history cases (2-row prompts)
      // and for patterns where older history rows diverge (e.g. a header before an alpha
      // sequence).
      for (int set = 0; set < 2; ++set) {
        // set 0 = history-only (safe, tried first); set 1 = cur-as-point (fallback only)
        const bool cur_as_point = (set == 1);
        if (cur_as_point && cur_empty) continue;
        // Skip the cur-as-point fallback when the safe set already produced a draft.
        if (cur_as_point && best_count > best_before_period) break;

        // Build the full point list for this set.
        int pt_hist[4];  // hist index, -1 = current item
        int n_pts = 0;
        if (cur_as_point) {
          pt_hist[n_pts++] = -1;
          for (int k = 1; k <= 3 && n_pts < 4; ++k) {
            const int hidx = k * P - 1;
            if (hidx >= parsed_complete) break;
            pt_hist[n_pts++] = hidx;
          }
        } else {
          for (int k = 0; k <= 3 && n_pts < 4; ++k) {
            const int hidx = k * P;
            if (hidx >= parsed_complete) break;
            pt_hist[n_pts++] = hidx;
          }
        }
        if (n_pts < 2) continue;

        // Try using the last np_used points, from most to fewest (minimum 2).
        for (int np_used = n_pts; np_used >= 2; --np_used) {
          // Resolve field data for the used points.
          const Field* pt_fld[4];
          int pt_nfld[4];
          std::string_view pt_body[4];
          for (int j = 0; j < np_used; ++j) {
            const int h = pt_hist[j];
            if (h == -1) {
              pt_fld[j] = cur_fld; pt_nfld[j] = cur_nfld; pt_body[j] = cur_body;
            } else {
              pt_fld[j] = fld[h]; pt_nfld[j] = nfld[h]; pt_body[j] = bodies[h];
            }
          }

          // --- Consistency check across the used points ---
          const int nfields = pt_nfld[0];
          if (nfields == 0) continue;
          bool consistent = true;
          for (int j = 1; j < np_used && consistent; ++j) {
            if (pt_nfld[j] != nfields) { consistent = false; break; }
            for (int f = 0; f < nfields; ++f) {
              if (pt_fld[j][f].numeric != pt_fld[0][f].numeric) { consistent = false; break; }
            }
          }
          if (!consistent) continue;

          int64_t delta[kMaxFields] = {};
          int n_step = 0;
          for (int f = 0; f < nfields && consistent; ++f) {
            if (!pt_fld[0][f].numeric) {
              const std::string_view t0 = pt_body[0].substr(pt_fld[0][f].begin,
                                                            pt_fld[0][f].end - pt_fld[0][f].begin);
              for (int j = 1; j < np_used && consistent; ++j) {
                const std::string_view tj = pt_body[j].substr(
                    pt_fld[j][f].begin, pt_fld[j][f].end - pt_fld[j][f].begin);
                if (t0 != tj) consistent = false;
              }
            } else {
              int64_t d = 0;
              for (int j = 1; j < np_used && consistent; ++j) {
                const int64_t dj = pt_fld[j - 1][f].value - pt_fld[j][f].value;
                if (j == 1) d = dj;
                else if (dj != d) consistent = false;
              }
              if (consistent) { delta[f] = d; if (d != 0) ++n_step; }
            }
          }

          // Alpha-step mode (P=1 only): a single letter steps through the alphabet.
          int mode = n_step > 0 ? 1 : 0;
          int alpha_pos = -1;
          int64_t alpha_delta = 0;
          if (mode == 0 && P == 1 && np_used >= 2) {
            const size_t L = pt_body[0].size();
            bool lengths_ok = L > 0 && L <= 128;
            for (int j = 1; j < np_used && lengths_ok; ++j) lengths_ok = pt_body[j].size() == L;
            if (lengths_ok) {
              int diffs = 0;
              for (size_t i = 0; i < L && diffs <= 1; ++i) {
                bool same = true;
                for (int j = 1; j < np_used; ++j) {
                  if (pt_body[j][i] != pt_body[0][i]) { same = false; break; }
                }
                if (!same) { ++diffs; alpha_pos = static_cast<int>(i); }
              }
              if (diffs == 1) {
                const char c0 = pt_body[0][alpha_pos];
                const bool lower = c0 >= 'a' && c0 <= 'z';
                const bool upper = c0 >= 'A' && c0 <= 'Z';
                if (lower || upper) {
                  // pt_body[0] is the NEWEST point, pt_body[1] is older.
                  // Forward step = newest - older.
                  const int64_t d = c0 - static_cast<int64_t>(pt_body[1][alpha_pos]);
                  bool step_ok = d != 0;
                  for (int j = 2; j < np_used && step_ok; ++j) {
                    const char c = pt_body[j][alpha_pos];
                    const bool case_ok = lower ? (c >= 'a' && c <= 'z') : (c >= 'A' && c <= 'Z');
                    // Verify: newer - older == d for each consecutive pair.
                    if (!case_ok || static_cast<int64_t>(pt_body[j - 1][alpha_pos]) -
                            static_cast<int64_t>(c) != d) {
                      step_ok = false;
                    }
                  }
                  if (step_ok) { mode = 2; alpha_delta = d; }
                  else alpha_pos = -1;
                } else alpha_pos = -1;
              } else alpha_pos = -1;
            }
          }
          if (mode == 0) continue;

          // Item-count gate.
          const int cur_is_point = cur_as_point ? 1 : 0;
          const int total = (np_used - 1) * P + 1 + (cur_empty || cur_is_point ? 0 : 1);
          if (total < table_min_items_) continue;

          // --- Build the prediction ---
          // Template for the row at offset t (t=0 is items[m]): the row P positions back.
          // Closed form: template hist index = ((P-1-t) % P + P) % P, numeric cycle = t/P + 1.
          // When cur is a confirmed point (set A), items[m] is done; predict from t=1.

          pred_text_.clear();
          int start_t = 0;
          bool pred_ok = true;

          if (cur_empty) {
            if (cur_ws.size() > sep_ws.size() || sep_ws.substr(0, cur_ws.size()) != cur_ws) {
              pred_ok = false;
            } else {
              pred_text_.append(sep_ws.substr(cur_ws.size()));
            }
            start_t = 0;
          } else if (cur_as_point) {
            // Cur is a confirmed complete row; predict the next row after the separator.
            if (cur_ws != sep_ws) { pred_ok = false; }
            else {
              pred_text_.append(sep_str.data(), sep_str.size());
              start_t = 1;
            }
          } else {
            // Cur is partial (or complete but not used as a point). Build the expected
            // full text of items[m] and check cur_body against it.
            if (cur_ws != sep_ws) { pred_ok = false; }
            else {
              expected_.clear();
              const int src = P - 1;  // template for items[m] is hist[P-1]
              for (int f = 0; f < nfields; ++f) {
                if (fld[src][f].numeric) {
                  format_number(fld[src][f].value + delta[f], fld[src][f], expected_);
                } else {
                  expected_.append(bodies[src].substr(fld[src][f].begin,
                                                      fld[src][f].end - fld[src][f].begin));
                }
              }
              if (expected_.size() < cur_body.size() ||
                  expected_.compare(0, cur_body.size(), cur_body) != 0) {
                pred_ok = false;
              } else if (expected_.size() == cur_body.size()) {
                pred_text_.append(sep_str.data(), sep_str.size());
                start_t = 1;
              } else {
                pred_text_.append(expected_, cur_body.size(), std::string::npos);
                pred_text_.append(sep_str.data(), sep_str.size());
                start_t = 1;
              }
            }
          }
          if (!pred_ok) continue;

          // --- Chain predictions from start_t until the text limit ---
          // Text limit scales with the budget: ~24 bytes per token is a safe upper bound
          // for any real tokenizer (most tokens are 1-8 bytes).
          const size_t text_limit = static_cast<size_t>(budget) * 24 + 64;
          bool projected = false;
          for (int t = start_t; t < 40 && pred_text_.size() < text_limit; ++t) {
            if (t > start_t) pred_text_.append(sep_str.data(), sep_str.size());
            const size_t row_start = pred_text_.size();
            if (mode == 2) {
              // Alpha mode: copy the most recent point row and step the differing letter.
              pred_text_.append(pt_body[0].data(), pt_body[0].size());
              const char c0 = pt_body[0][alpha_pos];
              const bool lower = c0 >= 'a' && c0 <= 'z';
              const int64_t steps = (t - start_t + 1);
              const char nc = static_cast<char>(
                  static_cast<int64_t>(pt_body[0][alpha_pos]) + alpha_delta * steps);
              if (lower ? !(nc >= 'a' && nc <= 'z') : !(nc >= 'A' && nc <= 'Z')) {
                pred_text_.resize(row_start);
                break;
              }
              pred_text_[row_start + static_cast<size_t>(alpha_pos)] = nc;
            } else {
              const int src = ((P - 1 - t) % P + P) % P;
              const int64_t cycle = t / P + 1;
              for (int f = 0; f < nfields; ++f) {
                if (fld[src][f].numeric) {
                  format_number(fld[src][f].value + cycle * delta[f], fld[src][f], pred_text_);
                } else {
                  pred_text_.append(bodies[src].substr(fld[src][f].begin,
                                                       fld[src][f].end - fld[src][f].begin));
                }
              }
            }
            if (pred_text_.size() == row_start) break;
            projected = true;
          }
          if (!projected || pred_text_.empty()) continue;

          // --- Encode and score ---
          enc_scratch_.clear();
          if (!encode_(pred_text_, enc_scratch_) || enc_scratch_.empty()) continue;
          const int c = std::min(static_cast<int>(enc_scratch_.size()), budget);

          // Evidence: tokens from the oldest used point to the context end, plus a
          // bonus for more verification points (stronger evidence).
          int oldest_hist = 0;
          for (int j = 0; j < np_used; ++j) {
            if (pt_hist[j] > oldest_hist) oldest_hist = pt_hist[j];
          }
          const Item& oldest = items[m - 1 - oldest_hist];
          size_t tk = 0;
          while (tk + 1 < tok_off_.size() && tok_off_[tk + 1] <= oldest.body_begin) ++tk;
          const int ev = static_cast<int>(E - (actual_start + tk)) + np_used * 8 + P * 2;

          if (c > best_count || (c == best_count && ev > best_score)) {
            best_count = c;
            best_score = ev;
            best_period = P;
            std::memcpy(table_best_, enc_scratch_.data(),
                        sizeof(int32_t) * static_cast<size_t>(c));
          }
          break;  // largest np_used that works wins for this (set, P); don't try smaller
        }  // np_used loop
        if (best_count >= budget) break;  // early exit: budget filled
      }  // set loop
      if (best_count >= budget) break;
    }  // period loop
    if (best_count >= budget) break;
  }  // separator loop

  if (best_count > 0) {
    std::memcpy(out, table_best_, sizeof(int32_t) * static_cast<size_t>(best_count));
    score = best_score;
    table_period_ = best_period;  // mutable: fast-path hint for the next draft
  }
  return best_count;
}

namespace {

// Precomputed Tekken token<->text tables behind the LookupDrafter vocab codec. Built once at
// attach time; the hot path only reads them, so draft() stays allocation-free.
struct TekkenCodecState {
  // decode: token id -> byte range in blob_.
  std::string blob_;
  std::vector<uint32_t> off_;  // off_.size() == vocab + 1

  // encode: greedy longest-match trie over the base-vocab pieces (special tokens excluded so
  // the drafter never proposes them). One node's edges are contiguous and sorted by byte.
  struct Edge {
    uint8_t byte;
    uint32_t child;
  };
  struct Node {
    uint32_t first_edge;
    uint32_t num_edges;
    int32_t token_id;  // -1 when the prefix is not a vocab piece
  };
  std::vector<Edge> edges_;
  std::vector<Node> nodes_;

  // Exact tokenization of every 1-3 digit chunk. Tekken's pre-tokenizer splits digit runs into
  // groups of three from the right and each group is an isolated piece, so a chunk's isolated
  // encoding is exactly its in-context encoding.
  std::vector<int32_t> digit_seqs_;
  std::vector<uint32_t> digit_off_;  // 1 + 10 + 100 + 1000 + 1 entries

  static constexpr size_t kMaxWalk = 64;

  std::string_view decode(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) + 1 >= off_.size()) return {};
    const size_t u = static_cast<size_t>(id);
    return std::string_view(blob_.data() + off_[u], off_[u + 1] - off_[u]);
  }

  void append_digit_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    int value = 0;
    for (char c : chunk) value = value * 10 + (c - '0');
    const size_t base = chunk.size() == 1 ? 0 : (chunk.size() == 2 ? 10 : 110);
    const size_t idx = base + static_cast<size_t>(value);
    out.insert(out.end(), digit_seqs_.begin() + digit_off_[idx],
               digit_seqs_.begin() + digit_off_[idx + 1]);
  }

  // Greedy longest-match encoding. ASCII digit runs go through the precomputed chunk table
  // (exact Tekken digit splitting); everything else walks the vocab trie. Appends to out and
  // returns false only when no piece matches (unreachable: all 256 single bytes are pieces).
  bool encode(std::string_view text, std::vector<int32_t>& out) const {
    size_t pos = 0;
    while (pos < text.size()) {
      const char c = text[pos];
      if (c >= '0' && c <= '9') {
        size_t end = pos + 1;
        while (end < text.size() && text[end] >= '0' && text[end] <= '9') ++end;
        size_t group = (end - pos) % 3;
        if (group == 0) group = 3;
        for (size_t p = pos; p < end; p += group, group = 3)
          append_digit_chunk(text.substr(p, group), out);
        pos = end;
        continue;
      }
      uint32_t node = 0;
      size_t best_len = 0;
      int32_t best_tok = -1;
      const size_t max_len = std::min(kMaxWalk, text.size() - pos);
      for (size_t len = 1; len <= max_len; ++len) {
        const Node& nd = nodes_[node];
        const uint8_t want = static_cast<uint8_t>(text[pos + len - 1]);
        uint32_t lo = nd.first_edge, hi = nd.first_edge + nd.num_edges;
        while (lo < hi) {
          const uint32_t mid = lo + (hi - lo) / 2;
          if (edges_[mid].byte < want)
            lo = mid + 1;
          else
            hi = mid;
        }
        if (lo >= nd.first_edge + nd.num_edges || edges_[lo].byte != want) break;
        node = edges_[lo].child;
        if (nodes_[node].token_id >= 0) {
          best_len = len;
          best_tok = nodes_[node].token_id;
        }
      }
      if (best_len == 0) return false;
      out.push_back(best_tok);
      pos += best_len;
    }
    return true;
  }
};

bool build_tekken_codec(const tokenizer::TiktokenTokenizer& tok, TekkenCodecState& st,
                        std::string& err) {
  if (tok.kind() != tokenizer::TokenizerKind::MistralTekken) {
    err = "lookup drafter vocab codec requires a Mistral Tekken tokenizer";
    return false;
  }
  const size_t vocab = tok.vocab_size();
  const int32_t specials = tok.chat_format().num_leading_specials;
  const size_t num_special = specials > 0 ? static_cast<size_t>(specials) : 0;
  if (num_special >= vocab) {
    err = "tekken vocab has no base pieces";
    return false;
  }

  // decode table (blob_ is final before any string_view into it is taken).
  st.off_.reserve(vocab + 1);
  for (size_t id = 0; id < vocab; ++id) {
    st.off_.push_back(static_cast<uint32_t>(st.blob_.size()));
    st.blob_ += tok.decode_token(static_cast<int32_t>(id));
  }
  st.off_.push_back(static_cast<uint32_t>(st.blob_.size()));

  // digit table: exact isolated encoding of every 1-3 digit chunk.
  st.digit_off_.reserve(1112);
  char buf[4];
  for (int len = 1; len <= 3; ++len) {
    const int count = len == 1 ? 10 : (len == 2 ? 100 : 1000);
    for (int v = 0; v < count; ++v) {
      int t = v;
      for (int d = len - 1; d >= 0; --d, t /= 10) {
        buf[d] = static_cast<char>('0' + (t % 10));
      }
      buf[len] = '\0';
      const std::vector<int32_t> ids = tok.encode(buf, false);
      if (ids.empty()) {
        err = "failed to encode a digit chunk";
        return false;
      }
      st.digit_off_.push_back(static_cast<uint32_t>(st.digit_seqs_.size()));
      st.digit_seqs_.insert(st.digit_seqs_.end(), ids.begin(), ids.end());
    }
  }
  st.digit_off_.push_back(static_cast<uint32_t>(st.digit_seqs_.size()));

  // encode trie over the base pieces. Pieces are processed in sorted order, so every trie
  // extension creates a fresh node and each node's children are created in ascending byte
  // order; the build therefore needs no child lookups, only append-only sibling lists.
  struct BuildEdge {
    uint8_t byte;
    uint32_t child;
    int32_t next;  // previous sibling edge, -1 at the tail
  };
  struct BuildNode {
    int32_t first_edge = -1;
    int32_t token_id = -1;
  };
  std::vector<BuildEdge> bedges;
  std::vector<BuildNode> bnodes(1);
  std::vector<std::pair<std::string_view, int32_t>> pieces;
  pieces.reserve(vocab - num_special);
  for (size_t id = num_special; id < vocab; ++id) {
    const std::string_view piece = st.decode(static_cast<int32_t>(id));
    if (!piece.empty()) pieces.emplace_back(piece, static_cast<int32_t>(id));
  }
  std::sort(pieces.begin(), pieces.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<uint32_t> path(1, 0);
  std::string_view prev;
  for (size_t i = 0; i < pieces.size(); ++i) {
    const std::string_view piece = pieces[i].first;
    size_t common = 0;
    if (i > 0) {
      const size_t n = std::min(piece.size(), prev.size());
      while (common < n && piece[common] == prev[common]) ++common;
    }
    path.resize(common + 1);
    for (size_t d = common; d < piece.size(); ++d) {
      const uint32_t parent = path.back();
      const uint32_t child = static_cast<uint32_t>(bnodes.size());
      bnodes.emplace_back();
      bedges.push_back(BuildEdge{static_cast<uint8_t>(piece[d]), child, bnodes[parent].first_edge});
      bnodes[parent].first_edge = static_cast<int32_t>(bedges.size() - 1);
      path.push_back(child);
    }
    bnodes[path.back()].token_id = pieces[i].second;
    prev = piece;
  }

  // Flatten breadth-first into contiguous, ascending-by-byte edge ranges.
  st.nodes_.assign(1, TekkenCodecState::Node{0, 0, -1});
  st.nodes_.reserve(bnodes.size());
  st.edges_.clear();
  st.edges_.reserve(bedges.size());
  std::vector<uint32_t> remap(bnodes.size(), UINT32_MAX);
  remap[0] = 0;
  std::vector<uint32_t> queue(1, 0);
  struct Sib {
    uint8_t byte;
    uint32_t child;
  };
  Sib sib[256];
  for (size_t qi = 0; qi < queue.size(); ++qi) {
    const uint32_t bn = queue[qi];
    int n = 0;
    for (int32_t e = bnodes[bn].first_edge; e >= 0; e = bedges[static_cast<size_t>(e)].next) {
      sib[n].byte = bedges[static_cast<size_t>(e)].byte;
      sib[n].child = bedges[static_cast<size_t>(e)].child;
      ++n;
    }
    TekkenCodecState::Node& fnode = st.nodes_[remap[bn]];
    fnode.first_edge = static_cast<uint32_t>(st.edges_.size());
    fnode.num_edges = static_cast<uint32_t>(n);
    fnode.token_id = bnodes[bn].token_id;
    for (int k = n - 1; k >= 0; --k) {  // sibling list is descending; emit ascending
      const uint32_t cb = sib[static_cast<size_t>(k)].child;
      if (remap[cb] == UINT32_MAX) {
        remap[cb] = static_cast<uint32_t>(st.nodes_.size());
        st.nodes_.emplace_back();
        queue.push_back(cb);
      }
      st.edges_.push_back(TekkenCodecState::Edge{sib[static_cast<size_t>(k)].byte, remap[cb]});
    }
  }
  return true;
}

}  // namespace

bool attach_tekken_vocab_codec(LookupDrafterAdapter& adapter,
                               const tokenizer::TiktokenTokenizer& tok, std::string& err) {
  auto state = std::make_shared<TekkenCodecState>();
  if (!build_tekken_codec(tok, *state, err)) return false;
  adapter.set_vocab_codec(
      [state](int32_t id) { return state->decode(id); },
      [state](std::string_view text, std::vector<int32_t>& out) { return state->encode(text, out); });
  return true;
}

bool attach_tekken_vocab_codec(LookupDrafterAdapter& adapter, const std::string& model_dir,
                               std::string& err) {
  tokenizer::TiktokenTokenizer tok;
  if (!tok.load(model_dir, err)) return false;
  return attach_tekken_vocab_codec(adapter, tok, err);
}

namespace {

uint64_t suffix_gram_key(const int32_t* last) {
    uint64_t h = 0;
    for (uint32_t j = 0; j < SuffixDrafter::kGram; ++j) {
        h = (h ^ static_cast<uint32_t>(last[-static_cast<int>(j)])) * 0x9e3779b97f4a7c15ull;
    }
    return h ^ (h >> 32);
}

}  // namespace

void SuffixDrafter::clear() {
    next_.clear();
    indexed_ = 0;
    min_match_ = kGram;
}

uint32_t SuffixDrafter::draft(std::span<const int32_t> history, int32_t anchor, std::span<int32_t> out) {
    const size_t n = history.size();
    for (indexed_ = std::max<size_t>(indexed_, kGram - 1); indexed_ < n; ++indexed_) {
        next_[suffix_gram_key(&history[indexed_])] = static_cast<uint32_t>(indexed_ + 1);
    }
    if (n + 1 < kGram || out.empty()) return 0;
    auto at_idx = [&](size_t j) { return j < n ? history[j] : anchor; };
    int32_t tail[kGram];
    for (uint32_t j = 0; j < kGram; ++j) tail[j] = at_idx(n + 1 - kGram + j);
    const auto it = next_.find(suffix_gram_key(tail + kGram - 1));
    if (it == next_.end()) return 0;
    const size_t next = it->second;
    uint32_t match = 0;
    while (match < 32 && match < next && at_idx(next - 1 - match) == at_idx(n - match)) ++match;
    if (match < min_match_) return 0;
    const size_t count = std::min<size_t>(out.size(), n + 1 - next);
    for (size_t j = 0; j < count; ++j) out[j] = at_idx(next + j);
    return static_cast<uint32_t>(count);
}

void SuffixDrafter::report(uint32_t drafted, uint32_t accepted) {
    if (accepted == drafted) {
        min_match_ = kGram;
    } else if (2 * accepted < drafted) {
        min_match_ = std::min(2 * min_match_, 16u);
    } else if (min_match_ > kGram) {
        min_match_ = std::max(kGram, min_match_ - 2u);
    }
}

void OnlineSam::clear() {
    nodes_.clear();
    overflow_.clear();
    nodes_.emplace_back();  // root state 0: link=-1, len=0
    last_ = 0;
}

void OnlineSam::reserve_for_tokens(size_t token_count) {
    nodes_.reserve(token_count * 2u + 16u);
}

int32_t OnlineSam::find_edge(int32_t state, int32_t tok) const {
    const auto& st = nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok) return st.v0;
    if (st.k1 == tok) return st.v1;
    if (st.overflow >= 0) {
        for (const auto& kv : overflow_[static_cast<size_t>(st.overflow)]) {
            if (kv.first == tok) return kv.second;
        }
    }
    return -1;
}

void OnlineSam::set_edge(int32_t state, int32_t tok, int32_t dst) {
    auto& st = nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok || st.k0 < 0) {
        st.k0 = tok;
        st.v0 = dst;
        return;
    }
    if (st.k1 == tok || st.k1 < 0) {
        st.k1 = tok;
        st.v1 = dst;
        return;
    }
    if (st.overflow < 0) {
        st.overflow = static_cast<int32_t>(overflow_.size());
        overflow_.emplace_back();
    }
    auto& ov = overflow_[static_cast<size_t>(st.overflow)];
    for (auto& kv : ov) {
        if (kv.first == tok) {
            kv.second = dst;
            return;
        }
    }
    ov.emplace_back(tok, dst);
}

void OnlineSam::extend(int32_t tok, int32_t pos) {
    if (nodes_.empty()) clear();
    const int32_t cur = static_cast<int32_t>(nodes_.size());
    nodes_.emplace_back();
    nodes_[static_cast<size_t>(cur)].len = nodes_[static_cast<size_t>(last_)].len + 1;
    nodes_[static_cast<size_t>(cur)].last_pos = pos;

    int32_t p = last_;
    while (p >= 0 && find_edge(p, tok) < 0) {
        set_edge(p, tok, cur);
        p = nodes_[static_cast<size_t>(p)].link;
    }
    if (p < 0) {
        nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = find_edge(p, tok);
        if (nodes_[static_cast<size_t>(p)].len + 1 == nodes_[static_cast<size_t>(q)].len) {
            nodes_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(nodes_.size());
            State cl = nodes_[static_cast<size_t>(q)];
            cl.len = nodes_[static_cast<size_t>(p)].len + 1;
            if (cl.overflow >= 0) {
                const int32_t new_ov = static_cast<int32_t>(overflow_.size());
                overflow_.push_back(overflow_[static_cast<size_t>(cl.overflow)]);
                cl.overflow = new_ov;
            }
            nodes_.push_back(cl);
            while (p >= 0 && find_edge(p, tok) == q) {
                set_edge(p, tok, clone);
                p = nodes_[static_cast<size_t>(p)].link;
            }
            nodes_[static_cast<size_t>(q)].link = clone;
            nodes_[static_cast<size_t>(cur)].link = clone;
        }
    }
    int32_t up = nodes_[static_cast<size_t>(cur)].link;
    for (int hop = 0; hop < 16 && up > 0; ++hop) {
        auto& ust = nodes_[static_cast<size_t>(up)];
        if (ust.last_pos == pos) break;
        ust.last_pos = pos;
        up = ust.link;
    }
    last_ = cur;
}

void OnlineSam::index_range(const std::vector<int32_t>& history, size_t begin_idx, size_t end_idx) {
    if (nodes_.empty()) clear();
    const size_t n = std::min(end_idx, history.size());
    for (size_t i = begin_idx; i < n; ++i) {
        extend(history[i], static_cast<int32_t>(i));
    }
}

void OnlineSam::rebuild(const std::vector<int32_t>& history) {
    clear();
    reserve_for_tokens(history.size());
    index_range(history, 0u, history.size());
}

void OnlineSam::shrink_if_large() {
    if (nodes_.capacity() > 65536u) {
        nodes_.shrink_to_fit();
    }
    if (overflow_.capacity() > 16384u) {
        std::vector<std::vector<std::pair<int32_t, int32_t>>>().swap(overflow_);
    }
}

bool OnlineSam::query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (nodes_.size() <= 1u) return false;
    int32_t q = last_;
    while (q >= 0) {
        const int32_t nxt = find_edge(q, anchor_tok);
        if (nxt >= 0) {
            const auto& ns = nodes_[static_cast<size_t>(nxt)];
            out_match_pos = ns.last_pos;
            out_match_len = static_cast<uint32_t>(nodes_[static_cast<size_t>(q)].len + 1);
            return (out_match_pos >= 0 && out_match_len > 0u);
        }
        q = nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

bool OnlineSam::query_suffix_after(int32_t anchor_tok,
                                   int32_t next_tok,
                                   int32_t& out_match_pos,
                                   uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (nodes_.size() <= 1u) return false;
    int32_t q = last_;
    while (q >= 0) {
        const int32_t nxt = find_edge(q, anchor_tok);
        if (nxt >= 0) {
            int32_t u = nxt;
            while (u >= 0) {
                const int32_t nxt2 = find_edge(u, next_tok);
                if (nxt2 >= 0) {
                    const auto& ns = nodes_[static_cast<size_t>(nxt2)];
                    out_match_pos = ns.last_pos;
                    out_match_len = static_cast<uint32_t>(nodes_[static_cast<size_t>(u)].len + 1);
                    return (out_match_pos >= 0 && out_match_len >= 2u);
                }
                u = nodes_[static_cast<size_t>(u)].link;
            }
            return false;
        }
        q = nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

void CrossRequestSuffixCache::HistoryTable::ensure_allocated() {
    if (slots.empty()) slots.resize(kSets * kWays);
}

void CrossRequestSuffixCache::HistoryTable::insert(uint64_t key, uint64_t end) {
    ensure_allocated();
    const size_t base = static_cast<size_t>(key & (kSets - 1u)) * kWays;
    size_t victim = base;
    uint64_t min_end1 = slots[base].end1;
    for (size_t w = 0u; w < kWays; ++w) {
        Slot& s = slots[base + w];
        if (s.end1 != 0ull && s.key == key) {
            s.end1 = end + 1ull;
            return;
        }
        if (s.end1 < min_end1) {
            min_end1 = s.end1;
            victim = base + w;
        }
    }
    slots[victim] = Slot{key, end + 1ull};
}

uint64_t CrossRequestSuffixCache::HistoryTable::find(uint64_t key) const noexcept {
    if (slots.empty()) return 0ull;
    const size_t base = static_cast<size_t>(key & (kSets - 1u)) * kWays;
    for (size_t w = 0u; w < kWays; ++w) {
        const Slot& s = slots[base + w];
        if (s.end1 != 0ull && s.key == key) return s.end1;
    }
    return 0ull;
}

uint64_t CrossRequestSuffixCache::window_hash(const int32_t* tokens, uint32_t length) noexcept {
    uint64_t hash = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(length);
    for (uint32_t i = 0u; i < length; ++i) {
        hash ^= static_cast<uint32_t>(tokens[i]);
        hash *= 0xff51afd7ed558ccdull;
        hash ^= hash >> 32;
    }
    return hash;
}

double CrossRequestSuffixCache::compute_probability(double hits, double misses, size_t match) noexcept {
    const double matched = static_cast<double>(match > kMatchFloor ? (match - kMatchFloor) : 0u);
    const double prob = (hits + kPriorHits + matched) /
                        (hits + misses + kPriorHits + kPriorMisses + matched);
    return std::clamp(prob, kMinProb, kMaxProb);
}

bool CrossRequestSuffixCache::is_enabled_unlocked() const noexcept {
    if (enabled_override_ >= 0) return enabled_override_ != 0;
    return env_mode_ >= 0 ? env_mode_ != 0 : env_enabled();
}

void CrossRequestSuffixCache::cache_env_setting() {
    std::lock_guard<std::mutex> lock(mu_);
    env_mode_ = env_enabled() ? 1 : 0;
}

void CrossRequestSuffixCache::set_enabled_override(int mode) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    enabled_override_ = mode;
}

bool CrossRequestSuffixCache::is_enabled() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return is_enabled_unlocked();
}

void CrossRequestSuffixCache::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    groups_.clear();
    ring_.clear();
    pos_ = 0ull;
    for (auto& tbl : tables_) tbl.slots.clear();
    estimates_ = {};
    last_proposal_.clear();
    last_window_ = -1;
    total_recorded_ = 0ull;
    total_proposals_ = 0ull;
    total_accepted_ = 0ull;
    dirty_ = false;
    requests_since_save_ = 0u;
}

void CrossRequestSuffixCache::record_output(const int32_t* tokens, size_t count) {
    if (tokens == nullptr || count < 5u) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (!is_enabled_unlocked()) return;
    if (ring_.empty()) ring_.assign(kCapacity, kSentinel);
    if (pos_ > 0ull && ring_[(pos_ - 1ull) & kMask] != kSentinel) {
        ring_[pos_ & kMask] = kSentinel;
        ++pos_;
    }
    size_t run_len = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const int32_t tok = tokens[i];
        if (tok < 0) {
            ring_[pos_ & kMask] = kSentinel;
            ++pos_;
            run_len = 0u;
            continue;
        }
        ring_[pos_ & kMask] = tok;
        ++run_len;
        ++total_recorded_;
        if (i + 1u < count && tokens[i + 1u] >= 0) {
            for (size_t w = 0u; w < kWindows.size(); ++w) {
                const uint32_t len = kWindows[w];
                if (run_len < len) continue;
                tables_[w].insert(window_hash(tokens + i + 1u - len, len), pos_);
            }
        }
        ++pos_;
    }
    dirty_ = true;
}

void CrossRequestSuffixCache::seed_tokens(const int32_t* tokens, size_t count) {
    if (tokens == nullptr || count == 0u) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (!is_enabled_unlocked()) return;
    if (ring_.empty()) ring_.assign(kCapacity, kSentinel);
    if (pos_ > 0ull && ring_[(pos_ - 1ull) & kMask] != kSentinel) {
        ring_[pos_ & kMask] = kSentinel;
        ++pos_;
    }
    size_t run_len = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const int32_t tok = tokens[i];
        if (tok < 0) {
            ring_[pos_ & kMask] = kSentinel;
            ++pos_;
            run_len = 0u;
            continue;
        }
        ring_[pos_ & kMask] = tok;
        ++run_len;
        ++total_recorded_;
        if (i + 1u < count && tokens[i + 1u] >= 0) {
            for (size_t w = 0u; w < kWindows.size(); ++w) {
                const uint32_t len = kWindows[w];
                if (run_len < len) continue;
                tables_[w].insert(window_hash(tokens + i + 1u - len, len), pos_);
            }
        }
        ++pos_;
    }
    dirty_ = true;
}

CrossRequestSuffixCache::Proposal CrossRequestSuffixCache::propose(const int32_t* context,
                                                                   size_t length,
                                                                   int32_t* out_tokens,
                                                                   uint32_t max_out,
                                                                   int32_t eos_id,
                                                                   int32_t eot_id) {
    std::lock_guard<std::mutex> lock(mu_);
    last_proposal_.clear();
    last_window_ = -1;
    Proposal res{};
    if (!is_enabled_unlocked() || context == nullptr || out_tokens == nullptr ||
        max_out == 0u || pos_ == 0ull || length < kWindows.back() || ring_.empty()) {
        return res;
    }

    const uint64_t hist_min = (pos_ > kCapacity) ? (pos_ - kCapacity) : 0ull;
    for (size_t w = 0u; w < kWindows.size(); ++w) {
        const uint32_t size = kWindows[w];
        if (length < size) continue;
        const int32_t* suffix = context + length - size;
        const uint64_t end1 = tables_[w].find(window_hash(suffix, size));
        if (end1 == 0ull) continue;
        const uint64_t end = end1 - 1ull;
        if (end + 1ull < size || (end + 1ull - size) < hist_min) continue;
        if (end + 1ull >= pos_) continue;
        if (ring_[(end + 1ull) & kMask] == kSentinel) continue;

        bool exact = true;
        for (uint32_t i = 0u; i < size; ++i) {
            if (ring_[(end + 1ull - size + i) & kMask] != suffix[i]) {
                exact = false;
                break;
            }
        }
        if (!exact) continue;

        size_t match = size;
        while (match < kMatchLimit && end >= match && (end - match) >= hist_min &&
               length - 1u >= match) {
            const int32_t ht = ring_[(end - match) & kMask];
            if (ht == kSentinel || ht != context[length - 1u - match]) break;
            ++match;
        }

        uint32_t count = 0u;
        while (count < max_out && end + 1ull + count < pos_) {
            const int32_t tok = ring_[(end + 1ull + count) & kMask];
            if (tok == kSentinel || tok < 0) break;
            if ((eos_id >= 0 && tok == eos_id) || (eot_id >= 0 && tok == eot_id)) break;
            out_tokens[count++] = tok;
        }
        if (count == 0u) continue;

        const double prob = compute_probability(estimates_[w].hits, estimates_[w].misses, match);
        res.count = count;
        res.match_len = static_cast<uint32_t>(match);
        res.window_idx = static_cast<int32_t>(w);
        res.token_prob = static_cast<float>(prob);
        res.expected_accepted = static_cast<float>(expected_accepted_for(prob, count));

        last_proposal_.assign(out_tokens, out_tokens + count);
        last_window_ = static_cast<int32_t>(w);
        ++total_proposals_;
        return res;
    }
    return res;
}

void CrossRequestSuffixCache::observe(const int32_t* committed, uint32_t committed_count) {
    std::lock_guard<std::mutex> lock(mu_);
    if (last_window_ < 0 || last_proposal_.empty()) return;
    const size_t limit = std::min<size_t>(last_proposal_.size(), committed_count);
    size_t hits = 0u;
    while (hits < limit && committed != nullptr && last_proposal_[hits] == committed[hits]) {
        ++hits;
    }
    Estimate& est = estimates_[static_cast<size_t>(last_window_)];
    est.hits = kDecay * est.hits + static_cast<double>(hits);
    est.misses = kDecay * est.misses + (hits < limit ? 1.0 : 0.0);
    total_accepted_ += static_cast<uint64_t>(hits);
    last_window_ = -1;
    last_proposal_.clear();
}

uint64_t CrossRequestSuffixCache::total_recorded() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return total_recorded_;
}

uint64_t CrossRequestSuffixCache::total_proposals() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return total_proposals_;
}

uint64_t CrossRequestSuffixCache::total_accepted() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return total_accepted_;
}

void CrossRequestSuffixCache::record_group_tokens(uint32_t group_id, uint32_t slot_id,
                                                  const int32_t* tokens, size_t count) {
    // Only completed/public output (group zero) goes into the persistent global ring.
    if (!group_id) return record_output(tokens, count);
    if (!tokens || !count) return;
    std::lock_guard lock(mu_);
    if (!is_enabled_unlocked()) return;
    RolloutGroup* found = find_group_unlocked(group_id);
    if (!found) {
        if (groups_.size() < kMaxGroups) {
            groups_.push_back(std::make_unique<RolloutGroup>());
            found = groups_.back().get();
        } else {
            auto oldest = std::min_element(groups_.begin(), groups_.end(),
                                           [](const auto& x, const auto& y) { return x->used < y->used; });
            **oldest = RolloutGroup{};
            found = oldest->get();
        }
        found->id = group_id;
    }
    auto& group = *found;
    group.used = ++group_clock_;
    auto& ring = group.ring;
    constexpr auto end = RolloutGroup::end;
    const size_t mask = ring.size() - 1;
    uint16_t tail = end;
    for (size_t i = 1; i <= ring.size(); ++i) {
        const auto idx = static_cast<uint16_t>((group.cursor - i) & mask);
        if (ring[idx].slot == slot_id) {
            if (ring[idx].token >= 0) tail = idx;
            break;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        const uint16_t idx = group.cursor;
        group.cursor = static_cast<uint16_t>((idx + 1u) & mask);
        auto& entry = ring[idx];
        // The overwritten entry is the oldest, so it has no live predecessor.
        if (entry.next != end) ring[entry.next].prev = end;
        if (tail == idx || tokens[i] < 0) tail = end;
        entry = {tokens[i], slot_id, tail, end, 0};
        if (tail != end) ring[tail].next = idx;
        tail = tokens[i] < 0 ? end : idx;
        int32_t suffix[kWindows.back()];
        auto p = tail;
        for (size_t j = kWindows.back(); j && p != end; --j) {
            suffix[j - 1] = ring[p].token;
            if (j == 1) entry.suffix_hash = static_cast<uint32_t>(window_hash(suffix, kWindows.back()));
            p = ring[p].prev;
        }
    }
}

CrossRequestSuffixCache::Proposal CrossRequestSuffixCache::propose_for_group(
    uint32_t group_id, const int32_t* context, size_t length, int32_t* out_tokens,
    uint32_t max_out, int32_t eos_id, int32_t eot_id) {
    if (group_id && context && length >= kWindows.back() && out_tokens && max_out) {
        std::lock_guard lock(mu_);
        if (!is_enabled_unlocked()) return {};
        if (RolloutGroup* found = find_group_unlocked(group_id)) {
            auto& group = *found;
            group.used = ++group_clock_;
            const auto& ring = group.ring;
            constexpr auto end = RolloutGroup::end;
            const auto hash = static_cast<uint32_t>(window_hash(context + length - kWindows.back(), kWindows.back()));
            size_t best = 0;
            uint16_t next = end;
            const size_t limit = std::min(length, kMatchLimit);
            // Verify every hash hit, newest first. A longer 8+ match wins over
            // any 4..7 match, including when a newer sibling repeats a suffix.
            for (size_t i = 1; i <= ring.size(); ++i) {
                auto p = static_cast<uint16_t>((group.cursor - i) & (ring.size() - 1));
                const auto& entry = ring[p];
                if (entry.suffix_hash != hash || entry.next == end) continue;
                size_t match = 0;
                while (match < limit && p != end && ring[p].token == context[length - match - 1]) {
                    ++match;
                    p = ring[p].prev;
                }
                if (match >= kWindows.back() && match > best) {
                    best = match;
                    next = entry.next;
                    if (best == limit) break;
                }
            }
            if (next != end) {
                last_window_ = -1;
                Proposal result{};
                while (result.count < max_out && next != end) {
                    const auto& entry = ring[next];
                    if (entry.token < 0 || entry.token == eos_id || entry.token == eot_id) break;
                    out_tokens[result.count++] = entry.token;
                    next = entry.next;
                }
                if (!result.count) return {};
                result.match_len = static_cast<uint32_t>(best);
                result.window_idx = best >= kWindows.front() ? 0 : 1;
                const auto& estimate = estimates_[result.window_idx];
                result.token_prob = static_cast<float>(compute_probability(estimate.hits, estimate.misses, best));
                result.expected_accepted = static_cast<float>(expected_accepted_for(result.token_prob, result.count));
                ++total_proposals_;
                return result;
            }
        }
    }
    return propose(context, length, out_tokens, max_out, eos_id, eot_id);
}

void CrossRequestSuffixCache::clear_group(uint32_t group_id) {
    std::lock_guard lock(mu_);
    std::erase_if(groups_, [&](const auto& g) { return g->id == group_id; });
}

CrossRequestSuffixCache::RolloutGroup* CrossRequestSuffixCache::find_group_unlocked(uint32_t group_id) noexcept {
    if (!group_id) return nullptr;
    for (auto& g : groups_) {
        if (g->id == group_id) return g.get();
    }
    return nullptr;
}

}  // namespace extensa::kit
