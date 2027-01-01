#include "extensa/server/json_grammar.hpp"

#include "extensa/core/runtime_config.hpp"
#include "extensa/ops/grammar_mask.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace extensa::server {
namespace {

bool is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_digit(uint8_t c) {
    return c >= '0' && c <= '9';
}

bool is_hex(uint8_t c) {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

std::string json_escape_key(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0Fu]);
                    out.push_back(kHex[c & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

}  // namespace

JsonSchemaGrammar JsonSchemaGrammar::make_json_object() {
    JsonSchemaGrammar g;
    SchemaNode any_n{};
    any_n.kind = Kind::AnyValue;
    g.nodes_.push_back(any_n);  // idx 0 = AnyValue

    SchemaNode obj_n{};
    obj_n.kind = Kind::Object;
    obj_n.allow_additional = true;
    g.nodes_.push_back(obj_n);  // idx 1 = free Object
    g.root_idx_ = 1;
    return g;
}

int32_t JsonSchemaGrammar::compile_node(const json::Value& v, std::string& err, int depth) {
    if (depth > kMaxSchemaDepth) {
        err = "JSON schema nesting depth exceeds limit (" + std::to_string(kMaxSchemaDepth) + ")";
        return -1;
    }
    if (nodes_.size() >= kMaxGrammarNodes) {
        err = "JSON schema exceeds maximum compiled node limit (" + std::to_string(kMaxGrammarNodes) + ")";
        return -1;
    }
    if (!v.is_object()) {
        return 0;  // AnyValue
    }
    SchemaNode node{};

    // Handle const / enum strings
    if (const auto* cv = v.get("const"); cv && cv->is_string()) {
        node.kind = Kind::StringEnum;
        node.enum_vals.push_back(json_escape_key(cv->as_string()));
        const int32_t id = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(node));
        return id;
    }
    if (const auto* ev = v.get("enum"); ev && ev->is_array() && !ev->as_array().empty()) {
        bool all_str = true;
        for (const auto& it : ev->as_array()) {
            if (!it.is_string()) {
                all_str = false;
                break;
            }
        }
        if (all_str) {
            node.kind = Kind::StringEnum;
            for (const auto& it : ev->as_array()) {
                node.enum_vals.push_back(json_escape_key(it.as_string()));
            }
            const int32_t id = static_cast<int32_t>(nodes_.size());
            nodes_.push_back(std::move(node));
            return id;
        }
    }

    // Handle anyOf / oneOf with nullable (e.g. [{"type": "string"}, {"type": "null"}])
    const json::Value* union_arr = v.get("anyOf");
    if (!union_arr) union_arr = v.get("oneOf");
    if (union_arr && union_arr->is_array() && !union_arr->as_array().empty()) {
        bool has_null = false;
        const json::Value* non_null = nullptr;
        uint32_t non_null_cnt = 0;
        for (const auto& item : union_arr->as_array()) {
            const auto* tv = item.is_object() ? item.get("type") : nullptr;
            if (tv && tv->is_string() && tv->as_string() == "null") {
                has_null = true;
            } else {
                non_null = &item;
                ++non_null_cnt;
            }
        }
        if (non_null_cnt == 1u && non_null != nullptr) {
            const int32_t sub = compile_node(*non_null, err, depth + 1);
            if (sub < 0) return -1;
            if (has_null && sub > 0) nodes_[static_cast<size_t>(sub)].nullable = true;
            return sub;
        }
        return 0;  // general union -> AnyValue
    }

    // Determine JSON Schema type
    std::string type_str;
    if (const auto* tv = v.get("type")) {
        if (tv->is_string()) {
            type_str = tv->as_string();
        } else if (tv->is_array()) {
            for (const auto& it : tv->as_array()) {
                if (!it.is_string()) continue;
                if (it.as_string() == "null") {
                    node.nullable = true;
                } else if (type_str.empty()) {
                    type_str = it.as_string();
                } else {
                    type_str.clear();
                    break;
                }
            }
        }
    } else if (v.get("properties")) {
        type_str = "object";
    } else if (v.get("items")) {
        type_str = "array";
    }

    if (type_str == "string") {
        node.kind = Kind::String;
    } else if (type_str == "integer") {
        node.kind = Kind::Integer;
    } else if (type_str == "number") {
        node.kind = Kind::Number;
    } else if (type_str == "boolean") {
        node.kind = Kind::Boolean;
    } else if (type_str == "null") {
        node.kind = Kind::Null;
    } else if (type_str == "array") {
        node.kind = Kind::Array;
        const int32_t id = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(node));
        int32_t item_id = 0;
        if (const auto* iv = v.get("items"); iv && iv->is_object()) {
            item_id = compile_node(*iv, err, depth + 1);
            if (item_id < 0) return -1;
        }
        nodes_[static_cast<size_t>(id)].item_schema = item_id;
        return id;
    } else if (type_str == "object") {
        node.kind = Kind::Object;
        const int32_t id = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(node));

        std::vector<std::string> req_names;
        std::unordered_set<std::string> req_set;
        if (const auto* rv = v.get("required"); rv && rv->is_array()) {
            for (const auto& r : rv->as_array()) {
                if (r.is_string() && req_set.insert(r.as_string()).second) {
                    req_names.push_back(r.as_string());
                }
            }
        }
        auto is_req = [&](const std::string& k) {
            return req_set.find(k) != req_set.end();
        };

        std::vector<PropSpec> compiled_props;
        if (const auto* pv = v.get("properties"); pv && pv->is_object()) {
            // Preserve required keys first (deterministic order!), then optional keys.
            for (const auto& rname : req_names) {
                if (const auto* sub_v = pv->get(rname)) {
                    const int32_t sid = compile_node(*sub_v, err, depth + 1);
                    if (sid < 0) return -1;
                    compiled_props.push_back(PropSpec{rname, sid, true});
                }
            }
            for (const auto& [k, sub_v] : pv->as_object()) {
                if (is_req(k)) continue;
                const int32_t sid = compile_node(sub_v, err, depth + 1);
                if (sid < 0) return -1;
                compiled_props.push_back(PropSpec{k, sid, false});
            }
        }
        bool allow_add = compiled_props.empty();
        if (const auto* ap = v.get("additionalProperties")) {
            if (ap->is_bool()) allow_add = ap->as_bool(false);
        }
        nodes_[static_cast<size_t>(id)].props = std::move(compiled_props);
        nodes_[static_cast<size_t>(id)].allow_additional = allow_add;
        return id;
    } else {
        node.kind = Kind::AnyValue;
    }

    const int32_t id = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(std::move(node));
    return id;
}

bool JsonSchemaGrammar::from_json_schema(const json::Value& schema_val, JsonSchemaGrammar& out, std::string& err) {
    out.nodes_.clear();
    SchemaNode any_n{};
    any_n.kind = Kind::AnyValue;
    out.nodes_.push_back(any_n);  // idx 0 = AnyValue

    const int32_t root = out.compile_node(schema_val, err, 0);
    if (root < 0) return false;
    out.root_idx_ = root;
    return true;
}

JsonSchemaGrammar::State JsonSchemaGrammar::initial_state() const {
    State st;
    st.stack.push_back(Frame{root_idx_, FramePhase::ExpectValue, 0, 0, 1, {}});
    return st;
}

bool JsonSchemaGrammar::finish_value(State& st) const {
    if (st.stack.empty()) return false;
    if (st.stack.size() == 1u) {
        st.stack[0].phase = FramePhase::Done;
        return true;
    }
    st.stack.pop_back();
    Frame& parent = st.stack.back();
    switch (parent.phase) {
        case FramePhase::ObjFreeStart:
        case FramePhase::ObjFreeNeedKey:
            // Just finished parsing a key string in a free object
            parent.phase = FramePhase::ObjFreeColon;
            return true;
        case FramePhase::ObjFreeColon:
            parent.phase = FramePhase::ObjFreeAfterVal;
            return true;
        case FramePhase::ObjSchemaNext: {
            const auto& pnode = nodes_[static_cast<size_t>(parent.schema_idx)];
            ++parent.prop_idx;
            if (parent.prop_idx < pnode.props.size()) {
                parent.phase = FramePhase::ObjSchemaAfterVal;
            } else {
                parent.phase = FramePhase::ObjSchemaAfterVal;
            }
            return true;
        }
        case FramePhase::ArrStart:
        case FramePhase::ArrAfterVal:
            parent.phase = FramePhase::ArrAfterVal;
            return true;
        default:
            return false;
    }
}

bool JsonSchemaGrammar::step_byte_impl(State& st, uint8_t ch) const {
    if (st.stack.empty() || st.stack.size() > 64u) return false;
    Frame& f = st.stack.back();
    const auto& node = nodes_[static_cast<size_t>(f.schema_idx)];

    switch (f.phase) {
        case FramePhase::Done:
            return is_ws(ch);

        case FramePhase::ExpectValue: {
            if (is_ws(ch)) return true;
            // Nullable check: allow `null`
            if (node.nullable && ch == 'n') {
                f.phase = FramePhase::Literal;
                f.literal = "ull";
                f.sub_idx = 0;
                return true;
            }
            const Kind k = node.kind;
            if (k == Kind::AnyValue) {
                if (ch == '{') {
                    if (st.stack.size() >= 63u) return false;
                    f.phase = FramePhase::ObjFreeStart;
                    return true;
                }
                if (ch == '[') {
                    if (st.stack.size() >= 63u) return false;
                    f.phase = FramePhase::ArrStart;
                    return true;
                }
                if (ch == '"') {
                    f.phase = FramePhase::StringBody;
                    return true;
                }
                if (ch == 't') {
                    f.phase = FramePhase::Literal;
                    f.literal = "rue";
                    f.sub_idx = 0;
                    return true;
                }
                if (ch == 'f') {
                    f.phase = FramePhase::Literal;
                    f.literal = "alse";
                    f.sub_idx = 0;
                    return true;
                }
                if (ch == 'n') {
                    f.phase = FramePhase::Literal;
                    f.literal = "ull";
                    f.sub_idx = 0;
                    return true;
                }
                if (ch == '-') {
                    f.phase = FramePhase::NumberSign;
                    f.allow_decimal = 1;
                    return true;
                }
                if (ch == '0') {
                    f.phase = FramePhase::NumberZero;
                    f.allow_decimal = 1;
                    return true;
                }
                if (ch >= '1' && ch <= '9') {
                    f.phase = FramePhase::NumberInt;
                    f.allow_decimal = 1;
                    return true;
                }
                return false;
            }
            if (k == Kind::Object) {
                if (ch != '{') return false;
                if (!node.props.empty() && !node.allow_additional) {
                    f.phase = FramePhase::ObjSchemaNext;
                    f.prop_idx = 0;
                    if (!node.props.empty() && node.props[0].required) {
                        // Immediately start matching `"prop0":` (skipping optional ws inside ObjSchemaNext)
                        f.literal = "\"" + json_escape_key(node.props[0].name) + "\":";
                        f.sub_idx = 0;
                    } else {
                        f.literal.clear();
                        f.sub_idx = 0;
                    }
                } else {
                    f.phase = FramePhase::ObjFreeStart;
                }
                return true;
            }
            if (k == Kind::Array) {
                if (ch != '[') return false;
                f.phase = FramePhase::ArrStart;
                return true;
            }
            if (k == Kind::String) {
                if (ch != '"') return false;
                f.phase = FramePhase::StringBody;
                return true;
            }
            if (k == Kind::StringEnum) {
                if (ch != '"') return false;
                f.phase = FramePhase::EnumBody;
                f.literal.clear();
                return true;
            }
            if (k == Kind::Boolean) {
                if (ch == 't') {
                    f.phase = FramePhase::Literal;
                    f.literal = "rue";
                    f.sub_idx = 0;
                    return true;
                }
                if (ch == 'f') {
                    f.phase = FramePhase::Literal;
                    f.literal = "alse";
                    f.sub_idx = 0;
                    return true;
                }
                return false;
            }
            if (k == Kind::Null) {
                if (ch != 'n') return false;
                f.phase = FramePhase::Literal;
                f.literal = "ull";
                f.sub_idx = 0;
                return true;
            }
            if (k == Kind::Integer || k == Kind::Number) {
                f.allow_decimal = (k == Kind::Number) ? 1 : 0;
                if (ch == '-') {
                    f.phase = FramePhase::NumberSign;
                    return true;
                }
                if (ch == '0') {
                    f.phase = FramePhase::NumberZero;
                    return true;
                }
                if (ch >= '1' && ch <= '9') {
                    f.phase = FramePhase::NumberInt;
                    return true;
                }
                return false;
            }
            return false;
        }

        case FramePhase::Literal: {
            if (f.sub_idx >= f.literal.size() || static_cast<char>(ch) != f.literal[f.sub_idx]) return false;
            ++f.sub_idx;
            if (f.sub_idx == f.literal.size()) {
                return finish_value(st);
            }
            return true;
        }

        case FramePhase::StringBody: {
            if (ch == '"') return finish_value(st);
            if (ch == '\\') {
                f.phase = FramePhase::StringEscape;
                return true;
            }
            if (ch < 0x20) return false;  // unescaped control char illegal in JSON
            return true;
        }

        case FramePhase::StringEscape: {
            if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' || ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
                f.phase = FramePhase::StringBody;
                return true;
            }
            if (ch == 'u') {
                f.phase = FramePhase::StringUnicode;
                f.sub_idx = 0;
                return true;
            }
            return false;
        }

        case FramePhase::StringUnicode: {
            if (!is_hex(ch)) return false;
            ++f.sub_idx;
            if (f.sub_idx == 4u) f.phase = FramePhase::StringBody;
            return true;
        }

        case FramePhase::EnumBody: {
            // enum_vals hold escaped JSON text, so a quote after an odd run of
            // backslashes is content, not the closing quote.
            size_t slashes = 0;
            while (slashes < f.literal.size() && f.literal[f.literal.size() - 1 - slashes] == '\\') ++slashes;
            if (ch == '"' && (slashes & 1u) == 0u) {
                for (const auto& ev : node.enum_vals) {
                    if (ev == f.literal) return finish_value(st);
                }
                return false;
            }
            f.literal.push_back(static_cast<char>(ch));
            for (const auto& ev : node.enum_vals) {
                if (ev.size() >= f.literal.size() && ev.compare(0, f.literal.size(), f.literal) == 0) {
                    return true;
                }
            }
            return false;
        }

        case FramePhase::NumberSign:
            if (ch == '0') { f.phase = FramePhase::NumberZero; return true; }
            if (ch >= '1' && ch <= '9') { f.phase = FramePhase::NumberInt; return true; }
            return false;

        case FramePhase::NumberZero:
        case FramePhase::NumberInt:
        case FramePhase::NumberFrac:
        case FramePhase::NumberExp: {
            if (f.phase == FramePhase::NumberInt && is_digit(ch)) return true;
            if (f.phase == FramePhase::NumberFrac && is_digit(ch)) return true;
            if (f.phase == FramePhase::NumberExp && is_digit(ch)) return true;
            if (f.allow_decimal && (f.phase == FramePhase::NumberZero || f.phase == FramePhase::NumberInt) && ch == '.') {
                f.phase = FramePhase::NumberDot;
                return true;
            }
            if (f.allow_decimal &&
                (f.phase == FramePhase::NumberZero || f.phase == FramePhase::NumberInt || f.phase == FramePhase::NumberFrac) &&
                (ch == 'e' || ch == 'E')) {
                f.phase = FramePhase::NumberExpSign;
                return true;
            }
            // Number ended on delimiter / whitespace! Pop number and re-dispatch `ch` to parent!
            if (!finish_value(st)) return false;
            return step_byte_impl(st, ch);
        }

        case FramePhase::NumberDot:
            if (!is_digit(ch)) return false;
            f.phase = FramePhase::NumberFrac;
            return true;

        case FramePhase::NumberExpSign:
            if (ch == '+' || ch == '-') { f.phase = FramePhase::NumberExpDigit; return true; }
            if (is_digit(ch)) { f.phase = FramePhase::NumberExp; return true; }
            return false;

        case FramePhase::NumberExpDigit:
            if (!is_digit(ch)) return false;
            f.phase = FramePhase::NumberExp;
            return true;

        case FramePhase::ObjFreeStart:
            if (is_ws(ch)) return true;
            if (ch == '}') return finish_value(st);
            if (ch == '"') {
                st.stack.push_back(Frame{0, FramePhase::StringBody, 0, 0, 1, {}});
                return true;
            }
            return false;

        case FramePhase::ObjFreeColon:
            if (is_ws(ch)) return true;
            if (ch == ':') {
                st.stack.push_back(Frame{0, FramePhase::ExpectValue, 0, 0, 1, {}});
                return true;
            }
            return false;

        case FramePhase::ObjFreeAfterVal:
            if (is_ws(ch)) return true;
            if (ch == '}') return finish_value(st);
            if (ch == ',') {
                f.phase = FramePhase::ObjFreeNeedKey;
                return true;
            }
            return false;

        case FramePhase::ObjFreeNeedKey:
            if (is_ws(ch)) return true;
            if (ch == '"') {
                st.stack.push_back(Frame{0, FramePhase::StringBody, 0, 0, 1, {}});
                return true;
            }
            return false;

        case FramePhase::ObjSchemaNext: {
            if (f.prop_idx >= node.props.size()) {
                if (is_ws(ch)) return true;
                if (ch == '}') return finish_value(st);
                return false;
            }
            const auto& ps = node.props[f.prop_idx];
            if (f.sub_idx == 0u) {
                if (is_ws(ch)) return true;
                if (!ps.required && ch == '}') return finish_value(st);
                if (f.literal.empty()) {
                    f.literal = "\"" + json_escape_key(ps.name) + "\":";
                }
            }
            // Allow optional ws right before `:`
            if (f.sub_idx + 1u == f.literal.size() && f.literal.back() == ':' && is_ws(ch)) {
                return true;
            }
            if (f.sub_idx >= f.literal.size() || static_cast<char>(ch) != f.literal[f.sub_idx]) return false;
            ++f.sub_idx;
            if (f.sub_idx == f.literal.size()) {
                f.literal.clear();
                f.sub_idx = 0;
                st.stack.push_back(Frame{ps.schema_idx, FramePhase::ExpectValue, 0, 0, 1, {}});
            }
            return true;
        }

        case FramePhase::ObjSchemaAfterVal: {
            if (is_ws(ch)) return true;
            const bool more_props = (f.prop_idx < node.props.size());
            const bool next_req = more_props && node.props[f.prop_idx].required;
            if (!next_req && ch == '}') {
                return finish_value(st);
            }
            if (more_props && ch == ',') {
                f.phase = FramePhase::ObjSchemaNext;
                f.literal = "\"" + json_escape_key(node.props[f.prop_idx].name) + "\":";
                f.sub_idx = 0;
                return true;
            }
            return false;
        }

        case FramePhase::ArrStart: {
            if (is_ws(ch)) return true;
            if (ch == ']') return finish_value(st);
            const int32_t item_s = (node.item_schema >= 0) ? node.item_schema : 0;
            st.stack.push_back(Frame{item_s, FramePhase::ExpectValue, 0, 0, 1, {}});
            return step_byte_impl(st, ch);
        }

        case FramePhase::ArrAfterVal: {
            if (is_ws(ch)) return true;
            if (ch == ']') return finish_value(st);
            if (ch == ',') {
                const int32_t item_s = (node.item_schema >= 0) ? node.item_schema : 0;
                st.stack.push_back(Frame{item_s, FramePhase::ExpectValue, 0, 0, 1, {}});
                return true;
            }
            return false;
        }
    }
    return false;
}

bool JsonSchemaGrammar::step_byte(State& st, uint8_t ch) const {
    State copy = st;
    if (!step_byte_impl(copy, ch)) return false;
    st = std::move(copy);
    return true;
}

bool JsonSchemaGrammar::step_bytes(State& st, std::string_view s) const {
    State copy = st;
    for (unsigned char ch : s) {
        if (!step_byte_impl(copy, ch)) return false;
    }
    st = std::move(copy);
    return true;
}

std::string JsonSchemaGrammar::forced_literal(const State& st) const {
    State sim = st;
    std::string out;
    out.reserve(64);

    // Greedily collect consecutive 100%-forced deterministic bytes (up to 64 bytes per round)!
    for (int iter = 0; iter < 64 && !sim.stack.empty(); ++iter) {
        const Frame& f = sim.stack.back();
        const auto& node = nodes_[static_cast<size_t>(f.schema_idx)];
        std::string chunk;

        if (f.phase == FramePhase::Literal && f.sub_idx < f.literal.size()) {
            chunk = f.literal.substr(f.sub_idx);
        } else if (f.phase == FramePhase::ExpectValue && !node.nullable) {
            if (node.kind == Kind::Object) {
                chunk = "{";
            } else if (node.kind == Kind::Array) {
                chunk = "[";
            } else if (node.kind == Kind::String || node.kind == Kind::StringEnum) {
                chunk = "\"";
            } else if (node.kind == Kind::Null) {
                chunk = "null";
            }
        } else if (f.phase == FramePhase::EnumBody) {
            int match_cnt = 0;
            const std::string* only = nullptr;
            for (const auto& ev : node.enum_vals) {
                if (ev.size() >= f.literal.size() && ev.compare(0, f.literal.size(), f.literal) == 0) {
                    only = &ev;
                    ++match_cnt;
                }
            }
            if (match_cnt == 1 && only != nullptr) {
                chunk = only->substr(f.literal.size()) + "\"";
            }
        } else if (f.phase == FramePhase::ObjSchemaNext) {
            if (f.prop_idx >= node.props.size()) {
                chunk = "}";
            } else if (node.props[f.prop_idx].required) {
                const std::string lit = f.literal.empty()
                                            ? ("\"" + json_escape_key(node.props[f.prop_idx].name) + "\":")
                                            : f.literal;
                if (f.sub_idx < lit.size()) chunk = lit.substr(f.sub_idx);
            }
        } else if (f.phase == FramePhase::ObjSchemaAfterVal) {
            const bool more = (f.prop_idx < node.props.size());
            const bool next_req = more && node.props[f.prop_idx].required;
            if (!more) {
                chunk = "}";
            } else if (next_req) {
                chunk = ",";
            }
        } else if (f.phase == FramePhase::ObjFreeColon) {
            chunk = ":";
        }

        if (chunk.empty()) break;
        if (!step_bytes(sim, chunk)) break;
        out += chunk;
        if (out.size() >= 64u) break;
    }
    return out;
}

namespace {

using State = JsonSchemaGrammar::State;
using Phase = JsonSchemaGrammar::FramePhase;
using Mask = std::vector<uint32_t>;

void mark(uint32_t* words, uint32_t id) {
    words[id >> 5] |= 1u << (id & 31u);
}

// Immutable tokenizer-wide tables. Structural states can dispatch on the
// first non-whitespace byte, while literals and escapes need the raw tag.
struct Vocabulary {
    const tokenizer::Qwen4Tokenizer* tokenizer;
    uint64_t fingerprint{};
    std::vector<std::string> pieces;
    std::array<std::vector<uint32_t>, 256> raw, trimmed;
    std::vector<uint32_t> boundaries;
    Mask string_body, digits, whitespace;

    explicit Vocabulary(const tokenizer::Qwen4Tokenizer* tok)
        : tokenizer(tok), pieces(tok->vocab_size()), string_body(ops::grammar_bitmask_words(tok->vocab_size())),
          digits(string_body.size()), whitespace(string_body.size()) {
        for (uint32_t id = 0; id < pieces.size(); ++id) {
            auto& piece = pieces[id];
            piece = tok->decode_token(id);
            if (piece.empty()) continue;
            raw[static_cast<uint8_t>(piece.front())].push_back(id);
            const auto tag = std::find_if_not(piece.begin(), piece.end(), is_ws);
            if (tag == piece.end()) mark(whitespace.data(), id);
            else trimmed[static_cast<uint8_t>(*tag)].push_back(id);
            if (std::all_of(piece.begin(), piece.end(), is_digit)) mark(digits.data(), id);
            const auto special = std::find_if(piece.begin(), piece.end(), [](unsigned char ch) {
                return ch < 32 || ch == '"' || ch == '\\';
            });
            if (special == piece.end()) mark(string_body.data(), id);
            else if (*special == '"' || *special == '\\') boundaries.push_back(id);
        }
        fingerprint = fingerprint_of(*tok);
    }

    // Sampled FNV-1a over token bytes. Guards against a new tokenizer reusing a
    // freed tokenizer's address with the same vocabulary size.
    static uint64_t fingerprint_of(const tokenizer::Qwen4Tokenizer& tok) {
        const uint32_t n = tok.vocab_size();
        uint64_t h = 1469598103934665603ull ^ n;
        const uint32_t stride = n > 4096u ? n / 4096u : 1u;
        auto mix = [&](uint32_t id) {
            for (unsigned char ch : tok.decode_token(static_cast<int32_t>(id))) h = (h ^ ch) * 1099511628211ull;
            h = (h ^ 0xFFu) * 1099511628211ull;
        };
        for (uint32_t id = 0; id < n; id += stride) mix(id);
        for (uint32_t id = n > 64u ? n - 64u : 0u; id < n; ++id) mix(id);
        return h;
    }
};

}  // namespace

struct JsonGrammarRunner::CrossGrammarCache {
    struct Entry {
        State state;
        Mask mask;
    };
    std::shared_ptr<const Vocabulary> vocab;
    JsonSchemaGrammar grammar;
    std::mutex mutex;
    std::list<Entry> masks;
    uint64_t hits{};

    // Compare the entire compiled schema as the key, avoiding hash collisions.
    static std::shared_ptr<CrossGrammarCache> acquire(const tokenizer::Qwen4Tokenizer* tok,
                                                      const JsonSchemaGrammar& schema) {
        static std::mutex lock;
        static std::list<std::shared_ptr<CrossGrammarCache>> schemas;
        std::lock_guard guard(lock);
        std::shared_ptr<const Vocabulary> vocab;
        const uint64_t fingerprint = Vocabulary::fingerprint_of(*tok);
        for (auto it = schemas.begin(); it != schemas.end(); ++it) {
            const auto& item = *it;
            if (item->vocab->tokenizer != tok || item->vocab->pieces.size() != tok->vocab_size() ||
                item->vocab->fingerprint != fingerprint) {
                continue;
            }
            vocab = item->vocab;
            if (item->grammar.root_idx_ == schema.root_idx_ && item->grammar.nodes_ == schema.nodes_) {
                schemas.splice(schemas.begin(), schemas, it);
                return item;
            }
        }
        auto item = std::make_shared<CrossGrammarCache>();
        item->vocab = vocab ? vocab : std::make_shared<Vocabulary>(tok);
        item->grammar = schema;
        schemas.push_front(item);
        if (schemas.size() > 16) schemas.pop_back();
        return item;
    }

    void build(const State& st, uint32_t* out) const {
        const auto& v = *vocab;
        const auto phase = st.stack.back().phase;
        State scratch;
        scratch.stack.reserve(st.stack.size() + 2);
        auto verify = [&](uint32_t id) {
            scratch.stack = st.stack;
            for (unsigned char ch : v.pieces[id]) {
                if (!grammar.step_byte_impl(scratch, ch)) return;
            }
            mark(out, id);
        };
        if (phase == Phase::StringBody) {
            std::copy(v.string_body.begin(), v.string_body.end(), out);
            for (auto id : v.boundaries) verify(id);
            return;
        }
        const bool skip_ws = phase == Phase::ExpectValue || phase == Phase::ObjFreeStart ||
            phase == Phase::ObjFreeColon || phase == Phase::ObjFreeAfterVal || phase == Phase::ObjFreeNeedKey ||
            phase == Phase::ObjSchemaAfterVal || phase == Phase::ArrStart || phase == Phase::ArrAfterVal ||
            (phase == Phase::ObjSchemaNext && !st.stack.back().sub_idx);
        const bool digits = phase == Phase::NumberInt || phase == Phase::NumberDot ||
            phase == Phase::NumberFrac || phase == Phase::NumberExpSign ||
            phase == Phase::NumberExpDigit || phase == Phase::NumberExp;
        std::fill_n(out, v.string_body.size(), 0u);
        if (skip_ws) std::copy(v.whitespace.begin(), v.whitespace.end(), out);
        if (digits) std::copy(v.digits.begin(), v.digits.end(), out);
        const auto& tags = skip_ws ? v.trimmed : v.raw;
        for (unsigned tag = 0; tag < tags.size(); ++tag) {
            if (tags[tag].empty()) continue;
            scratch.stack = st.stack;
            if (!grammar.step_byte_impl(scratch, static_cast<uint8_t>(tag))) continue;
            for (auto id : tags[tag]) {
                if (digits && (v.digits[id >> 5] & (1u << (id & 31u)))) continue;
                verify(id);
            }
        }
    }

    // A boundary token may close several frames. Key by the whole stack,
    // including partially matched enum literals, even for asynchronous work.
    void fill(const State& st, uint32_t* out) {
        {
            std::lock_guard guard(mutex);
            for (auto it = masks.begin(); it != masks.end(); ++it) {
                if (it->state.stack != st.stack) continue;
                ++hits;
                masks.splice(masks.begin(), masks, it);
                std::copy(it->mask.begin(), it->mask.end(), out);
                return;
            }
        }
        build(st, out);
        std::lock_guard guard(mutex);
        if (masks.size() == 32) masks.splice(masks.begin(), masks, std::prev(masks.end()));
        else masks.emplace_front();
        masks.front().state = st;
        masks.front().mask.assign(out, out + vocab->string_body.size());
    }
};

// A single replaceable pending job. The worker never reads mutable runner
// state. A wrong prediction can only warm a different exact stack key.
struct JsonGrammarRunner::AsyncPreparation {
    std::mutex mutex;
    std::condition_variable changed, finished;
    State pending, running;
    bool busy{};
    bool stop{};
    std::thread worker;

    explicit AsyncPreparation(std::shared_ptr<CrossGrammarCache> cache)
        : worker([this, cache = std::move(cache)] {
            Mask words(cache->vocab->string_body.size());
            for (;;) {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return stop || !pending.stack.empty(); });
                if (stop) return;
                running.stack.swap(pending.stack);
                pending.stack.clear();
                busy = true;
                lock.unlock();
                cache->fill(running, words.data());
                lock.lock();
                busy = false;
                running.stack.clear();
                lock.unlock();
                finished.notify_all();
            }
        }) {}

    // Called before a synchronous fill of `st`. A queued job for the same
    // state is dropped (the caller builds it now); an in-flight one is awaited
    // so its result lands in the cache and the caller copies it.
    void settle(const State& st) {
        std::unique_lock lock(mutex);
        if (pending.stack == st.stack) pending.stack.clear();
        finished.wait(lock, [&] { return !busy || running.stack != st.stack; });
    }

    ~AsyncPreparation() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        changed.notify_one();
        worker.join();
    }
};

JsonGrammarRunner::JsonGrammarRunner(JsonSchemaGrammar grammar,
                                     const tokenizer::Qwen4Tokenizer* tok,
                                     int32_t eos_id,
                                     int32_t eot_id)
    : grammar_(std::move(grammar)), tok_(tok), eos_id_(eos_id), eot_id_(eot_id), state_(grammar_.initial_state()) {
    if (vocab_size()) cache_ = CrossGrammarCache::acquire(tok_, grammar_);
    // Read once per process: runners are built per request, never per token.
    static const bool async_default = env::parse_env_bool("EXTENSA_XGRAMMAR_ASYNC", true);
    async_enabled_ = async_default;
}

JsonGrammarRunner::~JsonGrammarRunner() = default;
JsonGrammarRunner::JsonGrammarRunner(const JsonGrammarRunner&) = default;
JsonGrammarRunner::JsonGrammarRunner(JsonGrammarRunner&&) noexcept = default;
JsonGrammarRunner& JsonGrammarRunner::operator=(const JsonGrammarRunner&) = default;
JsonGrammarRunner& JsonGrammarRunner::operator=(JsonGrammarRunner&&) noexcept = default;

void JsonGrammarRunner::set_async_enabled(bool enabled) {
    async_enabled_ = enabled;
    if (!enabled) async_.reset();
}

uint64_t JsonGrammarRunner::bitmask_cache_hits() const {
    if (!cache_) return 0;
    std::lock_guard guard(cache_->mutex);
    return cache_->hits;
}

bool JsonGrammarRunner::is_token_allowed(const JsonSchemaGrammar::State& st, int32_t token_id) const {
    if (!active_) return token_id >= 0 && static_cast<uint32_t>(token_id) < vocab_size();
    if (st.is_complete()) {
        return token_id == eos_id_ || token_id == eot_id_;
    }
    if (token_id == eos_id_ || token_id == eot_id_) {
        return false;
    }
    if (!tok_ || token_id < 0 || static_cast<uint32_t>(token_id) >= tok_->vocab_size()) return false;
    const std::string piece = tok_->decode_token(token_id);
    if (piece.empty()) return false;
    JsonSchemaGrammar::State tmp = st;
    return grammar_.step_bytes(tmp, piece);
}

bool JsonGrammarRunner::advance_state(JsonSchemaGrammar::State& st, int32_t token_id) const {
    if (st.is_complete()) {
        return token_id == eos_id_ || token_id == eot_id_;
    }
    if (token_id == eos_id_ || token_id == eot_id_) {
        return false;
    }
    if (!tok_ || token_id < 0 || static_cast<uint32_t>(token_id) >= tok_->vocab_size()) return false;
    const std::string piece = tok_->decode_token(token_id);
    if (piece.empty()) return false;
    return grammar_.step_bytes(st, piece);
}

bool JsonGrammarRunner::accept_token(int32_t token_id) {
    if (!active_) {
        if (activate_after_tok_ >= 0 && token_id == activate_after_tok_) {
            active_ = true;
        }
        return true;
    }
    return advance_state(state_, token_id);
}

std::vector<int32_t> JsonGrammarRunner::forced_draft_tokens_from(const JsonSchemaGrammar::State& st,
                                                                 uint32_t max_k) const {
    std::vector<int32_t> out;
    if (!active_ || !tok_ || max_k == 0u || st.is_complete()) return out;
    const std::string lit = grammar_.forced_literal(st);
    if (lit.empty()) return out;
    const std::vector<int32_t> ids = tok_->encode(lit, /*allow_special=*/false);
    if (ids.empty()) return out;

    JsonSchemaGrammar::State sim = st;
    out.reserve(std::min<size_t>(ids.size(), max_k));
    for (int32_t id : ids) {
        if (out.size() >= max_k) break;
        if (!advance_state(sim, id)) break;
        out.push_back(id);
    }
    return out;
}

std::vector<int32_t> JsonGrammarRunner::forced_draft_tokens(uint32_t max_k) const {
    return forced_draft_tokens_from(state_, max_k);
}

int32_t JsonGrammarRunner::select_best_allowed_full_vocab_state(const JsonSchemaGrammar::State& st,
                                                                const float* logits,
                                                                uint32_t vocab_size) const {
    int32_t best_id = -1;
    float best_v = -FLT_MAX;
    if (st.is_complete()) {
        if (eos_id_ >= 0 && static_cast<uint32_t>(eos_id_) < vocab_size && logits[eos_id_] > best_v) {
            best_v = logits[eos_id_];
            best_id = eos_id_;
        }
        if (eot_id_ >= 0 && static_cast<uint32_t>(eot_id_) < vocab_size && logits[eot_id_] > best_v) {
            best_v = logits[eot_id_];
            best_id = eot_id_;
        }
        return best_id >= 0 ? best_id : eos_id_;
    }

    // Greedy argmax is usually legal; one PDA check avoids building any mask.
    int32_t top1_id = -1;
    float top1_v = -FLT_MAX;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        if (logits[i] > top1_v) {
            top1_v = logits[i];
            top1_id = static_cast<int32_t>(i);
        }
    }
    if (top1_id >= 0 && is_token_allowed(st, top1_id)) return top1_id;

    thread_local Mask words;
    words.resize(bitmask_words());
    if (!fill_allowed_bitmask_for_state(st, words.data(), bitmask_words())) return eos_id_;
    for (uint32_t w = 0; w < words.size(); ++w) {
        for (auto bits = words[w]; bits; bits &= bits - 1u) {
            const uint32_t id = w * 32u + std::countr_zero(bits);
            if (id >= vocab_size) break;
            if (logits[id] > best_v) {
                best_v = logits[id];
                best_id = static_cast<int32_t>(id);
            }
        }
    }
    return best_id >= 0 ? best_id : eos_id_;
}

int32_t JsonGrammarRunner::select_best_allowed_full_vocab(const float* logits, uint32_t vocab_size) const {
    return select_best_allowed_full_vocab_state(state_, logits, vocab_size);
}

uint32_t JsonGrammarRunner::vocab_size() const noexcept {
    return tok_ ? static_cast<uint32_t>(tok_->vocab_size()) : 0u;
}

uint32_t JsonGrammarRunner::bitmask_words() const noexcept {
    return ops::grammar_bitmask_words(vocab_size());
}

bool JsonGrammarRunner::fill_allowed_bitmask_for_state(const JsonSchemaGrammar::State& st,
                                                       uint32_t* out, uint32_t num_words) const {
    const auto needed = bitmask_words();
    if (!out || num_words < needed) return false;
    std::fill(out + needed, out + num_words, 0u);
    if (!needed) return true;
    if (!active_) {
        std::fill_n(out, needed, UINT32_MAX);
        if (const auto tail = vocab_size() & 31u) out[needed - 1] = (1u << tail) - 1;
        return true;
    }
    if (st.is_complete() || st.stack.empty() || st.stack.size() > 64 || grammar_.nodes_.empty()) {
        std::fill_n(out, needed, 0u);
    } else if (cache_) {
        if (async_) async_->settle(st);
        cache_->fill(st, out);
    } else {
        // Moved-from runner: exact per-token fallback.
        std::fill_n(out, needed, 0u);
        for (uint32_t id = 0; id < vocab_size(); ++id) {
            if (is_token_allowed(st, static_cast<int32_t>(id))) mark(out, id);
        }
    }
    for (int32_t id : {eos_id_, eot_id_}) {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size()) continue;
        if (st.is_complete()) mark(out, id);
        else out[id >> 5] &= ~(1u << (id & 31));
    }
    return true;
}

bool JsonGrammarRunner::fill_allowed_bitmask(uint32_t* out_words, uint32_t num_words) const {
    return fill_allowed_bitmask_for_state(state_, out_words, num_words);
}

void JsonGrammarRunner::prefetch_next_bitmask_async(int32_t token) {
    if (!active_ || !async_enabled_ || !cache_ || state_.is_complete()) return;
    State next = state_;
    if (!advance_state(next, token) || next.is_complete()) return;
    if (!async_) async_ = std::make_shared<AsyncPreparation>(cache_);
    {
        std::lock_guard lock(async_->mutex);
        async_->pending = std::move(next);
    }
    async_->changed.notify_one();
}

std::vector<int32_t> JsonGrammarRunner::jump_forward_tokens(uint32_t max_k) const {
    std::vector<int32_t> out;
    if (!active_ || !tok_ || !max_k || grammar_.nodes_.empty()) return out;
    State sim = state_;
    while (out.size() < max_k && !sim.is_complete() && !sim.stack.empty()) {
        auto literal = grammar_.forced_literal(sim);
        if (literal.empty()) break;
        const auto ids = tok_->encode(literal, false);
        if (ids.empty() || tok_->decode(ids) != literal) break;
        for (auto id : ids) {
            if (out.size() == max_k || sim.is_complete() || id == eos_id_ || id == eot_id_ ||
                !advance_state(sim, id)) return out;
            out.push_back(id);
        }
    }
    return out;
}

}  // namespace extensa::server
