#include "extensa/server/json_grammar.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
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
            if (ch == '"') {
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

JsonGrammarRunner::JsonGrammarRunner(JsonSchemaGrammar grammar,
                                     const tokenizer::Qwen4Tokenizer* tok,
                                     int32_t eos_id,
                                     int32_t eot_id)
    : grammar_(std::move(grammar)), tok_(tok), eos_id_(eos_id), eot_id_(eot_id), state_(grammar_.initial_state()) {}

bool JsonGrammarRunner::is_token_allowed(const JsonSchemaGrammar::State& st, int32_t token_id) const {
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

    // Zero-allocation fast path: check greedy argmax token before allocating/sorting 248K candidates.
    int32_t top1_id = -1;
    float top1_v = -1e30f;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        if (logits[i] > top1_v) {
            top1_v = logits[i];
            top1_id = static_cast<int32_t>(i);
        }
    }
    if (top1_id >= 0 && is_token_allowed(st, top1_id)) return top1_id;

    // Fast pre-filter: check top-512 candidates by logit first, then full scan only if none valid.
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        cand.emplace_back(logits[i], static_cast<int32_t>(i));
    }
    const uint32_t check_n = std::min<uint32_t>(512u, vocab_size);
    std::nth_element(cand.begin(), cand.begin() + check_n, cand.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    std::sort(cand.begin(), cand.begin() + check_n,
              [](const auto& a, const auto& b) { return a.first > b.first; });
    for (uint32_t i = 0; i < check_n; ++i) {
        if (is_token_allowed(st, cand[i].second)) return cand[i].second;
    }
    for (uint32_t i = check_n; i < vocab_size; ++i) {
        if (cand[i].first > best_v && is_token_allowed(st, cand[i].second)) {
            best_v = cand[i].first;
            best_id = cand[i].second;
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
    const uint32_t vs = vocab_size();
    return (vs + 31u) >> 5;
}

bool JsonGrammarRunner::fill_allowed_bitmask_for_state(const JsonSchemaGrammar::State& st,
                                                       uint32_t* out_words,
                                                       uint32_t num_words) const {
    const uint32_t vs = vocab_size();
    const uint32_t needed = (vs + 31u) >> 5;
    if (out_words == nullptr || num_words < needed) return false;
    if (!active_) {
        for (uint32_t w = 0; w < needed; ++w) out_words[w] = 0xFFFFFFFFu;
        return true;
    }
    for (uint32_t w = 0; w < needed; ++w) out_words[w] = 0u;
    for (uint32_t id = 0; id < vs; ++id) {
        if (is_token_allowed(st, static_cast<int32_t>(id))) {
            out_words[id >> 5] |= (1u << (id & 31u));
        }
    }
    return true;
}

bool JsonGrammarRunner::fill_allowed_bitmask(uint32_t* out_words, uint32_t num_words) const {
    return fill_allowed_bitmask_for_state(state_, out_words, num_words);
}

void JsonGrammarRunner::prefetch_next_bitmask_async(int32_t /*speculative_token*/) {
    // Baseline no-op replaced by XGrammar-2 background bitmask worker.
}

std::vector<int32_t> JsonGrammarRunner::jump_forward_tokens(uint32_t max_k) const {
    return forced_draft_tokens(max_k);
}

}  // namespace extensa::server
