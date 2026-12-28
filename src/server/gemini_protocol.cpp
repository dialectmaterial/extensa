#include "extensa/server/gemini_protocol.hpp"
#include "protocol_common.hpp"

#include <algorithm>
#include <charconv>
#include <unordered_set>

namespace extensa::server {
namespace {
using json::Value;
using protocol::json_quote;

const Value* field(const Value& obj, std::string_view camel, std::string_view snake) {
    if (const auto* v = obj.get(camel)) return v;
    return obj.get(snake);
}

std::string str(const Value& obj, std::string_view key) {
    const auto* v = obj.get(key);
    return v ? v->as_string_or("") : "";
}

bool fail(std::string& err, std::string_view message) {
    err = message;
    return false;
}

// Serialize Struct-valued function arguments, results and parameter schemas.
void append_json(std::string& out, const Value& v) {
    if (v.is_object()) {
        out += '{';
        for (const auto& [key, val] : v.as_object()) {
            if (out.back() != '{') out += ',';
            out += json_quote(key) + ":";
            append_json(out, val);
        }
        out += '}';
    } else if (v.is_array()) {
        out += '[';
        for (const auto& val : v.as_array()) {
            if (out.back() != '[') out += ',';
            append_json(out, val);
        }
        out += ']';
    } else if (v.is_string())
        out += json_quote(v.as_string());
    else if (v.is_int())
        out += std::to_string(v.as_i64());
    else if (v.is_double()) {
        char buf[64];
        const auto result = std::to_chars(buf, buf + sizeof(buf), v.as_f64());
        out.append(buf, result.ptr);
    } else if (v.is_bool())
        out += v.as_bool() ? "true" : "false";
    else
        out += "null";
}

// Gemini Schema uses enum spellings (OBJECT, STRING, ...). Leave property names and literals alone.
void normalize_schema(Value& schema) {
    if (!schema.is_object()) return;
    for (auto& [key, val] : std::get<json::Object>(schema.data)) {
        if (key == "type" && val.is_string()) {
            for (char& c : std::get<std::string>(val.data))
                if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        } else if (key == "properties" && val.is_object()) {
            for (auto& entry : std::get<json::Object>(val.data)) normalize_schema(entry.second);
        } else if (key == "items")
            normalize_schema(val);
        else if (key == "anyOf" && val.is_array())
            for (auto& item : std::get<json::Array>(val.data)) normalize_schema(item);
    }
}

bool parse_turn(const Value& turn, bool system, GeminiRequest& out, std::string& err) {
    const auto* role = turn.get("role");
    const auto* parts = turn.get("parts");
    if (!parts || !parts->is_array() || parts->as_array().empty())
        return fail(err, "Expected nonempty parts array");
    tokenizer::ChatMessage msg;
    msg.role = system ? "system" : role ? role->as_string_or("") : "user";
    if (msg.role == "model")
        msg.role = "assistant";
    else if (!system && msg.role != "user" && msg.role != "function")
        return fail(err, "Invalid content role");
    const bool model = msg.role == "assistant";
    bool image = false;
    bool response = false;
    for (const auto& p : parts->as_array()) {
        const auto* text = p.get("text");
        const auto* blob = field(p, "inlineData", "inline_data");
        const auto* call = field(p, "functionCall", "function_call");
        const auto* result = field(p, "functionResponse", "function_response");
        const auto* thought = p.get("thought");
        const int fields = (text != nullptr) + (blob != nullptr) + (call != nullptr) + (result != nullptr);
        if (fields != 1 || (thought && (!thought->is_bool() || (thought->as_bool() && (!model || !text)))) ||
            (system && !text) || (msg.role == "function" && !result))
            return fail(err, "Invalid or unsupported content part");
        if (text) {
            if (!text->is_string()) return fail(err, "Expected string text");
            if (thought && thought->as_bool())
                msg.reasoning_content += text->as_string();
            else {
                if (system && !msg.content.empty()) msg.content += '\n';
                msg.content += text->as_string();
                if (!system && !model)
                    msg.parts.push_back({tokenizer::ContentPart::Kind::Text, text->as_string()});
            }
        } else if (blob) {
            const auto* mime = field(*blob, "mimeType", "mime_type");
            const auto* data = blob->get("data");
            if (model || !mime || !mime->is_string() || !mime->as_string().starts_with("image/") || !data ||
                !data->is_string())
                return fail(err, "Expected inlineData image with base64 data");
            auto& img = out.images.emplace_back();
            img.media_type = mime->as_string();
            if (!protocol::decode_image_base64(data->as_string(), img.bytes, err)) return false;
            msg.parts.push_back({tokenizer::ContentPart::Kind::Image, {}});
            image = true;
        } else if (call) {
            auto& tc = msg.tool_calls.emplace_back();
            tc.name = str(*call, "name");
            tc.id = str(*call, "id");
            tc.has_id = !tc.id.empty();
            if (!model || tc.name.empty()) return fail(err, "Expected named model functionCall");
            if (const auto* args = call->get("args")) {
                if (!args->is_object()) return fail(err, "Expected functionCall.args object");
                std::string raw;
                append_json(raw, *args);
                if (!tool_call_prompt_args(raw, tc.args)) return fail(err, "Invalid functionCall arguments");
            }
        } else {
            const auto* value = result->get("response");
            if (model || str(*result, "name").empty() || !value || !value->is_object())
                return fail(err, "Expected named functionResponse with response object");
            auto& tool = out.messages.emplace_back();
            tool.role = "tool";
            tool.tool_call_id = str(*result, "id");
            tool.has_tool_call_id = !tool.tool_call_id.empty();
            append_json(tool.content, *value);
            response = true;
        }
    }
    if (!image) msg.parts.clear();
    if (!response || !msg.content.empty() || image) out.messages.push_back(std::move(msg));
    return true;
}

bool parse_tools(const Value& root, GeminiRequest& out, std::string& err) {
    std::string mode = "AUTO";
    std::unordered_set<std::string> allowed, declared;
    if (const auto* config = field(root, "toolConfig", "tool_config")) {
        if (!config->is_object()) return fail(err, "Expected toolConfig object");
        if (const auto* fc = field(*config, "functionCallingConfig", "function_calling_config")) {
            if (!fc->is_object()) return fail(err, "Expected functionCallingConfig object");
            if (fc->get("mode")) mode = str(*fc, "mode");
            if (mode != "AUTO" && mode != "ANY" && mode != "NONE")
                return fail(err, "Unsupported function calling mode");
            if (const auto* names = field(*fc, "allowedFunctionNames", "allowed_function_names")) {
                if (!names->is_array()) return fail(err, "Expected allowedFunctionNames array");
                for (const auto& name : names->as_array()) {
                    if (!name.is_string() || name.as_string().empty())
                        return fail(err, "Invalid allowed function name");
                    allowed.insert(name.as_string());
                }
            }
        }
    }
    const auto* tools = root.get("tools");
    if (tools && !tools->is_array()) return fail(err, "Expected tools array");
    if (tools) {
        for (const auto& group : tools->as_array()) {
            const auto* functions = field(group, "functionDeclarations", "function_declarations");
            if (!functions || !functions->is_array()) return fail(err, "Expected functionDeclarations array");
            for (const auto& fn : functions->as_array()) {
                const auto name = str(fn, "name");
                if (const auto* desc = fn.get("description"); desc && !desc->is_string())
                    return fail(err, "Expected function description string");
                if (name.empty() || !declared.insert(name).second)
                    return fail(err, "Missing or duplicate function name");
                const auto* params = fn.get("parameters");
                if (!params) params = field(fn, "parametersJsonSchema", "parameters_json_schema");
                if (params && !params->is_object()) return fail(err, "Expected parameters object");
                if (mode == "NONE" || (!allowed.empty() && !allowed.contains(name))) continue;
                std::string wrapper = R"({"type":"function","function":{"name":)" + json_quote(name) +
                                      R"(,"description":)" + json_quote(str(fn, "description")) +
                                      R"(,"parameters":)";
                if (params) {
                    Value schema = *params;
                    normalize_schema(schema);
                    out.tool_schemas[name] = extract_param_schema_types(schema);
                    append_json(wrapper, schema);
                } else
                    wrapper += R"({"type":"object","properties":{}})";
                out.chat_opts.tools.push_back(py_json(wrapper + "}}"));
                if (mode == "ANY") out.required_names.push_back(name);
            }
        }
    }
    for (const auto& name : allowed)
        if (!declared.contains(name)) return fail(err, "Unknown allowed function name");
    if (mode == "ANY" && out.required_names.empty()) return fail(err, "ANY requires function declarations");
    return true;
}

bool parse_config(const Value& cfg, GeminiRequest& out, std::string& err) {
    if (!cfg.is_object()) return fail(err, "Expected generationConfig object");
    auto& gen = out.generation;
    if (const auto* n = field(cfg, "candidateCount", "candidate_count"); n && (!n->is_int() || n->as_i64() != 1))
        return fail(err, "Only one candidate is supported");
    if (const auto* n = field(cfg, "maxOutputTokens", "max_output_tokens")) {
        if (!n->is_int() || n->as_i64() < 1 || n->as_i64() > UINT32_MAX)
            return fail(err, "Invalid maxOutputTokens");
        gen.max_tokens = static_cast<uint32_t>(n->as_i64());
    }
    if (const auto* t = cfg.get("temperature")) {
        if (!t->is_number() || t->as_f64() < 0 || t->as_f64() > 2) return fail(err, "Invalid temperature");
        gen.temperature = static_cast<float>(t->as_f64());
    }
    if (const auto* p = field(cfg, "topP", "top_p")) {
        if (!p->is_number() || p->as_f64() <= 0 || p->as_f64() > 1) return fail(err, "Invalid topP");
        gen.top_p = static_cast<float>(p->as_f64());
    }
    if (const auto* k = field(cfg, "topK", "top_k")) {
        if (!k->is_number() || k->as_f64() < 0 || k->as_f64() > INT32_MAX || k->as_i64() != k->as_f64())
            return fail(err, "Invalid topK");
        gen.top_k = static_cast<int32_t>(k->as_i64());
    }
    if (const auto* stops = field(cfg, "stopSequences", "stop_sequences")) {
        if (!stops->is_array()) return fail(err, "Expected stopSequences array");
        for (const auto& stop : stops->as_array()) {
            if (!stop.is_string() || stop.as_string().empty()) return fail(err, "Invalid stop sequence");
            out.stop_sequences.push_back(stop.as_string());
        }
    }
    if (const auto* thinking = field(cfg, "thinkingConfig", "thinking_config")) {
        if (!thinking->is_object()) return fail(err, "Expected thinkingConfig object");
        if (const auto* show = field(*thinking, "includeThoughts", "include_thoughts")) {
            if (!show->is_bool()) return fail(err, "Expected boolean includeThoughts");
            out.include_thoughts = show->as_bool();
        }
        // Qwen controls effort through its chat template, without a separate hard token limit.
        if (const auto* budget = field(*thinking, "thinkingBudget", "thinking_budget")) {
            if (!budget->is_int() || budget->as_i64() < -1) return fail(err, "Invalid thinkingBudget");
            const auto tokens = budget->as_i64();
            // -1 keeps the server default. An explicit thinkingLevel below takes precedence.
            if (tokens == 0) out.chat_opts.reasoning_effort = "off";
            else if (tokens > 0) out.chat_opts.reasoning_effort = tokens <= 1024 ? "low" : tokens <= 4096 ? "medium" : "high";
        }
        if (const auto* level = field(*thinking, "thinkingLevel", "thinking_level")) {
            auto effort = tokenizer::normalize_reasoning_effort(level->as_string_or(""));
            if (effort.empty()) return fail(err, "Invalid thinkingLevel");
            out.chat_opts.reasoning_effort = std::move(effort);
        }
    }
    const auto* mime = field(cfg, "responseMimeType", "response_mime_type");
    if (mime && mime->as_string_or("") != "text/plain" && mime->as_string_or("") != "application/json")
        return fail(err, "Unsupported responseMimeType");
    out.json_output = mime && mime->as_string() == "application/json";
    const auto* schema = field(cfg, "responseSchema", "response_schema");
    if (!schema) schema = field(cfg, "responseJsonSchema", "response_json_schema");
    if (schema) {
        if (!schema->is_object() || (mime && !out.json_output)) return fail(err, "Invalid responseSchema");
        out.json_output = true;
        out.schema = *schema;
        normalize_schema(*out.schema);
    }
    return true;
}
} // namespace

bool parse_gemini_request(std::string_view body, const GeminiDefaults& defaults, GeminiRequest& out,
                          std::string& err, bool count_tokens) {
    out = {};
    err.clear();
    out.generation = defaults;
    out.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(defaults.reasoning_effort);
    if (out.chat_opts.reasoning_effort.empty()) out.chat_opts.reasoning_effort = "low";
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) return fail(err, "Expected JSON request object");
    const auto* nested = field(parsed.value, "generateContentRequest", "generate_content_request");
    if (nested && (!count_tokens || parsed.value.get("contents")))
        return fail(err, "Unexpected generateContentRequest");
    const auto& root = nested ? *nested : parsed.value;
    if (const auto* cfg = field(root, "generationConfig", "generation_config"))
        if (!parse_config(*cfg, out, err)) return false;
    if (!parse_tools(root, out, err)) return false;
    if (out.json_output && !out.required_names.empty())
        return fail(err, "Cannot force a function call with JSON output");
    if (const auto* system = field(root, "systemInstruction", "system_instruction"))
        if (!parse_turn(*system, true, out, err)) return false;
    const auto* contents = root.get("contents");
    if (!contents || !contents->is_array() || contents->as_array().empty())
        return fail(err, "Expected nonempty contents array");
    for (const auto& turn : contents->as_array())
        if (!parse_turn(turn, false, out, err)) return false;
    return true;
}

std::string format_gemini_error(int status, std::string_view message) {
    const char* code = "INTERNAL";
    switch (status) {
    case 400: code = "INVALID_ARGUMENT"; break;
    case 401: code = "UNAUTHENTICATED"; break;
    case 403: code = "PERMISSION_DENIED"; break;
    case 404: code = "NOT_FOUND"; break;
    case 408: code = "DEADLINE_EXCEEDED"; break;
    case 413:
    case 429: code = "RESOURCE_EXHAUSTED"; break;
    case 503: code = "UNAVAILABLE"; break;
    }
    return R"({"error":{"code":)" + std::to_string(status) + R"(,"message":)" + json_quote(message) +
           R"(,"status":)" + json_quote(code) + "}}";
}

std::string format_gemini_model(std::string_view model, bool list) {
    std::string entry =
        R"({"name":)" + json_quote("models/" + std::string(model)) + R"(,"displayName":)" + json_quote(model) +
        R"(,"version":"1","supportedGenerationMethods":["generateContent","streamGenerateContent","countTokens"]})";
    return list ? R"({"models":[)" + entry + "]}" : entry;
}

std::string format_gemini_response(std::string_view model, std::string_view thought, std::string_view text,
                                   std::span<const ParsedToolCall> calls, std::string_view finish,
                                   GeminiUsage usage) {
    std::string out = R"({"candidates":[{"index":0,"content":{"role":"model","parts":[)";
    if (!thought.empty()) out += R"({"thought":true,"text":)" + json_quote(thought) + "}";
    if (!text.empty()) {
        if (!thought.empty()) out += ',';
        out += R"({"text":)" + json_quote(text) + "}";
    }
    for (const auto& call : calls) {
        if (out.back() != '[') out += ',';
        const auto args = json::parse(call.arguments_json);
        out += R"({"functionCall":{"name":)" + json_quote(call.name) + R"(,"args":)" +
               (args.ok && args.value.is_object() ? call.arguments_json : "{}") + "}}";
    }
    out += "]}";
    if (!finish.empty()) out += R"(,"finishReason":)" + json_quote(finish);
    out += R"(}],"modelVersion":)" + json_quote(model);
    if (!finish.empty()) {
        const auto thoughts = std::min(usage.thoughts, usage.completion);
        out += R"(,"usageMetadata":{"promptTokenCount":)" + std::to_string(usage.prompt) +
               R"(,"candidatesTokenCount":)" + std::to_string(usage.completion - thoughts) +
               R"(,"totalTokenCount":)" + std::to_string(uint64_t(usage.prompt) + usage.completion) +
               R"(,"cachedContentTokenCount":)" + std::to_string(usage.cached) + R"(,"thoughtsTokenCount":)" +
               std::to_string(thoughts) + "}";
    }
    return out + "}";
}

std::string format_gemini_sse(std::string_view json) { return "data: " + std::string(json) + "\n\n"; }
} // namespace extensa::server
