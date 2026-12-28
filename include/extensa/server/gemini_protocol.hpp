#pragma once
// Gemini GenerateContent wire format. No socket or inference dependencies.
#include "extensa/server/tool_calling.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <optional>
#include <span>

namespace extensa::server {

struct GeminiDefaults {
    std::string reasoning_effort{"low"};
    float temperature{0.7f};
    float top_p{0.95f};
    int32_t top_k{40};
    uint32_t max_tokens{4096};
};

struct GeminiImage {
    std::string media_type;
    std::vector<uint8_t> bytes;
};

struct GeminiRequest {
    GeminiDefaults generation;
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<GeminiImage> images;
    tokenizer::ChatOptions chat_opts;
    ToolParamSchemas tool_schemas;
    std::vector<std::string> required_names; // nonempty only for ANY
    std::vector<std::string> stop_sequences;
    bool include_thoughts{false};
    bool json_output{false};
    std::optional<json::Value> schema;
};

bool parse_gemini_request(std::string_view body, const GeminiDefaults& defaults, GeminiRequest& out,
                          std::string& err, bool count_tokens = false);

struct GeminiUsage {
    uint32_t prompt, completion, cached, thoughts; // completion includes thoughts
};

std::string format_gemini_error(int status, std::string_view message);
std::string format_gemini_model(std::string_view model, bool list);
std::string format_gemini_response(std::string_view model, std::string_view thought, std::string_view text,
                                   std::span<const ParsedToolCall> calls, std::string_view finish = {},
                                   GeminiUsage usage = {});
std::string format_gemini_sse(std::string_view json);

} // namespace extensa::server
