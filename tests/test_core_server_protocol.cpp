#include "test_common.hpp"
#include "extensa/server/gemini_protocol.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_w2_sc6.hpp"
#endif
#include "../src/core/cache_paths.hpp"
#include "../src/ops/cpu_nvfp4_internal.hpp"
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <sys/stat.h>
#endif

void test_tool_calling() {
    using namespace extensa::server;
    // py_json: Python spacing, order and string bytes kept
    EXTENSA_ASSERT(py_json("{\"b\":1,\"a\":[1,2], \"s\":\"x, y: z\"}") == "{\"b\": 1, \"a\": [1, 2], \"s\": \"x, y: z\"}");
    // raw array elements keep the client's key order (json::Value would sort them)
    std::vector<std::string> el;
    EXTENSA_ASSERT(raw_top_level_array(R"({"model":"m","tools":[{"type":"function"},{"z":1,"a":2}],"x":1})", "tools", el));
    EXTENSA_ASSERT(el.size() == 2 && el[1] == R"({"z":1,"a":2})");
    std::vector<std::string> none;
    EXTENSA_ASSERT(!raw_top_level_array(R"({"model":"m"})", "tools", none));
    // history arguments: strings unquoted, other values as json.dumps text, invalid/trailing rejected
    std::vector<std::pair<std::string, std::string>> args;
    EXTENSA_ASSERT(tool_call_prompt_args(R"({"city":"Istanbul","days":3,"o":{"a":true}})", args));
    EXTENSA_ASSERT(args.size() == 3 && args[0].second == "Istanbul" && args[1].second == "3" &&
                   args[2].second == "{\"a\": true}");
    std::vector<std::pair<std::string, std::string>> bad;
    EXTENSA_ASSERT(!tool_call_prompt_args("not json", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":1} trailing)", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":bogus})", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":{]})", bad));
    // model output -> tool calls (untyped fallback + strict RFC 8259 JSON validation)
    std::vector<ParsedToolCall> calls;
    EXTENSA_ASSERT(parse_tool_calls(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>", calls));
    EXTENSA_ASSERT(calls.size() == 2 && calls[0].name == "get_weather" &&
                   calls[0].arguments_json == R"({"city":"Istanbul","days":3})" &&
                   calls[1].name == "ping" && calls[1].arguments_json == "{}");
    // Strict RFC 8259: leading-zero numbers, trailing dots, and raw newlines inside quotes stay valid JSON strings
    EXTENSA_ASSERT(parse_tool_calls(
        "<tool_call>\n<function=check>\n"
        "<parameter=zip>\n01234\n</parameter>\n"
        "<parameter=ver>\n1.\n</parameter>\n"
        "<parameter=raw_nl>\n\"a\nb\"\n</parameter>\n"
        "</function>\n</tool_call>", calls));
    EXTENSA_ASSERT(calls.size() == 1);
    {
        const auto reparsed = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(reparsed.ok && reparsed.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(reparsed.value.get("zip")->is_string() && reparsed.value.get("zip")->as_string() == "01234");
        EXTENSA_ASSERT(reparsed.value.get("ver")->is_string() && reparsed.value.get("ver")->as_string() == "1.");
        EXTENSA_ASSERT(reparsed.value.get("raw_nl")->is_string() && reparsed.value.get("raw_nl")->as_string() == "\"a\nb\"");
    }
    // Schema-aware parameter typing (mirrors qwen4_detector.py): JSON-looking strings stay strings!
    {
        const auto tools_json = extensa::json::parse(R"([
            {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
                "path":{"type":"string"},
                "content":{"type":"string"},
                "count":{"type":["integer","null"]},
                "flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]},
                "meta":{"type":"object"}
            }}}}
        ])");
        EXTENSA_ASSERT(tools_json.ok);
        const ToolParamSchemas schemas = extract_tool_param_schemas(tools_json.value);
        EXTENSA_ASSERT(parse_tool_calls(
            "<tool_call>\n<function=write>\n"
            "<parameter=path>\npackage.json\n</parameter>\n"
            "<parameter=content>\n{\"name\": \"extensa\", \"v\": 1}\n</parameter>\n"
            "<parameter=count>\n4.0\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"z\": 1, \"a\": 2}\n</parameter>\n"
            "</function>\n</tool_call>", calls, &schemas));
        EXTENSA_ASSERT(calls.size() == 1);
        const auto obj = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->is_string() &&
                       obj.value.get("content")->as_string() == R"({"name": "extensa", "v": 1})");
        EXTENSA_ASSERT(obj.value.get("count")->is_int() && obj.value.get("count")->as_i64() == 4);
        EXTENSA_ASSERT(obj.value.get("flag")->is_bool() && obj.value.get("flag")->as_bool());
        EXTENSA_ASSERT(obj.value.get("meta")->is_object());
        // Token-ID-delimited parse_tool_call_body preserves literal "</tool_call>" inside code/file arguments!
        ParsedToolCall lit_call;
        EXTENSA_ASSERT(parse_tool_call_body(
            "\n<function=write>\n<parameter=path>\ntool_calling.cpp\n</parameter>\n"
            "<parameter=content>\nconst char* k = \"</tool_call>\";\n</parameter>\n</function>\n",
            lit_call, &schemas));
        const auto lit_obj = extensa::json::parse(lit_call.arguments_json);
        EXTENSA_ASSERT(lit_obj.ok && lit_obj.value.get("content")->is_string() &&
                       lit_obj.value.get("content")->as_string() == "const char* k = \"</tool_call>\";");
    }
    // Structured array/object recovery: unwrap double-encoded JSON strings and repair lone invalid escapes (e.g. `\d`, `\ `)
    {
        const auto edit_tools = extensa::json::parse(R"([
            {"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{
                "path":{"type":"string"},
                "edits":{"type":"array"},
                "opts":{"type":"object"}
            }}}}
        ])");
        EXTENSA_ASSERT(edit_tools.ok);
        const ToolParamSchemas edit_schemas = extract_tool_param_schemas(edit_tools.value);
        // Double-encoded JSON string for array & object params
        EXTENSA_ASSERT(parse_tool_calls(
            "<tool_call>\n<function=edit>\n"
            "<parameter=path>\na.py\n</parameter>\n"
            "<parameter=edits>\n\"[{\\\"oldText\\\":\\\"x\\\",\\\"newText\\\":\\\"y\\\"}]\"\n</parameter>\n"
            "<parameter=opts>\n\"{\\\"dry\\\":true}\"\n</parameter>\n"
            "</function>\n</tool_call>", calls, &edit_schemas));
        EXTENSA_ASSERT(calls.size() == 1);
        const auto unwrapped = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(unwrapped.ok && unwrapped.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(unwrapped.value.get("edits")->is_array() && unwrapped.value.get("edits")->as_array().size() == 1);
        EXTENSA_ASSERT(unwrapped.value.get("opts")->is_object() && unwrapped.value.get("opts")->get("dry")->as_bool());

        // Lone invalid backslash escape inside JSON string in an array param (e.g. Python regex `\d+` or `\ `)
        EXTENSA_ASSERT(parse_tool_calls(
            "<tool_call>\n<function=edit>\n"
            "<parameter=path>\na.py\n</parameter>\n"
            "<parameter=edits>\n[{\"oldText\":\"re.match('\\d+', s)\",\"newText\":\"re.match('\\w+', s)\\n\"}]\n</parameter>\n"
            "</function>\n</tool_call>", calls, &edit_schemas));
        EXTENSA_ASSERT(calls.size() == 1);
        const auto repaired = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(repaired.ok && repaired.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(repaired.value.get("edits")->is_array() && repaired.value.get("edits")->as_array().size() == 1);
        const auto& first_edit = repaired.value.get("edits")->as_array()[0];
        EXTENSA_ASSERT(first_edit.get("oldText")->as_string() == "re.match('\\d+', s)");
        EXTENSA_ASSERT(first_edit.get("newText")->as_string() == "re.match('\\w+', s)\n");
    }
    std::vector<ParsedToolCall> broken;
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\n<parameter=a>\n1\n", broken));
    EXTENSA_ASSERT(!parse_tool_calls("no calls here", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=>\n</function>\n</tool_call>", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\n</function>\n</tool_call>\ntrailing text", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\ngarbage\n</function>\n</tool_call>", broken));
    std::printf("[PASS] tool_calling helpers (ordered JSON, schema typing, strict RFC 8259, token body)\n");

    // Rendered prompt text must equal encoding_qwen4.py's render_string for the same conversation.
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] tool_calling prompt parity (set EXTENSA_TEST_MODEL_DIR to enable)\n");
        return;
    }
    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    extensa::tokenizer::ChatMessage user;
    user.role = "user";
    user.content = "Weather in Istanbul?";
    extensa::tokenizer::ChatMessage asst;
    asst.role = "assistant";
    extensa::tokenizer::ToolCall tc;
    tc.name = "get_weather";
    tc.id = "c1";
    tc.has_id = true;
    EXTENSA_ASSERT(tool_call_prompt_args(R"({"city":"Istanbul","days":3})", tc.args));
    asst.tool_calls.push_back(tc);
    extensa::tokenizer::ChatMessage tool_msg;
    tool_msg.role = "tool";
    tool_msg.content = "sunny";
    tool_msg.tool_call_id = "c1";
    tool_msg.has_tool_call_id = true;
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "low";
    opts.tools.push_back(py_json(
        R"({"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"));
    const auto with_tools_ids = tok.encode_chat({user, asst, tool_msg}, opts);
    const std::string with_tools = tok.decode(with_tools_ids);
    const std::string expected_tools = "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get current weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Istanbul?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>assistant\n<think>";
    if (with_tools != expected_tools) {
        std::fprintf(stderr, "--- got\n%s\n--- expected\n%s\n", with_tools.c_str(), expected_tools.c_str());
    }
    EXTENSA_ASSERT_MSG(with_tools == expected_tools, "tool prompt differs from encoding_qwen4.py");
    // Verify <tool_call> and </tool_call> are emitted as true control tokens (248058 / 248059), twice each
    const int32_t tc_open_id = tok.special_id("<tool_call>");
    const int32_t tc_close_id = tok.special_id("</tool_call>");
    EXTENSA_ASSERT(tc_open_id == 248058 && tc_close_id == 248059);
    EXTENSA_ASSERT(std::count(with_tools_ids.begin(), with_tools_ids.end(), tc_open_id) == 2);
    EXTENSA_ASSERT(std::count(with_tools_ids.begin(), with_tools_ids.end(), tc_close_id) == 2);

    // Verify tool result reordering matches encoding_qwen4.py (_reorder_tool_results)
    {
        extensa::tokenizer::ChatMessage a2;
        a2.role = "assistant";
        a2.tool_calls.push_back({"lookup", {{"key", "A"}}, "A", true});
        a2.tool_calls.push_back({"lookup", {{"key", "B"}}, "B", true});
        extensa::tokenizer::ChatMessage tb;
        tb.role = "tool"; tb.content = "resB"; tb.tool_call_id = "B"; tb.has_tool_call_id = true;
        extensa::tokenizer::ChatMessage ta;
        ta.role = "tool"; ta.content = "resA"; ta.tool_call_id = "A"; ta.has_tool_call_id = true;
        extensa::tokenizer::ChatOptions ro;
        ro.reasoning_effort = "low";
        ro.add_generation_prompt = false;
        const std::string reordered = tok.decode(tok.encode_chat({a2, tb, ta}, ro));
        const size_t posA = reordered.find("<|im_start|>tool\nresA\n<|im_end|>");
        const size_t posB = reordered.find("<|im_start|>tool\nresB\n<|im_end|>");
        EXTENSA_ASSERT(posA != std::string::npos && posB != std::string::npos && posA < posB);
        // Unresolved ID in a run preserves the entire run untouched
        extensa::tokenizer::ChatMessage tu;
        tu.role = "tool"; tu.content = "resU"; tu.tool_call_id = "unknown"; tu.has_tool_call_id = true;
        const std::string untouched = tok.decode(tok.encode_chat({a2, tb, tu, ta}, ro));
        EXTENSA_ASSERT(untouched.find("resB") < untouched.find("resU") &&
                       untouched.find("resU") < untouched.find("resA"));
    }

    opts.tools.clear();
    const std::string plain = tok.decode(tok.encode_chat({user}, opts));
    EXTENSA_ASSERT_MSG(plain == "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWeather in Istanbul?<|im_end|>\n<|im_start|>assistant\n<think>", "plain prompt differs from encoding_qwen4.py");
    std::printf("[PASS] tool_calling prompt parity + control IDs + tool result reordering\n");
}


void test_streaming_tool_call_parser() {
    using namespace extensa::server;

    const auto tools_json = extensa::json::parse(R"([
        {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
            "path":{"type":"string"},
            "content":{"type":"string"},
            "count":{"type":"integer"},
            "ratio":{"type":"number"},
            "flag":{"type":"boolean"},
            "meta":{"type":"object"},
            "items":{"type":"array"},
            "empty":{"type":"null"}
        }}}},
        {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
    ])");
    EXTENSA_ASSERT(tools_json.ok);
    const ToolParamSchemas schemas = extract_tool_param_schemas(tools_json.value);

    // Helper: run StreamingToolCallParser on a sequence of (is_open, is_close, text) steps with arbitrary chunk size
    auto collect_stream_json = [](const std::vector<ToolStreamEvent>& evs, size_t idx) {
        std::string s;
        for (const auto& e : evs) {
            if (e.index == idx && e.kind == ToolStreamEvent::Kind::ArgsDelta) s += e.json_delta;
        }
        return s;
    };

    // 1. Live string parameter streaming across 1-byte and 3-byte chunk boundaries, CRLF + LF + false-alarm suffix + bare \r
    for (size_t step : {size_t{1}, size_t{3}, size_t{7}, size_t{64}}) {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> all_evs;
        p.on_tool_open(all_evs);
        EXTENSA_ASSERT(all_evs.empty());

        const std::string body =
            "\n<function=write>\n"
            "<parameter=path>\nfile.txt\n</parameter>\n"
            "<parameter=content>\nhello \"world\"\n</paramX\rkept\nline2\r\n</parameter>\n"
            "</function>\n";

        bool saw_start_early = false;
        std::string live_args_before_close;
        const size_t last_param_close = body.rfind("</parameter>");
        for (size_t i = 0; i < body.size(); i += step) {
            std::vector<ToolStreamEvent> chunk_evs;
            p.on_text(std::string_view(body).substr(i, std::min(step, body.size() - i)), chunk_evs);
            for (const auto& e : chunk_evs) {
                if (e.kind == ToolStreamEvent::Kind::ToolStart && i < body.find("<parameter=")) {
                    saw_start_early = true;
                }
                if (e.kind == ToolStreamEvent::Kind::ArgsDelta && i < last_param_close) {
                    live_args_before_close += e.json_delta;
                }
                all_evs.push_back(e);
            }
        }
        p.on_tool_close(all_evs);
        p.finish(all_evs);

        EXTENSA_ASSERT(p.emitted_any_tool() && p.all_valid() && p.tool_count() == 1);
        EXTENSA_ASSERT(p.completed_calls().size() == 1);
        if (step <= 3) {
            EXTENSA_ASSERT(saw_start_early);
            EXTENSA_ASSERT(live_args_before_close.find("hello") != std::string::npos);
        }
        const std::string streamed = collect_stream_json(all_evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("path")->as_string() == "file.txt");
        EXTENSA_ASSERT(obj.value.get("content")->as_string() == "hello \"world\"\n</paramX\rkept\nline2");
    }

    // 2. Literal "</tool_call>" inside string value + UTF-8 multibyte chars (emoji, CJK, Turkish)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        const std::string chunks[] = {
            "\n<function=write>\n<parameter=content>\n",
            "const char* k = \"</tool_call>\"; ",
            "🚀 ",
            "你好世界 ",
            "İstanbul",
            "\r\n</param",
            "eter>\n</function>\n",
        };
        for (const auto& c : chunks) p.on_text(c, evs);
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.completed_calls().size() == 1);
        const std::string streamed = collect_stream_json(evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->as_string() ==
                       "const char* k = \"</tool_call>\"; 🚀 你好世界 İstanbul");
    }

    // 3. Typed non-string params (integer, number, boolean, object, array, null) + untyped RFC 8259 strict fallback
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        const std::string body =
            "\n<function=write>\n"
            "<parameter=count>\n4.0\n</parameter>\n"
            "<parameter=ratio>\n-3.25\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"z\": 1, \"a\": [2, 3]}\n</parameter>\n"
            "<parameter=items>\n[\"x\", 2, false]\n</parameter>\n"
            "<parameter=empty>\nnull\n</parameter>\n"
            "<parameter=zip>\n01234\n</parameter>\n"
            "<parameter=ver>\n1.\n</parameter>\n"
            "</function>\n";
        for (size_t i = 0; i < body.size(); i += 2) {
            p.on_text(std::string_view(body).substr(i, std::min<size_t>(2, body.size() - i)), evs);
        }
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.completed_calls().size() == 1);
        const std::string streamed = collect_stream_json(evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("count")->is_int() && obj.value.get("count")->as_i64() == 4);
        EXTENSA_ASSERT(obj.value.get("ratio")->is_double() && std::fabs(obj.value.get("ratio")->as_f64() + 3.25) < 1e-9);
        EXTENSA_ASSERT(obj.value.get("flag")->is_bool() && obj.value.get("flag")->as_bool());
        EXTENSA_ASSERT(obj.value.get("meta")->is_object() && obj.value.get("meta")->get("z")->as_i64() == 1);
        EXTENSA_ASSERT(obj.value.get("items")->is_array() && obj.value.get("items")->as_array().size() == 3);
        EXTENSA_ASSERT(obj.value.get("empty")->is_null());
        EXTENSA_ASSERT(obj.value.get("zip")->is_string() && obj.value.get("zip")->as_string() == "01234");
        EXTENSA_ASSERT(obj.value.get("ver")->is_string() && obj.value.get("ver")->as_string() == "1.");
    }

    // 4. Multiple tool calls + zero-arg tool
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\n<function=ping>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.on_text("\n", evs);
        p.on_tool_open(evs);
        p.on_text("\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.tool_count() == 2 && p.completed_calls().size() == 2);
        EXTENSA_ASSERT(p.completed_calls()[0].name == "ping" && p.completed_calls()[0].arguments_json == "{}");
        EXTENSA_ASSERT(p.completed_calls()[1].name == "write" && p.completed_calls()[1].arguments_json == R"({"path":"a.txt"})");
        EXTENSA_ASSERT(collect_stream_json(evs, 0) == "{}");
        EXTENSA_ASSERT(collect_stream_json(evs, 1) == R"({"path":"a.txt"})");
    }

    // 5. Malformed-before-start fallback (raw_text preserved, emitted_any_tool == false)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\nnot a valid function tag\n", evs);
        p.on_tool_close(evs);
        p.finish(evs);
        EXTENSA_ASSERT(!p.emitted_any_tool() && !p.all_valid() && p.completed_calls().empty());
        EXTENSA_ASSERT(evs.empty());
        EXTENSA_ASSERT(p.raw_text() == "<tool_call>\nnot a valid function tag\n</tool_call>");
    }

    // 6. Cutoff at finish() mid-string-param (and after a prior completed tool call)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\n<function=ping>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.on_tool_open(evs);
        p.on_text("\n<function=write>\n<parameter=content>\npartial\n</pa", evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.emitted_any_tool() && !p.all_valid() && p.tool_count() == 2);
        EXTENSA_ASSERT(p.completed_calls().size() == 2 && p.completed_calls()[0].name == "ping" &&
                       p.completed_calls()[1].name == "write");
        const std::string trunc_json = collect_stream_json(evs, 1);
        const auto obj = extensa::json::parse(trunc_json);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), trunc_json.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->as_string() == "partial\n</pa");
        bool saw_end_1 = false;
        for (const auto& e : evs) {
            if (e.index == 1 && e.kind == ToolStreamEvent::Kind::ToolEnd) saw_end_1 = true;
        }
        EXTENSA_ASSERT(saw_end_1);
    }

    // 7. Python literals for a boolean, as in the calls that the chat template shows to the model
    {
        for (const auto& [word, value] : {std::pair{"True", "true"}, std::pair{"False", "false"}, std::pair{"true", "true"}, std::pair{"TRUE", "\"TRUE\""}}) {
            StreamingToolCallParser p(&schemas);
            std::vector<ToolStreamEvent> evs;
            p.on_tool_open(evs);
            p.on_text(std::string("\n<function=write>\n<parameter=flag>\n") + word + "\n</parameter>\n<parameter=path>\nTrue\n</parameter>\n</function>\n", evs);
            p.on_tool_close(evs);
            p.finish(evs);
            const std::string expected = std::string("{\"flag\":") + value + ",\"path\":\"True\"}";
            EXTENSA_ASSERT_MSG(collect_stream_json(evs, 0) == expected, collect_stream_json(evs, 0).c_str());
        }
    }

    std::printf("[PASS] streaming_tool_call_parser (live 1B/3B split, CRLF, literal tag, types, multi, zero-arg, fallback, cutoff, UTF-8)\n");
}


void test_tool_choice_runner() {
    using namespace extensa::server;

    // 1. Tokenizer-independent tests: Auto / None / disable_parallel
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::None;
        ToolChoiceRunner runner(spec, nullptr, 248058, 248059);
        EXTENSA_ASSERT(runner.is_active() && !runner.is_constraining());
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), 248058));
        EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), 100));
        EXTENSA_ASSERT(!runner.should_stop_after_tool());
    }
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Auto;
        spec.disable_parallel = true;
        ToolChoiceRunner runner(spec, nullptr, 248058, 248059);
        runner.set_activate_after(248069);  // </think>
        EXTENSA_ASSERT(!runner.is_active());
        // </tool_call> inside <think> must NOT trigger saw_first_tool_close!
        EXTENSA_ASSERT(runner.accept_token(248059));
        EXTENSA_ASSERT(!runner.saw_first_tool_close() && !runner.should_stop_after_tool());
        // Accepting </think> activates runner
        EXTENSA_ASSERT(runner.accept_token(248069));
        EXTENSA_ASSERT(runner.is_active() && !runner.should_stop_after_tool());
        // First </tool_call> after activation triggers should_stop_after_tool()
        EXTENSA_ASSERT(runner.accept_token(248059));
        EXTENSA_ASSERT(runner.saw_first_tool_close() && runner.should_stop_after_tool());
    }

    // 2. Real Qwen4Tokenizer tests: Named, Required (multi-tool + prefix overlap), activate_after </think> vs immediate
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[PASS] tool_choice_runner (basic; set EXTENSA_TEST_MODEL_DIR for tokenizer checks)\n");
        return;
    }

    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    const int32_t tc_open = tok.special_id("<tool_call>");
    const int32_t tc_close = tok.special_id("</tool_call>");
    const int32_t think_end = tok.special_id("</think>");
    EXTENSA_ASSERT(tc_open >= 0 && tc_close >= 0 && think_end >= 0);

    // 2a. Named forced prefix — immediate activation (effort=off)
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = "get_weather";
        spec.disable_parallel = true;
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        EXTENSA_ASSERT(runner.is_active() && runner.is_constraining());
        const auto drafts = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!drafts.empty() && drafts[0] == tc_open);
        std::string decoded;
        for (int32_t id : drafts) {
            EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), id));
            EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), id == 10 ? 11 : 10));
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded += tok.decode_token(id);
        }
        EXTENSA_ASSERT(!runner.is_constraining());
        EXTENSA_ASSERT(decoded == "<tool_call>\n<function=get_weather>\n");
        EXTENSA_ASSERT(!runner.should_stop_after_tool());
        EXTENSA_ASSERT(runner.accept_token(tc_close));
        EXTENSA_ASSERT(runner.should_stop_after_tool());
    }

    // 2b. Named forced prefix — deferred activation after </think>
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = "ping";
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(think_end);
        EXTENSA_ASSERT(!runner.is_active() && runner.is_constraining());
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        EXTENSA_ASSERT(runner.accept_token(42));
        EXTENSA_ASSERT(!runner.is_active());
        EXTENSA_ASSERT(runner.accept_token(think_end));
        EXTENSA_ASSERT(runner.is_active());
        const auto drafts = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!drafts.empty() && drafts[0] == tc_open);
    }

    // 2c. Required forced prefix + NameSpan constraint + single-match forced suffix + full-vocab selection
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = {"get_weather", "search", "search_web"};
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        const auto pfx = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!pfx.empty() && pfx[0] == tc_open);
        std::string decoded_pfx;
        for (int32_t id : pfx) {
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded_pfx += tok.decode_token(id);
        }
        EXTENSA_ASSERT(decoded_pfx == "<tool_call>\n<function=");
        EXTENSA_ASSERT(runner.is_constraining() && runner.state().phase == ToolChoiceRunner::Phase::NameSpan);
        // Multiple targets match empty name_buf -> no forced draft yet
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        // Control tokens and non-matching pieces rejected
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), tc_open));
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), tc_close));
        const auto bad_ids = tok.encode("delete", false);
        EXTENSA_ASSERT(!bad_ids.empty() && !runner.is_token_allowed(runner.state(), bad_ids[0]));

        // Test full-vocab selector ignores high-logit invalid token and picks valid name prefix token
        const auto get_ids = tok.encode("get", false);
        EXTENSA_ASSERT(get_ids.size() == 1);
        EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), get_ids[0]));
        std::vector<float> logits(tok.vocab_size(), -10.0f);
        logits[static_cast<size_t>(bad_ids[0])] = 100.0f;
        logits[static_cast<size_t>(get_ids[0])] = 5.0f;
        const int32_t best = runner.select_best_allowed_full_vocab_state(runner.state(), logits.data(), tok.vocab_size());
        EXTENSA_ASSERT(best == get_ids[0]);

        // Accept "get" -> uniquely narrows to "get_weather>", so forced_draft_tokens completes "_weather>"!
        EXTENSA_ASSERT(runner.accept_token(get_ids[0]));
        EXTENSA_ASSERT(runner.is_constraining());
        const auto tail_forced = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!tail_forced.empty());
        std::string tail_str;
        for (int32_t id : tail_forced) {
            EXTENSA_ASSERT(runner.accept_token(id));
            tail_str += tok.decode_token(id);
        }
        EXTENSA_ASSERT(tail_str == "_weather>");
        EXTENSA_ASSERT(!runner.is_constraining());
    }

    // 2d. Required with prefix-overlapping names ("search" vs "search_web") + ">\n" completion
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = {"search", "search_web"};
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        for (int32_t id : runner.forced_draft_tokens(16)) EXTENSA_ASSERT(runner.accept_token(id));
        const auto search_ids = tok.encode("search", false);
        for (int32_t id : search_ids) EXTENSA_ASSERT(runner.accept_token(id));
        // Still ambiguous between "search>" and "search_web>"
        EXTENSA_ASSERT(runner.is_constraining());
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        const auto gt_nl = tok.encode(">\n", false);
        EXTENSA_ASSERT(!gt_nl.empty());
        // Accepting ">\n" (or ">") closes "search>" and exits constraining!
        for (int32_t id : gt_nl) {
            if (runner.is_constraining()) EXTENSA_ASSERT(runner.accept_token(id));
        }
        EXTENSA_ASSERT(!runner.is_constraining());
    }

    std::printf("[PASS] tool_choice_runner (Named, Required, NameSpan, overlap, </think> defer, disable_parallel, full-vocab)\n");
}


void test_anthropic_protocol() {
    using namespace extensa::server;

    AnthropicDefaults defs;
    defs.model_id = "extensa-qwen4";
    defs.reasoning_effort = "low";
    defs.temperature = 0.7f;
    defs.top_p = 0.95f;
    defs.top_k = 40;

    AnthropicRequest req;
    std::string etype, emsg;

    // 1. Validation errors: missing/non-positive max_tokens, missing/empty messages
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(etype == "invalid_request_error");
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":0,"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":-5,"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":16,"messages":[]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":16,"messages":[{"role":"system","content":"x"}]})", defs, req, etype, emsg));

    // 2. system string & block array + thinking modes + output_config.effort
    {
        const std::string body = R"({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "system": "Be concise.",
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.model == "claude-sonnet-4-5" && req.max_tokens == 512);
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "off");  // disabled wins over output_config.effort
        EXTENSA_ASSERT(req.messages.size() == 2 && req.messages[0].role == "system" && req.messages[0].content == "Be concise.");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "system": [
                {"type": "text", "text": "Part 1.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Part 2."}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.model == "extensa-qwen4");
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
        EXTENSA_ASSERT(req.messages.size() == 2 && req.messages[0].content == "Part 1.\n\nPart 2.");
    }
    {
        for (int budget : {1, 2048, 2049, 16384, 24000}) {
            for (bool explicit_effort : {false, true}) {
                const std::string body = R"({"max_tokens":256,"thinking":{"type":"enabled","budget_tokens":)" +
                    std::to_string(budget) + "}," + (explicit_effort ? R"("output_config":{"effort":"high"},)" : "") +
                    R"("messages":[{"role":"user","content":"Hi"}]})";
                EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
                EXTENSA_ASSERT(req.chat_opts.reasoning_effort == (explicit_effort ? "high" : "low"));
            }
        }
    }
    {
        // enabled without budget_tokens (absent or null) preserves "high" default, overridden by output_config.effort.
        for (const std::string& th : {std::string(R"({"type":"enabled"})"),
                                      std::string(R"({"type":"enabled","budget_tokens":null})")}) {
            const std::string body = R"({"max_tokens":256,"thinking":)" + th +
                R"(,"messages":[{"role":"user","content":"Hi"}]})";
            EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
            EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "high");
        }
        for (const std::string& effort : {std::string("low"), std::string("xhigh")}) {
            const std::string body = R"({"max_tokens":256,"thinking":{"type":"enabled"},"output_config":{"effort":")" +
                effort + R"("},"messages":[{"role":"user","content":"Hi"}]})";
            EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
            EXTENSA_ASSERT(req.chat_opts.reasoning_effort == effort);
        }
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
    }

    // 3. Full multi-turn tool_use (ordered object input) + tool_result mixed with user text + tools + tool_choice
    {
        const std::string body = R"({
            "model": "claude-opus-4-6",
            "max_tokens": 1024,
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 20,
            "stream": true,
            "stop_sequences": ["STOP1", "STOP2"],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "z_city": {"type": "string"},
                            "a_days": {"type": "integer"}
                        },
                        "required": ["z_city"]
                    }
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": "Weather in Istanbul?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Need weather tool."},
                    {"type": "redacted_thinking", "data": "abc"},
                    {"type": "text", "text": "Checking..."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"z_city": "Istanbul", "a_days": 3}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "Also check tomorrow."},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": false, "content": [
                        {"type": "text", "text": "Sunny 22C"},
                        {"type": "text", "text": "Wind 5kt"}
                    ]}
                ]}
            ]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.stream && req.stop_sequences.size() == 2 && req.stop_sequences[0] == "STOP1");
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::Tool &&
                       req.tool_choice.name == "get_weather" && req.tool_choice.disable_parallel_tool_use);
        EXTENSA_ASSERT(req.tool_names.size() == 1 && req.tool_names[0] == "get_weather");
        EXTENSA_ASSERT(req.chat_opts.tools.size() == 1);
        // Key order in input_schema preserved ("z_city" before "a_days")
        EXTENSA_ASSERT(req.chat_opts.tools[0].find("\"z_city\"") < req.chat_opts.tools[0].find("\"a_days\""));
        EXTENSA_ASSERT(req.tool_schemas.at("get_weather").at("z_city") == ParamType::String);
        EXTENSA_ASSERT(req.tool_schemas.at("get_weather").at("a_days") == ParamType::Integer);

        // Messages: user, assistant, tool (emitted before interleaved user text!), user
        EXTENSA_ASSERT(req.messages.size() == 4);
        EXTENSA_ASSERT(req.messages[1].role == "assistant" &&
                       req.messages[1].reasoning_content == "Need weather tool." &&
                       req.messages[1].content == "Checking..." &&
                       req.messages[1].tool_calls.size() == 1 &&
                       req.messages[1].tool_calls[0].id == "toolu_1" &&
                       req.messages[1].tool_calls[0].args.size() == 2 &&
                       req.messages[1].tool_calls[0].args[0].first == "z_city" &&
                       req.messages[1].tool_calls[0].args[0].second == "Istanbul" &&
                       req.messages[1].tool_calls[0].args[1].first == "a_days" &&
                       req.messages[1].tool_calls[0].args[1].second == "3");
        EXTENSA_ASSERT(req.messages[2].role == "tool" && req.messages[2].tool_call_id == "toolu_1" &&
                       req.messages[2].content == "Sunny 22C\nWind 5kt");
        EXTENSA_ASSERT(req.messages[3].role == "user" && req.messages[3].content == "Also check tomorrow.");
    }

    // 4. tool_choice none / any / validation errors
    {
        const std::string tc_none = R"({
            "max_tokens": 32,
            "tools": [{"name":"t","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(tc_none, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::None);
        EXTENSA_ASSERT(req.chat_opts.tools.empty() && req.tool_names.empty());

        const std::string tc_any_ok = R"({
            "max_tokens": 32,
            "tools": [{"name":"t","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(tc_any_ok, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::Any);

        // Errors: any with no tools, tool with unknown name
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"max_tokens":32,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]})",
            defs, req, etype, emsg));
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"max_tokens":32,"tools":[{"name":"t","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"missing"},"messages":[{"role":"user","content":"hi"}]})",
            defs, req, etype, emsg));
    }

    // 5. Non-streaming JSON response + error JSON formatting
    {
        const std::string err_json = format_anthropic_error("authentication_error", "bad key");
        const auto ep = extensa::json::parse(err_json);
        EXTENSA_ASSERT(ep.ok && ep.value.get("type")->as_string() == "error" &&
                       ep.value.get("error")->get("type")->as_string() == "authentication_error" &&
                       ep.value.get("error")->get("message")->as_string() == "bad key");

        AnthropicResponseData resp;
        resp.id = "msg_test_1";
        resp.model = "extensa-qwen4";
        resp.thinking = "Let me check.";
        resp.text = "Calling tool.";
        resp.tool_uses.push_back({"toolu_0", "get_weather", R"({"city":"Istanbul","days":3})"});
        resp.stop_reason = "tool_use";
        resp.usage = {120, 45, 80, 0};

        const std::string json_str = format_anthropic_response(resp);
        const auto rp = extensa::json::parse(json_str);
        EXTENSA_ASSERT_MSG(rp.ok && rp.value.is_object(), json_str.c_str());
        EXTENSA_ASSERT(rp.value.get("id")->as_string() == "msg_test_1");
        EXTENSA_ASSERT(rp.value.get("type")->as_string() == "message");
        EXTENSA_ASSERT(rp.value.get("role")->as_string() == "assistant");
        EXTENSA_ASSERT(rp.value.get("stop_reason")->as_string() == "tool_use");
        EXTENSA_ASSERT(rp.value.get("stop_sequence")->is_null());
        const auto& content = rp.value.get("content")->as_array();
        EXTENSA_ASSERT(content.size() == 3);
        EXTENSA_ASSERT(content[0].get("type")->as_string() == "thinking" && content[0].get("thinking")->as_string() == "Let me check.");
        EXTENSA_ASSERT(content[1].get("type")->as_string() == "text" && content[1].get("text")->as_string() == "Calling tool.");
        EXTENSA_ASSERT(content[2].get("type")->as_string() == "tool_use" &&
                       content[2].get("id")->as_string() == "toolu_0" &&
                       content[2].get("name")->as_string() == "get_weather" &&
                       content[2].get("input")->is_object() &&
                       content[2].get("input")->get("city")->as_string() == "Istanbul" &&
                       content[2].get("input")->get("days")->as_i64() == 3);
        EXTENSA_ASSERT(rp.value.get("usage")->get("input_tokens")->as_i64() == 120 &&
                       rp.value.get("usage")->get("output_tokens")->as_i64() == 45 &&
                       rp.value.get("usage")->get("cache_read_input_tokens")->as_i64() == 80);
    }

    // 6. Full AnthropicSseFormatter event sequence
    {
        AnthropicSseFormatter sse;
        std::string stream_out;
        stream_out += sse.message_start("msg_sse_1", "extensa-qwen4", {100, 0, 50, 0});
        stream_out += sse.thinking_delta("Step 1. ");
        stream_out += sse.thinking_delta("Step 2.");
        stream_out += sse.text_delta("Hello ");
        stream_out += sse.text_delta("world");
        stream_out += sse.tool_use_start("toolu_0", "get_weather");
        stream_out += sse.tool_use_delta("{\"city\":");
        stream_out += sse.tool_use_delta("\"Istanbul\"}");
        stream_out += sse.close_current_block();
        stream_out += sse.finish("tool_use", {100, 33, 50, 0});

        // Parse every SSE frame ("event: X\ndata: Y\n\n")
        struct Frame { std::string event; extensa::json::Value data; };
        std::vector<Frame> frames;
        size_t pos = 0;
        while (pos < stream_out.size()) {
            const size_t sep = stream_out.find("\n\n", pos);
            EXTENSA_ASSERT(sep != std::string::npos);
            const std::string block = stream_out.substr(pos, sep - pos);
            pos = sep + 2;
            const size_t nl = block.find('\n');
            EXTENSA_ASSERT(nl != std::string::npos);
            EXTENSA_ASSERT(block.rfind("event: ", 0) == 0);
            EXTENSA_ASSERT(block.substr(nl + 1, 6) == "data: ");
            const std::string ev_name = block.substr(7, nl - 7);
            const std::string data_str = block.substr(nl + 7);
            const auto jp = extensa::json::parse(data_str);
            EXTENSA_ASSERT_MSG(jp.ok && jp.value.is_object(), data_str.c_str());
            EXTENSA_ASSERT(jp.value.get("type")->as_string() == ev_name);
            frames.push_back({ev_name, jp.value});
        }

        // Exact expected event sequence:
        // 0: message_start
        // 1: content_block_start (idx 0, thinking)
        // 2: content_block_delta (idx 0, thinking_delta)
        // 3: content_block_delta (idx 0, thinking_delta)
        // 4: content_block_delta (idx 0, signature_delta)
        // 5: content_block_stop  (idx 0)
        // 6: content_block_start (idx 1, text)
        // 7: content_block_delta (idx 1, text_delta)
        // 8: content_block_delta (idx 1, text_delta)
        // 9: content_block_stop  (idx 1)
        // 10: content_block_start (idx 2, tool_use)
        // 11: content_block_delta (idx 2, input_json_delta)
        // 12: content_block_delta (idx 2, input_json_delta)
        // 13: content_block_stop  (idx 2)
        // 14: message_delta (stop_reason="tool_use", output_tokens=33)
        // 15: message_stop
        EXTENSA_ASSERT(frames.size() == 16);
        EXTENSA_ASSERT(frames[0].event == "message_start" &&
                       frames[0].data.get("message")->get("id")->as_string() == "msg_sse_1");
        EXTENSA_ASSERT(frames[1].event == "content_block_start" && frames[1].data.get("index")->as_i64() == 0 &&
                       frames[1].data.get("content_block")->get("type")->as_string() == "thinking");
        EXTENSA_ASSERT(frames[2].event == "content_block_delta" && frames[2].data.get("delta")->get("type")->as_string() == "thinking_delta");
        EXTENSA_ASSERT(frames[4].event == "content_block_delta" && frames[4].data.get("delta")->get("type")->as_string() == "signature_delta");
        EXTENSA_ASSERT(frames[5].event == "content_block_stop" && frames[5].data.get("index")->as_i64() == 0);
        EXTENSA_ASSERT(frames[6].event == "content_block_start" && frames[6].data.get("index")->as_i64() == 1 &&
                       frames[6].data.get("content_block")->get("type")->as_string() == "text");
        EXTENSA_ASSERT(frames[9].event == "content_block_stop" && frames[9].data.get("index")->as_i64() == 1);
        EXTENSA_ASSERT(frames[10].event == "content_block_start" && frames[10].data.get("index")->as_i64() == 2 &&
                       frames[10].data.get("content_block")->get("type")->as_string() == "tool_use" &&
                       frames[10].data.get("content_block")->get("id")->as_string() == "toolu_0");
        EXTENSA_ASSERT(frames[11].event == "content_block_delta" &&
                       frames[11].data.get("delta")->get("type")->as_string() == "input_json_delta" &&
                       frames[11].data.get("delta")->get("partial_json")->as_string() == "{\"city\":");
        EXTENSA_ASSERT(frames[13].event == "content_block_stop" && frames[13].data.get("index")->as_i64() == 2);
        EXTENSA_ASSERT(frames[14].event == "message_delta" &&
                       frames[14].data.get("delta")->get("stop_reason")->as_string() == "tool_use" &&
                       frames[14].data.get("delta")->get("stop_sequence")->is_null() &&
                       frames[14].data.get("usage")->get("output_tokens")->as_i64() == 33);
        EXTENSA_ASSERT(frames[15].event == "message_stop");
        EXTENSA_ASSERT(!sse.has_open_block() && sse.next_block_index() == 3);

        // Verify stop_sequence serialization in finish()
        AnthropicSseFormatter sse2;
        const std::string fin = sse2.finish("stop_sequence", {10, 5, 0, 0}, "END_TAG", true);
        EXTENSA_ASSERT(fin.find("\"stop_sequence\":\"END_TAG\"") != std::string::npos);
    }

    std::printf("[PASS] anthropic_protocol (parse, thinking/effort, tool_use/tool_result, tool_choice, JSON & SSE formatter)\n");
}


void test_http_transport_helpers() {
    using namespace extensa::server;

    // 1. Transfer-Encoding: chunked decoder (multi-chunk, hex upper/lower, extensions, trailers, malformed, size cap)
    {
        std::string out, err;
        size_t consumed = 0;
        const std::string raw =
            "5;ext=1\r\nHello\r\n"
            "a\r\n, chunked \r\n"
            "6\r\nworld!\r\n"
            "0\r\nX-Trailer: ok\r\n\r\n";
        const auto st = decode_chunked_body(raw, out, 1024, &consumed, &err);
        EXTENSA_ASSERT_MSG(st == HttpReadStatus::Ok, err.c_str());
        EXTENSA_ASSERT(out == "Hello, chunked world!" && consumed == raw.size());

        // Zero-length body
        EXTENSA_ASSERT(decode_chunked_body("0\r\n\r\n", out, 1024, &consumed) == HttpReadStatus::Ok &&
                       out.empty() && consumed == 5);
        // Incomplete cases
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHel", out, 1024) == HttpReadStatus::Incomplete);
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHello\r", out, 1024) == HttpReadStatus::Incomplete);
        EXTENSA_ASSERT(decode_chunked_body("0\r\n", out, 1024) == HttpReadStatus::Incomplete);
        // Malformed cases
        EXTENSA_ASSERT(decode_chunked_body("zz\r\nhi\r\n0\r\n\r\n", out, 1024) == HttpReadStatus::BadRequest);
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHelloXX0\r\n\r\n", out, 1024) == HttpReadStatus::BadRequest);
        // PayloadTooLarge (normal + overflow guard)
        EXTENSA_ASSERT(decode_chunked_body("10\r\n0123456789abcdef\r\n0\r\n\r\n", out, 8) == HttpReadStatus::PayloadTooLarge);
        EXTENSA_ASSERT(decode_chunked_body("ffffffffffffffff\r\n", out, 1024) == HttpReadStatus::PayloadTooLarge);
    }

    // 2. parse_http_headers & is_http_authorized (x-api-key + Bearer)
    {
        HttpRequest req;
        std::string err;
        const std::string hdrs =
            "POST /v1/messages?beta=true HTTP/1.1\r\n"
            "Host: 127.0.0.1:8087\r\n"
            "X-Api-Key: secret-123\r\n"
            "Anthropic-Version: 2023-06-01\r\n"
            "Anthropic-Beta: prompt-caching-2024-07-31\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Expect: 100-continue";
        EXTENSA_ASSERT_MSG(parse_http_headers(hdrs, req, &err), err.c_str());
        EXTENSA_ASSERT(req.method == "POST" && req.path == "/v1/messages" && req.http_version == "HTTP/1.1");
        EXTENSA_ASSERT(req.x_api_key == "secret-123" && req.anthropic_version == "2023-06-01" &&
                       req.anthropic_beta == "prompt-caching-2024-07-31");
        EXTENSA_ASSERT(req.chunked && req.expect_continue);

        ServerConfig cfg;
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // auth off
        cfg.api_key = "secret-123";
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // x-api-key match
        req.x_api_key = "secret-124";
        EXTENSA_ASSERT(!is_http_authorized(req, cfg));
        req.authorization = "bearer secret-123";
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // Bearer match (case-insensitive scheme)
        req.authorization = "Bearer secret-12";
        EXTENSA_ASSERT(!is_http_authorized(req, cfg));

        // Malformed headers
        HttpRequest bad;
        EXTENSA_ASSERT(!parse_http_headers("BADLINE", bad));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nContent-Length: abc", bad));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6", bad));
    }

    // 3. Socketpair tests: Expect: 100-continue, chunked read_http_request, 413 without 100-continue, is_client_disconnected
    {
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        EXTENSA_ASSERT(!is_client_disconnected(fds[0]));

        std::string continue_reply;
        std::thread cli([&]() {
            const std::string h =
                "POST /v1/messages HTTP/1.1\r\n"
                "Content-Length: 13\r\n"
                "Expect: 100-continue\r\n\r\n";
            EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], h.data(), h.size()) ==
                           static_cast<extensa::compat::ssize_t>(h.size()));
            char buf[64]{};
            const extensa::compat::ssize_t n = extensa::compat::socket_recv(fds[1], buf, sizeof(buf), 0);
            if (n > 0) continue_reply.assign(buf, static_cast<size_t>(n));
            const std::string body = "{\"hello\":123}";
            EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], body.data(), body.size()) ==
                           static_cast<extensa::compat::ssize_t>(body.size()));
        });
        HttpRequest req;
        std::string err;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/5000, /*max_body_bytes=*/1024, &err);
        cli.join();
        EXTENSA_ASSERT_MSG(st == HttpReadStatus::Ok, err.c_str());
        EXTENSA_ASSERT(continue_reply == "HTTP/1.1 100 Continue\r\n\r\n");
        EXTENSA_ASSERT(req.body == "{\"hello\":123}");
        extensa::compat::close_socket(fds[1]);
        EXTENSA_ASSERT(is_client_disconnected(fds[0]));
        extensa::compat::close_socket(fds[0]);
    }
    {
        // Oversized Content-Length + Expect: 100-continue -> immediate PayloadTooLarge without sending 100 Continue
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        const std::string h =
            "POST /v1/messages HTTP/1.1\r\n"
            "Content-Length: 2048\r\n"
            "Expect: 100-continue\r\n\r\n";
        EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], h.data(), h.size()) ==
                       static_cast<extensa::compat::ssize_t>(h.size()));
        HttpRequest req;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/2000, /*max_body_bytes=*/128);
        EXTENSA_ASSERT(st == HttpReadStatus::PayloadTooLarge && req.path == "/v1/messages");
        extensa::compat::close_socket(fds[0]);
        extensa::compat::close_socket(fds[1]);
    }
    {
        // Chunked request streamed in tiny pieces over socketpair
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        std::thread cli([&]() {
            const std::string full =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Transfer-Encoding: chunked\r\n\r\n"
                "4\r\n{\"a\"\r\n"
                "3\r\n:1}\r\n"
                "0\r\n\r\n";
            for (size_t i = 0; i < full.size(); i += 5) {
                const size_t n = std::min<size_t>(5, full.size() - i);
                EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], full.data() + i, n) ==
                               static_cast<extensa::compat::ssize_t>(n));
            }
        });
        HttpRequest req;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/5000, /*max_body_bytes=*/1024);
        cli.join();
        EXTENSA_ASSERT(st == HttpReadStatus::Ok && req.chunked && req.body == "{\"a\":1}");
        extensa::compat::close_socket(fds[0]);
        extensa::compat::close_socket(fds[1]);
    }

    // 4. StopSequenceFilter::matched() / matched_stop()
    {
        StopSequenceFilter sf({"STOP_B", "STOP_A"});
        EXTENSA_ASSERT(!sf.matched());
        std::string emit;
        EXTENSA_ASSERT(!sf.push("hello ST", emit) && emit == "hello ");
        EXTENSA_ASSERT(sf.push("OP_A world", emit) && emit.empty());
        EXTENSA_ASSERT(sf.matched() && sf.matched_stop() == "STOP_A");
    }

    std::printf("[PASS] http_transport_helpers (chunked, auth Bearer+x-api-key, 100-continue, 413, disconnect, stop_filter)\n");
}


void test_p1_cpu_topology_physical_cores() {
    using namespace extensa::ops;

    // 1. CPU list string parsing
    {
        EXTENSA_ASSERT(parse_cpu_list_string("").empty());
        EXTENSA_ASSERT((parse_cpu_list_string("0") == std::vector<uint32_t>{0}));
        EXTENSA_ASSERT((parse_cpu_list_string("0,8\n") == std::vector<uint32_t>{0, 8}));
        EXTENSA_ASSERT((parse_cpu_list_string("0-5") == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
        EXTENSA_ASSERT((parse_cpu_list_string("0, 2-4, 7-8\r\n") == std::vector<uint32_t>{0, 2, 3, 4, 7, 8}));
    }

    // 2. Non-hybrid 8C/16T AMD Ryzen 5700G (sibling pairs (0,8)..(7,15))
    {
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 8; ++c) {
            sibs[c] = {c, c + 8};
            sibs[c + 8] = {c, c + 8};
        }
        const auto plan = build_cpu_topology_plan(16, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
        EXTENSA_ASSERT(plan.default_threads == 8u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
        for (uint32_t i = 0; i < 8; ++i) EXTENSA_ASSERT(plan.all_cpus[i] == i);
    }

    // 3. Non-hybrid 8C/16T interleaved SMT (sibling pairs (0,1), (2,3), ..., (14,15))
    {
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 16; c += 2) {
            sibs[c] = {c, c + 1};
            sibs[c + 1] = {c, c + 1};
        }
        const auto plan = build_cpu_topology_plan(16, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 2, 4, 6, 8, 10, 12, 14}));
        EXTENSA_ASSERT(plan.default_threads == 8u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
    }

    // 4. Non-hybrid 6C/12T Intel i5-10500H (sibling pairs (0,6)..(5,11))
    {
        std::vector<std::vector<uint32_t>> sibs(12);
        for (uint32_t c = 0; c < 6; ++c) {
            sibs[c] = {c, c + 6};
            sibs[c + 6] = {c, c + 6};
        }
        const auto plan = build_cpu_topology_plan(12, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
        EXTENSA_ASSERT(plan.default_threads == 6u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 12u);
    }

    // 5. Intel hybrid Core Ultra 7 255H (6P + 8E + 2 LP-E, no HT)
    {
        const auto p = parse_cpu_list_string("0-5");
        const auto e = parse_cpu_list_string("6-13");
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 16; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(16, p, e, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 14u);
        EXTENSA_ASSERT(plan.default_threads == 14u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
        // Wave 3A-4: 6P+4E = 10T stays the active default; 6P+6E = 12T is the online-probe middle arm.
        EXTENSA_ASSERT(plan.p_core_count == 6u);
        EXTENSA_ASSERT(plan.hybrid_default_active == 10u);
        EXTENSA_ASSERT(plan.hybrid_mid_active == 12u);
        // LP-E cores 14, 15 must appear last (outside physical_cpus)
        EXTENSA_ASSERT(plan.all_cpus[14] == 14u && plan.all_cpus[15] == 15u);
    }

    // 6. Intel hybrid with HT P-cores (8P/16T + 16E = 24 physical, hw=32)
    {
        const auto p = parse_cpu_list_string("0-15");
        const auto e = parse_cpu_list_string("16-31");
        std::vector<std::vector<uint32_t>> sibs(32);
        for (uint32_t c = 0; c < 16; c += 2) {
            sibs[c] = {c, c + 1};
            sibs[c + 1] = {c, c + 1};
        }
        for (uint32_t c = 16; c < 32; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(32, p, e, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 24u);
        EXTENSA_ASSERT(plan.physical_cpus[0] == 0u && plan.physical_cpus[1] == 2u && plan.physical_cpus[7] == 14u);
        EXTENSA_ASSERT(plan.physical_cpus[8] == 16u);
        EXTENSA_ASSERT(plan.default_threads == 16u);  // capped sanely at 16
        EXTENSA_ASSERT(plan.all_cpus.size() == 32u);
        EXTENSA_ASSERT(plan.p_core_count == 8u);
        EXTENSA_ASSERT(plan.hybrid_default_active == 12u);  // 8P + min(4, 16/2)
        EXTENSA_ASSERT(plan.hybrid_mid_active == 14u);      // 8P + min(6, 16), below the 16T cap
    }

    // 6b. Small hybrid 6P+4E+2LP-E: low = 6 + min(4, 4/2) = 8T; mid (6 + 4 = 10T) equals the full pool, so no
    //     mid arm. Non-hybrid plans never get a mid arm.
    {
        const auto p = parse_cpu_list_string("0-5");
        const auto e = parse_cpu_list_string("6-9");
        std::vector<std::vector<uint32_t>> sibs(12);
        for (uint32_t c = 0; c < 12; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(12, p, e, sibs);
        EXTENSA_ASSERT(plan.default_threads == 10u);
        EXTENSA_ASSERT(plan.hybrid_default_active == 8u);
        EXTENSA_ASSERT(plan.hybrid_mid_active == 0u);

        std::vector<std::vector<uint32_t>> sibs8(8);
        for (uint32_t c = 0; c < 8; ++c) sibs8[c] = {c};
        EXTENSA_ASSERT(build_cpu_topology_plan(8, {}, {}, sibs8).hybrid_mid_active == 0u);
    }

    // 6c. Hybrid online-probe winner: keep the low arm unless another arm beats its ms/GB by > 2%.
    {
        // 10T: 1.00 ms/GB, 12T: 0.97 ms/GB, 14T: 0.99 ms/GB -> 12T wins.
        HybridProbeArm arms[3] = {{10u, 10.0, 10.0}, {12u, 9.7, 10.0}, {14u, 9.9, 10.0}};
        EXTENSA_ASSERT(select_hybrid_probe_winner(arms, 3u) == 1u);
        // 12T only 1% faster, 14T 1.5% faster -> both inside the 2% margin -> keep 10T.
        arms[1].ms = 9.9;
        arms[2].ms = 9.85;
        EXTENSA_ASSERT(select_hybrid_probe_winner(arms, 3u) == 0u);
        // 14T clearly best -> 14T wins over a 12T that also beats the margin.
        arms[1].ms = 9.7;
        arms[2].ms = 9.0;
        EXTENSA_ASSERT(select_hybrid_probe_winner(arms, 3u) == 2u);
        // Equal ms/GB on 12T and 14T -> the smaller thread count wins.
        arms[2].ms = 9.7;
        EXTENSA_ASSERT(select_hybrid_probe_winner(arms, 3u) == 1u);
        // Missing samples never win; two-arm (no mid) probe keeps the legacy low/high behaviour.
        arms[1].gb = 0.0;
        arms[2].ms = 9.9;
        EXTENSA_ASSERT(select_hybrid_probe_winner(arms, 3u) == 0u);
        HybridProbeArm two[2] = {{10u, 10.0, 10.0}, {14u, 9.7, 10.0}};
        EXTENSA_ASSERT(select_hybrid_probe_winner(two, 2u) == 1u);
        HybridProbeArm empty_low[2] = {{10u, 0.0, 0.0}, {14u, 1.0, 10.0}};
        EXTENSA_ASSERT(select_hybrid_probe_winner(empty_low, 2u) == 0u);
        EXTENSA_ASSERT(select_hybrid_probe_winner(nullptr, 0u) == 0u);
    }

    // 7. Non-SMT non-hybrid 8C/8T leaves 1 core OS/CUDA headroom
    {
        std::vector<std::vector<uint32_t>> sibs(8);
        for (uint32_t c = 0; c < 8; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(8, {}, {}, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 8u);
        EXTENSA_ASSERT(plan.default_threads == 7u);
    }

    // 8. Live host discovery & CpuNvfp4Pool default vs explicit override + Phase 12B spin modes
    {
        const auto live = discover_cpu_topology();
        EXTENSA_ASSERT(live.default_threads >= 1u && live.default_threads <= live.all_cpus.size());
        EXTENSA_ASSERT(parse_cpu_spin_mode(nullptr) == CpuSpinMode::Auto);
        EXTENSA_ASSERT(parse_cpu_spin_mode("") == CpuSpinMode::Auto);
        EXTENSA_ASSERT(parse_cpu_spin_mode("auto") == CpuSpinMode::Auto);
        EXTENSA_ASSERT(parse_cpu_spin_mode("LEGACY") == CpuSpinMode::Legacy);
        EXTENSA_ASSERT(parse_cpu_spin_mode("tpause") == CpuSpinMode::Tpause);
        EXTENSA_ASSERT(parse_cpu_spin_mode("umwait") == CpuSpinMode::Tpause);
        EXTENSA_ASSERT(parse_cpu_spin_mode("short") == CpuSpinMode::Short);
        EXTENSA_ASSERT(parse_cpu_spin_mode("unknown") == CpuSpinMode::Auto);

        const char* prev_spin = std::getenv("EXTENSA_CPU_SPIN_MODE");
        const std::string saved_spin = prev_spin ? std::string(prev_spin) : std::string();
        const bool had_spin = (prev_spin != nullptr);
        auto restore_spin = [&]() {
            if (had_spin) {
                extensa::compat::set_env("EXTENSA_CPU_SPIN_MODE", saved_spin.c_str());
            } else {
                extensa::compat::unset_env("EXTENSA_CPU_SPIN_MODE");
            }
        };

        auto pool_storage = std::make_unique<CpuNvfp4Pool>();
        auto& pool = *pool_storage;
        pool.init(0);
        EXTENSA_ASSERT(pool.num_threads() == live.default_threads);
        if (pool.hybrid_auto_enabled()) {
            // Arms ascend low -> (mid) -> high and start at the hybrid default.
            const uint32_t n_arms = pool.hybrid_probe_arm_count();
            EXTENSA_ASSERT(n_arms == (live.hybrid_mid_active != 0u ? 3u : 2u));
            EXTENSA_ASSERT(pool.hybrid_probe_arm_threads(0u) == live.hybrid_default_active);
            EXTENSA_ASSERT(pool.hybrid_probe_arm_threads(n_arms - 1u) == live.default_threads);
            if (n_arms == 3u) EXTENSA_ASSERT(pool.hybrid_probe_arm_threads(1u) == live.hybrid_mid_active);
            EXTENSA_ASSERT(pool.active_threads() == live.hybrid_default_active);
        } else {
            EXTENSA_ASSERT(pool.hybrid_probe_arm_count() == 1u);
        }
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        pool.init(hw);
        EXTENSA_ASSERT(pool.num_threads() == hw);
        // Explicit thread counts (EXTENSA_CPU_THREADS) bypass the hybrid probe entirely.
        EXTENSA_ASSERT(!pool.hybrid_auto_enabled());
        EXTENSA_ASSERT(pool.hybrid_probe_arm_count() == 1u);
        EXTENSA_ASSERT(pool.active_threads() == hw);

        // Verify all 4 EXTENSA_CPU_SPIN_MODE settings init, wake cleanly across idle gaps, and shutdown.
        for (const auto& kv : {std::pair{"auto", CpuSpinMode::Auto},
                               std::pair{"legacy", CpuSpinMode::Legacy},
                               std::pair{"tpause", CpuSpinMode::Tpause},
                               std::pair{"short", CpuSpinMode::Short}}) {
            extensa::compat::set_env("EXTENSA_CPU_SPIN_MODE", kv.first);
            pool.init(std::min<uint32_t>(4u, hw));
            EXTENSA_ASSERT(pool.spin_mode() == kv.second);
            const bool expect_lp = (kv.second != CpuSpinMode::Legacy) && cpu_supports_waitpkg();
            EXTENSA_ASSERT(cpu_low_power_cuda_wait_enabled() == expect_lp);
            if (expect_lp) {
                cpu_low_power_cuda_wait_step(0u);
                cpu_low_power_cuda_wait_step(32u);
                cpu_low_power_cuda_wait_step(100u);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            pool.shutdown();
        }
        restore_spin();
        // Refresh cached low-power CUDA wait state back to restored env before subsequent GPU tests.
        pool.init(std::min<uint32_t>(4u, hw));
        pool.shutdown();
    }

    // 9. Phase 12C thread-count parity (Qwen4 H=2048/I=512 ng==32, cnt in {1,2,3,4,7},
    //    unused batch tokens, subnormal/NaN UE4M3 scales, non-multiple-of-8 tail H=384/I=160, softcap, 1T/4T/default)
    {
        struct MetaPod {
            float gate_in, gate_w2, up_in, up_w2, down_in, down_w2;
        };
        const char* prev_pf16 = std::getenv("EXTENSA_CPU_DOWN_PF16");
        const std::string saved_pf16 = prev_pf16 ? std::string(prev_pf16) : std::string();
        const bool had_pf16 = (prev_pf16 != nullptr);
        const bool pf16_default = !(had_pf16 && !saved_pf16.empty() && std::atoi(saved_pf16.c_str()) == 0);
        auto set_pf16 = [&](const char* v) { extensa::compat::set_env("EXTENSA_CPU_DOWN_PF16", v); };
        auto restore_pf16 = [&]() {
            if (had_pf16) {
                extensa::compat::set_env("EXTENSA_CPU_DOWN_PF16", saved_pf16.c_str());
            } else {
                extensa::compat::unset_env("EXTENSA_CPU_DOWN_PF16");
            }
        };
        auto run_parity_case = [&](uint32_t H, uint32_t I, uint32_t B, const std::vector<uint32_t>& cnts,
                                   float g_cap, float u_cap, uint32_t threads) {
            const uint32_t num_u = static_cast<uint32_t>(cnts.size());
            const uint64_t g_data_b = static_cast<uint64_t>(I) * (H / 2u);
            const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H / 16u);
            const uint64_t d_data_b = static_cast<uint64_t>(H) * (I / 2u);
            const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I / 16u);
            const uint64_t g_data_off = 0u;
            const uint64_t g_sc_off = g_data_off + g_data_b;
            const uint64_t u_data_off = g_sc_off + g_sc_b;
            const uint64_t u_sc_off = u_data_off + g_data_b;
            const uint64_t d_data_off = u_sc_off + g_sc_b;
            const uint64_t d_sc_off = d_data_off + d_data_b;
            const uint64_t meta_off = d_sc_off + d_sc_b;
            const uint64_t slot_b = meta_off + 256u;

            std::vector<uint8_t> arena(static_cast<size_t>(num_u) * slot_b);
            uint64_t rng = 0x9E3779B97F4A7C15ull ^ (H * 31u + I * 17u + B);
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
            };
            for (size_t i = 0; i < arena.size(); ++i) arena[i] = static_cast<uint8_t>(next_u32());
            std::vector<const uint8_t*> slots(num_u);
            for (uint32_t u = 0; u < num_u; ++u) {
                uint8_t* s = arena.data() + static_cast<size_t>(u) * slot_b;
                slots[u] = s;
                // Exercise normal, subnormal (0..7), NaN (0x7F), and sign-bit-set (0x80..0xFF) UE4M3 codes!
                for (uint64_t off : {g_sc_off, u_sc_off, d_sc_off}) {
                    const uint64_t len = (off == d_sc_off) ? d_sc_b : g_sc_b;
                    for (uint64_t i = 0; i < len; ++i) {
                        const uint32_t r = next_u32();
                        if ((r & 31u) == 0u) s[off + i] = static_cast<uint8_t>(r & 7u);         // subnormal
                        else if ((r & 63u) == 1u) s[off + i] = 0x7Fu;                            // NaN -> 0
                        else if ((r & 63u) == 2u) s[off + i] = static_cast<uint8_t>(0x80u | ((r >> 8) & 0x5Fu));
                        else s[off + i] = static_cast<uint8_t>(0x18u + ((r >> 8) & 0x3Fu));     // normal
                    }
                }
                auto* m = reinterpret_cast<MetaPod*>(s + meta_off);
                m->gate_in = 1.0f; m->gate_w2 = 0.015f;
                m->up_in = 1.0f; m->up_w2 = 0.012f;
                m->down_in = 1.0f; m->down_w2 = 0.02f;
            }

            std::vector<uint32_t> uoff(num_u), ptok;
            std::vector<float> pw;
            for (uint32_t u = 0; u < num_u; ++u) {
                uoff[u] = static_cast<uint32_t>(ptok.size());
                for (uint32_t k = 0; k < cnts[u]; ++k) {
                    // Deliberately leave last token unused when B==8 and cnt<8 to test active-token x_quant + zeroing!
                    const uint32_t max_tok = (B > 1u && cnts[u] < B) ? (B - 1u) : B;
                    ptok.push_back((u * 2u + k) % max_tok);
                    pw.push_back(0.15f + 0.07f * static_cast<float>((u + k) % 5u));
                }
            }

            std::vector<float> x(static_cast<size_t>(B) * H);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = (static_cast<float>(static_cast<int>(next_u32() % 2001u) - 1000)) * 0.002f;
            }
            std::vector<float> out_serial(static_cast<size_t>(B) * H, 123.0f);
            std::vector<float> out_v2(static_cast<size_t>(B) * H, -456.0f);

            auto p1_storage = std::make_unique<CpuNvfp4Pool>();
            auto p2_storage = std::make_unique<CpuNvfp4Pool>();
            auto& p1 = *p1_storage;
            auto& p2 = *p2_storage;
            p1.init(1);
            p1.run_grouped_misses(slots.data(), uoff.data(), cnts.data(), num_u, ptok.data(), pw.data(),
                                  x.data(), out_serial.data(), B, H, I,
                                  g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                  nullptr, g_cap, u_cap);
            p1.shutdown();

            p2.init(threads);
            EXTENSA_ASSERT(p2.moe_v2_enabled());
            EXTENSA_ASSERT(p2.down_pf16_enabled() == pf16_default);
            p2.run_grouped_misses(slots.data(), uoff.data(), cnts.data(), num_u, ptok.data(), pw.data(),
                                  x.data(), out_v2.data(), B, H, I,
                                  g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                  nullptr, g_cap, u_cap);
            p2.shutdown();

            // Wave 3A-4: Stage 6 staged 16-row prefetch only moves cache lines, so toggling
            // EXTENSA_CPU_DOWN_PF16 must be bit-exact on both the decode (grouped) and prefill Stage 6 paths.
            std::vector<float> out_pf_on(static_cast<size_t>(B) * H, 7.0f);
            std::vector<float> out_pf_off(static_cast<size_t>(B) * H, -7.0f);
            std::vector<float> out_nopf(static_cast<size_t>(B) * H, 9.0f);
            for (const char* pf_env : {"1", "0"}) {
                set_pf16(pf_env);
                auto p3_storage = std::make_unique<CpuNvfp4Pool>();
                auto& p3 = *p3_storage;
                p3.init(threads);
                EXTENSA_ASSERT(p3.down_pf16_enabled() == (pf_env[0] == '1'));
                std::vector<float>& dst = (pf_env[0] == '1') ? out_pf_on : out_pf_off;
                p3.run_prefill_misses(slots.data(), uoff.data(), cnts.data(), num_u, ptok.data(), pw.data(),
                                      static_cast<uint32_t>(ptok.size()), x.data(), dst.data(), B, H, I,
                                      g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                      nullptr, g_cap, u_cap);
                if (pf_env[0] == '0') {
                    p3.run_grouped_misses(slots.data(), uoff.data(), cnts.data(), num_u, ptok.data(), pw.data(),
                                          x.data(), out_nopf.data(), B, H, I,
                                          g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off,
                                          meta_off, nullptr, g_cap, u_cap);
                }
                p3.shutdown();
            }
            restore_pf16();
            EXTENSA_ASSERT_MSG(std::memcmp(out_pf_on.data(), out_pf_off.data(), out_pf_on.size() * sizeof(float)) == 0,
                               "EXTENSA_CPU_DOWN_PF16 changed run_prefill_misses output");
            if (pf16_default) {
                EXTENSA_ASSERT_MSG(std::memcmp(out_v2.data(), out_nopf.data(), out_v2.size() * sizeof(float)) == 0,
                                   "EXTENSA_CPU_DOWN_PF16 changed run_grouped_misses output");
            }

            float max_diff = 0.0f;
            float max_mag = 1.0f;
            for (size_t i = 0; i < out_serial.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(out_serial[i]) && std::isfinite(out_v2[i]));
                max_mag = std::max(max_mag, std::fabs(out_serial[i]));
                max_diff = std::max(max_diff, std::fabs(out_serial[i] - out_v2[i]));
            }
            const float rel_diff = max_diff / max_mag;
            EXTENSA_ASSERT_MSG(rel_diff < 1e-5f, "Phase 12C parallel and serial results diverged");
        };

        // Qwen4 exact shape (ng==32 specialized Stage 6) across 1T, 4T, and default hybrid P+E pool!
        run_parity_case(2048u, 512u, 8u, {1u, 2u, 3u, 4u, 7u}, 0.0f, 0.0f, 0u);
        run_parity_case(2048u, 512u, 8u, {1u, 2u, 1u}, 0.0f, 0.0f, 1u);
        run_parity_case(2048u, 512u, 1u, {1u, 1u, 1u, 1u}, 0.0f, 0.0f, 4u);
        // Non-multiple-of-8 tail groups (num_groups_in=24, num_groups_down=10) with softcap!
        run_parity_case(384u, 160u, 4u, {1u, 2u, 3u}, 7.0f, 7.0f, 0u);
    }

    // 10. AVX-VNNI (VEX _mm256_dpbusd_avx_epi32) vs pure AVX2 bit-exact parity + runtime CPUID dispatch guard
    {
        using namespace extensa::ops::cpu_nvfp4_detail;
        const bool has_vnni = cpu_supports_avx_vnni();

        static constexpr uint8_t kLut[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
        uint64_t rng = 0xD1B54A32D192ED03ull;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return static_cast<uint32_t>(rng);
        };

        for (int iter = 0; iter < 64; ++iter) {
            alignas(32) uint8_t u0_ev[32], u0_od[32], u1_ev[32], u1_od[32];
            alignas(32) int8_t xe0[32], xo0[32], xe1[32], xo1[32];
            alignas(32) int32_t bias[8];
            for (int i = 0; i < 32; ++i) {
                if (iter == 0) {
                    // Worst-case positive saturation boundary (24 * 127 = 3048/lane -> 12192/pair)
                    u0_ev[i] = u0_od[i] = u1_ev[i] = u1_od[i] = 24u;
                    xe0[i] = xo0[i] = xe1[i] = xo1[i] = 127;
                } else if (iter == 1) {
                    // Worst-case negative boundary (24 * -127)
                    u0_ev[i] = u0_od[i] = u1_ev[i] = u1_od[i] = 24u;
                    xe0[i] = xo0[i] = xe1[i] = xo1[i] = -127;
                } else {
                    u0_ev[i] = kLut[next_u32() & 15u];
                    u0_od[i] = kLut[next_u32() & 15u];
                    u1_ev[i] = kLut[next_u32() & 15u];
                    u1_od[i] = kLut[next_u32() & 15u];
                    xe0[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127);
                    xo0[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127);
                    xe1[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127);
                    xo1[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127);
                }
            }
            for (int i = 0; i < 8; ++i) {
                bias[i] = static_cast<int32_t>(static_cast<int>(next_u32() % 4001u) - 2000);
            }

            const __m256i vu0e = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev));
            const __m256i vu0o = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od));
            const __m256i vu1e = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev));
            const __m256i vu1o = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od));
            const __m256i vxe0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xe0));
            const __m256i vxo0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xo0));
            const __m256i vxe1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xe1));
            const __m256i vxo1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xo1));
            const __m256i vb = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias));

            alignas(32) int32_t out_avx2[8]{};
            invoke_noinline_vnni<false>([&](auto) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_avx2),
                                   dot8_v2_interleaved<false>(vu0e, vu0o, vu1e, vu1o, vxe0, vxo0, vxe1, vxo1, vb));
            });

            // Independent exact scalar reference for interleaved lane order [0,4,1,5,2,6,3,7]
            int32_t ref_inter[8]{};
            for (int lane = 0; lane < 4; ++lane) {
                int32_t s0_sum = 0;
                int32_t s1_sum = 0;
                for (int j = 0; j < 8; ++j) {
                    const int idx = lane * 8 + j;
                    s0_sum += static_cast<int32_t>(u0_ev[idx]) * static_cast<int32_t>(xe0[idx]) +
                              static_cast<int32_t>(u0_od[idx]) * static_cast<int32_t>(xo0[idx]);
                    s1_sum += static_cast<int32_t>(u1_ev[idx]) * static_cast<int32_t>(xe1[idx]) +
                              static_cast<int32_t>(u1_od[idx]) * static_cast<int32_t>(xo1[idx]);
                }
                ref_inter[lane * 2 + 0] = s0_sum - bias[lane * 2 + 0];
                ref_inter[lane * 2 + 1] = s1_sum - bias[lane * 2 + 1];
            }
            EXTENSA_ASSERT(std::memcmp(out_avx2, ref_inter, sizeof(out_avx2)) == 0);

#if EXTENSA_HAS_AVXVNNI_INTRIN
            if (has_vnni) {
                alignas(32) int32_t out_vnni[8]{};
                invoke_noinline_vnni<true>([&](auto) {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(out_vnni),
                                       dot8_v2_interleaved<true>(vu0e, vu0o, vu1e, vu1o, vxe0, vxo0, vxe1, vxo1, vb));
                });
                EXTENSA_ASSERT(std::memcmp(out_avx2, out_vnni, sizeof(out_avx2)) == 0);
            }
#endif
        }

        // Row-dot parity across ng=32 (exact multiple of 8) and ng=13 (scalar tail)
        for (uint32_t ng : {32u, 13u}) {
            const uint32_t dim = ng * 16u;
            std::vector<float> x(dim);
            std::vector<uint8_t> w_data(ng * 8u);
            std::vector<uint8_t> w_scales(ng);
            for (uint32_t i = 0; i < dim; ++i) {
                x[i] = static_cast<float>(static_cast<int>(next_u32() % 2001u) - 1000) * 0.003f;
            }
            for (uint32_t i = 0; i < ng * 8u; ++i) w_data[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            for (uint32_t i = 0; i < ng; ++i) w_scales[i] = static_cast<uint8_t>(0x18u + (next_u32() % 0x40u));

            std::vector<int8_t> qe(ng * 8u), qo(ng * 8u);
            std::vector<int32_t> b12(ng);
            std::vector<float> xsc(ng);
            quantize_split_q8_16_interleaved(x.data(), dim, qe.data(), qo.data(), b12.data(), xsc.data());

            float v2_avx2 = 0.0f, row_avx2 = 0.0f;
            invoke_noinline_vnni<false>([&](auto) {
                v2_avx2 = nvfp4_row_dot_v2_avx2<false, false, false>(
                    w_data.data(), w_scales.data(), qe.data(), qo.data(), b12.data(), xsc.data(), ng);
                row_avx2 = nvfp4_row_dot_avx2<false>(
                    w_data.data(), w_scales.data(), qe.data(), qo.data(), b12.data(), xsc.data(), ng);
            });
            EXTENSA_ASSERT(std::memcmp(&v2_avx2, &row_avx2, sizeof(float)) == 0);

#if EXTENSA_HAS_AVXVNNI_INTRIN
            if (has_vnni) {
                float v2_vnni = 0.0f, row_vnni = 0.0f;
                invoke_noinline_vnni<true>([&](auto) {
                    v2_vnni = nvfp4_row_dot_v2_avx2<false, false, true>(
                        w_data.data(), w_scales.data(), qe.data(), qo.data(), b12.data(), xsc.data(), ng);
                    row_vnni = nvfp4_row_dot_avx2<true>(
                        w_data.data(), w_scales.data(), qe.data(), qo.data(), b12.data(), xsc.data(), ng);
                });
                EXTENSA_ASSERT(std::memcmp(&v2_avx2, &v2_vnni, sizeof(float)) == 0);
                EXTENSA_ASSERT(std::memcmp(&row_avx2, &row_vnni, sizeof(float)) == 0);
            }
#endif
        }
        std::printf("[PASS] avx_vnni_bit_exact_parity (cpuid_avx_vnni=%d, has_intrin=%d, runtime_dispatch=%d)\n",
                    has_vnni ? 1 : 0, EXTENSA_HAS_AVXVNNI_INTRIN, EXTENSA_AVXVNNI_RUNTIME_DISPATCH);
    }

    std::printf("[PASS] p1_cpu_topology_physical_cores (SMT sibling dedup, hybrid P+E, spin modes, waitpkg=%d, moe_v2 parity)\n",
                cpu_supports_waitpkg() ? 1 : 0);
}


void test_p1_iouring_timeout_and_pread_fallback() {
    using namespace extensa;

    const std::string tmp_path =
        (std::filesystem::temp_directory_path() /
         ("extensa-test-iouring-fallback-" + std::to_string(compat::current_pid()) + ".bin"))
            .string();
    constexpr size_t kFileBytes = 65536u;
    std::vector<uint8_t> ref(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        ref[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 5));
    }
    {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(ref.data(), 1, ref.size(), f) == ref.size());
        std::fclose(f);
    }

    const char* prev_env = std::getenv("EXTENSA_IOURING_TIMEOUT_MS");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);
    auto restore_env = [&]() {
        if (had_env) {
            compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", saved_env.c_str());
        } else {
            compat::unset_env("EXTENSA_IOURING_TIMEOUT_MS");
        }
    };

    auto build_requests = [&](std::vector<IoReadReq>& reqs, std::vector<std::vector<uint8_t>>& bufs) {
        // 24 spans (> queue_depth=16) mixing aligned, unaligned, and 4 KiB-boundary-crossing reads
        const std::pair<uint64_t, uint32_t> spans[] = {
            {0, 128},      {13, 128},     {4090, 128},   {4096, 256},
            {8191, 512},   {12000, 128},  {16384, 4096}, {20479, 128},
            {24576, 64},   {28670, 1024}, {32768, 128},  {36000, 777},
            {40950, 200},  {45056, 128},  {49152, 5000}, {55000, 128},
            {57344, 256},  {60000, 128},  {61430, 300},  {62000, 128},
            {63000, 128},  {64000, 512},  {65000, 400},  {65408, 128},
        };
        reqs.clear();
        bufs.clear();
        bufs.resize(std::size(spans));
        for (size_t i = 0; i < std::size(spans); ++i) {
            bufs[i].assign(spans[i].second, 0xA5u);
            reqs.push_back(IoReadReq{0u, spans[i].first, spans[i].second, bufs[i].data()});
        }
    };
    auto verify_buffers = [&](const std::vector<IoReadReq>& reqs, const std::vector<std::vector<uint8_t>>& bufs) {
        for (size_t i = 0; i < reqs.size(); ++i) {
            EXTENSA_ASSERT(std::memcmp(bufs[i].data(), ref.data() + reqs[i].file_offset, reqs[i].nbytes) == 0);
        }
    };

    std::string err;

    // A. Happy path with configured env timeout
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "5000");
    // Compare split reads with both the synchronous API and the original file.
    for (const bool direct : {false, true}) {
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, direct, err), err.c_str());
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        verify_buffers(reqs, bufs);
        const auto expected = bufs;
        auto check_split = [&](size_t count) {
            for (size_t i = 0; i < count; ++i) std::fill(bufs[i].begin(), bufs[i].end(), 0xA5u);
            EXTENSA_ASSERT_MSG(io.submit_batch(reqs.data(), count, err), err.c_str());
            EXTENSA_ASSERT_MSG(io.wait_batch(err), err.c_str());
            EXTENSA_ASSERT(bufs == expected);
        };
        check_split(0);
        check_split(1);
        check_split(16);
        check_split(reqs.size());
        EXTENSA_ASSERT(!io.used_pread_fallback());
#ifndef _WIN32
        // A second submission must not stomp the outstanding batch's slots.
        EXTENSA_ASSERT_MSG(io.submit_batch(reqs.data(), 16, err), err.c_str());
        EXTENSA_ASSERT(!io.submit_batch(reqs.data(), 1, err));
        EXTENSA_ASSERT_MSG(io.wait_batch(err), err.c_str());
        EXTENSA_ASSERT(bufs == expected);

        // An EOF failure must still drain all other CQEs before slot reuse.
        const auto saved = reqs[0].file_offset;
        reqs[0].file_offset = kFileBytes;
        EXTENSA_ASSERT_MSG(io.submit_batch(reqs.data(), 16, err), err.c_str());
        EXTENSA_ASSERT(!io.wait_batch(err));
        reqs[0].file_offset = saved;
        check_split(16);
        EXTENSA_ASSERT(!io.used_pread_fallback());
#endif
        EXTENSA_ASSERT_MSG(io.submit_batch(reqs.data(), 16, err), err.c_str());
        io.close();  // Simulate abandoning a round before reaching the PLE layer.
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, direct, err), err.c_str());
        check_split(16);
        io.set_timeout_ms(0);
        check_split(16);
        check_split(1);
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
    }
    std::printf("[PASS] iouring_split_batch (buffered, direct, fallback and cleanup)\n");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/false, err), err.c_str());
        EXTENSA_ASSERT(io.timeout_ms() == 5000u);
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(!io.used_pread_fallback() && io.pread_fallback_events() == 0u);
        verify_buffers(reqs, bufs);
    }

    // B. Timeout -> pread() fallback (buffered) + subsequent calls stay on pread()
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "0");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/false, err), err.c_str());
        EXTENSA_ASSERT(io.timeout_ms() == 0u);
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);

        // Second call uses pread() directly with byte-exact parity
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);
    }

    // C. Timeout -> pread() fallback (O_DIRECT if supported by temp dir, else buffered)
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "0");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/true, err), err.c_str());
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);
    }

#ifndef _WIN32
    // D. Genuine stalled kernel CQE on an empty pipe times out in ~50 ms instead of hanging forever
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "50");
    {
        int pfd[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(pfd) == 0);
        const std::string fd_path = "/proc/self/fd/" + std::to_string(pfd[0]);
        IoUringStore io;
        if (io.init({fd_path, tmp_path}, 16, /*use_direct_io=*/false, err)) {
            uint8_t dst[16]{};
            uint8_t file_dst[16]{};
            IoReadReq mixed[] = {{0u, 0u, 16u, dst}, {1u, 13u, 16u, file_dst}};
            const auto t0 = std::chrono::steady_clock::now();
            EXTENSA_ASSERT_MSG(io.submit_batch(mixed, 2, err), err.c_str());
            const bool ok = io.wait_batch(err);
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            EXTENSA_ASSERT(!ok);  // pipe pread returns ESPIPE after timeout
            EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
            EXTENSA_ASSERT(elapsed_ms >= 30.0 && elapsed_ms < 2000.0);
            EXTENSA_ASSERT(std::memcmp(file_dst, ref.data() + 13, sizeof(file_dst)) == 0);
            mixed[1].file_offset = 17;
            EXTENSA_ASSERT_MSG(io.submit_batch(mixed + 1, 1, err), err.c_str());
            EXTENSA_ASSERT_MSG(io.wait_batch(err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(file_dst, ref.data() + 17, sizeof(file_dst)) == 0);
        }
        ::close(pfd[0]);
        ::close(pfd[1]);
    }
#endif

    restore_env();

    // E. Phase 14C: Large-batch (2,048 reads across 2 files) multi-ring IoUringStore parity (multi vs single, sorted + unsorted, buffered + direct)
    {
        const auto tmp_path2 =
            (std::filesystem::temp_directory_path() /
             ("extensa-p14c-iouring-mt-file2-" + std::to_string(compat::current_pid()) + ".bin"))
                .string();
        std::vector<uint8_t> ref2(kFileBytes);
        for (size_t i = 0; i < kFileBytes; ++i) {
            ref2[i] = static_cast<uint8_t>((i * 53u + 19u) & 0xFFu);
        }
        {
            std::ofstream ofs2(tmp_path2, std::ios::binary | std::ios::trunc);
            EXTENSA_ASSERT(ofs2.is_open());
            ofs2.write(reinterpret_cast<const char*>(ref2.data()), static_cast<std::streamsize>(ref2.size()));
            EXTENSA_ASSERT(ofs2.good());
        }

        const char* prev_mt = std::getenv("EXTENSA_PLE_MT_URING");
        const std::string saved_mt = prev_mt ? std::string(prev_mt) : std::string();
        const bool had_mt = (prev_mt != nullptr);

        constexpr size_t kLargeN = 2048u;
        std::vector<std::vector<uint8_t>> large_bufs(kLargeN);
        std::vector<IoReadReq> large_reqs(kLargeN);
        auto prep_large = [&](bool sorted) {
            std::mt19937_64 rng(sorted ? 1401ull : 1402ull);
            for (size_t i = 0; i < kLargeN; ++i) {
                const uint32_t fi = static_cast<uint32_t>(rng() & 1u);
                const uint32_t len = 128u + static_cast<uint32_t>((rng() % 4u) * 128u);
                const uint64_t off = (i + 1u == kLargeN)
                                         ? (kFileBytes - len)
                                         : (rng() % (kFileBytes - len));
                large_bufs[i].assign(len, 0xCCu);
                large_reqs[i] = IoReadReq{fi, off, len, large_bufs[i].data()};
            }
            if (sorted) {
                std::sort(large_reqs.begin(), large_reqs.end(), [](const IoReadReq& a, const IoReadReq& b) {
                    return (a.file_index != b.file_index) ? (a.file_index < b.file_index) : (a.file_offset < b.file_offset);
                });
                for (size_t i = 0; i < kLargeN; ++i) {
                    large_bufs[i].assign(large_reqs[i].nbytes, 0xCCu);
                    large_reqs[i].dst = large_bufs[i].data();
                }
            }
        };
        auto check_large = [&]() {
            for (size_t i = 0; i < kLargeN; ++i) {
                const auto& r = large_reqs[i];
                if (r.nbytes == 0u) continue;
                const auto& src = (r.file_index == 0u) ? ref : ref2;
                EXTENSA_ASSERT(std::memcmp(large_bufs[i].data(), src.data() + r.file_offset, r.nbytes) == 0);
            }
        };

        for (bool try_direct : {false, true}) {
            for (const char* mt_val : {"1", "0"}) {
                compat::set_env("EXTENSA_PLE_MT_URING", mt_val);
                IoUringStore io;
                EXTENSA_ASSERT_MSG(io.init({tmp_path, tmp_path2}, 64u, try_direct, err), err.c_str());
                // Exercise two consecutive large batches (verifies persistent MtPool reuse!) + sorted & unsorted
                for (bool sorted : {true, false}) {
                    prep_large(sorted);
                    EXTENSA_ASSERT_MSG(io.read_batch(large_reqs.data(), large_reqs.size(), err), err.c_str());
                    EXTENSA_ASSERT(!io.used_pread_fallback());
                    check_large();
                }
            }
        }

        if (had_mt) {
            compat::set_env("EXTENSA_PLE_MT_URING", saved_mt.c_str());
        } else {
            compat::unset_env("EXTENSA_PLE_MT_URING");
        }
        std::error_code ec2;
        std::filesystem::remove(tmp_path2, ec2);
    }

    std::filesystem::remove(tmp_path);
    std::printf("[PASS] p1_iouring_timeout_and_pread_fallback (happy path, 0ms fallback buffered+direct, 50ms stalled pipe, 2048-req multi-ring parity)\n");
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
static void test_ple_cache_layout_cases() {
    using namespace extensa::models::qwen4_moe;

    // Clamping and power-of-2 floor rounding across [0 .. 1024] MiB
    struct Case {
        uint32_t req_mb;
        uint32_t exp_mb;
        uint32_t exp_entries;
        uint32_t exp_shift;
    };
    const Case cases[] = {
        {0, 1, 8192, 51},
        {1, 1, 8192, 51},
        {2, 2, 16384, 50},
        {3, 2, 16384, 50},
        {7, 4, 32768, 49},
        {8, 8, 65536, 48},
        {12, 8, 65536, 48},
        {16, 16, 131072, 47},
        {48, 32, 262144, 46},
        {64, 64, 524288, 45},
        {200, 128, 1048576, 44},
        {256, 256, 2097152, 43},
        {1024, 256, 2097152, 43},
    };
    for (const auto& c : cases) {
        const PleCacheLayout lay = compute_ple_cache_layout(c.req_mb);
        EXTENSA_ASSERT(lay.cache_mb == c.exp_mb);
        EXTENSA_ASSERT(lay.entries == c.exp_entries);
        EXTENSA_ASSERT((lay.entries & (lay.entries - 1u)) == 0u);
        EXTENSA_ASSERT(lay.mask == lay.entries - 1u);
        EXTENSA_ASSERT(lay.hash_shift == c.exp_shift);

        // Verify indexing covers both lower and upper halves of the table (no truncated hash bits!)
        uint32_t upper_hits = 0;
        for (uint64_t gid = 0; gid < 4096u; ++gid) {
            const uint32_t idx = lay.index(gid * 97u + 13u);
            EXTENSA_ASSERT(idx < lay.entries);
            if (idx >= (lay.entries >> 1)) ++upper_hits;
        }
        EXTENSA_ASSERT(upper_hits > 1500u && upper_hits < 2600u);
    }

    // Verify default 8 MiB matches legacy ((gid * golden) >> 48) & 65535 bit-for-bit
    const PleCacheLayout def = compute_ple_cache_layout(PleCacheLayout::kDefaultMb);
    for (uint64_t gid = 0; gid < 10000u; ++gid) {
        const uint32_t legacy = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & 65535u;
        EXTENSA_ASSERT(def.index(gid) == legacy);
    }

    std::printf("[PASS] p1_ple_cache_layout (power-of-2 rounding 1..256 MiB, full-width hash shift & mask)\n");
}

static void test_host_released_prefill_plan() {
    using namespace extensa::models::qwen4_moe;
    EXTENSA_ASSERT(!high_ram_ple_host(/*experts_file_backed=*/true));
    EXTENSA_ASSERT(prefill_plan_slots(3293u, false) == 3293u);
    const uint32_t slots = prefill_plan_slots(11264u, true);
    const auto plan = compute_prefill_megabatch_plan(16384u, slots, 0u, 2048u, 0u, 0u,
        false, 16384u, false, Qwen4A3BShape::kExpertSlotBytes, /*host_released=*/true);
    EXTENSA_ASSERT(plan.mega_batch >= 96u && plan.n_borrow_slots <= 1024u);
    std::printf("[PASS] host_released_prefill_plan (1024 scratch slots)\n");
}

// High-RAM policy gate: laptops (16-32 GiB), pressured 64 GiB hosts and file-backed experts never map or warm PLE.
static void test_ple_ram_policy_and_graph_key() {
    using namespace extensa::models::qwen4_moe;
    constexpr uint64_t G = 1ull << 30;
    EXTENSA_ASSERT(!high_ram_ple_host(/*experts_file_backed=*/true));
    EXTENSA_ASSERT(!high_ram_ple_policy(32 * G, 28 * G, false));   // RTX 5060 laptop, 32 GiB
    EXTENSA_ASSERT(!high_ram_ple_policy(16 * G, 12 * G, false));   // 16 GiB laptop
    EXTENSA_ASSERT(!high_ram_ple_policy(64 * G, 20 * G, false));   // 64 GiB host under memory pressure
    EXTENSA_ASSERT(!high_ram_ple_policy(64 * G, 51 * G, true));    // --expert-store mmap
    EXTENSA_ASSERT(!high_ram_ple_policy(47 * G, 40 * G, false));   // just below the 48 GiB total floor
    EXTENSA_ASSERT(high_ram_ple_policy(60 * G + G / 2, 51 * G, false));  // Electra (60.5 GiB / 51 GiB)
    EXTENSA_ASSERT(high_ram_ple_policy(48 * G, 32 * G, false));    // inclusive thresholds

    // Warmer pre-spawn gate: real tables need MemAvailable >= table + 8 GiB; synthetic (< 1 GiB) tables always pass.
    EXTENSA_ASSERT(ple_ram_warm_mem_ok(4ull << 20, 0));                   // synthetic test table
    EXTENSA_ASSERT(ple_ram_warm_mem_ok(G - 1u, 0));                       // just below the real-table floor
    EXTENSA_ASSERT(!ple_ram_warm_mem_ok(G, 8 * G));                       // 1 GiB table needs 9 GiB
    EXTENSA_ASSERT(ple_ram_warm_mem_ok(G, 9 * G));                        // inclusive
    EXTENSA_ASSERT(!ple_ram_warm_mem_ok(10 * G, 17 * G));                 // 48 GiB hybrid host, experts resident
    EXTENSA_ASSERT(ple_ram_warm_mem_ok(10 * G, 51 * G));                  // Electra
    EXTENSA_ASSERT(!ple_ram_warm_mem_ok(UINT64_MAX - G, UINT64_MAX));     // no overflow in table + headroom

    // A default-constructed store is never RAM resident and has no mapping/warmer.
    PleTableStore idle{};
    EXTENSA_ASSERT(idle.direct_io_requested && !idle.is_ram_resident() && !idle.has_ram_mappings());
    idle.start_ram_warm();  // no mappings: no-op
    EXTENSA_ASSERT(!idle.ram_warm_running() && !idle.is_ram_resident());
    uint32_t idle_sampled = 7u, idle_resident = 7u;
    EXTENSA_ASSERT(!idle.probe_ram_residency(idle_sampled, idle_resident) && idle_sampled == 0u && idle_resident == 0u);
    idle.stop_ram_warm();
    idle.close();

    DecodeGraphKey a{};
    a.batch = 4u;
    a.all_vram = true;
    DecodeGraphKey b = a;
    EXTENSA_ASSERT(!a.single_segment && a == b);
    b.single_segment = true;
    EXTENSA_ASSERT(!(a == b));
    a.single_segment = true;
    EXTENSA_ASSERT(a == b);
    std::printf("[PASS] ple_ram_policy_and_graph_key (laptop/pressure/mmap gates, warm mem gate, single_segment keying)\n");
}

// Synthetic two-file PLE table: page-cache mapping, mincore/warmer detection, bit-exact parity vs io_uring reads,
// pressure abort and 10 start/stop/close lifecycle cycles.
static void test_ple_ram_resident_store() {
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("extensa-ple-ram-test-" + std::to_string(extensa::compat::current_pid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    constexpr uint64_t kRows = 32;  // rows per shard (4 KiB per shard)
    constexpr uint32_t kShardsPerFile = S::kPleNumShards / 2u;
    const uint64_t pads[2] = {1000u, 4096u + 64u};  // unaligned + page-crossing tensor offsets
    std::vector<std::string> paths;
    std::vector<std::vector<uint8_t>> files(2);
    for (uint32_t f = 0; f < 2u; ++f) {
        auto& bytes = files[f];
        bytes.resize(pads[f] + kShardsPerFile * kRows * S::kPleRowDim + 777u);
        uint32_t x = 0x9E3779B9u ^ (f * 0x85EBCA6Bu);
        for (auto& v : bytes) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            v = static_cast<uint8_t>(x);
        }
        const fs::path path = dir / ("ple-" + std::to_string(f) + ".safetensors");
        FILE* fp = std::fopen(path.string().c_str(), "wb");
        EXTENSA_ASSERT(fp != nullptr);
        EXTENSA_ASSERT(std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size());
        std::fclose(fp);
        paths.push_back(path.string());
    }

    {
        PleTableStore ple{};
        ple.rows_per_shard = kRows;
        for (uint32_t s = 0; s < S::kPleNumShards; ++s) {
            const uint32_t f = s / kShardsPerFile;
            ple.shards[s] = {f, pads[f] + (s % kShardsPerFile) * kRows * S::kPleRowDim, kRows};
        }
        ple.total_rows = kRows * S::kPleNumShards;
        ple.total_bytes = ple.total_rows * S::kPleRowDim;
        ple.paths = paths;
        ple.direct_io_requested = false;
        std::string err;
        EXTENSA_ASSERT_MSG(ple.io.init(paths, 128, /*use_direct_io=*/false, err), err.c_str());

        auto expected_row = [&](uint64_t gid) -> const uint8_t* {
            const uint64_t s = gid / kRows;
            const auto& sl = ple.shards[s];
            return files[sl.io_file_index].data() + sl.file_offset + (gid - s * kRows) * S::kPleRowDim;
        };
        auto wait_resident = [&]() {
            for (int i = 0; i < 2000 && !ple.is_ram_resident(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            EXTENSA_ASSERT_MSG(ple.is_ram_resident(), "PLE RAM warmer never completed");
        };
        auto check_parity = [&](uint32_t n, uint32_t seed) {
            std::vector<uint64_t> gids(n);
            uint32_t x = seed;
            for (auto& g : gids) {
                x = x * 1664525u + 1013904223u;
                g = x % ple.total_rows;
            }
            gids[0] = 0;
            gids[n - 1] = ple.total_rows - 1;  // first and last rows
            std::vector<uint8_t> via_io(static_cast<size_t>(n) * S::kPleRowDim);
            std::vector<uint8_t> via_ram(via_io.size(), 0);
            for (uint32_t off = 0; off < n; off += 128u) {
                const uint32_t cnt = std::min<uint32_t>(128u, n - off);
                EXTENSA_ASSERT_MSG(ple.fetch_rows(gids.data() + off, cnt, via_io.data() + off * S::kPleRowDim, err),
                                   err.c_str());
            }
            ple.fetch_rows_ram(gids.data(), n, via_ram.data());
            EXTENSA_ASSERT(std::memcmp(via_io.data(), via_ram.data(), via_io.size()) == 0);
            uint8_t one[S::kPleRowDim];
            for (uint32_t i = 0; i < n; ++i) {
                EXTENSA_ASSERT(std::memcmp(via_ram.data() + i * S::kPleRowDim, expected_row(gids[i]), S::kPleRowDim) == 0);
            }
            ple.fetch_row_ram(gids[n / 2], one);
            EXTENSA_ASSERT(std::memcmp(one, expected_row(gids[n / 2]), S::kPleRowDim) == 0);
        };

        EXTENSA_ASSERT(!ple.is_ram_resident() && !ple.has_ram_mappings());
#ifdef _WIN32
        EXTENSA_ASSERT(!ple.open_ram_mappings(paths, err));
        ple.start_ram_warm();
        EXTENSA_ASSERT(!ple.is_ram_resident() && !ple.ram_warm_running());
        (void)wait_resident;
        (void)check_parity;
#else
        // 1. Freshly written files sit in the page cache: the mincore probe marks them resident (or, on a host that
        //    already dropped them, the warmer finishes in milliseconds).
        EXTENSA_ASSERT_MSG(ple.open_ram_mappings(paths, err), err.c_str());
        EXTENSA_ASSERT(ple.has_ram_mappings() && !ple.is_ram_resident());
        EXTENSA_ASSERT(ple.open_ram_mappings(paths, err));  // idempotent
        {
            // Dense probe: 32 pages per shard over all 128 shards (4,096 samples), freshly written so resident.
            uint32_t sampled = 0, resident = 0;
            EXTENSA_ASSERT(ple.probe_ram_residency(sampled, resident));
            EXTENSA_ASSERT(sampled == S::kPleNumShards * PleTableStore::kRamProbePagesPerShard && sampled == 4096u);
            EXTENSA_ASSERT(resident <= sampled);
        }
        ple.ram_warm_min_avail_bytes = 0;
        ple.start_ram_warm();
        wait_resident();
        ple.stop_ram_warm();
        EXTENSA_ASSERT(ple.is_ram_resident() && !ple.ram_warm_running());  // stop keeps the resident state
        {
            // After a completed warm (or the 100% fast path) every sampled page is in the page cache.
            uint32_t sampled = 0, resident = 0;
            EXTENSA_ASSERT(ple.probe_ram_residency(sampled, resident) && sampled == 4096u);
            EXTENSA_ASSERT(static_cast<uint64_t>(resident) * 100u >= static_cast<uint64_t>(sampled) * 99u);
        }
        check_parity(2048u, 7u);

        // 2. Memory pressure aborts the warmer and leaves the store on io_uring reads.
        ple.close_ram_mappings();
        EXTENSA_ASSERT(!ple.is_ram_resident() && !ple.has_ram_mappings());
        EXTENSA_ASSERT(ple.open_ram_mappings(paths, err));
        ple.ram_warm_skip_probe = true;
        ple.ram_warm_min_avail_bytes = UINT64_MAX;
        ple.start_ram_warm();
        ple.stop_ram_warm();
        EXTENSA_ASSERT(!ple.is_ram_resident() && !ple.ram_warm_running());

        // 2b. Retry after an abort: let the warmer abort on its own (finished but still joinable), then a second
        //     start_ram_warm with the pressure floor lifted joins it, respawns and completes.
        ple.start_ram_warm();
        for (int i = 0; i < 2000 && ple.ram_warm_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXTENSA_ASSERT(!ple.ram_warm_running() && !ple.is_ram_resident());
        ple.ram_warm_min_avail_bytes = 0;
        ple.start_ram_warm();
        wait_resident();
        EXTENSA_ASSERT(ple.is_ram_resident());
        check_parity(256u, 42u);

        // 3. A shard that overruns its file is rejected without leaking a mapping.
        ple.close_ram_mappings();
        const PleShardLoc saved = ple.shards[S::kPleNumShards - 1u];
        ple.shards[S::kPleNumShards - 1u].rows = kRows * 1000u;
        EXTENSA_ASSERT(!ple.open_ram_mappings(paths, err) && !ple.has_ram_mappings());
        // rows * kPleRowDim wraps to 128 B: the overflow-safe check must still reject it.
        ple.shards[S::kPleNumShards - 1u].rows = (1ull << 57) + 1u;
        EXTENSA_ASSERT(!ple.open_ram_mappings(paths, err) && !ple.has_ram_mappings());
        // file_offset beyond the end of the file.
        ple.shards[S::kPleNumShards - 1u] = saved;
        ple.shards[S::kPleNumShards - 1u].file_offset = UINT64_MAX - 64u;
        EXTENSA_ASSERT(!ple.open_ram_mappings(paths, err) && !ple.has_ram_mappings());
        // Out-of-range file index.
        ple.shards[S::kPleNumShards - 1u] = saved;
        ple.shards[S::kPleNumShards - 1u].io_file_index = 7u;
        EXTENSA_ASSERT(!ple.open_ram_mappings(paths, err) && !ple.has_ram_mappings());
        ple.shards[S::kPleNumShards - 1u] = saved;

        // 4. Ten start/stop/close cycles through the background warmer (probe skipped): odd cycles cancel
        //    immediately, even cycles run to completion and re-check parity.
        ple.ram_warm_min_avail_bytes = 0;
        for (uint32_t cycle = 0; cycle < 10u; ++cycle) {
            EXTENSA_ASSERT_MSG(ple.open_ram_mappings(paths, err), err.c_str());
            ple.start_ram_warm();
            ple.start_ram_warm();  // second start while running is a no-op
            if (cycle & 1u) {
                ple.stop_ram_warm();
                EXTENSA_ASSERT(!ple.ram_warm_running());
            } else {
                wait_resident();
                check_parity(256u, 100u + cycle);
            }
            ple.close_ram_mappings();
            EXTENSA_ASSERT(!ple.is_ram_resident() && !ple.has_ram_mappings() && !ple.ram_warm_running());
        }

        // 5. Destruction with a live mapping and a running warmer is clean.
        EXTENSA_ASSERT(ple.open_ram_mappings(paths, err));
        ple.start_ram_warm();
#endif
    }
    fs::remove_all(dir, ec);
    std::printf("[PASS] ple_ram_resident_store (mmap + 4,096-page mincore/warmer verify, bit-exact vs io_uring, "
                "pressure abort + retry, overflow-safe bounds, 10 cycles)\n");
}

// Register independent CPU memory cases under the existing test_main entry.
void test_p1_ple_cache_layout() {
    constexpr void (*cases[])() = {
        test_ple_cache_layout_cases,
        extensa::test_w2_sc6::test_release_memory_plans,
        test_host_released_prefill_plan,
        test_ple_ram_policy_and_graph_key,
        test_ple_ram_resident_store,
    };
    for (auto run : cases) run();
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

void test_platform_compat_and_async_store() {
    using namespace extensa;

    // 1. Aligned allocation (4 KiB and 2 MiB)
    void* p4k = compat::aligned_alloc_bytes(4096, 16384);
    EXTENSA_ASSERT(p4k != nullptr && (reinterpret_cast<uintptr_t>(p4k) % 4096u) == 0);
    std::memset(p4k, 0xA5, 16384);
    compat::aligned_free_bytes(p4k);

    void* p2m = compat::aligned_alloc_bytes(2ull << 20, 4ull << 20);
    EXTENSA_ASSERT(p2m != nullptr && (reinterpret_cast<uintptr_t>(p2m) % (2ull << 20)) == 0);
    compat::advise_hugepage(p2m, 4ull << 20);
    compat::aligned_free_bytes(p2m);

    // 2. Host memory and disk space queries
    uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
    compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
    EXTENSA_ASSERT(mem_tot > 0 && mem_avail > 0);

    const auto tmp_dir = std::filesystem::temp_directory_path();
    uint64_t free_disk = 0;
    EXTENSA_ASSERT(compat::query_free_disk_bytes(tmp_dir.string().c_str(), free_disk));
    EXTENSA_ASSERT(free_disk > 0);

    // 2b. Windows 11 EcoQoS opt-out helper (safe no-op returning false on non-Windows; zero-crash on Windows)
    {
        const bool throttled_opt_out = compat::disable_windows_power_throttling();
#ifndef _WIN32
        EXTENSA_ASSERT(!throttled_opt_out);
#else
        (void) throttled_opt_out;
#endif
    }

    // 3. IoUringStore (io_uring on Linux, IOCP on Windows): unaligned multi-read batch + EOF tail read
    const auto tmp_file =
        tmp_dir / ("extensa-async-store-test-" + std::to_string(compat::current_pid()) + ".bin");
    constexpr size_t kFileBytes = 65536u + 333u;  // Deliberately non-sector-aligned EOF!
    std::vector<uint8_t> golden(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        golden[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        EXTENSA_ASSERT(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
        EXTENSA_ASSERT(ofs.good());
    }

    const uint64_t offsets[] = {0u, 17u, 4095u, 4096u, 12345u, 32768u - 64u, kFileBytes - 128u};
    const uint32_t lengths[] = {128u, 256u, 512u, 128u, 1024u, 300u, 128u};
    constexpr size_t kNumReqs = sizeof(offsets) / sizeof(offsets[0]);

    for (bool try_direct : {true, false}) {
        IoUringStore store;
        std::string err;
        EXTENSA_ASSERT_MSG(store.init({tmp_file.string()}, 32, try_direct, err), err.c_str());
        EXTENSA_ASSERT(store.file_count() == 1);

        std::vector<std::vector<uint8_t>> bufs(kNumReqs);
        std::vector<IoReadReq> reqs(kNumReqs);
        for (size_t i = 0; i < kNumReqs; ++i) {
            bufs[i].assign(lengths[i], 0u);
            reqs[i] = IoReadReq{0u, offsets[i], lengths[i], bufs[i].data()};
        }
        EXTENSA_ASSERT_MSG(store.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        for (size_t i = 0; i < kNumReqs; ++i) {
            EXTENSA_ASSERT(std::memcmp(bufs[i].data(), golden.data() + offsets[i], lengths[i]) == 0);
        }
    }

    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);
    std::printf("[PASS] platform_compat_and_async_store (aligned alloc, mem/disk, async batch+EOF parity)\n");
}


void test_gemini_protocol() {
    using namespace extensa::server;
    GeminiRequest req;
    std::string err;
    const auto body = R"({
        "system_instruction":{"parts":[{"text":"one"},{"text":"two"}]},
        "contents":[
          {"role":"user","parts":[{"text":"image"},{"inline_data":{"mime_type":"image/png","data":"AQID"}}]},
          {"role":"model","parts":[{"thought":true,"text":"plan"},{"text":"ok"},
            {"function_call":{"name":"ping","id":"p","args":{"x":2,"s":"a"}}}]},
          {"role":"user","parts":[{"functionResponse":{"name":"ping","id":"p","response":{"ok":true}}},{"text":"next"}]}],
        "tools":[{"functionDeclarations":[{"name":"skip"},{"name":"ping","parameters":{
          "type":"OBJECT","properties":{"x":{"type":"INTEGER"}}}}]}],
        "tool_config":{"function_calling_config":{"mode":"ANY","allowed_function_names":["ping"]}},
        "generation_config":{"max_output_tokens":30,"temperature":0.0,"top_p":0.5,"top_k":10,
          "stop_sequences":["halt"],"thinking_config":{"thinking_level":"HIGH","include_thoughts":true}}
    })";
    EXTENSA_ASSERT_MSG(parse_gemini_request(body, {}, req, err), err.c_str());
    EXTENSA_ASSERT(req.messages.size() == 5 && req.messages[0].content == "one\ntwo");
    EXTENSA_ASSERT(req.images.size() == 1 && req.images[0].bytes == std::vector<uint8_t>({1, 2, 3}));
    EXTENSA_ASSERT(req.messages[1].parts.size() == 2 &&
                   req.messages[1].parts[1].kind == extensa::tokenizer::ContentPart::Kind::Image);
    const auto& model = req.messages[2];
    EXTENSA_ASSERT(model.role == "assistant" && model.reasoning_content == "plan" && model.content == "ok");
    EXTENSA_ASSERT(model.tool_calls.size() == 1 && model.tool_calls[0].id == "p" && model.tool_calls[0].args.size() == 2);
    EXTENSA_ASSERT(req.messages[3].role == "tool" && req.messages[3].tool_call_id == "p" &&
                   req.messages[3].content == R"({"ok":true})" && req.messages[4].content == "next");
    EXTENSA_ASSERT(req.chat_opts.tools.size() == 1 && req.required_names == std::vector<std::string>{"ping"});
    EXTENSA_ASSERT(req.tool_schemas.at("ping").at("x") == ParamType::Integer);
    EXTENSA_ASSERT(req.generation.max_tokens == 30 && req.generation.temperature == 0 &&
                   req.generation.top_p == 0.5f && req.generation.top_k == 10 && req.stop_sequences[0] == "halt");
    EXTENSA_ASSERT(req.include_thoughts && req.chat_opts.reasoning_effort == "high");

    const std::string prefix = R"({"contents":[{"parts":[{"text":"hi"}]}],)";
    GeminiDefaults defaults;
    defaults.reasoning_effort = "xhigh";
    const auto thinking = [&](std::string config) {
        return parse_gemini_request(prefix + R"("generationConfig":{"thinkingConfig":{)" + config + "}}}",
                                    defaults, req, err);
    };
    const std::pair<int, const char*> budgets[] = {
        {-1, "xhigh"}, {0, "off"}, {1, "low"}, {1024, "low"}, {1025, "medium"}, {4096, "medium"}, {4097, "high"}};
    for (const auto& [tokens, expected] : budgets) {
        EXTENSA_ASSERT(thinking(R"("thinkingBudget":)" + std::to_string(tokens)));
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == expected);
    }
    EXTENSA_ASSERT(thinking(R"("thinkingBudget":0,"thinkingLevel":"HIGH")"));
    EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "high");
    EXTENSA_ASSERT(thinking(R"("thinking_budget":8192,"thinking_level":"LOW")"));
    EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
    EXTENSA_ASSERT(!thinking(R"("thinkingBudget":-2)") && !thinking(R"("thinkingBudget":1.5)"));
    EXTENSA_ASSERT(parse_gemini_request(prefix +
        R"("tools":[{"function_declarations":[{"name":"ping"}]}],"toolConfig":{"functionCallingConfig":{"mode":"NONE"}},
          "generationConfig":{"thinkingConfig":{"thinkingBudget":0},"responseMimeType":"application/json",
          "responseSchema":{"type":"ARRAY","items":{"type":"STRING"}}}})", {}, req, err));
    EXTENSA_ASSERT(req.chat_opts.tools.empty() && req.required_names.empty() && req.chat_opts.reasoning_effort == "off");
    EXTENSA_ASSERT(req.json_output && req.schema && req.schema->get("type")->as_string() == "array" &&
                   req.schema->get("items")->get("type")->as_string() == "string");
    for (const char* invalid : {
        R"("generationConfig":{"maxOutputTokens":-1}})", R"("generationConfig":{"temperature":"bad"}})",
        R"("generationConfig":{"topK":0.5}})", R"("generationConfig":{"topP":2}})",
        R"("generationConfig":{"stopSequences":[1]}})", R"("generationConfig":{"responseSchema":[]}})",
        R"("toolConfig":{"functionCallingConfig":{"mode":"ANY"}}})",
        R"("toolConfig":{"functionCallingConfig":{"allowedFunctionNames":["missing"]}}})"}) {
        EXTENSA_ASSERT(!parse_gemini_request(prefix + invalid, {}, req, err) && !err.empty());
    }
    for (const char* invalid : {"{", "{}", R"({"contents":[]})", R"({"contents":[{"parts":[{"thought":true,"text":"x"}]}]})",
        R"({"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"!"}}]}]})",
        R"({"contents":[{"parts":[{"functionCall":{"name":"bad"}}]}]})"}) {
        EXTENSA_ASSERT(!parse_gemini_request(invalid, {}, req, err) && !err.empty());
    }
    const ParsedToolCall calls[] = {{"foo", R"({"x":2})"}, {"bar", "bad"}};
    const auto json = format_gemini_response("m", "plan", "a\nb", calls, "MAX_TOKENS", {6, 4, 2, 1});
    const auto parsed = extensa::json::parse(json);
    EXTENSA_ASSERT(parsed.ok);
    const auto& candidate = parsed.value.get("candidates")->as_array()[0];
    const auto& parts = candidate.get("content")->get("parts")->as_array();
    EXTENSA_ASSERT(parts.size() == 4 && parts[0].get("thought")->as_bool() && parts[1].get("text")->as_string() == "a\nb");
    EXTENSA_ASSERT(parts[2].get("functionCall")->get("args")->get("x")->as_i64() == 2 &&
                   parts[3].get("functionCall")->get("args")->as_object().empty());
    EXTENSA_ASSERT(candidate.get("finishReason")->as_string() == "MAX_TOKENS");
    const auto& usage = *parsed.value.get("usageMetadata");
    EXTENSA_ASSERT(usage.get("totalTokenCount")->as_i64() == 10 && usage.get("candidatesTokenCount")->as_i64() == 3 &&
                   usage.get("cachedContentTokenCount")->as_i64() == 2 && usage.get("thoughtsTokenCount")->as_i64() == 1);
    EXTENSA_ASSERT(format_gemini_sse(json) == "data: " + json + "\n\n");
    std::printf("[PASS] gemini_protocol (history, tools, images, config, errors, JSON and SSE)\n");
}
