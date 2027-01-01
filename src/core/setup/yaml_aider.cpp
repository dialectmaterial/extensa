// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Manages Aider's ~/.aider.conf.yml (OpenAI-compatible /v1 endpoint), preserving
// existing YAML settings/comments, writing atomically (0600 on POSIX), and redacting
// non-default API keys in dry-run previews.

#include "extensa/core/detail/setup_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::setup::detail {

namespace {

constexpr size_t kNpos = static_cast<size_t>(-1);

size_t count_leading_spaces(std::string_view line) {
    size_t n = 0;
    while (n < line.size() && line[n] == ' ') ++n;
    return n;
}

std::string format_aider_model(std::string_view model_id) {
    if (model_id.size() > 7 && model_id.rfind("openai/", 0) == 0) {
        return std::string(model_id);
    }
    std::string out = "openai/";
    out.append(model_id);
    return out;
}

std::string build_aider_preview(const SetupOptions& opts,
                                const std::string& oai_url,
                                const std::string& aider_model) {
    std::ostringstream ss;
    ss << "openai-api-base: " << json_escape(oai_url) << "\n"
       << "openai-api-key: " << json_escape(redact_key_for_preview(opts.api_key)) << "\n"
       << "model: " << json_escape(aider_model) << "\n";
    return ss.str();
}

enum class DocMarkerKind : uint8_t {
    None = 0,
    Clean,
    HasInlineContent,
};

DocMarkerKind classify_doc_marker(std::string_view trimmed, std::string_view marker) {
    if (trimmed == marker) return DocMarkerKind::Clean;
    if (trimmed.size() > marker.size() && trimmed.rfind(marker, 0) == 0 &&
        (trimmed[marker.size()] == ' ' || trimmed[marker.size()] == '\t')) {
        const std::string_view after = trim_ascii_ws(trimmed.substr(marker.size()));
        if (after.empty() || after.front() == '#') return DocMarkerKind::Clean;
        return DocMarkerKind::HasInlineContent;
    }
    return DocMarkerKind::None;
}

bool is_sequence_item_line(std::string_view trimmed) {
    return trimmed == "-" ||
           (trimmed.size() >= 2 && trimmed[0] == '-' && (trimmed[1] == ' ' || trimmed[1] == '\t'));
}

bool parse_yaml_mapping_line(std::string_view trimmed, std::string& key_out, std::string_view& rest_out) {
    if (trimmed.empty() || trimmed.front() == '#' || trimmed.front() == '-') return false;
    if (trimmed.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < trimmed.size()) {
            if (esc) esc = false;
            else if (trimmed[i] == '\\') esc = true;
            else if (trimmed[i] == '"') break;
            ++i;
        }
        if (i >= trimmed.size()) return false;
        std::string k;
        if (!parse_toml_string_value(trimmed.substr(0, i + 1), k)) return false;
        size_t j = i + 1;
        while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
        if (j >= trimmed.size() || trimmed[j] != ':') return false;
        if (j + 1 < trimmed.size() && trimmed[j + 1] != ' ' && trimmed[j + 1] != '\t') return false;
        key_out = std::move(k);
        rest_out = trim_ascii_ws(trimmed.substr(j + 1));
        return true;
    }
    if (trimmed.front() == '\'') {
        size_t i = 1;
        std::string k;
        while (i < trimmed.size()) {
            if (trimmed[i] == '\'') {
                if (i + 1 < trimmed.size() && trimmed[i + 1] == '\'') {
                    k.push_back('\'');
                    i += 2;
                    continue;
                }
                break;
            }
            k.push_back(trimmed[i]);
            ++i;
        }
        if (i >= trimmed.size()) return false;
        size_t j = i + 1;
        while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
        if (j >= trimmed.size() || trimmed[j] != ':') return false;
        if (j + 1 < trimmed.size() && trimmed[j + 1] != ' ' && trimmed[j + 1] != '\t') return false;
        key_out = std::move(k);
        rest_out = trim_ascii_ws(trimmed.substr(j + 1));
        return true;
    }
    size_t colon = std::string_view::npos;
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] == ':' && (i + 1 == trimmed.size() || trimmed[i + 1] == ' ' || trimmed[i + 1] == '\t')) {
            colon = i;
            break;
        }
    }
    if (colon == std::string_view::npos || colon == 0) return false;
    key_out.assign(trim_ascii_ws(trimmed.substr(0, colon)));
    rest_out = trim_ascii_ws(trimmed.substr(colon + 1));
    return !key_out.empty();
}

std::string_view strip_yaml_leading_properties(std::string_view s) {
    s = trim_ascii_ws(s);
    while (!s.empty() && (s.front() == '&' || s.front() == '!')) {
        size_t i = 1;
        while (i < s.size() && s[i] != ' ' && s[i] != '\t') ++i;
        s = trim_ascii_ws(s.substr(i));
    }
    return s;
}

bool is_yaml_block_scalar_header(std::string_view rhs) {
    const std::string_view s = strip_yaml_leading_properties(rhs);
    if (s.empty() || (s.front() != '|' && s.front() != '>')) return false;
    size_t i = 1;
    while (i < s.size() && (s[i] == '-' || s[i] == '+' || (s[i] >= '1' && s[i] <= '9'))) ++i;
    const std::string_view tail = trim_ascii_ws(s.substr(i));
    return tail.empty() || tail.front() == '#';
}

void advance_yaml_multiline_line(std::string_view s, bool& in_double, bool& in_single, int& flow_depth) {
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_double) {
            if (c == '\\') {
                ++i;
            } else if (c == '"') {
                in_double = false;
                if (flow_depth == 0) break;
            }
        } else if (in_single) {
            if (c == '\'') {
                if (i + 1 < s.size() && s[i + 1] == '\'') {
                    ++i;
                } else {
                    in_single = false;
                    if (flow_depth == 0) break;
                }
            }
        } else if (flow_depth > 0) {
            if (c == '"') {
                in_double = true;
            } else if (c == '\'') {
                in_single = true;
            } else if (c == '#' && (i == 0 || s[i - 1] == ' ' || s[i - 1] == '\t')) {
                break;
            } else if (c == '[' || c == '{') {
                ++flow_depth;
            } else if (c == ']' || c == '}') {
                --flow_depth;
                if (flow_depth == 0) break;
            }
        } else {
            break;
        }
    }
}

void start_yaml_multiline_rhs(std::string_view rhs, bool& in_double, bool& in_single, int& flow_depth) {
    const std::string_view s = strip_yaml_leading_properties(rhs);
    if (s.empty()) return;
    if (s.front() == '"') {
        in_double = true;
        advance_yaml_multiline_line(s.substr(1), in_double, in_single, flow_depth);
    } else if (s.front() == '\'') {
        in_single = true;
        advance_yaml_multiline_line(s.substr(1), in_double, in_single, flow_depth);
    } else if (s.front() == '[' || s.front() == '{') {
        flow_depth = 1;
        advance_yaml_multiline_line(s.substr(1), in_double, in_single, flow_depth);
    }
}

bool parse_aider_scalar(std::string_view raw, std::string& val_out, bool& is_null_or_empty) {
    val_out.clear();
    is_null_or_empty = false;
    raw = trim_ascii_ws(raw);
    if (raw.empty() || raw.front() == '#') {
        is_null_or_empty = true;
        return true;
    }
    if (raw.front() == '"') {
        size_t close = std::string_view::npos;
        bool esc = false;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (esc) esc = false;
            else if (raw[i] == '\\') esc = true;
            else if (raw[i] == '"') {
                close = i;
                break;
            }
        }
        if (close == std::string_view::npos) return false;
        const std::string_view tail = raw.substr(close + 1);
        const std::string_view ttail = trim_ascii_ws(tail);
        if (!ttail.empty() &&
            !(ttail.front() == '#' && !tail.empty() && (tail.front() == ' ' || tail.front() == '\t'))) {
            return false;
        }
        if (!parse_toml_string_value(raw.substr(0, close + 1), val_out)) return false;
        is_null_or_empty = val_out.empty();
        return true;
    }
    if (raw.front() == '\'') {
        std::string val;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (raw[i] == '\'') {
                if (i + 1 < raw.size() && raw[i + 1] == '\'') {
                    val.push_back('\'');
                    ++i;
                    continue;
                }
                const std::string_view tail = raw.substr(i + 1);
                const std::string_view ttail = trim_ascii_ws(tail);
                if (!ttail.empty() &&
                    !(ttail.front() == '#' && !tail.empty() && (tail.front() == ' ' || tail.front() == '\t'))) {
                    return false;
                }
                val_out = std::move(val);
                is_null_or_empty = val_out.empty();
                return true;
            }
            val.push_back(raw[i]);
        }
        return false;
    }
    const char first = raw.front();
    if (first == '[' || first == '{' || first == '|' || first == '>' ||
        first == '&' || first == '*' || first == '!' || first == '@' || first == '`') {
        return false;
    }
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '#' && (i == 0 || raw[i - 1] == ' ' || raw[i - 1] == '\t')) {
            raw = trim_ascii_ws(raw.substr(0, i));
            break;
        }
    }
    if (raw.empty() || raw == "~" || raw == "null" || raw == "Null" || raw == "NULL") {
        is_null_or_empty = true;
        return true;
    }
    val_out.assign(raw);
    return true;
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& l : lines) {
        out += l;
        out.push_back('\n');
    }
    return out;
}

struct ManagedKeyInfo {
    size_t count{0};
    size_t line_idx{kNpos};
    bool parse_ok{true};
    bool is_null_or_empty{true};
    std::string value;
};

ManagedKeyInfo* select_managed_key(std::string_view key,
                                   ManagedKeyInfo& base_info,
                                   ManagedKeyInfo& key_info,
                                   ManagedKeyInfo& model_info) {
    if (key == "openai-api-base") return &base_info;
    if (key == "openai-api-key") return &key_info;
    if (key == "model") return &model_info;
    return nullptr;
}

}  // namespace

SetupResult run_aider_yaml_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string raw;
    bool existed = false;
    if (!read_file_text(target, raw, existed, res.error)) return res;

    if (raw.size() >= 3 &&
        static_cast<unsigned char>(raw[0]) == 0xefu &&
        static_cast<unsigned char>(raw[1]) == 0xbbu &&
        static_cast<unsigned char>(raw[2]) == 0xbfu) {
        raw.erase(0, 3);
    }

    std::vector<std::string> lines = split_lines(raw);

    ManagedKeyInfo base_info;
    ManagedKeyInfo key_info;
    ManagedKeyInfo model_info;
    ManagedKeyInfo* active_managed = nullptr;
    size_t doc_end_line = kNpos;
    bool seen_content = false;
    bool in_double_quote = false;
    bool in_single_quote = false;
    int flow_depth = 0;

    for (size_t i = 0; i < lines.size(); ++i) {
        if (in_double_quote || in_single_quote || flow_depth > 0) {
            if (active_managed) active_managed->parse_ok = false;
            advance_yaml_multiline_line(lines[i], in_double_quote, in_single_quote, flow_depth);
            continue;
        }
        const std::string_view trimmed = trim_ascii_ws(lines[i]);
        if (trimmed.empty() || trimmed.front() == '#') continue;

        const bool col0 = (count_leading_spaces(lines[i]) == 0 && lines[i][0] != '\t');
        if (!col0) {
            if (!seen_content) {
                res.error = "unsupported indented root YAML in " + res.target_path +
                            " (expected column-0 top-level keys)";
                return res;
            }
            if (active_managed) active_managed->parse_ok = false;
            continue;
        }

        const DocMarkerKind start_kind = classify_doc_marker(trimmed, "---");
        if (start_kind == DocMarkerKind::HasInlineContent) {
            res.error = "unsupported inline YAML document after '---' in " + res.target_path +
                        " (convert it to a block YAML mapping)";
            return res;
        }
        if (start_kind == DocMarkerKind::Clean) {
            if (seen_content) {
                res.error = "unsupported multi-document YAML in " + res.target_path;
                return res;
            }
            continue;
        }

        const DocMarkerKind end_kind = classify_doc_marker(trimmed, "...");
        if (end_kind == DocMarkerKind::HasInlineContent) {
            res.error = "unsupported content after '...' in " + res.target_path;
            return res;
        }
        if (end_kind == DocMarkerKind::Clean) {
            doc_end_line = i;
            break;
        }

        if (!seen_content && (trimmed.front() == '{' || trimmed.front() == '[' || is_sequence_item_line(trimmed))) {
            res.error = "unsupported root flow or non-mapping YAML document in " + res.target_path +
                        " (expected a block YAML mapping)";
            return res;
        }

        std::string key;
        std::string_view rest;
        if (!parse_yaml_mapping_line(trimmed, key, rest)) {
            if (seen_content && is_sequence_item_line(trimmed)) {
                if (active_managed) active_managed->parse_ok = false;
                continue;
            }
            res.error = "unsupported or malformed YAML syntax in " + res.target_path;
            return res;
        }

        seen_content = true;
        active_managed = select_managed_key(key, base_info, key_info, model_info);
        if (active_managed) {
            ++active_managed->count;
            if (active_managed->count == 1) {
                active_managed->line_idx = i;
                active_managed->parse_ok =
                    parse_aider_scalar(rest, active_managed->value, active_managed->is_null_or_empty);
            }
        }

        if (is_yaml_block_scalar_header(rest)) {
            if (active_managed) active_managed->parse_ok = false;
        } else {
            start_yaml_multiline_rhs(rest, in_double_quote, in_single_quote, flow_depth);
            if ((in_double_quote || in_single_quote || flow_depth > 0) && active_managed) {
                active_managed->parse_ok = false;
            }
        }
    }

    if (in_double_quote || in_single_quote || flow_depth > 0) {
        res.error = "unclosed YAML string or flow collection in " + res.target_path;
        return res;
    }

    const std::string oai_url = ensure_v1_url(opts.base_url);
    const std::string aider_model = format_aider_model(opts.model_id);

    if (opts.mode == Mode::Check) {
        const bool url_ok = base_info.count == 1 && base_info.parse_ok &&
                            !base_info.is_null_or_empty && base_info.value == oai_url;
        const bool model_ok = model_info.count == 1 && model_info.parse_ok &&
                              !model_info.is_null_or_empty && model_info.value == aider_model;
        const bool key_ok = key_info.count == 1 && key_info.parse_ok &&
                            (opts.api_key_explicit ? (key_info.value == opts.api_key) : !key_info.is_null_or_empty);
        const bool ok = url_ok && model_ok && key_ok;
        res.configured = ok;
        res.ok = ok;
        res.message = ok
            ? ("aider is configured for Extensa in " + res.target_path)
            : ("aider is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        if (base_info.count > 1) {
            res.error = "duplicate top-level key 'openai-api-base' in " + res.target_path +
                        " (remove duplicate manually)";
            return res;
        }
        if (base_info.count == 1 && !base_info.parse_ok) {
            res.error = "existing 'openai-api-base' in " + res.target_path +
                        " is not a single-line scalar (edit or remove it manually)";
            return res;
        }
        if (!opts.force) {
            if (base_info.count == 0 || base_info.is_null_or_empty) {
                res.ok = true;
                res.message = "No Extensa openai-api-base found in " + res.target_path +
                              " (nothing to remove).";
                return res;
            }
            if (base_info.value != oai_url) {
                res.error = "existing openai-api-base ('" + base_info.value + "') does not match '" +
                            oai_url + "' (pass --force to remove)";
                return res;
            }
        }
        if (key_info.count > 1) {
            res.error = "duplicate top-level key 'openai-api-key' in " + res.target_path +
                        " (remove duplicate manually)";
            return res;
        }
        if (model_info.count > 1) {
            res.error = "duplicate top-level key 'model' in " + res.target_path +
                        " (remove duplicate manually)";
            return res;
        }
        if (opts.force && key_info.count == 1 && !key_info.parse_ok) {
            res.error = "existing 'openai-api-key' in " + res.target_path +
                        " is not a single-line scalar (edit or remove it manually)";
            return res;
        }
        if (opts.force && model_info.count == 1 && !model_info.parse_ok) {
            res.error = "existing 'model' in " + res.target_path +
                        " is not a single-line scalar (edit or remove it manually)";
            return res;
        }

        std::vector<bool> drop(lines.size(), false);
        bool removed = false;
        std::string preserved;
        if (base_info.count == 1) {
            drop[base_info.line_idx] = true;
            removed = true;
        }
        if (key_info.count == 1) {
            if (opts.force || (key_info.parse_ok && key_info.value == opts.api_key)) {
                drop[key_info.line_idx] = true;
                removed = true;
            } else if (!key_info.parse_ok || !key_info.is_null_or_empty) {
                preserved += "openai-api-key";
            }
        }
        if (model_info.count == 1) {
            if (opts.force || (model_info.parse_ok && model_info.value == aider_model)) {
                drop[model_info.line_idx] = true;
                removed = true;
            } else if (!model_info.parse_ok || !model_info.is_null_or_empty) {
                if (!preserved.empty()) preserved += ", ";
                preserved += "model";
            }
        }

        if (!removed) {
            res.ok = true;
            res.message = "No Extensa entry found in " + res.target_path + " (nothing to remove).";
            return res;
        }

        std::vector<std::string> kept;
        kept.reserve(lines.size());
        for (size_t i = 0; i < lines.size(); ++i) {
            if (!drop[i]) kept.push_back(std::move(lines[i]));
        }
        if (!write_file_atomic(target, join_lines(kept), res.error)) return res;

        std::string extra_note;
        if (!preserved.empty()) {
            extra_note = " (WARNING: preserved non-matching " + preserved +
                         "; pass --api-key/--model or --force to remove them too)";
        }
        res.ok = true;
        res.message = "Removed Extensa entry from " + res.target_path + extra_note;
        return res;
    }

    res.preview = build_aider_preview(opts, oai_url, aider_model);
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    // Mode::Apply: reject duplicate or non-scalar managed keys before mutating anything.
    struct ManagedSpec {
        const char* name;
        const ManagedKeyInfo* info;
    };
    for (const ManagedSpec& spec : {
             ManagedSpec{"openai-api-base", &base_info},
             ManagedSpec{"openai-api-key", &key_info},
             ManagedSpec{"model", &model_info}}) {
        if (spec.info->count > 1) {
            res.error = std::string("duplicate top-level key '") + spec.name + "' in " + res.target_path +
                        " (remove duplicate manually)";
            return res;
        }
        if (spec.info->count == 1 && !spec.info->parse_ok) {
            res.error = std::string("existing '") + spec.name + "' in " + res.target_path +
                        " is not a single-line scalar (edit or remove it manually)";
            return res;
        }
    }

    if (!opts.force) {
        if (base_info.count == 1 && !base_info.is_null_or_empty && base_info.value != oai_url) {
            res.error = "openai-api-base is already set to '" + base_info.value +
                        "' in " + res.target_path + " (pass --force to overwrite)";
            return res;
        }
        if (model_info.count == 1 && !model_info.is_null_or_empty && model_info.value != aider_model) {
            res.error = "model is already set to '" + model_info.value +
                        "' in " + res.target_path + " (pass --force to overwrite)";
            return res;
        }
        if (key_info.count == 1 && !key_info.is_null_or_empty && key_info.value != opts.api_key) {
            res.error = "openai-api-key is already set in " + res.target_path +
                        " (pass --force to overwrite)";
            return res;
        }
    }

    std::vector<std::string> to_insert;
    const std::string base_line = "openai-api-base: " + json_escape(oai_url);
    const std::string key_line = "openai-api-key: " + json_escape(opts.api_key);
    const std::string model_line = "model: " + json_escape(aider_model);

    if (base_info.count == 1) lines[base_info.line_idx] = base_line;
    else to_insert.push_back(base_line);

    if (key_info.count == 1) lines[key_info.line_idx] = key_line;
    else to_insert.push_back(key_line);

    if (model_info.count == 1) lines[model_info.line_idx] = model_line;
    else to_insert.push_back(model_line);

    if (!to_insert.empty()) {
        const size_t insert_pos = (doc_end_line != kNpos) ? doc_end_line : lines.size();
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                     to_insert.begin(), to_insert.end());
    }

    if (!write_file_atomic(target, join_lines(lines), res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured aider in " + res.target_path;
    return res;
}

}  // namespace extensa::setup::detail
