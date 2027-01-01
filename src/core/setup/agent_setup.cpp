// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Preserves existing user settings, writes atomically (temp + rename, 0600 on POSIX),
// and redacts non-default API keys in dry-run previews.

#include "extensa/core/detail/setup_internal.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>

namespace extensa::setup {

namespace fs = std::filesystem;

namespace {

using namespace detail;

void dump_json_impl(const json::Value& v, int indent, std::string& out) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_i64());
    } else if (v.is_double()) {
        char buf[64];
        const double d = v.as_f64();
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            std::snprintf(buf, sizeof(buf), "%.15g", d);
            out += buf;
        }
    } else if (v.is_string()) {
        out += json_escape(v.as_string());
    } else if (v.is_array()) {
        const auto& arr = v.as_array();
        if (arr.empty()) {
            out += "[]";
            return;
        }
        out += "[\n";
        for (size_t i = 0; i < arr.size(); ++i) {
            out.append(static_cast<size_t>(indent + 2), ' ');
            dump_json_impl(arr[i], indent + 2, out);
            if (i + 1 < arr.size()) out.push_back(',');
            out.push_back('\n');
        }
        out.append(static_cast<size_t>(indent), ' ');
        out.push_back(']');
    } else if (v.is_object()) {
        const auto& obj = v.as_object();
        if (obj.empty()) {
            out += "{}";
            return;
        }
        out += "{\n";
        size_t idx = 0;
        for (const auto& [k, val] : obj) {
            out.append(static_cast<size_t>(indent + 2), ' ');
            out += json_escape(k);
            out += ": ";
            dump_json_impl(val, indent + 2, out);
            if (++idx < obj.size()) out.push_back(',');
            out.push_back('\n');
        }
        out.append(static_cast<size_t>(indent), ' ');
        out.push_back('}');
    }
}

std::string dump_json(const json::Value& v) {
    std::string out;
    dump_json_impl(v, 0, out);
    out.push_back('\n');
    return out;
}

json::Value make_str(std::string s) {
    json::Value v;
    v.data = std::move(s);
    return v;
}

json::Value make_bool(bool b) {
    json::Value v;
    v.data = b;
    return v;
}

json::Value make_i64(int64_t n) {
    json::Value v;
    v.data = n;
    return v;
}

json::Value make_double(double d) {
    json::Value v;
    v.data = d;
    return v;
}

json::Value make_null() {
    return json::Value{};
}

json::Value make_arr(json::Array a) {
    json::Value v;
    v.data = std::move(a);
    return v;
}

json::Value make_obj(json::Object o) {
    json::Value v;
    v.data = std::move(o);
    return v;
}

json::Object& ensure_object_field(json::Object& parent, const std::string& key) {
    auto it = parent.find(key);
    if (it == parent.end() || !it->second.is_object()) {
        parent[key] = make_obj({});
    }
    return std::get<json::Object>(parent[key].data);
}

bool json_values_equal(const json::Value& a, const json::Value& b) {
    if (a.is_null() && b.is_null()) return true;
    if (a.is_bool() && b.is_bool()) return a.as_bool() == b.as_bool();
    if (a.is_int() && b.is_int()) return a.as_i64() == b.as_i64();
    if ((a.is_int() || a.is_double()) && (b.is_int() || b.is_double())) {
        const double da = a.is_int() ? static_cast<double>(a.as_i64()) : a.as_f64();
        const double db = b.is_int() ? static_cast<double>(b.as_i64()) : b.as_f64();
        return da == db;
    }
    if (a.is_string() && b.is_string()) return a.as_string() == b.as_string();
    if (a.is_array() && b.is_array()) {
        const auto& aa = a.as_array();
        const auto& ba = b.as_array();
        if (aa.size() != ba.size()) return false;
        for (size_t i = 0; i < aa.size(); ++i) {
            if (!json_values_equal(aa[i], ba[i])) return false;
        }
        return true;
    }
    if (a.is_object() && b.is_object()) {
        const auto& ao = a.as_object();
        const auto& bo = b.as_object();
        if (ao.size() != bo.size()) return false;
        for (const auto& [k, v] : ao) {
            const auto it = bo.find(k);
            if (it == bo.end() || !json_values_equal(v, it->second)) return false;
        }
        return true;
    }
    return false;
}

bool has_control_chars(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) return true;
    }
    return false;
}

bool valid_identifier(std::string_view s) {
    if (s.empty() || s.size() > 64) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

json::Value build_pi_provider(const SetupOptions& opts, bool redact_secret) {
    json::Object think_map;
    think_map["off"] = make_str("none");
    think_map["minimal"] = make_null();
    think_map["low"] = make_str("low");
    think_map["medium"] = make_null();
    think_map["high"] = make_str("high");
    think_map["xhigh"] = make_str("xhigh");
    think_map["max"] = make_null();

    json::Object cost;
    cost["input"] = make_i64(0);
    cost["output"] = make_i64(0);
    cost["cacheRead"] = make_i64(0);
    cost["cacheWrite"] = make_i64(0);

    json::Object sampling;
    sampling["temperature"] = make_double(1.0);
    sampling["top_p"] = make_double(0.95);
    sampling["top_k"] = make_i64(20);

    json::Object sampling_off;
    sampling_off["temperature"] = make_double(0.7);
    sampling_off["top_p"] = make_double(0.95);
    sampling_off["top_k"] = make_i64(20);

    json::Object sampling_by_level;
    sampling_by_level["off"] = make_obj(std::move(sampling_off));

    json::Object compat;
    compat["supportsStore"] = make_bool(false);
    compat["supportsDeveloperRole"] = make_bool(true);
    compat["supportsMidConvoSystemMessages"] = make_bool(true);
    compat["supportsReasoningEffort"] = make_bool(true);
    compat["maxTokensField"] = make_str("max_tokens");
    compat["thinkingFormat"] = make_str("openai");

    json::Object model;
    model["id"] = make_str(opts.model_id);
    model["name"] = make_str("Extensa (" + opts.model_id + ")");
    model["reasoning"] = make_bool(true);
    model["thinkingLevelMap"] = make_obj(std::move(think_map));
    model["input"] = make_arr({make_str("text"), make_str("image")});
    model["contextWindow"] = make_i64(static_cast<int64_t>(opts.context_window));
    model["maxTokens"] = make_i64(static_cast<int64_t>(opts.max_tokens));
    model["cost"] = make_obj(std::move(cost));
    model["samplingParams"] = make_obj(std::move(sampling));
    model["samplingParamsByThinkingLevel"] = make_obj(std::move(sampling_by_level));
    model["compat"] = make_obj(std::move(compat));

    json::Object provider;
    provider["baseUrl"] = make_str(ensure_v1_url(opts.base_url));
    provider["api"] = make_str("openai-completions");
    provider["apiKey"] = make_str(redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key);
    provider["models"] = make_arr({make_obj(std::move(model))});
    return make_obj(std::move(provider));
}

json::Value build_opencode_provider(const SetupOptions& opts, bool redact_secret) {
    json::Object options;
    options["baseURL"] = make_str(ensure_v1_url(opts.base_url));
    options["apiKey"] = make_str(redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key);

    json::Object limit;
    limit["context"] = make_i64(static_cast<int64_t>(opts.context_window));
    limit["output"] = make_i64(static_cast<int64_t>(opts.max_tokens));

    json::Object model;
    model["name"] = make_str("Extensa (" + opts.model_id + ")");
    model["limit"] = make_obj(std::move(limit));

    json::Object models;
    models[opts.model_id] = make_obj(std::move(model));

    json::Object provider;
    provider["npm"] = make_str("@ai-sdk/openai-compatible");
    provider["name"] = make_str("Extensa (local)");
    provider["options"] = make_obj(std::move(options));
    provider["models"] = make_obj(std::move(models));
    return make_obj(std::move(provider));
}

}  // namespace

SetupResult detail::run_json_agent_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string raw;
    bool existed = false;
    if (!read_file_text(target, raw, existed, res.error)) return res;

    json::Value root = make_obj({});
    if (existed && !raw.empty()) {
        auto pr = json::parse(raw);
        if (!pr.ok || !pr.value.is_object()) {
            res.error = "existing config " + res.target_path + " is not a valid JSON object: " + pr.error;
            return res;
        }
        root = std::move(pr.value);
    }
    auto& root_obj = std::get<json::Object>(root.data);

    const std::string anth_url = strip_v1_url(opts.base_url);
    const std::string oai_url = ensure_v1_url(opts.base_url);

    if (opts.mode == Mode::Check) {
        bool ok = false;
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    const bool url_ok = p->get("baseUrl") && p->get("baseUrl")->as_string_or("") == oai_url;
                    const bool api_ok = p->get("api") && p->get("api")->as_string_or("") == "openai-completions";
                    bool model_ok = false;
                    if (const auto* mods = p->get("models"); mods && mods->is_array()) {
                        for (const auto& m : mods->as_array()) {
                            if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                                model_ok = true;
                                break;
                            }
                        }
                    }
                    ok = url_ok && api_ok && model_ok;
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                const bool url_ok =
                    env->get("ANTHROPIC_BASE_URL") && env->get("ANTHROPIC_BASE_URL")->as_string_or("") == anth_url;
                const bool model_ok =
                    env->get("ANTHROPIC_MODEL") && env->get("ANTHROPIC_MODEL")->as_string_or("") == opts.model_id;
                const std::string cur_tok =
                    env->get("ANTHROPIC_AUTH_TOKEN") ? env->get("ANTHROPIC_AUTH_TOKEN")->as_string_or("") : "";
                const bool token_ok = opts.api_key_explicit ? (cur_tok == opts.api_key) : !cur_tok.empty();
                ok = url_ok && model_ok && token_ok;
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    const auto* npm = p->get("npm");
                    const bool npm_ok = npm && npm->as_string_or("") == "@ai-sdk/openai-compatible";
                    const auto* popts = p->get("options");
                    const auto* burl = (popts && popts->is_object()) ? popts->get("baseURL") : nullptr;
                    const bool url_ok = burl && burl->as_string_or("") == oai_url;
                    const auto* pmods = p->get("models");
                    const auto* pmod = (pmods && pmods->is_object()) ? pmods->get(opts.model_id) : nullptr;
                    const bool model_ok = pmod && pmod->is_object();
                    ok = npm_ok && url_ok && model_ok;
                }
            }
        }
        res.configured = ok;
        res.ok = ok;
        res.message = ok
            ? (opts.agent + " is configured for Extensa in " + res.target_path)
            : (opts.agent + " is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        bool removed = false;
        std::string extra_note;
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (auto it = root_obj.find("providers"); it != root_obj.end() && it->second.is_object()) {
                auto& provs = std::get<json::Object>(it->second.data);
                if (auto pit = provs.find(opts.provider_id); pit != provs.end()) {
                    const std::string existing_url =
                        (pit->second.is_object() && pit->second.get("baseUrl"))
                            ? pit->second.get("baseUrl")->as_string_or("")
                            : "";
                    if (!opts.force && !existing_url.empty() && existing_url != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' points to '" + existing_url +
                                    "' instead of '" + oai_url + "' (pass --force to remove)";
                        return res;
                    }
                    // Preserve sibling models and custom user fields under the same provider unless --force.
                    if (!opts.force && pit->second.is_object()) {
                        auto& pobj = std::get<json::Object>(pit->second.data);
                        bool has_custom_fields = false;
                        for (const auto& [k, _] : pobj) {
                            if (k != "baseUrl" && k != "api" && k != "apiKey" && k != "models") {
                                has_custom_fields = true;
                                break;
                            }
                        }
                        if (auto mit = pobj.find("models"); mit != pobj.end() && mit->second.is_array()) {
                            auto& arr = std::get<json::Array>(mit->second.data);
                            const size_t before = arr.size();
                            arr.erase(std::remove_if(arr.begin(), arr.end(), [&](const json::Value& m) {
                                          const auto* mid = m.is_object() ? m.get("id") : nullptr;
                                          return mid && mid->as_string_or("") == opts.model_id;
                                      }),
                                      arr.end());
                            removed = (arr.size() < before);
                            if (arr.empty() && removed && !has_custom_fields) {
                                provs.erase(pit);
                            }
                        } else if (!has_custom_fields) {
                            removed = (provs.erase(opts.provider_id) > 0);
                        } else {
                            // No `models` array, but custom user fields exist: remove only Extensa's
                            // matching fields and preserve the provider shell.
                            removed = (pobj.erase("baseUrl") > 0) || removed;
                            if (const auto ait = pobj.find("api");
                                ait != pobj.end() && ait->second.as_string_or("") == "openai-completions") {
                                pobj.erase(ait);
                                removed = true;
                            }
                            if (const auto kit = pobj.find("apiKey");
                                kit != pobj.end() && kit->second.as_string_or("") == opts.api_key) {
                                pobj.erase(kit);
                                removed = true;
                            }
                        }
                    } else {
                        removed = (provs.erase(opts.provider_id) > 0);
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (auto it = root_obj.find("env"); it != root_obj.end() && it->second.is_object()) {
                auto& env = std::get<json::Object>(it->second.data);
                const auto url_it = env.find("ANTHROPIC_BASE_URL");
                const std::string existing_url =
                    (url_it != env.end()) ? url_it->second.as_string_or("") : "";
                if (!opts.force && existing_url != anth_url) {
                    if (existing_url.empty()) {
                        res.ok = true;
                        res.message = "No Extensa ANTHROPIC_BASE_URL found in " + res.target_path +
                                      " (nothing to remove).";
                        return res;
                    }
                    res.error = "existing ANTHROPIC_BASE_URL ('" + existing_url + "') does not match '" +
                                anth_url + "' (pass --force to remove)";
                    return res;
                }
                removed = (env.erase("ANTHROPIC_BASE_URL") > 0) || removed;
                // only remove ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL if they match Extensa's values
                // (or --force is passed), so pre-existing/customized user values are preserved, and warn when kept.
                std::string preserved;
                if (const auto tok_it = env.find("ANTHROPIC_AUTH_TOKEN"); tok_it != env.end()) {
                    const std::string cur_tok = tok_it->second.as_string_or("");
                    if (opts.force || cur_tok == opts.api_key) {
                        env.erase(tok_it);
                        removed = true;
                    } else if (!cur_tok.empty()) {
                        preserved += "ANTHROPIC_AUTH_TOKEN";
                    }
                }
                if (const auto mod_it = env.find("ANTHROPIC_MODEL"); mod_it != env.end()) {
                    const std::string cur_mod = mod_it->second.as_string_or("");
                    if (opts.force || cur_mod == opts.model_id) {
                        env.erase(mod_it);
                        removed = true;
                    } else if (!cur_mod.empty()) {
                        if (!preserved.empty()) preserved += ", ";
                        preserved += "ANTHROPIC_MODEL";
                    }
                }
                if (!preserved.empty()) {
                    extra_note = " (WARNING: preserved non-matching " + preserved +
                                 "; pass --api-key/--model or --force to remove them too)";
                }
            }
        } else if (opts.agent == "opencode") {
            if (auto it = root_obj.find("provider"); it != root_obj.end() && it->second.is_object()) {
                auto& provs = std::get<json::Object>(it->second.data);
                if (auto pit = provs.find(opts.provider_id); pit != provs.end()) {
                    std::string existing_url;
                    if (pit->second.is_object()) {
                        if (const auto* o = pit->second.get("options"); o && o->is_object() && o->get("baseURL")) {
                            existing_url = o->get("baseURL")->as_string_or("");
                        }
                    }
                    if (!opts.force && !existing_url.empty() && existing_url != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' points to '" + existing_url +
                                    "' instead of '" + oai_url + "' (pass --force to remove)";
                        return res;
                    }
                    // Preserve sibling models and custom user fields/options under the same provider unless --force.
                    if (!opts.force && pit->second.is_object()) {
                        auto& pobj = std::get<json::Object>(pit->second.data);
                        bool has_custom_fields = false;
                        for (const auto& [k, v] : pobj) {
                            if (k != "npm" && k != "name" && k != "options" && k != "models") {
                                has_custom_fields = true;
                                break;
                            }
                            if (k == "options" && v.is_object()) {
                                for (const auto& [ok, _] : v.as_object()) {
                                    if (ok != "baseURL" && ok != "apiKey") {
                                        has_custom_fields = true;
                                        break;
                                    }
                                }
                                if (has_custom_fields) break;
                            }
                        }
                        if (auto mit = pobj.find("models"); mit != pobj.end() && mit->second.is_object()) {
                            auto& mobj = std::get<json::Object>(mit->second.data);
                            removed = (mobj.erase(opts.model_id) > 0);
                            if (mobj.empty() && removed && !has_custom_fields) {
                                provs.erase(pit);
                            }
                        } else if (!has_custom_fields) {
                            removed = (provs.erase(opts.provider_id) > 0);
                        } else {
                            // No `models` object, but custom user fields/options exist: remove only Extensa's
                            // matching fields and preserve the provider shell.
                            if (auto oit = pobj.find("options"); oit != pobj.end() && oit->second.is_object()) {
                                auto& oobj = std::get<json::Object>(oit->second.data);
                                removed = (oobj.erase("baseURL") > 0) || removed;
                                if (const auto kit = oobj.find("apiKey");
                                    kit != oobj.end() && kit->second.as_string_or("") == opts.api_key) {
                                    oobj.erase(kit);
                                    removed = true;
                                }
                            }
                            if (const auto nit = pobj.find("npm");
                                nit != pobj.end() && nit->second.as_string_or("") == "@ai-sdk/openai-compatible") {
                                pobj.erase(nit);
                                removed = true;
                            }
                            if (const auto namit = pobj.find("name");
                                namit != pobj.end() && namit->second.as_string_or("") == "Extensa (local)") {
                                pobj.erase(namit);
                                removed = true;
                            }
                        }
                    } else {
                        removed = (provs.erase(opts.provider_id) > 0);
                    }
                }
            }
        }
        if (!removed) {
            res.ok = true;
            res.message = "No Extensa entry found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!write_file_atomic(target, dump_json(root), res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa entry from " + res.target_path + extra_note;
        return res;
    }

    // refuse to silently overwrite wrong-typed JSON containers (e.g. `"providers": [...]`, `"env": "x"`).
    if (opts.mode == Mode::Apply) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers")) {
                if (!provs->is_object()) {
                    res.error = "'providers' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                    return res;
                }
                if (const auto* p = provs->get(opts.provider_id)) {
                    if (!p->is_object()) {
                        res.error = "provider '" + opts.provider_id + "' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* mods = p->get("models"); mods && !mods->is_array()) {
                        res.error = "provider '" + opts.provider_id + ".models' in " + res.target_path +
                                    " is not a JSON array (refusing to overwrite)";
                        return res;
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && !env->is_object()) {
                res.error = "'env' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                return res;
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider")) {
                if (!provs->is_object()) {
                    res.error = "'provider' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                    return res;
                }
                if (const auto* p = provs->get(opts.provider_id)) {
                    if (!p->is_object()) {
                        res.error = "provider '" + opts.provider_id + "' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* o = p->get("options"); o && !o->is_object()) {
                        res.error = "provider '" + opts.provider_id + ".options' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* m = p->get("models"); m && !m->is_object()) {
                        res.error = "provider '" + opts.provider_id + ".models' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                }
            }
        }
    }

    // Conflict protection on Apply: refuse to silently overwrite conflicting URLs, API keys,
    // or customized model entries unless --force is given.
    if (opts.mode == Mode::Apply && !opts.force) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* u = p->get("baseUrl")) {
                        const std::string cur = u->as_string_or("");
                        if (!cur.empty() && cur != oai_url) {
                            res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                        "' (pass --force to overwrite or use --provider <name>)";
                            return res;
                        }
                    }
                    if (const auto* a = p->get("api")) {
                        const std::string cur = a->as_string_or("");
                        if (!cur.empty() && cur != "openai-completions") {
                            res.error = "provider '" + opts.provider_id + "' already sets api='" + cur +
                                        "' in " + res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* k = p->get("apiKey")) {
                        const std::string cur = k->as_string_or("");
                        if (!cur.empty() && cur != opts.api_key) {
                            res.error = "provider '" + opts.provider_id + "' already sets apiKey in " +
                                        res.target_path + " (pass --api-key matching it, or --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* mods = p->get("models"); mods && mods->is_array()) {
                        const json::Value fresh_prov = build_pi_provider(opts, /*redact_secret=*/false);
                        const auto* fresh_mods = fresh_prov.get("models");
                        if (fresh_mods && fresh_mods->is_array() && !fresh_mods->as_array().empty()) {
                            const json::Value& expected_model = fresh_mods->as_array()[0];
                            for (const auto& m : mods->as_array()) {
                                const auto* mid = m.is_object() ? m.get("id") : nullptr;
                                if (mid && mid->as_string_or("") == opts.model_id) {
                                    if (!json_values_equal(m, expected_model)) {
                                        res.error = "model '" + opts.model_id + "' under provider '" + opts.provider_id +
                                                    "' already has custom settings in " + res.target_path +
                                                    " (pass --force to overwrite)";
                                        return res;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                if (const auto* u = env->get("ANTHROPIC_BASE_URL")) {
                    const std::string cur = u->as_string_or("");
                    if (!cur.empty() && cur != anth_url) {
                        res.error = "ANTHROPIC_BASE_URL is already set to '" + cur +
                                    "' in " + res.target_path + " (pass --force to overwrite)";
                        return res;
                    }
                }
                // refuse to silently overwrite pre-existing user ANTHROPIC_MODEL or ANTHROPIC_AUTH_TOKEN.
                if (const auto* m = env->get("ANTHROPIC_MODEL")) {
                    const std::string cur = m->as_string_or("");
                    if (!cur.empty() && cur != opts.model_id) {
                        res.error = "ANTHROPIC_MODEL is already set to '" + cur +
                                    "' in " + res.target_path + " (pass --force to overwrite)";
                        return res;
                    }
                }
                if (const auto* t = env->get("ANTHROPIC_AUTH_TOKEN")) {
                    const std::string cur = t->as_string_or("");
                    if (!cur.empty() && cur != opts.api_key) {
                        res.error = "ANTHROPIC_AUTH_TOKEN is already set in " + res.target_path +
                                    " (pass --force to overwrite)";
                        return res;
                    }
                }
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* npm = p->get("npm")) {
                        const std::string cur = npm->as_string_or("");
                        if (!cur.empty() && cur != "@ai-sdk/openai-compatible") {
                            res.error = "provider '" + opts.provider_id + "' already sets npm='" + cur +
                                        "' in " + res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* o = p->get("options"); o && o->is_object()) {
                        if (const auto* u = o->get("baseURL")) {
                            const std::string cur = u->as_string_or("");
                            if (!cur.empty() && cur != oai_url) {
                                res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                            "' (pass --force to overwrite or use --provider <name>)";
                                return res;
                            }
                        }
                        if (const auto* k = o->get("apiKey")) {
                            const std::string cur = k->as_string_or("");
                            if (!cur.empty() && cur != opts.api_key) {
                                res.error = "provider '" + opts.provider_id + "' already sets options.apiKey in " +
                                            res.target_path + " (pass --api-key matching it, or --force to overwrite)";
                                return res;
                            }
                        }
                    }
                    if (const auto* mods = p->get("models"); mods && mods->is_object()) {
                        if (const auto* existing_m = mods->get(opts.model_id)) {
                            const json::Value fresh_prov = build_opencode_provider(opts, /*redact_secret=*/false);
                            const auto* fresh_mods = fresh_prov.get("models");
                            const json::Value* expected_m =
                                (fresh_mods && fresh_mods->is_object()) ? fresh_mods->get(opts.model_id) : nullptr;
                            if (expected_m && !json_values_equal(*existing_m, *expected_m)) {
                                res.error = "model '" + opts.model_id + "' under provider '" + opts.provider_id +
                                            "' already has custom settings in " + res.target_path +
                                            " (pass --force to overwrite)";
                                return res;
                            }
                        }
                    }
                }
            }
        }
    }

    // Build preview snippet (redacted) and mutated full JSON object, preserving sibling models
    // and custom nested fields on an existing matching provider.
    json::Value preview_snippet = make_obj({});
    if (opts.agent == "pi" || opts.agent == "omp") {
        auto& provs = ensure_object_field(root_obj, "providers");
        json::Value fresh = build_pi_provider(opts, /*redact_secret=*/false);
        auto& fresh_obj = std::get<json::Object>(fresh.data);
        auto& dst = ensure_object_field(provs, opts.provider_id);
        dst["baseUrl"] = std::move(fresh_obj["baseUrl"]);
        dst["api"] = std::move(fresh_obj["api"]);
        dst["apiKey"] = std::move(fresh_obj["apiKey"]);
        json::Value new_model = std::move(std::get<json::Array>(fresh_obj["models"].data)[0]);
        if (auto mit = dst.find("models"); mit != dst.end() && mit->second.is_array()) {
            auto& arr = std::get<json::Array>(mit->second.data);
            bool replaced = false;
            for (auto& m : arr) {
                if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                    m = new_model;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) arr.push_back(std::move(new_model));
        } else {
            dst["models"] = make_arr({std::move(new_model)});
        }
        json::Object pwrap;
        pwrap[opts.provider_id] = build_pi_provider(opts, /*redact_secret=*/true);
        json::Object top;
        top["providers"] = make_obj(std::move(pwrap));
        preview_snippet = make_obj(std::move(top));
    } else if (opts.agent == "claude-code") {
        auto& env = ensure_object_field(root_obj, "env");
        env["ANTHROPIC_BASE_URL"] = make_str(anth_url);
        env["ANTHROPIC_AUTH_TOKEN"] = make_str(opts.api_key);
        env["ANTHROPIC_MODEL"] = make_str(opts.model_id);
        json::Object eprev;
        eprev["ANTHROPIC_BASE_URL"] = make_str(anth_url);
        eprev["ANTHROPIC_AUTH_TOKEN"] = make_str(redact_key_for_preview(opts.api_key));
        eprev["ANTHROPIC_MODEL"] = make_str(opts.model_id);
        json::Object top;
        top["env"] = make_obj(std::move(eprev));
        preview_snippet = make_obj(std::move(top));
    } else if (opts.agent == "opencode") {
        auto& provs = ensure_object_field(root_obj, "provider");
        json::Value fresh = build_opencode_provider(opts, /*redact_secret=*/false);
        auto& fresh_obj = std::get<json::Object>(fresh.data);
        auto& dst = ensure_object_field(provs, opts.provider_id);
        dst["npm"] = std::move(fresh_obj["npm"]);
        dst["name"] = std::move(fresh_obj["name"]);
        auto& dst_opts = ensure_object_field(dst, "options");
        auto& fresh_opts = std::get<json::Object>(fresh_obj["options"].data);
        dst_opts["baseURL"] = std::move(fresh_opts["baseURL"]);
        dst_opts["apiKey"] = std::move(fresh_opts["apiKey"]);
        auto& dst_models = ensure_object_field(dst, "models");
        auto& fresh_models = std::get<json::Object>(fresh_obj["models"].data);
        dst_models[opts.model_id] = std::move(fresh_models[opts.model_id]);
        json::Object pwrap;
        pwrap[opts.provider_id] = build_opencode_provider(opts, /*redact_secret=*/true);
        json::Object top;
        top["provider"] = make_obj(std::move(pwrap));
        preview_snippet = make_obj(std::move(top));
    }

    res.preview = dump_json(preview_snippet);
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    if (!write_file_atomic(target, dump_json(root), res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured " + opts.agent + " in " + res.target_path;
    return res;
}

namespace {

void print_setup_usage(FILE* err) {
    std::fprintf(err,
        "Usage:\n"
        "  extensa setup --list\n"
        "  extensa setup <agent> [options]\n\n"
        "Agents: pi, omp, claude-code, codex, opencode, aider\n\n"
        "Options:\n"
        "  --dry-run            Preview changes without writing (default; mutually exclusive with other mode flags)\n"
        "  --apply              Write config atomically (0600 on POSIX; refuses to overwrite conflicting entries unless --force)\n"
        "  --check              Verify Extensa wiring (exits 0 if configured, 1 otherwise)\n"
        "  --uninstall          Remove only the matching Extensa entry\n"
        "  --force              Allow overwriting or removing conflicting existing entries\n"
        "  --url <URL>          Extensa server URL (default: http://127.0.0.1:8087)\n"
        "  --model <ID>         Model ID advertised by extensa serve (default: qwen4-35b-a3b)\n"
        "  --provider <NAME>    Provider key for pi/omp/codex/opencode (default: extensa)\n"
        "  --api-key <KEY>      API key/token value (default: local-extensa)\n"
        "  --ctx <N>            Advertised context window (default: 16384)\n"
        "  --config-path <PATH> Override target config file path\n");
}

bool has_json_extension(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return ext == ".json";
}

bool parse_positive_u32(std::string_view s, uint32_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto rc = std::from_chars(s.data(), s.data() + s.size(), v);
    if (rc.ec != std::errc{} || rc.ptr != s.data() + s.size() || v == 0 || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

}  // namespace

std::vector<AgentSpec> list_agents() {
    return {
        {"pi",          "Pi Coding Agent",  "OpenAI Chat Completions", ".pi/agent/models.json"},
        {"omp",         "Oh My Pi (omp)",   "OpenAI Chat Completions", ".omp/agent/models.yml"},
        {"claude-code", "Claude Code",      "Anthropic Messages",      ".claude/settings.json"},
        {"codex",       "Codex CLI",        "OpenAI Responses",        ".codex/config.toml"},
        {"opencode",    "OpenCode",         "OpenAI-Compatible",       ".config/opencode/opencode.json"},
        {"aider",       "Aider",            "OpenAI Chat Completions", ".aider.conf.yml"},
    };
}

bool find_agent(std::string_view id, AgentSpec& out) {
    for (const auto& a : list_agents()) {
        if (a.id == id) {
            out = a;
            return true;
        }
    }
    return false;
}

std::string resolve_default_config_path(const AgentSpec& spec, std::string& err) {
    const char* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home || !home[0]) home = std::getenv("USERPROFILE");
#endif
    if (!home || !home[0]) {
        err = "HOME environment variable is not set (use --config-path to specify target file)";
        return {};
    }
    return (fs::path(home) / spec.default_rel_path).string();
}

SetupResult run_agent_setup(const SetupOptions& opts) {
    SetupResult res;
    AgentSpec spec;
    if (!find_agent(opts.agent, spec)) {
        res.usage_error = true;
        res.error = "unknown agent '" + opts.agent + "' (use `extensa setup --list`)";
        return res;
    }
    if (!valid_identifier(opts.provider_id)) {
        res.usage_error = true;
        res.error = "invalid --provider name '" + opts.provider_id + "' (allowed: [A-Za-z0-9_-])";
        return res;
    }
    if (opts.base_url.empty() || has_control_chars(opts.base_url)) {
        res.usage_error = true;
        res.error = "--url must be non-empty and must not contain control characters";
        return res;
    }
    if (opts.model_id.empty() || has_control_chars(opts.model_id)) {
        res.usage_error = true;
        res.error = "--model must be non-empty and must not contain control characters";
        return res;
    }
    if (has_control_chars(opts.api_key)) {
        res.usage_error = true;
        res.error = "--api-key must not contain control characters";
        return res;
    }
    if (has_control_chars(opts.config_path_override)) {
        res.usage_error = true;
        res.error = "--config-path must not contain control characters";
        return res;
    }

    std::string target_str = opts.config_path_override;
    if (target_str.empty()) {
        target_str = resolve_default_config_path(spec, res.error);
        if (target_str.empty()) return res;
        if (opts.agent == "omp") {
            // omp 19.5+ reads models.yml and only migrates legacy models.json when models.yml is absent.
            const fs::path yml_path(target_str);
            const fs::path legacy_json = yml_path.parent_path() / "models.json";
            std::error_code ec1, ec2;
            const auto yml_st = fs::symlink_status(yml_path, ec1);
            const bool yml_present = !ec1 && fs::exists(yml_st);
            const auto json_st = fs::symlink_status(legacy_json, ec2);
            const bool json_present = !ec2 && fs::exists(json_st);
            if (!yml_present && json_present) {
                return run_json_agent_setup(opts, legacy_json);
            }
            return run_omp_yaml_setup(opts, yml_path);
        }
    }

    const fs::path target(target_str);
    if (opts.agent == "aider") {
        return run_aider_yaml_setup(opts, target);
    }
    if (opts.agent == "codex") {
        return run_codex_setup(opts, target);
    }
    if (opts.agent == "omp" && !has_json_extension(target)) {
        return run_omp_yaml_setup(opts, target);
    }
    return run_json_agent_setup(opts, target);
}

int detail::run_setup_cli_with_streams(int argc, const char* const* argv, FILE* out, FILE* err) {
    if (argc < 3) {
        print_setup_usage(err);
        return 2;
    }

    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "-h" || a == "--help") {
            print_setup_usage(err);
            return 0;
        }
    }

    auto needs_value = [](std::string_view a) {
        return a == "--url" || a == "--model" || a == "--provider" ||
               a == "--api-key" || a == "--ctx" || a == "--config-path";
    };

    SetupOptions opts;
    bool saw_list = false;
    bool mode_set = false;
    std::string mode_flag;
    bool saw_value_opt = false;

    auto set_mode = [&](Mode m, const std::string& flag) -> bool {
        if (mode_set && opts.mode != m) {
            std::fprintf(err,
                         "extensa setup: conflicting mode flags '%s' and '%s' (choose only one of "
                         "--dry-run, --apply, --check, --uninstall)\n",
                         mode_flag.c_str(), flag.c_str());
            return false;
        }
        opts.mode = m;
        mode_set = true;
        mode_flag = flag;
        return true;
    };

    auto is_known_flag = [](std::string_view a) {
        return a == "-h" || a == "--help" || a == "--list" || a == "--dry-run" || a == "--apply" ||
               a == "--check" || a == "--uninstall" || a == "--force" || a == "--url" || a == "--model" ||
               a == "--provider" || a == "--api-key" || a == "--ctx" || a == "--config-path";
    };

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (needs_value(arg) &&
            (i + 1 >= argc || (arg != "--api-key" && is_known_flag(argv[i + 1])))) {
            std::fprintf(err, "extensa setup: missing value for '%s'\n", arg.c_str());
            print_setup_usage(err);
            return 2;
        }
        if (arg == "--list") {
            saw_list = true;
        } else if (arg == "--dry-run") {
            if (!set_mode(Mode::DryRun, arg)) return 2;
        } else if (arg == "--apply") {
            if (!set_mode(Mode::Apply, arg)) return 2;
        } else if (arg == "--check") {
            if (!set_mode(Mode::Check, arg)) return 2;
        } else if (arg == "--uninstall") {
            if (!set_mode(Mode::Uninstall, arg)) return 2;
        } else if (arg == "--force") {
            opts.force = true;
        } else if (arg == "--url") {
            opts.base_url = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--model") {
            opts.model_id = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--provider") {
            opts.provider_id = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--api-key") {
            opts.api_key = argv[++i];
            opts.api_key_explicit = true;
            saw_value_opt = true;
        } else if (arg == "--ctx") {
            const char* raw = argv[++i];
            uint32_t v = 0;
            if (!parse_positive_u32(raw, v)) {
                std::fprintf(err, "extensa setup: invalid --ctx '%s' (expected positive integer)\n", raw);
                return 2;
            }
            opts.context_window = v;
            saw_value_opt = true;
        } else if (arg == "--config-path") {
            opts.config_path_override = argv[++i];
            if (opts.config_path_override.empty()) {
                std::fprintf(err, "extensa setup: --config-path must not be empty\n");
                return 2;
            }
            saw_value_opt = true;
        } else if (!arg.empty() && arg[0] != '-' && opts.agent.empty()) {
            opts.agent = arg;
        } else {
            std::fprintf(err, "extensa setup: unknown option '%s'\n", arg.c_str());
            print_setup_usage(err);
            return 2;
        }
    }

    if (saw_list) {
        if (mode_set || !opts.agent.empty() || opts.force || saw_value_opt) {
            std::fprintf(err, "extensa setup: --list cannot be combined with agent or mode options\n");
            return 2;
        }
        std::fprintf(out, "%-13s %-18s %-25s %s\n", "AGENT", "CLIENT", "PROTOCOL", "DEFAULT CONFIG");
        for (const auto& a : list_agents()) {
            std::fprintf(out, "%-13s %-18s %-25s ~/%s\n",
                        a.id.c_str(), a.display_name.c_str(),
                        a.protocol.c_str(), a.default_rel_path.c_str());
        }
        return 0;
    }

    if (opts.agent.empty()) {
        std::fprintf(err, "extensa setup: missing <agent> name (try `extensa setup --list`)\n");
        return 2;
    }

    const SetupResult res = run_agent_setup(opts);
    if (!res.error.empty()) {
        std::fprintf(err, "extensa setup error: %s\n", res.error.c_str());
        return res.usage_error ? 2 : 1;
    }
    if (!res.message.empty()) {
        std::fprintf(out, "%s\n", res.message.c_str());
    }
    if (!res.preview.empty() && opts.mode == Mode::DryRun) {
        std::fprintf(out, "\n%s", res.preview.c_str());
    }
    return res.ok ? 0 : 1;
}

int run_setup_cli(int argc, char** argv) {
    return detail::run_setup_cli_with_streams(argc, argv, stdout, stderr);
}

}  // namespace extensa::setup
