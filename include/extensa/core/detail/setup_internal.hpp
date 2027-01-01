#pragma once

#include "extensa/core/agent_setup.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::setup::detail {

namespace fs = std::filesystem;

bool read_file_text(const fs::path& path, std::string& out, bool& existed, std::string& err);
bool write_file_atomic(const fs::path& path, const std::string& content, std::string& err);
std::string ensure_v1_url(std::string url);
std::string strip_v1_url(std::string url);
std::string json_escape(std::string_view s);
std::string redact_key_for_preview(const std::string& key);
std::string_view trim_ascii_ws(std::string_view s);
std::vector<std::string> split_lines(const std::string& text);
bool parse_toml_string_value(std::string_view raw, std::string& out);

SetupResult run_aider_yaml_setup(const SetupOptions& opts, const fs::path& target);
SetupResult run_codex_setup(const SetupOptions& opts, const fs::path& target);
SetupResult run_omp_yaml_setup(const SetupOptions& opts, const fs::path& target);
SetupResult run_json_agent_setup(const SetupOptions& opts, const fs::path& target);

int run_setup_cli_with_streams(int argc, const char* const* argv, FILE* out, FILE* err);

}  // namespace extensa::setup::detail
