// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Targets: pi, omp, claude-code, codex, opencode, aider (Linux & Windows MSVC).
// Supports: --list, --dry-run (default), --apply (atomic 0600 write), --check, --uninstall.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::setup {

enum class Mode : uint8_t {
    DryRun,
    Apply,
    Check,
    Uninstall,
};

struct AgentSpec {
    std::string id;
    std::string display_name;
    std::string protocol;
    std::string default_rel_path;  // relative to $HOME / %USERPROFILE%
};

struct SetupOptions {
    std::string agent;
    std::string base_url{"http://127.0.0.1:8087"};
    std::string model_id{"qwen4-35b-a3b"};
    std::string provider_id{"extensa"};
    std::string api_key{"local-extensa"};
    uint32_t context_window{16384};
    uint32_t max_tokens{16384};
    std::string config_path_override;  // optional explicit target file (used in tests/custom setups)
    Mode mode{Mode::DryRun};
    bool force{false};                 // allow overwriting/removing conflicting non-Extensa entries
    bool api_key_explicit{false};      // true when caller explicitly passed --api-key
};

struct SetupResult {
    bool ok{false};
    bool configured{false};  // for --check: true if expected entry is present
    bool usage_error{false}; // true when options/arguments are invalid (CLI exits 2)
    std::string target_path;
    std::string preview;     // redacted preview or status summary
    std::string message;
    std::string error;
};

std::vector<AgentSpec> list_agents();
bool find_agent(std::string_view id, AgentSpec& out);
std::string resolve_default_config_path(const AgentSpec& spec, std::string& err);

SetupResult run_agent_setup(const SetupOptions& opts);
int run_setup_cli(int argc, char** argv);

}  // namespace extensa::setup
