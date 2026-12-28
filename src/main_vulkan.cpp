// Command line for the CUDA-free Vulkan build (configure.py --vulkan). It covers
// text generation and serving, with images.
#include "extensa/core/memory.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vk_engine.hpp"
#include "extensa/models/qwen4_moe/vk_model.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#include "core/cache_paths.hpp"

#ifdef _WIN32
#include <shellapi.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace extensa {
// The server logs free memory. The CUDA build defines this in memory.cu.
HostMemInfo query_host_mem_info() {
    HostMemInfo info{};
    compat::query_host_mem_bytes(info.total_bytes, info.available_bytes, info.swap_free_bytes);
    return info;
}
}  // namespace extensa

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Model = extensa::models::qwen4_moe::VkModel;
using Engine = extensa::models::qwen4_moe::VkEngine;
using Gpu = extensa::ops::VkIgpuNvfp4;
using Clock = std::chrono::steady_clock;
namespace vision = extensa::models::qwen4_moe;

constexpr uint32_t kDefaultContext = 32768, kMaxContext = extensa::models::qwen4_moe::VkLayers::kMaxContext;

struct Options {
    std::string command, model_dir, prompt, ids_file, out_path, effort{"low"};
    std::vector<std::string> images;
    uint32_t max_tokens{128}, expert_slots{0}, ctx{kDefaultContext}, prefill_stride{0};
    uint64_t rows_from{0};
    float ram_cache{-1};  // GiB, negative: automatic
    bool raw{false}, temperature_set{false};
    std::string model_name{"qwen4-35b-a3b"}, cors_origin, expert_profile, drafter, lora, prefix_dir, prefix_mib;
    extensa::DiskPrefixCacheOptions prefix;
    float lora_scale{1};
    uint32_t port{8087}, idle_sleep{0};
    extensa::SamplingParams sampling;
};

void print_usage() {
    std::printf(
        "Extensa (Vulkan build, no CUDA): Qwen4-35B-A3B-NVFP4 on a discrete GPU\n"
        "Usage:\n"
        "  extensa generate    <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH)\n"
        "                      [--image PATH]... [--max-tokens N] [--ctx N] [--effort LEVEL] [--raw]\n"
        "                      [--expert-slots N] [--ram-cache GIB] [--expert-profile PATH] [--dflash DIR]\n"
        "                      [--lora DIR] [--lora-scale F] [--temp F] [--top-p F] [--top-k N]\n"
        "                      [--rep-penalty F] [--seed N]\n"
        "  extensa dump-logits <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32\n"
        "                      [--ctx N] [--expert-slots N] [--ram-cache GIB] [--lora DIR] [--lora-scale F]\n"
        "                      [--rows-from R] [--prefill-stride N]\n"
        "  extensa serve       <model_dir> [--port N] [--model-name ID] [--cors-origin ORIGIN] [--idle-sleep SEC]\n"
        "                      [--ctx N] [--effort LEVEL] [--expert-slots N] [--temp F] [--top-p F] [--top-k N]\n"
        "                      [--expert-profile PATH] [--ram-cache GIB] [--dflash DIR]\n"
        "                      [--lora DIR] [--lora-scale F] [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N]\n"
        "  extensa tokenize    <model_dir> (--prompt TEXT | --prompt-file PATH) [--effort LEVEL] [--raw]\n"
        "  extensa check       [--ctx N]\n"
        "  extensa --help\n"
        "\n"
        "  --ctx N: tokens shared by prompt and answer, default %u, at most %u. A larger value\n"
        "  leaves less VRAM for experts.\n"
        "  --max-tokens defaults to 128 and --temp to 0 (greedy).\n"
        "  serve keeps the model loaded behind an OpenAI, Anthropic, and Gemini compatible API on\n"
        "  http://127.0.0.1:8087, for this computer only. --temp defaults to 0.7 there. With\n"
        "  --idle-sleep N it frees the VRAM after N seconds without a request.\n"
        "  --effort LEVEL: off, minimal, low (default), medium, high, xhigh, or a number in [0, 1].\n"
        "  --raw sends the prompt without the chat template.\n"
        "  --image PATH: a PNG, JPEG, BMP or PNM picture shown before the prompt. serve takes them in requests.\n"
        "  check says whether the graphics card can run the model, which it does not need. It prints\n"
        "  card=, vram_mib= and slots= (experts that serve would keep in VRAM, with DFlash2), or fails.\n"
        "  --expert-slots N: experts kept in VRAM, 1.69 MiB each (default: sized from the GPU memory).\n"
        "  --ram-cache GIB: RAM for experts that do not fit in VRAM, 0 for none. By default serve\n"
        "  and dump-logits use what is available at start, less 4 GiB. It stops earlier if the system\n"
        "  cannot reserve 2 GiB more for other programs.\n"
        "  --dflash DIR: the Qwen4-35B-A3B-Dflash2 drafter, which speeds up the answers without changing\n"
        "  them. Takes 0.25 GiB of VRAM and as much RAM.\n"
        "  --expert-profile PATH: file that keeps the use count of each expert. generate and serve\n"
        "  update it when they end, and serve loads the most used experts while it is idle.\n"
        "  Default: extensa/warm-cache in the user cache directory.\n"
        "  --lora DIR: a PEFT adapter of lm_head alone, added to the model when it loads.\n"
        "  --prefix-cache-dir PATH: keep what serve has read of system prompts and tools there, so that it\n"
        "  does not read them again after a start. The messages of a chat never go there. Off by default.\n"
        "  --prefix-cache-disk-mib N: room for it, default 512. The least recently used go first.\n"
        "  dump-logits writes headerless float32 logit rows (raw prompt, no chat template) for KLD checks.\n"
        "  inspect and doctor need the CUDA build.\n",
        kDefaultContext, kMaxContext);
}

template <class T>
bool parse_number(std::string_view s, T& out, T low, T high) {
    T v{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !(v >= low && v <= high)) return false;
    out = v;
    return true;
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())), std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

bool parse(const std::vector<std::string>& args, Options& o, std::string& err) {
    if (args.size() < 3) {
        err = "expected a command and a model directory";
        return false;
    }
    o.command = args[1];
    o.model_dir = args[2];
    const bool serve = o.command == "serve";
    const bool dump_logits = o.command == "dump-logits";
    if (o.command != "generate" && o.command != "tokenize" && !serve && !dump_logits) {
        err = "command '" + o.command + "' is not available in the Vulkan build";
        return false;
    }
    auto& p = o.sampling;
    for (size_t i = 3; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--raw" && !serve && !dump_logits) {
            o.raw = true;
            continue;
        }
        const auto any = [&](std::initializer_list<const char*> names) {
            return std::ranges::any_of(names, [&](const char* n) { return a == n; });
        };
        const bool known = dump_logits
            ? any({"--prompt", "--prompt-file", "--prompt-ids-file", "--out", "--ctx", "--expert-slots",
                   "--ram-cache", "--lora", "--lora-scale", "--rows-from", "--prefill-stride"})
            : (any({"--effort", "--ctx", "--expert-slots", "--ram-cache", "--expert-profile", "--dflash", "--lora", "--lora-scale", "--temp", "--top-p", "--top-k"}) ||
               (serve ? any({"--port", "--model-name", "--cors-origin", "--idle-sleep", "--prefix-cache-dir", "--prefix-cache-disk-mib"})
                      : any({"--prompt", "--prompt-file", "--prompt-ids-file", "--image", "--max-tokens",
                             "--rep-penalty", "--seed"})));
        if (!known || i + 1 == args.size()) {
            err = known ? a + " needs a value" : "option '" + a + "' is not available for " + o.command + " in the Vulkan build";
            return false;
        }
        const std::string& v = args[++i];
        bool ok = true;
        if (a == "--prompt") o.prompt = v;
        else if (a == "--prompt-file") ok = read_file(v, o.prompt);
        else if (a == "--prompt-ids-file") o.ids_file = v;
        else if (a == "--out") ok = !(o.out_path = v).empty();
        else if (a == "--rows-from") ok = parse_number(v, o.rows_from, uint64_t(0), UINT64_MAX);
        else if (a == "--prefill-stride") ok = parse_number(v, o.prefill_stride, 1u, kMaxContext);
        else if (a == "--image") o.images.push_back(v);
        else if (a == "--effort") ok = !(o.effort = extensa::tokenizer::normalize_reasoning_effort(v)).empty();
        else if (a == "--max-tokens") ok = parse_number(v, o.max_tokens, 1u, kMaxContext);
        else if (a == "--ctx") ok = parse_number(v, o.ctx, 256u, kMaxContext);
        else if (a == "--expert-slots") ok = parse_number(v, o.expert_slots, extensa::models::qwen4_moe::VkLayers::kMinCacheSlots, S::kTotalExperts);
        else if (a == "--ram-cache") ok = parse_number(v, o.ram_cache, 0.0f, 64.0f);
        else if (a == "--expert-profile") ok = !(o.expert_profile = v).empty();
        else if (a == "--dflash") ok = !(o.drafter = v).empty();
        else if (a == "--lora") ok = !(o.lora = v).empty();
        else if (a == "--prefix-cache-dir") ok = !(o.prefix_dir = v).empty();
        else if (a == "--prefix-cache-disk-mib") ok = !(o.prefix_mib = v).empty();
        else if (a == "--lora-scale") ok = parse_number(v, o.lora_scale, -100.0f, 100.0f);
        else if (a == "--temp") ok = o.temperature_set = parse_number(v, p.temperature, 0.0f, 100.0f);
        else if (a == "--port") ok = parse_number(v, o.port, 0u, 65535u);
        else if (a == "--model-name") ok = !(o.model_name = v).empty();
        else if (a == "--cors-origin") ok = !(o.cors_origin = v).empty();
        else if (a == "--idle-sleep") ok = parse_number(v, o.idle_sleep, 0u, UINT32_MAX);
        else if (a == "--top-p") ok = parse_number(v, p.top_p, 0.0f, 1.0f);
        else if (a == "--top-k") ok = parse_number(v, p.top_k, 0, int32_t(S::kVocabSize));
        else if (a == "--rep-penalty") ok = parse_number(v, p.repetition_penalty, 0.01f, 100.0f);
        else if (a == "--seed") ok = parse_number(v, p.seed, uint64_t(0), UINT64_MAX);
        if (!ok) {
            err = "invalid value for " + a + ": " + v;
            return false;
        }
    }
    o.ctx = (o.ctx + 3) / 4 * 4;
    if (serve) {
        if (o.prefix_mib.empty() && !o.prefix_dir.empty() && !std::getenv("EXTENSA_PREFIX_CACHE_DISK_MIB")) o.prefix_mib = "512";
        if (!extensa::resolve_prefix_cache_options(o.prefix_dir, o.prefix_mib, o.prefix, err)) return false;
        o.prefix.min_persist_tokens = 64;  // even a short one costs a second or more
        return true;
    }
    if (dump_logits && o.out_path.empty()) {
        err = "dump-logits requires --out FILE.f32";
        return false;
    }
    if (o.prompt.empty() == o.ids_file.empty() || (o.command == "tokenize" && !o.ids_file.empty())) {
        err = "exactly one prompt is required";
        return false;
    }
    if (!o.images.empty() && (o.raw || !o.ids_file.empty())) {
        err = "--image needs --prompt or --prompt-file, without --raw";
        return false;
    }
    return true;
}

bool encode(const Options& o, const extensa::tokenizer::TiktokenTokenizer& tok, std::vector<int32_t>& ids, std::string& err) {
    if (!o.ids_file.empty()) {
        std::string text;
        if (!read_file(o.ids_file, text)) {
            err = "cannot open " + o.ids_file;
            return false;
        }
        for (size_t i = 0; (i = text.find_first_not_of(" \t\r\n,", i)) != std::string::npos;) {
            const size_t end = std::min(text.find_first_of(" \t\r\n,", i), text.size());
            int32_t id = 0;
            if (!parse_number(std::string_view(text).substr(i, end - i), id, 0, int32_t(S::kVocabSize) - 1)) {
                err = "invalid token ID in " + o.ids_file;
                return false;
            }
            ids.push_back(id);
            i = end;
        }
    } else if (o.raw || o.command == "dump-logits") {
        ids = tok.encode(o.prompt, true);
    } else {
        extensa::tokenizer::ChatMessage message;
        message.role = "user";
        message.content = o.prompt;
        if (!o.images.empty()) {
            using Part = extensa::tokenizer::ContentPart;
            message.parts.assign(o.images.size(), {Part::Kind::Image, {}});
            message.parts.push_back({Part::Kind::Text, o.prompt});
        }
        extensa::tokenizer::ChatOptions chat;
        chat.reasoning_effort = o.effort;
        ids = tok.encode_chat({message}, chat);
    }
    if (ids.empty()) err = "the prompt is empty";
    return !ids.empty();
}

// Tokens may end in the middle of a UTF-8 character. Hold such a tail back.
class Utf8Printer {
public:
    void write(const std::string& piece) {
        pending_ += piece;
        size_t keep = 0;
        for (size_t back = 1; back <= std::min<size_t>(3, pending_.size()); ++back) {
            const auto c = static_cast<unsigned char>(pending_[pending_.size() - back]);
            if ((c & 0xC0) == 0x80) continue;
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (need > back) keep = back;
            break;
        }
        flush(pending_.size() - keep);
    }
    void finish() { flush(pending_.size()); }

private:
    void flush(size_t n) {
        std::fwrite(pending_.data(), 1, n, stdout);
        std::fflush(stdout);
        pending_.erase(0, n);
    }
    std::string pending_;
};

double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

double hit_rate(const extensa::models::qwen4_moe::VkLayers::CacheStats& a,
                const extensa::models::qwen4_moe::VkLayers::CacheStats& b) {
    const uint64_t lookups = b.lookups - a.lookups;
    return lookups ? 100.0 * (1.0 - double(b.misses - a.misses) / double(lookups)) : 0.0;
}

// Where past expert uses are kept, empty when there is no such place.
std::filesystem::path profile_path(const Options& o, extensa::WarmAccess access) {
    if (!o.expert_profile.empty()) return reinterpret_cast<const char8_t*>(o.expert_profile.c_str());
    return extensa::warm_cache_path(o.model_dir, {}, access);
}

void load_profile(const Options& o, Model& model) {
    std::string err;
    if (!model.load_expert_profile(profile_path(o, extensa::WarmAccess::Read), err) && !err.empty())
        std::fprintf(stderr, "[extensa] expert profile ignored: %s\n", err.c_str());
}

void save_profile(const Options& o, const Model& model) {
    std::string err;
    const auto path = profile_path(o, extensa::WarmAccess::Write);
    if (!path.empty() && !model.save_expert_profile(path, err)) std::fprintf(stderr, "[extensa] %s\n", err.c_str());
}

// Everything that occupies the GPU. Members are destroyed engine first.
struct Loaded {
    std::vector<uint8_t> arena = std::vector<uint8_t>(S::kExpertSlotBytes);  // required by the shared device setup
    Gpu gpu;
    Engine engine;
    extensa::server::ServeEngine facade;
};

// Starts the graphics card as serve does, for a PC that does not have the model yet.
int check(const std::vector<std::string>& args) {
    uint32_t ctx = kDefaultContext;
    if (args.size() != 2 && !(args.size() == 4 && args[2] == "--ctx" && parse_number(args[3], ctx, 256u, kMaxContext))) {
        std::fprintf(stderr, "error: expected extensa check [--ctx N]\n");
        return 2;
    }
    std::vector<uint8_t> arena(S::kExpertSlotBytes);
    std::string info;
    Gpu gpu;
    if (!gpu.init(arena.data(), arena.size(), info, Gpu::Device::Discrete)) {
        std::fprintf(stderr, "Vulkan error: %s\n", info.c_str());
        return 1;
    }
    std::printf("card=%s\nvram_mib=%llu\nslots=%u\n", info.substr(0, info.find(" (")).c_str(), static_cast<unsigned long long>(Model::card_bytes(gpu) >> 20),
                Model::default_expert_slots(gpu, Engine::memory(ctx, "drafter")));
    return 0;
}

// Changes with every build of the engine, whose kernels give the state its exact values.
uint64_t build_fingerprint() {
    std::filesystem::path self;
#ifdef _WIN32
    std::wstring name(32768, L'\0');
    name.resize(::GetModuleFileNameW(nullptr, name.data(), DWORD(name.size())));
    self = name;
#else
    self = "/proc/self/exe";
#endif
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(self, ec);
    const auto time = std::filesystem::last_write_time(std::filesystem::canonical(self, ec), ec);
    return size * 0x9E3779B97F4A7C15ull ^ uint64_t(time.time_since_epoch().count());
}

int serve(const Options& o, const extensa::tokenizer::TiktokenTokenizer& tok) {
    namespace server = extensa::server;
    std::unique_ptr<Loaded> loaded;
    bool preloading = false, lending = false;
    uint32_t preloaded = 0;
    server::ServerHooks hooks;
    hooks.ensure_awake = [&](std::string& err) -> server::ServeEngine* {
        if (loaded) return &loaded->facade;
        const auto start = Clock::now();
        auto next = std::make_unique<Loaded>();
        std::string info;
        if (!next->gpu.init(next->arena.data(), next->arena.size(), info, Gpu::Device::Discrete)) {
            err = info;
            return nullptr;
        }
        auto memory = Engine::memory(o.ctx, o.drafter);
        memory.lora = o.lora;
        memory.lora_scale = o.lora_scale;
        memory.ram_slots = o.ram_cache < 0 ? Model::default_ram_slots(memory)
                                           : uint32_t(double(o.ram_cache) * (1ull << 30) / S::kExpertSlotBytes);
        const uint32_t slots = o.expert_slots ? o.expert_slots : Model::default_expert_slots(next->gpu, memory);
        // Before the first large reservation, so that the log says how far a start went.
        const std::string card = info.substr(0, info.find(" ("));
        const auto gib = [](uint64_t bytes) { return double(bytes) / (1ull << 30); };
        const uint64_t ram = std::min(memory.ram_slots, S::kTotalExperts - slots) * S::kExpertSlotBytes;
        uint64_t total = 0, available = 0, swap = 0;
        extensa::compat::query_host_mem_bytes(total, available, swap);
        std::fprintf(stderr, "[extensa] %s | loading %u/%u expert slots, up to %.1f GiB RAM (%.1f GiB of RAM free, %.1f GiB left to reserve)\n",
                     card.c_str(), slots, S::kTotalExperts, gib(ram), gib(available), gib(extensa::compat::query_reservable_bytes()));
        if (!next->engine.init(next->gpu, o.model_dir, slots, memory, err)) return nullptr;
        if (o.prefix.enabled()) {
            const uint64_t model = extensa::compute_model_fingerprint("qwen4_moe vulkan", o.model_dir, "", 1, "", vision::VkLayers::dense_bf16());
            std::string why;
            if (!next->engine.keep_on_disk(o.prefix, model, build_fingerprint(), why)) std::fprintf(stderr, "[extensa] prefix cache disabled: %s\n", why.c_str());
        }
        next->facade = server::bind_serve_engine(&next->engine);
        if (next->engine.model().vision().has_vision) {
            next->facade.validate_image_fn = [](const void*, server::RawImagePayload& image, std::string& why) { return Engine::validate_image(image, why); };
            next->facade.prefill_multimodal_raw_fn = [](void* p, const std::vector<int32_t>& prompt, const std::vector<server::RawImagePayload>& images,
                                                        std::vector<int32_t>& expanded, uint32_t& cached, std::string& why, uint32_t sys_hint,
                                                        extensa::CancelCheck cancel, bool* cancelled) {
                return static_cast<Engine*>(p)->prefill_images(prompt, images, expanded, cached, why, sys_hint, cancel, cancelled);
            };
        }
        load_profile(o, next->engine.model());
        preloading = true;
        lending = false;
        preloaded = 0;
        loaded = std::move(next);
        std::fprintf(stderr, "[extensa] %s | ready in %.1fs, %u/%u expert slots, %.1f GiB VRAM, %.1f GiB RAM\n",
                     card.c_str(), seconds(start), slots, S::kTotalExperts, gib(loaded->engine.model().layers().vram_bytes()),
                     gib(loaded->engine.model().layers().ram_bytes()));
        if (loaded->engine.model().layers().ram_bytes() < ram)
            std::fprintf(stderr, "[extensa] less RAM than planned: the system cannot reserve more and still leave 2 GiB for other programs\n");
        return &loaded->facade;
    };
    hooks.sleep_now = [&] {
        if (loaded) {
            std::fprintf(stderr, "[extensa] idle: releasing VRAM\n");
            save_profile(o, loaded->engine.model());
        }
        loaded.reset();
        return true;
    };
    // Fill the expert cache a few dozen milliseconds at a time.
    hooks.idle_step = [&] {
        if (!loaded || !preloading || lending) return false;
        std::string err;
        uint32_t n = 0;
        if (!loaded->engine.model().preload_experts(n, err)) std::fprintf(stderr, "[extensa] preload error: %s\n", err.c_str());
        else if (!n && preloaded) std::fprintf(stderr, "[extensa] %u experts preloaded\n", preloaded);
        preloaded += n;
        return preloading = n > 0;
    };
    // Experts leave VRAM while another program needs it, and come back afterwards.
    hooks.lend_memory = [&](uint64_t bytes) {
        if (!loaded) return bytes;
        uint64_t lent = 0;
        std::string err;
        if (!loaded->engine.model().lend(bytes, lent, err)) std::fprintf(stderr, "[extensa] VRAM not lent: %s\n", err.c_str());
        lending = bytes > 0;
        preloading = true;
        preloaded = 0;
        std::fprintf(stderr, "[extensa] %.1f GiB VRAM lent to another program\n", double(lent) / (1ull << 30));
        return lent;
    };
    hooks.is_awake = [&] { return loaded != nullptr; };
    hooks.peek_engine = [&] { return loaded ? &loaded->facade : nullptr; };

    std::string err;
    if (!hooks.ensure_awake(err)) {
        std::fprintf(stderr, "load error (a lower --expert-slots uses less VRAM): %s\n", err.c_str());
        return 1;
    }
    server::ServerConfig cfg;  // listens on 127.0.0.1 only
    cfg.port = uint16_t(o.port);
    cfg.model_id = o.model_name;
    cfg.default_effort = o.effort;
    cfg.max_ctx = o.ctx;
    cfg.idle_sleep_sec = o.idle_sleep;
    cfg.cors_origin = o.cors_origin;
    if (o.temperature_set) cfg.default_temperature = o.sampling.temperature;
    cfg.default_top_p = o.sampling.top_p;
    cfg.default_top_k = o.sampling.top_k;
    const int code = server::run_openai_server(hooks, tok, cfg, err);
    if (code && !err.empty()) std::fprintf(stderr, "server error: %s\n", err.c_str());
    if (loaded) save_profile(o, loaded->engine.model());
    return code;
}

int dump_logits(const Options& o, const std::vector<int32_t>& ids) {
    std::string err;
    const auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return 1;
    };
    if (o.rows_from >= ids.size()) {
        std::fprintf(stderr, "error: --rows-from %llu leaves no rows (prompt has %zu tokens)\n",
                     static_cast<unsigned long long>(o.rows_from), ids.size());
        return 2;
    }
    if (o.prefill_stride > ids.size() - o.rows_from) {
        std::fprintf(stderr, "error: --prefill-stride leaves no rows after --rows-from\n");
        return 2;
    }
    if (ids.size() > o.ctx) {
        err = std::to_string(ids.size()) + " tokens for a context of " + std::to_string(o.ctx) + ", raise --ctx";
        return fail("prompt too long");
    }

    std::vector<uint8_t> arena(S::kExpertSlotBytes);
    std::string info;
    Gpu gpu;
    if (!gpu.init(arena.data(), arena.size(), info, Gpu::Device::Discrete)) {
        std::fprintf(stderr, "Vulkan error: %s\n", info.c_str());
        return 1;
    }
    Model::Memory memory{o.ctx};
    memory.lora = o.lora;
    memory.lora_scale = o.lora_scale;
    memory.ram_slots = o.ram_cache < 0 ? Model::default_ram_slots(memory)
                                       : uint32_t(double(o.ram_cache) * (1ull << 30) / S::kExpertSlotBytes);
    const uint32_t slots = o.expert_slots ? o.expert_slots : Model::default_expert_slots(gpu, memory);
    auto start = Clock::now();
    Model model;
    if (!model.init(gpu, o.model_dir, slots, err, memory)) return fail("load error (a lower --expert-slots uses less VRAM)");
    std::fprintf(stderr, "[extensa] %s | ready in %.1fs, %u/%u expert slots, %.1f GiB VRAM, %.1f GiB RAM\n",
                 info.substr(0, info.find(" (")).c_str(), seconds(start), slots, S::kTotalExperts,
                 double(model.layers().vram_bytes()) / (1ull << 30), double(model.layers().ram_bytes()) / (1ull << 30));

    std::ofstream ofs(std::filesystem::path(reinterpret_cast<const char8_t*>(o.out_path.c_str())),
                      std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot open --out %s\n", o.out_path.c_str());
        return 1;
    }
    std::vector<float> row(S::kVocabSize);
    start = Clock::now();
    const size_t steps = o.prefill_stride ? (ids.size() - size_t(o.rows_from)) / o.prefill_stride : ids.size();
    size_t written = 0;
    for (size_t i = 0; i < steps; ++i) {
        if (o.prefill_stride) {
            const size_t count = size_t(o.rows_from) + (i + 1) * o.prefill_stride;
            model.reset();
            for (size_t pos = 0; pos < count;) {
                const size_t n = std::min<size_t>(Model::max_window(), count - pos);
                const bool final = (pos + n == count);
                const auto window = std::span<const int32_t>(ids).subspan(pos, n);
                if (!model.forward(window, final ? std::span<float>(row) : std::span<float>{}, err)) {
                    std::fprintf(stderr, "prefill error at length %zu: %s\n", count, err.c_str());
                    return 1;
                }
                pos += n;
            }
        } else {
            const bool emit = (i >= o.rows_from);
            if (!model.forward(std::span<const int32_t>(&ids[i], 1),
                               emit ? std::span<float>(row) : std::span<float>{}, err)) {
                std::fprintf(stderr, "forward error at %zu: %s\n", i, err.c_str());
                return 1;
            }
            if (!emit) continue;
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
        ++written;
    }
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "write error on --out %s\n", o.out_path.c_str());
        return 1;
    }
    if (o.prefill_stride) {
        std::fprintf(stderr, "[extensa] dumped %zu prefill logit rows (%zu floats each, stride=%u, rows_from=%llu) to %s in %.2fs\n",
                     written, row.size(), o.prefill_stride, static_cast<unsigned long long>(o.rows_from),
                     o.out_path.c_str(), seconds(start));
    } else {
        std::fprintf(stderr, "[extensa] dumped %zu logit rows (%zu floats each, rows_from=%llu) to %s in %.2fs\n",
                     written, row.size(), static_cast<unsigned long long>(o.rows_from),
                     o.out_path.c_str(), seconds(start));
    }
    return 0;
}

int run(const std::vector<std::string>& args) {
    if (args.size() >= 2 && (args[1] == "--help" || args[1] == "-h" || args[1] == "help")) {
        print_usage();
        return 0;
    }
    if (args.size() >= 2 && args[1] == "check") return check(args);
    Options o;
    std::string err;
    if (!parse(args, o, err)) {
        std::fprintf(stderr, "error: %s\n\n", err.c_str());
        print_usage();
        return 2;
    }
    const auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return 1;
    };
    extensa::tokenizer::TiktokenTokenizer tok;
    if (!tok.load(o.model_dir, err)) return fail("tokenizer error");
    if (o.command == "serve") return serve(o, tok);
    std::vector<int32_t> ids;
    if (!encode(o, tok, ids, err)) return fail("prompt error");
    if (o.command == "tokenize") {
        for (const int32_t id : ids) std::printf("%d ", id);
        std::printf("\n");
        std::fprintf(stderr, "[extensa] %zu tokens\n", ids.size());
        return 0;
    }
    if (o.command == "dump-logits") return dump_logits(o, ids);
    if (ids.size() >= o.ctx) {
        err = std::to_string(ids.size()) + " tokens for a context of " + std::to_string(o.ctx) + ", raise --ctx";
        return fail("prompt too long");
    }

    std::vector<uint8_t> arena(S::kExpertSlotBytes);  // required by the shared device setup
    std::string info;
    Gpu gpu;
    if (!gpu.init(arena.data(), arena.size(), info, Gpu::Device::Discrete)) {
        std::fprintf(stderr, "Vulkan error: %s\n", info.c_str());
        return 1;
    }
    Model::Memory memory{o.ctx};
    memory.drafter = o.drafter;
    memory.lora = o.lora;
    memory.lora_scale = o.lora_scale;
    if (o.ram_cache >= 0) memory.ram_slots = uint32_t(double(o.ram_cache) * (1ull << 30) / S::kExpertSlotBytes);
    const uint32_t slots = o.expert_slots ? o.expert_slots : Model::default_expert_slots(gpu, memory);
    auto start = Clock::now();
    Model model;
    if (!model.init(gpu, o.model_dir, slots, err, memory)) return fail("load error (a lower --expert-slots uses less VRAM)");
    std::fprintf(stderr, "[extensa] %s | ready in %.1fs, %u/%u expert slots, %.1f GiB VRAM\n", info.substr(0, info.find(" (")).c_str(), seconds(start),
                 slots, S::kTotalExperts, double(model.layers().vram_bytes()) / (1ull << 30));

    std::vector<float> last(S::kVocabSize), pictures;  // embeddings of all image tokens
    std::vector<vision::RopePos3D> places;
    if (!o.images.empty()) {
        start = Clock::now();
        std::vector<vision::ImageGridTHW> grids;
        for (const auto& path : o.images) {
            vision::RgbImage image;
            vision::PreprocessedImage ready;
            std::vector<float> rows;
            std::string bytes;
            if (!read_file(path, bytes)) return err = "cannot open " + path, fail("image error");
            if (!vision::decode_image_bytes(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), image, err) ||
                !vision::preprocess_image(image, model.vision(), ready, err, model.max_image_pixels()) || !model.encode_image(ready, rows, err))
                return fail("image error");
            grids.push_back(ready.grid);
            pictures.insert(pictures.end(), rows.begin(), rows.end());
        }
        int32_t delta = 0;
        if (!vision::expand_image_pads(ids, grids, model.vision(), err) ||
            !vision::compute_mrope_positions(ids, grids, model.vision(), places, delta, err)) return fail("image error");
        std::fprintf(stderr, "[extensa] vision: %zu tokens in %.2fs\n", pictures.size() / S::kHiddenSize, seconds(start));
        if (ids.size() >= o.ctx) return err = std::to_string(ids.size()) + " tokens with the images, raise --ctx", fail("prompt too long");
    }
    start = Clock::now();
    size_t shown = 0;
    for (size_t pos = 0; pos < ids.size();) {
        const size_t n = std::min<size_t>(Model::max_window(), ids.size() - pos);
        const bool final = pos + n == ids.size();
        const auto window = std::span<const int32_t>(ids).subspan(pos, n);
        const size_t rows = o.images.empty() ? 0 : size_t(std::ranges::count(window, model.vision().image_token_id)) * S::kHiddenSize;
        const auto rope = std::span<const vision::RopePos3D>(places).subspan(places.empty() ? 0 : pos, places.empty() ? 0 : n);
        if (!model.forward(window, std::span(last).first(final ? S::kVocabSize : 0), err, rope, std::span<const float>(pictures).subspan(shown, rows)))
            return fail("prefill error");
        shown += rows;
        pos += n;
    }
    auto stats = model.layers().cache_stats();
    double elapsed = seconds(start);
    std::fprintf(stderr, "[extensa] prefill: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%)\n", ids.size(), elapsed,
                 double(ids.size()) / elapsed, hit_rate({}, stats));

    const uint32_t limit = std::min(o.max_tokens, uint32_t(o.ctx - ids.size()));
    std::vector<int32_t> generated;
    Utf8Printer out;
    const char* reason = "token limit";
    start = Clock::now();
    const auto choose = [&](std::span<const float> logits, uint32_t position) {
        std::ranges::copy(logits, last.begin());  // the penalty changes them
        const int32_t next = extensa::models::qwen4_moe::sample_logits(last, generated, o.sampling, position);
        if (next == S::kEosTokenId || next == S::kEotTokenId) {
            reason = "end of answer";
            return false;
        }
        generated.push_back(next);
        out.write(tok.decode_token(next));
        return generated.size() < limit;
    };
    std::vector<int32_t> step;
    for (bool more = choose(std::vector<float>(last), model.position()); more;) {
        const uint32_t left = limit - uint32_t(generated.size());
        const bool ok = model.speculate(generated.back(), left, o.sampling, [&](std::span<const float> logits, uint32_t position) {
            more = choose(logits, position);
            step.push_back(generated.back());
            return more;
        }, step, err);
        if (!ok) {
            out.finish();
            return fail("\ndecode error");
        }
    }
    out.finish();
    std::printf("\n");
    std::fflush(stdout);
    elapsed = seconds(start);
    std::fprintf(stderr, "[extensa] decode: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%), stopped at %s\n",
                 generated.size(), elapsed, double(generated.size()) / std::max(elapsed, 1e-6),
                 hit_rate(stats, model.layers().cache_stats()), reason);
    if (const auto& s = model.speculation_stats(); model.has_drafter() && s.steps)
        std::fprintf(stderr, "[extensa] speculation: %.2f tokens per step\n", double(s.tokens) / double(s.steps));
    save_profile(o, model);  // for serve. One answer ends before a preload would pay off.
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv, argv + argc);
#ifdef _WIN32
    (void) extensa::compat::disable_windows_power_throttling();
    // argv uses the ANSI code page, which loses characters. Rebuild it in UTF-8.
    int count = 0;
    if (wchar_t** wide = ::CommandLineToArgvW(::GetCommandLineW(), &count)) {
        args.clear();
        for (int i = 0; i < count; ++i) {
            const int n = ::WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(size_t(std::max(n, 1)), '\0');
            ::WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, s.data(), n, nullptr, nullptr);
            s.pop_back();
            args.push_back(std::move(s));
        }
        ::LocalFree(wide);
    }
    const UINT code_page = ::GetConsoleOutputCP();
    ::SetConsoleOutputCP(CP_UTF8);
    const int code = run(args);
    if (code_page) ::SetConsoleOutputCP(code_page);
    return code;
#else
    return run(args);
#endif
}
