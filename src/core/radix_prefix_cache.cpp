#include "extensa/core/radix_prefix_cache.hpp"
#include "cache_paths.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#else
#include "extensa/core/win_compat.hpp"
#include <process.h>
#endif

namespace extensa {

int32_t RadixPrefixCache::common_prefix(const std::vector<int32_t>& ids) const {
    if (!root_ || (!root_->ckpt && root_->children.empty())) return -1;
    const Node* node = root_.get();
    size_t i = 0;
    while (i < ids.size()) {
        const auto child = std::find_if(node->children.begin(), node->children.end(),
                                        [&](const auto& n) { return n->edge.front() == ids[i]; });
        if (child == node->children.end()) break;
        node = child->get();
        for (auto id : node->edge) {
            if (i == ids.size() || ids[i] != id) return static_cast<int32_t>(i);
            ++i;
        }
    }
    return static_cast<int32_t>(i);
}

// Count the union of immutable page buffers, including those held by a pending
// insertion. A system boundary can itself be the previous turn's prompt.
static uint64_t retained_bytes(const PrefixCheckpoint& pending, const PrefixCheckpoint* first = nullptr,
                               const PrefixCheckpoint* second = nullptr) {
    std::unordered_set<const void*> pages;
    uint64_t bytes = 0;
    auto charge = [&](const PrefixCheckpoint& entry) {
        bytes += entry.metadata_bytes();
        for (const auto& pg : entry.kv_page_data)
            if (pg && pages.insert(pg.get()).second) bytes += pg->size();
    };
    charge(pending);
    if (first && first != &pending) charge(*first);
    if (second && second != first && second != &pending) charge(*second);
    return bytes;
}

void RadixPrefixCache::protect(Role role, const PrefixCheckpoint* cp, uint64_t protect_cap) {
    if (role == Role::Optional || !cp) return;
    const size_t slot = static_cast<size_t>(role);
    if (retained_bytes(*cp, pins_[1 - slot]) <= protect_cap) {
        pins_[slot] = cp;
    } else {
        std::fprintf(stderr, "[extensa] prefix-cache: cannot protect %s at %zu tokens within %.0f MiB\n",
                     role == Role::System ? "system" : "prompt", cp->tokens.size(),
                     static_cast<double>(protect_cap) / (1024.0 * 1024.0));
    }
}

bool RadixPrefixCache::reserve(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                               uint32_t max_ckpts, uint64_t cap, const EvictCallback& on_evict) {
    if (!max_ckpts || unallocated > cap) return false;
    auto keep = pins_;
    const uint64_t protect_cap = protect_cap_for(cap);
    if (role != Role::Optional) {
        const size_t slot = static_cast<size_t>(role);
        if (unallocated <= protect_cap &&
            retained_bytes(pending, keep[1 - slot]) <= protect_cap - unallocated)
            keep[slot] = nullptr;  // supersede only when the replacement fits the floor
    }
    const uint32_t retained = (keep[0] != nullptr) + (keep[1] && keep[1] != keep[0]);
    if (retained >= max_ckpts || retained_bytes(pending, keep[0], keep[1]) > cap - unallocated)
        return false;
    const uint64_t needed = retained_bytes(pending);
    pins_ = keep;
    return trim(max_ckpts - 1, cap - unallocated - needed, {keep[0], keep[1]}, on_evict, &pending);
}

namespace {

constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ull;
constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4Full;
constexpr uint64_t kPrime3 = 0x165667B19E3779F9ull;
constexpr uint64_t kPrime4 = 0x85EBCA77C2B2AE63ull;
constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ull;

inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t round64(uint64_t acc, uint64_t input) {
    acc += input * kPrime2;
    acc = rotl64(acc, 31);
    acc *= kPrime1;
    return acc;
}

inline uint64_t merge_round64(uint64_t acc, uint64_t val) {
    val = round64(0, val);
    acc ^= val;
    acc = acc * kPrime1 + kPrime4;
    return acc;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

constexpr char kDiskMagic[8] = {'E', 'X', 'P', 'C', '0', '0', '0', '1'};
// Format v3: content-addressed deduplicated 1,024-token KV pages under pages/<hash16>-<bytes>.kvpg.
// Stale v1/v2 monolithic .ecpk files are automatically purged on open().
constexpr uint32_t kDiskFormatVersion = 3u;

struct DiskCheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t model_fingerprint;
    uint32_t kv_mode;
    uint32_t kv_pages;
    uint64_t kv_page_bytes;
    uint64_t state_bytes;
    uint64_t dflash_ring_bytes;
    uint32_t token_count;
    int32_t pos;
    int32_t prev_tok1;
    int32_t prev_tok2;
    uint64_t token_prefix_hash;
    uint64_t payload_checksum;
    uint32_t external_kv_pages;
    uint32_t inline_kv_pages;
    uint64_t reserved[3];
    uint64_t header_checksum;
};
static_assert(sizeof(DiskCheckpointHeader) == 128);
static_assert(offsetof(DiskCheckpointHeader, header_checksum) == 120);

uint64_t compute_header_checksum(const DiskCheckpointHeader& h) {
    FastHash64 fh(0x517CC1B727220A95ull);
    fh.update(&h, offsetof(DiskCheckpointHeader, header_checksum));
    return fh.finish();
}

bool compute_expected_manifest_size(const DiskCheckpointHeader& h, uint64_t& out_size) {
    uint64_t tok_bytes = 0;
    uint64_t hash_table_bytes = 0;
    uint64_t inline_kv_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(h.token_count), sizeof(int32_t), tok_bytes)) return false;
    if (!checked_mul_u64(static_cast<uint64_t>(h.external_kv_pages), sizeof(uint64_t), hash_table_bytes)) return false;
    if (!checked_mul_u64(static_cast<uint64_t>(h.inline_kv_pages), h.kv_page_bytes, inline_kv_bytes)) return false;
    uint64_t total = sizeof(DiskCheckpointHeader);
    if (!checked_add_u64(total, tok_bytes, total)) return false;
    if (!checked_add_u64(total, h.state_bytes, total)) return false;
    if (!checked_add_u64(total, h.dflash_ring_bytes, total)) return false;
    if (!checked_add_u64(total, hash_table_bytes, total)) return false;
    if (!checked_add_u64(total, inline_kv_bytes, total)) return false;
    out_size = total;
    return true;
}

bool compute_logical_checkpoint_bytes(const DiskCheckpointHeader& h, uint64_t manifest_size, uint64_t& out_logical) {
    uint64_t ext_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(h.external_kv_pages), h.kv_page_bytes, ext_bytes)) return false;
    return checked_add_u64(manifest_size, ext_bytes, out_logical);
}

bool is_legacy_version_header(const DiskCheckpointHeader& h) {
    return std::memcmp(h.magic, kDiskMagic, sizeof(kDiskMagic)) == 0 &&
           h.version > 0u && h.version < kDiskFormatVersion &&
           h.header_bytes == sizeof(DiskCheckpointHeader);
}

bool validate_header_structure(const DiskCheckpointHeader& h, uint64_t file_size, std::string& why) {
    if (std::memcmp(h.magic, kDiskMagic, sizeof(kDiskMagic)) != 0) {
        why = "bad magic";
        return false;
    }
    if (h.version != kDiskFormatVersion || h.header_bytes != sizeof(DiskCheckpointHeader)) {
        why = "unsupported header version/size";
        return false;
    }
    if (h.header_checksum != compute_header_checksum(h)) {
        why = "header checksum mismatch";
        return false;
    }
    if (h.token_count == 0 || h.pos <= 0 || static_cast<uint32_t>(h.pos) != h.token_count) {
        why = "invalid token count or position";
        return false;
    }
    if (static_cast<uint64_t>(h.external_kv_pages) + static_cast<uint64_t>(h.inline_kv_pages) !=
        static_cast<uint64_t>(h.kv_pages)) {
        why = "external + inline kv_pages mismatch";
        return false;
    }
    if (h.kv_pages > 0 && h.kv_page_bytes == 0) {
        why = "invalid kv_page_bytes";
        return false;
    }
    uint64_t expected_size = 0;
    if (!compute_expected_manifest_size(h, expected_size)) {
        why = "file size overflow";
        return false;
    }
    if (file_size != expected_size) {
        why = "truncated or mismatched file size";
        return false;
    }
    return true;
}

bool header_matches_context(const DiskCheckpointHeader& h, const DiskPrefixCacheContext& ctx, std::string& why) {
    if (h.model_fingerprint != ctx.model_fingerprint) {
        why = "model fingerprint mismatch";
        return false;
    }
    if (h.kv_mode != ctx.kv_mode) {
        why = "kv_mode mismatch";
        return false;
    }
    if (ctx.state_bytes > 0 && h.state_bytes != ctx.state_bytes) {
        why = "state_bytes mismatch";
        return false;
    }
    if (ctx.kv_page_bytes > 0 && h.kv_pages > 0 && h.kv_page_bytes != ctx.kv_page_bytes) {
        why = "kv_page_bytes mismatch";
        return false;
    }
    if (ctx.check_dflash_bytes && h.dflash_ring_bytes != ctx.dflash_ring_bytes) {
        why = "dflash_ring_bytes mismatch";
        return false;
    }
    return true;
}

void hash_dir_files(FastHash64& fh, const std::string& tag, const std::string& dir, bool include_adapter_cfg) {
    namespace fs = std::filesystem;
    fh.update(tag.data(), tag.size());
    if (dir.empty()) {
        const uint8_t empty_marker = 0;
        fh.update_pod(empty_marker);
        return;
    }
    const uint8_t present_marker = 1;
    fh.update_pod(present_marker);

    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_directory(dir, ec)) {
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string name = ent.path().filename().string();
            const bool is_st = (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0);
            const bool is_cfg = (name == "config.json") || (include_adapter_cfg && name == "adapter_config.json");
            if (is_st || is_cfg) {
                files.push_back(ent.path());
            }
        }
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });

    if (files.empty()) {
        fh.update(dir.data(), dir.size());
        return;
    }

    const uint64_t n = files.size();
    fh.update_pod(n);
    for (const auto& p : files) {
        const std::string name = p.filename().string();
        const uint64_t name_len = name.size();
        fh.update_pod(name_len);
        fh.update(name.data(), name.size());
#ifndef _WIN32
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0) {
            fh.update_pod(static_cast<uint64_t>(st.st_size));
            fh.update_pod(static_cast<int64_t>(st.st_mtim.tv_sec));
            fh.update_pod(static_cast<int64_t>(st.st_mtim.tv_nsec));
        }
#else
        std::error_code fec;
        const uint64_t fsz = fs::file_size(p, fec);
        const auto mtime = fs::last_write_time(p, fec).time_since_epoch().count();
        fh.update_pod(fsz);
        fh.update_pod(static_cast<int64_t>(mtime));
#endif
    }
}

#ifndef _WIN32

std::string errno_str() { return std::strerror(errno); }

bool pread_full(int fd, void* dst, uint64_t n, uint64_t off, bool* out_eof = nullptr) {
    if (out_eof) *out_eof = false;
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, out + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
            if (out_eof) *out_eof = true;
            errno = EIO;
            return false;
        }
        if (r < 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* src, uint64_t n, uint64_t off) {
    const auto* in = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pwrite(fd, in + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
            errno = EIO;
            return false;
        }
        if (r < 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

void touch_file_mtime(const std::string& path) {
    struct timespec ts[2];
    ts[0].tv_sec = 0;
    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = 0;
    ts[1].tv_nsec = UTIME_NOW;
    (void) ::utimensat(AT_FDCWD, path.c_str(), ts, 0);
}

enum class FileStatResult : uint8_t {
    Ok = 0,
    Missing,
    NotRegular,
    TransientError,
};

FileStatResult stat_regular_file(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) return FileStatResult::Missing;
        return FileStatResult::TransientError;
    }
    if (!S_ISREG(st.st_mode)) return FileStatResult::NotRegular;
    out_size = static_cast<uint64_t>(st.st_size);
    out_mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000ll + static_cast<int64_t>(st.st_mtim.tv_nsec);
    return FileStatResult::Ok;
}

bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    return stat_regular_file(path, out_size, out_mtime_ns) == FileStatResult::Ok;
}

bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes) {
    struct statvfs vfs{};
    if (::statvfs(dir.c_str(), &vfs) != 0) return false;
    out_avail_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    return true;
}

void remove_stale_tmp_files_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        const size_t pos = name.find(".tmp.");
        if (pos == std::string::npos) continue;
        const size_t pid_start = pos + 5;
        size_t pid_end = pid_start;
        while (pid_end < name.size() && name[pid_end] >= '0' && name[pid_end] <= '9') ++pid_end;
        if (pid_end == pid_start) continue;
        const std::string pid_str = name.substr(pid_start, pid_end - pid_start);
        errno = 0;
        const long pid = std::strtol(pid_str.c_str(), nullptr, 10);
        if (errno == ERANGE || pid > static_cast<long>(std::numeric_limits<pid_t>::max())) continue;
        if (pid <= 0 || (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
    }
}

void fsync_directory(const std::string& dir) {
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }
}

uint64_t current_pid() { return static_cast<uint64_t>(::getpid()); }

#else  // _WIN32

void touch_file_mtime(const std::string& path) {
    std::error_code ec;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

enum class FileStatResult : uint8_t {
    Ok = 0,
    Missing,
    NotRegular,
    TransientError,
};

FileStatResult stat_regular_file(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    std::error_code ec;
    const auto st = std::filesystem::status(path, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) {
            return FileStatResult::Missing;
        }
        return FileStatResult::TransientError;
    }
    if (st.type() == std::filesystem::file_type::not_found) return FileStatResult::Missing;
    if (!std::filesystem::is_regular_file(st)) return FileStatResult::NotRegular;
    out_size = std::filesystem::file_size(path, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return FileStatResult::Missing;
        return FileStatResult::TransientError;
    }
    out_mtime_ns = static_cast<int64_t>(std::filesystem::last_write_time(path, ec).time_since_epoch().count());
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return FileStatResult::Missing;
        return FileStatResult::TransientError;
    }
    return FileStatResult::Ok;
}

bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    return stat_regular_file(path, out_size, out_mtime_ns) == FileStatResult::Ok;
}

bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec) return false;
    out_avail_bytes = static_cast<uint64_t>(sp.available);
    return true;
}

void remove_stale_tmp_files_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
    }
}

void fsync_directory(const std::string&) {}

uint64_t current_pid() { return static_cast<uint64_t>(::_getpid()); }

#endif  // _WIN32

bool parse_strict_u64(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        val = val * 10ull + d;
    }
    out = val;
    return true;
}

bool parse_kvpg_filename(const std::string& name, uint64_t& out_hash, uint64_t& out_bytes) {
    // Expected: <16-hex-lowercase>-<bytes>.kvpg
    if (name.size() < 23u) return false;  // 16 + 1 + 1 + 5
    if (name.compare(name.size() - 5u, 5u, ".kvpg") != 0) return false;
    if (name[16] != '-') return false;
    uint64_t h = 0;
    for (size_t i = 0; i < 16u; ++i) {
        const char c = name[i];
        uint64_t nibble = 0;
        if (c >= '0' && c <= '9') nibble = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nibble = static_cast<uint64_t>(c - 'a' + 10);
        else return false;
        h = (h << 4) | nibble;
    }
    const std::string bytes_str = name.substr(17u, name.size() - 22u);
    uint64_t b = 0;
    if (!parse_strict_u64(bytes_str, b) || b == 0u) return false;
    out_hash = h;
    out_bytes = b;
    return true;
}

std::string format_kvpg_path(const std::string& pdir, uint64_t hash, uint64_t bytes) {
    char name[96];
    std::snprintf(name, sizeof(name), "%016llx-%llu.kvpg",
                  static_cast<unsigned long long>(hash),
                  static_cast<unsigned long long>(bytes));
    return (std::filesystem::path(pdir) / name).string();
}

enum class KvpgReadStatus : uint8_t {
    Ok = 0,
    Missing,
    Corrupt,
    TransientIo,
};

KvpgReadStatus read_and_verify_kvpg_file(const std::string& page_path,
                                         uint8_t* dst,
                                         uint64_t expected_bytes,
                                         uint64_t expected_hash,
                                         std::string& why) {
    uint64_t fsz = 0;
    int64_t mtime_ns = 0;
    const FileStatResult sr = stat_regular_file(page_path, fsz, mtime_ns);
    if (sr == FileStatResult::Missing) {
        why = "missing kvpg page";
        return KvpgReadStatus::Missing;
    }
    if (sr == FileStatResult::TransientError) {
        why = "cannot stat kvpg page";
        return KvpgReadStatus::TransientIo;
    }
    if (sr == FileStatResult::NotRegular || fsz != expected_bytes) {
        why = "truncated or mismatched kvpg page size";
        return KvpgReadStatus::Corrupt;
    }
#ifndef _WIN32
    const int fd = ::open(page_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int saved_errno = errno;
        why = "cannot open kvpg page: " + errno_str();
        if (saved_errno == ENOENT || saved_errno == ENOTDIR) return KvpgReadStatus::Missing;
        return KvpgReadStatus::TransientIo;
    }
    bool hit_eof = false;
    const bool ok = pread_full(fd, dst, expected_bytes, 0, &hit_eof);
    const int saved_errno = errno;
    ::close(fd);
    if (!ok) {
        if (hit_eof) {
            why = "truncated kvpg page read";
            return KvpgReadStatus::Corrupt;
        }
        errno = saved_errno;
        why = "kvpg page read failed: " + errno_str();
        return KvpgReadStatus::TransientIo;
    }
#else
    std::ifstream ifs(page_path, std::ios::binary);
    if (!ifs.is_open()) {
        uint64_t tmp_sz = 0;
        int64_t tmp_mt = 0;
        if (stat_regular_file(page_path, tmp_sz, tmp_mt) == FileStatResult::Missing) {
            why = "missing kvpg page";
            return KvpgReadStatus::Missing;
        }
        why = "cannot open kvpg page";
        return KvpgReadStatus::TransientIo;
    }
    ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(expected_bytes));
    const bool hit_eof = ifs.eof();
    const bool ok = static_cast<bool>(ifs);
    ifs.close();
    if (!ok) {
        if (hit_eof) {
            why = "truncated kvpg page read";
            return KvpgReadStatus::Corrupt;
        }
        why = "kvpg page read failed";
        return KvpgReadStatus::TransientIo;
    }
#endif
    if (hash_kv_page(dst, expected_bytes) != expected_hash) {
        why = "kvpg page checksum mismatch";
        return KvpgReadStatus::Corrupt;
    }
    return KvpgReadStatus::Ok;
}

bool is_strict_token_prefix(const std::vector<int32_t>& shorter, const std::vector<int32_t>& longer) {
    return !shorter.empty() && shorter.size() < longer.size() &&
           std::equal(shorter.begin(), shorter.end(), longer.begin());
}

}  // namespace

FastHash64::FastHash64(uint64_t seed) {
    v0_ = seed + kPrime1 + kPrime2;
    v1_ = seed + kPrime2;
    v2_ = seed;
    v3_ = seed - kPrime1;
}

void FastHash64::process_block(const uint8_t block[32]) {
    v0_ = round64(v0_, read_u64_le(block + 0));
    v1_ = round64(v1_, read_u64_le(block + 8));
    v2_ = round64(v2_, read_u64_le(block + 16));
    v3_ = round64(v3_, read_u64_le(block + 24));
}

void FastHash64::update(const void* data, size_t len) {
    if (len == 0 || data == nullptr) return;
    const auto* p = static_cast<const uint8_t*>(data);
    total_len_ += len;

    if (tail_len_ > 0) {
        const size_t fill = std::min(len, 32u - tail_len_);
        std::memcpy(tail_ + tail_len_, p, fill);
        tail_len_ += fill;
        p += fill;
        len -= fill;
        if (tail_len_ == 32u) {
            process_block(tail_);
            tail_len_ = 0;
        }
    }

    while (len >= 32u) {
        process_block(p);
        p += 32u;
        len -= 32u;
    }

    if (len > 0) {
        std::memcpy(tail_, p, len);
        tail_len_ = len;
    }
}

uint64_t FastHash64::finish() const {
    uint64_t h = 0;
    if (total_len_ >= 32u) {
        h = rotl64(v0_, 1) + rotl64(v1_, 7) + rotl64(v2_, 12) + rotl64(v3_, 18);
        h = merge_round64(h, v0_);
        h = merge_round64(h, v1_);
        h = merge_round64(h, v2_);
        h = merge_round64(h, v3_);
    } else {
        h = v2_ + kPrime5;
    }
    h += total_len_;

    size_t i = 0;
    while (i + 8u <= tail_len_) {
        const uint64_t k1 = round64(0, read_u64_le(tail_ + i));
        h ^= k1;
        h = rotl64(h, 27) * kPrime1 + kPrime4;
        i += 8u;
    }
    while (i < tail_len_) {
        h ^= static_cast<uint64_t>(tail_[i]) * kPrime5;
        h = rotl64(h, 11) * kPrime1;
        ++i;
    }

    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

uint64_t hash_token_prefix(const int32_t* tokens, size_t count) {
    FastHash64 fh(0xD6E8FEB86659FD93ull);
    const uint64_t n = count;
    fh.update_pod(n);
    if (count > 0 && tokens != nullptr) {
        fh.update(tokens, count * sizeof(int32_t));
    }
    return fh.finish();
}

uint64_t hash_kv_page(const void* data, uint64_t bytes) {
    FastHash64 fh(0x94D049BB133111EBull);
    fh.update_pod(bytes);
    if (bytes > 0 && data != nullptr) {
        fh.update(data, static_cast<size_t>(bytes));
    }
    return fh.finish();
}

std::string default_prefix_cache_dir() {
    const auto root = extensa_cache_root();
    return root.empty() ? std::string() : (root / "extensa" / "prefix-cache").string();
}

bool resolve_prefix_cache_options(const std::string& cli_dir,
                                  const std::string& cli_disk_mib,
                                  DiskPrefixCacheOptions& out,
                                  std::string& err) {
    out = DiskPrefixCacheOptions{};

    const char* env_mib = std::getenv("EXTENSA_PREFIX_CACHE_DISK_MIB");
    const std::string mib_str =
        !cli_disk_mib.empty() ? cli_disk_mib : (env_mib != nullptr ? std::string(env_mib) : std::string());

    uint64_t disk_mib = 0;
    if (!mib_str.empty()) {
        if (!parse_strict_u64(mib_str, disk_mib)) {
            err = "invalid prefix cache disk budget '" + mib_str + "' (expected non-negative integer MiB)";
            return false;
        }
        if (disk_mib > (std::numeric_limits<uint64_t>::max() >> 20)) {
            err = "prefix cache disk budget overflow: " + mib_str + " MiB";
            return false;
        }
    }
    out.disk_budget_bytes = disk_mib << 20;

    const char* env_dir = std::getenv("EXTENSA_PREFIX_CACHE_DIR");
    out.dir = !cli_dir.empty() ? cli_dir : (env_dir != nullptr ? std::string(env_dir) : std::string());

    if (const char* env_mode = std::getenv("EXTENSA_PREFIX_CACHE_WRITE_MODE");
        env_mode != nullptr && env_mode[0] != '\0') {
        const std::string mode_str(env_mode);
        if (mode_str == "lazy") {
            out.write_mode = DiskPrefixCacheWriteMode::Lazy;
        } else if (mode_str == "eager") {
            out.write_mode = DiskPrefixCacheWriteMode::Eager;
        } else {
            err = "invalid EXTENSA_PREFIX_CACHE_WRITE_MODE '" + mode_str + "' (expected 'lazy' or 'eager')";
            return false;
        }
    }

    if (out.disk_budget_bytes > 0 && out.dir.empty()) {
        out.dir = default_prefix_cache_dir();
        if (out.dir.empty()) {
            err = "cannot resolve default prefix cache directory (pass --prefix-cache-dir or set XDG_CACHE_HOME/HOME)";
            return false;
        }
    }
    return true;
}

uint64_t compute_model_fingerprint(const std::string& arch,
                                   const std::string& model_dir,
                                   const std::string& lora_dir,
                                   float lora_scale,
                                   const std::string& dflash_dir,
                                   bool dense_bf16,
                                   uint32_t dense_policy_bits) {
    FastHash64 fh(0xA0761D6478BD642Full);
    fh.update(arch.data(), arch.size());
    hash_dir_files(fh, "model:", model_dir, /*include_adapter_cfg=*/false);
    hash_dir_files(fh, "lora:", lora_dir, /*include_adapter_cfg=*/true);
    if (!lora_dir.empty()) {
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &lora_scale, sizeof(scale_bits));
        fh.update_pod(scale_bits);
    }
    hash_dir_files(fh, "dflash:", dflash_dir, /*include_adapter_cfg=*/false);
    const uint8_t bf16_flag = dense_bf16 ? 1u : 0u;
    fh.update_pod(bf16_flag);
    fh.update("dpol:", 5);
    fh.update_pod(dense_policy_bits);
    return fh.finish();
}

void DiskPrefixCache::track_prompt(const std::vector<int32_t>& tokens) {
    if (!enabled_ || tokens.empty() || tokens.size() < opts_.min_persist_tokens) return;
    committed_prompt_ = tokens;
    if (pending_prompt_ == tokens) pending_prompt_.clear();
}

void DiskPrefixCache::track_pending_prompt(const std::vector<int32_t>& tokens) {
    if (!enabled_ || tokens.empty() || tokens.size() < opts_.min_persist_tokens) return;
    if (committed_prompt_ == tokens) return;
    pending_prompt_ = tokens;
}

void DiskPrefixCache::commit_prompt(const std::vector<int32_t>& tokens) {
    if (!pending_prompt_.empty() && pending_prompt_ == tokens) {
        committed_prompt_ = std::move(pending_prompt_);
        pending_prompt_.clear();
    }
}

void DiskPrefixCache::drop_pending_prompt(const std::vector<int32_t>& tokens) {
    if (!pending_prompt_.empty() && pending_prompt_ == tokens) pending_prompt_.clear();
}

bool DiskPrefixCache::is_protected_prompt(const std::vector<int32_t>& tokens) const {
    return !tokens.empty() && (tokens == committed_prompt_ || tokens == pending_prompt_);
}

uint64_t DiskPrefixCache::retained_floor_bytes(const std::vector<PageKey>& pinned,
                                               const std::string& exclude_path) const {
    uint64_t bytes = 0;
    std::unordered_set<PageKey, PageKeyHash> pages;
    const auto add_page = [&](const PageKey& k) {
        if (pages.insert(k).second) (void) checked_add_u64(bytes, k.bytes, bytes);
    };
    for (const auto& k : pinned) add_page(k);
    for (const auto& e : entries_) {
        if (!e.matches_ctx || e.path == exclude_path || !is_protected_prompt(e.tokens)) continue;
        (void) checked_add_u64(bytes, e.file_size, bytes);
        for (const auto& k : e.page_keys) add_page(k);
    }
    return bytes;
}

void track_disk_prompt(DiskPrefixCache& disk, const std::vector<int32_t>& tokens) {
    disk.track_prompt(tokens);
}

bool flush_disk_prompt(RadixPrefixCache& ram, DiskPrefixCache& disk, std::string& err, bool& saved) {
    saved = false;
    // Newest first: a pending prompt found in RAM is reusable and becomes the committed one.
    const std::vector<int32_t> prompts[2] = {disk.pending_prompt(), disk.committed_prompt()};
    for (const auto& tokens : prompts) {
        if (tokens.empty() || disk.touch_if_present(tokens)) continue;
        const auto* cp = ram.find_exact(tokens);
        if (!cp) continue;
        bool one = false;
        if (!disk.save(*cp, err, &one)) return false;
        if (one) {
            disk.prune_superseded_ancestors(tokens);
            saved = true;
        }
    }
    return true;
}

void DiskPrefixCache::close() {
    committed_prompt_.clear();
    pending_prompt_.clear();
#ifdef _WIN32
    if (lock_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(lock_handle_));
        lock_handle_ = nullptr;
    }
#else
    if (lock_fd_ >= 0) {
        (void) ::flock(lock_fd_, LOCK_UN);
        ::close(lock_fd_);
        lock_fd_ = -1;
    }
#endif
    enabled_ = false;
    opts_ = {};
    ctx_ = {};
    free_space_fn_ = {};
    entries_.clear();
    page_refcounts_.clear();
    manifest_disk_bytes_ = 0;
    page_disk_bytes_ = 0;
    total_disk_bytes_ = 0;
    lru_seq_ = 0;
    tmp_seq_ = 0;
    saves_ = 0;
    hits_ = 0;
    evictions_ = 0;
    corrupt_deleted_ = 0;
    legacy_deleted_ = 0;
    skipped_low_space_ = 0;
    pages_written_ = 0;
    bytes_written_ = 0;
    pages_gc_deleted_ = 0;
}

bool DiskPrefixCache::query_free_space(uint64_t& out_avail_bytes) const {
    if (free_space_fn_) {
        return free_space_fn_(opts_.dir, out_avail_bytes);
    }
    return default_query_free_space(opts_.dir, out_avail_bytes);
}

std::string DiskPrefixCache::pages_dir() const {
    return (std::filesystem::path(opts_.dir) / "pages").string();
}

std::string DiskPrefixCache::make_ckpt_path(uint32_t token_count, uint64_t token_hash) const {
    char name[128];
    std::snprintf(name, sizeof(name), "ckpt-%016llx-kv%u-n%u-%016llx.ecpk",
                  static_cast<unsigned long long>(ctx_.model_fingerprint),
                  ctx_.kv_mode,
                  token_count,
                  static_cast<unsigned long long>(token_hash));
    return (std::filesystem::path(opts_.dir) / name).string();
}

std::string DiskPrefixCache::make_page_path(const PageKey& key) const {
    return format_kvpg_path(pages_dir(), key.hash, key.bytes);
}

void DiskPrefixCache::add_page_ref(const PageKey& key) {
    auto it = page_refcounts_.find(key);
    if (it == page_refcounts_.end()) {
        page_refcounts_.emplace(key, 1u);
        page_disk_bytes_ += key.bytes;
        total_disk_bytes_ = manifest_disk_bytes_ + page_disk_bytes_;
    } else {
        ++it->second;
    }
}

void DiskPrefixCache::release_page_ref(const PageKey& key) {
    auto it = page_refcounts_.find(key);
    if (it == page_refcounts_.end()) return;
    if (it->second > 1u) {
        --it->second;
        return;
    }
    page_refcounts_.erase(it);
    if (page_disk_bytes_ >= key.bytes) {
        page_disk_bytes_ -= key.bytes;
    } else {
        page_disk_bytes_ = 0;
    }
    total_disk_bytes_ = manifest_disk_bytes_ + page_disk_bytes_;
    std::error_code ec;
    if (std::filesystem::remove(make_page_path(key), ec)) {
        ++pages_gc_deleted_;
    }
}

bool DiskPrefixCache::verify_entry_pages_present(const DiskEntry& e) const {
    for (const auto& key : e.page_keys) {
        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        if (!get_file_stat(make_page_path(key), fsz, mtime_ns) || fsz != key.bytes) {
            return false;
        }
    }
    return true;
}

bool DiskPrefixCache::write_page_file_atomic(const PageKey& key, const uint8_t* data, std::string& err) {
    const std::string target_path = make_page_path(key);
    const std::string tmp_path =
        target_path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(++tmp_seq_);

#ifndef _WIN32
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create " + tmp_path + ": " + errno_str();
        return false;
    }
    if (key.bytes > 0 && !pwrite_full(fd, data, key.bytes, 0)) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "kvpg write failed: " + errno_str();
        return false;
    }
    if (::fdatasync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "kvpg fdatasync failed: " + errno_str();
        return false;
    }
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        err = "kvpg close failed: " + errno_str();
        return false;
    }
    if (::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "kvpg rename failed: " + errno_str();
        return false;
    }
#else
    {
        HANDLE h = ::CreateFileA(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr,
                                 CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "cannot create " + tmp_path + ": " + compat::win32_error_string(::GetLastError());
            return false;
        }
        bool ok = true;
        uint64_t written = 0;
        while (written < key.bytes) {
            const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(key.bytes - written, 1ull << 30));
            DWORD got = 0;
            if (!::WriteFile(h, data + written, chunk, &got, nullptr) || got == 0) {
                ok = false;
                break;
            }
            written += got;
        }
        if (ok) (void) ::FlushFileBuffers(h);
        ::CloseHandle(h);
        if (!ok) {
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
            err = "kvpg write failed on " + tmp_path;
            return false;
        }
    }
    std::error_code rec;
    std::filesystem::rename(tmp_path, target_path, rec);
    if (rec) {
        std::error_code rmec;
        std::filesystem::remove(tmp_path, rmec);
        err = "kvpg rename failed: " + rec.message();
        return false;
    }
#endif
    ++pages_written_;
    bytes_written_ += key.bytes;
    return true;
}

void DiskPrefixCache::sync_pages_dir() const {
    fsync_directory(pages_dir());
}

void DiskPrefixCache::remove_entry_at(size_t idx, bool unlink_file) {
    if (idx >= entries_.size()) return;
    if (unlink_file) {
        std::error_code ec;
        std::filesystem::remove(entries_[idx].path, ec);
    }
    if (manifest_disk_bytes_ >= entries_[idx].file_size) {
        manifest_disk_bytes_ -= entries_[idx].file_size;
    } else {
        manifest_disk_bytes_ = 0;
    }
    auto keys = std::move(entries_[idx].page_keys);
    entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(idx));
    for (const auto& key : keys) {
        release_page_ref(key);
    }
    total_disk_bytes_ = manifest_disk_bytes_ + page_disk_bytes_;
}

bool DiskPrefixCache::evict_one_lru(const std::string& exclude_path) {
    size_t victim_idx = entries_.size();
    uint64_t best_seq = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!exclude_path.empty() && entries_[i].path == exclude_path) continue;
        if (entries_[i].matches_ctx && is_protected_prompt(entries_[i].tokens)) continue;
        if (entries_[i].lru_seq < best_seq) {
            best_seq = entries_[i].lru_seq;
            victim_idx = i;
        }
    }
    if (victim_idx >= entries_.size()) return false;
    remove_entry_at(victim_idx, /*unlink_file=*/true);
    ++evictions_;
    return true;
}

bool DiskPrefixCache::open(const DiskPrefixCacheOptions& opts,
                           const DiskPrefixCacheContext& ctx,
                           std::string& err,
                           FreeSpaceFn free_space_fn) {
    close();
    if (!opts.enabled()) return true;

    opts_ = opts;
    ctx_ = ctx;
    free_space_fn_ = std::move(free_space_fn);

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(opts_.dir, ec);
    if (ec) {
        err = "cannot create prefix cache directory '" + opts_.dir + "': " + ec.message();
        return false;
    }
    const std::string pdir = pages_dir();
    fs::create_directories(pdir, ec);
    if (ec) {
        err = "cannot create prefix cache pages directory '" + pdir + "': " + ec.message();
        return false;
    }
#ifndef _WIN32
    {
        struct stat dst{};
        if (::lstat(opts_.dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
            err = "prefix cache directory '" + opts_.dir + "' must be a directory owned by current user";
            return false;
        }
        (void) ::chmod(opts_.dir.c_str(), 0700);
        (void) ::chmod(pdir.c_str(), 0700);
        const std::string lock_path = (fs::path(opts_.dir) / ".extensa-cache.lock").string();
        const int lfd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (lfd < 0) {
            err = "cannot open prefix cache lockfile '" + lock_path + "': " + errno_str();
            return false;
        }
        if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
            const int e = errno;
            ::close(lfd);
            err = "prefix cache directory '" + opts_.dir + "' is already locked by another extensa process (" +
                  std::strerror(e) + ")";
            return false;
        }
        lock_fd_ = lfd;
    }
#else
    {
        const std::string lock_path = (fs::path(opts_.dir) / ".extensa-cache.lock").string();
        HANDLE lh = ::CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0 /* exclusive */, nullptr,
                                  OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (lh == INVALID_HANDLE_VALUE) {
            err = "prefix cache directory '" + opts_.dir + "' is already locked by another extensa process (" +
                  compat::win32_error_string(::GetLastError()) + ")";
            return false;
        }
        lock_handle_ = static_cast<void*>(lh);
    }
#endif

    remove_stale_tmp_files_in_dir(opts_.dir);
    remove_stale_tmp_files_in_dir(pdir);

    for (const auto& ent : fs::directory_iterator(opts_.dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string path = ent.path().string();
        const std::string name = ent.path().filename().string();
        if (name.size() <= 5 || name.compare(name.size() - 5, 5, ".ecpk") != 0) continue;

        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        if (!get_file_stat(path, fsz, mtime_ns)) continue;

        auto delete_corrupt = [&]() {
            std::error_code rec;
            fs::remove(path, rec);
            ++corrupt_deleted_;
        };
        auto delete_legacy = [&]() {
            std::error_code rec;
            fs::remove(path, rec);
            ++legacy_deleted_;
        };

        if (fsz < sizeof(DiskCheckpointHeader)) {
            delete_corrupt();
            continue;
        }

        DiskCheckpointHeader h{};
        bool read_ok = false;
#ifndef _WIN32
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            read_ok = pread_full(fd, &h, sizeof(h), 0);
            if (read_ok) {
                if (is_legacy_version_header(h)) {
                    ::close(fd);
                    delete_legacy();
                    continue;
                }
                std::string why;
                if (!validate_header_structure(h, fsz, why)) {
                    ::close(fd);
                    delete_corrupt();
                    continue;
                }
                uint64_t logical_bytes = 0;
                if (!compute_logical_checkpoint_bytes(h, fsz, logical_bytes)) {
                    ::close(fd);
                    delete_corrupt();
                    continue;
                }

                // Read external page hashes for ALL valid v3 entries (including foreign-ctx ones so their pages aren't GC'd!)
                const uint64_t tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
                const uint64_t hashes_off = sizeof(DiskCheckpointHeader) + tok_bytes + h.state_bytes + h.dflash_ring_bytes;
                std::vector<uint64_t> ext_hashes(h.external_kv_pages);
                if (h.external_kv_pages > 0) {
                    if (!pread_full(fd, ext_hashes.data(), static_cast<uint64_t>(h.external_kv_pages) * sizeof(uint64_t), hashes_off)) {
                        ::close(fd);
                        delete_corrupt();
                        continue;
                    }
                }

                // Verify every referenced .kvpg page file exists with exact size!
                std::vector<PageKey> unique_keys;
                unique_keys.reserve(h.external_kv_pages);
                std::unordered_set<PageKey, PageKeyHash> seen_keys;
                bool pages_intact = true;
                for (uint64_t phash : ext_hashes) {
                    const PageKey key{phash, h.kv_page_bytes};
                    if (!seen_keys.insert(key).second) continue;
                    uint64_t pgsz = 0;
                    int64_t pg_mtime = 0;
                    if (!get_file_stat(make_page_path(key), pgsz, pg_mtime) || pgsz != h.kv_page_bytes) {
                        pages_intact = false;
                        break;
                    }
                    unique_keys.push_back(key);
                }
                if (!pages_intact) {
                    ::close(fd);
                    delete_corrupt();
                    continue;
                }

                DiskEntry de;
                de.path = path;
                de.file_size = fsz;
                de.logical_bytes = logical_bytes;
                de.mtime_ns = mtime_ns;
                de.token_prefix_hash = h.token_prefix_hash;
                de.token_count = h.token_count;
                de.page_keys = std::move(unique_keys);

                std::string ctx_why;
                if (header_matches_context(h, ctx_, ctx_why)) {
                    de.tokens.resize(h.token_count);
                    if (!pread_full(fd, de.tokens.data(), tok_bytes, sizeof(DiskCheckpointHeader)) ||
                        hash_token_prefix(de.tokens.data(), de.tokens.size()) != h.token_prefix_hash) {
                        ::close(fd);
                        delete_corrupt();
                        continue;
                    }
                    de.matches_ctx = true;
                } else {
                    de.matches_ctx = false;
                }
                ::close(fd);
                manifest_disk_bytes_ += de.file_size;
                for (const auto& k : de.page_keys) {
                    add_page_ref(k);
                }
                entries_.push_back(std::move(de));
                continue;
            }
            ::close(fd);
        }
#else
        std::ifstream ifs(path, std::ios::binary);
        if (ifs.is_open()) {
            ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
            read_ok = static_cast<bool>(ifs);
            if (read_ok) {
                if (is_legacy_version_header(h)) {
                    ifs.close();
                    delete_legacy();
                    continue;
                }
                std::string why;
                if (!validate_header_structure(h, fsz, why)) {
                    ifs.close();
                    delete_corrupt();
                    continue;
                }
                uint64_t logical_bytes = 0;
                if (!compute_logical_checkpoint_bytes(h, fsz, logical_bytes)) {
                    ifs.close();
                    delete_corrupt();
                    continue;
                }

                const uint64_t tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
                const uint64_t hashes_off = sizeof(DiskCheckpointHeader) + tok_bytes + h.state_bytes + h.dflash_ring_bytes;
                std::vector<uint64_t> ext_hashes(h.external_kv_pages);
                if (h.external_kv_pages > 0) {
                    ifs.seekg(static_cast<std::streamoff>(hashes_off), std::ios::beg);
                    ifs.read(reinterpret_cast<char*>(ext_hashes.data()),
                             static_cast<std::streamsize>(static_cast<uint64_t>(h.external_kv_pages) * sizeof(uint64_t)));
                    if (!ifs) {
                        ifs.close();
                        delete_corrupt();
                        continue;
                    }
                }

                std::vector<PageKey> unique_keys;
                unique_keys.reserve(h.external_kv_pages);
                std::unordered_set<PageKey, PageKeyHash> seen_keys;
                bool pages_intact = true;
                for (uint64_t phash : ext_hashes) {
                    const PageKey key{phash, h.kv_page_bytes};
                    if (!seen_keys.insert(key).second) continue;
                    uint64_t pgsz = 0;
                    int64_t pg_mtime = 0;
                    if (!get_file_stat(make_page_path(key), pgsz, pg_mtime) || pgsz != h.kv_page_bytes) {
                        pages_intact = false;
                        break;
                    }
                    unique_keys.push_back(key);
                }
                if (!pages_intact) {
                    ifs.close();
                    delete_corrupt();
                    continue;
                }

                DiskEntry de;
                de.path = path;
                de.file_size = fsz;
                de.logical_bytes = logical_bytes;
                de.mtime_ns = mtime_ns;
                de.token_prefix_hash = h.token_prefix_hash;
                de.token_count = h.token_count;
                de.page_keys = std::move(unique_keys);

                std::string ctx_why;
                if (header_matches_context(h, ctx_, ctx_why)) {
                    de.tokens.resize(h.token_count);
                    ifs.seekg(static_cast<std::streamoff>(sizeof(DiskCheckpointHeader)), std::ios::beg);
                    ifs.read(reinterpret_cast<char*>(de.tokens.data()), static_cast<std::streamsize>(tok_bytes));
                    if (!ifs || hash_token_prefix(de.tokens.data(), de.tokens.size()) != h.token_prefix_hash) {
                        ifs.close();
                        delete_corrupt();
                        continue;
                    }
                    de.matches_ctx = true;
                } else {
                    de.matches_ctx = false;
                }
                ifs.close();
                manifest_disk_bytes_ += de.file_size;
                for (const auto& k : de.page_keys) {
                    add_page_ref(k);
                }
                entries_.push_back(std::move(de));
                continue;
            }
            ifs.close();
        }
#endif
        if (!read_ok) {
            delete_corrupt();
        }
    }

    // Sweep pages/ directory: remove any orphan or malformed .kvpg files not referenced by any surviving .ecpk!
    for (const auto& ent : fs::directory_iterator(pdir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) continue;  // live tmp from another PID
        uint64_t phash = 0;
        uint64_t pbytes = 0;
        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        const bool valid_name = parse_kvpg_filename(name, phash, pbytes);
        const bool valid_stat = valid_name && get_file_stat(ent.path().string(), fsz, mtime_ns) && fsz == pbytes;
        const bool referenced = valid_stat && (page_refcounts_.find(PageKey{phash, pbytes}) != page_refcounts_.end());
        if (!referenced) {
            std::error_code rec;
            if (fs::remove(ent.path(), rec)) {
                ++pages_gc_deleted_;
            }
        }
    }
    total_disk_bytes_ = manifest_disk_bytes_ + page_disk_bytes_;

    // Order initial LRU sequence by filesystem mtime ascending (oldest evicted first across restarts).
    std::sort(entries_.begin(), entries_.end(), [](const DiskEntry& a, const DiskEntry& b) {
        return a.mtime_ns != b.mtime_ns ? a.mtime_ns < b.mtime_ns : a.path < b.path;
    });
    for (auto& e : entries_) {
        e.lru_seq = ++lru_seq_;
    }

    while (total_disk_bytes_ > opts_.disk_budget_bytes) {
        if (!evict_one_lru("")) break;
    }

    enabled_ = true;
    return true;
}

bool DiskPrefixCache::touch_if_present(const std::vector<int32_t>& tokens) {
    if (!enabled_ || tokens.empty()) return false;
    const uint64_t h = hash_token_prefix(tokens.data(), tokens.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (!e.matches_ctx || e.token_count != tokens.size() || e.token_prefix_hash != h) continue;
        if (e.tokens != tokens) continue;
        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        if (!get_file_stat(e.path, fsz, mtime_ns) || fsz != e.file_size || !verify_entry_pages_present(e)) {
            remove_entry_at(i, /*unlink_file=*/false);
            return false;
        }
        e.lru_seq = ++lru_seq_;
        touch_file_mtime(e.path);
        commit_prompt(tokens);  // on disk, so reusable
        return true;
    }
    return false;
}

bool DiskPrefixCache::has_exact_or_longer_descendant(const std::vector<int32_t>& tokens) {
    if (!enabled_ || tokens.empty()) return false;
    for (size_t i = 0; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (!e.matches_ctx || e.tokens.size() < tokens.size()) continue;
        if (!std::equal(tokens.begin(), tokens.end(), e.tokens.begin())) continue;
        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        if (!get_file_stat(e.path, fsz, mtime_ns) || fsz != e.file_size || !verify_entry_pages_present(e)) {
            remove_entry_at(i, /*unlink_file=*/false);
            --i;
            continue;
        }
        if (e.tokens.size() == tokens.size()) {
            e.lru_seq = ++lru_seq_;
            touch_file_mtime(e.path);
        }
        return true;
    }
    return false;
}

size_t DiskPrefixCache::prune_superseded_ancestors(const std::vector<int32_t>& leaf_tokens) {
    if (!enabled_ || leaf_tokens.empty()) return 0u;
    size_t pruned = 0u;
    for (size_t i = 0; i < entries_.size();) {
        const auto& cand = entries_[i];
        if (!cand.matches_ctx || is_protected_prompt(cand.tokens) || !is_strict_token_prefix(cand.tokens, leaf_tokens)) {
            ++i;
            continue;
        }
        // Keep shared branching roots that are ALSO a strict prefix of another unrelated disk entry!
        bool has_other_child = false;
        for (size_t j = 0; j < entries_.size(); ++j) {
            if (j == i) continue;
            const auto& other = entries_[j];
            if (!other.matches_ctx) continue;
            if (other.tokens == leaf_tokens) continue;
            if (is_strict_token_prefix(cand.tokens, other.tokens) &&
                !is_strict_token_prefix(other.tokens, leaf_tokens)) {
                has_other_child = true;
                break;
            }
        }
        if (has_other_child) {
            ++i;
            continue;
        }
        remove_entry_at(i, /*unlink_file=*/true);
        ++pruned;
    }
    return pruned;
}

bool DiskPrefixCache::save(const PrefixCheckpoint& cp, std::string& err, bool* out_saved) {
    if (out_saved) *out_saved = false;
    if (!enabled_) return true;
    if (cp.tokens.empty() || cp.pos <= 0 || static_cast<size_t>(cp.pos) != cp.tokens.size()) return true;
    if (cp.tokens.size() < opts_.min_persist_tokens) return true;
    if (cp.tokens.size() > std::numeric_limits<uint32_t>::max()) return true;
    if (cp.kv_page_data.size() != cp.kv_pages) return true;

    uint64_t page_bytes = 0;
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        if (!cp.kv_page_data[p]) return true;
        if (p == 0) {
            page_bytes = cp.kv_page_data[p]->size();
        } else if (cp.kv_page_data[p]->size() != page_bytes) {
            return true;
        }
    }
    if (cp.kv_pages > 0 && page_bytes == 0) return true;

    if (ctx_.state_bytes > 0 && cp.state_bytes.size() != ctx_.state_bytes) return true;
    if (ctx_.kv_page_bytes > 0 && cp.kv_pages > 0 && page_bytes != ctx_.kv_page_bytes) return true;
    if (ctx_.check_dflash_bytes && cp.dflash_ring_bytes.size() != ctx_.dflash_ring_bytes) return true;

    const uint32_t external_pages =
        std::min<uint32_t>(cp.kv_pages, static_cast<uint32_t>(cp.tokens.size() / kKvPageTokens));
    const uint32_t inline_pages = cp.kv_pages - external_pages;

    DiskCheckpointHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
    hdr.version = kDiskFormatVersion;
    hdr.header_bytes = sizeof(DiskCheckpointHeader);
    hdr.model_fingerprint = ctx_.model_fingerprint;
    hdr.kv_mode = ctx_.kv_mode;
    hdr.kv_pages = cp.kv_pages;
    hdr.kv_page_bytes = page_bytes;
    hdr.state_bytes = cp.state_bytes.size();
    hdr.dflash_ring_bytes = cp.dflash_ring_bytes.size();
    hdr.token_count = static_cast<uint32_t>(cp.tokens.size());
    hdr.pos = cp.pos;
    hdr.prev_tok1 = cp.prev_tok1;
    hdr.prev_tok2 = cp.prev_tok2;
    hdr.token_prefix_hash = hash_token_prefix(cp.tokens.data(), cp.tokens.size());
    hdr.external_kv_pages = external_pages;
    hdr.inline_kv_pages = inline_pages;

    uint64_t needed_manifest_bytes = 0;
    if (!compute_expected_manifest_size(hdr, needed_manifest_bytes)) return true;
    uint64_t logical_bytes = 0;
    if (!compute_logical_checkpoint_bytes(hdr, needed_manifest_bytes, logical_bytes)) return true;

    const std::string target_path = make_ckpt_path(hdr.token_count, hdr.token_prefix_hash);

    // If this exact checkpoint already exists intact on disk, refresh LRU without rewriting NVMe.
    uint64_t existing_size = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].path == target_path) {
            if (entries_[i].matches_ctx && entries_[i].tokens == cp.tokens) {
                uint64_t fsz = 0;
                int64_t mtime_ns = 0;
                if (get_file_stat(target_path, fsz, mtime_ns) && fsz == needed_manifest_bytes &&
                    verify_entry_pages_present(entries_[i])) {
                    entries_[i].lru_seq = ++lru_seq_;
                    touch_file_mtime(target_path);
                    commit_prompt(entries_[i].tokens);
                    return true;
                }
                remove_entry_at(i, /*unlink_file=*/false);
                break;
            }
            existing_size = entries_[i].file_size;
            break;
        }
    }

    // 1. Content-hash all completed external KV pages & classify existing vs new pages.
    std::vector<uint64_t> page_hashes(external_pages);
    std::vector<PageKey> unique_keys;
    unique_keys.reserve(external_pages);
    std::vector<std::pair<PageKey, uint32_t>> pages_to_write;
    std::vector<PageKey> pinned_existing_keys;
    std::unordered_set<PageKey, PageKeyHash> seen_keys;
    uint64_t new_page_bytes = 0;
    uint64_t unique_ext_bytes = 0;

    for (uint32_t p = 0; p < external_pages; ++p) {
        const uint64_t ph = hash_kv_page(cp.kv_page_data[p]->data(), page_bytes);
        page_hashes[p] = ph;
        const PageKey key{ph, page_bytes};
        if (!seen_keys.insert(key).second) continue;
        unique_keys.push_back(key);
        if (!checked_add_u64(unique_ext_bytes, page_bytes, unique_ext_bytes)) return true;

        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        const bool tracked_and_present =
            (page_refcounts_.find(key) != page_refcounts_.end()) &&
            get_file_stat(make_page_path(key), fsz, mtime_ns) && fsz == page_bytes;
        if (tracked_and_present) {
            pinned_existing_keys.push_back(key);
        } else {
            if (!checked_add_u64(new_page_bytes, page_bytes, new_page_bytes)) return true;
            pages_to_write.emplace_back(key, p);
        }
    }

    // Reject single checkpoint whose own unique footprint exceeds total disk budget.
    uint64_t single_ckpt_bytes = 0;
    if (!checked_add_u64(needed_manifest_bytes, unique_ext_bytes, single_ckpt_bytes)) return true;
    if (single_ckpt_bytes > opts_.disk_budget_bytes) return true;

    // Pin already-existing shared pages so LRU eviction never deletes a .kvpg needed by this checkpoint!
    struct PinGuard {
        DiskPrefixCache* self{nullptr};
        std::vector<PageKey> pinned;
        std::vector<PageKey> written_uncommitted;
        bool active{true};
        ~PinGuard() {
            if (!active || !self) return;
            for (const auto& k : pinned) {
                self->release_page_ref(k);
            }
            for (const auto& k : written_uncommitted) {
                std::error_code ec;
                std::filesystem::remove(self->make_page_path(k), ec);
            }
        }
    };
    PinGuard guard{this, {}, {}, true};
    for (const auto& k : pinned_existing_keys) {
        add_page_ref(k);
        guard.pinned.push_back(k);
    }

    uint64_t bytes_to_write_now = 0;
    if (!checked_add_u64(needed_manifest_bytes, new_page_bytes, bytes_to_write_now)) return true;

    // A9: never evict unrelated entries for a save that cannot fit beside the protected prompt anyway.
    uint64_t floor_total = 0;
    if (!checked_add_u64(retained_floor_bytes(pinned_existing_keys, target_path), bytes_to_write_now, floor_total) ||
        floor_total > opts_.disk_budget_bytes) {
        return true;
    }

    // 2. Enforce total disk budget (manifests + pages) via LRU eviction.
    auto projected_total = [&]() -> uint64_t {
        const uint64_t base = (total_disk_bytes_ >= existing_size) ? (total_disk_bytes_ - existing_size) : 0ull;
        uint64_t sum = 0;
        return checked_add_u64(base, bytes_to_write_now, sum) ? sum : std::numeric_limits<uint64_t>::max();
    };
    while (projected_total() > opts_.disk_budget_bytes) {
        if (!evict_one_lru(target_path)) break;
    }
    if (projected_total() > opts_.disk_budget_bytes) return true;

    // 3. Enforce >= min_free_disk_bytes (default 4 GiB) free space guard.
    uint64_t required_avail = 0;
    if (!checked_add_u64(bytes_to_write_now, opts_.min_free_disk_bytes, required_avail)) {
        ++skipped_low_space_;
        return true;
    }
    uint64_t avail_bytes = 0;
    if (!query_free_space(avail_bytes)) {
        ++skipped_low_space_;
        return true;
    }
    while (avail_bytes < required_avail) {
        if (!evict_one_lru(target_path)) {
            ++skipped_low_space_;
            return true;
        }
        if (!query_free_space(avail_bytes)) {
            ++skipped_low_space_;
            return true;
        }
    }

    // 4. Write ONLY newly unseen completed KV pages atomically into pages/<hash16>-<bytes>.kvpg!
    for (const auto& pw : pages_to_write) {
        const PageKey& key = pw.first;
        const uint32_t page_idx = pw.second;
        if (!write_page_file_atomic(key, cp.kv_page_data[page_idx]->data(), err)) {
            return false;
        }
        guard.written_uncommitted.push_back(key);
    }
    if (!pages_to_write.empty()) {
        sync_pages_dir();
    }

    // 5. Compute manifest payload checksum (tokens + state + dflash + page_hashes + inline_pages).
    FastHash64 ph(0x2545F4914F6CDD1Dull);
    const uint64_t tok_bytes = static_cast<uint64_t>(cp.tokens.size()) * sizeof(int32_t);
    const uint64_t hash_table_bytes = static_cast<uint64_t>(external_pages) * sizeof(uint64_t);
    ph.update(cp.tokens.data(), tok_bytes);
    if (!cp.state_bytes.empty()) {
        ph.update(cp.state_bytes.data(), cp.state_bytes.size());
    }
    if (!cp.dflash_ring_bytes.empty()) {
        ph.update(cp.dflash_ring_bytes.data(), cp.dflash_ring_bytes.size());
    }
    if (!page_hashes.empty()) {
        ph.update(page_hashes.data(), static_cast<size_t>(hash_table_bytes));
    }
    for (uint32_t p = external_pages; p < cp.kv_pages; ++p) {
        ph.update(cp.kv_page_data[p]->data(), static_cast<size_t>(page_bytes));
    }
    hdr.payload_checksum = ph.finish();
    hdr.header_checksum = compute_header_checksum(hdr);

    // 6. Write manifest atomically to `<target>.tmp.<pid>.<seq>`, sync, close, and rename into place.
    const std::string tmp_path =
        target_path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(++tmp_seq_);

#ifndef _WIN32
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create " + tmp_path + ": " + errno_str();
        return false;
    }
    auto fail_write = [&](const std::string& msg) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };

    uint64_t off = 0;
    if (!pwrite_full(fd, &hdr, sizeof(hdr), off)) return fail_write("header write failed: " + errno_str());
    off += sizeof(hdr);
    if (!pwrite_full(fd, cp.tokens.data(), tok_bytes, off)) return fail_write("tokens write failed: " + errno_str());
    off += tok_bytes;
    if (!cp.state_bytes.empty()) {
        if (!pwrite_full(fd, cp.state_bytes.data(), cp.state_bytes.size(), off)) {
            return fail_write("state write failed: " + errno_str());
        }
        off += cp.state_bytes.size();
    }
    if (!cp.dflash_ring_bytes.empty()) {
        if (!pwrite_full(fd, cp.dflash_ring_bytes.data(), cp.dflash_ring_bytes.size(), off)) {
            return fail_write("dflash ring write failed: " + errno_str());
        }
        off += cp.dflash_ring_bytes.size();
    }
    if (!page_hashes.empty()) {
        if (!pwrite_full(fd, page_hashes.data(), hash_table_bytes, off)) {
            return fail_write("page hashes write failed: " + errno_str());
        }
        off += hash_table_bytes;
    }
    for (uint32_t p = external_pages; p < cp.kv_pages; ++p) {
        if (!pwrite_full(fd, cp.kv_page_data[p]->data(), page_bytes, off)) {
            return fail_write("inline kv page write failed: " + errno_str());
        }
        off += page_bytes;
    }
    if (::fdatasync(fd) != 0) return fail_write("fdatasync failed: " + errno_str());
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        err = "close failed: " + errno_str();
        return false;
    }
    if (::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "rename failed: " + errno_str();
        return false;
    }
    fsync_directory(opts_.dir);
#else
    {
        HANDLE h = ::CreateFileA(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr,
                                 CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "cannot create " + tmp_path + ": " + compat::win32_error_string(::GetLastError());
            return false;
        }
        auto win_write_all = [&](const void* buf, uint64_t n) -> bool {
            const auto* p = static_cast<const uint8_t*>(buf);
            uint64_t done = 0;
            while (done < n) {
                const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(n - done, 1ull << 30));
                DWORD got = 0;
                if (!::WriteFile(h, p + done, chunk, &got, nullptr) || got == 0) return false;
                done += got;
            }
            return true;
        };
        bool ok = win_write_all(&hdr, sizeof(hdr)) &&
                  win_write_all(cp.tokens.data(), tok_bytes) &&
                  (cp.state_bytes.empty() || win_write_all(cp.state_bytes.data(), cp.state_bytes.size())) &&
                  (cp.dflash_ring_bytes.empty() || win_write_all(cp.dflash_ring_bytes.data(), cp.dflash_ring_bytes.size())) &&
                  (page_hashes.empty() || win_write_all(page_hashes.data(), hash_table_bytes));
        for (uint32_t p = external_pages; ok && p < cp.kv_pages; ++p) {
            ok = win_write_all(cp.kv_page_data[p]->data(), page_bytes);
        }
        if (ok) (void) ::FlushFileBuffers(h);
        ::CloseHandle(h);
        if (!ok) {
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
            err = "write failed on " + tmp_path;
            return false;
        }
    }
    std::error_code rec;
    std::filesystem::rename(tmp_path, target_path, rec);
    if (rec) {
        std::error_code rmec;
        std::filesystem::remove(tmp_path, rmec);
        err = "rename failed: " + rec.message();
        return false;
    }
#endif
    bytes_written_ += needed_manifest_bytes;

    // 7. Commit refcounts for newly written pages & transfer pinned refs to the new DiskEntry!
    for (const auto& k : guard.written_uncommitted) {
        add_page_ref(k);
    }
    guard.active = false;

    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].path == target_path) {
            remove_entry_at(i, /*unlink_file=*/false);
            break;
        }
    }
    DiskEntry de;
    de.path = target_path;
    de.file_size = needed_manifest_bytes;
    de.logical_bytes = logical_bytes;
    de.lru_seq = ++lru_seq_;
    uint64_t fsz = 0;
    (void) get_file_stat(target_path, fsz, de.mtime_ns);
    de.token_prefix_hash = hdr.token_prefix_hash;
    de.token_count = hdr.token_count;
    de.matches_ctx = true;
    de.tokens = cp.tokens;
    de.page_keys = std::move(unique_keys);
    manifest_disk_bytes_ += de.file_size;
    total_disk_bytes_ = manifest_disk_bytes_ + page_disk_bytes_;
    entries_.push_back(std::move(de));
    ++saves_;
    commit_prompt(cp.tokens);
    if (out_saved) *out_saved = true;
    return true;
}

bool DiskPrefixCache::save_streaming(const DiskCheckpointMeta& meta,
                                     const PageProducerFn& producer,
                                     std::string& err,
                                     bool* out_saved) {
    if (out_saved) *out_saved = false;
    if (!enabled_) return true;
    if (!meta.tokens || !meta.state_bytes || !meta.dflash_ring_bytes) return true;
    const auto& tokens = *meta.tokens;
    const auto& state_bytes = *meta.state_bytes;
    const auto& dflash_ring_bytes = *meta.dflash_ring_bytes;
    if (tokens.empty() || meta.pos <= 0 || static_cast<size_t>(meta.pos) != tokens.size()) return true;
    if (tokens.size() < opts_.min_persist_tokens) return true;
    if (tokens.size() > std::numeric_limits<uint32_t>::max()) return true;
    if (meta.kv_pages > 0 && (meta.kv_page_bytes == 0 || !producer)) return true;

    if (ctx_.state_bytes > 0 && state_bytes.size() != ctx_.state_bytes) return true;
    if (ctx_.kv_page_bytes > 0 && meta.kv_pages > 0 && meta.kv_page_bytes != ctx_.kv_page_bytes) return true;
    if (ctx_.check_dflash_bytes && dflash_ring_bytes.size() != ctx_.dflash_ring_bytes) return true;

    const uint32_t external_pages =
        std::min<uint32_t>(meta.kv_pages, static_cast<uint32_t>(tokens.size() / kKvPageTokens));
    const uint32_t inline_pages = meta.kv_pages - external_pages;

    DiskCheckpointHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
    hdr.version = kDiskFormatVersion;
    hdr.header_bytes = sizeof(DiskCheckpointHeader);
    hdr.model_fingerprint = ctx_.model_fingerprint;
    hdr.kv_mode = ctx_.kv_mode;
    hdr.kv_pages = meta.kv_pages;
    hdr.kv_page_bytes = meta.kv_page_bytes;
    hdr.state_bytes = state_bytes.size();
    hdr.dflash_ring_bytes = dflash_ring_bytes.size();
    hdr.token_count = static_cast<uint32_t>(tokens.size());
    hdr.pos = meta.pos;
    hdr.prev_tok1 = meta.prev_tok1;
    hdr.prev_tok2 = meta.prev_tok2;
    hdr.token_prefix_hash = hash_token_prefix(tokens.data(), tokens.size());
    hdr.external_kv_pages = external_pages;
    hdr.inline_kv_pages = inline_pages;

    uint64_t needed_manifest_bytes = 0;
    if (!compute_expected_manifest_size(hdr, needed_manifest_bytes)) return true;
    uint64_t logical_bytes = 0;
    if (!compute_logical_checkpoint_bytes(hdr, needed_manifest_bytes, logical_bytes)) return true;
    if (logical_bytes > opts_.disk_budget_bytes) return true;

    const std::string target_path = make_ckpt_path(hdr.token_count, hdr.token_prefix_hash);

    uint64_t existing_size = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].path == target_path) {
            if (entries_[i].matches_ctx && entries_[i].tokens == tokens) {
                uint64_t fsz = 0;
                int64_t mtime_ns = 0;
                if (get_file_stat(target_path, fsz, mtime_ns) && fsz == needed_manifest_bytes &&
                    verify_entry_pages_present(entries_[i])) {
                    entries_[i].lru_seq = ++lru_seq_;
                    touch_file_mtime(target_path);
                    commit_prompt(entries_[i].tokens);
                    return true;
                }
                remove_entry_at(i, /*unlink_file=*/false);
                break;
            }
            existing_size = entries_[i].file_size;
            break;
        }
    }

    // RAII guard releases any pinned/created page refs if streaming aborts before manifest rename!
    struct StreamPinGuard {
        DiskPrefixCache* self{nullptr};
        std::vector<PageKey> pinned;
        bool active{true};
        ~StreamPinGuard() {
            if (!active || !self) return;
            for (const auto& k : pinned) {
                self->release_page_ref(k);
            }
        }
    };
    StreamPinGuard guard{this, {}, true};

    // A9: pages are hashed only while streaming, so estimate the final footprint before evicting anything.
    // KV pages are positional: assume C shares only the full pages of a protected prompt's token prefix.
    uint32_t shared_hint = 0;
    for (const auto& e : entries_) {
        if (!e.matches_ctx || e.path == target_path || !is_protected_prompt(e.tokens)) continue;
        const size_t n = std::min(e.tokens.size(), tokens.size());
        const size_t common = static_cast<size_t>(
            std::mismatch(e.tokens.begin(), e.tokens.begin() + static_cast<ptrdiff_t>(n), tokens.begin()).first -
            e.tokens.begin());
        shared_hint = std::max(shared_hint, std::min<uint32_t>(external_pages, static_cast<uint32_t>(common / kKvPageTokens)));
    }
    uint64_t est_total = 0;  // logical_bytes <= budget above, so the page product cannot overflow
    const bool may_evict =
        checked_add_u64(retained_floor_bytes({}, target_path),
                        needed_manifest_bytes + static_cast<uint64_t>(external_pages - shared_hint) * meta.kv_page_bytes,
                        est_total) &&
        est_total <= opts_.disk_budget_bytes;

    auto ensure_budget_and_space = [&](uint64_t extra_bytes, bool& out_low_space) -> bool {
        out_low_space = false;
        auto projected = [&]() -> uint64_t {
            const uint64_t base = (total_disk_bytes_ >= existing_size) ? (total_disk_bytes_ - existing_size) : 0ull;
            uint64_t sum = 0;
            return checked_add_u64(base, extra_bytes, sum) ? sum : std::numeric_limits<uint64_t>::max();
        };
        if (projected() > opts_.disk_budget_bytes) {
            // Evicting is pointless if what must stay (protected prompt + pages pinned so far) plus this
            // step already exceeds the budget, or if the estimate says the whole checkpoint cannot fit.
            uint64_t floor_total = 0;
            if (!may_evict ||
                !checked_add_u64(retained_floor_bytes(guard.pinned, target_path), extra_bytes, floor_total) ||
                floor_total > opts_.disk_budget_bytes) {
                return false;
            }
        }
        while (projected() > opts_.disk_budget_bytes) {
            if (!evict_one_lru(target_path)) break;
        }
        if (projected() > opts_.disk_budget_bytes) return false;

        uint64_t required_avail = 0;
        if (!checked_add_u64(extra_bytes, opts_.min_free_disk_bytes, required_avail)) {
            out_low_space = true;
            return false;
        }
        uint64_t avail_bytes = 0;
        if (!query_free_space(avail_bytes)) {
            out_low_space = true;
            return false;
        }
        while (avail_bytes < required_avail) {
            if (!evict_one_lru(target_path)) {
                out_low_space = true;
                return false;
            }
            if (!query_free_space(avail_bytes)) {
                out_low_space = true;
                return false;
            }
        }
        return true;
    };

    // Quick upfront free-space check for manifest + at least 1 external page before producing KV pages.
    {
        uint64_t probe_bytes = needed_manifest_bytes;
        if (external_pages > 0) {
            if (!checked_add_u64(probe_bytes, meta.kv_page_bytes, probe_bytes)) {
                ++skipped_low_space_;
                return true;
            }
        }
        uint64_t required_avail = 0;
        if (!checked_add_u64(probe_bytes, opts_.min_free_disk_bytes, required_avail)) {
            ++skipped_low_space_;
            return true;
        }
        uint64_t avail_bytes = 0;
        if (!query_free_space(avail_bytes)) {
            ++skipped_low_space_;
            return true;
        }
        while (avail_bytes < required_avail) {
            if (!evict_one_lru(target_path)) {
                ++skipped_low_space_;
                return true;
            }
            if (!query_free_space(avail_bytes)) {
                ++skipped_low_space_;
                return true;
            }
        }
    }

    std::vector<uint8_t> page_buf;
    if (meta.kv_pages > 0) {
        page_buf.resize(static_cast<size_t>(meta.kv_page_bytes));
    }

    // 1. Stream external completed pages through the single reusable page_buf, deduplicating on disk!
    std::vector<uint64_t> page_hashes(external_pages);
    std::unordered_set<PageKey, PageKeyHash> seen_keys;
    bool wrote_any_page = false;
    for (uint32_t p = 0; p < external_pages; ++p) {
        std::string perr;
        if (!producer(p, page_buf.data(), meta.kv_page_bytes, perr)) {
            err = perr.empty() ? "kv page producer failed" : perr;
            return false;
        }
        const uint64_t ph = hash_kv_page(page_buf.data(), meta.kv_page_bytes);
        page_hashes[p] = ph;
        const PageKey key{ph, meta.kv_page_bytes};
        if (!seen_keys.insert(key).second) continue;

        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        const bool tracked_and_present =
            (page_refcounts_.find(key) != page_refcounts_.end()) &&
            get_file_stat(make_page_path(key), fsz, mtime_ns) && fsz == meta.kv_page_bytes;
        if (tracked_and_present) {
            add_page_ref(key);
            guard.pinned.push_back(key);
        } else {
            uint64_t step_need = 0;
            if (!checked_add_u64(needed_manifest_bytes, meta.kv_page_bytes, step_need)) return true;
            bool low_space = false;
            if (!ensure_budget_and_space(step_need, low_space)) {
                if (low_space) ++skipped_low_space_;
                return true;
            }
            if (!write_page_file_atomic(key, page_buf.data(), err)) {
                return false;
            }
            add_page_ref(key);
            guard.pinned.push_back(key);
            wrote_any_page = true;
        }
    }

    // Ensure final manifest fits within disk budget + free space guard.
    {
        bool low_space = false;
        if (!ensure_budget_and_space(needed_manifest_bytes, low_space)) {
            if (low_space) ++skipped_low_space_;
            return true;
        }
    }
    if (wrote_any_page) {
        sync_pages_dir();
    }

    // 2. Write manifest (.ecpk.tmp) streaming any trailing inline pages via the same single page_buf.
    const std::string tmp_path =
        target_path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(++tmp_seq_);
    const uint64_t tok_bytes = static_cast<uint64_t>(tokens.size()) * sizeof(int32_t);
    const uint64_t hash_table_bytes = static_cast<uint64_t>(external_pages) * sizeof(uint64_t);

    FastHash64 ph(0x2545F4914F6CDD1Dull);
    ph.update(tokens.data(), tok_bytes);
    if (!state_bytes.empty()) ph.update(state_bytes.data(), state_bytes.size());
    if (!dflash_ring_bytes.empty()) ph.update(dflash_ring_bytes.data(), dflash_ring_bytes.size());
    if (!page_hashes.empty()) ph.update(page_hashes.data(), static_cast<size_t>(hash_table_bytes));

#ifndef _WIN32
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create " + tmp_path + ": " + errno_str();
        return false;
    }
    auto fail_write = [&](const std::string& msg) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };

    uint64_t off = 0;
    if (!pwrite_full(fd, &hdr, sizeof(hdr), off)) return fail_write("header placeholder write failed: " + errno_str());
    off += sizeof(hdr);
    if (!pwrite_full(fd, tokens.data(), tok_bytes, off)) return fail_write("tokens write failed: " + errno_str());
    off += tok_bytes;
    if (!state_bytes.empty()) {
        if (!pwrite_full(fd, state_bytes.data(), state_bytes.size(), off)) {
            return fail_write("state write failed: " + errno_str());
        }
        off += state_bytes.size();
    }
    if (!dflash_ring_bytes.empty()) {
        if (!pwrite_full(fd, dflash_ring_bytes.data(), dflash_ring_bytes.size(), off)) {
            return fail_write("dflash ring write failed: " + errno_str());
        }
        off += dflash_ring_bytes.size();
    }
    if (!page_hashes.empty()) {
        if (!pwrite_full(fd, page_hashes.data(), hash_table_bytes, off)) {
            return fail_write("page hashes write failed: " + errno_str());
        }
        off += hash_table_bytes;
    }
    for (uint32_t p = external_pages; p < meta.kv_pages; ++p) {
        std::string perr;
        if (!producer(p, page_buf.data(), meta.kv_page_bytes, perr)) {
            return fail_write(perr.empty() ? "kv page producer failed" : perr);
        }
        ph.update(page_buf.data(), static_cast<size_t>(meta.kv_page_bytes));
        if (!pwrite_full(fd, page_buf.data(), meta.kv_page_bytes, off)) {
            return fail_write("inline kv page write failed: " + errno_str());
        }
        off += meta.kv_page_bytes;
    }
    hdr.payload_checksum = ph.finish();
    hdr.header_checksum = compute_header_checksum(hdr);
    if (!pwrite_full(fd, &hdr, sizeof(hdr), 0)) return fail_write("final header write failed: " + errno_str());
    if (::fdatasync(fd) != 0) return fail_write("fdatasync failed: " + errno_str());
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        err = "close failed: " + errno_str();
        return false;
    }
    if (::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "rename failed: " + errno_str();
        return false;
    }
    fsync_directory(opts_.dir);
#else
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            err = "cannot create " + tmp_path;
            return false;
        }
        auto fail_win = [&](const std::string& msg) {
            ofs.close();
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
            err = msg;
            return false;
        };
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(tokens.data()), static_cast<std::streamsize>(tok_bytes));
        if (!state_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(state_bytes.data()),
                      static_cast<std::streamsize>(state_bytes.size()));
        }
        if (!dflash_ring_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(dflash_ring_bytes.data()),
                      static_cast<std::streamsize>(dflash_ring_bytes.size()));
        }
        if (!page_hashes.empty()) {
            ofs.write(reinterpret_cast<const char*>(page_hashes.data()),
                      static_cast<std::streamsize>(hash_table_bytes));
        }
        for (uint32_t p = external_pages; p < meta.kv_pages; ++p) {
            std::string perr;
            if (!producer(p, page_buf.data(), meta.kv_page_bytes, perr)) {
                return fail_win(perr.empty() ? "kv page producer failed" : perr);
            }
            ph.update(page_buf.data(), static_cast<size_t>(meta.kv_page_bytes));
            ofs.write(reinterpret_cast<const char*>(page_buf.data()),
                      static_cast<std::streamsize>(meta.kv_page_bytes));
            if (!ofs.good()) return fail_win("inline kv page write failed on " + tmp_path);
        }
        hdr.payload_checksum = ph.finish();
        hdr.header_checksum = compute_header_checksum(hdr);
        ofs.seekp(0, std::ios::beg);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.flush();
        if (!ofs.good()) return fail_win("final header write failed on " + tmp_path);
    }
    std::error_code rec;
    std::filesystem::rename(tmp_path, target_path, rec);
    if (rec) {
        std::error_code rmec;
        std::filesystem::remove(tmp_path, rmec);
        err = "rename failed: " + rec.message();
        return false;
    }
#endif
    bytes_written_ += needed_manifest_bytes;

    // 3. Commit entry and transfer pinned page refs!
    guard.active = false;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].path == target_path) {
            remove_entry_at(i, /*unlink_file=*/false);
            break;
        }
    }
    DiskEntry de;
    de.path = target_path;
    de.file_size = needed_manifest_bytes;
    de.logical_bytes = logical_bytes;
    de.lru_seq = ++lru_seq_;
    uint64_t fsz = 0;
    (void) get_file_stat(target_path, fsz, de.mtime_ns);
    de.token_prefix_hash = hdr.token_prefix_hash;
    de.token_count = hdr.token_count;
    de.matches_ctx = true;
    de.tokens = tokens;
    de.page_keys = std::move(guard.pinned);
    manifest_disk_bytes_ += de.file_size;
    total_disk_bytes_ = manifest_disk_bytes_ + page_disk_bytes_;
    entries_.push_back(std::move(de));
    ++saves_;
    commit_prompt(tokens);
    if (out_saved) *out_saved = true;
    return true;
}

uint32_t DiskPrefixCache::find_longest_prefix_len(const std::vector<int32_t>& prompt, bool allow_exact) const {
    if (!enabled_ || prompt.empty()) return 0u;
    uint32_t best_len = 0u;
    for (const auto& e : entries_) {
        if (!e.matches_ctx || e.tokens.empty()) continue;
        const size_t n = e.tokens.size();
        if (n > prompt.size() || (!allow_exact && n == prompt.size())) continue;
        if (n <= best_len) continue;
        if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
            best_len = static_cast<uint32_t>(n);
        }
    }
    return best_len;
}

uint64_t DiskPrefixCache::find_longest_prefix_file_bytes(const std::vector<int32_t>& prompt, bool allow_exact) const {
    if (!enabled_ || prompt.empty()) return 0ull;
    size_t best_len = 0u;
    uint64_t best_seq = 0u;
    uint64_t best_bytes = 0ull;
    for (const auto& e : entries_) {
        if (!e.matches_ctx || e.tokens.empty()) continue;
        const size_t n = e.tokens.size();
        if (n > prompt.size() || (!allow_exact && n == prompt.size())) continue;
        if (n < best_len || (n == best_len && e.lru_seq <= best_seq)) continue;
        if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
            best_len = n;
            best_seq = e.lru_seq;
            best_bytes = e.logical_bytes;
        }
    }
    return best_bytes;
}

bool DiskPrefixCache::load_file(const std::string& path,
                                std::unique_ptr<PrefixCheckpoint>& out_cp,
                                std::string& err,
                                bool delete_if_corrupt,
                                bool* out_transient_error) {
    out_cp.reset();
    if (out_transient_error) *out_transient_error = false;
    uint64_t fsz = 0;
    int64_t mtime_ns = 0;
    const FileStatResult sr = stat_regular_file(path, fsz, mtime_ns);
    if (sr == FileStatResult::TransientError) {
        if (out_transient_error) *out_transient_error = true;
        err = "cannot stat checkpoint file: " + path;
        return false;
    }
    if (sr != FileStatResult::Ok) {
        err = "checkpoint file not found: " + path;
        return false;
    }

    auto fail_corrupt = [&](const std::string& why) {
        if (delete_if_corrupt) {
            std::error_code rec;
            std::filesystem::remove(path, rec);
            ++corrupt_deleted_;
        }
        err = "corrupt checkpoint (" + why + "): " + path;
        return false;
    };

    if (fsz < sizeof(DiskCheckpointHeader)) {
        return fail_corrupt("file smaller than header");
    }

    DiskCheckpointHeader h{};
    auto cp = std::make_unique<PrefixCheckpoint>();
    uint64_t tok_bytes = 0;
    std::vector<uint64_t> ext_hashes;

#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int saved_errno = errno;
        if (out_transient_error && saved_errno != ENOENT && saved_errno != ENOTDIR) {
            *out_transient_error = true;
        }
        err = "cannot open " + path + ": " + errno_str();
        return false;
    }
    auto close_fd = [&]() { ::close(fd); };
    if (!pread_full(fd, &h, sizeof(h), 0)) {
        close_fd();
        return fail_corrupt("unreadable header");
    }
    std::string why;
    if (!validate_header_structure(h, fsz, why)) {
        close_fd();
        return fail_corrupt(why);
    }
    if (!header_matches_context(h, ctx_, why)) {
        close_fd();
        err = "checkpoint context mismatch (" + why + "): " + path;
        return false;
    }

    tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
    const uint64_t hash_table_bytes = static_cast<uint64_t>(h.external_kv_pages) * sizeof(uint64_t);
    cp->tokens.resize(h.token_count);
    cp->pos = h.pos;
    cp->prev_tok1 = h.prev_tok1;
    cp->prev_tok2 = h.prev_tok2;
    cp->state_bytes.resize(static_cast<size_t>(h.state_bytes));
    cp->dflash_ring_bytes.resize(static_cast<size_t>(h.dflash_ring_bytes));
    cp->kv_pages = h.kv_pages;
    cp->kv_page_data.resize(h.kv_pages);
    ext_hashes.resize(h.external_kv_pages);

    uint64_t off = sizeof(DiskCheckpointHeader);
    if (!pread_full(fd, cp->tokens.data(), tok_bytes, off)) {
        close_fd();
        return fail_corrupt("tokens read failed");
    }
    off += tok_bytes;
    if (h.state_bytes > 0) {
        if (!pread_full(fd, cp->state_bytes.data(), h.state_bytes, off)) {
            close_fd();
            return fail_corrupt("state read failed");
        }
        off += h.state_bytes;
    }
    if (h.dflash_ring_bytes > 0) {
        if (!pread_full(fd, cp->dflash_ring_bytes.data(), h.dflash_ring_bytes, off)) {
            close_fd();
            return fail_corrupt("dflash ring read failed");
        }
        off += h.dflash_ring_bytes;
    }
    if (h.external_kv_pages > 0) {
        if (!pread_full(fd, ext_hashes.data(), hash_table_bytes, off)) {
            close_fd();
            return fail_corrupt("page hashes read failed");
        }
        off += hash_table_bytes;
    }
    for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
        auto pg = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(h.kv_page_bytes));
        if (!pread_full(fd, pg->data(), h.kv_page_bytes, off)) {
            close_fd();
            return fail_corrupt("inline kv page read failed");
        }
        off += h.kv_page_bytes;
        cp->kv_page_data[h.external_kv_pages + i] = std::move(pg);
    }
    close_fd();
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        uint64_t tmp_sz = 0;
        int64_t tmp_mt = 0;
        if (out_transient_error && stat_regular_file(path, tmp_sz, tmp_mt) != FileStatResult::Missing) {
            *out_transient_error = true;
        }
        err = "cannot open " + path;
        return false;
    }
    ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!ifs) {
        ifs.close();
        return fail_corrupt("unreadable header");
    }
    std::string why;
    if (!validate_header_structure(h, fsz, why)) {
        ifs.close();
        return fail_corrupt(why);
    }
    if (!header_matches_context(h, ctx_, why)) {
        ifs.close();
        err = "checkpoint context mismatch (" + why + "): " + path;
        return false;
    }

    tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
    const uint64_t hash_table_bytes = static_cast<uint64_t>(h.external_kv_pages) * sizeof(uint64_t);
    cp->tokens.resize(h.token_count);
    cp->pos = h.pos;
    cp->prev_tok1 = h.prev_tok1;
    cp->prev_tok2 = h.prev_tok2;
    cp->state_bytes.resize(static_cast<size_t>(h.state_bytes));
    cp->dflash_ring_bytes.resize(static_cast<size_t>(h.dflash_ring_bytes));
    cp->kv_pages = h.kv_pages;
    cp->kv_page_data.resize(h.kv_pages);
    ext_hashes.resize(h.external_kv_pages);

    ifs.read(reinterpret_cast<char*>(cp->tokens.data()), static_cast<std::streamsize>(tok_bytes));
    if (!ifs) {
        ifs.close();
        return fail_corrupt("tokens read failed");
    }
    if (h.state_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(cp->state_bytes.data()), static_cast<std::streamsize>(h.state_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("state read failed");
        }
    }
    if (h.dflash_ring_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(cp->dflash_ring_bytes.data()),
                 static_cast<std::streamsize>(h.dflash_ring_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("dflash ring read failed");
        }
    }
    if (h.external_kv_pages > 0) {
        ifs.read(reinterpret_cast<char*>(ext_hashes.data()), static_cast<std::streamsize>(hash_table_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("page hashes read failed");
        }
    }
    for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
        auto pg = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(h.kv_page_bytes));
        ifs.read(reinterpret_cast<char*>(pg->data()), static_cast<std::streamsize>(h.kv_page_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("inline kv page read failed");
        }
        cp->kv_page_data[h.external_kv_pages + i] = std::move(pg);
    }
    ifs.close();
#endif

    if (hash_token_prefix(cp->tokens.data(), cp->tokens.size()) != h.token_prefix_hash) {
        return fail_corrupt("token prefix hash mismatch");
    }

    FastHash64 ph(0x2545F4914F6CDD1Dull);
    ph.update(cp->tokens.data(), tok_bytes);
    if (!cp->state_bytes.empty()) {
        ph.update(cp->state_bytes.data(), cp->state_bytes.size());
    }
    if (!cp->dflash_ring_bytes.empty()) {
        ph.update(cp->dflash_ring_bytes.data(), cp->dflash_ring_bytes.size());
    }
    if (!ext_hashes.empty()) {
        ph.update(ext_hashes.data(), ext_hashes.size() * sizeof(uint64_t));
    }
    for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
        ph.update(cp->kv_page_data[h.external_kv_pages + i]->data(), static_cast<size_t>(h.kv_page_bytes));
    }
    if (ph.finish() != h.payload_checksum) {
        return fail_corrupt("payload checksum mismatch");
    }

    // Load & hash-verify every external content-addressed KV page!
    const std::string pdir = !opts_.dir.empty()
                                 ? pages_dir()
                                 : (std::filesystem::path(path).parent_path() / "pages").string();
    std::unordered_map<uint64_t, std::shared_ptr<std::vector<uint8_t>>> loaded_pages;
    loaded_pages.reserve(h.external_kv_pages);
    for (uint32_t p = 0; p < h.external_kv_pages; ++p) {
        const uint64_t expected_hash = ext_hashes[p];
        auto it = loaded_pages.find(expected_hash);
        if (it != loaded_pages.end()) {
            cp->kv_page_data[p] = it->second;
            continue;
        }
        auto pg = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(h.kv_page_bytes));
        const std::string pg_path = format_kvpg_path(pdir, expected_hash, h.kv_page_bytes);
        std::string pwhy;
        const KvpgReadStatus st = read_and_verify_kvpg_file(pg_path, pg->data(), h.kv_page_bytes, expected_hash, pwhy);
        if (st != KvpgReadStatus::Ok) {
            if (st == KvpgReadStatus::TransientIo) {
                if (out_transient_error) *out_transient_error = true;
                err = pwhy.empty() ? "external kvpg page read failed" : pwhy;
                return false;
            }
            if (delete_if_corrupt && st == KvpgReadStatus::Corrupt) {
                std::error_code rec;
                std::filesystem::remove(pg_path, rec);
            }
            return fail_corrupt(pwhy);
        }
        loaded_pages.emplace(expected_hash, pg);
        cp->kv_page_data[p] = std::move(pg);
    }

    out_cp = std::move(cp);
    return true;
}

namespace {

struct ExternalPrefetchResult {
    bool ok{false};
    bool consumer_failed{false};
    KvpgReadStatus status{KvpgReadStatus::Ok};
    uint32_t failed_page{0};
    std::string why;
};

template <typename ConsumerFnT>
ExternalPrefetchResult stream_external_pages_serial(const std::string& pdir,
                                                    uint64_t page_bytes,
                                                    const std::vector<uint64_t>& ext_hashes,
                                                    std::vector<uint8_t>& buf,
                                                    const ConsumerFnT& consumer_fn,
                                                    std::string& err) {
    ExternalPrefetchResult res{};
    if (buf.size() < static_cast<size_t>(page_bytes)) {
        try {
            buf.resize(static_cast<size_t>(page_bytes));
        } catch (const std::exception& ex) {
            res.status = KvpgReadStatus::TransientIo;
            res.why = std::string("page buffer allocation failed: ") + ex.what();
            return res;
        }
    }
    const uint32_t total = static_cast<uint32_t>(ext_hashes.size());
    for (uint32_t p = 0u; p < total; ++p) {
        const std::string pg_path = format_kvpg_path(pdir, ext_hashes[p], page_bytes);
        std::string pwhy;
        const KvpgReadStatus st = read_and_verify_kvpg_file(pg_path, buf.data(), page_bytes, ext_hashes[p], pwhy);
        if (st != KvpgReadStatus::Ok) {
            res.status = st;
            res.failed_page = p;
            res.why = std::move(pwhy);
            return res;
        }
        if (consumer_fn && !consumer_fn(p, buf.data(), page_bytes, err)) {
            res.consumer_failed = true;
            res.failed_page = p;
            return res;
        }
    }
    res.ok = true;
    return res;
}

// Parallel read-ahead with an ordered ring of reusable page buffers (bounded RAM: slots * page_bytes).
// Worker threads overlap disk open/read/hash-verify latency across pages; the consumer is called strictly
// in page order 0..N-1 on the caller thread (CUDA stream ownership and pointer tables stay single-threaded).
// Each ring slot uses an explicit Free -> Loading -> Ready -> Free state machine and exact page_idx check
// so wraparound can never deliver a stale slot or race with workers. All worker threads are joined on EVERY
// exit path before local buffers go out of scope, and allocation/thread-spawn failures fall back cleanly to serial.
template <typename ConsumerFnT>
ExternalPrefetchResult stream_external_pages_prefetch(const std::string& pdir,
                                                      uint64_t page_bytes,
                                                      const std::vector<uint64_t>& ext_hashes,
                                                      uint32_t worker_count,
                                                      std::vector<uint8_t>& fallback_buf,
                                                      const ConsumerFnT& consumer_fn,
                                                      std::string& err) {
    ExternalPrefetchResult res{};
    const uint32_t total = static_cast<uint32_t>(ext_hashes.size());
    if (total == 0u || page_bytes == 0) {
        res.ok = true;
        return res;
    }
    const uint32_t workers = std::clamp<uint32_t>(worker_count, 1u, 4u);
    if (total <= 1u || workers <= 1u) {
        return stream_external_pages_serial(pdir, page_bytes, ext_hashes, fallback_buf, consumer_fn, err);
    }
    const uint32_t ring_n = std::min<uint32_t>(total, std::max<uint32_t>(workers * 2u, 4u));

    enum class SlotState : uint8_t { Free = 0, Loading = 1, Ready = 2 };
    struct Slot {
        std::vector<uint8_t> buf;
        uint32_t page_idx{UINT32_MAX};
        SlotState state{SlotState::Free};
        KvpgReadStatus status{KvpgReadStatus::Ok};
        std::string why;
    };
    std::vector<Slot> slots;
    try {
        slots.resize(ring_n);
        for (auto& s : slots) s.buf.resize(static_cast<size_t>(page_bytes));
    } catch (const std::bad_alloc&) {
        // Under tight RAM, fall back to the already-allocated single-page serial buffer instead of aborting restore.
        slots.clear();
        return stream_external_pages_serial(pdir, page_bytes, ext_hashes, fallback_buf, consumer_fn, err);
    }

    std::mutex mu;
    std::condition_variable cv_free, cv_ready;
    uint32_t next_issue = 0u;
    bool stop = false;

    auto worker_fn = [&]() {
        while (true) {
            uint32_t p = 0u;
            size_t si = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_free.wait(lk, [&]() {
                    return stop || next_issue >= total || slots[next_issue % ring_n].state == SlotState::Free;
                });
                if (stop || next_issue >= total) return;
                p = next_issue++;
                si = p % ring_n;
                slots[si].state = SlotState::Loading;
                slots[si].page_idx = p;
                slots[si].status = KvpgReadStatus::Ok;
                slots[si].why.clear();
            }
            std::string why;
            KvpgReadStatus st = KvpgReadStatus::TransientIo;
            try {
                const std::string pg_path = format_kvpg_path(pdir, ext_hashes[p], page_bytes);
                st = read_and_verify_kvpg_file(pg_path, slots[si].buf.data(), page_bytes, ext_hashes[p], why);
            } catch (const std::exception& ex) {
                st = KvpgReadStatus::TransientIo;
                why = std::string("prefetch worker exception: ") + ex.what();
            } catch (...) {
                st = KvpgReadStatus::TransientIo;
                why = "prefetch worker unknown exception";
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                slots[si].status = st;
                slots[si].why = std::move(why);
                slots[si].state = SlotState::Ready;
            }
            cv_ready.notify_all();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers);
    try {
        for (uint32_t w = 0u; w < workers; ++w) threads.emplace_back(worker_fn);
    } catch (...) {
        if (threads.empty()) {
            // Failed to spawn even one worker thread: fall back cleanly to serial I/O on caller thread.
            return stream_external_pages_serial(pdir, page_bytes, ext_hashes, fallback_buf, consumer_fn, err);
        }
        // At least one worker started; proceed cleanly with the workers that did spawn.
    }

    struct JoinGuard {
        std::vector<std::thread>& th;
        std::mutex& mtx;
        std::condition_variable& cvf;
        bool& stop_flag;
        ~JoinGuard() {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop_flag = true;
            }
            cvf.notify_all();
            for (auto& t : th) {
                if (t.joinable()) t.join();
            }
        }
    } join_guard{threads, mu, cv_free, stop};

    for (uint32_t p = 0u; p < total; ++p) {
        Slot* s = &slots[p % ring_n];
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_ready.wait(lk, [&]() { return (s->state == SlotState::Ready && s->page_idx == p) || stop; });
            if (stop || s->state != SlotState::Ready || s->page_idx != p) {
                stop = true;
                lk.unlock();
                cv_free.notify_all();
                res.ok = false;
                res.status = KvpgReadStatus::TransientIo;
                res.failed_page = p;
                res.why = "prefetch interrupted before page became ready";
                return res;
            }
            if (s->status != KvpgReadStatus::Ok) {
                res.ok = false;
                res.status = s->status;
                res.failed_page = p;
                res.why = std::move(s->why);
                s->state = SlotState::Free;
                s->page_idx = UINT32_MAX;
                stop = true;
                lk.unlock();
                cv_free.notify_all();
                return res;
            }
        }
        // Exclusive consumer ownership: state stays Ready so no worker can reclaim s until we set Free.
        const bool c_ok = !consumer_fn || consumer_fn(p, s->buf.data(), page_bytes, err);
        {
            std::lock_guard<std::mutex> lk(mu);
            s->state = SlotState::Free;
            s->page_idx = UINT32_MAX;
            if (!c_ok) stop = true;
        }
        cv_free.notify_all();
        if (!c_ok) {
            res.ok = false;
            res.consumer_failed = true;
            res.failed_page = p;
            return res;
        }
    }
    res.ok = true;
    return res;
}

}  // namespace

bool DiskPrefixCache::load_file_streaming(const std::string& path,
                                          const PreparePagesFn& prepare_fn,
                                          const PageConsumerFn& consumer_fn,
                                          DiskCheckpointHeaderInfo& out_info,
                                          std::string& err,
                                          bool delete_if_corrupt,
                                          bool* out_transient_error) {
    out_info = DiskCheckpointHeaderInfo{};
    if (out_transient_error) *out_transient_error = false;
    uint64_t fsz = 0;
    int64_t mtime_ns = 0;
    const FileStatResult sr = stat_regular_file(path, fsz, mtime_ns);
    if (sr == FileStatResult::TransientError) {
        if (out_transient_error) *out_transient_error = true;
        err = "cannot stat checkpoint file: " + path;
        return false;
    }
    if (sr != FileStatResult::Ok) {
        err = "checkpoint file not found: " + path;
        return false;
    }

    auto fail_corrupt = [&](const std::string& why) {
        if (delete_if_corrupt) {
            std::error_code rec;
            std::filesystem::remove(path, rec);
            ++corrupt_deleted_;
        }
        err = "corrupt checkpoint (" + why + "): " + path;
        return false;
    };

    if (fsz < sizeof(DiskCheckpointHeader)) {
        return fail_corrupt("file smaller than header");
    }

    DiskCheckpointHeader h{};
    DiskCheckpointHeaderInfo info{};
    uint64_t tok_bytes = 0;
    std::vector<uint64_t> ext_hashes;
    FastHash64 ph(0x2545F4914F6CDD1Dull);
    const std::string pdir = !opts_.dir.empty()
                                 ? pages_dir()
                                 : (std::filesystem::path(path).parent_path() / "pages").string();

    auto precheck_ext_pages_stat = [&](std::string& pwhy) -> KvpgReadStatus {
        for (uint64_t eh : ext_hashes) {
            uint64_t pgsz = 0;
            int64_t pg_mtime = 0;
            const std::string pg_path = format_kvpg_path(pdir, eh, h.kv_page_bytes);
            const FileStatResult psr = stat_regular_file(pg_path, pgsz, pg_mtime);
            if (psr == FileStatResult::Missing) {
                pwhy = "missing kvpg page";
                return KvpgReadStatus::Missing;
            }
            if (psr == FileStatResult::TransientError) {
                pwhy = "cannot stat kvpg page";
                return KvpgReadStatus::TransientIo;
            }
            if (psr == FileStatResult::NotRegular || pgsz != h.kv_page_bytes) {
                if (delete_if_corrupt) {
                    std::error_code rec;
                    std::filesystem::remove(pg_path, rec);
                }
                pwhy = "truncated or mismatched kvpg page size";
                return KvpgReadStatus::Corrupt;
            }
        }
        return KvpgReadStatus::Ok;
    };

#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int saved_errno = errno;
        if (out_transient_error && saved_errno != ENOENT && saved_errno != ENOTDIR) {
            *out_transient_error = true;
        }
        err = "cannot open " + path + ": " + errno_str();
        return false;
    }
    auto close_fd = [&]() { ::close(fd); };
    if (!pread_full(fd, &h, sizeof(h), 0)) {
        close_fd();
        return fail_corrupt("unreadable header");
    }
    std::string why;
    if (!validate_header_structure(h, fsz, why)) {
        close_fd();
        return fail_corrupt(why);
    }
    if (!header_matches_context(h, ctx_, why)) {
        close_fd();
        err = "checkpoint context mismatch (" + why + "): " + path;
        return false;
    }

    tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
    const uint64_t hash_table_bytes = static_cast<uint64_t>(h.external_kv_pages) * sizeof(uint64_t);
    info.tokens.resize(h.token_count);
    info.pos = h.pos;
    info.prev_tok1 = h.prev_tok1;
    info.prev_tok2 = h.prev_tok2;
    info.state_bytes.resize(static_cast<size_t>(h.state_bytes));
    info.dflash_ring_bytes.resize(static_cast<size_t>(h.dflash_ring_bytes));
    info.kv_pages = h.kv_pages;
    info.kv_page_bytes = h.kv_page_bytes;
    ext_hashes.resize(h.external_kv_pages);

    uint64_t off = sizeof(DiskCheckpointHeader);
    if (!pread_full(fd, info.tokens.data(), tok_bytes, off)) {
        close_fd();
        return fail_corrupt("tokens read failed");
    }
    off += tok_bytes;
    if (hash_token_prefix(info.tokens.data(), info.tokens.size()) != h.token_prefix_hash) {
        close_fd();
        return fail_corrupt("token prefix hash mismatch");
    }
    if (h.state_bytes > 0) {
        if (!pread_full(fd, info.state_bytes.data(), h.state_bytes, off)) {
            close_fd();
            return fail_corrupt("state read failed");
        }
        off += h.state_bytes;
    }
    if (h.dflash_ring_bytes > 0) {
        if (!pread_full(fd, info.dflash_ring_bytes.data(), h.dflash_ring_bytes, off)) {
            close_fd();
            return fail_corrupt("dflash ring read failed");
        }
        off += h.dflash_ring_bytes;
    }
    if (h.external_kv_pages > 0) {
        if (!pread_full(fd, ext_hashes.data(), hash_table_bytes, off)) {
            close_fd();
            return fail_corrupt("page hashes read failed");
        }
        off += hash_table_bytes;
    }

    ph.update(info.tokens.data(), tok_bytes);
    if (!info.state_bytes.empty()) ph.update(info.state_bytes.data(), info.state_bytes.size());
    if (!info.dflash_ring_bytes.empty()) ph.update(info.dflash_ring_bytes.data(), info.dflash_ring_bytes.size());
    if (!ext_hashes.empty()) ph.update(ext_hashes.data(), ext_hashes.size() * sizeof(uint64_t));

    // Verify full manifest payload checksum (including any inline KV pages) BEFORE calling prepare_fn/consumer_fn!
    std::vector<uint8_t> page_buf;
    if (h.kv_pages > 0) {
        page_buf.resize(static_cast<size_t>(h.kv_page_bytes));
    }
    const uint64_t inline_start_off = off;
    std::vector<uint8_t> single_inline_buf;
    if (h.inline_kv_pages > 0) {
        for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
            if (!pread_full(fd, page_buf.data(), h.kv_page_bytes, off)) {
                close_fd();
                return fail_corrupt("inline kv page read failed");
            }
            off += h.kv_page_bytes;
            ph.update(page_buf.data(), static_cast<size_t>(h.kv_page_bytes));
            if (h.inline_kv_pages == 1u) {
                single_inline_buf = page_buf;
            }
        }
    }
    if (ph.finish() != h.payload_checksum) {
        close_fd();
        return fail_corrupt("payload checksum mismatch");
    }
    {
        std::string pwhy;
        const KvpgReadStatus pst = precheck_ext_pages_stat(pwhy);
        if (pst != KvpgReadStatus::Ok) {
            close_fd();
            if (pst == KvpgReadStatus::TransientIo) {
                if (out_transient_error) *out_transient_error = true;
                err = pwhy;
                return false;
            }
            return fail_corrupt(pwhy);
        }
    }

    if (prepare_fn && !prepare_fn(info, err)) {
        close_fd();
        return false;
    }

    {
        const auto pfr =
            stream_external_pages_prefetch(pdir, h.kv_page_bytes, ext_hashes, 4u, page_buf, consumer_fn, err);
        if (!pfr.ok) {
            close_fd();
            if (pfr.consumer_failed) return false;
            if (pfr.status == KvpgReadStatus::Corrupt) {
                if (delete_if_corrupt) {
                    std::error_code rec;
                    std::filesystem::remove(format_kvpg_path(pdir, ext_hashes[pfr.failed_page], h.kv_page_bytes), rec);
                }
                return fail_corrupt(pfr.why);
            }
            if (pfr.status == KvpgReadStatus::Missing) {
                return fail_corrupt(pfr.why);
            }
            // Transient open/stat/read failure or internal error: fail this restore, NEVER delete the manifest.
            if (out_transient_error) *out_transient_error = true;
            err = pfr.why.empty() ? "external page prefetch read failed" : pfr.why;
            return false;
        }
    }
    if (h.inline_kv_pages == 1u) {
        if (consumer_fn && !consumer_fn(h.external_kv_pages, single_inline_buf.data(), h.kv_page_bytes, err)) {
            close_fd();
            return false;
        }
    } else if (h.inline_kv_pages > 1u) {
        uint64_t ioff = inline_start_off;
        for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
            if (!pread_full(fd, page_buf.data(), h.kv_page_bytes, ioff)) {
                close_fd();
                return fail_corrupt("inline kv page read failed");
            }
            ioff += h.kv_page_bytes;
            if (consumer_fn && !consumer_fn(h.external_kv_pages + i, page_buf.data(), h.kv_page_bytes, err)) {
                close_fd();
                return false;
            }
        }
    }
    close_fd();
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        uint64_t tmp_sz = 0;
        int64_t tmp_mt = 0;
        if (out_transient_error && stat_regular_file(path, tmp_sz, tmp_mt) != FileStatResult::Missing) {
            *out_transient_error = true;
        }
        err = "cannot open " + path;
        return false;
    }
    ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!ifs) {
        ifs.close();
        return fail_corrupt("unreadable header");
    }
    std::string why;
    if (!validate_header_structure(h, fsz, why)) {
        ifs.close();
        return fail_corrupt(why);
    }
    if (!header_matches_context(h, ctx_, why)) {
        ifs.close();
        err = "checkpoint context mismatch (" + why + "): " + path;
        return false;
    }

    tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
    const uint64_t hash_table_bytes = static_cast<uint64_t>(h.external_kv_pages) * sizeof(uint64_t);
    info.tokens.resize(h.token_count);
    info.pos = h.pos;
    info.prev_tok1 = h.prev_tok1;
    info.prev_tok2 = h.prev_tok2;
    info.state_bytes.resize(static_cast<size_t>(h.state_bytes));
    info.dflash_ring_bytes.resize(static_cast<size_t>(h.dflash_ring_bytes));
    info.kv_pages = h.kv_pages;
    info.kv_page_bytes = h.kv_page_bytes;
    ext_hashes.resize(h.external_kv_pages);

    ifs.read(reinterpret_cast<char*>(info.tokens.data()), static_cast<std::streamsize>(tok_bytes));
    if (!ifs) {
        ifs.close();
        return fail_corrupt("tokens read failed");
    }
    if (hash_token_prefix(info.tokens.data(), info.tokens.size()) != h.token_prefix_hash) {
        ifs.close();
        return fail_corrupt("token prefix hash mismatch");
    }
    if (h.state_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(info.state_bytes.data()), static_cast<std::streamsize>(h.state_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("state read failed");
        }
    }
    if (h.dflash_ring_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(info.dflash_ring_bytes.data()),
                 static_cast<std::streamsize>(h.dflash_ring_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("dflash ring read failed");
        }
    }
    if (h.external_kv_pages > 0) {
        ifs.read(reinterpret_cast<char*>(ext_hashes.data()), static_cast<std::streamsize>(hash_table_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("page hashes read failed");
        }
    }

    ph.update(info.tokens.data(), tok_bytes);
    if (!info.state_bytes.empty()) ph.update(info.state_bytes.data(), info.state_bytes.size());
    if (!info.dflash_ring_bytes.empty()) ph.update(info.dflash_ring_bytes.data(), info.dflash_ring_bytes.size());
    if (!ext_hashes.empty()) ph.update(ext_hashes.data(), ext_hashes.size() * sizeof(uint64_t));

    // Verify full manifest payload checksum (including any inline KV pages) BEFORE calling prepare_fn/consumer_fn!
    std::vector<uint8_t> page_buf;
    if (h.kv_pages > 0) {
        page_buf.resize(static_cast<size_t>(h.kv_page_bytes));
    }
    const std::streampos inline_start_pos = ifs.tellg();
    std::vector<uint8_t> single_inline_buf;
    if (h.inline_kv_pages > 0) {
        for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
            ifs.read(reinterpret_cast<char*>(page_buf.data()), static_cast<std::streamsize>(h.kv_page_bytes));
            if (!ifs) {
                ifs.close();
                return fail_corrupt("inline kv page read failed");
            }
            ph.update(page_buf.data(), static_cast<size_t>(h.kv_page_bytes));
            if (h.inline_kv_pages == 1u) {
                single_inline_buf = page_buf;
            }
        }
    }
    if (ph.finish() != h.payload_checksum) {
        ifs.close();
        return fail_corrupt("payload checksum mismatch");
    }
    {
        std::string pwhy;
        const KvpgReadStatus pst = precheck_ext_pages_stat(pwhy);
        if (pst != KvpgReadStatus::Ok) {
            ifs.close();
            if (pst == KvpgReadStatus::TransientIo) {
                if (out_transient_error) *out_transient_error = true;
                err = pwhy;
                return false;
            }
            return fail_corrupt(pwhy);
        }
    }

    if (prepare_fn && !prepare_fn(info, err)) {
        ifs.close();
        return false;
    }

    {
        const auto pfr =
            stream_external_pages_prefetch(pdir, h.kv_page_bytes, ext_hashes, 4u, page_buf, consumer_fn, err);
        if (!pfr.ok) {
            ifs.close();
            if (pfr.consumer_failed) return false;
            if (pfr.status == KvpgReadStatus::Corrupt) {
                if (delete_if_corrupt) {
                    std::error_code rec;
                    std::filesystem::remove(format_kvpg_path(pdir, ext_hashes[pfr.failed_page], h.kv_page_bytes), rec);
                }
                return fail_corrupt(pfr.why);
            }
            if (pfr.status == KvpgReadStatus::Missing) {
                return fail_corrupt(pfr.why);
            }
            // Transient open/stat/read failure or internal error: fail this restore, NEVER delete the manifest.
            if (out_transient_error) *out_transient_error = true;
            err = pfr.why.empty() ? "external page prefetch read failed" : pfr.why;
            return false;
        }
    }
    if (h.inline_kv_pages == 1u) {
        if (consumer_fn && !consumer_fn(h.external_kv_pages, single_inline_buf.data(), h.kv_page_bytes, err)) {
            ifs.close();
            return false;
        }
    } else if (h.inline_kv_pages > 1u) {
        ifs.seekg(inline_start_pos);
        for (uint32_t i = 0; i < h.inline_kv_pages; ++i) {
            ifs.read(reinterpret_cast<char*>(page_buf.data()), static_cast<std::streamsize>(h.kv_page_bytes));
            if (!ifs) {
                ifs.close();
                return fail_corrupt("inline kv page read failed");
            }
            if (consumer_fn && !consumer_fn(h.external_kv_pages + i, page_buf.data(), h.kv_page_bytes, err)) {
                ifs.close();
                return false;
            }
        }
    }
    ifs.close();
#endif

    out_info = std::move(info);
    return true;
}

bool DiskPrefixCache::load_longest_prefix_streaming(const std::vector<int32_t>& prompt,
                                                    bool allow_exact,
                                                    const PreparePagesFn& prepare_fn,
                                                    const PageConsumerFn& consumer_fn,
                                                    DiskCheckpointHeaderInfo& out_info,
                                                    std::string& err,
                                                    uint64_t* out_file_bytes) {
    out_info = DiskCheckpointHeaderInfo{};
    if (out_file_bytes) *out_file_bytes = 0;
    if (!enabled_ || prompt.empty()) return false;

    while (true) {
        size_t best_idx = entries_.size();
        size_t best_len = 0;
        uint64_t best_seq = 0;

        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (!e.matches_ctx || e.tokens.empty()) continue;
            const size_t n = e.tokens.size();
            if (n > prompt.size() || (!allow_exact && n == prompt.size())) continue;
            if (n < best_len || (n == best_len && e.lru_seq <= best_seq)) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
                best_idx = i;
                best_len = n;
                best_seq = e.lru_seq;
            }
        }
        if (best_idx >= entries_.size()) return false;

        std::string load_err;
        const std::string cand_path = entries_[best_idx].path;
        const uint64_t cand_logical_bytes = entries_[best_idx].logical_bytes;
        bool cb_failed = false;
        auto wrapped_prepare = [&](const DiskCheckpointHeaderInfo& info, std::string& perr) -> bool {
            if (prepare_fn && !prepare_fn(info, perr)) {
                cb_failed = true;
                return false;
            }
            return true;
        };
        auto wrapped_consumer = [&](uint32_t p, const uint8_t* src, uint64_t pbytes, std::string& cerr) -> bool {
            if (consumer_fn && !consumer_fn(p, src, pbytes, cerr)) {
                cb_failed = true;
                return false;
            }
            return true;
        };
        bool transient_err = false;
        if (load_file_streaming(cand_path, wrapped_prepare, wrapped_consumer, out_info, load_err,
                                /*delete_if_corrupt=*/true, &transient_err)) {
            if (out_info.tokens == entries_[best_idx].tokens) {
                entries_[best_idx].lru_seq = ++lru_seq_;
                touch_file_mtime(cand_path);
                ++hits_;
                if (out_file_bytes) *out_file_bytes = cand_logical_bytes;
                return true;
            }
            out_info = DiskCheckpointHeaderInfo{};
        } else if (cb_failed || transient_err) {
            // Consumer failure or transient OS/I/O error: preserve manifest, index entry, and page refs.
            err = load_err;
            return false;
        }

        // File or referenced .kvpg was corrupted, deleted externally, or mismatched -> drop stale index entry & GC orphans!
        remove_entry_at(best_idx, /*unlink_file=*/false);
        err = load_err;
    }
}

bool DiskPrefixCache::load_longest_prefix(const std::vector<int32_t>& prompt,
                                          bool allow_exact,
                                          std::unique_ptr<PrefixCheckpoint>& out_cp,
                                          std::string& err,
                                          uint64_t* out_file_bytes) {
    out_cp.reset();
    if (out_file_bytes) *out_file_bytes = 0;
    if (!enabled_ || prompt.empty()) return false;

    while (true) {
        size_t best_idx = entries_.size();
        size_t best_len = 0;
        uint64_t best_seq = 0;

        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (!e.matches_ctx || e.tokens.empty()) continue;
            const size_t n = e.tokens.size();
            if (n > prompt.size() || (!allow_exact && n == prompt.size())) continue;
            if (n < best_len || (n == best_len && e.lru_seq <= best_seq)) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
                best_idx = i;
                best_len = n;
                best_seq = e.lru_seq;
            }
        }
        if (best_idx >= entries_.size()) return false;

        std::string load_err;
        const std::string cand_path = entries_[best_idx].path;
        const uint64_t cand_logical_bytes = entries_[best_idx].logical_bytes;
        bool transient_err = false;
        if (load_file(cand_path, out_cp, load_err, /*delete_if_corrupt=*/true, &transient_err)) {
            if (out_cp && out_cp->tokens == entries_[best_idx].tokens) {
                entries_[best_idx].lru_seq = ++lru_seq_;
                touch_file_mtime(cand_path);
                ++hits_;
                if (out_file_bytes) *out_file_bytes = cand_logical_bytes;
                return true;
            }
            out_cp.reset();
        } else if (transient_err) {
            // Transient OS/I/O error: preserve manifest, index entry, and page refs.
            err = load_err;
            return false;
        }

        // File or referenced .kvpg was corrupted, deleted externally, or mismatched -> drop stale index entry & GC orphans!
        remove_entry_at(best_idx, /*unlink_file=*/false);
        err = load_err;
    }
}

uint32_t DiskPrefixCache::matching_checkpoint_count() const {
    uint32_t count = 0;
    for (const auto& e : entries_) {
        if (e.matches_ctx) ++count;
    }
    return count;
}

void DiskPrefixCache::fill_stats(RadixCacheStats& st) const {
    st.disk_enabled = enabled_;
    st.disk_checkpoints = matching_checkpoint_count();
    st.disk_bytes = total_disk_bytes_;
    st.disk_budget_bytes = opts_.disk_budget_bytes;
    st.disk_saves = saves_;
    st.disk_hits = hits_;
    st.disk_evictions = evictions_;
    st.disk_corrupt_deleted = corrupt_deleted_;
    st.disk_skipped_low_space = skipped_low_space_;
}

bool flush_radix_leaves_to_disk(const RadixPrefixCache& radix,
                                DiskPrefixCache& disk,
                                std::string& err,
                                uint32_t* out_flushed,
                                bool prune_superseded_ancestors) {
    if (out_flushed) *out_flushed = 0u;
    if (!disk.enabled()) return true;

    const auto leaves = radix.collect_leaf_checkpoints();
    uint32_t flushed = 0u;
    bool all_ok = true;
    std::string first_err;

    for (const PrefixCheckpoint* leaf : leaves) {
        if (!leaf || leaf->tokens.size() < disk.min_persist_tokens()) continue;
        if (disk.has_exact_or_longer_descendant(leaf->tokens)) continue;

        bool saved = false;
        std::string serr;
        if (!disk.save(*leaf, serr, &saved)) {
            if (all_ok) first_err = serr;
            all_ok = false;
            continue;
        }
        if (saved) {
            ++flushed;
            if (prune_superseded_ancestors) {
                (void) disk.prune_superseded_ancestors(leaf->tokens);
            }
        }
    }

    if (out_flushed) *out_flushed = flushed;
    if (!all_ok) {
        err = first_err;
        return false;
    }
    return true;
}

bool persist_evicted_ram_leaf(const PrefixCheckpoint& evicted,
                              bool is_leaf,
                              const std::vector<int32_t>* pending_tokens,
                              DiskPrefixCache& disk,
                              std::string& err,
                              bool* out_saved) {
    if (out_saved) *out_saved = false;
    if (!disk.enabled()) return true;
    if (evicted.tokens.size() < disk.min_persist_tokens()) return true;
    if (disk.is_protected_prompt(evicted.tokens)) {
        if (disk.touch_if_present(evicted.tokens)) return true;
    } else {
        if (!is_leaf || (pending_tokens && is_strict_token_prefix(evicted.tokens, *pending_tokens))) return true;
        if (disk.has_exact_or_longer_descendant(evicted.tokens)) return true;
    }
    bool saved = false;
    if (!disk.save(evicted, err, &saved)) {
        return false;
    }
    if (saved) {
        (void) disk.prune_superseded_ancestors(evicted.tokens);
        if (out_saved) *out_saved = true;
    }
    return true;
}

bool should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode mode,
                                         bool force_flush,
                                         bool has_prev_save,
                                         uint32_t cur_tokens,
                                         uint32_t prev_tokens,
                                         int64_t elapsed_sec,
                                         uint32_t min_new_tokens,
                                         int64_t min_interval_sec) {
    if (mode == DiskPrefixCacheWriteMode::Eager || force_flush) return false;
    if (!has_prev_save) return false;
    const uint32_t new_tokens = (cur_tokens >= prev_tokens) ? (cur_tokens - prev_tokens) : cur_tokens;
    return (new_tokens < min_new_tokens) || (elapsed_sec < min_interval_sec);
}

}  // namespace extensa
