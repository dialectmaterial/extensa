#include "extensa/core/disk_prefix_cache.hpp"

#include "extensa/core/detail/cache_paths.hpp"
#include "disk_prefix_prefetch.hpp"
#include "extensa/core/os_compat.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <unordered_set>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa {

using namespace disk_prefix_format;
using namespace os_compat;
using compat::current_pid;
using disk_prefix_prefetch::ExternalPrefetchResult;
using disk_prefix_prefetch::stream_external_pages_prefetch;

namespace {

bool is_strict_token_prefix(const std::vector<int32_t>& shorter, const std::vector<int32_t>& longer) {
    return !shorter.empty() && shorter.size() < longer.size() &&
           std::equal(shorter.begin(), shorter.end(), longer.begin());
}

bool has_filename_suffix(const std::string& name, const char* suffix, size_t suffix_len) {
    return name.size() > suffix_len &&
           name.compare(name.size() - suffix_len, suffix_len, suffix, suffix_len) == 0;
}

bool is_recognized_root_cache_filename(const std::string& name) {
    if (name.find(".tmp.") != std::string::npos) return false;
    return has_filename_suffix(name, ".ecpk", 5u) || has_filename_suffix(name, ".exlg", 5u);
}

bool is_recognized_page_cache_filename(const std::string& name) {
    if (name.find(".tmp.") != std::string::npos) return false;
    return has_filename_suffix(name, ".kvpg", 5u);
}

}  // namespace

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

void DiskPrefixCache::track_prompt(const std::vector<int32_t>& tokens) {
    if (!enabled_ || tokens.empty() || tokens.size() < opts_.min_persist_tokens) return;
    // Push the old committed prompt to the ring buffer before rotating.
    if (!committed_prompt_.empty() && committed_prompt_ != tokens) {
        push_recent_prompt(committed_prompt_);
    }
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
        // Push the old committed prompt to the ring buffer before rotating.
        if (!committed_prompt_.empty() && committed_prompt_ != tokens) {
            push_recent_prompt(committed_prompt_);
        }
        committed_prompt_ = std::move(pending_prompt_);
        pending_prompt_.clear();
    }
}

void DiskPrefixCache::drop_pending_prompt(const std::vector<int32_t>& tokens) {
    if (!pending_prompt_.empty() && pending_prompt_ == tokens) pending_prompt_.clear();
}

void DiskPrefixCache::push_recent_prompt(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    // Dedup: erase any existing entry with the same tokens.
    recent_prompts_.erase(
        std::remove(recent_prompts_.begin(), recent_prompts_.end(), tokens),
        recent_prompts_.end());
    // Push front.
    recent_prompts_.push_front(tokens);
    // Hard cap at 8 recent prompts.
    if (recent_prompts_.size() > 8) recent_prompts_.pop_back();
    trim_ring_to_budget();
}

void DiskPrefixCache::trim_ring_to_budget() {
    // Budget-aware trim: ring members are protected from LRU eviction, so their persisted bytes count
    // toward the non-evictable floor in retained_floor_bytes(). Bound the ring's own floor to half the
    // disk budget so protecting recent prompts can never starve new saves under a tight budget. Members
    // without a persisted entry occupy no disk space and contribute nothing, so they are never trimmed.
    const uint64_t ring_cap = opts_.disk_budget_bytes / 2;
    while (!recent_prompts_.empty() && ring_floor_bytes() > ring_cap) {
        recent_prompts_.pop_back();
    }
}

bool DiskPrefixCache::is_protected_prompt(const std::vector<int32_t>& tokens) const {
    if (tokens.empty()) return false;
    if (tokens == committed_prompt_ || tokens == pending_prompt_) return true;
    // Check the ring buffer.
    return std::find(recent_prompts_.begin(), recent_prompts_.end(), tokens) != recent_prompts_.end();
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

uint64_t DiskPrefixCache::ring_floor_bytes() const {
    uint64_t bytes = 0;
    std::unordered_set<PageKey, PageKeyHash> pages;
    const auto add_page = [&](const PageKey& k) {
        if (pages.insert(k).second) (void) checked_add_u64(bytes, k.bytes, bytes);
    };
    for (const auto& tokens : recent_prompts_) {
        for (const auto& e : entries_) {
            if (e.matches_ctx && e.tokens == tokens) {
                (void) checked_add_u64(bytes, e.file_size, bytes);
                for (const auto& k : e.page_keys) add_page(k);
                break;
            }
        }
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

bool DiskPrefixCache::clear_directory_recognized_files(const std::string& dir,
                                                       std::string& err,
                                                       uint64_t* out_pages_removed) {
    if (out_pages_removed) *out_pages_removed = 0u;
    if (dir.empty()) return true;
    namespace fs = std::filesystem;
    const std::string check_dir = extensa::os_compat::strip_trailing_path_separators(dir);

    std::error_code dir_ec;
    const auto dir_st = fs::symlink_status(check_dir, dir_ec);
    if (dir_ec) {
        if (dir_ec == std::errc::no_such_file_or_directory || dir_ec == std::errc::not_a_directory) {
            return true;
        }
        err = "failed to inspect disk prefix cache directory '" + dir + "': " + dir_ec.message();
        return false;
    }
    if (dir_st.type() == fs::file_type::not_found) return true;
    if (fs::is_symlink(dir_st)) {
        err = "refusing to clear symlinked disk prefix cache directory '" + dir + "'";
        return false;
    }
    if (!fs::is_directory(dir_st)) {
        err = "disk prefix cache path '" + dir + "' is not a directory";
        return false;
    }

    // Validate pages/ BEFORE deleting anything so a redirected symlink fails closed with zero deletions.
    const fs::path pdir = fs::path(check_dir) / "pages";
    std::error_code pst_ec;
    const auto pdir_st = fs::symlink_status(pdir, pst_ec);
    if (pst_ec && pst_ec != std::errc::no_such_file_or_directory && pst_ec != std::errc::not_a_directory) {
        err = "failed to inspect disk prefix cache pages directory '" + pdir.string() + "': " + pst_ec.message();
        return false;
    }
    const bool has_pdir = (!pst_ec && pdir_st.type() != fs::file_type::not_found);
    if (has_pdir) {
        if (fs::is_symlink(pdir_st)) {
            err = "refusing to clear symlinked disk prefix cache pages directory '" + pdir.string() + "'";
            return false;
        }
        if (!fs::is_directory(pdir_st)) {
            err = "disk prefix cache pages path '" + pdir.string() + "' is not a directory";
            return false;
        }
    }

    // Delete strictly recognized root cache files (.ecpk, .exlg); preserve all unrelated files.
    std::error_code it_ec;
    for (const auto& ent : fs::directory_iterator(check_dir, it_ec)) {
        if (it_ec) break;
        std::error_code st_ec;
        const auto est = ent.symlink_status(st_ec);
        if (st_ec) {
            err = "failed to stat disk prefix cache entry '" + ent.path().string() + "': " + st_ec.message();
            return false;
        }
        if (!fs::is_regular_file(est)) continue;
        const std::string name = ent.path().filename().string();
        if (!is_recognized_root_cache_filename(name)) continue;
        std::error_code rm_ec;
        fs::remove(ent.path(), rm_ec);
        if (rm_ec) {
            err = "failed to remove disk prefix cache file '" + ent.path().string() + "': " + rm_ec.message();
            return false;
        }
    }
    if (it_ec) {
        err = "failed to iterate disk prefix cache directory '" + dir + "': " + it_ec.message();
        return false;
    }

    // Delete strictly recognized page cache files (.kvpg) inside non-symlink pages/.
    if (has_pdir) {
        std::error_code pit_ec;
        for (const auto& ent : fs::directory_iterator(pdir, pit_ec)) {
            if (pit_ec) break;
            std::error_code st_ec;
            const auto est = ent.symlink_status(st_ec);
            if (st_ec) {
                err = "failed to stat disk prefix cache page '" + ent.path().string() + "': " + st_ec.message();
                return false;
            }
            if (!fs::is_regular_file(est)) continue;
            const std::string name = ent.path().filename().string();
            if (!is_recognized_page_cache_filename(name)) continue;
            std::error_code rm_ec;
            const bool removed = fs::remove(ent.path(), rm_ec);
            if (rm_ec) {
                err = "failed to remove disk prefix cache page '" + ent.path().string() + "': " + rm_ec.message();
                return false;
            }
            if (removed && out_pages_removed) {
                ++(*out_pages_removed);
            }
        }
        if (pit_ec) {
            err = "failed to iterate disk prefix cache pages directory '" + pdir.string() + "': " + pit_ec.message();
            return false;
        }
    }

    // Residual verification pass: confirm no recognized cache files remain under dir or dir/pages.
    std::error_code vit_ec;
    for (const auto& ent : fs::directory_iterator(check_dir, vit_ec)) {
        if (vit_ec) break;
        std::error_code st_ec;
        const auto est = ent.symlink_status(st_ec);
        if (st_ec) {
            err = "failed to verify disk prefix cache entry '" + ent.path().string() + "': " + st_ec.message();
            return false;
        }
        if (!fs::is_regular_file(est)) continue;
        if (is_recognized_root_cache_filename(ent.path().filename().string())) {
            err = "disk prefix cache residual file remains after clear: " + ent.path().string();
            return false;
        }
    }
    if (vit_ec) {
        err = "failed to verify disk prefix cache directory '" + dir + "': " + vit_ec.message();
        return false;
    }
    if (has_pdir) {
        std::error_code vpst_ec;
        const auto vpst = fs::symlink_status(pdir, vpst_ec);
        if (vpst_ec && vpst_ec != std::errc::no_such_file_or_directory && vpst_ec != std::errc::not_a_directory) {
            err = "failed to re-inspect disk prefix cache pages directory '" + pdir.string() + "': " + vpst_ec.message();
            return false;
        }
        if (!vpst_ec && vpst.type() != fs::file_type::not_found) {
            if (fs::is_symlink(vpst) || !fs::is_directory(vpst)) {
                err = "disk prefix cache pages directory changed unexpectedly during clear: " + pdir.string();
                return false;
            }
            std::error_code vpit_ec;
            for (const auto& ent : fs::directory_iterator(pdir, vpit_ec)) {
                if (vpit_ec) break;
                std::error_code st_ec;
                const auto est = ent.symlink_status(st_ec);
                if (st_ec) {
                    err = "failed to verify disk prefix cache page '" + ent.path().string() + "': " + st_ec.message();
                    return false;
                }
                if (!fs::is_regular_file(est)) continue;
                if (is_recognized_page_cache_filename(ent.path().filename().string())) {
                    err = "disk prefix cache residual page remains after clear: " + ent.path().string();
                    return false;
                }
            }
            if (vpit_ec) {
                err = "failed to verify disk prefix cache pages directory '" + pdir.string() + "': " + vpit_ec.message();
                return false;
            }
        }
    }
    return true;
}

bool DiskPrefixCache::clear(std::string* err) {
    if (!enabled_) return true;
    std::string local_err;
    uint64_t pages_removed = 0u;
    const bool ok = clear_directory_recognized_files(opts_.dir, local_err, &pages_removed);
    committed_prompt_.clear();
    pending_prompt_.clear();
    entries_.clear();
    page_refcounts_.clear();
    manifest_disk_bytes_ = 0;
    page_disk_bytes_ = 0;
    total_disk_bytes_ = 0;
    lru_seq_ = 0;
    pages_gc_deleted_ += pages_removed;
    if (!ok) {
        if (err) *err = std::move(local_err);
        return false;
    }
    return true;
}

void DiskPrefixCache::close() {
    committed_prompt_.clear();
    pending_prompt_.clear();
    recent_prompts_.clear();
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
    skipped_floor_blocked_ = 0;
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
#ifdef __linux__
    // Drop clean written pages from Linux page cache so lazy NVMe flushes never push kswapd on 32 GB hosts.
    if (key.bytes >= (1ull << 20)) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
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
    const std::string check_dir = extensa::os_compat::strip_trailing_path_separators(opts_.dir);
    {
        std::error_code dst_ec;
        const auto dst_st = fs::symlink_status(check_dir, dst_ec);
        if (dst_ec && dst_ec != std::errc::no_such_file_or_directory && dst_ec != std::errc::not_a_directory) {
            err = "cannot inspect prefix cache directory '" + opts_.dir + "': " + dst_ec.message();
            return false;
        }
        if (!dst_ec && dst_st.type() != fs::file_type::not_found) {
            if (fs::is_symlink(dst_st)) {
                err = "prefix cache directory '" + opts_.dir + "' must not be a symlink";
                return false;
            }
            if (!fs::is_directory(dst_st)) {
                err = "prefix cache path '" + opts_.dir + "' is not a directory";
                return false;
            }
        }
    }
    fs::create_directories(check_dir, ec);
    if (ec) {
        err = "cannot create prefix cache directory '" + opts_.dir + "': " + ec.message();
        return false;
    }
    const std::string pdir = pages_dir();
    {
        std::error_code pst_ec;
        const auto pst_st = fs::symlink_status(pdir, pst_ec);
        if (pst_ec && pst_ec != std::errc::no_such_file_or_directory && pst_ec != std::errc::not_a_directory) {
            err = "cannot inspect prefix cache pages directory '" + pdir + "': " + pst_ec.message();
            return false;
        }
        if (!pst_ec && pst_st.type() != fs::file_type::not_found) {
            if (fs::is_symlink(pst_st)) {
                err = "prefix cache pages directory '" + pdir + "' must not be a symlink";
                return false;
            }
            if (!fs::is_directory(pst_st)) {
                err = "prefix cache pages path '" + pdir + "' is not a directory";
                return false;
            }
        }
    }
    fs::create_directories(pdir, ec);
    if (ec) {
        err = "cannot create prefix cache pages directory '" + pdir + "': " + ec.message();
        return false;
    }
#ifndef _WIN32
    {
        struct stat dst{};
        if (::lstat(check_dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
            err = "prefix cache directory '" + opts_.dir + "' must be a directory owned by current user";
            return false;
        }
        struct stat pst{};
        if (::lstat(pdir.c_str(), &pst) != 0 || !S_ISDIR(pst.st_mode) || pst.st_uid != ::geteuid()) {
            err = "prefix cache pages directory '" + pdir + "' must be a directory owned by current user";
            return false;
        }
        (void) ::chmod(check_dir.c_str(), 0700);
        (void) ::chmod(pdir.c_str(), 0700);
        const std::string lock_path = (fs::path(check_dir) / ".extensa-cache.lock").string();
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
        const std::string lock_path = (fs::path(check_dir) / ".extensa-cache.lock").string();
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

    // Re-verify non-symlink directory invariants after lock acquisition before any cleanup or scan.
    {
        std::error_code dst_ec;
        const auto dst_st = fs::symlink_status(check_dir, dst_ec);
        if (dst_ec || fs::is_symlink(dst_st) || !fs::is_directory(dst_st)) {
            err = "prefix cache directory '" + opts_.dir + "' must be a non-symlink directory";
            close();
            return false;
        }
        std::error_code pst_ec;
        const auto pst_st = fs::symlink_status(pdir, pst_ec);
        if (pst_ec || fs::is_symlink(pst_st) || !fs::is_directory(pst_st)) {
            err = "prefix cache pages directory '" + pdir + "' must be a non-symlink directory";
            close();
            return false;
        }
    }

    static constexpr std::string_view kRootCacheTmpSuffixes[] = {".ecpk", ".exlg"};
    static constexpr std::string_view kPageCacheTmpSuffixes[] = {".kvpg"};
    remove_stale_tmp_files_in_dir(check_dir, kRootCacheTmpSuffixes);
    remove_stale_tmp_files_in_dir(pdir, kPageCacheTmpSuffixes);

    for (const auto& ent : fs::directory_iterator(opts_.dir, ec)) {
        std::error_code st_ec;
        const auto est = ent.symlink_status(st_ec);
        if (st_ec || !fs::is_regular_file(est)) continue;
        const std::string path = ent.path().string();
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos || !has_filename_suffix(name, ".ecpk", 5u)) continue;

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
    // Unrelated files inside pages/ are strictly preserved.
    for (const auto& ent : fs::directory_iterator(pdir, ec)) {
        std::error_code st_ec;
        const auto est = ent.symlink_status(st_ec);
        if (st_ec || !fs::is_regular_file(est)) continue;
        const std::string name = ent.path().filename().string();
        if (!is_recognized_page_cache_filename(name)) continue;  // skip .tmp.* and non-.kvpg files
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
        // Rotation-release: only committed/pending are protected here, NOT the ring buffer.
        const bool rotate_protected = !cand.tokens.empty() && (cand.tokens == committed_prompt_ || cand.tokens == pending_prompt_);
        if (!cand.matches_ctx || rotate_protected || !is_strict_token_prefix(cand.tokens, leaf_tokens)) {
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

    const DiskCheckpointMeta meta{&cp.tokens, cp.pos, cp.prev_tok1, cp.prev_tok2,
                                  &cp.state_bytes, &cp.dflash_ring_bytes, cp.kv_pages, page_bytes};
    auto hdr = make_checkpoint_header(meta, ctx_, external_pages);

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

    // never evict unrelated entries for a save that cannot fit beside the protected prompt anyway.
    uint64_t floor_total = 0;
    auto floor_blocked = [&]() {
        return !checked_add_u64(retained_floor_bytes(pinned_existing_keys, target_path), bytes_to_write_now, floor_total) ||
               floor_total > opts_.disk_budget_bytes;
    };
    if (floor_blocked()) {
        // Lazy-mode gap: ring members persisted after the last rotation (lazy prompts flush later) can
        // push the ring floor above the cap and keep saves floor-blocked until the next rotation.
        // Re-trim the oldest ring entries and re-check once before skipping.
        trim_ring_to_budget();
        if (floor_blocked()) {
            ++skipped_floor_blocked_;
            if (skipped_floor_blocked_ == 1) {
                std::fprintf(stderr,
                             "[extensa] prefix-cache: save skipped - protected floor %llu B + incoming %llu B exceeds "
                             "%llu B disk budget (recent-prompt ring may be pinning space); see disk_skipped_floor_blocked\n",
                             (unsigned long long) floor_total, (unsigned long long) bytes_to_write_now,
                             (unsigned long long) opts_.disk_budget_bytes);
            }
            return true;
        }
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
    finalize_checkpoint_header(hdr, ph);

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

    auto hdr = make_checkpoint_header(meta, ctx_, external_pages);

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

    // pages are hashed only while streaming, so estimate the final footprint before evicting anything.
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
    // logical_bytes <= budget above, so the page product cannot overflow.
    auto whole_checkpoint_fits = [&]() {
        uint64_t est = 0;
        return checked_add_u64(retained_floor_bytes({}, target_path),
                               needed_manifest_bytes + static_cast<uint64_t>(external_pages - shared_hint) * meta.kv_page_bytes,
                               est) &&
               est <= opts_.disk_budget_bytes;
    };
    bool may_evict = whole_checkpoint_fits();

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
            auto floor_blocked = [&]() {
                return !checked_add_u64(retained_floor_bytes(guard.pinned, target_path), extra_bytes, floor_total) ||
                       floor_total > opts_.disk_budget_bytes;
            };
            if (!may_evict || floor_blocked()) {
                // Lazy-mode gap: ring members persisted after the last rotation can push the ring floor
                // above the cap and keep streaming saves floor-blocked until the next rotation. Re-trim
                // the oldest ring entries and re-check once before skipping.
                trim_ring_to_budget();
                may_evict = whole_checkpoint_fits();
                if (!may_evict || floor_blocked()) {
                    ++skipped_floor_blocked_;
                    if (skipped_floor_blocked_ == 1) {
                        std::fprintf(stderr,
                                     "[extensa] prefix-cache: streaming save skipped - protected floor %llu B + step %llu B exceeds "
                                     "%llu B disk budget (recent-prompt ring may be pinning space); see disk_skipped_floor_blocked\n",
                                     (unsigned long long) floor_total, (unsigned long long) extra_bytes,
                                     (unsigned long long) opts_.disk_budget_bytes);
                    }
                    return false;
                }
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
    finalize_checkpoint_header(hdr, ph);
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
        finalize_checkpoint_header(hdr, ph);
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
    st.disk_skipped_floor_blocked = skipped_floor_blocked_;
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
