#pragma once

#include "extensa/core/io_uring_store.hpp"

#include <immintrin.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace extensa::models::qwen4_moe {

// Reads the experts that the next layer will probably need, while the current
// one waits for its own. Two threads take guesses from the GPU and read them to
// a few slots of host memory. Nothing depends on a guess: the caller reads
// itself what is not here. All public functions belong to one caller thread.
class ReadAhead {
public:
    static constexpr uint32_t kSlots = 16, kReaders = 2, kExperts = 256;
    static constexpr uint32_t kYielding = 1;  // reads to start at most while the caller reads too
    using Read = std::function<bool(IoUringStore& disk, uint32_t expert, uint8_t* to)>;

    // Guesses of one layer that the GPU is about to write: `count` rows of
    // `stride` words that start with `ranks` IDs, the most probable first.
    struct Guesses {
        const uint32_t* rows{nullptr};
        uint32_t count{0}, stride{0}, ranks{0};
        uint32_t absent{0};  // ID that stands in a row until the GPU writes it
        uint32_t base{0};    // number of the layer's first expert
        std::array<bool, kExperts> known{};  // experts that need no read
    };

    ~ReadAhead() { stop(); }

    bool start(const std::vector<std::string>& paths, uint8_t* memory, uint64_t slot_bytes, Read read, std::string& err) {
        stop();
        memory_ = memory;
        slot_bytes_ = slot_bytes;
        read_ = std::move(read);
        for (auto& r : readers_)
            if (!r.disk.init(paths, 16, false, err)) return false;
        queue_.reserve(kSlots);
        stopping_ = false;
        try {
            for (auto& r : readers_) r.thread = std::thread([this, &r] { run(r); });
        } catch (const std::exception& e) {
            err = e.what();
            stop();
            return false;
        }
        started_ = true;
        return true;
    }

    void stop() {
        {
            std::lock_guard hold(lock_);
            stopping_ = true;
            ++job_;
        }
        wake();
        for (auto& r : readers_)
            if (r.thread.joinable()) r.thread.join();
        for (auto& s : slots_) s.state = kFree;
        queue_.clear();
        next_.count = 0;
        started_ = false;
    }

    bool started() const { return started_; }
    uint8_t* data(uint32_t slot) const { return memory_ + slot * slot_bytes_; }
    uint64_t reads() const { return reads_; }

    void expect(const Guesses& guesses) {
        {
            std::lock_guard hold(lock_);
            next_ = guesses;
            ++job_;
        }
        wake();
    }

    // The slot that holds this expert or is receiving it, or -1. It belongs to
    // the caller until forget_taken().
    int32_t take(uint32_t expert) {
        std::lock_guard hold(lock_);
        for (uint32_t i = 0; i < kSlots; ++i) {
            Slot& s = slots_[i];
            const State state = s.state;
            if (s.expert != expert || s.taken || (state != kReading && state != kReady)) continue;
            s.taken = true;
            s.dropped = false;
            return int32_t(i);
        }
        return -1;
    }

    bool ready(uint32_t slot) const { return slots_[slot].state == kReady; }

    // Wait for a slot that was taken. Returns false if its read failed.
    bool await(uint32_t slot) const {
        while (slots_[slot].state == kReading) _mm_pause();
        return slots_[slot].state == kReady;
    }

    // The caller reads what it needs now, so leave it most of the disk.
    void yield(bool on) {
        yielding_ = on;
        if (!on && started_) wake();
    }

    // Forget the guesses below this expert, except those that were taken.
    void drop_below(uint32_t expert) {
        std::lock_guard hold(lock_);
        std::erase_if(queue_, [&](uint32_t i) {
            if (slots_[i].expert >= expert) return false;
            slots_[i].state = kFree;
            return true;
        });
        for (auto& s : slots_)
            if (s.expert < expert && !s.taken) drop(s);
    }

    // The caller is done with the slots it took.
    void forget_taken() {
        std::lock_guard hold(lock_);
        for (auto& s : slots_) {
            if (!s.taken) continue;
            s.taken = false;
            drop(s);
        }
    }

    // Forget everything, and wait until no thread uses the list of files.
    void settle() {
        if (!started_) return;
        clear();
        for (const auto& s : slots_)
            while (s.state == kReading) _mm_pause();
    }

    // Forget everything. A read that already started ends by itself.
    void clear() {
        {
            std::lock_guard hold(lock_);
            next_.count = 0;
            ++job_;
        }
        drop_below(UINT32_MAX);
        forget_taken();
    }

private:
    enum State : uint8_t { kFree, kQueued, kReading, kReady, kFailed };
    struct Slot {
        std::atomic<State> state{kFree};
        uint32_t expert{0};
        bool taken{false}, dropped{false};
    };
    struct Reader {
        std::thread thread;
        IoUringStore disk;
    };

    static void drop(Slot& s) {
        if (s.state == kReading) s.dropped = true;
        else if (s.state != kQueued) s.state = kFree;
    }

    void wake() {
        wakes_.fetch_add(1);
        wakes_.notify_all();
    }

    // Layers follow each other within a fraction of a millisecond, so look for
    // a while before sleeping.
    void sleep(uint32_t seen) const {
        for (uint32_t i = 0; i < 4096; ++i) {
            if (wakes_.load(std::memory_order_acquire) != seen) return;
            _mm_pause();
        }
        wakes_.wait(seen);
    }

    // Wait for the GPU to write the guesses, then queue what must be read.
    void collect(std::unique_lock<std::mutex>& hold) {
        const Guesses g = next_;
        const uint32_t job = job_;
        next_.count = 0;
        hold.unlock();
        bool current = true;
        for (uint32_t t = 0; t < g.count && current; ++t)
            for (uint32_t k = 0; k < g.ranks && current; ++k)
                while (std::atomic_ref(const_cast<uint32_t&>(g.rows[t * g.stride + k])).load(std::memory_order_acquire) == g.absent) {
                    current = job_.load(std::memory_order_acquire) == job;
                    if (!current) break;
                    _mm_pause();
                }
        hold.lock();
        if (!current || job_ != job) return;
        for (uint32_t k = 0; k < g.ranks; ++k)
            for (uint32_t t = 0; t < g.count; ++t) {
                const uint32_t id = g.rows[t * g.stride + k];
                if (id < kExperts && !g.known[id]) push(g.base + id);
            }
        if (queue_.size() > 1) wake();
    }

    void push(uint32_t expert) {
        Slot* free = nullptr;
        for (auto& s : slots_) {
            if (s.state == kFree) free = free ? free : &s;
            else if (s.expert == expert) {
                if (!s.taken) s.dropped = false;
                return;
            }
        }
        if (!free) return;
        free->expert = expert;
        free->taken = free->dropped = false;
        free->state = kQueued;
        queue_.push_back(uint32_t(free - slots_.data()));
    }

    void run(Reader& self) {
        for (;;) {
            const uint32_t seen = wakes_.load(std::memory_order_acquire);
            Slot* s = nullptr;
            {
                std::unique_lock hold(lock_);
                if (stopping_) return;
                if (next_.count) collect(hold);
                if (stopping_) return;
                if (!queue_.empty() && (!yielding_ || reading_ < kYielding)) {
                    s = &slots_[queue_.front()];
                    queue_.erase(queue_.begin());
                    s->state = kReading;
                    ++reading_;
                }
            }
            if (!s) {
                sleep(seen);
                continue;
            }
            const bool ok = read_(self.disk, s->expert, data(uint32_t(s - slots_.data())));
            std::lock_guard hold(lock_);
            ++reads_;
            --reading_;
            s->state = s->dropped ? kFree : ok ? kReady : kFailed;
        }
    }

    std::array<Reader, kReaders> readers_;
    std::array<Slot, kSlots> slots_;
    std::vector<uint32_t> queue_;
    Guesses next_;
    Read read_;
    uint8_t* memory_{nullptr};
    uint64_t slot_bytes_{0};
    std::mutex lock_;
    std::atomic<uint32_t> job_{0}, wakes_{0};
    std::atomic<uint64_t> reads_{0};
    uint32_t reading_{0};
    std::atomic<bool> yielding_{false};
    bool stopping_{true}, started_{false};
};

}  // namespace extensa::models::qwen4_moe
