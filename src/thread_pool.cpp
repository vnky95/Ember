#include "pocketforge/thread_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define POCKETFORGE_PAUSE() _mm_pause()
#else
#define POCKETFORGE_PAUSE() ((void)0)
#endif

namespace pocketforge {

const char* placement_name(WorkerPlacement placement) noexcept {
    switch (placement) {
    case WorkerPlacement::os: return "os";
    case WorkerPlacement::p_cores: return "p";
    case WorkerPlacement::e_cores: return "e";
    }
    return "os";
}

namespace {
#ifdef _WIN32
struct ProcessorClass {
    BYTE efficiency = 0;
    std::vector<DWORD_PTR> masks;
};

std::vector<DWORD_PTR> masks_for_placement(WorkerPlacement placement) {
    if (placement == WorkerPlacement::os) return {};
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) return {};
    std::vector<std::byte> storage(bytes);
    auto* first = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(storage.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &bytes)) return {};
    std::vector<ProcessorClass> classes;
    for (DWORD offset = 0; offset < bytes;) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(storage.data() + offset);
        const DWORD minimum = static_cast<DWORD>(
            offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) +
            offsetof(PROCESSOR_RELATIONSHIP, GroupMask));
        if (info->Size < minimum || offset + info->Size > bytes) break;
        if (info->Relationship == RelationProcessorCore) {
            const auto& core = info->Processor;
            for (WORD g = 0; g < core.GroupCount; ++g) {
                auto it = std::ranges::find_if(classes, [&](const auto& c) {
                    return c.efficiency == core.EfficiencyClass;
                });
                if (it == classes.end()) {
                    classes.push_back({core.EfficiencyClass, {}});
                    it = std::prev(classes.end());
                }
                it->masks.push_back(core.GroupMask[g].Mask);
            }
        }
        offset += info->Size;
    }
    if (classes.size() < 2) return {};
    std::ranges::sort(classes, {}, &ProcessorClass::efficiency);
    return placement == WorkerPlacement::p_cores ? classes.back().masks : classes.front().masks;
}
#endif
} // namespace

ThreadPool::ThreadPool(std::size_t workers, WorkerPlacement placement)
    : workers_(std::max<std::size_t>(1, workers)), placement_(placement) {
    if (workers_ <= 1 && placement_ == WorkerPlacement::os) return;

#ifdef _WIN32
    const auto masks = masks_for_placement(placement_);
    DWORD_PTR combined_mask = 0;
    for (DWORD_PTR m : masks) combined_mask |= m;
    const auto mask_for = [&](std::size_t) -> std::uintptr_t {
        return static_cast<std::uintptr_t>(combined_mask);
    };
    if (combined_mask != 0) {
        const DWORD_PTR previous = SetThreadAffinityMask(GetCurrentThread(), combined_mask);
        if (previous != 0) {
            saved_caller_mask_ = static_cast<std::uintptr_t>(previous);
            restore_caller_mask_ = true;
            affinity_applied_ = true;
        }
    }
#else
    const auto mask_for = [&](std::size_t) -> std::uintptr_t { return 0; };
#endif

    if (workers_ > 1) {
        threads_.reserve(workers_ - 1);
        for (std::size_t i = 1; i < workers_; ++i) {
            const std::uintptr_t mask = mask_for(i);
            threads_.emplace_back([this, i, mask] { worker_loop(i, mask); });
        }
    }
}

ThreadPool::~ThreadPool() {
    if (!threads_.empty()) {
        stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            generation_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }
#ifdef _WIN32
    if (restore_caller_mask_) {
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(saved_caller_mask_));
    }
#endif
}

void ThreadPool::dispatch(TaskFn fn, void* ctx) {
    first_error_ = nullptr;
    current_fn_ = fn;
    current_ctx_ = ctx;
    remaining_.store(workers_ - 1, std::memory_order_release);
    generation_.fetch_add(1, std::memory_order_seq_cst);
    if (parked_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        cv_.notify_all();
    }

    try {
        fn(ctx, 0, workers_);
    } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex_);
        if (!first_error_) first_error_ = std::current_exception();
    }

    int wait_spins = 0;
    while (remaining_.load(std::memory_order_acquire) != 0) {
        if (wait_spins < 1024) {
            ++wait_spins;
            POCKETFORGE_PAUSE();
        } else {
            std::this_thread::yield();
        }
    }
    if (first_error_) {
        std::rethrow_exception(first_error_);
    }
}

void ThreadPool::worker_loop(std::size_t worker_index, std::uintptr_t affinity_mask) {
#ifdef _WIN32
    if (affinity_mask != 0) {
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(affinity_mask));
    }
#else
    (void)affinity_mask;
#endif
    std::uint64_t seen_generation = 0;
    constexpr int spin_limit = 512;
    for (;;) {
        std::uint64_t gen = generation_.load(std::memory_order_acquire);
        if (gen == seen_generation) {
            for (int spin = 0; spin < spin_limit; ++spin) {
                if (stop_.load(std::memory_order_acquire)) return;
                gen = generation_.load(std::memory_order_acquire);
                if (gen != seen_generation) break;
                POCKETFORGE_PAUSE();
            }
        }
        if (gen == seen_generation) {
            parked_.fetch_add(1, std::memory_order_seq_cst);
            if (generation_.load(std::memory_order_seq_cst) == seen_generation &&
                !stop_.load(std::memory_order_seq_cst)) {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&] {
                    return generation_.load(std::memory_order_acquire) != seen_generation ||
                           stop_.load(std::memory_order_acquire);
                });
            }
            parked_.fetch_sub(1, std::memory_order_relaxed);
            if (stop_.load(std::memory_order_acquire)) return;
            gen = generation_.load(std::memory_order_acquire);
            if (gen == seen_generation) continue;
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_generation = gen;

        try {
            current_fn_(current_ctx_, worker_index, workers_);
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex_);
            if (!first_error_) first_error_ = std::current_exception();
        }
        remaining_.fetch_sub(1, std::memory_order_release);
    }
}

} // namespace pocketforge
