#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pocketforge {

enum class WorkerPlacement { os, p_cores, e_cores };

const char* placement_name(WorkerPlacement placement) noexcept;

// Persistent worker pool with calling-thread participation and spin-then-park barriers.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t workers, WorkerPlacement placement = WorkerPlacement::os);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t worker_count() const noexcept { return workers_; }
    WorkerPlacement placement() const noexcept { return placement_; }
    bool affinity_applied() const noexcept { return affinity_applied_; }

    // Runs `fn(worker_index, worker_count)` across all workers including caller (index 0).
    // Not re-entrant; caller owns synchronization between sequential dispatches.
    template<class Fn>
    void parallel_for(Fn&& fn) {
        if (workers_ <= 1) {
            fn(0, 1);
            return;
        }
        using F = std::remove_reference_t<Fn>;
        TaskFn wrapper = [](void* ctx, std::size_t id, std::size_t count) {
            (*static_cast<F*>(ctx))(id, count);
        };
        dispatch(wrapper, &fn);
    }

private:
    using TaskFn = void (*)(void* ctx, std::size_t worker_index, std::size_t worker_count);
    void dispatch(TaskFn fn, void* ctx);
    void worker_loop(std::size_t worker_index, std::uintptr_t affinity_mask);

    std::size_t workers_ = 1;
    WorkerPlacement placement_ = WorkerPlacement::os;
    bool affinity_applied_ = false;
    std::uintptr_t saved_caller_mask_ = 0;
    bool restore_caller_mask_ = false;

    std::vector<std::thread> threads_;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<std::size_t> remaining_{0};
    std::atomic<std::size_t> parked_{0};
    std::atomic<bool> stop_{false};

    TaskFn current_fn_ = nullptr;
    void* current_ctx_ = nullptr;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::mutex error_mutex_;
    std::exception_ptr first_error_;
};

} // namespace pocketforge
