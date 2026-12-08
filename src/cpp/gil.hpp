#pragma once

#include <nanobind/nanobind.h>

#include <atomic>
#include <mutex>
#include <utility>

#include "nb.hpp"

namespace ducky {

// Helpers for code that runs with and without the GIL.

// DuckDB may destroy callback contexts on threads without the GIL.
template <typename T>
void gil_delete(void* ptr) {
    if (!ptr) return;
    nb::gil_scoped_acquire gil;
    delete static_cast<T*>(ptr);
}

// Builds outside the lock, since init runs Python code that could deadlock with its holder.
// The loser of a race discards its copy.
template <typename T, typename Init>
const T& cached_singleton(std::atomic<T*>& cached, nb::ft_mutex& mu, Init&& init) {
    if (T* p = cached.load()) return *p;
    T* built = new T(std::forward<Init>(init)());
    nb::ft_lock_guard lock(mu);
    if (T* p = cached.load()) {
        delete built;
        return *p;
    }
    cached.store(built);
    return *built;
}

// Releases the GIL for its scope, if the thread holds it.
// For blocking DuckDB calls reachable with or without the GIL (Arrow stream callbacks, say).
// DuckDB workers running Python callbacks need the GIL while the caller waits.
class ScopedGilRelease {
   public:
    ScopedGilRelease() : state_(PyGILState_Check() ? PyEval_SaveThread() : nullptr) {}
    ~ScopedGilRelease() {
        if (state_) PyEval_RestoreThread(state_);
    }
    ScopedGilRelease(const ScopedGilRelease&) = delete;
    ScopedGilRelease& operator=(const ScopedGilRelease&) = delete;

   private:
    PyThreadState* state_;
};

// Locks `mu`, waiting with the GIL released.
// Otherwise a holder waiting for the GIL (or for DuckDB workers that need it) would deadlock.
inline std::unique_lock<std::mutex> lock_releasing_gil(std::mutex& mu) {
    std::unique_lock<std::mutex> lock(mu, std::try_to_lock);
    if (!lock.owns_lock()) {
        ScopedGilRelease release;
        lock.lock();
    }
    return lock;
}

}  // namespace ducky
