#pragma once

#include <duckdb.h>
#include <nanobind/nanobind.h>

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;

inline std::string duckdb_message(const char* msg) {
    return msg ? std::string(msg) : std::string("unknown DuckDB error");
}

struct DuckyError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// DuckDB may destroy callback contexts on threads without the GIL.
template <typename T>
void gil_delete(void* ptr) {
    if (!ptr) return;
    nb::gil_scoped_acquire gil;
    delete static_cast<T*>(ptr);
}

struct DefaultSentinel {};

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

// For blocking DuckDB calls reachable with or without the GIL (Arrow stream callbacks, say).
// DuckDB workers running Python callbacks need the GIL while the caller waits.
class release_gil_if_held {
   public:
    release_gil_if_held() : state_(PyGILState_Check() ? PyEval_SaveThread() : nullptr) {}
    ~release_gil_if_held() {
        if (state_) PyEval_RestoreThread(state_);
    }
    release_gil_if_held(const release_gil_if_held&) = delete;
    release_gil_if_held& operator=(const release_gil_if_held&) = delete;

   private:
    PyThreadState* state_;
};

// Locks `mu`, waiting with the GIL released.
// Otherwise a holder waiting for the GIL (or for DuckDB workers that need it) would deadlock.
inline std::unique_lock<std::mutex> lock_releasing_gil(std::mutex& mu) {
    std::unique_lock<std::mutex> lock(mu, std::try_to_lock);
    if (!lock.owns_lock()) {
        release_gil_if_held release;
        lock.lock();
    }
    return lock;
}

// Exceptions must not cross the C ABI, so DuckDB reports them.
template <typename Body, typename SetError>
bool guard(Body&& body, SetError&& set_error) {
    try {
        std::forward<Body>(body)();
        return true;
    } catch (nb::python_error& e) {
        set_error(e.what());
        return false;
    } catch (const nb::cast_error&) {
        // Its what() is a bare "std::bad_cast".
        set_error("ducky: a Python value has the wrong type for its DuckDB column or return type");
        return false;
    } catch (const std::exception& e) {
        set_error(e.what());
        return false;
    }
}
