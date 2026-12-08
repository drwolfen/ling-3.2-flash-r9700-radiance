/* rowpool.cpp -- see rowpool.h. */
#include "util/rowpool.h"
#include "rad_rust_ffi.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <system_error>
#include <thread>

namespace rad {

void row_pool_run(int64_t rows, int width, const std::function<void(int64_t)>& row,
                  int64_t min_rows) {
    if (rows <= 0) return;
    const int64_t eff_min = std::max<int64_t>(min_rows, 2);
    if (width <= 1 || rows < eff_min || rad_rust_row_pool_workers() == 0) {
        for (int64_t i = 0; i < rows; ++i) row(i);
        return;
    }
    auto cb = +[](void* ctx, int64_t i) {
        (*static_cast<const std::function<void(int64_t)>*>(ctx))(i);
    };
    rad_rust_row_pool_run(rows, width, eff_min, cb, const_cast<void*>(static_cast<const void*>(&row)));
}

int row_pool_workers() { return rad_rust_row_pool_workers(); }

}  // namespace rad
