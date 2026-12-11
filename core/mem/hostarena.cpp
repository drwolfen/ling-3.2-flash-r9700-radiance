/* hostarena.cpp -- see hostarena.h. */
#include "mem/hostarena.h"

#include "rad_internal.h"

namespace rad {

HostArena::~HostArena() { close(); }

int HostArena::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    if (slot_bytes <= 0 || cap_bytes < slot_bytes) return RAD_E_INVAL;
    const int64_t n = cap_bytes / slot_bytes;
    /* Pinned or nothing: an async copy to pageable memory serialises against the stream, so a
     * pageable fallback would run the store at a fraction of its budgeted rate. */
    base_ = rad_dev_alloc(n * slot_bytes, RAD_MEM_HOST_PINNED);
    if (!base_) return RAD_E_NOMEM;
    slot_bytes_ = slot_bytes;
    bm_ = rad_rust_host_arena_bitmap_new(n);
    if (!bm_) {
        rad_dev_free(base_, RAD_MEM_HOST_PINNED);
        base_ = nullptr;
        slot_bytes_ = 0;
        return RAD_E_NOMEM;
    }
    pin_cnt_.assign((size_t)n, 0u);
    deferred_free_.assign((size_t)((n + 63) / 64), 0ull);
    return RAD_OK;
}

void HostArena::close() {
    if (base_) rad_dev_free(base_, RAD_MEM_HOST_PINNED);
    base_ = nullptr;
    slot_bytes_ = 0;
    if (bm_) {
        rad_rust_host_arena_bitmap_free(bm_);
        bm_ = nullptr;
    }
    pin_cnt_.clear();
    deferred_free_.clear();
}

/* First free run at or after the cursor, wrapping once. A fully used word is skipped in one
 * compare, so a nearly full arena costs one bitmap scan. The cursor makes consecutive calls hand
 * out consecutive slots, so a batch transfers as one copy per run. */
int32_t HostArena::alloc_run(int32_t want, int32_t* got) {
    if (!base_ || !bm_) {
        if (got) *got = 0;
        return -1;
    }
    return rad_rust_host_arena_bitmap_alloc_run(bm_, want, got);
}

void HostArena::free(int32_t slot) {
    if (!bm_ || slot < 0 || slot >= capacity()) return;
    if (rad_rust_host_arena_bitmap_is_used(bm_, slot) == 0) return;
    if (!pin_cnt_.empty() && pin_cnt_[(size_t)slot] > 0) {
        deferred_free_[(size_t)(slot >> 6)] |= 1ull << (slot & 63);
        return;
    }
    rad_rust_host_arena_bitmap_free_slot(bm_, slot);
}

bool HostArena::pin(int32_t slot) {
    if (!base_ || !bm_ || slot < 0 || slot >= capacity() ||
        rad_rust_host_arena_bitmap_is_used(bm_, slot) == 0 || is_deferred(slot))
        return false;
    if (pin_cnt_[(size_t)slot] == UINT32_MAX) return false;
    ++pin_cnt_[(size_t)slot];
    return true;
}

bool HostArena::unpin(int32_t slot) {
    if (!base_ || !bm_ || slot < 0 || slot >= capacity() || pin_cnt_.empty() ||
        pin_cnt_[(size_t)slot] == 0)
        return false;
    if (--pin_cnt_[(size_t)slot] != 0) return false;
    if (!is_deferred(slot)) return false;
    deferred_free_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
    if (rad_rust_host_arena_bitmap_is_used(bm_, slot) == 0) return false;
    rad_rust_host_arena_bitmap_free_slot(bm_, slot);
    return true;
}

void* HostArena::at(int32_t slot) const {
    const int64_t cap = capacity();
    if (!base_ || slot < 0 || slot >= cap) return nullptr;
    return (char*)base_ + (int64_t)slot * slot_bytes_;
}

}  /* namespace rad */
