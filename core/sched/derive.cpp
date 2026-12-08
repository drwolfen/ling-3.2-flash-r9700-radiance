/* derive.cpp -- the derivation table, one row per name.
 */
#include "derive.h"

#include "rad_core.h"
#include "rad_rust_ffi.h"

#include <cstring>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ seq_start_index */
/* [n_seq+1] -- where each sequence's tokens begin in this step's flat token array, and the total.
 * A copy of cu_seqlens, so a plugin can name it as an operand instead of reaching into RadBatch. */
static int d_seq_start_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return (int)rad_rust_derive_seq_start_index(in.cu_seqlens, in.n_seq, out, cap, n_out);
}

/* ------------------------------------------------------------------ conv_state_index */
/* [n_seq] -- the conv state cache entry this sequence's update reads from.
 *
 * The conv state is a rolling window of `width-1 + num_spec` entries read at the slot the last
 * accepted token left, so a speculative rejection moves the read offset instead of recomputing
 * (spec §10). Base is the sequence's state slot; offset is the cursor the scheduler advances by
 * 1 + num_accepted per verify. Both live in request bookkeeping, hence a scheduler derivation. */
static int d_conv_state_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.n_seq <= 0 || in.n_seq > cap || !in.conv_slot) {
        return (int)rad_rust_derive_conv_state_index(in.n_seq, in.conv_slot, nullptr,
                                                     in.conv_window, out, cap, n_out);
    }
    int32_t buf[256];
    std::vector<int32_t> heap;
    int32_t* cursors = buf;
    if (in.n_seq > 256) {
        heap.resize((size_t)in.n_seq);
        cursors = heap.data();
    }
    for (int64_t i = 0; i < in.n_seq; ++i) cursors[i] = in.plan->e[(size_t)i].conv_cursor;
    return (int)rad_rust_derive_conv_state_index(in.n_seq, in.conv_slot, cursors, in.conv_window,
                                                 out, cap, n_out);
}

/* ------------------------------------------------------- the linear-state chunk walk */
/* Chunked linear-attention kernels tile each sequence in fixed chunks from the sequence's own
 * origin, not the step's token array. A chunk never crosses a sequence boundary, and interior
 * boundaries land on absolute multiples of the chunk length, or the carried recurrent state would
 * be that of a partial tile. Prefill chunks already end on the quantum (geometry.h); the walk is
 * still needed because a mixed step's decode rows start at arbitrary positions. */

/* [n_chunks+1] token indices: chunk c covers [out[c], out[c+1]). out[0] is 0 and the last entry is
 * n_tok, like cu_seqlens. */
static int d_state_chunk_bounds(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return (int)rad_rust_derive_chunk_walk_bounds(in.cu_seqlens, in.positions, in.n_seq, in.n_tok,
                                                  in.state_chunk, out, cap, n_out);
}

/* [n_chunks] -- which sequence each chunk belongs to. Derivable from the bounds, but one shared
 * pass here saves a per-chunk search in every layer. */
static int d_state_chunk_seq(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return (int)rad_rust_derive_chunk_walk_seq(in.cu_seqlens, in.positions, in.n_seq, in.n_tok,
                                               in.state_chunk, out, cap, n_out);
}

/* ------------------------------------------------------- projection_on_rows */
/* [n_tok] -- whether each token's residual stream takes the control vector this step.
 *
 * The switch itself is a per-request choice (SamplingParams::use_control_vector) and the step
 * kernel reads one row's flag, so the mask is expanded here once per step from the plan rather
 * than searched per layer: an architecture issues one projection op after every block's write, and
 * a per-layer search over the sequence bounds would repeat on every one of them.
 *
 * All zeros is the ordinary model, byte for byte: the op skips a zero row without writing, so a
 * request that did not ask for the vector computes what it computes with no vector loaded. */
static int d_projection_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    bool has_second = false;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        if (e.req && e.req->sp.use_control_vector && e.req->cvec_on2) {
            has_second = true;
            break;
        }
    }
    if (!has_second) {
        if (in.n_tok > cap) return RAD_E_FULL;
        /* Zero first. The ranges below cover every row a step carries today, but the region is
         * reused across steps and a row outside them would otherwise keep the previous step's flag
         * -- which would project a request that did not ask for it. The fill is a memset of a few
         * KiB. */
        std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
        for (int64_t i = 0; i < in.n_seq; ++i) {
            const StepEntry& e = in.plan->e[(size_t) i];
            /* +(1 + offset) for project, -(1 + offset) for add, 0 for stock. */
            int32_t on = 0;
            if (e.req && e.req->sp.use_control_vector) {
                const int32_t mag = 1 + e.req->cvec_offset;
                on = e.req->cvec_add ? -mag : mag;
            }
            const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
            for (int64_t k = b; k < end && k < in.n_tok; ++k) out[k] = on;
        }
        *n_out = in.n_tok;
        return RAD_OK;
    }

    /* Two-pass layout [2, max_tok]: row 0 is pass 1, row 1 (at `stride = cap / 2`) is pass 2. */
    const int64_t stride = cap / 2;
    if (stride < in.n_tok || (cap & 1) != 0) return RAD_E_FULL;
    std::memset(out, 0, (size_t) (stride + in.n_tok) * sizeof(int32_t));
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        int32_t on1 = 0, on2 = 0;
        if (e.req && e.req->sp.use_control_vector) {
            const int32_t mag1 = 1 + e.req->cvec_offset;
            on1 = e.req->cvec_add ? -mag1 : mag1;
            if (e.req->cvec_on2) {
                const int32_t mag2 = 1 + e.req->cvec_offset2;
                on2 = e.req->cvec_add2 ? -mag2 : mag2;
            }
        }
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            out[k] = on1;
            out[stride + k] = on2;
        }
    }
    *n_out = stride + in.n_tok;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the table */
static const DeriveRow g_rows[] = {
    { "seq_start_index",  d_seq_start_index,
      "[n_seq+1] first token index of each sequence in this step, and the total" },
    { "conv_state_index", d_conv_state_index,
      "[n_seq] conv rolling-window entry to read, base slot * window + accepted cursor" },
    { "state_chunk_bounds", d_state_chunk_bounds,
      "[n_chunks+1] token indices bounding each linear-state chunk; never crosses a sequence" },
    { "state_chunk_seq",    d_state_chunk_seq,
      "[n_chunks] the sequence each chunk belongs to" },
    { "projection_on_rows", d_projection_on_rows,
      "[n_tok] or [2, max_tok] 0 for stock; +(1 + offset) for project, -(1 + offset) for add "
      "(row 1 is optional stacked second slot)" },
};

int derive_index(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < (int)(sizeof g_rows / sizeof g_rows[0]); ++i)
        if (std::strcmp(g_rows[i].name, name) == 0) return i;
    return -1;
}

const DeriveRow* derive_row(int i) {
    return (i >= 0 && i < (int)(sizeof g_rows / sizeof g_rows[0])) ? &g_rows[i] : nullptr;
}

int derive_count() { return (int)(sizeof g_rows / sizeof g_rows[0]); }

}  /* namespace rad */
