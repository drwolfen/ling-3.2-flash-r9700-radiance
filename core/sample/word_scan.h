/* word_scan.h -- find the first of a set of literal words in a byte stream that arrives in pieces.
 *
 * A lazy grammar waits for its trigger word (`<tool_call>\n` on the Qwen templates), and every
 * generated token passes through here until it appears. Looking back over the stream would make a
 * long reply quadratic host work, so the scan keeps one integer of state and does one table load
 * per byte; replaying a match needs at most the longest word.
 *
 * Automaton: Aho-Corasick compiled to a full DFA over byte classes. Failure links are built
 * breadth-first and every missing edge is resolved through them at build time, so the scan never
 * follows a failure chain. Bytes in no word share one class, so the table has
 * states x (distinct word bytes + 1) entries: a few hundred for a real trigger set, so it stays
 * in L1.
 *
 * Match reported: the leftmost start among occurrences that complete inside one fed piece. Since
 * the caller stops at the first match, nothing completed earlier, so this equals a search of the
 * whole stream so far. Each state carries the length of the longest word ending there, which is
 * the one that starts earliest.
 */
#pragma once
#include "../rad_internal.h"
#include "rad_rust_ffi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class WordScanner {
public:
    static constexpr uint64_t npos = ~(uint64_t)0;

    /* Automaton state and bytes fed so far. Plain data, so a speculative window can copy and
     * restore it. */
    struct State {
        uint32_t s   = 0;
        uint64_t off = 0;
    };

    WordScanner() = default;
    ~WordScanner();
    WordScanner(const WordScanner&) = delete;
    WordScanner& operator=(const WordScanner&) = delete;
    WordScanner(WordScanner&& o) noexcept : rust_(o.rust_), max_len_(o.max_len_) {
        o.rust_ = nullptr;
        o.max_len_ = 0;
    }
    WordScanner& operator=(WordScanner&& o) noexcept;

    int build(const std::vector<std::string>& words, std::string* err);

    bool     empty()   const { return max_len_ == 0; }
    uint32_t max_len() const { return max_len_; }

    uint64_t feed(State& st, const char* p, size_t n) const {
        if (!rust_) { st.off += n; return npos; }
        static_assert(sizeof(State) == sizeof(RadRustWordScannerState), "State size");
        return rad_rust_word_scanner_feed(rust_, reinterpret_cast<RadRustWordScannerState*>(&st),
                                          reinterpret_cast<const uint8_t*>(p), n);
    }

private:
    RadRustWordScanner* rust_    = nullptr;
    uint32_t            max_len_ = 0;
};

}  /* namespace rad */
