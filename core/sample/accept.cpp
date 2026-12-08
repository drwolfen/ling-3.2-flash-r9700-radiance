/* accept.cpp -- acceptance for speculative decoding. See accept.h for why the rule is exact.
 */
#include "accept.h"

namespace rad {

int accept_greedy(const int32_t* draft, int n_draft, const int32_t* target,
                  int32_t* out, int32_t* n_accepted) {
    return (int)rad_rust_accept_greedy(draft, n_draft, target, out, n_accepted);
}

}  /* namespace rad */
