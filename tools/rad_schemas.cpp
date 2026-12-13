/* rad-schemas -- print, and diff, the op schemas two or more kernel plugins declare.
 *
 * The first plugin in hierarchy order to declare an op fixes its schema; a later plugin declaring
 * it differently is refused at load (spec §2.3), because arguments are positional. The loader names
 * one op at a time; this prints every disagreement at once, so a new plugin can be checked against
 * the vocabulary before it is loaded beside another.
 *
 *     rad-schemas libref.so                 print one plugin's vocabulary
 *     rad-schemas libr4d.so libref.so          diff them, in hierarchy order
 */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "tools_rust_ffi.h"

int main(int argc, char** argv) {
    return rad_rust_schemas_main(argc, const_cast<const char* const*>(argv), RAD_ABI_VERSION,
                                 rad_abi_layout());
}
