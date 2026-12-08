/* recipe.cpp -- see recipe.h. */
#include "recipe.h"
#include "../plugin/registry.h"
#include "format_rust_ffi.h"
#include "rad_rust_ffi.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace rad {

namespace {

void collect_bytes(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
}

void collect_rule(void* ctx,
                  const uint8_t* pattern, size_t pattern_len,
                  const uint8_t* quantizer, size_t quantizer_len,
                  const uint8_t* origin, size_t origin_len,
                  const uint8_t* const* opt_keys, const size_t* opt_key_lens,
                  const uint8_t* const* opt_vals, const size_t* opt_val_lens,
                  size_t n_opts) {
    auto* rules = static_cast<std::vector<RecipeRule>*>(ctx);
    RecipeRule r;
    r.pattern.assign(reinterpret_cast<const char*>(pattern), pattern_len);
    r.quantizer.assign(reinterpret_cast<const char*>(quantizer), quantizer_len);
    r.origin.assign(reinterpret_cast<const char*>(origin), origin_len);
    r.options.reserve(n_opts);
    for (size_t i = 0; i < n_opts; ++i) {
        r.options.emplace_back(
            std::string(reinterpret_cast<const char*>(opt_keys[i]), opt_key_lens[i]),
            std::string(reinterpret_cast<const char*>(opt_vals[i]), opt_val_lens[i]));
    }
    rules->push_back(std::move(r));
}

}  /* namespace */

std::string RecipeRule::options_text() const {
    std::vector<const uint8_t*> ks, vs;
    std::vector<size_t> kls, vls;
    ks.reserve(options.size());
    kls.reserve(options.size());
    vs.reserve(options.size());
    vls.reserve(options.size());
    for (const auto& [k, v] : options) {
        ks.push_back(reinterpret_cast<const uint8_t*>(k.data()));
        kls.push_back(k.size());
        vs.push_back(reinterpret_cast<const uint8_t*>(v.data()));
        vls.push_back(v.size());
    }
    std::string out;
    rad_rust_recipe_options_text(ks.data(), kls.data(), vs.data(), vls.data(), options.size(),
                                 collect_bytes, &out);
    return out;
}

bool recipe_glob(const char* p, const char* n) {
    return rad_rust_recipe_glob(p, n);
}

int Recipe::add_text(const std::string& text, const std::string& origin, std::string* why) {
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_recipe_parse_text(
        reinterpret_cast<const uint8_t*>(text.data()), text.size(),
        reinterpret_cast<const uint8_t*>(origin.data()), origin.size(),
        collect_rule, &rules_, err, sizeof err);
    if (rc != RAD_OK && why && err[0]) *why = reinterpret_cast<const char*>(err);
    return (int)rc;
}

int Recipe::add_flag(const std::string& spec, std::string* why) {
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_recipe_parse_flag(
        reinterpret_cast<const uint8_t*>(spec.data()), spec.size(),
        collect_rule, &rules_, err, sizeof err);
    if (rc != RAD_OK && why && err[0]) *why = reinterpret_cast<const char*>(err);
    return (int)rc;
}

const RecipeRule* Recipe::match(const std::string& name) const {
    for (const RecipeRule& r : rules_)
        if (recipe_glob(r.pattern.c_str(), name.c_str())) return &r;
    return nullptr;
}

int CompiledRule::build(const RecipeRule& r, const Registry& reg, std::string* why) {
    rule = &r;
    const Registry::QuantRow* row = reg.quantizer(r.quantizer);
    if (!row || !row->info) {
        std::string have;
        for (const auto& qr : reg.quantizers())
            if (qr.info) have += std::string(have.empty() ? "" : ", ") + qr.info->name;
        *why = r.origin + ": no quantiser '" + r.quantizer + "' is loaded (" +
               (have.empty() ? std::string("none are -- is $RADIANCE_HOME/quantizers there?")
                             : "loaded: " + have) + ")";
        return RAD_E_NOTFOUND;
    }
    q = row->info;
    keys.reserve(r.options.size());
    vals.reserve(r.options.size());
    for (const auto& [k, v] : r.options) {
        const RadQuantOption* opt = nullptr;
        for (int i = 0; i < q->n_options; ++i)
            if (k == q->options[i].key) opt = &q->options[i];
        if (!opt) {
            std::string takes;
            for (int i = 0; i < q->n_options; ++i)
                takes += std::string(i ? ", " : "") + q->options[i].key;
            *why = r.origin + ": " + q->name + " takes no option '" + k + "' (it takes " + takes +
                   ")";
            return RAD_E_INVAL;
        }
        char* end = nullptr;
        errno = 0;
        if (opt->type == RAD_P_INT) {
            const long long x = std::strtoll(v.c_str(), &end, 10);
            if (v.empty() || !end || *end || errno == ERANGE) {
                *why = r.origin + ": " + k + "=" + v + " is not a whole number";
                return RAD_E_INVAL;
            }
            keys.push_back(k);
            vals.push_back(v);
            params.push_back(RAD_INT(nullptr, x));
        } else if (opt->type == RAD_P_F64) {
            const double x = std::strtod(v.c_str(), &end);
            if (v.empty() || !end || *end || errno == ERANGE || !std::isfinite(x)) {
                *why = r.origin + ": " + k + "=" + v + " is not a number";
                return RAD_E_INVAL;
            }
            keys.push_back(k);
            vals.push_back(v);
            params.push_back(RAD_F64(nullptr, x));
        } else {
            keys.push_back(k);
            vals.push_back(v);
            params.push_back(RAD_STR(nullptr, nullptr));
        }
    }
    for (size_t i = 0; i < params.size(); ++i) {
        params[i].key = keys[i].c_str();
        if (params[i].kind == RAD_P_STR) params[i].sval = vals[i].c_str();
    }
    return RAD_OK;
}

std::string Recipe::text() const {
    std::vector<const uint8_t*> ps, qs, oks, ovs;
    std::vector<size_t> pls, qls, ocs, okls, ovls;
    ps.reserve(rules_.size());
    pls.reserve(rules_.size());
    qs.reserve(rules_.size());
    qls.reserve(rules_.size());
    ocs.reserve(rules_.size());
    for (const RecipeRule& r : rules_) {
        ps.push_back(reinterpret_cast<const uint8_t*>(r.pattern.data()));
        pls.push_back(r.pattern.size());
        qs.push_back(reinterpret_cast<const uint8_t*>(r.quantizer.data()));
        qls.push_back(r.quantizer.size());
        ocs.push_back(r.options.size());
        for (const auto& [k, v] : r.options) {
            oks.push_back(reinterpret_cast<const uint8_t*>(k.data()));
            okls.push_back(k.size());
            ovs.push_back(reinterpret_cast<const uint8_t*>(v.data()));
            ovls.push_back(v.size());
        }
    }
    std::string out;
    rad_rust_recipe_format_text(ps.data(), pls.data(), qs.data(), qls.data(), ocs.data(),
                                oks.data(), okls.data(), ovs.data(), ovls.data(),
                                rules_.size(), collect_bytes, &out);
    return out;
}

}  /* namespace rad */
