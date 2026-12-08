/* radfile.cpp -- the .rad reader (backed by rad-format) and writer. */
#include "radfile.h"
#include "format_rust_ffi.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#endif

namespace rad {

std::string rad_unit_name(int32_t layer, int32_t expert) {
    if (layer < 0)  return "model";
    if (expert < 0) return fmt("layer %d", layer);
    return fmt("layer %d expert %d", layer, expert);
}

/* ================================================================== reader */

namespace {

std::mutex g_rf_mu;
std::unordered_map<const RadFile*, RadRustRadFileReader*> g_rf_handles;

RadRustRadFileReader* find_rf(const RadFile* f) {
    std::lock_guard<std::mutex> lk(g_rf_mu);
    auto it = g_rf_handles.find(f);
    return it == g_rf_handles.end() ? nullptr : it->second;
}

void collect_keep_range(void* ctx, int64_t off, int64_t len) {
    static_cast<std::vector<std::pair<int64_t, int64_t>>*>(ctx)->emplace_back(off, len);
}

void init_vocab_view(const uint8_t* base, uint64_t voff, uint64_t vbytes, VocabSection* out) {
    *out = VocabSection{};
    if (vbytes == 0) return;
    const auto* v = reinterpret_cast<const RadVocabHeader*>(base + voff);
    const uint64_t nt = v->n_tokens, nm = v->n_merges, ns = v->n_steps;
    out->h         = v;
    out->tok_text  = (nt && v->tok_text_off)  ? reinterpret_cast<const rad_stroff*>(base + v->tok_text_off) : nullptr;
    out->tok_score = (nt && v->tok_score_off) ? reinterpret_cast<const float*>(base + v->tok_score_off) : nullptr;
    out->tok_type  = (nt && v->tok_type_off)  ? reinterpret_cast<const uint8_t*>(base + v->tok_type_off) : nullptr;
    out->merges    = (nm && v->merge_off)     ? reinterpret_cast<const uint32_t*>(base + v->merge_off) : nullptr;
    out->steps     = (ns && v->step_off)      ? reinterpret_cast<const RadVocabStep*>(base + v->step_off) : nullptr;
}

}  /* namespace */

RadFile::~RadFile() { close(); }

void RadFile::close() {
    RadRustRadFileReader* rf = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_rf_mu);
        auto it = g_rf_handles.find(this);
        if (it != g_rf_handles.end()) {
            rf = it->second;
            g_rf_handles.erase(it);
        }
    }
    if (rf) rad_rust_radfile_close(rf);
    base_ = nullptr; size_ = 0; fd_ = -1;
    hdr_ = nullptr; meta_ = nullptr; dir_ = nullptr; planes_ = nullptr; encs_ = nullptr;
    prof_ = nullptr;
    str_bytes_ = 1;
    vocab_ = VocabSection{};
    aux_vocab_ = VocabSection{};
    groups_.clear();
    by_name_.clear();
    keep_.clear();
    path_.clear();
}

int RadFile::read_at(void* dst, int64_t bytes, int64_t off) const {
    if (fd_ < 0) { RAD_ERR("read_at on a closed container"); return RAD_E_STATE; }
    if (off < 0 || bytes < 0 || off > size_ || bytes > size_ - off) {
        RAD_ERR("read_at [%lld, %lld) is outside the %lld-byte container",
                (long long)off, (long long)(off + bytes), (long long)size_);
        return RAD_E_FORMAT;
    }
    uint8_t* p = (uint8_t*)dst;
    while (bytes > 0) {
        const ssize_t got = ::pread(fd_, p, (size_t)bytes, (off_t)off);
        if (got < 0) {
            if (errno == EINTR) continue;
            RAD_ERR("%s: pread at %lld: %s", path_.c_str(), (long long)off, std::strerror(errno));
            return RAD_E_IO;
        }
        if (got == 0) {
            RAD_ERR("%s: pread at %lld returned 0 with %lld bytes still wanted",
                    path_.c_str(), (long long)off, (long long)bytes);
            return RAD_E_IO;
        }
        p += got; off += got; bytes -= got;
    }
    return RAD_OK;
}

bool rad_blob_range(const uint8_t* base, int64_t size, const void* p, int64_t n,
                    int64_t* off, int64_t* len) {
    return rad_rust_rad_blob_range(base, size, p, n, off, len);
}

std::vector<std::pair<int64_t, int64_t>> rad_keep_complement(
    int64_t tables, int64_t size, std::vector<std::pair<int64_t, int64_t>> keep) {
    std::vector<int64_t> offs, lens;
    offs.reserve(keep.size());
    lens.reserve(keep.size());
    for (const auto& r : keep) {
        offs.push_back(r.first);
        lens.push_back(r.second);
    }
    std::vector<std::pair<int64_t, int64_t>> out;
    rad_rust_rad_keep_complement(tables, size, offs.data(), lens.data(), keep.size(),
                                 collect_keep_range, &out);
    return out;
}

int64_t RadFile::keep_cached(const void* p, int64_t n) {
    RadRustRadFileReader* rf = find_rf(this);
    if (!rf) return 0;
    return rad_rust_radfile_keep_cached(rf, p, n);
}

void RadFile::drop_blob_cache() const {
    if (RadRustRadFileReader* rf = find_rf(this)) rad_rust_radfile_drop_blob_cache(rf);
}

void RadFile::drop_range(int64_t off, int64_t bytes) const {
    if (RadRustRadFileReader* rf = find_rf(this)) rad_rust_radfile_drop_range(rf, off, bytes);
}

int RadFile::open(const char* path) {
    close();
    if (!path || !*path) return RAD_E_INVAL;
    path_ = path;

    RadRustRadFileReader* rf = nullptr;
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_radfile_open(path, &rf, err, sizeof err);
    if (rc < 0) {
        if (err[0]) RAD_ERR("%s", reinterpret_cast<const char*>(err));
        close();
        return (int)rc;
    }

    {
        std::lock_guard<std::mutex> lk(g_rf_mu);
        g_rf_handles[this] = rf;
    }
    base_ = const_cast<uint8_t*>(rad_rust_radfile_base(rf));
    size_ = rad_rust_radfile_size(rf);
    fd_   = rad_rust_radfile_fd(rf);

    hdr_       = reinterpret_cast<const RadFileHeader*>(base_);
    str_bytes_ = hdr_->str_bytes;
    meta_      = reinterpret_cast<const RadFileKV*>(base_ + hdr_->meta_off);
    dir_       = reinterpret_cast<const RadFileEntry*>(base_ + hdr_->dir_off);
    planes_    = reinterpret_cast<const RadFilePlane*>(base_ + hdr_->plane_off);
    encs_      = reinterpret_cast<const RadEncoding*>(base_ + hdr_->enc_off);
    prof_      = reinterpret_cast<const RadFileProfile*>(base_ + hdr_->prof_off);

    init_vocab_view(base_, hdr_->vocab_off, hdr_->vocab_bytes, &vocab_);
    init_vocab_view(base_, hdr_->aux_vocab_off, hdr_->aux_vocab_bytes, &aux_vocab_);

    const size_t ng = rad_rust_radfile_group_count(rf);
    groups_.reserve(ng);
    for (size_t i = 0; i < ng; ++i) {
        RadRustExpertGroup rg{};
        if (!rad_rust_radfile_group_get(rf, i, &rg)) continue;
        ExpertGroup g;
        g.layer       = rg.layer;
        g.n_expert    = rg.n_expert;
        g.n_slot      = rg.n_slot;
        g.first_index = rg.first_index;
        g.base        = rg.base;
        g.stride      = rg.stride;
        g.unit_bytes  = rg.unit_bytes;
        for (int s = 0; s < 8; ++s) {
            g.slot_off[s]   = rg.slot_off[s];
            g.slot_bytes[s] = rg.slot_bytes[s];
        }
        groups_.push_back(g);
    }

    by_name_.reserve((size_t)hdr_->dir_count * 2);
    for (int64_t i = 0; i < (int64_t)hdr_->dir_count; ++i)
        by_name_.emplace(std::string_view(str(dir_[i].name)), i);

    return RAD_OK;
}

const RadFileEntry* RadFile::find(std::string_view name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &dir_[it->second];
}

const RadFile::ExpertGroup* RadFile::group_for_layer(int32_t layer) const {
    for (const auto& g : groups_) if (g.layer == layer) return &g;
    return nullptr;
}

bool RadFile::get_i(const char* key, int64_t* out) const {
    RadRustRadFileReader* rf = find_rf(this);
    return rf && rad_rust_radfile_get_i(rf, key, out);
}

bool RadFile::get_f(const char* key, double* out) const {
    RadRustRadFileReader* rf = find_rf(this);
    return rf && rad_rust_radfile_get_f(rf, key, out);
}

const char* RadFile::get_s(const char* key, const char* dflt) const {
    RadRustRadFileReader* rf = find_rf(this);
    if (!rf) return dflt;
    const char* s = rad_rust_radfile_get_s(rf, key);
    return s ? s : dflt;
}

/* ================================================================== writer */

RadWriter::~RadWriter() { if (began_) abort(); }

int RadWriter::begin(const char* path) {
    if (began_) return RAD_E_STATE;
    if (!path || !*path) return RAD_E_INVAL;

    path_       = path;
    spill_path_ = path_ + ".blob.tmp";
    sealed_ = late_ = false;

    fd_out_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd_out_ < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); return RAD_E_IO; }

    /* The blob is spilled beside the target and spliced in at finish() (unless sealed): the
     * tables in front cannot be sized until every weight is added, and the blob is not held in
     * RAM. */
    fd_spill_ = ::open(spill_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    spill_base_ = 0;
    if (fd_spill_ < 0) {
        RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno));
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_IO;
    }

    began_ = true;
    resume_ = false;
    return RAD_OK;
}

/* A killed write resumed: neither file is truncated, so the planes the journal marked are still at
 * their offsets. Its spill is kept as well (a kill before seal() leaves the blob there; the seal
 * below rebases writes onto the target). The target's own tail is rewritten by finish(). */
int RadWriter::begin_resume(const char* path) {
    if (began_) return RAD_E_STATE;
    if (!path || !*path) return RAD_E_INVAL;

    path_       = path;
    spill_path_ = path_ + ".blob.tmp";
    sealed_ = late_ = false;

    fd_out_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd_out_ < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); return RAD_E_IO; }

    fd_spill_ = ::open(spill_path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    spill_base_ = 0;
    if (fd_spill_ < 0) {
        RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno));
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_IO;
    }

    began_ = true;
    resume_ = true;
    return RAD_OK;
}

/* After seal(): the weight's planes are already where finish() will find them. */
int RadWriter::mark_weight_done(int64_t idx) {
    if (!began_ || !sealed_ || idx < 0 || idx >= (int64_t)dir_.size()) return RAD_E_STATE;
    for (uint32_t k = 0; k < dir_[idx].n_planes; ++k) {
        const size_t pi = (size_t)(dir_[idx].plane_first + k);
        written_[pi] = (int64_t)planes_[pi].bytes;
    }
    return RAD_OK;
}

/* Deliberate checkpoint: keep what was written for a resume, unlike abort()'s discard. */
void RadWriter::abort_keep() {
    if (fd_out_ >= 0)   ::close(fd_out_);
    if (fd_spill_ >= 0) ::close(fd_spill_);
    fd_out_ = fd_spill_ = -1;
    began_ = append_ = resume_ = false;
}

void RadWriter::abort() {
    if (append_) {
        /* The file is the caller's container: restore its header (a no-op unless finish_append()
         * failed in that write) and truncate the tail. */
        if (fd_out_ >= 0) {
            /* A failed restore leaves a file that is neither the old container nor the new one,
             * and the caller has only been told that the write failed. */
            const bool hdr_ok = ::pwrite(fd_out_, &old_hdr_, sizeof old_hdr_, 0) ==
                                (ssize_t)sizeof old_hdr_;
            const bool cut_ok = ::ftruncate(fd_out_, (off_t)old_size_) == 0;
            if (!hdr_ok || !cut_ok)
                RAD_ERR("%s: the append was undone only in part (%s) -- the container is damaged; "
                        "restore it from a copy", path_.c_str(),
                        !hdr_ok ? "its header could not be rewritten"
                                : "its tail could not be cut back");
            ::close(fd_out_);
        }
        if (fd_spill_ >= 0) ::close(fd_spill_);
        fd_out_ = fd_spill_ = -1;
        began_ = append_ = resume_ = false;
        return;
    }
    if (resume_) {
        /* A resumable write: both files hold every plane the journal marked, so keep them. */
        if (fd_out_ >= 0)   ::close(fd_out_);
        if (fd_spill_ >= 0) ::close(fd_spill_);
        fd_out_ = fd_spill_ = -1;
        began_ = resume_ = false;
        return;
    }
    if (fd_out_ >= 0)   ::close(fd_out_);
    if (fd_spill_ >= 0) ::close(fd_spill_);
    if (!path_.empty())       ::unlink(path_.c_str());
    if (!spill_path_.empty()) ::unlink(spill_path_.c_str());
    fd_out_ = fd_spill_ = -1;
    began_ = false;
}

/* ------------------------------------------------------------------ append in place */

/* Other processes holding the file open (/proc/<pid>/fd) or mapped (/proc/<pid>/maps). Processes
 * this user cannot inspect are not counted. */
static std::vector<long> other_users(dev_t dev, ino_t ino) {
    std::vector<long> who;
    DIR* d = ::opendir("/proc");
    if (!d) return who;
    const long me = (long)::getpid();
    while (dirent* e = ::readdir(d)) {
        char* end = nullptr;
        const long pid = std::strtol(e->d_name, &end, 10);
        if (!end || *end || pid <= 0 || pid == me) continue;
        bool hit = false;
        char dir[64];
        std::snprintf(dir, sizeof dir, "/proc/%ld/fd", pid);
        if (DIR* f = ::opendir(dir)) {
            while (dirent* x = ::readdir(f)) {
                if (x->d_name[0] == '.') continue;
                char link[384];
                std::snprintf(link, sizeof link, "%s/%s", dir, x->d_name);
                struct stat st{};
                if (::stat(link, &st) == 0 && st.st_dev == dev && st.st_ino == ino) {
                    hit = true;
                    break;
                }
            }
            ::closedir(f);
        }
        if (!hit) {
            char maps[64];
            std::snprintf(maps, sizeof maps, "/proc/%ld/maps", pid);
            if (FILE* m = std::fopen(maps, "r")) {
                char line[4096];
                while (!hit && std::fgets(line, sizeof line, m)) {
                    unsigned maj = 0, mnr = 0;
                    unsigned long long inode = 0;
                    if (std::sscanf(line, "%*s %*s %*s %x:%x %llu", &maj, &mnr, &inode) == 3 &&
                        inode == (unsigned long long)ino && maj == major(dev) && mnr == minor(dev))
                        hit = true;
                }
                std::fclose(m);
            }
        }
        if (hit) who.push_back(pid);
    }
    ::closedir(d);
    return who;
}

int RadWriter::begin_append(const char* path, const RadFile& old) {
    if (began_) return RAD_E_STATE;
    if (!path || !*path || !old.is_open()) return RAD_E_INVAL;
    path_ = path;
    spill_path_.clear();

    fd_out_ = ::open(path, O_RDWR | O_CLOEXEC);
    if (fd_out_ < 0) { RAD_ERR("%s: %s", path, std::strerror(errno)); return RAD_E_IO; }
    struct stat st{};
    if (::fstat(fd_out_, &st) != 0) {
        RAD_ERR("%s: %s", path, std::strerror(errno));
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_IO;
    }
    /* The file must be unchanged since `old` read it (header bytes and length), or the carried-over
     * directory would name the wrong bytes. */
    if (::pread(fd_out_, &old_hdr_, sizeof old_hdr_, 0) != (ssize_t)sizeof old_hdr_ ||
        std::memcmp(&old_hdr_, &old.header(), sizeof old_hdr_) != 0 ||
        (int64_t)st.st_size != old.size()) {
        RAD_ERR("%s: not the container that was read, or it changed since", path);
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_STATE;
    }
    const std::vector<long> who = other_users(st.st_dev, st.st_ino);
    if (!who.empty()) {
        RAD_ERR("%s is open in %zu other process(es), pid %ld first -- a running engine reads its "
                "header through its mapping, and extending the file rewrites that header. Stop "
                "it first.", path, who.size(), who[0]);
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_STATE;
    }

    old_size_     = (int64_t)st.st_size;
    old_data_off_ = old_hdr_.data_off;
    append_base_  = (old_size_ + (int64_t)RAD_ALIGN_POOL - 1) / RAD_ALIGN_POOL * RAD_ALIGN_POOL;
    fd_spill_ = ::dup(fd_out_);
    spill_base_ = append_base_;
    if (fd_spill_ < 0) {
        RAD_ERR("%s: %s", path, std::strerror(errno));
        ::close(fd_out_);
        fd_out_ = fd_spill_ = -1;
        return RAD_E_IO;
    }
    kept_expert_layers_.clear();
    new_expert_layers_.clear();
    append_ = true;
    began_  = true;
    return RAD_OK;
}

int64_t RadWriter::add_existing(const Weight& w, const RadFile& old, const RadFileEntry& e) {
    if (!began_ || !append_) return RAD_E_STATE;
    if (w.name.empty() || names_.count(w.name)) {
        RAD_ERR("'%s': the container already holds a weight of this name", w.name.c_str());
        return RAD_E_INVAL;
    }
    if (w.expert >= 0) {
        if (new_expert_layers_.count(w.layer)) {
            RAD_ERR("'%s' is layer %d's expert %d, kept where it is, and this run writes other "
                    "experts of that layer past the end: a layer's experts sit at a fixed stride "
                    "from each other, so a layer is kept whole or written whole.",
                    w.name.c_str(), w.layer, w.expert);
            return RAD_E_INVAL;
        }
        kept_expert_layers_.insert(w.layer);
    }
    /* Bytes and encoding are the old entry's; provenance and movement group are the caller's. */
    RadFileEntry n = e;
    n.name        = intern(w.name);
    n.quantizer   = intern(w.quantizer);
    n.options     = intern(w.options);
    n.enc         = intern_encoding(old.encoding(e));
    n.layer       = w.layer;
    n.expert      = w.expert;
    n.slot        = w.slot;
    n.plane_first = (uint64_t)planes_.size();
    for (uint32_t k = 0; k < e.n_planes; ++k) {
        planes_.push_back(old.plane(e, (int)k));
        written_.push_back((int64_t)old.plane(e, (int)k).bytes);
    }
    dir_.push_back(n);
    dir_abs_.push_back(1);
    names_.insert(w.name);
    return (int64_t)dir_.size() - 1;
}

uint32_t RadWriter::intern_encoding(const RadEncoding& e) {
    /* Zero first so padding and unused plane slots are zeros: two converts of one checkpoint are
     * byte-identical, and stray bytes in a caller's unused slots do not create a second row. */
    RadEncoding c;
    std::memset(&c, 0, sizeof c);
    std::memcpy(c.scheme, e.scheme, sizeof c.scheme);
    std::memcpy(c.transform, e.transform, sizeof c.transform);
    c.n_planes = e.n_planes;
    for (int k = 0; k < e.n_planes && k < RAD_ENC_MAX_PLANES; ++k) c.plane[k] = e.plane[k];
    for (size_t i = 0; i < encs_.size(); ++i)
        if (rad_enc_equal(&encs_[i], &c)) return (uint32_t)i;
    encs_.push_back(c);
    return (uint32_t)(encs_.size() - 1);
}

rad_stroff RadWriter::intern(std::string_view s) {
    if (s.empty()) return 0;
    std::string key(s);
    auto it = strmap_.find(key);
    if (it != strmap_.end()) return it->second;
    if (sealed_) late_ = true;
    rad_stroff off = (rad_stroff)strblob_.size();
    strblob_.append(key);
    strblob_.push_back('\0');
    strmap_.emplace(std::move(key), off);
    return off;
}

void RadWriter::meta_i(std::string_view k, int64_t v) {
    if (sealed_) late_ = true;
    RadFileKV kv{}; kv.key = intern(k); kv.type = RAD_P_INT; kv.v.i = v; meta_.push_back(kv);
}
void RadWriter::meta_f(std::string_view k, double v) {
    if (sealed_) late_ = true;
    RadFileKV kv{}; kv.key = intern(k); kv.type = RAD_KV_F64; kv.v.f = v; meta_.push_back(kv);
}
void RadWriter::meta_s(std::string_view k, std::string_view v) {
    if (sealed_) late_ = true;
    RadFileKV kv{}; kv.key = intern(k); kv.type = RAD_P_STR; kv.v.s = intern(v); meta_.push_back(kv);
}

void RadWriter::add_profile(int32_t layer, int32_t expert, float share) {
    if (sealed_) late_ = true;
    RadFileProfile p{}; p.layer = layer; p.expert = expert; p.share = share;
    prof_.push_back(p);
}

/* Movement-unit bookkeeping. A unit is a (layer, expert) pair for a routed expert (its gate/up/down
 * slots adjacent, since an expert is the unit of transfer) and one weight for everything else. */
int RadWriter::check_unit_invariant(const Weight& w, uint64_t off, uint64_t bytes) {
    const bool new_unit = (w.layer != cur_layer_ || w.expert != cur_expert_);
    if (new_unit) { cur_layer_ = w.layer; cur_expert_ = w.expert; }

    if (w.expert < 0) { grp_layer_ = -2; return RAD_OK; }

    if (w.layer != grp_layer_) {
        if (w.expert != 0) {
            RAD_ERR("'%s': layer %d's experts start at %d. A layer's experts must be written "
                    "0..n-1 consecutively or the layer has no fixed stride.",
                    w.name.c_str(), w.layer, w.expert);
            return RAD_E_INVAL;
        }
        grp_layer_      = w.layer;
        grp_n_expert_   = 0;
        grp_n_slot_     = 0;
        grp_slot_seen_  = 0;
        grp_first_off_  = off;
        grp_expert_off_ = off;
        grp_stride_     = 0;
        grp_slot_bytes_.clear();
    }

    if (new_unit) {
        if (w.expert != grp_n_expert_) {
            RAD_ERR("'%s': layer %d expert %d follows expert %d. Experts must be written in "
                    "order.", w.name.c_str(), w.layer, w.expert, grp_n_expert_ - 1);
            return RAD_E_INVAL;
        }
        if (grp_n_expert_ == 1) grp_stride_ = off - grp_first_off_;
        if (grp_n_expert_ >= 1 &&
            off != grp_first_off_ + (uint64_t)grp_n_expert_ * grp_stride_) {
            RAD_ERR("'%s': layer %d expert %d landed at %llu, not base + %d*%llu. The experts in "
                    "a layer differ in size, so the layer has no fixed stride.",
                    w.name.c_str(), w.layer, w.expert, (unsigned long long)off,
                    grp_n_expert_, (unsigned long long)grp_stride_);
            return RAD_E_INVAL;
        }
        if (grp_n_expert_ == 1) grp_n_slot_ = grp_slot_seen_;
        if (grp_n_expert_ >= 1 && grp_slot_seen_ != grp_n_slot_) {
            RAD_ERR("'%s': layer %d expert %d has %d slots where expert 0 has %d.",
                    w.name.c_str(), w.layer, grp_n_expert_ - 1, grp_slot_seen_, grp_n_slot_);
            return RAD_E_INVAL;
        }
        grp_expert_off_ = off;
        grp_slot_seen_  = 0;
        ++grp_n_expert_;
    }

    if (w.slot != grp_slot_seen_) {
        RAD_ERR("'%s': layer %d expert %d slot %d follows slot %d. Slots must be written 0..n-1.",
                w.name.c_str(), w.layer, w.expert, w.slot, grp_slot_seen_ - 1);
        return RAD_E_INVAL;
    }
    /* The reader addresses at most this many slots an expert (RadFile::ExpertGroup::slot_off). */
    constexpr int32_t kMaxSlots = (int32_t)(sizeof RadFile::ExpertGroup{}.slot_off /
                                            sizeof RadFile::ExpertGroup{}.slot_off[0]);
    if (w.slot >= kMaxSlots) {
        RAD_ERR("'%s': layer %d expert %d has more than %d slots, which the directory cannot "
                "address", w.name.c_str(), w.layer, w.expert, kMaxSlots);
        return RAD_E_INVAL;
    }

    /* Every later expert must match expert 0 slot for slot (see grp_slot_bytes_ in radfile.h). */
    if (grp_n_expert_ == 1) {
        grp_slot_bytes_.push_back(bytes);
    } else if ((size_t)w.slot < grp_slot_bytes_.size() && grp_slot_bytes_[(size_t)w.slot] != bytes) {
        RAD_ERR("'%s': layer %d expert %d slot %d is %llu bytes where expert 0's is %llu. The "
                "experts in a layer differ in size, so the layer has no fixed stride.",
                w.name.c_str(), w.layer, w.expert, w.slot, (unsigned long long)bytes,
                (unsigned long long)grp_slot_bytes_[(size_t)w.slot]);
        return RAD_E_INVAL;
    }

    ++grp_slot_seen_;
    return RAD_OK;
}

int64_t RadWriter::add_weight(const Weight& w) {
    if (!began_ || sealed_) return RAD_E_STATE;
    if (w.name.empty() || w.rank == 0 || w.rank > RAD_MAX_RANK) return RAD_E_INVAL;
    if (names_.count(w.name)) {
        RAD_ERR("'%s': the container already holds a weight of this name", w.name.c_str());
        return RAD_E_INVAL;
    }
    if (!rad_enc_valid(&w.enc)) {
        RAD_ERR("'%s': its encoding is not one the core can read", w.name.c_str());
        return RAD_E_INVAL;
    }
    for (uint32_t d = 0; d < w.rank; ++d)
        if (w.shape[d] <= 0) {
            RAD_ERR("'%s': extent %lld in dim %u", w.name.c_str(), (long long)w.shape[d], d);
            return RAD_E_INVAL;
        }
    if (append_ && w.expert >= 0) {
        if (kept_expert_layers_.count(w.layer)) {
            RAD_ERR("'%s' is layer %d's expert %d, and the container extended in place keeps "
                    "experts of that layer: a layer's experts sit at a fixed stride from each "
                    "other, and one written past the end joins no layer. Write the layer's whole "
                    "table again, or convert to a new file.", w.name.c_str(), w.layer, w.expert);
            return RAD_E_INVAL;
        }
        new_expert_layers_.insert(w.layer);
    }

    /* Every entry starts on a movement-unit boundary (up to 4 KiB padding per matrix, tens of MB on
     * a large MoE) so a transfer never straddles a page needlessly. Planes follow at RAD_ALIGN_SUB
     * (a cacheline here), structure-of-arrays: codes stay dense and scales are their own stream. */
    int64_t rows = 0, cols = 0;
    rad_enc_view(w.rank, w.shape, &rows, &cols);
    const uint64_t off = (uint64_t)align_up(blob_bytes_, RAD_ALIGN_UNIT);
    uint64_t end = off;
    RadFileEntry e{};
    e.plane_first = (uint64_t)planes_.size();
    for (int k = 0; k < w.enc.n_planes; ++k) {
        const int64_t bytes = rad_enc_plane_bytes(&w.enc.plane[k], rows, cols);
        if (bytes <= 0) {
            RAD_ERR("'%s': plane %d ('%s') of its encoding has no size over [%lld, %lld]",
                    w.name.c_str(), k, w.enc.plane[k].role, (long long)rows, (long long)cols);
            planes_.resize((size_t)e.plane_first);
            written_.resize((size_t)e.plane_first);
            return RAD_E_INVAL;
        }
        RadFilePlane p{};
        p.offset = (uint64_t)align_up((int64_t)end, RAD_ALIGN_SUB);
        p.bytes  = (uint64_t)bytes;
        end = p.offset + p.bytes;
        planes_.push_back(p);
        written_.push_back(0);
    }
    const int st = check_unit_invariant(w, off, end - off);
    if (st < 0) {
        planes_.resize((size_t)e.plane_first);
        written_.resize((size_t)e.plane_first);
        return st;
    }

    e.name      = intern(w.name);
    e.quantizer = intern(w.quantizer);
    e.options   = intern(w.options);
    e.enc       = intern_encoding(w.enc);
    e.rank      = w.rank;
    for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) e.shape[i] = i < w.rank ? w.shape[i] : 0;
    e.layer     = w.layer;
    e.expert    = w.expert;
    e.slot      = w.slot;
    e.n_planes  = (uint32_t)w.enc.n_planes;
    e.offset    = off;             /* blob-relative; finish() adds data_off */
    e.bytes     = end - off;
    blob_bytes_ = (int64_t)end;

    dir_.push_back(e);
    dir_abs_.push_back(0);
    names_.insert(w.name);
    return (int64_t)dir_.size() - 1;
}

int64_t RadWriter::add_weight(const Weight& w, const void* const* planes) {
    const int64_t idx = add_weight(w);
    if (idx < 0) return idx;
    for (int k = 0; k < w.enc.n_planes; ++k)
        RAD_TRY(write_plane(idx, k, 0, planes[k], plane_bytes(idx, k)));
    return idx;
}

int64_t RadWriter::plane_bytes(int64_t idx, int k) const {
    if (idx < 0 || idx >= (int64_t)dir_.size() || k < 0 || (uint32_t)k >= dir_[idx].n_planes)
        return RAD_E_INVAL;
    return (int64_t)planes_[dir_[idx].plane_first + (uint64_t)k].bytes;
}

int RadWriter::write_plane(int64_t idx, int k, int64_t off, const void* data, int64_t bytes) {
    if (!began_) return RAD_E_STATE;
    if (idx < 0 || idx >= (int64_t)dir_.size() || dir_abs_[(size_t)idx] || k < 0 ||
        (uint32_t)k >= dir_[idx].n_planes)
        return RAD_E_INVAL;
    const size_t pi = (size_t)(dir_[idx].plane_first + (uint64_t)k);
    const RadFilePlane& p = planes_[pi];
    if (off < 0 || bytes < 0 || (uint64_t)off > p.bytes || (uint64_t)bytes > p.bytes - (uint64_t)off ||
        (bytes > 0 && !data)) {
        RAD_ERR("weight %lld plane %d: %lld bytes at %lld do not fit its %llu", (long long)idx, k,
                (long long)bytes, (long long)off, (unsigned long long)p.bytes);
        return RAD_E_INVAL;
    }
    const uint8_t* q = (const uint8_t*)data;
    int64_t at = spill_base_ + (int64_t)p.offset + off, n = bytes;
    while (n > 0) {
        const ssize_t w = ::pwrite(fd_spill_, q, (size_t)n, (off_t)at);
        if (w < 0) {
            if (errno == EINTR) continue;
            RAD_ERR("%s: %s", append_ ? path_.c_str() : spill_path_.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        q += w; n -= w; at += w;
    }
    written_[pi] += bytes;
    return RAD_OK;
}

/* Every reserved byte must have been written; a short plane would be zeros indistinguishable from
 * codes. Counted, not range-tracked: overlapping writes would pass, but no producer writes a byte
 * twice. */
int RadWriter::check_complete() const {
    for (size_t i = 0; i < dir_.size(); ++i) {
        if (dir_abs_[i]) continue;
        for (uint32_t k = 0; k < dir_[i].n_planes; ++k) {
            const size_t pi = (size_t)(dir_[i].plane_first + k);
            if (written_[pi] != (int64_t)planes_[pi].bytes) {
                RAD_ERR("'%s' plane %u: %lld of its %llu bytes were written",
                        strblob_.c_str() + dir_[i].name, k, (long long)written_[pi],
                        (unsigned long long)planes_[pi].bytes);
                return RAD_E_STATE;
            }
        }
    }
    return RAD_OK;
}

/* A serialised vocab section's arrays rebased from section-relative to file offsets. */
static void rebase_vocab(std::vector<uint8_t>& blob, uint64_t at) {
    auto* vh = (RadVocabHeader*)blob.data();
    if (vh->tok_text_off)  vh->tok_text_off  += at;
    if (vh->tok_score_off) vh->tok_score_off += at;
    if (vh->tok_type_off)  vh->tok_type_off  += at;
    if (vh->merge_off)     vh->merge_off     += at;
    if (vh->step_off)      vh->step_off      += at;
}

int RadWriter::set_aux_vocab_section(const void* blob, int64_t bytes) {
    std::vector<uint8_t> keep;
    keep.swap(vocab_blob_);
    const bool had = have_vocab_;
    const int s = set_vocab_section(blob, bytes);
    keep.swap(vocab_blob_);
    have_vocab_ = had;
    if (s < 0) return s;
    aux_vocab_blob_.assign((const uint8_t*)blob, (const uint8_t*)blob + bytes);
    have_aux_vocab_ = true;
    return RAD_OK;
}

int RadWriter::set_vocab_section(const void* blob, int64_t bytes) {
    if (!began_ || sealed_) return RAD_E_STATE;
    if (!blob || bytes < (int64_t)sizeof(RadVocabHeader)) {
        RAD_ERR("the vocab section is %lld bytes, shorter than its own header (%zu)",
                (long long)bytes, sizeof(RadVocabHeader));
        return RAD_E_INVAL;
    }
    /* Check now what the reader would refuse at open, before a long convert is wasted. */
    const RadVocabHeader* h = (const RadVocabHeader*)blob;
    auto fits = [&](uint64_t off, uint64_t n) {
        return n == 0 || (off <= (uint64_t)bytes && n <= (uint64_t)bytes - off);
    };
    if (!fits(h->tok_text_off,  (uint64_t)h->n_tokens * sizeof(rad_stroff)) ||
        !fits(h->tok_score_off, h->tok_score_off ? (uint64_t)h->n_tokens * sizeof(float) : 0) ||
        !fits(h->tok_type_off,  h->tok_type_off ? h->n_tokens : 0) ||
        !fits(h->merge_off,     (uint64_t)h->n_merges * 2 * sizeof(uint32_t)) ||
        !fits(h->step_off,      (uint64_t)h->n_steps * sizeof(RadVocabStep)) ||
        (h->n_tokens && !h->tok_text_off) || (h->n_merges && !h->merge_off) ||
        (h->n_steps && !h->step_off)) {
        RAD_ERR("the vocab section's arrays do not fit inside its %lld bytes, or one its count "
                "names is absent. Its offsets must be "
                "SECTION-RELATIVE -- serialise with a section_file_off of 0 and let finish() "
                "rebase them.", (long long)bytes);
        return RAD_E_INVAL;
    }

    vocab_blob_.assign((const uint8_t*)blob, (const uint8_t*)blob + bytes);
    have_vocab_ = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ finish */
static int write_all(int fd, const void* p, int64_t n) {
    const uint8_t* q = (const uint8_t*)p;
    while (n > 0) {
        ssize_t w = ::write(fd, q, (size_t)n);
        if (w < 0) { if (errno == EINTR) continue; return RAD_E_IO; }
        q += w; n -= w;
    }
    return RAD_OK;
}

static int pwrite_all(int fd, const void* p, int64_t n, int64_t at) {
    const uint8_t* q = (const uint8_t*)p;
    while (n > 0) {
        ssize_t w = ::pwrite(fd, q, (size_t)n, (off_t)at);
        if (w < 0) { if (errno == EINTR) continue; return RAD_E_IO; }
        q += w; n -= w; at += w;
    }
    return RAD_OK;
}

static int pad_file(int fd, int64_t n) {
    static const uint8_t zero[65536] = {0};
    while (n > 0) {
        int64_t c = std::min<int64_t>(n, (int64_t)sizeof zero);
        RAD_TRY(write_all(fd, zero, c));
        n -= c;
    }
    return RAD_OK;
}

/* Sections in header order, 8-aligned, then the blob at a 2 MiB boundary so the mapping can use
 * huge pages. Interns the header's own strings, so it is the last thing that may. */
int64_t RadWriter::fill_header(RadFileHeader* hp, int64_t off) {
    auto place8 = [&](int64_t bytes) {
        off = align_up(off, 8);
        int64_t at = off;
        off += bytes;
        return at;
    };

    RadFileHeader& h = *hp;
    h = RadFileHeader{};
    h.magic       = RAD_MAGIC;
    h.version     = RAD_FORMAT_VER;
    h.arch_id     = intern(arch_);
    h.model_name  = intern(model_);
    h.quant       = intern(quant_);
    h.recipe      = intern(recipe_);
    h.created_by  = intern(created_by_);

    /* Interning is done: everything after this point only reads the blob. */
    h.str_off    = (uint64_t)place8((int64_t)strblob_.size());
    h.str_bytes  = strblob_.size();
    h.meta_off   = (uint64_t)place8((int64_t)(meta_.size() * sizeof(RadFileKV)));
    h.meta_count = meta_.size();
    h.dir_off    = (uint64_t)place8((int64_t)(dir_.size() * sizeof(RadFileEntry)));
    h.dir_count  = dir_.size();
    h.plane_off  = (uint64_t)place8((int64_t)(planes_.size() * sizeof(RadFilePlane)));
    h.plane_count= planes_.size();
    h.enc_off    = (uint64_t)place8((int64_t)(encs_.size() * sizeof(RadEncoding)));
    h.enc_count  = encs_.size();
    h.vocab_off  = (uint64_t)place8((int64_t)vocab_blob_.size());
    h.vocab_bytes= have_vocab_ ? vocab_blob_.size() : 0;
    if (have_aux_vocab_) {
        h.aux_vocab_off   = (uint64_t)place8((int64_t)aux_vocab_blob_.size());
        h.aux_vocab_bytes = aux_vocab_blob_.size();
    }
    h.prof_off   = (uint64_t)place8((int64_t)(prof_.size() * sizeof(RadFileProfile)));
    h.prof_count = prof_.size();
    return off;
}

void RadWriter::layout(RadFileHeader* hp) {
    const int64_t off = fill_header(hp, (int64_t)sizeof(RadFileHeader));
    hp->data_off   = (uint64_t)align_up(off, RAD_ALIGN_POOL);
    hp->data_bytes = (uint64_t)blob_bytes_;
    hp->file_bytes = hp->data_off + hp->data_bytes;
}

int RadWriter::seal() {
    if (!began_ || append_ || sealed_) return RAD_E_STATE;
    for (int64_t n : written_)
        if (n) {
            RAD_ERR("%s: seal() after a plane was written; the blob is already in the spill",
                    path_.c_str());
            return RAD_E_STATE;
        }
    layout(&hdr_);
    const int fd = ::dup(fd_out_);
    if (fd < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); return RAD_E_IO; }
    ::close(fd_spill_);
    ::unlink(spill_path_.c_str());
    spill_path_.clear();
    fd_spill_   = fd;
    spill_base_ = (int64_t)hdr_.data_off;
    sealed_     = true;
    return RAD_OK;
}

int RadWriter::finish() {
    if (!began_) return RAD_E_STATE;
    if (late_) {
        RAD_ERR("%s: a table changed after seal() fixed the layout", path_.c_str());
        abort();
        return RAD_E_STATE;
    }
    if (check_complete() < 0) { abort(); return RAD_E_STATE; }
    if (append_) return finish_append();

    RadFileHeader h{};
    if (sealed_) h = hdr_;
    else layout(&h);

    /* Blob-relative to absolute: one add each. data_off is 2 MiB-aligned and entries are 4 KiB-
     * aligned within the blob, so alignment is preserved. */
    for (auto& e : dir_) e.offset += h.data_off;
    for (auto& p : planes_) p.offset += h.data_off;
    if (have_vocab_) rebase_vocab(vocab_blob_, h.vocab_off);
    if (have_aux_vocab_) rebase_vocab(aux_vocab_blob_, h.aux_vocab_off);

    int st = RAD_OK;
    int64_t at = 0;
    auto emit = [&](const void* p, int64_t bytes, int64_t want_at) {
        if (st < 0) return;
        if (want_at > at) { st = pad_file(fd_out_, want_at - at); if (st < 0) return; at = want_at; }
        st = write_all(fd_out_, p, bytes);
        at += bytes;
    };

    emit(&h, (int64_t)sizeof h, 0);
    emit(strblob_.data(), (int64_t)strblob_.size(), (int64_t)h.str_off);
    emit(meta_.data(), (int64_t)(meta_.size() * sizeof(RadFileKV)), (int64_t)h.meta_off);
    emit(dir_.data(),  (int64_t)(dir_.size()  * sizeof(RadFileEntry)), (int64_t)h.dir_off);
    emit(planes_.data(), (int64_t)(planes_.size() * sizeof(RadFilePlane)), (int64_t)h.plane_off);
    emit(encs_.data(), (int64_t)(encs_.size() * sizeof(RadEncoding)), (int64_t)h.enc_off);
    if (have_vocab_) emit(vocab_blob_.data(), (int64_t)vocab_blob_.size(), (int64_t)h.vocab_off);
    if (have_aux_vocab_)
        emit(aux_vocab_blob_.data(), (int64_t)aux_vocab_blob_.size(),
             (int64_t)h.aux_vocab_off);
    emit(prof_.data(), (int64_t)(prof_.size() * sizeof(RadFileProfile)), (int64_t)h.prof_off);
    if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }

    if (at < (int64_t)h.data_off) {
        st = pad_file(fd_out_, (int64_t)h.data_off - at);
        if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }
        at = (int64_t)h.data_off;
    }

    /* Sealed: every plane is already at its final offset. Set the length explicitly, since the
     * blob's tail may be unwritten alignment. A failure of either leaves a file that is short or
     * not durable, so it fails the write rather than report a container that is not there. */
    if (sealed_) {
        if (::ftruncate(fd_out_, (off_t)h.file_bytes) != 0 || ::fsync(fd_out_) != 0) {
            RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno));
            abort();
            return RAD_E_IO;
        }
        ::close(fd_out_);   fd_out_ = -1;
        ::close(fd_spill_); fd_spill_ = -1;
        began_ = false;
        return RAD_OK;
    }

    /* Splice the spill in with copy_file_range (in-kernel, reflinked on btrfs/xfs), falling back
     * to read/write where unsupported (tmpfs, older kernels). The spill is exactly the blob's
     * length. */
    if (::lseek(fd_spill_, 0, SEEK_SET) < 0) {
        RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno)); abort(); return RAD_E_IO;
    }
    /* The spill is freed as it is copied. Otherwise the splice needs twice the container's size
     * free (hundreds of GB) until the spill is unlinked. Punching holes behind the copy (ext4, xfs,
     * btrfs) returns blocks immediately, bounding peak disk use to one container plus a grain;
     * where unsupported, fallocate fails and the copy proceeds unchanged. */
    int64_t left = blob_bytes_;
    int64_t done = 0, punched = 0;
    auto punch_behind = [&](bool final_grain) {
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE)
        /* 256 MiB grains: the syscall is negligible against the copy, as is the residual peak. */
        const int64_t grain = 256ll << 20;
        const int64_t len = done - punched;
        if (len <= 0 || (!final_grain && len < grain)) return;
        if (::fallocate(fd_spill_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                        (off_t)punched, (off_t)len) == 0) punched = done;
#else
        (void)final_grain;
#endif
    };

#if defined(__linux__) && defined(SYS_copy_file_range)
    while (left > 0) {
        /* An explicit input offset, so the punch and the read() fallback know where the copy
         * reached. */
        loff_t oi = (loff_t)done;
        ssize_t n = (ssize_t)syscall(SYS_copy_file_range, fd_spill_, &oi,
                                     fd_out_, (loff_t*)nullptr, (size_t)left, 0u);
        if (n <= 0) break;
        left -= n;
        done += n;
        punch_behind(false);
    }
#endif
    if (left > 0) {
        if (::lseek(fd_spill_, (off_t)done, SEEK_SET) < 0) {
            RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno)); abort(); return RAD_E_IO;
        }
        std::vector<uint8_t> buf(1 << 20);
        while (left > 0) {
            ssize_t r = ::read(fd_spill_, buf.data(), (size_t)std::min<int64_t>(left, (int64_t)buf.size()));
            if (r < 0) { if (errno == EINTR) continue; RAD_ERR("%s: %s", spill_path_.c_str(),
                                                               std::strerror(errno)); abort(); return RAD_E_IO; }
            if (r == 0) { RAD_ERR("%s: short read splicing the data blob", spill_path_.c_str());
                          abort(); return RAD_E_IO; }
            st = write_all(fd_out_, buf.data(), r);
            if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }
            left -= r;
            done += r;
            punch_behind(false);
        }
    }
    punch_behind(true);

    if (::fsync(fd_out_) != 0) {
        RAD_ERR("%s: fsync: %s", path_.c_str(), std::strerror(errno));
        abort();
        return RAD_E_IO;
    }
    ::close(fd_out_);   fd_out_ = -1;
    ::close(fd_spill_); fd_spill_ = -1;
    ::unlink(spill_path_.c_str());
    began_ = false;
    return RAD_OK;
}

/* The new weights are already past the old end (write_plane()); write the tables, then the
 * header last. */
int RadWriter::finish_append() {
    blob_bytes_ = align_up(blob_bytes_, RAD_ALIGN_UNIT);
    const int64_t blob_end = append_base_ + blob_bytes_;

    RadFileHeader h{};
    const int64_t off = fill_header(&h, blob_end);

    /* The blob spans the old blob and the new weights, still pool-aligned at its start, with the
     * old tail's padding inside. */
    h.data_off   = old_data_off_;
    h.data_bytes = (uint64_t)(blob_end - (int64_t)old_data_off_);
    h.file_bytes = (uint64_t)off;

    for (size_t i = 0; i < dir_.size(); ++i)
        if (!dir_abs_[i]) dir_[i].offset += (uint64_t)append_base_;
    for (size_t i = 0; i < dir_.size(); ++i)
        if (!dir_abs_[i])
            for (uint32_t k = 0; k < dir_[i].n_planes; ++k)
                planes_[dir_[i].plane_first + k].offset += (uint64_t)append_base_;
    if (have_vocab_) rebase_vocab(vocab_blob_, h.vocab_off);
    if (have_aux_vocab_) rebase_vocab(aux_vocab_blob_, h.aux_vocab_off);

    int st = RAD_OK;
    auto put = [&](const void* p, int64_t bytes, uint64_t at) {
        if (st >= 0 && bytes > 0) st = pwrite_all(fd_out_, p, bytes, (int64_t)at);
    };
    put(strblob_.data(), (int64_t)strblob_.size(), h.str_off);
    put(meta_.data(), (int64_t)(meta_.size() * sizeof(RadFileKV)), h.meta_off);
    put(dir_.data(),  (int64_t)(dir_.size()  * sizeof(RadFileEntry)), h.dir_off);
    put(planes_.data(), (int64_t)(planes_.size() * sizeof(RadFilePlane)), h.plane_off);
    put(encs_.data(), (int64_t)(encs_.size() * sizeof(RadEncoding)), h.enc_off);
    if (have_vocab_) put(vocab_blob_.data(), (int64_t)vocab_blob_.size(), h.vocab_off);
    if (have_aux_vocab_)
        put(aux_vocab_blob_.data(), (int64_t)aux_vocab_blob_.size(),
            h.aux_vocab_off);
    put(prof_.data(), (int64_t)(prof_.size() * sizeof(RadFileProfile)), h.prof_off);
    if (st >= 0 && ::ftruncate(fd_out_, (off_t)off) != 0) st = RAD_E_IO;
    /* Make everything durable before the new header names it. */
    if (st >= 0 && ::fsync(fd_out_) != 0) st = RAD_E_IO;
    if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }

    /* The way back: the old header and length. The old tables are still where that header
     * points, so restoring it and truncating recovers the file byte for byte. */
    {
        const std::string bak = path_ + ".pre-append";
        const std::string tmp = bak + ".tmp";
        const int fb = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        const int64_t len = old_size_;
        if (fb < 0 || write_all(fb, &old_hdr_, sizeof old_hdr_) < 0 ||
            write_all(fb, &len, sizeof len) < 0 || ::fsync(fb) != 0) {
            RAD_ERR("%s: %s", tmp.c_str(), std::strerror(errno));
            if (fb >= 0) ::close(fb);
            abort();
            return RAD_E_IO;
        }
        ::close(fb);
        if (::rename(tmp.c_str(), bak.c_str()) != 0) {
            RAD_ERR("%s: %s", bak.c_str(), std::strerror(errno));
            abort();
            return RAD_E_IO;
        }
    }

    if (pwrite_all(fd_out_, &h, (int64_t)sizeof h, 0) < 0 || ::fsync(fd_out_) != 0) {
        RAD_ERR("%s: writing the header: %s", path_.c_str(), std::strerror(errno));
        abort();
        return RAD_E_IO;
    }
    ::close(fd_out_);   fd_out_ = -1;
    ::close(fd_spill_); fd_spill_ = -1;
    began_ = append_ = false;
    return RAD_OK;
}

}  /* namespace rad */
