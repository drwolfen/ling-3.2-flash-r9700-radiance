/* stallwatch.cpp -- see stallwatch.h. */
#include "util/stallwatch.h"

#include "rad_internal.h"
#include "rad_rust_ffi.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <execinfo.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace rad {

namespace {

std::string read_first_line(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (f) std::getline(f, s);
    return s;
}


bool is_ioctl(long nr) { return nr == SYS_ioctl; }

/* ---- the stack of a thread that waits in user space, taken by a signal it handles itself ---- */

constexpr int kMaxFrames = 48;
std::atomic<pid_t> g_want_tid{0};
std::atomic<int>   g_have{0};
void*              g_frames[kMaxFrames];
int                g_n_frames = 0;

void on_stack_signal(int) {
    if ((pid_t)syscall(SYS_gettid) != g_want_tid.load(std::memory_order_acquire)) return;
    g_n_frames = backtrace(g_frames, kMaxFrames);
    g_have.store(1, std::memory_order_release);
}

/* A real-time signal nothing else in the process uses (glibc keeps the first few for itself). */
int stack_signal() { return SIGRTMIN + 7; }

std::once_flag g_install_once;
void install_stack_handler() {
    std::call_once(g_install_once, [] {
        /* backtrace() loads its unwinder on first use; done here, outside any handler. */
        void* prime[2];
        (void)backtrace(prime, 2);
        struct sigaction sa {};
        sa.sa_handler = on_stack_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        sigaction(stack_signal(), &sa, nullptr);
    });
}


}  /* namespace */

std::string stall_module_offset(uintptr_t addr) {
    /* Relative to the module's load base (lowest mapping start minus its file offset), which is
     * what addr2line takes for PIC code. The file offset differs where the linker places a
     * segment at an address unlike its file position, as lld does. */
    struct Map { unsigned long lo, hi, off; std::string path; };
    std::vector<Map> maps;
    {
        std::ifstream f("/proc/self/maps");
        std::string line;
        while (std::getline(f, line)) {
            Map m{};
            char path[512] = "";
            if (std::sscanf(line.c_str(), "%lx-%lx %*s %lx %*s %*s %511s", &m.lo, &m.hi, &m.off,
                            path) < 3)
                continue;
            m.path = path;
            maps.push_back(std::move(m));
        }
    }
    for (const Map& m : maps) {
        if (addr < m.lo || addr >= m.hi) continue;
        if (m.path.empty() || m.path[0] != '/') return fmt("0x%lx", (unsigned long)addr);
        unsigned long base = m.lo - m.off;
        for (const Map& o : maps)
            if (o.path == m.path && o.lo - o.off < base) base = o.lo - o.off;
        const size_t slash = m.path.rfind('/');
        return fmt("%s+0x%lx", m.path.c_str() + slash + 1, (unsigned long)(addr - base));
    }
    return fmt("0x%lx", (unsigned long)addr);
}

std::string stall_decode_syscall(const std::string& line) {
    std::string buf(512, '\0');
    const size_t need = rad_rust_stall_decode_syscall(line.c_str(), buf.data(), buf.size());
    if (need >= buf.size()) {
        buf.resize(need + 1);
        rad_rust_stall_decode_syscall(line.c_str(), buf.data(), buf.size());
    }
    buf.resize(need);
    return buf;
}

std::string stall_describe_thread(pid_t tid, bool stack) {
    std::string buf(2048, '\0');
    const size_t need = rad_rust_stall_describe_thread((int32_t)tid, stack ? 1 : 0, buf.data(), buf.size());
    if (need >= buf.size()) {
        buf.resize(need + 1);
        rad_rust_stall_describe_thread((int32_t)tid, stack ? 1 : 0, buf.data(), buf.size());
    }
    buf.resize(need);
    return buf;
}

struct StallWatch::Impl {
    std::string             phase;
    uint64_t                quiet_ns = 0;
    uint64_t                poll_ns = 0;
    pid_t                   holder = 0;
    std::mutex              mu;
    std::condition_variable cv;
    bool                    stop = false;
    std::thread             th;

    void report(uint64_t silent_ns) {
        const pid_t me = (pid_t)syscall(SYS_gettid);
        std::string others;
        int n_others = 0;
        if (DIR* d = opendir("/proc/self/task")) {
            while (dirent* e = readdir(d)) {
                const pid_t t = (pid_t)std::atoi(e->d_name);
                if (t <= 0 || t == holder || t == me) continue;
                long nr = -1;
                std::sscanf(read_first_line(fmt("/proc/self/task/%d/syscall", (int)t)).c_str(),
                            "%ld", &nr);
                if (!is_ioctl(nr)) continue;
                if (n_others++ < 8) others += "\n  also in a driver call: " +
                                              stall_describe_thread(t, false);
            }
            closedir(d);
        }
        if (n_others > 8) others += fmt("\n  and %d more threads in a driver call", n_others - 8);
        RAD_WARN("%s: nothing has been logged for %.0f s since the line above. The thread doing "
                 "the %s is %s%s\n  A report of a %s that stops here should include these lines.",
                 phase.c_str(), (double)silent_ns / 1e9, phase.c_str(),
                 stall_describe_thread(holder, true).c_str(), others.c_str(), phase.c_str());
    }

    void run(const std::atomic<uint64_t>& beat) {
        uint64_t since = rad_mono_ns();       /* the start of the current silence */
        uint64_t own = 0;                     /* the time of this watch's own last report */
        uint64_t next = quiet_ns;             /* the silence that is reported next */
        std::unique_lock<std::mutex> lk(mu);
        while (!cv.wait_for(lk, std::chrono::nanoseconds(poll_ns), [&] { return stop; })) {
            const uint64_t last = std::max(log_last_line_ns(),
                                           beat.load(std::memory_order_relaxed));
            if (last > since && last != own) { since = last; next = quiet_ns; }
            const uint64_t now = rad_mono_ns();
            if (now - since < next) continue;
            lk.unlock();
            report(now - since);
            lk.lock();
            own = log_last_line_ns();
            next *= 2;
        }
    }
};

StallWatch::StallWatch(const char* phase, uint64_t quiet_ms) : p_(std::make_unique<Impl>()) {
    p_->phase = phase ? phase : "phase";
    p_->quiet_ns = quiet_ms * 1000000ull;
    /* A quarter of the quiet interval, so a report is at most that late, and at most a second. */
    p_->poll_ns = std::max<uint64_t>(1000000ull, std::min<uint64_t>(1000000000ull,
                                                                    p_->quiet_ns / 4));
    p_->holder = (pid_t)syscall(SYS_gettid);
    install_stack_handler();
    p_->th = std::thread([this] { p_->run(beat_); });
}

void StallWatch::progress() { beat_.store(rad_mono_ns(), std::memory_order_relaxed); }

StallWatch::~StallWatch() {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->stop = true;
    }
    p_->cv.notify_all();
    if (p_->th.joinable()) p_->th.join();
}

}  /* namespace rad */
