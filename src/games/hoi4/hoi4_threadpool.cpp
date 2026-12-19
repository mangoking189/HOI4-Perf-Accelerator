#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include "hoi4_threadpool.h"
#include "hoi4_sigs.h"
#include "hook_util.h"
#include "os_tune.h"
#include "fpu_guard.h"
#include "threadpool_tamer.h"
#include "waitpkg_wait.h"
#include "async_log.h"
#include "x64_len_dec.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace hoi4_tp {

namespace {

ThreadPoolConfig g_cfg{};
uint32_t         g_log_ch = eng::log::kInvalidChannel;

template <typename T>
struct alignas(64) PaddedAtomic {
    std::atomic<T> val;
    constexpr explicit PaddedAtomic(T init = T{}) noexcept : val(init) {}
    T load(std::memory_order mo = std::memory_order_seq_cst) const noexcept { return val.load(mo); }
    void store(T x, std::memory_order mo = std::memory_order_seq_cst) noexcept { val.store(x, mo); }
    T fetch_add(T x, std::memory_order mo = std::memory_order_seq_cst) noexcept { return val.fetch_add(x, mo); }
};
static_assert(sizeof(PaddedAtomic<uint64_t>) == 64u, "PaddedAtomic<uint64_t> must be 64B");
static_assert(sizeof(PaddedAtomic<uint32_t>) == 64u, "PaddedAtomic<uint32_t> must be 64B");

alignas(64) uint32_t g_off_task_impl               = 0u;
uint32_t             g_off_task_state              = 0u;
uint32_t             g_off_worker_prio             = 0u;
uint32_t             g_perf_normal_slots           = 7u;
uint64_t             g_tsc_per_us                  = 3500ULL;
uint64_t             g_spin_hold_perf_tsc          = 0ULL;
uint64_t             g_spin_hold_eff_tsc           = 0ULL;
uint64_t             g_recent_work_window_tsc      = 0ULL;
uint64_t             g_last_work_update_stride_tsc = 0ULL;
bool                 g_has_waitpkg                 = false;

using FnTaskWait      = void(__fastcall*)(const void* task);
using FnTaskMgrInit   = void*(__fastcall*)(void* mgr, void* name_str, int32_t num_normal, int32_t num_low);
using FnWorkerEntry   = uint64_t(__fastcall*)(void* worker_ctx);
using FnWorkerTryPop  = uint8_t(__fastcall*)(void* worker_ctx, void** out_task);
using FnQueueTryPop    = uint8_t(__fastcall*)(void* queue_ptr, void** out_task);
using FnWorkerWake     = void(__fastcall*)(void* lane_ptr, int32_t wake_all);
using FnWorkerWakeN    = void(__fastcall*)(void* lane_ptr, int32_t count);
using FnWorkerWakeSlot = void(__fastcall*)(void* slot_ptr);

FnTaskWait       g_orig_task_wait      = nullptr;
FnTaskMgrInit    g_orig_task_init      = nullptr;
FnWorkerEntry    g_orig_worker_entry   = nullptr;
FnWorkerTryPop   g_orig_try_pop        = nullptr;
FnQueueTryPop    g_fn_localq_try_pop   = nullptr;
FnQueueTryPop    g_fn_globalq_try_pop  = nullptr;
FnWorkerWake     g_fn_worker_wake      = nullptr;
FnWorkerWake     g_orig_worker_wake    = nullptr;
FnWorkerWakeN    g_orig_worker_wake_n  = nullptr;
FnWorkerWakeSlot g_fn_worker_wake_slot = nullptr;

PaddedAtomic<uint64_t> g_wait_calls{0};
PaddedAtomic<uint64_t> g_wait_fast_hits{0};
PaddedAtomic<uint64_t> g_wait_spin_hits{0};
PaddedAtomic<uint64_t> g_wait_yield_loops{0};
PaddedAtomic<uint64_t> g_fast_pop_hits{0};
PaddedAtomic<uint64_t> g_waitpkg_spins{0};
PaddedAtomic<uint64_t> g_worker_wake_n_fixed{0};
PaddedAtomic<uint64_t> g_worker_wake0_fixed{0};
PaddedAtomic<uint64_t> g_worker_cascade_wakes{0};
PaddedAtomic<uint32_t> g_in_hourly_tick{0};
PaddedAtomic<uint64_t> g_last_work_tsc{0};

alignas(64) std::atomic<int32_t> g_lane_holding[3 * 16]{};

struct LaneHoldGuard {
    std::atomic<int32_t>& counter;
    explicit LaneHoldGuard(std::atomic<int32_t>& c) noexcept : counter(c) {
        counter.fetch_add(1, std::memory_order_acq_rel);
    }
    ~LaneHoldGuard() noexcept {
        counter.fetch_sub(1, std::memory_order_release);
    }
    LaneHoldGuard(const LaneHoldGuard&) = delete;
    LaneHoldGuard& operator=(const LaneHoldGuard&) = delete;
};

inline bool HasQueuedItems(const volatile int32_t* head, const volatile int32_t* tail) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(*head) - static_cast<uint32_t>(*tail)) > 0;
}

inline int32_t QueuedItemCount(const volatile int32_t* head, const volatile int32_t* tail) noexcept {
    const int32_t diff = static_cast<int32_t>(static_cast<uint32_t>(*head) - static_cast<uint32_t>(*tail));
    if (diff <= 0) return 0;
    return (diff > 1024) ? 1024 : diff;
}

inline void PrefetchQueueControl(const uint8_t* queue) noexcept {
    if (!queue) return;
    _mm_prefetch(reinterpret_cast<const char*>(queue), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(queue + 0x40u), _MM_HINT_T0);
}

inline void PrefetchTaskBody(const void* task) noexcept {
    if (task) {
        _mm_prefetch(reinterpret_cast<const char*>(task), _MM_HINT_T0);
    }
}

thread_local bool     t_is_ecore_worker = false;
thread_local uint64_t t_last_work_tsc   = 0ULL;

// Worker contexts live for a task-manager worker's lifetime. Cache its queue
// view once rather than rebuilding the same pointer chain for every task pop.
struct WorkerHotContext {
    const void* worker_ctx = nullptr;
    uint8_t* manager = nullptr;
    uint8_t* lane = nullptr;
    uint8_t* local_queue = nullptr;
    uint8_t* global_header = nullptr;
    uint8_t** global_header_slot = nullptr;
    uint8_t* global_queue = nullptr;
    const volatile uint8_t* stop_flag = nullptr;
    const volatile int32_t* active_run = nullptr;
    const volatile int32_t* local_head = nullptr;
    const volatile int32_t* local_tail = nullptr;
    const volatile int32_t* global_head = nullptr;
    const volatile int32_t* global_tail = nullptr;
    int32_t priority = -1;
    uint32_t lane_index = 0u;
    bool ready = false;
};

thread_local WorkerHotContext t_worker_hot{};

bool BuildWorkerHotContext(const void* worker_ctx, WorkerHotContext& out) noexcept {
    if (!worker_ctx || g_off_worker_prio == 0u) {
        out = {};
        return false;
    }

    auto* const worker = reinterpret_cast<uint8_t*>(const_cast<void*>(worker_ctx));
    auto* const manager = *reinterpret_cast<uint8_t**>(worker);
    const int32_t priority =
        *reinterpret_cast<const int32_t*>(worker + g_off_worker_prio);
    if (!manager || priority < 0 || priority > 2) {
        out = {};
        return false;
    }

    const uint32_t lane_index =
        (priority == 2) ? 0u : ((priority == 0) ? 2u : 1u);
    auto* const lane = manager + 0x100u + static_cast<size_t>(lane_index) * 0x2C0u;
    auto* const local_queue = worker + 0x100u;
    auto* const global_header_slot = reinterpret_cast<uint8_t**>(lane + 0x298u);
    auto* const global_header = *global_header_slot;
    auto* const global_queue = global_header ? (global_header + 0x80u) : nullptr;

    out = {};
    out.worker_ctx = worker_ctx;
    out.manager = manager;
    out.lane = lane;
    out.local_queue = local_queue;
    out.global_header = global_header;
    out.global_header_slot = global_header_slot;
    out.global_queue = global_queue;
    out.stop_flag = reinterpret_cast<const volatile uint8_t*>(worker + 0x13u);
    out.active_run = reinterpret_cast<const volatile int32_t*>(lane + 0x40u);
    out.local_head = reinterpret_cast<const volatile int32_t*>(local_queue);
    out.local_tail = reinterpret_cast<const volatile int32_t*>(local_queue + 0x40u);
    out.global_head = global_queue
        ? reinterpret_cast<const volatile int32_t*>(global_queue) : nullptr;
    out.global_tail = global_queue
        ? reinterpret_cast<const volatile int32_t*>(global_queue + 0x40u) : nullptr;
    out.priority = priority;
    out.lane_index = lane_index;
    out.ready = true;
    return true;
}

std::atomic<uint32_t> g_pinned_perf{0};
std::atomic<uint32_t> g_pinned_eff{0};
std::atomic<uint32_t> g_normal_worker_seq{0};
std::atomic<int32_t>  g_init_norm_orig{0};
std::atomic<int32_t>  g_init_norm_clamped{0};
std::atomic<int32_t>  g_init_low_orig{0};
std::atomic<int32_t>  g_init_low_clamped{0};

bool g_wait_hooked        = false;
bool g_init_hooked        = false;
bool g_worker_hooked      = false;
bool g_scout_hooked       = false;
bool g_wake_n_hooked      = false;
bool g_wake_hooked        = false;
bool g_hourly_wait_stub   = false;
bool g_fast_pop_enabled   = false;

inline void RecordPoolWorkTimestamp(uint64_t now) noexcept {
    t_last_work_tsc = now;
    const uint64_t prev = g_last_work_tsc.load(std::memory_order_relaxed);
    if (now > prev && (now - prev) >= g_last_work_update_stride_tsc) {
        g_last_work_tsc.store(now, std::memory_order_relaxed);
    }
}

template <PaddedAtomic<uint64_t>* Counter>
__forceinline void IncTlsBatched(uint32_t delta = 1u) noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t prev = t_cnt;
    const uint32_t next = prev + delta;
    if (prev == 0u) {
        Counter->fetch_add(delta, std::memory_order_relaxed);
        t_cnt = 1u;
    } else if (next >= 65u) {
        Counter->fetch_add(next - 1u, std::memory_order_relaxed);
        t_cnt = 1u;
    } else {
        t_cnt = next;
    }
}

inline bool HasSleepingWorker(const uint8_t* lane) noexcept {
    const int32_t count = *reinterpret_cast<const volatile int32_t*>(lane + 0x18);
    if (count <= 0 || count > 256) return false;
    const uint8_t* slots = *reinterpret_cast<const uint8_t* const*>(lane);
    if (!slots) return false;
    for (int32_t i = 0; i < count; ++i) {
        if ((i & 3) == 0 && (i + 4) < count) {
            const uint8_t* const ahead =
                slots + static_cast<size_t>(i + 4) * 0xA0u + 0x98u;
            _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
        }
        if (*reinterpret_cast<const volatile uint8_t*>(
                slots + static_cast<size_t>(i) * 0xA0u + 0x98u) == 1u) {
            return true;
        }
    }
    return false;
}

int32_t WakeWorkerMode0Bounded(uint8_t* slots,
                               int32_t num_slots,
                               FnWorkerWakeSlot wake_fn) noexcept {
    if (!slots || num_slots <= 0 || !wake_fn) return 0;
    bool has_notified = false;
    int32_t first_active = -1;

    for (int32_t i = 0; i < num_slots; ++i) {
        if ((i & 3) == 0 && (i + 4) < num_slots) {
            const uint8_t* const ahead =
                slots + static_cast<size_t>(i + 4) * 0xA0u + 0x98u;
            _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
        }
        uint8_t* const slot = slots + static_cast<size_t>(i) * 0xA0u;
        const uint8_t st = *reinterpret_cast<const volatile uint8_t*>(slot + 0x98u);
        if (st == 1u) {
            wake_fn(slot);
            return 1;
        }
        if (st == 2u) {
            has_notified = true;
        } else if (st == 0u && first_active < 0) {
            first_active = i;
        }
    }

    if (!has_notified && first_active >= 0) {
        wake_fn(slots + static_cast<size_t>(first_active) * 0xA0u);
        return 1;
    }
    return 0;
}

int32_t CascadeWakeDemandBounded(uint8_t* slots,
                                 int32_t num_slots,
                                 int32_t rem,
                                 FnWorkerWakeSlot wake_fn) noexcept {
    if (!slots || num_slots <= 0 || rem <= 0 || !wake_fn) return 0;
    int32_t notified = 0;
    uint8_t* sleep_ptrs[2]{ nullptr, nullptr };
    int32_t sleep_cnt = 0;

    for (int32_t i = 0; i < num_slots; ++i) {
        if ((i & 3) == 0 && (i + 4) < num_slots) {
            const uint8_t* const ahead =
                slots + static_cast<size_t>(i + 4) * 0xA0u + 0x98u;
            _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
        }
        uint8_t* const slot = slots + static_cast<size_t>(i) * 0xA0u;
        const uint8_t st = *reinterpret_cast<const volatile uint8_t*>(slot + 0x98u);
        if (st == 2u) {
            ++notified;
            if (notified >= rem) {
                return 0;
            }
        } else if (st == 1u && sleep_cnt < 2) {
            sleep_ptrs[sleep_cnt++] = slot;
        }
    }

    const int32_t need = rem - notified;
    if (need <= 0 || sleep_cnt == 0) return 0;
    const int32_t to_wake = (need < sleep_cnt) ? need : sleep_cnt;
    for (int32_t k = 0; k < to_wake; ++k) {
        wake_fn(sleep_ptrs[k]);
    }
    return to_wake;
}

void __fastcall DetourWorkerWake(void* lane_ptr, int32_t mode) {
    if (!lane_ptr) return;
    if (mode != 0 || !g_fn_worker_wake_slot) {
        if (g_orig_worker_wake) g_orig_worker_wake(lane_ptr, mode);
        return;
    }
    const auto* lane = reinterpret_cast<const uint8_t*>(lane_ptr);
    const int32_t num_slots = *reinterpret_cast<const volatile int32_t*>(lane + 0x18);
    if (num_slots <= 0) return;
    uint8_t* slots = *reinterpret_cast<uint8_t* const volatile*>(lane);
    if (!slots) return;

    IncTlsBatched<&g_worker_wake0_fixed>();
    (void)WakeWorkerMode0Bounded(slots, num_slots, g_fn_worker_wake_slot);
}

int32_t WakeWorkerSlotsBounded(uint8_t* slots,
                               int32_t num_slots,
                               int32_t count,
                               FnWorkerWakeSlot wake_fn) noexcept {
    if (!slots || num_slots <= 0 || count <= 0 || !wake_fn) return 0;

    // Preserve the generic two-pass path for any future lane larger than the
    // worker-count bound used by the HOI4 task manager today.
    constexpr int32_t kMaxCachedSlots = 256;
    if (num_slots > kMaxCachedSlots) {
        const int32_t target = (count >= num_slots) ? num_slots : count;
        int32_t woken = 0;
        for (int32_t i = 0; i < num_slots && woken < target; ++i) {
            uint8_t* const slot = slots + static_cast<size_t>(i) * 0xA0u;
            if (*reinterpret_cast<const volatile uint8_t*>(slot + 0x98u) == 1u) {
                wake_fn(slot);
                ++woken;
            }
        }
        if (woken < target) {
            for (int32_t i = 0; i < num_slots && woken < target; ++i) {
                uint8_t* const slot = slots + static_cast<size_t>(i) * 0xA0u;
                if (*reinterpret_cast<const volatile uint8_t*>(slot + 0x98u) != 2u) {
                    wake_fn(slot);
                    ++woken;
                }
            }
        }
        return woken;
    }

    const int32_t target = (count >= num_slots) ? num_slots : count;
    uint16_t fallback_slots[kMaxCachedSlots]{};
    int32_t fallback_count = 0;
    int32_t woken = 0;

    // Wake sleeping workers in one pass and remember fallback candidates. If
    // too few workers are sleeping, only the saved candidates are revisited.
    for (int32_t i = 0; i < num_slots && woken < target; ++i) {
        if ((i & 3) == 0 && (i + 4) < num_slots) {
            const uint8_t* const ahead =
                slots + static_cast<size_t>(i + 4) * 0xA0u + 0x98u;
            _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
        }

        uint8_t* const slot = slots + static_cast<size_t>(i) * 0xA0u;
        const auto* const state_ptr =
            reinterpret_cast<const volatile uint8_t*>(slot + 0x98u);
        const uint8_t state = *state_ptr;
        if (state == 1u) {
            wake_fn(slot);
            ++woken;
            if (*state_ptr != 2u) {
                fallback_slots[fallback_count++] = static_cast<uint16_t>(i);
            }
        } else if (state != 2u) {
            fallback_slots[fallback_count++] = static_cast<uint16_t>(i);
        }
    }

    for (int32_t i = 0; i < fallback_count && woken < target; ++i) {
        uint8_t* const slot =
            slots + static_cast<size_t>(fallback_slots[i]) * 0xA0u;
        if (*reinterpret_cast<const volatile uint8_t*>(slot + 0x98u) != 2u) {
            wake_fn(slot);
            ++woken;
        }
    }
    return woken;
}

inline int32_t ComputeMainWakeCap(int32_t count,
                                  int32_t num_slots,
                                  uint32_t perf_slots,
                                  bool cascade_active) noexcept {
    if (!cascade_active || count <= 0 || num_slots <= 0) return count;
    const int32_t p_cap = static_cast<int32_t>((perf_slots >= 4u) ? perf_slots : 4u);
    return (count > p_cap) ? p_cap : count;
}

void __fastcall DetourWorkerWakeN(void* lane_ptr, int32_t count) {
    if (!lane_ptr || count <= 0) return;
    if (!g_fn_worker_wake_slot) {
        if (g_orig_worker_wake_n) g_orig_worker_wake_n(lane_ptr, count);
        return;
    }
    const auto* lane = reinterpret_cast<const uint8_t*>(lane_ptr);
    const int32_t num_slots = *reinterpret_cast<const volatile int32_t*>(lane + 0x18);
    if (num_slots <= 0) return;
    uint8_t* slots = *reinterpret_cast<uint8_t* const volatile*>(lane);
    if (!slots) return;

    IncTlsBatched<&g_worker_wake_n_fixed>();
    const int32_t wake_count = ComputeMainWakeCap(
        count, num_slots, g_perf_normal_slots, g_cfg.worker_wake_cascade && g_scout_hooked);
    (void)WakeWorkerSlotsBounded(slots, num_slots, wake_count, g_fn_worker_wake_slot);
}

uint8_t __fastcall DetourWorkerTryPop(void* worker_ctx, void** out_task) {
    if (!worker_ctx || !out_task) {
        return g_orig_try_pop(worker_ctx, out_task);
    }

    WorkerHotContext& hot = t_worker_hot;
    if (!hot.ready || hot.worker_ctx != worker_ctx ||
        *reinterpret_cast<uint8_t* const*>(worker_ctx) != hot.manager ||
        (hot.global_header_slot && *hot.global_header_slot != hot.global_header)) {
        if (!BuildWorkerHotContext(worker_ctx, hot)) {
            return g_orig_try_pop(worker_ctx, out_task);
        }
    }

    const int32_t prio = hot.priority;
    const uint32_t idx = hot.lane_index;
    auto* const lane = hot.lane;
    auto* const local_q = hot.local_queue;
    auto* const global_q = hot.global_queue;
    const auto* const stop_flag = hot.stop_flag;
    const auto* const active_run = hot.active_run;
    const auto* const loc_head = hot.local_head;
    const auto* const loc_tail = hot.local_tail;
    const auto* const glob_head = hot.global_head;
    const auto* const glob_tail = hot.global_tail;

    auto cascade_wake_if_more_work = [&]() noexcept {
        PrefetchQueueControl(local_q);
        if (global_q) PrefetchQueueControl(global_q);
        const int32_t rem = QueuedItemCount(loc_head, loc_tail) +
                            (glob_head ? QueuedItemCount(glob_head, glob_tail) : 0);
        if (rem <= 0) return;
        const int32_t count = *reinterpret_cast<const volatile int32_t*>(lane + 0x18);
        if (count <= 1) return;

        if (g_cfg.worker_wake_cascade && g_fn_worker_wake_slot) {
            uint8_t* const slots = *reinterpret_cast<uint8_t* const volatile*>(lane);
            const int32_t woke = slots ? CascadeWakeDemandBounded(slots, count, rem, g_fn_worker_wake_slot) : 0;
            if (woke > 0) {
                IncTlsBatched<&g_worker_cascade_wakes>(static_cast<uint32_t>(woke));
            }
            return;
        }

        const int32_t scouting = *reinterpret_cast<const volatile int32_t*>(lane + 0x80);
        const int32_t holding  = (g_spin_hold_perf_tsc != 0ULL || g_spin_hold_eff_tsc != 0ULL)
            ? g_lane_holding[idx * 16u].load(std::memory_order_acquire)
            : 0;
        if (g_fn_worker_wake && (HasSleepingWorker(lane) || (holding <= 0 && scouting <= 0))) {
            g_fn_worker_wake(lane, 0);
        }
    };

    auto try_fast_pop = [&]() noexcept -> bool {
        if (!g_fast_pop_enabled) return false;
        *out_task = nullptr;
        bool popped = false;
        PrefetchQueueControl(local_q);
        if (HasQueuedItems(loc_head, loc_tail)) {
            popped = (g_fn_localq_try_pop(local_q, out_task) != 0u);
        }
        if (!popped && global_q) {
            PrefetchQueueControl(global_q);
            if (HasQueuedItems(glob_head, glob_tail)) {
                popped = (g_fn_globalq_try_pop(global_q, out_task) != 0u);
            }
        }
        if (!popped) return false;

        // Start bringing the task object into cache while we account for the
        // pop and wake another worker; the worker body is the next consumer.
        PrefetchTaskBody(*out_task);
        IncTlsBatched<&g_fast_pop_hits>();
        RecordPoolWorkTimestamp(__rdtsc());
        cascade_wake_if_more_work();
        return true;
    };

    if (try_fast_pop()) {
        return 1u;
    }

    const uint64_t hold_tsc = (!t_is_ecore_worker && prio >= 1) ? g_spin_hold_perf_tsc : g_spin_hold_eff_tsc;
    if (hold_tsc > 0ULL && *stop_flag != 2u) {
        const uint64_t now = __rdtsc();
        const bool active_tick = (g_in_hourly_tick.load(std::memory_order_relaxed) != 0u);
        const uint64_t last_g  = g_last_work_tsc.load(std::memory_order_relaxed);
        const uint64_t recent_tsc = (t_last_work_tsc > last_g) ? t_last_work_tsc : last_g;
        const bool recently_active = (recent_tsc != 0ULL) && (now >= recent_tsc) &&
                                     ((now - recent_tsc) < g_recent_work_window_tsc);
        if (active_tick || recently_active) {
            if (g_has_waitpkg) {
                IncTlsBatched<&g_waitpkg_spins>();
            }
            const uint64_t deadline  = now + hold_tsc;
            const uint64_t chunk_tsc = 20ULL * g_tsc_per_us;
            const volatile void* watch = glob_head
                ? static_cast<const volatile void*>(glob_head)
                : static_cast<const volatile void*>(loc_head);
            bool woke = false;
            {
                LaneHoldGuard hold_guard(g_lane_holding[idx * 16u]);
                woke = eng::waitpkg::SpinHoldWithWaitpkg(
                    watch,
                    deadline,
                    chunk_tsc,
                    g_has_waitpkg,
                    0u  ,
                    [&]() noexcept {
                        return HasQueuedItems(loc_head, loc_tail) ||
                               (glob_head && HasQueuedItems(glob_head, glob_tail)) ||
                               *stop_flag == 2u;
                    });
            }
            if (woke && *stop_flag != 2u && try_fast_pop()) {
                return 1u;
            }
        }
    }

    const uint8_t keep = g_orig_try_pop(worker_ctx, out_task);
    if (keep && *out_task != nullptr) {
        PrefetchTaskBody(*out_task);
        RecordPoolWorkTimestamp(__rdtsc());
        if (g_cfg.worker_wake_cascade) {
            cascade_wake_if_more_work();
        }
        return keep;
    }

    if (keep && *out_task == nullptr && *stop_flag != 2u && *active_run > 0) {
        if (g_has_waitpkg && hold_tsc > 0ULL) {
            const uint64_t dl = __rdtsc() + 30ULL * g_tsc_per_us;
            const volatile void* watch = glob_head
                ? static_cast<const volatile void*>(glob_head)
                : static_cast<const volatile void*>(loc_head);
            bool woke = false;
            {
                LaneHoldGuard hold_guard(g_lane_holding[idx * 16u]);
                woke = eng::waitpkg::SpinHoldWithWaitpkg(
                    watch,
                    dl,
                    15ULL * g_tsc_per_us,
                    true,
                    1u  ,
                    [&]() noexcept {
                        return HasQueuedItems(loc_head, loc_tail) ||
                               (glob_head && HasQueuedItems(glob_head, glob_tail)) ||
                               *stop_flag == 2u ||
                               *active_run <= 0;
                    });
            }
            if (woke && *stop_flag != 2u && try_fast_pop()) {
                return 1u;
            }
            if (!woke && *stop_flag != 2u) {
                SwitchToThread();
            }
        } else {
            for (uint32_t iter = 0; iter < eng::tamer::kDefaultScoutPauseCount + 8u; ++iter) {
                if (*stop_flag == 2u) break;
                if (HasQueuedItems(loc_head, loc_tail) || (glob_head && HasQueuedItems(glob_head, glob_tail))) {
                    if (try_fast_pop()) return 1u;
                    break;
                }
                if (*active_run <= 0) break;
                if (iter < eng::tamer::kDefaultScoutPauseCount) {
                    _mm_pause();
                } else {
                    SwitchToThread();
                    break;
                }
            }
        }
    }
    return keep;
}

__declspec(noinline)
void WaitTaskStateSlow(const volatile uint8_t* state_ptr, bool active) noexcept {
    const bool use_waitpkg = g_has_waitpkg;
    if (use_waitpkg) {
        IncTlsBatched<&g_waitpkg_spins>();
    }
    const uint64_t tpu      = (g_tsc_per_us >= 500ULL && g_tsc_per_us <= 20000ULL) ? g_tsc_per_us : 3500ULL;
    const uint64_t t0       = __rdtsc();
    const uint64_t p1_end   = t0 + (active ? (120ULL * tpu) : (32ULL * tpu));
    const uint64_t p2_end   = t0 + (active ? (400ULL * tpu) : (96ULL * tpu));
    const uint64_t chunk25  = 25ULL * tpu;
    const uint64_t chunk100 = 100ULL * tpu;

    if (eng::waitpkg::SpinHoldWithWaitpkg(
            state_ptr, p1_end, chunk25, use_waitpkg, 1u,
            [state_ptr]() noexcept { return static_cast<uint8_t>(*state_ptr - 2u) <= 1u; })) {
        IncTlsBatched<&g_wait_spin_hits>();
        return;
    }

    uint32_t waitpkg_rounds = 0u;
    const uint32_t pause_batch = active ? 64u : 32u;
    while (static_cast<uint8_t>(*state_ptr - 2u) > 1u) {
        const uint64_t now = __rdtsc();
        if (static_cast<int64_t>(now - p2_end) >= 0) break;

        if (use_waitpkg) {
            _umonitor(const_cast<uint8_t*>(state_ptr));
            if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) return;
            const uint64_t next_chunk = now + chunk25;
            const uint64_t dl =
                (static_cast<int64_t>(next_chunk - p2_end) >= 0) ? p2_end : next_chunk;
            (void)_umwait(1u, dl);
            if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) return;

            // WAITPKG already provides a bounded wait. Yield once per four
            // intervals instead of paying a scheduler transition each round.
            if ((++waitpkg_rounds & 3u) == 0u) {
                IncTlsBatched<&g_wait_yield_loops>();
                SwitchToThread();
            }
        } else {
            // Short task waits are common: poll in a tight PAUSE batch before
            // entering the OS scheduler. Active simulation gets a longer batch
            // to avoid waking the main thread while workers are about to finish.
            for (uint32_t i = 0; i < pause_batch; ++i) {
                _mm_pause();
                if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) return;
            }
            IncTlsBatched<&g_wait_yield_loops>();
            SwitchToThread();
        }
    }

    uint32_t rounds = 0u;
    while (static_cast<uint8_t>(*state_ptr - 2u) > 1u) {
        if (use_waitpkg) {
            _umonitor(const_cast<uint8_t*>(state_ptr));
            if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) return;
            (void)_umwait(0u, __rdtsc() + chunk100);
            if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) return;
            if ((++rounds & 3u) == 0u) {
                IncTlsBatched<&g_wait_yield_loops>();
                SwitchToThread();
            }
        } else {
            // Avoid repeated SwitchToThread calls in the long-wait fallback.
            // Poll first so task completion does not need a full scheduler wake.
            for (uint32_t i = 0; i < 128u; ++i) {
                _mm_pause();
                if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) return;
            }
            IncTlsBatched<&g_wait_yield_loops>();
            SwitchToThread();
        }
    }
}
void __fastcall DetourTaskWait(const void* task) {
    IncTlsBatched<&g_wait_calls>();
    if (!task) return;

    const auto* impl = *reinterpret_cast<const uint8_t* const*>(
        reinterpret_cast<const uint8_t*>(task) + g_off_task_impl);
    if (!impl) return;

    const volatile uint8_t* state_ptr = reinterpret_cast<const volatile uint8_t*>(impl + g_off_task_state);
    if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) {
        IncTlsBatched<&g_wait_fast_hits>();
        return;
    }

    const bool active = g_in_hourly_tick.load(std::memory_order_relaxed) != 0u;
    WaitTaskStateSlow(state_ptr, active);
}

void __fastcall SafeHourlyWaitV2(const void* task) noexcept {
    IncTlsBatched<&g_wait_calls>();
    if (!task) {
        IncTlsBatched<&g_wait_yield_loops>();
        SwitchToThread();
        return;
    }
    const auto* impl = *reinterpret_cast<const uint8_t* const*>(
        reinterpret_cast<const uint8_t*>(task) + g_off_task_impl);
    if (!impl) {
        IncTlsBatched<&g_wait_fast_hits>();
        return;
    }
    const volatile uint8_t* state_ptr = reinterpret_cast<const volatile uint8_t*>(impl + g_off_task_state);
    if (static_cast<uint8_t>(*state_ptr - 2u) <= 1u) {
        IncTlsBatched<&g_wait_fast_hits>();
        return;
    }

    const uint64_t tpu = (g_tsc_per_us >= 500ULL && g_tsc_per_us <= 20000ULL) ? g_tsc_per_us : 3500ULL;
    const uint64_t t0  = __rdtsc();
    if (g_has_waitpkg) {
        IncTlsBatched<&g_waitpkg_spins>();
        const uint64_t p1_end = t0 + 100ULL * tpu;
        if (eng::waitpkg::SpinHoldWithWaitpkg(
                state_ptr, p1_end, 25ULL * tpu, true, 1u  ,
                [state_ptr]() noexcept { return static_cast<uint8_t>(*state_ptr - 2u) <= 1u; })) {
            IncTlsBatched<&g_wait_spin_hits>();
            return;
        }
        const uint64_t p2_end = t0 + 400ULL * tpu;
        if (eng::waitpkg::SpinHoldWithWaitpkg(
                state_ptr, p2_end, 75ULL * tpu, true, 0u  ,
                [state_ptr]() noexcept { return static_cast<uint8_t>(*state_ptr - 2u) <= 1u; })) {
            IncTlsBatched<&g_wait_spin_hits>();
            return;
        }
    } else {
        const uint64_t p1_end = t0 + 64ULL * tpu;
        if (eng::waitpkg::SpinHoldWithWaitpkg(
                state_ptr, p1_end, 16ULL * tpu, false, 1u,
                [state_ptr]() noexcept { return static_cast<uint8_t>(*state_ptr - 2u) <= 1u; })) {
            IncTlsBatched<&g_wait_spin_hits>();
            return;
        }
    }

    IncTlsBatched<&g_wait_yield_loops>();
    SwitchToThread();
}

bool InstallHourlyWaitSpinStub(uintptr_t host_base,
                               uint32_t rva_yield_call,
                               uint32_t rva_switch_thunk,
                               uint32_t off_impl,
                               uint32_t off_state) noexcept {
    if (!rva_yield_call || !rva_switch_thunk || off_impl == 0u || off_state == 0u) return false;

    const uintptr_t site_addr = host_base + rva_yield_call;
    const uintptr_t expected_callee = host_base + rva_switch_thunk;
    uint8_t orig_bytes[5]{};
    if (eng::patch::SafeReadBytes(site_addr, orig_bytes, sizeof(orig_bytes)) && orig_bytes[0] == 0xE8u) {
        int32_t orig_rel = 0;
        std::memcpy(&orig_rel, orig_bytes + 1, 4u);
        const uintptr_t actual_callee = static_cast<uintptr_t>(
            static_cast<int64_t>(site_addr + 5u) + static_cast<int64_t>(orig_rel));
        if (actual_callee == expected_callee) {
            bool is_near = false;
            auto* stub = static_cast<uint8_t*>(eng::patch::AllocNearStubForAnchor(site_addr, 16u, &is_near));
            if (stub && is_near) {
                const uintptr_t stub_addr = reinterpret_cast<uintptr_t>(stub);
                const int64_t new_rel = static_cast<int64_t>(stub_addr) - static_cast<int64_t>(site_addr + 5u);
                if (new_rel >= -0x7FFF0000LL && new_rel <= 0x7FFF0000LL) {
                    const uint64_t helper_addr = reinterpret_cast<uintptr_t>(&SafeHourlyWaitV2);
                    stub[0] = 0x48u; stub[1] = 0x89u; stub[2] = 0xD9u;
                    stub[3] = 0x48u; stub[4] = 0xB8u;
                    std::memcpy(stub + 5, &helper_addr, 8u);
                    stub[13] = 0xFFu; stub[14] = 0xE0u;
                    stub[15] = 0xCCu;
                    if (eng::patch::SealNearPool()) {
                        uint8_t patch_bytes[5]{};
                        patch_bytes[0] = 0xE8u;
                        const int32_t rel32 = static_cast<int32_t>(new_rel);
                        std::memcpy(patch_bytes + 1, &rel32, 4u);
                        if (eng::patch::InstallCodeBytesPatch("HOI4_HourlyWaitV2Stub",
                                                              site_addr, orig_bytes, patch_bytes, 5u)) {
                            return true;
                        }
                    }
                }
            }
            eng::patch::SealNearPool();
        }
    }

    if (off_impl > 0x7Fu || off_state > 0x7Fu) return false;
    eng::tamer::SpinPauseYieldStubSpec spec{};
    spec.name            = "HOI4_HourlyWaitSpinStub";
    spec.site_addr       = site_addr;
    spec.patch_len       = 5u;
    spec.pause_count     = eng::tamer::kDefaultHourlyStubPauseCount;
    spec.poll_task_state = true;
    spec.base_reg_idx    = 3u;
    spec.off_impl        = static_cast<int32_t>(off_impl);
    spec.off_state       = off_state;
    spec.done_state_min  = 2u;
    spec.done_state_span = 1u;
    return eng::tamer::InstallSpinPauseYieldStub(spec);
}

int32_t ComputeNormalWorkerCap() {
    const auto& topo = eng::os::GetTopologyInfo();
    const int32_t base_perf = eng::os::ComputeSafeNormalWorkerCap(topo);
    g_perf_normal_slots = static_cast<uint32_t>(std::max<int32_t>(base_perf, 2));

    if (g_cfg.normal_worker_cap < 0) return -1;
    if (g_cfg.normal_worker_cap > 0) return std::clamp(g_cfg.normal_worker_cap, 2, 64);
    if (topo.is_steam_deck) return base_perf;

    const auto rec = eng::os::RecommendOptimalWorkers(topo, 64u, 32u);
    return static_cast<int32_t>(std::max<uint32_t>(rec.normal_workers, 2u));
}

int32_t ComputeLowWorkerCap() {
    if (g_cfg.low_worker_cap < 0) return -1;
    if (g_cfg.low_worker_cap > 0) return std::clamp(g_cfg.low_worker_cap, 2, 32);

    const auto& topo = eng::os::GetTopologyInfo();
    const auto rec = eng::os::RecommendOptimalWorkers(topo, 64u, 32u);
    return static_cast<int32_t>(std::max<uint32_t>(rec.low_workers, 2u));
}

void* __fastcall DetourTaskMgrInit(void* mgr, void* name_str, int32_t num_normal, int32_t num_low) {
    const int32_t orig_norm = num_normal;
    const int32_t orig_low  = num_low;

    const int32_t norm_cap = ComputeNormalWorkerCap();
    const int32_t low_cap  = ComputeLowWorkerCap();

    if (norm_cap > 0 && num_normal > norm_cap) {
        num_normal = norm_cap;
    }
    if (low_cap > 0 && num_low > low_cap) {
        num_low = low_cap;
    }

    g_init_norm_orig.store(orig_norm, std::memory_order_relaxed);
    g_init_norm_clamped.store(num_normal, std::memory_order_relaxed);
    g_init_low_orig.store(orig_low, std::memory_order_relaxed);
    g_init_low_clamped.store(num_low, std::memory_order_relaxed);

    if (g_log_ch != eng::log::kInvalidChannel) {
        char buf[256];
        _snprintf_s(buf, sizeof(buf), _TRUNCATE,
                    "[HOI4-TP] CTaskManager::Init clamped workers: normal %d -> %d, low %d -> %d",
                    orig_norm, num_normal, orig_low, num_low);
        eng::log::AppendLine(g_log_ch, buf);
    }
    return g_orig_task_init(mgr, name_str, num_normal, num_low);
}

uint64_t __fastcall DetourWorkerEntry(void* worker_ctx) {
    eng::fpu::EnsureDeterministicMxcsr();
    t_is_ecore_worker = false;
    if (worker_ctx && g_cfg.pin_hybrid_cores && eng::os::IsAsymmetricTopology()) {
        const int32_t prio = *reinterpret_cast<const int32_t*>(
            reinterpret_cast<const uint8_t*>(worker_ctx) + g_off_worker_prio);
        if (prio >= 1) {
            const uint32_t seq = g_normal_worker_seq.fetch_add(1, std::memory_order_relaxed);
            if (seq < g_perf_normal_slots) {
                eng::os::SteerSimThreadToPerfCores(true);
                g_pinned_perf.fetch_add(1, std::memory_order_relaxed);
            } else {
                t_is_ecore_worker = true;
                eng::os::SteerBackgroundThreadToEfficiencyCores();
                g_pinned_eff.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            t_is_ecore_worker = true;
            eng::os::SteerBackgroundThreadToEfficiencyCores();
            g_pinned_eff.fetch_add(1, std::memory_order_relaxed);
        }
    }
    (void)BuildWorkerHotContext(worker_ctx, t_worker_hot);
    const uint64_t result = g_orig_worker_entry(worker_ctx);
    t_worker_hot = {};
    return result;
}

}

bool IsCurrentThreadECoreWorker() noexcept {
    return t_is_ecore_worker;
}

void GetWorkerPoolSplit(uint32_t& out_p_slots, uint32_t& out_e_slots) noexcept {
    const int32_t clamped = g_init_norm_clamped.load(std::memory_order_relaxed);
    const uint32_t total_norm = (clamped > 0)
        ? static_cast<uint32_t>(clamped)
        : static_cast<uint32_t>(std::max<int32_t>(ComputeNormalWorkerCap(), 2));
    const bool hybrid_split = g_cfg.pin_hybrid_cores && eng::os::IsAsymmetricTopology();
    if (hybrid_split) {
        const uint32_t p_workers = std::min<uint32_t>(total_norm, std::max<uint32_t>(g_perf_normal_slots, 1u));
        const uint32_t e_workers = (total_norm > p_workers) ? (total_norm - p_workers) : 0u;
        out_p_slots = std::clamp<uint32_t>(p_workers + 1u, 1u, 32u);
        out_e_slots = std::min<uint32_t>(e_workers, 32u - out_p_slots);
    } else {
        out_p_slots = std::clamp<uint32_t>(total_norm + 1u, 1u, 32u);
        out_e_slots = 0u;
    }
}

bool InitThreadPoolAccel(uintptr_t host_base, const ThreadPoolConfig& cfg, uint32_t log_channel) {
    g_cfg = cfg;
    g_log_ch = log_channel;
    const auto& s = hoi4_sigs::g_sigs;

    bool any = false;
    const auto& topo              = eng::os::GetTopologyInfo();
    g_tsc_per_us                  = (topo.tsc_khz >= 500000ULL && topo.tsc_khz <= 20000000ULL)
                                        ? std::clamp<uint64_t>(topo.tsc_khz / 1000ULL, 1000ULL, 10000ULL)
                                        : 3500ULL;
    g_has_waitpkg                 = eng::waitpkg::HasWaitpkg();
    g_recent_work_window_tsc      = g_tsc_per_us * 2000ULL;
    g_last_work_update_stride_tsc = g_tsc_per_us * 100ULL;
    g_perf_normal_slots = static_cast<uint32_t>(
        std::max<int32_t>(eng::os::ComputeSafeNormalWorkerCap(topo), 2));

    if (cfg.task_wait_backoff && s.rva_task_wait && s.near_task_wait >= 5 &&
        s.off_task_impl != 0 && s.off_task_state != 0) {
        g_off_task_impl  = s.off_task_impl;
        g_off_task_state = s.off_task_state;
        const uintptr_t addr = host_base + s.rva_task_wait;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CTask_Wait",
                                          addr,
                                          s.near_task_wait, abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourTaskWait),
                                          &orig)) {
            g_orig_task_wait = reinterpret_cast<FnTaskWait>(orig);
            g_wait_hooked = true;
            any = true;
        }
        if (InstallHourlyWaitSpinStub(host_base, s.rva_hourly_wait_yield, s.rva_switch_to_thread_thunk,
                                      s.off_task_impl, s.off_task_state)) {
            g_hourly_wait_stub = true;
            any = true;
        }
    }

    if ((cfg.normal_worker_cap >= 0 || cfg.low_worker_cap >= 0) &&
        s.rva_task_init && s.near_task_init >= 5) {
        const uintptr_t addr = host_base + s.rva_task_init;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CTaskMgr_Init",
                                          addr,
                                          s.near_task_init, abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourTaskMgrInit),
                                          &orig)) {
            g_orig_task_init = reinterpret_cast<FnTaskMgrInit>(orig);
            g_init_hooked = true;
            any = true;
        }
    }

    if (cfg.pin_hybrid_cores && s.rva_worker_entry && s.near_worker_entry >= 5 &&
        s.off_worker_priority != 0) {
        g_off_worker_prio = s.off_worker_priority;
        const uintptr_t addr = host_base + s.rva_worker_entry;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CTaskMgr_WorkerEntry",
                                          addr,
                                          s.near_worker_entry, abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourWorkerEntry),
                                          &orig)) {
            g_orig_worker_entry = reinterpret_cast<FnWorkerEntry>(orig);
            g_worker_hooked = true;
            any = true;
        }
    }

    if (s.rva_worker_wake_slot) {
        g_fn_worker_wake_slot = reinterpret_cast<FnWorkerWakeSlot>(host_base + s.rva_worker_wake_slot);
    }

    if (cfg.worker_wake_storm_fix && s.rva_worker_wake && s.near_worker_wake >= 5 &&
        g_fn_worker_wake_slot) {
        const uintptr_t addr = host_base + s.rva_worker_wake;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_Worker_Wake",
                                          addr,
                                          s.near_worker_wake, abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourWorkerWake),
                                          &orig)) {
            g_orig_worker_wake = reinterpret_cast<FnWorkerWake>(orig);
            g_wake_hooked = true;
            any = true;
        }
    }

    if (cfg.worker_scout_yield && s.rva_worker_try_pop && s.near_worker_try_pop >= 5 &&
        s.off_worker_priority != 0) {
        g_off_worker_prio = s.off_worker_priority;
        if (s.rva_localq_try_pop && s.rva_globalq_try_pop && s.rva_worker_wake) {
            g_fn_localq_try_pop  = reinterpret_cast<FnQueueTryPop>(host_base + s.rva_localq_try_pop);
            g_fn_globalq_try_pop = reinterpret_cast<FnQueueTryPop>(host_base + s.rva_globalq_try_pop);
            g_fn_worker_wake     = g_wake_hooked
                ? &DetourWorkerWake
                : reinterpret_cast<FnWorkerWake>(host_base + s.rva_worker_wake);
            g_fast_pop_enabled   = true;
        } else {
            g_fn_localq_try_pop  = nullptr;
            g_fn_globalq_try_pop = nullptr;
            g_fn_worker_wake     = nullptr;
            g_fast_pop_enabled   = false;
        }

        const bool disable_spin_hold =
            (cfg.worker_spin_hold_us == 0u) ||
            eng::os::ShouldDisableWorkerSpinHold(eng::os::GetTopologyInfo());
        if (disable_spin_hold) {
            g_spin_hold_perf_tsc = 0ULL;
            g_spin_hold_eff_tsc  = 0ULL;
        } else {
            const uint32_t perf_us = std::min<uint32_t>(cfg.worker_spin_hold_us, 2000u);
            g_spin_hold_perf_tsc = g_tsc_per_us * static_cast<uint64_t>(perf_us);
            g_spin_hold_eff_tsc  = g_has_waitpkg
                ? (g_tsc_per_us * static_cast<uint64_t>(std::min<uint32_t>(perf_us / 4u, 200u)))
                : 0ULL;
        }

        const uintptr_t addr = host_base + s.rva_worker_try_pop;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_Worker_TryPop",
                                          addr,
                                          s.near_worker_try_pop, abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourWorkerTryPop),
                                          &orig)) {
            g_orig_try_pop = reinterpret_cast<FnWorkerTryPop>(orig);
            g_scout_hooked = true;
            any = true;
        } else {
            g_fast_pop_enabled = false;
        }
    }

    if (cfg.worker_wake_n_fix && s.rva_worker_wake_n && s.near_worker_wake_n >= 5 &&
        g_fn_worker_wake_slot) {
        const uintptr_t addr = host_base + s.rva_worker_wake_n;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_Worker_WakeN",
                                          addr,
                                          s.near_worker_wake_n, abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourWorkerWakeN),
                                          &orig)) {
            g_orig_worker_wake_n = reinterpret_cast<FnWorkerWakeN>(orig);
            g_wake_n_hooked = true;
            any = true;
        }
    }

    if (g_log_ch != eng::log::kInvalidChannel) {
        const uint32_t active_spin_us = (g_spin_hold_perf_tsc > 0ULL && g_tsc_per_us > 0ULL)
            ? static_cast<uint32_t>(g_spin_hold_perf_tsc / g_tsc_per_us)
            : 0u;
        char buf[256];
        _snprintf_s(buf, sizeof(buf), _TRUNCATE,
                    "[HOI4-TP] P-WCH v2.0 ready: waitpkg=%d fast_pop=%d hw_v2=%d wake_n=%d wake0=%d cascade=%d spin_hold_us=%u tsc_per_us=%llu",
                    g_has_waitpkg ? 1 : 0,
                    g_fast_pop_enabled ? 1 : 0,
                    g_hourly_wait_stub ? 1 : 0,
                    g_wake_n_hooked ? 1 : 0,
                    g_wake_hooked ? 1 : 0,
                    (g_cfg.worker_wake_cascade && g_scout_hooked && g_wake_n_hooked) ? 1 : 0,
                    active_spin_us,
                    static_cast<unsigned long long>(g_tsc_per_us));
        eng::log::AppendLine(g_log_ch, buf);
    }

    return any;
}

void SetHourlyTickActive(bool active) noexcept {
    g_in_hourly_tick.store(active ? 1u : 0u, std::memory_order_relaxed);
}

ThreadPoolStats GetThreadPoolStats() {
    ThreadPoolStats st{};
    st.wait_calls          = g_wait_calls.load(std::memory_order_relaxed);
    st.wait_fast_hits      = g_wait_fast_hits.load(std::memory_order_relaxed);
    st.wait_spin_hits      = g_wait_spin_hits.load(std::memory_order_relaxed);
    st.wait_yield_loops    = g_wait_yield_loops.load(std::memory_order_relaxed);
    st.workers_pinned_perf = g_pinned_perf.load(std::memory_order_relaxed);
    st.workers_pinned_eff  = g_pinned_eff.load(std::memory_order_relaxed);
    st.init_normal_orig    = g_init_norm_orig.load(std::memory_order_relaxed);
    st.init_normal_clamped = g_init_norm_clamped.load(std::memory_order_relaxed);
    st.init_low_orig       = g_init_low_orig.load(std::memory_order_relaxed);
    st.init_low_clamped    = g_init_low_clamped.load(std::memory_order_relaxed);
    st.task_wait_hooked    = g_wait_hooked;
    st.task_init_hooked    = g_init_hooked;
    st.worker_entry_hooked = g_worker_hooked;
    st.worker_scout_hooked = g_scout_hooked;
    st.worker_wake_n_hooked = g_wake_n_hooked;
    st.worker_wake_hooked   = g_wake_hooked;
    st.hourly_wait_stub    = g_hourly_wait_stub;
    st.fast_pop_hits       = g_fast_pop_hits.load(std::memory_order_relaxed);
    st.waitpkg_spins       = g_waitpkg_spins.load(std::memory_order_relaxed);
    st.worker_wake_n_fixed = g_worker_wake_n_fixed.load(std::memory_order_relaxed);
    st.worker_wake0_fixed  = g_worker_wake0_fixed.load(std::memory_order_relaxed);
    st.worker_cascade_wakes = g_worker_cascade_wakes.load(std::memory_order_relaxed);
    st.fast_pop_enabled    = g_fast_pop_enabled;
    st.waitpkg_active      = g_has_waitpkg;
    return st;
}

int32_t WakeWorkerSlotsBoundedForTest(uint8_t* slots,
                                      int32_t num_slots,
                                      int32_t count,
                                      void(__fastcall* wake_fn)(void*)) noexcept {
    return WakeWorkerSlotsBounded(slots, num_slots, count, wake_fn);
}

bool RunThreadPoolUnitTests() {
    {
        const uint32_t saved_worker_prio_off = g_off_worker_prio;
        g_off_worker_prio = 0x40u;

        alignas(16) uint8_t fake_manager[0xA00]{};
        alignas(16) uint8_t fake_worker[0x180]{};
        alignas(16) uint8_t fake_global_header[0x180]{};
        uint8_t* manager_ptr = fake_manager;
        std::memcpy(fake_worker, &manager_ptr, sizeof(manager_ptr));
        const int32_t priority_normal = 1;
        std::memcpy(fake_worker + 0x40u, &priority_normal, sizeof(priority_normal));

        auto* const normal_lane = fake_manager + 0x100u + 0x2C0u;
        uint8_t* global_header_ptr = fake_global_header;
        std::memcpy(normal_lane + 0x298u, &global_header_ptr, sizeof(global_header_ptr));

        WorkerHotContext hot{};
        const bool built = BuildWorkerHotContext(fake_worker, hot);
        const bool layout_ok =
            built &&
            hot.ready &&
            hot.worker_ctx == fake_worker &&
            hot.manager == fake_manager &&
            hot.lane == normal_lane &&
            hot.lane_index == 1u &&
            hot.priority == priority_normal &&
            hot.local_queue == fake_worker + 0x100u &&
            hot.global_header == fake_global_header &&
            hot.global_header_slot == reinterpret_cast<uint8_t**>(normal_lane + 0x298u) &&
            hot.global_queue == fake_global_header + 0x80u &&
            hot.stop_flag == reinterpret_cast<const volatile uint8_t*>(fake_worker + 0x13u) &&
            hot.active_run == reinterpret_cast<const volatile int32_t*>(normal_lane + 0x40u);

        const int32_t priority_low = 0;
        std::memcpy(fake_worker + 0x40u, &priority_low, sizeof(priority_low));
        const bool low_ok = BuildWorkerHotContext(fake_worker, hot) &&
                            hot.lane_index == 2u &&
                            hot.lane == fake_manager + 0x100u + 2u * 0x2C0u;

        const int32_t priority_high = 2;
        std::memcpy(fake_worker + 0x40u, &priority_high, sizeof(priority_high));
        const bool high_ok = BuildWorkerHotContext(fake_worker, hot) &&
                             hot.lane_index == 0u &&
                             hot.lane == fake_manager + 0x100u;

        const int32_t priority_invalid = 3;
        std::memcpy(fake_worker + 0x40u, &priority_invalid, sizeof(priority_invalid));
        const bool invalid_rejected = !BuildWorkerHotContext(fake_worker, hot);
        g_off_worker_prio = saved_worker_prio_off;

        if (!layout_ok || !low_ok || !high_ok || !invalid_rejected) {
            printf("[FAIL] WorkerHotContext layout/priority mapping\n");
            return false;
        }
    }

    constexpr int32_t kW = 6;
    alignas(16) uint8_t slots_mem[kW * 0xA0u]{};
    static int32_t s_wake_order[16]{};
    static int32_t s_wake_cnt = 0;
    static uint8_t* s_slots_base = nullptr;

    auto reset_slots = [&](const uint8_t init_states[kW]) {
        std::memset(slots_mem, 0, sizeof(slots_mem));
        for (int32_t i = 0; i < kW; ++i) {
            slots_mem[static_cast<size_t>(i) * 0xA0u + 0x98u] = init_states[i];
        }
        s_wake_cnt = 0;
        s_slots_base = slots_mem;
    };

    FnWorkerWakeSlot mock_wake = +[](void* slot_ptr) noexcept {
        auto* p = reinterpret_cast<uint8_t*>(slot_ptr);
        const int32_t idx = static_cast<int32_t>((p - s_slots_base) / 0xA0);
        if (s_wake_cnt < 16) s_wake_order[s_wake_cnt++] = idx;
        p[0x98u] = 2u;
    };

    {
        const uint8_t init[kW] = { 0u, 1u, 2u, 2u, 1u, 0u };
        reset_slots(init);
        const int32_t w = WakeWorkerSlotsBounded(slots_mem, kW, 3, mock_wake);
        if (w != 3 || s_wake_cnt != 3 || s_wake_order[0] != 1 || s_wake_order[1] != 4 || s_wake_order[2] != 0) {
            printf("[FAIL] WorkerWakeN case1 w=%d cnt=%d ord=[%d,%d,%d]\n",
                   w, s_wake_cnt, s_wake_order[0], s_wake_order[1], s_wake_order[2]);
            return false;
        }
    }

    {
        const uint8_t init[kW] = { 2u, 2u, 2u, 2u, 2u, 2u };
        reset_slots(init);
        const int32_t w = WakeWorkerSlotsBounded(slots_mem, kW, 5, mock_wake);
        if (w != 0 || s_wake_cnt != 0) {
            printf("[FAIL] WorkerWakeN case2 (all notified) w=%d cnt=%d\n", w, s_wake_cnt);
            return false;
        }
    }

    {
        const uint8_t init[kW] = { 0u, 2u, 1u, 0u, 2u, 1u };
        reset_slots(init);
        const int32_t w = WakeWorkerSlotsBounded(slots_mem, kW, 99, mock_wake);
        if (w != 4 || s_wake_cnt != 4 ||
            s_wake_order[0] != 2 || s_wake_order[1] != 5 ||
            s_wake_order[2] != 0 || s_wake_order[3] != 3) {
            printf("[FAIL] WorkerWakeN case3 w=%d cnt=%d\n", w, s_wake_cnt);
            return false;
        }
    }

    {
        const uint8_t init[kW] = { 0u, 0u, 1u, 1u, 1u, 0u };
        reset_slots(init);
        const int32_t w = WakeWorkerMode0Bounded(slots_mem, kW, mock_wake);
        if (w != 1 || s_wake_cnt != 1 || s_wake_order[0] != 2) {
            printf("[FAIL] WorkerWake mode=0 case4 w=%d cnt=%d ord0=%d\n", w, s_wake_cnt, s_wake_order[0]);
            return false;
        }
    }

    {
        const uint8_t init[kW] = { 0u, 0u, 2u, 0u, 0u, 0u };
        reset_slots(init);
        const int32_t w = WakeWorkerMode0Bounded(slots_mem, kW, mock_wake);
        if (w != 0 || s_wake_cnt != 0) {
            printf("[FAIL] WorkerWake mode=0 case5 (notified present) w=%d cnt=%d\n", w, s_wake_cnt);
            return false;
        }
    }

    {
        const uint8_t init[kW] = { 0u, 0u, 0u, 0u, 0u, 0u };
        reset_slots(init);
        const int32_t w = WakeWorkerMode0Bounded(slots_mem, kW, mock_wake);
        if (w != 1 || s_wake_cnt != 1 || s_wake_order[0] != 0) {
            printf("[FAIL] WorkerWake mode=0 case6 (all active) w=%d cnt=%d ord0=%d\n", w, s_wake_cnt, s_wake_order[0]);
            return false;
        }
    }

    {
        const uint8_t init[kW] = { 1u, 1u, 1u, 1u, 1u, 1u };
        reset_slots(init);
        const int32_t w = CascadeWakeDemandBounded(slots_mem, kW, 0, mock_wake);
        if (w != 0 || s_wake_cnt != 0) {
            printf("[FAIL] CascadeWake case7a (rem=0) w=%d cnt=%d\n", w, s_wake_cnt);
            return false;
        }
    }
    {
        const uint8_t init[kW] = { 0u, 1u, 1u, 1u, 1u, 1u };
        reset_slots(init);
        const int32_t w = CascadeWakeDemandBounded(slots_mem, kW, 1, mock_wake);
        if (w != 1 || s_wake_cnt != 1 || s_wake_order[0] != 1) {
            printf("[FAIL] CascadeWake case7b (rem=1,notified=0) w=%d cnt=%d ord0=%d\n", w, s_wake_cnt, s_wake_order[0]);
            return false;
        }
    }
    {
        const uint8_t init[kW] = { 0u, 1u, 2u, 1u, 1u, 1u };
        reset_slots(init);
        const int32_t w = CascadeWakeDemandBounded(slots_mem, kW, 1, mock_wake);
        if (w != 0 || s_wake_cnt != 0) {
            printf("[FAIL] CascadeWake case7c (rem=1,notified=1) w=%d cnt=%d\n", w, s_wake_cnt);
            return false;
        }
    }
    {
        const uint8_t init[kW] = { 0u, 1u, 2u, 1u, 2u, 1u };
        reset_slots(init);
        const int32_t w = CascadeWakeDemandBounded(slots_mem, kW, 5, mock_wake);
        if (w != 2 || s_wake_cnt != 2 || s_wake_order[0] != 1 || s_wake_order[1] != 3) {
            printf("[FAIL] CascadeWake case7d (rem=5,notified=2) w=%d cnt=%d ord=[%d,%d]\n", w, s_wake_cnt, s_wake_order[0], s_wake_order[1]);
            return false;
        }
    }
    {
        const uint8_t init[kW] = { 2u, 1u, 2u, 2u, 2u, 1u };
        reset_slots(init);
        const int32_t w = CascadeWakeDemandBounded(slots_mem, kW, 3, mock_wake);
        if (w != 0 || s_wake_cnt != 0) {
            printf("[FAIL] CascadeWake case7e (rem=3,notified=4) w=%d cnt=%d\n", w, s_wake_cnt);
            return false;
        }
    }
    {
        const uint8_t init[kW] = { 2u, 1u, 2u, 1u, 1u, 0u };
        reset_slots(init);
        const int32_t w = CascadeWakeDemandBounded(slots_mem, kW, 3, mock_wake);
        if (w != 1 || s_wake_cnt != 1 || s_wake_order[0] != 1) {
            printf("[FAIL] CascadeWake case7f (rem=3,notified=2) w=%d cnt=%d ord0=%d\n", w, s_wake_cnt, s_wake_order[0]);
            return false;
        }
    }

    {
        if (ComputeMainWakeCap(16, 16, 7u, true)  != 7 ||
            ComputeMainWakeCap(5,  16, 7u, true)  != 5 ||
            ComputeMainWakeCap(16, 16, 2u, true)  != 4 ||
            ComputeMainWakeCap(16, 16, 8u, true)  != 8 ||
            ComputeMainWakeCap(16, 16, 7u, false) != 16) {
            printf("[FAIL] ComputeMainWakeCap case8 mismatch\n");
            return false;
        }
    }

    printf("[PASS] ThreadPool unit tests (WorkerWakeN + WorkerWake mode=0 & P-Core Immediate/E-Core Cascade)\n");
    return true;
}

}
