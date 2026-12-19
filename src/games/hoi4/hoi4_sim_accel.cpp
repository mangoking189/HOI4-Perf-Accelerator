#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <emmintrin.h>
#include <intrin.h>
#include "hoi4_sim_accel.h"
#include "hoi4_supply_pwch.h"
#include "hoi4_kswi_jit.h"
#include "hoi4_jzmc_accel.h"
#include "hoi4_unit_ai_accel.h"
#include "hoi4_render_accel.h"
#include "hoi4_late_accel.h"
#include "hoi4_lpt_sched.h"
#include "hoi4_collapse_accel.h"
#include "hoi4_save_accel.h"
#include "hoi4_sigs.h"
#include "hook_util.h"
#include "x64_len_dec.h"
#include "jit_x64.h"
#include "dbsp_zero_alloc.h"
#include "zlib_ng_bridge.h"
#include "pdx_crypto_fast.h"
#include "pdx_seqlock_table.h"
#include "batch_coalescer.h"
#include "fast_primitives.h"
#include "tls_verified_cache.h"
#include "exact_fixed_math.h"
#include "radix_sort16.h"
#include "robin_hood_flat.h"
#include "hashed_str_index.h"
#include "script_var_fast.h"
#include "par_pool.h"
#include "os_tune.h"
#include "session_lifecycle.h"
#include "mimalloc.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hoi4_sim {

namespace {

struct ModEntry {
    uint32_t id;
    uint32_t pad;
    int64_t  val;
};
static_assert(sizeof(ModEntry) == 16);

struct CModifierView {
    const ModEntry* data;
    int32_t         cap;
    int32_t         size;
};

using FnGetDlcMask = uint32_t(__fastcall*)();
using FnModGetVal  = int64_t*(__fastcall*)(const CModifierView* mod, int64_t* out, uint32_t id);

const uint8_t* const* g_mod_def_db_slot  = nullptr;
FnGetDlcMask const*   g_dlc_mask_fn_slot = nullptr;
FnModGetVal           g_orig_mod_get     = nullptr;

constexpr uint32_t kMaxCachedModIds = 8192u;
alignas(64) uint8_t          g_mod_flags[kMaxCachedModIds]{};
alignas(64) std::atomic_flag g_mod_flags_reset_lock = ATOMIC_FLAG_INIT;
std::atomic<const uint8_t*>  g_cached_db_ptr{nullptr};
std::atomic<uint32_t>        g_cached_dlc_mask{0xFFFFFFFFu};
ckit::lifecycle::SessionLifecycleBus<16u> g_session_bus;
std::atomic<uint64_t>                     g_lifecycle_world_resets{0};
std::atomic<uintptr_t>                    g_last_gs_countries_ptr{0u};
std::atomic<uintptr_t>                    g_last_gs_tag_idx_ptr{0u};

bool g_mod_hooked = false;

__forceinline void EnsureModFlagsSynced(const uint8_t* db, uint32_t cur_dlc) noexcept {
    const uint8_t* const prev_db = g_cached_db_ptr.load(std::memory_order_acquire);
    const uint32_t prev_dlc = g_cached_dlc_mask.load(std::memory_order_relaxed);
    if (prev_db != db || prev_dlc != cur_dlc) {
        while (g_mod_flags_reset_lock.test_and_set(std::memory_order_acquire)) {
            _mm_pause();
        }
        if (g_cached_db_ptr.load(std::memory_order_relaxed) != db ||
            g_cached_dlc_mask.load(std::memory_order_relaxed) != cur_dlc) {
            for (uint32_t i = 0u; i < kMaxCachedModIds; ++i) {
                std::atomic_ref<uint8_t>(g_mod_flags[i]).store(0u, std::memory_order_relaxed);
            }
            g_cached_dlc_mask.store(cur_dlc, std::memory_order_relaxed);
            g_cached_db_ptr.store(db, std::memory_order_release);
        }
        g_mod_flags_reset_lock.clear(std::memory_order_release);
    }
}

__declspec(noinline) int64_t* ResolveAndApplyModSlow(
    const CModifierView* mod, int64_t* out, uint32_t id, int64_t raw_val) noexcept {
    const uint8_t* const db = g_mod_def_db_slot ? *g_mod_def_db_slot : nullptr;
    if (!db) {
        return g_orig_mod_get ? g_orig_mod_get(mod, out, id) : (*out = 0, out);
    }
    const FnGetDlcMask fn = g_dlc_mask_fn_slot ? *g_dlc_mask_fn_slot : nullptr;
    const uint32_t cur_dlc = fn ? fn() : 0u;
    EnsureModFlagsSynced(db, cur_dlc);

    const uint8_t* const def = db + static_cast<int64_t>(id) * 0x78;
    const uint32_t req_dlc = *reinterpret_cast<const uint32_t*>(def + 0x68);
    const bool allowed = (req_dlc == 0u) || ((cur_dlc & req_dlc) != 0u);
    const uint32_t raw_flags = *reinterpret_cast<const uint32_t*>(def + 0x60);
    const bool clamp = ((raw_flags >> 4) & 1u) != 0;
    const uint8_t fl = static_cast<uint8_t>(0x80u | (allowed ? 0x01u : 0x00u) | (clamp ? 0x02u : 0x00u));
    if (id < kMaxCachedModIds) {
        std::atomic_ref<uint8_t>(g_mod_flags[id]).store(fl, std::memory_order_relaxed);
    }
    if (!allowed) {
        *out = 0;
        return out;
    }
    if (clamp) {
        if (raw_val < 0) raw_val = 0;
        else if (raw_val > 100000) raw_val = 100000;
    }
    *out = raw_val;
    return out;
}

__declspec(noinline) int64_t* ModifierGetValueLargeSlow(
    const CModifierView* mod, int64_t* out, uint32_t id) noexcept {
    int64_t jzmc_val = 0;
    if (hoi4_accel::TryJzmcShadowOnly(mod, id, &jzmc_val)) {
        *out = jzmc_val;
        return out;
    }

    size_t rem = static_cast<size_t>(mod->size);
    const ModEntry* cur = mod->data;

    while (rem > 1u) {
        const size_t half = rem >> 1;
        const ModEntry* const next = cur + half;
        cur = (next->id < id) ? next : cur;
        rem -= half;
    }

    if (cur->id != id) {
        const size_t end_n = static_cast<size_t>(*reinterpret_cast<const volatile int32_t*>(&mod->size));
        if (cur->id > id || ++cur == mod->data + end_n || cur->id != id) {
            *out = 0;
            return out;
        }
    }

    if (id < kMaxCachedModIds) {
        const uint8_t fl = std::atomic_ref<uint8_t>(g_mod_flags[id]).load(std::memory_order_relaxed);
        if (fl & 0x80u) {
            if ((fl & 0x01u) == 0u) {
                *out = 0;
                return out;
            }
            int64_t val = cur->val;
            if (fl & 0x02u) {
                if (val < 0) val = 0;
                else if (val > 100000) val = 100000;
            }
            *out = val;
            return out;
        }
    }
    return ResolveAndApplyModSlow(mod, out, id, cur->val);
}

int64_t* __fastcall DetourModifierGetValue(const CModifierView* mod, int64_t* out, uint32_t id) noexcept {
    const int32_t sz = mod->size;
    const ModEntry* const data = mod->data;
    if (sz <= 0 || !data) {
        *out = 0;
        return out;
    }

    if (id < data[0].id || id > data[sz - 1].id) {
        *out = 0;
        return out;
    }

    if (sz <= 8) {
        const ModEntry* p = data;
        const ModEntry* const end = data + sz;
        const __m128i v_id = _mm_set1_epi32(static_cast<int32_t>(id));
        const ModEntry* hit = nullptr;
        while (p + 4 <= end) {
            const __m128i e0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0));
            const __m128i e1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
            const __m128i e2   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            const __m128i e3   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 3));
            const __m128i id01 = _mm_unpacklo_epi32(e0, e1);
            const __m128i id23 = _mm_unpacklo_epi32(e2, e3);
            const __m128i ids  = _mm_unpacklo_epi64(id01, id23);
            const int mask = _mm_movemask_epi8(_mm_cmpeq_epi32(ids, v_id));
            if (mask != 0) {
                unsigned long bit_pos = 0u;
                _BitScanForward(&bit_pos, static_cast<unsigned long>(mask));
                hit = p + (bit_pos >> 2u);
                goto small_hit;
            }
            p += 4;
        }
        while (p < end) {
            if (p->id == id) {
                hit = p;
                goto small_hit;
            }
            ++p;
        }
        *out = 0;
        return out;

    small_hit:
        if (id < kMaxCachedModIds) {
            const uint8_t fl = std::atomic_ref<uint8_t>(g_mod_flags[id]).load(std::memory_order_relaxed);
            if (fl & 0x80u) {
                if ((fl & 0x01u) == 0u) {
                    *out = 0;
                    return out;
                }
                int64_t val = hit->val;
                if (fl & 0x02u) {
                    if (val < 0) val = 0;
                    else if (val > 100000) val = 100000;
                }
                *out = val;
                return out;
            }
        }
        return ResolveAndApplyModSlow(mod, out, id, hit->val);
    }

    return ModifierGetValueLargeSlow(mod, out, id);
}

struct PdxArray8 {
    uint64_t* data;
    int32_t   cap;
    int32_t   size;
    void*     alloc;
};

using FnArrayInsert8 = uint64_t*(__fastcall*)(PdxArray8* arr, int32_t idx, const uint64_t* val);
FnArrayInsert8 g_orig_insert8[hoi4_sigs::kMaxArrayInsertSites]{};
uint32_t g_insert8_hooked = 0;

__declspec(noinline) uint64_t* ArrayInsert8MemmoveSlow(
    PdxArray8* arr, int32_t idx, uint64_t v, int32_t sz) noexcept {
    uint64_t* dst = arr->data + idx;
    std::memmove(dst + 1, dst, static_cast<size_t>(sz - idx) * sizeof(uint64_t));
    *dst = v;
    arr->size = sz + 1;
    return dst;
}

template <size_t Slot>
uint64_t* __fastcall DetourArrayInsert8(PdxArray8* arr, int32_t idx, const uint64_t* val) noexcept {
    const int32_t sz = arr->size;
    if (sz < arr->cap && static_cast<uint32_t>(idx) <= static_cast<uint32_t>(sz)) {
        const uint64_t v = *val;
        const int32_t cnt = sz - idx;
        if (cnt <= 16) {
            uint64_t* base = arr->data;
            for (int32_t k = sz; k > idx; --k) {
                base[k] = base[k - 1];
            }
            base[idx] = v;
            arr->size = sz + 1;
            return base + idx;
        }
        return ArrayInsert8MemmoveSlow(arr, idx, v, sz);
    }
    return g_orig_insert8[Slot](arr, idx, val);
}

struct StringViewArg {
    const char* ptr;
    uint64_t    len;
};

struct RobinHoodMap {
    uint64_t pad0;
    uint8_t* buckets;
    uint32_t pad10;
    int32_t  mask;
    uint8_t  max_psl;
};

using FnVarMapFind = uint8_t**(__fastcall*)(const RobinHoodMap* map, uint8_t** out_it, const StringViewArg* key);
FnVarMapFind g_orig_varmap_find = nullptr;
bool g_varmap_hooked = false;

__forceinline uint32_t Fnv1a32Exact(const char* p, int32_t len) noexcept {
    return (len > 0) ? algo::Fnv1a32(p, static_cast<size_t>(len)) : 0x811c9dc5u;
}

__forceinline bool FastMemEq(const char* a, const char* b, size_t len) noexcept {
    return algo::SwarStrEq(a, b, len);
}

__forceinline uint8_t* VarMapProbeWithHash(
    const RobinHoodMap* map, const char* key_ptr, uint64_t key_len64, uint32_t h) noexcept {
    const int64_t mask = static_cast<int64_t>(map->mask);
    const int64_t idx  = mask & static_cast<int64_t>(static_cast<int32_t>(h));
    uint8_t* b = map->buckets + idx * 0x30;

    uint32_t psl = 1u;
    if (static_cast<uint32_t>(b[4]) >= psl) {
        do {
            const uint64_t blen = *reinterpret_cast<const uint64_t*>(b + 0x18);
            if (blen == key_len64) {
                if (key_len64 == 0) return b;
                const uint64_t bcap = *reinterpret_cast<const uint64_t*>(b + 0x20);
                const char* bptr = (bcap > 0xFu)
                    ? *reinterpret_cast<const char* const*>(b + 0x08)
                    : reinterpret_cast<const char*>(b + 0x08);
                if (FastMemEq(key_ptr, bptr, static_cast<size_t>(key_len64))) {
                    return b;
                }
            }
            b += 0x30;
            ++psl;
        } while (psl <= static_cast<uint32_t>(b[4]));
    }
    return nullptr;
}

__forceinline uint8_t* VarMapProbeInline(const RobinHoodMap* map, const char* key_ptr, uint64_t key_len64) noexcept {
    const int32_t hash_len = static_cast<int32_t>(key_len64);
    const uint32_t h = (hash_len > 0) ? Fnv1a32Exact(key_ptr, hash_len) : 0x811c9dc5u;
    return VarMapProbeWithHash(map, key_ptr, key_len64, h);
}

uint8_t** __fastcall DetourVarMapFind(const RobinHoodMap* map, uint8_t** out_it, const StringViewArg* key) noexcept {
    uint8_t* hit = VarMapProbeInline(map, key->ptr, key->len);
    if (hit) {
        *out_it = hit;
        return out_it;
    }
    const int64_t end_idx = static_cast<int64_t>(static_cast<int32_t>(map->max_psl) + 1 + map->mask);
    *out_it = map->buckets + end_idx * 0x30;
    return out_it;
}

struct SupplyNode {
    uint8_t raw[32];
};
static_assert(sizeof(SupplyNode) == 32);

struct SupplyHeapView {
    SupplyNode* data;
    int32_t     cap;
    int32_t     size;
};

using FnSupplySiftDown = void(__fastcall*)(SupplyHeapView* heap, int32_t idx);
FnSupplySiftDown g_orig_supply_sift = nullptr;
bool g_supply_sift_hooked = false;

__forceinline void CopySupplyNode32(SupplyNode* __restrict dst, const SupplyNode* __restrict src) noexcept {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src->raw));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src->raw + 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst->raw), lo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst->raw + 16), hi);
}

__forceinline bool SupplyNodePrior(const SupplyNode* a_node, const SupplyNode* b_node) noexcept {
    const uint8_t* a = a_node->raw;
    const uint8_t* b = b_node->raw;

    const uint8_t a1e = a[0x1E] & 1u;
    const uint8_t b1e = b[0x1E] & 1u;
    if (a1e != b1e) return a1e == 0u;

    const int64_t a0 = *reinterpret_cast<const int64_t*>(a + 0x00);
    const int64_t b0 = *reinterpret_cast<const int64_t*>(b + 0x00);
    if (a0 != b0) return a0 > b0;

    const uint8_t a_b7 = a[0x1D] >> 7;
    const uint8_t b_b7 = b[0x1D] >> 7;
    if (a_b7 != b_b7) return a_b7 == 0u;

    const uint8_t a_b5 = (a[0x1D] >> 5) & 1u;
    const uint8_t b_b5 = (b[0x1D] >> 5) & 1u;
    if (a_b5 != b_b5) return a_b5 != 0u;

    const int64_t a8 = *reinterpret_cast<const int64_t*>(a + 0x08);
    const int64_t b8 = *reinterpret_cast<const int64_t*>(b + 0x08);
    if (a8 != b8) return a8 < b8;

    if (a[0x1C] != b[0x1C]) return a[0x1C] < b[0x1C];

    return *reinterpret_cast<const uint16_t*>(a + 0x18) < *reinterpret_cast<const uint16_t*>(b + 0x18);
}

void __fastcall DetourSupplyHeapSiftDown(SupplyHeapView* heap, int32_t idx) noexcept {
    const int32_t size = heap->size;
    if (static_cast<uint32_t>(idx) >= static_cast<uint32_t>(size)) return;

    int32_t left = idx * 2 + 1;
    if (left >= size) return;

    SupplyNode* const data = heap->data;
    SupplyNode hole;
    CopySupplyNode32(&hole, &data[idx]);

    int32_t cur = idx;
    while (left + 1 < size) {
        const int32_t right = left + 1;
        const int32_t best  = SupplyNodePrior(&data[left], &data[right]) ? left : right;
        if (SupplyNodePrior(&hole, &data[best])) {
            break;
        }
        CopySupplyNode32(&data[cur], &data[best]);
        cur  = best;
        left = cur * 2 + 1;
    }

    if (left < size && !SupplyNodePrior(&hole, &data[left])) {
        CopySupplyNode32(&data[cur], &data[left]);
        cur = left;
    }

    if (cur != idx) {
        CopySupplyNode32(&data[cur], &hole);
    }
}

using FnStrategicAirUpdate = void(__fastcall*)(void* func_obj);
FnStrategicAirUpdate g_orig_strategic_air_upd = nullptr;
bool g_air_invert_hooked = false;

void __fastcall DetourStrategicAirHourlyUpdate(void* func_obj) noexcept {
    uint8_t* const state = *reinterpret_cast<uint8_t* const*>(
        reinterpret_cast<const uint8_t*>(func_obj) + 0x08);
    volatile LONG* const cursor = reinterpret_cast<volatile LONG*>(state + 0x00);
    const int32_t end_total     = *reinterpret_cast<const int32_t*>(state + 0x18);
    const int32_t step          = *reinterpret_cast<const int32_t*>(state + 0x20);

    const uint8_t* const* const regions_arr_ptr =
        *reinterpret_cast<const uint8_t* const* const*>(state + 0x28);
    const uint8_t* const regions_arr = *regions_arr_ptr;
    const uint8_t* const* const regions_data =
        *reinterpret_cast<const uint8_t* const* const*>(regions_arr + 0x00);
    const int32_t regions_cnt = *reinterpret_cast<const int32_t*>(regions_arr + 0x0C);

    while (true) {
        const int32_t chunk_start = static_cast<int32_t>(_InterlockedExchangeAdd(cursor, step));
        if (chunk_start >= end_total) break;

        int32_t chunk_end = chunk_start + step;
        if (chunk_end > end_total) chunk_end = end_total;
        if (regions_cnt <= 0) continue;

        for (int32_t sub_start = chunk_start; sub_start < chunk_end; sub_start += 64) {
            const int32_t sub_len = ((chunk_end - sub_start) > 64) ? 64 : (chunk_end - sub_start);

            for (int32_t r = 0; r < regions_cnt; ++r) {
                const uint8_t* const region = regions_data[r];
                const int32_t wings_cnt = *reinterpret_cast<const int32_t*>(region + 0xBC);
                if (wings_cnt <= 0) continue;

                uint8_t* const country_data = *reinterpret_cast<uint8_t* const*>(region + 0xE0);
                uint64_t rem_mask = 0;
                uint8_t* flag_ptr = country_data + static_cast<int64_t>(sub_start) * 0xA0 + 0x9A;
                for (int32_t k = 0; k < sub_len; ++k) {
                    if (*flag_ptr == 0) {
                        rem_mask |= (1ULL << k);
                    }
                    flag_ptr += 0xA0;
                }
                if (rem_mask == 0) continue;

                const uint8_t* const* const wings_data =
                    *reinterpret_cast<const uint8_t* const* const*>(region + 0xB0);

                for (int32_t w = 0; w < wings_cnt; ++w) {
                    const uint8_t* const wing = wings_data[w];
                    if (*reinterpret_cast<const int32_t*>(wing + 0x14) == 0) continue;

                    const int32_t targets_cnt = *reinterpret_cast<const int32_t*>(wing + 0x64);
                    if (targets_cnt <= 0) continue;

                    const uint8_t* const owner_ptr = *reinterpret_cast<const uint8_t* const*>(wing + 0x30);
                    const int32_t owner_id         = *reinterpret_cast<const int32_t*>(owner_ptr + 0x60);
                    const uint8_t write_val        = static_cast<uint8_t>((~wing[0x12]) & 1u);
                    const uint8_t* const targets   = *reinterpret_cast<const uint8_t* const*>(wing + 0x58);

                    for (int32_t t = 0; t < targets_cnt; ++t) {
                        const int32_t tc   = *reinterpret_cast<const int32_t*>(targets + static_cast<int64_t>(t) * 8);
                        const uint32_t rel = static_cast<uint32_t>(tc - sub_start);
                        if (rel < static_cast<uint32_t>(sub_len)) {
                            const uint64_t bit = 1ULL << rel;
                            if ((rem_mask & bit) != 0 && tc != owner_id) {
                                country_data[static_cast<int64_t>(tc) * 0xA0 + 0x9A] = write_val;
                                rem_mask &= ~bit;
                                if (rem_mask == 0) break;
                            }
                        }
                    }
                    if (rem_mask == 0) break;
                }
            }
        }
    }
}

FnSupplySiftDown g_orig_supply_sift2 = nullptr;
bool g_supply_sift2_hooked = false;

__forceinline bool SupplyNodePrior2(const SupplyNode* a_node, const SupplyNode* b_node) noexcept {
    const uint8_t* a = a_node->raw;
    const uint8_t* b = b_node->raw;

    const uint8_t a1e = a[0x1E] & 1u;
    const uint8_t b1e = b[0x1E] & 1u;
    if (a1e != b1e) return a1e == 0u;

    const uint8_t a_b7 = a[0x1D] >> 7;
    const uint8_t b_b7 = b[0x1D] >> 7;
    if (a_b7 != b_b7) return a_b7 == 0u;

    const int64_t a0 = *reinterpret_cast<const int64_t*>(a + 0x00);
    const int64_t b0 = *reinterpret_cast<const int64_t*>(b + 0x00);
    if (a0 != b0) return a0 > b0;

    const uint8_t a_b5 = (a[0x1D] >> 5) & 1u;
    const uint8_t b_b5 = (b[0x1D] >> 5) & 1u;
    if (a_b5 != b_b5) return a_b5 != 0u;

    const int64_t a8 = *reinterpret_cast<const int64_t*>(a + 0x08);
    const int64_t b8 = *reinterpret_cast<const int64_t*>(b + 0x08);
    if (a8 != b8) return a8 < b8;

    if (a[0x1C] != b[0x1C]) return a[0x1C] < b[0x1C];

    return *reinterpret_cast<const uint16_t*>(a + 0x18) < *reinterpret_cast<const uint16_t*>(b + 0x18);
}

void __fastcall DetourSupplyHeapSiftDown2(SupplyHeapView* heap, int32_t idx) noexcept {
    const int32_t size = heap->size;
    if (static_cast<uint32_t>(idx) >= static_cast<uint32_t>(size)) return;

    int32_t left = idx * 2 + 1;
    if (left >= size) return;

    SupplyNode* const data = heap->data;
    SupplyNode hole;
    CopySupplyNode32(&hole, &data[idx]);

    int32_t cur = idx;
    while (left + 1 < size) {
        const int32_t right = left + 1;
        const int32_t best  = SupplyNodePrior2(&data[left], &data[right]) ? left : right;
        if (SupplyNodePrior2(&hole, &data[best])) {
            break;
        }
        CopySupplyNode32(&data[cur], &data[best]);
        cur  = best;
        left = cur * 2 + 1;
    }

    if (left < size && !SupplyNodePrior2(&hole, &data[left])) {
        CopySupplyNode32(&data[cur], &data[left]);
        cur = left;
    }

    if (cur != idx) {
        CopySupplyNode32(&data[cur], &hole);
    }
}

const uint8_t* const* g_gamestate_slot  = nullptr;
uint32_t g_off_gs_tag_to_idx            = 0u;
uint32_t g_off_gs_countries             = 0u;

using FnTagGetIndex    = uint32_t(__fastcall*)(const uint32_t* tag);
using FnTagGetCountry  = void*(__fastcall*)(const uint32_t* tag);
using FnTradeInfluence = void**(__fastcall*)(const uint8_t* obj, void** out, const uint8_t* key);

FnTagGetIndex    g_orig_tag_get_index   = nullptr;
FnTagGetCountry  g_orig_tag_get_country = nullptr;
FnTradeInfluence g_orig_trade_influence = nullptr;
uint32_t g_leaf_fast_hooked = 0;

__forceinline uint32_t InlineTagGetIndex(const uint32_t* tag) noexcept {
    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t raw = static_cast<int32_t>(*tag);
    if (!gs) return static_cast<uint32_t>(raw);
    const auto* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    return tbl[raw];
}

uint32_t __fastcall DetourTagGetIndex(const uint32_t* tag) noexcept {
    return InlineTagGetIndex(tag);
}

void* __fastcall DetourTagGetCountry(const uint32_t* tag) noexcept {
    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t raw = static_cast<int32_t>(*tag);
    const int32_t idx = (raw == 0)
        ? 0
        : static_cast<int32_t>((*reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx))[raw]);
    void* const* const countries = *reinterpret_cast<void* const* const*>(gs + g_off_gs_countries);
    return countries[idx];
}

void** __fastcall DetourGetCachedTradeInfluence(const uint8_t* obj, void** out, const uint8_t* key) noexcept {
    if (*reinterpret_cast<const int32_t*>(obj + 0xFC) == 0) {
        *out = nullptr;
        return out;
    }
    void* const* const arr = *reinterpret_cast<void* const* const*>(obj + 0xF0);
    const int32_t idx = *reinterpret_cast<const int32_t*>(key + 0x04);
    *out = arr[idx];
    return out;
}

using FnSparseRemoveAll = void(__fastcall*)(uint8_t* self);
FnSparseRemoveAll g_orig_sparse_remove = nullptr;
bool g_sparse_rem_hooked = false;

__declspec(noinline) int32_t SparseRemoveLinearFallback(
    uint8_t* container, uint8_t* self, int32_t sz, int32_t* idx_map, int32_t idx_cap) noexcept {
    void** const arr = *reinterpret_cast<void***>(container + 0xC8);
    void** cur = arr;
    void** end = arr + sz;
    while (cur != end) {
        if (*cur == self) {
            --end;
            if (cur != end) {
                void* const moved_ptr = *end;
                *cur = moved_ptr;
                if (moved_ptr && moved_ptr != self) {
                    const auto* const moved = reinterpret_cast<const uint32_t*>(moved_ptr);
                    const int32_t moved_id = (*moved == 0u)
                        ? 0
                        : static_cast<int32_t>(InlineTagGetIndex(moved));
                    if (static_cast<uint32_t>(moved_id) < static_cast<uint32_t>(idx_cap)) {
                        idx_map[moved_id] = static_cast<int32_t>(cur - arr);
                    }
                }
            }
        } else {
            ++cur;
        }
    }
    const int32_t new_sz = static_cast<int32_t>(end - arr);
    if (sz - new_sz > 0) {
        *reinterpret_cast<int32_t*>(container + 0xD4) = new_sz;
        return new_sz;
    }
    return sz;
}

void __fastcall DetourSparseRemoveAll(uint8_t* self) noexcept {
    const int32_t cnt = *reinterpret_cast<const int32_t*>(self + 0x2C);
    if (cnt > 0) {
        uint8_t** const containers = *reinterpret_cast<uint8_t***>(self + 0x20);
        const uint32_t raw_self = *reinterpret_cast<const uint32_t*>(self);
        const int32_t self_id = (raw_self == 0u)
            ? 0
            : static_cast<int32_t>(InlineTagGetIndex(reinterpret_cast<const uint32_t*>(self)));

        for (int32_t i = 0; i < cnt; ++i) {
            uint8_t* const rdi = containers[i];
            const int32_t idx_cap = *reinterpret_cast<const int32_t*>(rdi + 0xEC);
            if (idx_cap <= self_id) continue;

            int32_t* const idx_map = *reinterpret_cast<int32_t**>(rdi + 0xE0);
            const int32_t pos = idx_map[self_id];
            if (pos == -1) continue;

            idx_map[self_id] = -1;
            void** const arr = *reinterpret_cast<void***>(rdi + 0xC8);
            int32_t sz = *reinterpret_cast<int32_t*>(rdi + 0xD4);

            if (static_cast<uint32_t>(pos) < static_cast<uint32_t>(sz) && arr[pos] == self) {
                --sz;
                arr[pos] = arr[sz];
                *reinterpret_cast<int32_t*>(rdi + 0xD4) = sz;
                if (pos < sz && arr[pos] != nullptr) {
                    const auto* const moved = reinterpret_cast<const uint32_t*>(arr[pos]);
                    const int32_t moved_id = (*moved == 0u)
                        ? 0
                        : static_cast<int32_t>(InlineTagGetIndex(moved));
                    if (static_cast<uint32_t>(moved_id) < static_cast<uint32_t>(idx_cap)) {
                        idx_map[moved_id] = pos;
                    }
                }
            } else {
                SparseRemoveLinearFallback(rdi, self, sz, idx_map, idx_cap);
            }
        }
    }
    *reinterpret_cast<int32_t*>(self + 0x2C) = 0;
    *reinterpret_cast<int32_t*>(self + 0x14) = 0;
}

struct TryEmplaceResult {
    uint8_t* bucket;
    uint8_t  inserted;
};

using FnVarMapTryEmplace = TryEmplaceResult*(__fastcall*)(
    RobinHoodMap* map, TryEmplaceResult* out_res, uint32_t hash,
    const StringViewArg* key, const int64_t* default_val);
using FnVarMapGetOrIns = int64_t*(__fastcall*)(
    uint8_t* obj, const StringViewArg* key, int64_t default_val);

FnVarMapTryEmplace g_orig_varmap_try_emplace = nullptr;
FnVarMapGetOrIns   g_orig_varmap_get_or_ins  = nullptr;
bool g_varmap_emp_hooked = false;
bool g_varmap_ins_hooked = false;

__forceinline uint8_t* RobinHoodProbeExisting(
    const RobinHoodMap* map, uint32_t h, const char* key_ptr, uint64_t key_len64) noexcept {
    const int64_t mask = static_cast<int64_t>(map->mask);
    const int64_t idx  = mask & static_cast<int64_t>(static_cast<int32_t>(h));
    uint8_t* b = map->buckets + idx * 0x30;
    uint8_t psl = 1;
    if (b[4] >= psl) {
        do {
            const uint64_t blen = *reinterpret_cast<const uint64_t*>(b + 0x18);
            if (blen == key_len64) {
                if (key_len64 == 0) return b;
                const uint64_t bcap = *reinterpret_cast<const uint64_t*>(b + 0x20);
                const char* bptr = (bcap > 0xFu)
                    ? *reinterpret_cast<const char* const*>(b + 0x08)
                    : reinterpret_cast<const char*>(b + 0x08);
                if (FastMemEq(key_ptr, bptr, static_cast<size_t>(key_len64))) {
                    return b;
                }
            }
            b += 0x30;
            ++psl;
        } while (psl <= b[4]);
    }
    return nullptr;
}

struct TlsTempVarDirty {
    static constexpr uint32_t kMaxSlots = 64u;
    uint8_t* map_vmap   = nullptr;
    uint8_t* buckets    = nullptr;
    int32_t  mask       = 0;
    uint8_t  max_psl    = 0u;
    uint32_t count      = 0u;
    bool     overflowed = false;
    uint32_t slots[kMaxSlots]{};
};
thread_local TlsTempVarDirty t_temp_vm_dirty{};

__forceinline void RecordTempVarMapInsert(const RobinHoodMap* map, const uint8_t* bucket) noexcept {
    TlsTempVarDirty& d = t_temp_vm_dirty;
    if (d.map_vmap == nullptr || reinterpret_cast<const uint8_t*>(map) != d.map_vmap + 0x10) {
        return;
    }
    if (!bucket || !map->buckets ||
        map->buckets != d.buckets || map->mask != d.mask || map->max_psl != d.max_psl ||
        bucket < map->buckets || d.count >= TlsTempVarDirty::kMaxSlots) {
        d.overflowed = true;
        return;
    }
    const uintptr_t diff = static_cast<uintptr_t>(bucket - map->buckets);
    d.slots[d.count++] = static_cast<uint32_t>(diff / 0x30u);
}

TryEmplaceResult* __fastcall DetourVarMapTryEmplace(
    RobinHoodMap* map, TryEmplaceResult* out_res, uint32_t hash,
    const StringViewArg* key, const int64_t* default_val) noexcept {
    uint8_t* const hit = RobinHoodProbeExisting(map, hash, key->ptr, key->len);
    if (hit) {
        out_res->bucket   = hit;
        out_res->inserted = 0;
        return out_res;
    }
    TryEmplaceResult* const r = g_orig_varmap_try_emplace(map, out_res, hash, key, default_val);
    if (r && r->inserted) {
        RecordTempVarMapInsert(map, r->bucket);
    }
    return r;
}

__declspec(noinline) int64_t* VarMapGetOrInsSlow(
    uint8_t* obj, RobinHoodMap* map, uint32_t h, const StringViewArg* key, int64_t default_val) noexcept {
    if (g_orig_varmap_try_emplace) {
        TryEmplaceResult res{};
        g_orig_varmap_try_emplace(map, &res, h, key, &default_val);
        if (res.inserted) {
            RecordTempVarMapInsert(map, res.bucket);
        }
        return reinterpret_cast<int64_t*>(res.bucket + 0x28);
    }
    if (t_temp_vm_dirty.map_vmap == obj) {
        t_temp_vm_dirty.overflowed = true;
    }
    return g_orig_varmap_get_or_ins(obj, key, default_val);
}

int64_t* __fastcall DetourVarMapGetOrIns(
    uint8_t* obj, const StringViewArg* key, int64_t default_val) noexcept {
    auto* const map = reinterpret_cast<RobinHoodMap*>(obj + 0x10);
    const char* const key_ptr = key->ptr;
    const uint64_t key_len64  = key->len;
    const int32_t hash_len    = static_cast<int32_t>(key_len64);
    const uint32_t h = (hash_len > 0) ? Fnv1a32Exact(key_ptr, hash_len) : 0x811c9dc5u;

    uint8_t* const hit = RobinHoodProbeExisting(map, h, key_ptr, key_len64);
    if (hit) {
        return reinterpret_cast<int64_t*>(hit + 0x28);
    }
    return VarMapGetOrInsSlow(obj, map, h, key, default_val);
}

struct FrustumVisEntry {
    int32_t        prov_idx;
    uint32_t       pad;
    const uint8_t* cam_ptr;
};
static_assert(sizeof(FrustumVisEntry) == 16);

struct FrustumCamSoA {
    const uint8_t* cam_ptr;
    int32_t        cam_idx;
    float          cam_x;
    float          cam_z;
    float          cam_y_sq;
    __m128         nx4;
    __m128         ny_py4;
    __m128         nz4;
    __m128         d4;
    __m128         mx_mask;
    __m128         mz_mask;
};

using FnFrustumCull = void(__fastcall*)(const uint8_t* ctx, const int32_t* range);
FnFrustumCull g_orig_frustum_cull = nullptr;
bool g_frustum_cull_hooked = false;

__forceinline void LoadCamSoA(const uint8_t* cam_ptr, int32_t cam_idx, FrustumCamSoA& out) noexcept {
    const __m128 zero = _mm_setzero_ps();
    out.cam_ptr = cam_ptr;
    out.cam_idx = cam_idx;
    out.cam_x   = *reinterpret_cast<const float*>(cam_ptr + 0x180);
    const float cy = (*reinterpret_cast<const float*>(cam_ptr + 0x184) - 9.5f) * 0.5f;
    out.cam_y_sq = cy * cy;
    out.cam_z   = *reinterpret_cast<const float*>(cam_ptr + 0x188);

    const auto* pl = reinterpret_cast<const float*>(cam_ptr + 0x1B8);
    __m128 r0 = _mm_loadu_ps(pl + 0);
    __m128 r1 = _mm_loadu_ps(pl + 4);
    __m128 r2 = _mm_loadu_ps(pl + 8);
    __m128 r3 = _mm_loadu_ps(pl + 12);
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);

    out.nx4     = r0;
    out.nz4     = r2;
    out.d4      = r3;
    out.mx_mask = _mm_cmpgt_ps(r0, zero);
    out.mz_mask = _mm_cmpgt_ps(r2, zero);

    const __m128 my_mask = _mm_cmpgt_ps(r1, zero);
    const __m128 py4     = _mm_andnot_ps(my_mask, _mm_set1_ps(70.0f));
    out.ny_py4           = _mm_mul_ps(r1, py4);
}

void __fastcall DetourFrustumCullRange(const uint8_t* ctx, const int32_t* range) noexcept {
    const int32_t start = range[0];
    const int32_t end   = range[1];
    if (start == end) return;

    const uint8_t* const r9 = *reinterpret_cast<const uint8_t* const*>(ctx + 0x00);
    const uint8_t* const* const provs_arr  = *reinterpret_cast<const uint8_t* const* const*>(r9 + 0x68);
    const uint8_t* const cam_base          = *reinterpret_cast<const uint8_t* const*>(r9 + 0x20);
    const uint8_t* const* const bounds_arr = **reinterpret_cast<const uint8_t* const* const* const*>(ctx + 0x08);
    uint8_t* const vis_flags               = **reinterpret_cast<uint8_t** const*>(ctx + 0x10);
    volatile LONG* const vis_cnt           = *reinterpret_cast<volatile LONG* const*>(ctx + 0x18);
    FrustumVisEntry* const vis_list        = **reinterpret_cast<FrustumVisEntry** const*>(ctx + 0x20);
    volatile LONG* const extra_cnt         = *reinterpret_cast<volatile LONG* const*>(ctx + 0x28);
    int32_t* const extra_list              = **reinterpret_cast<int32_t** const*>(ctx + 0x30);

    FrustumCamSoA cams[3];
    int32_t num_cams = 0;
    LoadCamSoA(cam_base + 0x10, 0, cams[num_cams++]);
    if (cam_base[0x6F8] != 0) {
        if (cam_base[0x670] != 0) LoadCamSoA(cam_base + 0x230, 1, cams[num_cams++]);
        if (cam_base[0x671] != 0) LoadCamSoA(cam_base + 0x450, 2, cams[num_cams++]);
    }

    constexpr int32_t kBatch = 64;
    FrustumVisEntry local_vis[kBatch];
    int32_t local_extra[kBatch];
    int32_t lvis_n = 0;
    int32_t lext_n = 0;

    auto flush_vis = [&]() {
        if (lvis_n > 0) {
            const int32_t base = static_cast<int32_t>(_InterlockedExchangeAdd(vis_cnt, lvis_n));
            std::memcpy(vis_list + base, local_vis, static_cast<size_t>(lvis_n) * sizeof(FrustumVisEntry));
            lvis_n = 0;
        }
    };
    auto flush_extra = [&]() {
        if (lext_n > 0) {
            const int32_t base = static_cast<int32_t>(_InterlockedExchangeAdd(extra_cnt, lext_n));
            std::memcpy(extra_list + base, local_extra, static_cast<size_t>(lext_n) * sizeof(int32_t));
            lext_n = 0;
        }
    };

    const __m128 zero = _mm_setzero_ps();
    const uint8_t* const default_cam = cam_base + 0x10;

    for (int32_t idx = start; idx != end; ++idx) {
        const uint8_t* const bnd = bounds_arr[idx];
        const int32_t min_x = *reinterpret_cast<const int32_t*>(bnd + 0x88);
        const int32_t min_z = *reinterpret_cast<const int32_t*>(bnd + 0x8C);
        const int32_t max_x = min_x + *reinterpret_cast<const int32_t*>(bnd + 0x90);
        const int32_t max_z = min_z + *reinterpret_cast<const int32_t*>(bnd + 0x94);

        const __m128 box_f  = _mm_cvtepi32_ps(_mm_set_epi32(max_z, min_z, max_x, min_x));
        const __m128 min_x4 = _mm_shuffle_ps(box_f, box_f, _MM_SHUFFLE(0, 0, 0, 0));
        const __m128 max_x4 = _mm_shuffle_ps(box_f, box_f, _MM_SHUFFLE(1, 1, 1, 1));
        const __m128 min_z4 = _mm_shuffle_ps(box_f, box_f, _MM_SHUFFLE(2, 2, 2, 2));
        const __m128 max_z4 = _mm_shuffle_ps(box_f, box_f, _MM_SHUFFLE(3, 3, 3, 3));

        const uint8_t* best_cam = default_cam;
        int32_t best_cam_idx    = 0;
        bool visible            = false;

        if (num_cams == 1) {
            const FrustumCamSoA& c = cams[0];
            const __m128 px4  = _mm_or_ps(_mm_and_ps(c.mx_mask, min_x4), _mm_andnot_ps(c.mx_mask, max_x4));
            const __m128 pz4  = _mm_or_ps(_mm_and_ps(c.mz_mask, min_z4), _mm_andnot_ps(c.mz_mask, max_z4));
            const __m128 dot4 = _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(px4, c.nx4), c.ny_py4),
                                                      _mm_mul_ps(pz4, c.nz4)),
                                           c.d4);
            visible = (_mm_movemask_ps(_mm_cmpgt_ps(dot4, zero)) == 0);
        } else {
            const float cx = static_cast<float>(*reinterpret_cast<const int32_t*>(bnd + 0xB8));
            const float cz = static_cast<float>(*reinterpret_cast<const int32_t*>(bnd + 0xBC));
            float best_dist = -1.0f;

            for (int32_t ci = 0; ci < num_cams; ++ci) {
                const FrustumCamSoA& c = cams[ci];
                const float dx = c.cam_x - cx;
                const float dz = c.cam_z - cz;
                const float dist_sq = (c.cam_y_sq + dx * dx) + dz * dz;

                const __m128 px4  = _mm_or_ps(_mm_and_ps(c.mx_mask, min_x4), _mm_andnot_ps(c.mx_mask, max_x4));
                const __m128 pz4  = _mm_or_ps(_mm_and_ps(c.mz_mask, min_z4), _mm_andnot_ps(c.mz_mask, max_z4));
                const __m128 dot4 = _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(px4, c.nx4), c.ny_py4),
                                                          _mm_mul_ps(pz4, c.nz4)),
                                               c.d4);
                if (_mm_movemask_ps(_mm_cmpgt_ps(dot4, zero)) == 0) {
                    if (!visible || best_dist > dist_sq) {
                        best_cam     = c.cam_ptr;
                        visible      = true;
                        best_cam_idx = c.cam_idx;
                        best_dist    = dist_sq;
                    }
                } else {
                    if (0.0f > best_dist) {
                        best_dist = dist_sq;
                    }
                }
            }
        }

        const bool flag2 = ((provs_arr[idx][0x1761] & 2u) != 0u);
        vis_flags[idx] = static_cast<uint8_t>(
            vis_flags[idx] | (visible ? 2u : 0u) | (1u << (best_cam_idx + 2)));

        if (visible || flag2) {
            local_vis[lvis_n].prov_idx = idx;
            local_vis[lvis_n].pad      = 0;
            local_vis[lvis_n].cam_ptr  = best_cam;
            if (++lvis_n == kBatch) flush_vis();

            if (!visible) {
                local_extra[lext_n] = idx;
                if (++lext_n == kBatch) flush_extra();
            }
        }
    }

    flush_vis();
    flush_extra();
}

using FnScriptValEval = int64_t*(__fastcall*)(
    const uint8_t* sv, int64_t* out, void* a3, void* a4, uint8_t a5);
using FnScriptValFormulaEval = int64_t*(__fastcall*)(
    const uint8_t* formula, int64_t* out, void* a3);
FnScriptValEval        g_orig_script_val_eval = nullptr;
FnScriptValFormulaEval g_sv_formula_eval      = nullptr;
bool g_script_val_hooked = false;

using FnGetTempVarMap = const uint8_t*(__fastcall*)();
using FnResolveVarMap = const uint8_t*(__fastcall*)(
    const uint8_t* sv, void* scope_ctx, int32_t* out_a, int32_t* out_b,
    void* p1, void* p2, void* p3, void* p4, void* p5, void* p6);
FnGetTempVarMap g_get_temp_varmap     = nullptr;
FnResolveVarMap g_fn_resolve_varmap   = nullptr;
const uint32_t* g_hoi4_tls_index_slot = nullptr;

__forceinline const uint8_t* GetTempVarMapFast() noexcept {
    if (g_hoi4_tls_index_slot != nullptr) {
        const uint8_t* const tls_base =
            reinterpret_cast<const uint8_t* const*>(__readgsqword(0x58))[*g_hoi4_tls_index_slot];
        if (tls_base && tls_base[0x20E8] != 0u) {
            return tls_base + 0x30;
        }
    }
    return g_get_temp_varmap ? g_get_temp_varmap() : nullptr;
}

int64_t* __fastcall DetourScriptValEval(
    const uint8_t* sv, int64_t* out, void* a3, void* a4, uint8_t a5) noexcept;

__declspec(noinline) int64_t* DetourScriptValEvalFallback(
    const uint8_t* sv, int64_t* out, void* a3, void* a4, uint8_t a5) noexcept {
    if (a5 == 0u && sv[0x0A] == 0u &&
        *reinterpret_cast<const uint64_t*>(sv + 0x48) == 0ULL &&
        *reinterpret_cast<const uint32_t*>(sv + 0x34) == 0x4C17u &&
        *reinterpret_cast<const uint32_t*>(sv + 0x38) == 0x4C17u) {
        const uint64_t base_len = *reinterpret_cast<const uint64_t*>(sv + 0x80);
        if (base_len != 0ULL && base_len <= 108ULL) {
            const bool is_temp_only = (sv[0x0E] != 0u);
            const bool has_explicit_scope =
                sv[0x0C] != 0u ||
                *reinterpret_cast<const int32_t*>(sv + 0x10) != 0 ||
                *reinterpret_cast<const int32_t*>(sv + 0x18) > 0 ||
                *reinterpret_cast<const uint64_t*>(sv + 0x20) != 0ULL ||
                *reinterpret_cast<const int32_t*>(sv + 0x28) > 0 ||
                *reinterpret_cast<const int32_t*>(sv + 0x2C) != 0 ||
                *reinterpret_cast<const int32_t*>(sv + 0x30) != 0 ||
                *reinterpret_cast<const uint64_t*>(sv + 0x50) != 0ULL ||
                *reinterpret_cast<const int32_t*>(sv + 0x64) != 0;
            const bool check_temp   = is_temp_only || !has_explicit_scope;
            const bool can_scope    = (!is_temp_only && g_fn_resolve_varmap != nullptr);
            if (check_temp || can_scope) {
                const uint64_t base_cap = *reinterpret_cast<const uint64_t*>(sv + 0x88);
                const char* const base_ptr = (base_cap > 0xFu)
                    ? *reinterpret_cast<const char* const*>(sv + 0x70)
                    : reinterpret_cast<const char*>(sv + 0x70);
                const uint8_t* const prefix_sv = *reinterpret_cast<const uint8_t* const*>(sv + 0x90);
                const uint8_t* const idx_sv = a4
                    ? reinterpret_cast<const uint8_t*>(a4)
                    : *reinterpret_cast<const uint8_t* const*>(sv + 0xA0);

                char name_buf[160];
                const char* nptr = base_ptr;
                uint64_t    nlen = base_len;
                bool name_ok = true;
                if (prefix_sv != nullptr || idx_sv != nullptr) {
                    size_t pos = static_cast<size_t>(base_len);
                    std::memcpy(name_buf, base_ptr, pos);
                    if (prefix_sv != nullptr) {
                        size_t pfx_len = 0u;
                        if (!TryFormatDynamicVarPrefix(prefix_sv, a3, name_buf + pos, sizeof(name_buf) - pos - 24u, pfx_len)) {
                            name_ok = false;
                        } else {
                            pos += pfx_len;
                        }
                    }
                    if (name_ok && idx_sv != nullptr) {
                        name_buf[pos++] = '^';
                        if (idx_sv[0x98] != 0u) {
                            name_buf[pos++] = 'n';
                            name_buf[pos++] = 'u';
                            name_buf[pos++] = 'm';
                        } else {
                            int64_t idx_fp = 0LL;
                            if (idx_sv[9] != 0u) {
                                idx_fp = *reinterpret_cast<const int64_t*>(idx_sv + 0x40);
                            } else {
                                DetourScriptValEval(idx_sv, &idx_fp, a3, nullptr, 0u);
                            }
                            pos += algo::FormatInt32Decimal(name_buf + pos, static_cast<int32_t>(idx_fp / 100000LL));
                        }
                    }
                    nptr = name_buf;
                    nlen = static_cast<uint64_t>(pos);
                }

                if (name_ok) {
                    uint32_t hash_val = 0u;
                    bool has_hash = false;
                    bool temp_ok = true;
                    if (check_temp) {
                        const uint8_t* const tmap = GetTempVarMapFast();
                        if (tmap == nullptr) {
                            temp_ok = false;
                        } else {
                            if (*reinterpret_cast<const int32_t*>(tmap + 0x20) > 0) {
                                hash_val = Fnv1a32Exact(nptr, static_cast<int32_t>(nlen));
                                has_hash = true;
                                const uint8_t* const hit = VarMapProbeWithHash(
                                    reinterpret_cast<const RobinHoodMap*>(tmap + 0x10), nptr, nlen, hash_val);
                                if (hit != nullptr) {
                                    *out = *reinterpret_cast<const int64_t*>(hit + 0x28);
                                    return out;
                                }
                            }
                            if (is_temp_only) {
                                *out = 0LL;
                                return out;
                            }
                        }
                    }

                    if (temp_ok && can_scope) {
                        int32_t out_a = 0, out_b = 0;
                        uint64_t p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0;
                        const uint8_t* const vm = g_fn_resolve_varmap(
                            sv, a3, &out_a, &out_b, &p1, &p2, &p3, &p4, &p5, &p6);
                        if (vm == nullptr) {
                            *out = 0LL;
                            return out;
                        }
                        const uint8_t* const dyn_map = *reinterpret_cast<const uint8_t* const*>(vm + 0x30);
                        if (algo::MsvcUnorderedMapFindFnv1a(dyn_map, base_ptr, base_len) == nullptr) {
                            if (*reinterpret_cast<const int32_t*>(vm + 0x20) > 0) {
                                if (!has_hash) {
                                    hash_val = Fnv1a32Exact(nptr, static_cast<int32_t>(nlen));
                                }
                                const uint8_t* const hit = VarMapProbeWithHash(
                                    reinterpret_cast<const RobinHoodMap*>(vm + 0x10), nptr, nlen, hash_val);
                                if (hit != nullptr) {
                                    *out = *reinterpret_cast<const int64_t*>(hit + 0x28);
                                    return out;
                                }
                            }
                            *out = 0LL;
                            return out;
                        }
                    }
                }
            }
        }
    }
    return g_orig_script_val_eval(sv, out, a3, a4, a5);
}

int64_t* __fastcall DetourScriptValEval(
    const uint8_t* sv, int64_t* out, void* a3, void* a4, uint8_t a5) noexcept {
    if (sv[9] != 0) {
        *out = *reinterpret_cast<const int64_t*>(sv + 0x40);
        return out;
    }
    if (sv[11] == 0) {
        const uint8_t* const formula = *reinterpret_cast<const uint8_t* const*>(sv + 0xA8);
        if (formula != nullptr) {
            if (*reinterpret_cast<const int32_t*>(formula + 0x2C) == 0) {
                *out = *reinterpret_cast<const int64_t*>(formula + 0x18);
                return out;
            }
            if (g_sv_formula_eval != nullptr) {
                return g_sv_formula_eval(formula, out, a3);
            }
        }
        if (hoi4_accel::TryFastScriptValEvalExt(sv, out, a3, a4, a5)) {
            return out;
        }
        return DetourScriptValEvalFallback(sv, out, a3, a4, a5);
    }
    return g_orig_script_val_eval(sv, out, a3, a4, a5);
}

using FnSparseLookup = uint8_t*(__fastcall*)(uint8_t* obj, int32_t key);
FnSparseLookup g_orig_sparse_lookup = nullptr;
const void*    g_pdx_new_del_alloc  = nullptr;
const void*    g_small_alloc_vtbl   = nullptr;

__declspec(noinline) uint8_t* SparseIndexedLookupInsertSlow(uint8_t* obj, int32_t key) noexcept {
    int32_t* const idx_map = *reinterpret_cast<int32_t* const*>(obj);
    const int32_t sz  = *reinterpret_cast<const int32_t*>(obj + 0x24);
    const int32_t cap = *reinterpret_cast<const int32_t*>(obj + 0x20);
    if (sz < cap && g_pdx_new_del_alloc && g_small_alloc_vtbl && g_gamestate_slot) {
        uint8_t* const elem = *reinterpret_cast<uint8_t* const*>(obj + 0x18) + static_cast<int64_t>(sz) * 0xD8LL;
        if (!hoi4_accel::TryFastInitRetainedSparseSlot(obj, sz, key)) {
            idx_map[key] = sz;
            *reinterpret_cast<int32_t*>(obj + 0x24) = sz + 1;
            std::memset(elem, 0, 0xD8u);
            *reinterpret_cast<uint16_t*>(elem + 0x00)    = static_cast<uint16_t>(key);
            *reinterpret_cast<int64_t*>(elem + 0x10)     = -1LL;
            *reinterpret_cast<const void**>(elem + 0x28) = g_pdx_new_del_alloc;
            *reinterpret_cast<void**>(elem + 0x30)       = elem + 0x50;
            *reinterpret_cast<int32_t*>(elem + 0x38)     = 8;
            *reinterpret_cast<void**>(elem + 0x40)       = elem + 0x48;
            *reinterpret_cast<const void**>(elem + 0x48) = g_small_alloc_vtbl;
            *reinterpret_cast<const void**>(elem + 0xD0) = g_pdx_new_del_alloc;
        } else {
            idx_map[key] = sz;
            *reinterpret_cast<int32_t*>(obj + 0x24) = sz + 1;
        }

        const uint8_t* const gs = *g_gamestate_slot;
        const uint8_t* const gs8 = gs + 8;
        using FnGetProvArrV2 = const uint8_t* const* const*(__fastcall*)(const void*);
        const auto vfn2 = (*reinterpret_cast<const FnGetProvArrV2* const*>(gs8))[2];
        const uint8_t* const* const provs = *vfn2(gs8);
        const uint8_t* const prov = provs[key];
        const uint8_t* const st = *reinterpret_cast<const uint8_t* const*>(prov + 0xC0);
        if (st) {
            const int32_t sid = *reinterpret_cast<const int32_t*>(st + 0x58);
            int32_t* const head = *reinterpret_cast<int32_t* const*>(obj + 0x48);
            *reinterpret_cast<int32_t*>(elem + 0x10) = head[sid];
            head[sid] = key;
        }
        const uint8_t* const sr = *reinterpret_cast<const uint8_t* const*>(prov + 0xC8);
        if (sr) {
            const int32_t rid = *reinterpret_cast<const int32_t*>(sr + 0x58);
            int32_t* const head = *reinterpret_cast<int32_t* const*>(obj + 0x60);
            *reinterpret_cast<int32_t*>(elem + 0x14) = head[rid];
            head[rid] = key;
        }
        return elem;
    }
    hoi4_accel::OnSparseMapGrowing(obj);
    return g_orig_sparse_lookup(obj, key);
}

uint8_t* __fastcall DetourSparseIndexedLookup(uint8_t* obj, int32_t key) noexcept {
    const int32_t* const idx_map = *reinterpret_cast<const int32_t* const*>(obj);
    const int32_t slot = idx_map[key];
    if (slot >= 0) {
        return *reinterpret_cast<uint8_t* const*>(obj + 0x18) + static_cast<int64_t>(slot) * 0xD8LL;
    }
    return SparseIndexedLookupInsertSlow(obj, key);
}

using FnIsAtWarWith = uint8_t(__fastcall*)(const uint8_t* country, const uint32_t* other_tag);
FnIsAtWarWith g_orig_is_at_war = nullptr;

uint8_t __fastcall DetourIsAtWarWith(const uint8_t* country, const uint32_t* other_tag) noexcept {
    const int32_t self_raw  = *reinterpret_cast<const int32_t*>(country + 8);
    const int32_t other_raw = static_cast<int32_t>(other_tag[0]);
    if (other_raw == self_raw) return 0;
    if (other_raw != 0 && self_raw != 0) {
        const uint32_t self_idx = InlineTagGetIndex(reinterpret_cast<const uint32_t*>(country + 8));
        if (other_tag[1] == self_idx) return 0;
    }
    if (self_raw <= 0) return 0;
    const uint8_t* const diplo_mgr = *reinterpret_cast<const uint8_t* const*>(country + 0xF88);
    const uint8_t* const* const rels = *reinterpret_cast<const uint8_t* const* const*>(diplo_mgr + 8);
    const uint8_t* const rel = rels[static_cast<int32_t>(other_tag[1])];
    if (!rel) return 0;
    const uint8_t* const war = *reinterpret_cast<const uint8_t* const*>(rel + 0x2E8);
    return (war && war[0x49] == 0) ? 1u : 0u;
}

using FnRelCanTrade = uint8_t(__fastcall*)(const uint8_t* rel);
FnRelCanTrade g_orig_rel_can_trade = nullptr;
bool g_rel_trade_hooked = false;

__forceinline uint8_t InlineRelCanTrade(
    const uint8_t* rel, const uint32_t* tbl, const uint8_t* const* countries) noexcept {
    if (*reinterpret_cast<const int64_t*>(rel + 0x2F8) != 0) return 0u;
    if (*reinterpret_cast<const int64_t*>(rel + 0x260) != 0) return 0u;
    if (*reinterpret_cast<const int64_t*>(rel + 0x268) != 0) return 0u;
    const uint8_t* const war = *reinterpret_cast<const uint8_t* const*>(rel + 0x2E8);
    if (war && war[0x49] == 0) return 0u;

    const int32_t owner_raw = *reinterpret_cast<const int32_t*>(rel + 0x50);
    const int32_t owner_idx = (owner_raw == 0) ? 0 : static_cast<int32_t>(tbl[owner_raw]);
    const uint8_t* const owner_ctry = countries[owner_idx];

    if (*reinterpret_cast<const int32_t*>(owner_ctry + 0xFC) == 0) return 0u;

    const uint8_t* const tgt_obj = *reinterpret_cast<const uint8_t* const*>(rel + 0x1F0);
    const uint8_t* const tgt_tag = *reinterpret_cast<const uint8_t* const*>(tgt_obj + 0x2D0);
    const int32_t tgt_raw = *reinterpret_cast<const int32_t*>(tgt_tag + 8);
    const int32_t tgt_idx = (tgt_raw == 0) ? 0 : static_cast<int32_t>(tbl[tgt_raw]);

    const int64_t* const ti_arr = *reinterpret_cast<const int64_t* const*>(owner_ctry + 0xF0);
    return (ti_arr[tgt_idx] > 0) ? 1u : 0u;
}

uint8_t __fastcall DetourRelCanTrade(const uint8_t* rel) noexcept {
    if (*reinterpret_cast<const int64_t*>(rel + 0x2F8) != 0) return 0u;
    if (*reinterpret_cast<const int64_t*>(rel + 0x260) != 0) return 0u;
    if (*reinterpret_cast<const int64_t*>(rel + 0x268) != 0) return 0u;
    const uint8_t* const war = *reinterpret_cast<const uint8_t* const*>(rel + 0x2E8);
    if (war && war[0x49] == 0) return 0u;

    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint8_t* const* const countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);
    const int32_t owner_raw = *reinterpret_cast<const int32_t*>(rel + 0x50);
    const int32_t owner_idx = (owner_raw == 0) ? 0 : static_cast<int32_t>(tbl[owner_raw]);
    const uint8_t* const owner_ctry = countries[owner_idx];

    if (*reinterpret_cast<const int32_t*>(owner_ctry + 0xFC) == 0) return 0u;

    const uint8_t* const tgt_obj = *reinterpret_cast<const uint8_t* const*>(rel + 0x1F0);
    const uint8_t* const tgt_tag = *reinterpret_cast<const uint8_t* const*>(tgt_obj + 0x2D0);
    const int32_t tgt_raw = *reinterpret_cast<const int32_t*>(tgt_tag + 8);
    const int32_t tgt_idx = (tgt_raw == 0) ? 0 : static_cast<int32_t>(tbl[tgt_raw]);

    const int64_t* const ti_arr = *reinterpret_cast<const int64_t* const*>(owner_ctry + 0xF0);
    return (ti_arr[tgt_idx] > 0) ? 1u : 0u;
}

const int64_t* g_gauss_a_ptr   = nullptr;
const int64_t* g_gauss_b_ptr   = nullptr;
const int64_t* g_gauss_c_ptr   = nullptr;
const int32_t* g_score_day_ptr = nullptr;
const int64_t* g_score_mul_ptr = nullptr;

using FnGaussSeries = int64_t*(__fastcall*)(int64_t* out, int64_t arg);
using FnScoreEval   = int64_t*(__fastcall*)(const uint8_t* obj, int64_t* out, const uint8_t* ctx, int64_t bonus);
FnGaussSeries g_orig_gauss_series = nullptr;
FnScoreEval   g_orig_score_eval   = nullptr;
uint32_t g_gauss_score_hooked = 0;

__forceinline int64_t ComputeGaussSeriesExact(int64_t arg) noexcept {
    if (arg < 0) {
        const int64_t ga = *g_gauss_a_ptr;
        if (ga > 0) return ga;
    }
    const int64_t step_dec = *g_gauss_b_ptr;
    int64_t rate = *g_gauss_c_ptr;
    int64_t cap  = 1000000LL;
    if (step_dec != 0) {
        const uint64_t chk = static_cast<uint64_t>(rate) + 0x7FFFFFFFFFFFFFFEULL;
        const int64_t q = (chk > 0xFFFFFFFFFFFFFFFCULL)
            ? 0xFFFFFFFFLL
            : ((rate * 100000LL) / step_dec);
        if (q < cap) cap = q;
    }
    int64_t rem = (arg >= 0) ? arg : cap;
    if (rem <= 0 || rate <= 0) return 0;

    constexpr int64_t kSafeRate = (1LL << 43);
    if (rate < kSafeRate) {
        if (step_dec > 0) {
            const int64_t max_rem_steps  = rem / 100000LL;
            const int64_t max_rate_steps = (rate - 1) / step_dec + 1;
            const int64_t n = (max_rem_steps < max_rate_steps) ? max_rem_steps : max_rate_steps;
            if (n <= 100000LL) {
                int64_t sum = n * rate - ((n * (n - 1)) / 2) * step_dec;
                const int64_t rem_tail  = rem - n * 100000LL;
                const int64_t rate_tail = rate - n * step_dec;
                if (rem_tail > 0 && rate_tail > 0) {
                    sum += (rem_tail * rate_tail) / 100000LL;
                }
                return sum;
            }
        } else if (step_dec == 0) {
            const int64_t n = rem / 100000LL;
            const int64_t rem_tail = rem - n * 100000LL;
            return n * rate + (rem_tail * rate) / 100000LL;
        }
    }

    int64_t sum = 0;
    while (rem > 0 && rate > 0) {
        const int64_t chunk = (static_cast<uint64_t>(rem) < 100000ULL) ? rem : 100000LL;
        rem -= 100000LL;
        sum += (chunk * rate) / 100000LL;
        rate -= step_dec;
    }
    return sum;
}

int64_t* __fastcall DetourGaussSeries(int64_t* out, int64_t arg) noexcept {
    *out = ComputeGaussSeriesExact(arg);
    return out;
}

int64_t* __fastcall DetourScoreEval(
    const uint8_t* obj, int64_t* out, const uint8_t* ctx, int64_t bonus) noexcept {
    const int32_t cnt = *reinterpret_cast<const int32_t*>(obj + 0x6C);
    int64_t sum = 0;
    if (cnt > 0) {
        const uint8_t* p = *reinterpret_cast<const uint8_t* const*>(obj + 0x60);
        const uint8_t* const end = p + static_cast<int64_t>(cnt) * 8;
        const uint8_t* const* const arr108 = *reinterpret_cast<const uint8_t* const* const*>(ctx + 0x108);
        do {
            const uint8_t typ = p[4];
            if (typ == 1u) {
                const int32_t id = *reinterpret_cast<const int32_t*>(p);
                const uint8_t* const n80 = *reinterpret_cast<const uint8_t* const*>(arr108[id] + 0x80);
                const int64_t v = *reinterpret_cast<const int64_t*>(n80 + 0x138);
                constexpr int64_t kHalfSafe = (1LL << 45);
                sum += (v >= -kHalfSafe && v <= kHalfSafe) ? (v / 2) : ((v * 50000LL) / 100000LL);
            } else if (typ == 2u) {
                const int32_t id = *reinterpret_cast<const int32_t*>(p);
                const uint8_t* const n80 = *reinterpret_cast<const uint8_t* const*>(arr108[id] + 0x80);
                sum += *reinterpret_cast<const int64_t*>(n80 + 0x138);
            }
            p += 8;
        } while (p != end);
    }

    const int64_t g1 = ComputeGaussSeriesExact(sum);
    const int64_t g2 = ComputeGaussSeriesExact(-100000LL);

    const int64_t day_diff = static_cast<int64_t>(*g_score_day_ptr - *reinterpret_cast<const int32_t*>(obj + 0x94));
    const int64_t term = ((day_diff * (*g_score_mul_ptr)) * 100000LL) / 100000LL;
    const int64_t raw_score = g1 - term - g2 + bonus;
    const int64_t pos_score = (raw_score > 0) ? raw_score : 0;

    const int64_t c48 = *reinterpret_cast<const int64_t*>(obj + 0x48);
    const int64_t denom = *reinterpret_cast<const int64_t*>(obj + 0x38) +
                          *reinterpret_cast<const int64_t*>(obj + 0x20) + c48;
    int64_t factor = 100000LL;
    if (denom > 0) {
        const uint64_t chk = static_cast<uint64_t>(c48) + 0x7FFFFFFFFFFFFFFEULL;
        const int64_t q = (chk > 0xFFFFFFFFFFFFFFFCULL) ? 0xFFFFFFFFLL : ((c48 * 100000LL) / denom);
        const int64_t rem = 100000LL - q;
        if (rem < 0) factor = 0;
        else if (rem <= 100000LL) factor = rem;
    }

    *out = (pos_score * factor) / 100000LL;
    return out;
}

struct RobinHoodMap24 {
    uint64_t pad0;
    uint8_t* buckets;
    int32_t  size;
    int32_t  mask;
    uint8_t  max_psl;
    uint8_t  pad19[3];
    float    max_load;
};

using FnRH24TryEmplace = TryEmplaceResult*(__fastcall*)(
    RobinHoodMap24* map, TryEmplaceResult* out_res, uint32_t hash,
    const int32_t* key_ptr, const uint64_t* default_val);
FnRH24TryEmplace g_orig_rh24_try_emplace = nullptr;
uint32_t g_supply_help_hooked = 0;

__declspec(noinline) TryEmplaceResult* RH24MultiHopSlow(
    RobinHoodMap24* map, TryEmplaceResult* out_res, uint32_t hash,
    const int32_t* key_ptr, const uint64_t* default_val,
    uint8_t* b, uint8_t psl, int32_t next_sz) noexcept {
    const uint8_t cur_psl = b[4];
    const uint8_t max_psl = map->max_psl;
    uint8_t sim_psl = static_cast<uint8_t>(cur_psl + 1u);
    const uint8_t* probe = b + 0x18;
    bool fits = false;
    for (;;) {
        const uint8_t qpsl = probe[4];
        if (qpsl == 0) { fits = true; break; }
        if (qpsl < sim_psl) {
            sim_psl = static_cast<uint8_t>(qpsl + 1u);
        } else {
            ++sim_psl;
            if (sim_psl > max_psl) break;
        }
        probe += 0x18;
    }
    if (!fits) {
        return g_orig_rh24_try_emplace(map, out_res, hash, key_ptr, default_val);
    }

    uint32_t carry_h  = *reinterpret_cast<const uint32_t*>(b);
    uint8_t  carry_p  = static_cast<uint8_t>(cur_psl + 1u);
    __m128i  carry_kv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8));

    *reinterpret_cast<uint32_t*>(b + 0x00) = hash;
    b[4] = psl;
    *reinterpret_cast<int32_t*>(b + 0x08)  = *key_ptr;
    *reinterpret_cast<uint64_t*>(b + 0x10) = *default_val;

    uint8_t* dst = b + 0x18;
    for (;;) {
        const uint8_t dst_p = dst[4];
        if (dst_p == 0) {
            *reinterpret_cast<uint32_t*>(dst) = carry_h;
            dst[4] = carry_p;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), carry_kv);
            break;
        }
        if (dst_p < carry_p) {
            const uint32_t tmp_h  = *reinterpret_cast<const uint32_t*>(dst);
            const __m128i  tmp_kv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 8));
            *reinterpret_cast<uint32_t*>(dst) = carry_h;
            dst[4] = carry_p;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), carry_kv);
            carry_h  = tmp_h;
            carry_p  = static_cast<uint8_t>(dst_p + 1u);
            carry_kv = tmp_kv;
        } else {
            ++carry_p;
        }
        dst += 0x18;
    }
    map->size         = next_sz;
    out_res->bucket   = b;
    out_res->inserted = 1;
    return out_res;
}

TryEmplaceResult* __fastcall DetourRH24TryEmplace(
    RobinHoodMap24* map, TryEmplaceResult* out_res, uint32_t hash,
    const int32_t* key_ptr, const uint64_t* default_val) noexcept {
    const int32_t mask = map->mask;
    const int64_t idx  = static_cast<int64_t>(mask) & static_cast<int64_t>(static_cast<int32_t>(hash));
    uint8_t* b = map->buckets + idx * 0x18;
    const int32_t key = *key_ptr;

    uint8_t psl = 1;
    if (b[4] >= psl) {
        do {
            if (*reinterpret_cast<const int32_t*>(b + 8) == key) {
                out_res->bucket   = b;
                out_res->inserted = 0;
                return out_res;
            }
            b += 0x18;
            ++psl;
        } while (psl <= b[4]);
    }

    if (psl <= map->max_psl) {
        const int32_t next_sz = map->size + 1;
        if (static_cast<float>(next_sz) <= static_cast<float>(mask) * map->max_load) {
            const uint8_t cur_psl = b[4];
            if (cur_psl == 0) {
                *reinterpret_cast<uint32_t*>(b + 0x00) = hash;
                b[4] = psl;
                *reinterpret_cast<int32_t*>(b + 0x08)  = key;
                *reinterpret_cast<uint64_t*>(b + 0x10) = *default_val;
                map->size         = next_sz;
                out_res->bucket   = b;
                out_res->inserted = 1;
                return out_res;
            }
            if (b[0x1C] == 0) {
                *reinterpret_cast<uint32_t*>(b + 0x18) = *reinterpret_cast<const uint32_t*>(b);
                b[0x1C] = static_cast<uint8_t>(cur_psl + 1u);
                const __m128i old_kv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(b + 0x20), old_kv);

                *reinterpret_cast<uint32_t*>(b + 0x00) = hash;
                b[4] = psl;
                *reinterpret_cast<int32_t*>(b + 0x08)  = key;
                *reinterpret_cast<uint64_t*>(b + 0x10) = *default_val;
                map->size         = next_sz;
                out_res->bucket   = b;
                out_res->inserted = 1;
                return out_res;
            }
            return RH24MultiHopSlow(map, out_res, hash, key_ptr, default_val, b, psl, next_sz);
        }
    }

    return g_orig_rh24_try_emplace(map, out_res, hash, key_ptr, default_val);
}

struct PdxArray4 {
    int32_t* data;
    int32_t  cap;
    int32_t  size;
    void*    alloc;
};

using FnArr4PushBack = int32_t*(__fastcall*)(PdxArray4* arr, const int32_t* val);
FnArr4PushBack g_orig_arr4_push_back = nullptr;

int32_t* __fastcall DetourArr4PushBack(PdxArray4* arr, const int32_t* val) noexcept {
    const int32_t sz = arr->size;
    if (sz != arr->cap) {
        int32_t* const slot = arr->data + sz;
        *slot = *val;
        arr->size = sz + 1;
        return slot;
    }
    return g_orig_arr4_push_back(arr, val);
}

struct Tree48Node {
    Tree48Node* left;
    Tree48Node* parent;
    Tree48Node* right;
    uint8_t     color;
    uint8_t     isnil;
};
struct Tree48 {
    Tree48Node* head;
    uint64_t    size;
};

using FnHoi4OpDelete = void(__fastcall*)(void* ptr, size_t sz);
using FnTree48Clear  = void(__fastcall*)(Tree48* tree);
FnHoi4OpDelete g_hoi4_op_delete    = nullptr;
FnTree48Clear  g_orig_tree48_clear = nullptr;
uint32_t       g_wave6_hooked      = 0;

__forceinline void FastFreeSized(void* p, size_t sz) noexcept {
    if (mi_is_in_heap_region(p)) {
        mi_free(p);
    } else if (g_hoi4_op_delete) {
        g_hoi4_op_delete(p, sz);
    }
}

__declspec(noinline) void FreeTree48SubtreeSlow(Tree48Node* cur) noexcept {
    while (cur->isnil == 0) {
        Tree48Node* const right = cur->right;
        Tree48Node* const left  = cur->left;
        if (right->isnil == 0) FreeTree48SubtreeSlow(right);
        FastFreeSized(cur, 0x30u);
        cur = left;
    }
}

__declspec(noinline) void Tree48ClearNonEmptySlow(Tree48* tree, Tree48Node* head, Tree48Node* cur) noexcept {
    Tree48Node* stack[128];
    uint32_t top = 0;
    for (;;) {
        while (cur->isnil == 0) {
            Tree48Node* const left  = cur->left;
            Tree48Node* const right = cur->right;
            _mm_prefetch(reinterpret_cast<const char*>(left), _MM_HINT_T0);
            if (right->isnil == 0) {
                if (top < 128u) {
                    stack[top++] = right;
                } else {
                    FreeTree48SubtreeSlow(right);
                }
            }
            FastFreeSized(cur, 0x30u);
            cur = left;
        }
        if (top == 0) break;
        cur = stack[--top];
    }
    head->parent = head;
    head->left   = head;
    head->right  = head;
    tree->size   = 0;
}

bool g_e4_tree48_empty_fast = true;
alignas(64) std::atomic<uint64_t> g_e4_t48_empty_hits{0};

__forceinline void IncTree48EmptyFast() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n == 1u) {
        g_e4_t48_empty_hits.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 257u) {
        g_e4_t48_empty_hits.fetch_add(256u, std::memory_order_relaxed);
        t_cnt = 1u;
    }
}

void __fastcall DetourTree48Clear(Tree48* tree) noexcept {
    if (g_e4_tree48_empty_fast && tree->size == 0) {
        IncTree48EmptyFast();
        return;
    }
    Tree48Node* const head = tree->head;
    Tree48Node* const cur  = head->parent;
    if (cur->isnil == 0) {
        Tree48ClearNonEmptySlow(tree, head, cur);
        return;
    }
    head->parent = head;
    head->left   = head;
    head->right  = head;
    tree->size   = 0;
}

using FnSupplyMotorFactor = int64_t*(__fastcall*)(
    const uint8_t* arr, int64_t* out, uint32_t tag_raw, uint8_t default_mode);
FnSupplyMotorFactor g_orig_supply_motor_factor = nullptr;
const int64_t*      g_supply_motor_scale       = nullptr;

int64_t* __fastcall DetourSupplyMotorFactor(
    const uint8_t* arr, int64_t* out, uint32_t tag_raw, uint8_t default_mode) noexcept {
    uint32_t key = 0;
    if (tag_raw != 0) {
        const uint8_t* const gs = *g_gamestate_slot;
        const uint32_t* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
        key = tbl[static_cast<int32_t>(tag_raw)];
    }

    uint8_t mode = default_mode;
    const int32_t cnt = *reinterpret_cast<const int32_t*>(arr + 0x0C);
    if (cnt > 0) {
        const uint8_t* p = *reinterpret_cast<const uint8_t* const*>(arr);
        const uint8_t* const end = p + static_cast<int64_t>(cnt) * 8;
        const __m128i vkey = _mm_set1_epi32(static_cast<int32_t>(key));
        while (p + 32 <= end) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
            const int m0 = _mm_movemask_epi8(_mm_cmpeq_epi32(v0, vkey)) & 0x0F0F;
            const int m1 = _mm_movemask_epi8(_mm_cmpeq_epi32(v1, vkey)) & 0x0F0F;
            if (m0) {
                mode = p[(m0 & 0x000F) ? 4 : 12];
                goto found_mode;
            }
            if (m1) {
                mode = p[(m1 & 0x000F) ? 20 : 28];
                goto found_mode;
            }
            p += 32;
        }
        while (p < end) {
            if (*reinterpret_cast<const uint32_t*>(p) == key) {
                mode = p[4];
                break;
            }
            p += 8;
        }
    }
found_mode:
    if (mode == 0u) {
        *out = 0;
        return out;
    }
    if (mode == 1u) {
        *out = (50000LL * (*g_supply_motor_scale)) / 100000LL;
        return out;
    }
    if (mode == 2u) {
        *out = (100000LL * (*g_supply_motor_scale)) / 100000LL;
        return out;
    }
    return g_orig_supply_motor_factor(arr, out, tag_raw, default_mode);
}

using FnSoundFadeUpdate  = void(__fastcall*)(uint8_t* self, uint8_t flag);
using FnSoundSetFlag     = void(__fastcall*)(uint8_t* p, uint8_t flag);
using FnSoundGetTimeInn  = double(__fastcall*)(void* p70, double* out_dur);
using FnSoundDestroy     = void(__fastcall*)(uint8_t* p);

FnSoundFadeUpdate g_orig_sound_fade_upd = nullptr;
FnSoundSetFlag    g_sound_set_flag      = nullptr;
FnSoundGetTimeInn g_sound_get_inner     = nullptr;
FnSoundDestroy    g_sound_destroy       = nullptr;

__declspec(noinline) void SoundFadeUpdateSlow(uint8_t* self, uint8_t* p, uint8_t flag) noexcept {
    if (p[0xE8] != flag) {
        if (*reinterpret_cast<const int32_t*>(p + 0x8C) <= 0) {
            p[0xE8] = flag;
        } else {
            g_sound_set_flag(p, flag);
            p = *reinterpret_cast<uint8_t**>(self + 0x10);
        }
    }
    if (!flag || self[8] == 0) return;
    double dur = 0.0;
    double cur = 0.0;
    uint8_t* const r8  = *reinterpret_cast<uint8_t**>(p + 0x50);
    uint8_t* const rax = *reinterpret_cast<uint8_t**>(r8 + 0x58);
    if (*reinterpret_cast<const int32_t*>(rax + 8) == 0x180 &&
        *reinterpret_cast<void* const*>(p + 0x48) != nullptr) {
        void* const p70 = *reinterpret_cast<void* const*>(r8 + 0x70);
        if (p70 != nullptr) {
            cur = g_sound_get_inner(p70, &dur);
        }
    }
    if (cur >= dur) {
        g_sound_destroy(p);
        *reinterpret_cast<void**>(self + 0x10) = nullptr;
    }
}

void __fastcall DetourSoundFadeUpdate(uint8_t* self, uint8_t flag) noexcept {
    uint8_t* const p = *reinterpret_cast<uint8_t**>(self + 0x10);
    if (!p) return;
    if (p[0xE8] == flag) {
        if (!flag || self[8] == 0) return;
    } else if (*reinterpret_cast<const int32_t*>(p + 0x8C) <= 0) {
        p[0xE8] = flag;
        if (!flag || self[8] == 0) return;
    }
    SoundFadeUpdateSlow(self, p, flag);
}

using FnUnitNeedSupplyScan = void*(__fastcall*)(const uint8_t* container);
FnUnitNeedSupplyScan g_orig_unit_supply_scan = nullptr;
bool g_unit_supply_scan_hooked = false;

__declspec(noinline) bool IsModIdAllowedSlow(uint32_t id) noexcept {
    const uint8_t* const db = g_mod_def_db_slot ? *g_mod_def_db_slot : nullptr;
    if (!db) return true;
    const FnGetDlcMask fn = g_dlc_mask_fn_slot ? *g_dlc_mask_fn_slot : nullptr;
    const uint32_t cur_dlc = fn ? fn() : 0u;
    EnsureModFlagsSynced(db, cur_dlc);

    const uint8_t* const def = db + static_cast<int64_t>(id) * 0x78;
    const uint32_t req_dlc = *reinterpret_cast<const uint32_t*>(def + 0x68);
    const bool allowed = (req_dlc == 0u) || ((cur_dlc & req_dlc) != 0u);
    const uint32_t raw_flags = *reinterpret_cast<const uint32_t*>(def + 0x60);
    const bool clamp = ((raw_flags >> 4) & 1u) != 0;
    if (id < kMaxCachedModIds) {
        const uint8_t fl = static_cast<uint8_t>(0x80u | (allowed ? 0x01u : 0x00u) | (clamp ? 0x02u : 0x00u));
        std::atomic_ref<uint8_t>(g_mod_flags[id]).store(fl, std::memory_order_relaxed);
    }
    return allowed;
}

void* __fastcall DetourUnitNeedSupplyScan(const uint8_t* container) noexcept {
    const uint8_t* const* outer     = *reinterpret_cast<const uint8_t* const* const*>(container + 0x18);
    const int32_t         outer_cnt = *reinterpret_cast<const int32_t*>(container + 0x24);
    const uint8_t* const* outer_end = outer + static_cast<int64_t>(outer_cnt);

    for (; outer != outer_end; ++outer) {
        const uint8_t* const grp       = *outer;
        const uint8_t* const* inner     = *reinterpret_cast<const uint8_t* const* const*>(grp + 0x1E0);
        const int32_t         inner_cnt = *reinterpret_cast<const int32_t*>(grp + 0x1EC);
        const uint8_t* const* inner_end = inner + static_cast<int64_t>(inner_cnt);

        for (; inner != inner_end; ++inner) {
            if (inner + 2 < inner_end) {
                _mm_prefetch(reinterpret_cast<const char*>(inner[2]), _MM_HINT_T0);
            }
            const uint8_t* const unit = *inner;
            const uint8_t* const obj  = *reinterpret_cast<const uint8_t* const*>(unit + 0x1E0);
            if (*reinterpret_cast<const uint64_t*>(obj + 0x338) == 0) continue;

            const uint8_t* const mod = obj + 0x130;
            if (*reinterpret_cast<const int32_t*>(mod + 0x78) > 0)  return const_cast<uint8_t*>(unit);
            if (*reinterpret_cast<const int32_t*>(mod + 0x24) != 0) return const_cast<uint8_t*>(unit);
            const int32_t mcnt = *reinterpret_cast<const int32_t*>(mod + 0x0C);
            if (mcnt > 0) {
                const ModEntry* m = *reinterpret_cast<const ModEntry* const*>(mod);
                const ModEntry* const mend = m + static_cast<int64_t>(mcnt);
                for (; m != mend; ++m) {
                    const uint32_t id = m->id;
                    if (id < kMaxCachedModIds) {
                        const uint8_t fl = std::atomic_ref<uint8_t>(g_mod_flags[id]).load(std::memory_order_relaxed);
                        if (fl & 0x80u) {
                            if (fl & 0x01u) return const_cast<uint8_t*>(unit);
                            continue;
                        }
                    }
                    if (IsModIdAllowedSlow(id)) return const_cast<uint8_t*>(unit);
                }
            }
        }
    }
    return nullptr;
}

using FnVarMapClear = void(__fastcall*)(uint8_t* map);
FnVarMapClear g_orig_varmap_clear = nullptr;

__declspec(noinline) void FreeVarMapStringHeapSlow(uint8_t* slot, uint64_t cap) noexcept {
    uint8_t* ptr = *reinterpret_cast<uint8_t**>(slot + 8);
    uint64_t bytes = cap + 1u;
    if (bytes >= 0x1000u) {
        ptr = *reinterpret_cast<uint8_t**>(ptr - 8);
        bytes += 0x27u;
    }
    FastFreeSized(ptr, bytes);
}

void __fastcall DetourVarMapClear(uint8_t* map) noexcept {
    int32_t rem = *reinterpret_cast<int32_t*>(map + 0x20);
    uint8_t* const base   = *reinterpret_cast<uint8_t**>(map + 0x18);
    const int32_t  mask   = *reinterpret_cast<const int32_t*>(map + 0x24);
    const uint8_t  maxpsl = map[0x28];
    if (rem <= 0) {
        if (t_temp_vm_dirty.map_vmap == map) {
            t_temp_vm_dirty.count      = 0u;
            t_temp_vm_dirty.overflowed = false;
            t_temp_vm_dirty.buckets    = base;
            t_temp_vm_dirty.mask       = mask;
            t_temp_vm_dirty.max_psl    = maxpsl;
        }
        return;
    }
    *reinterpret_cast<int32_t*>(map + 0x20) = 0;
    if (!base) return;

    if (t_temp_vm_dirty.map_vmap == map) {
        const bool can_fast = (!t_temp_vm_dirty.overflowed &&
                               t_temp_vm_dirty.buckets == base &&
                               t_temp_vm_dirty.mask == mask &&
                               t_temp_vm_dirty.max_psl == maxpsl &&
                               mask >= 0);
        const uint32_t n_dirty     = t_temp_vm_dirty.count;
        const uint32_t total_slots = (mask >= 0)
            ? (static_cast<uint32_t>(mask) + 1u + static_cast<uint32_t>(maxpsl))
            : 0u;
        t_temp_vm_dirty.count      = 0u;
        t_temp_vm_dirty.overflowed = false;
        t_temp_vm_dirty.buckets    = base;
        t_temp_vm_dirty.mask       = mask;
        t_temp_vm_dirty.max_psl    = maxpsl;
        if (can_fast && n_dirty > 0u) {
            for (uint32_t i = 0u; i < n_dirty && rem > 0; ++i) {
                const uint32_t slot_idx = t_temp_vm_dirty.slots[i];
                if (slot_idx >= total_slots) continue;
                uint8_t* s = base + static_cast<size_t>(slot_idx) * 0x30u;
                while (s[4] != 0u && s[4] != 0xFFu) {
                    const uint64_t cap = *reinterpret_cast<const uint64_t*>(s + 0x20);
                    if (cap > 15u) {
                        FreeVarMapStringHeapSlow(s, cap);
                    }
                    *reinterpret_cast<uint64_t*>(s + 0x18) = 0;
                    *reinterpret_cast<uint64_t*>(s + 0x20) = 15u;
                    s[8] = 0;
                    s[4] = 0;
                    if (--rem == 0) return;
                    s += 0x30;
                }
            }
            if (rem == 0) return;
        }
    }

    uint8_t* slot = base;
    for (;;) {
        if (slot[4] != 0u && slot[4] != 0xFFu) {
            const uint64_t cap = *reinterpret_cast<const uint64_t*>(slot + 0x20);
            if (cap > 15u) {
                FreeVarMapStringHeapSlow(slot, cap);
            }
            *reinterpret_cast<uint64_t*>(slot + 0x18) = 0;
            *reinterpret_cast<uint64_t*>(slot + 0x20) = 15u;
            slot[8] = 0;
            slot[4] = 0;
            if (--rem == 0) break;
        }
        slot += 0x30;
    }
}

alignas(64) thread_local algo::TlsTwoWayMemo<2048u, int64_t, int64_t> t_sqrt_memo{};

using FnFixedSqrt = int64_t*(__fastcall*)(const int64_t* in, int64_t* out);
FnFixedSqrt g_orig_fixed_sqrt = nullptr;
uint32_t    g_wave7_hooked    = 0;

__declspec(noinline) int64_t FixedSqrtComputeExactSlow(int64_t v) noexcept {
    int64_t r8 = (v < 0x7FFFFFFFFFFFFFFFLL)
        ? (static_cast<int64_t>(static_cast<uint64_t>(v) * 100000ULL) / 200000LL)
        : 0xFFFFFFFFLL;
    const int64_t r9 = static_cast<int64_t>(static_cast<uint64_t>(v) * 1000ULL) / 100000LL;
    for (;;) {
        const int64_t sq    = static_cast<int64_t>(static_cast<uint64_t>(r8) * static_cast<uint64_t>(r8));
        const int64_t err   = (sq / 100000LL) - v;
        const int64_t denom = r8 + r8;
        int64_t step;
        if (denom != 0 && (static_cast<uint64_t>(err) + 0x7FFFFFFFFFFFFFFEULL) <= 0xFFFFFFFFFFFFFFFCULL) {
            step = static_cast<int64_t>(static_cast<uint64_t>(err) * 100000ULL) / denom;
        } else {
            step = 0xFFFFFFFFLL;
        }
        r8 -= step;
        if ((err <= r9 && err >= -r9) || step == 0) break;
    }
    return r8;
}

__forceinline int64_t FixedSqrtMemoLookup(int64_t v) noexcept {
    if (v <= 1) return 0;
    return t_sqrt_memo.GetOrCompute(v, &FixedSqrtComputeExactSlow);
}

int64_t* __fastcall DetourFixedSqrt(const int64_t* in, int64_t* out) noexcept {
    *out = FixedSqrtMemoLookup(*in);
    return out;
}

using FnSupplyMemoLookup = int64_t*(__fastcall*)(
    const uint8_t* supply_sys, int64_t* out, int32_t prov_id, void* a4, RobinHoodMap24* memo_map);
using FnProvGetDist   = int64_t*(__fastcall*)(const void* prov_obj, int64_t* out, int32_t dst_prov_id);
using FnGetProvByIdV0 = const uint8_t*(__fastcall*)(const void* gs8, int32_t prov_id);
FnProvGetDist  g_fn_prov_get_dist     = nullptr;
const int64_t* g_supply_dist_mul_slot = nullptr;

__forceinline int64_t FixedDiv100kExact(int64_t x) noexcept {
    return algo::FixedDiv100kExact(x);
}

FnSupplyMemoLookup g_orig_supply_memo = nullptr;

int64_t* __fastcall DetourSupplyMemoLookup(
    const uint8_t* supply_sys, int64_t* out, int32_t prov_id, void* a4, RobinHoodMap24* memo_map) noexcept {
    constexpr int64_t kSentinel = -100000LL;
    constexpr int64_t kMaxDist  = 0x53E2D620FB40LL;

    int64_t* val_slot = nullptr;
    if (supply_sys && a4 && g_fn_prov_get_dist && g_supply_dist_mul_slot && g_gamestate_slot &&
        prov_id >= 0 &&
        hoi4_accel::TryTlsSupplyMemoLookup(memo_map, static_cast<uint32_t>(prov_id), &val_slot)) {
        const int64_t cur_v = *val_slot;
        if (cur_v != kSentinel) {
            *out = cur_v;
            return out;
        }
    } else {
        uint32_t h = static_cast<uint32_t>(prov_id);
        h = (h ^ (h >> 16)) * 0x45D9F3Bu;
        h = (h ^ (h >> 16)) * 0x45D9F3Bu;
        h = h ^ (h >> 16);

        const int64_t idx = static_cast<int64_t>(memo_map->mask) & static_cast<int64_t>(static_cast<int32_t>(h));
        uint8_t* b = memo_map->buckets + idx * 0x18;
        uint8_t* entry = nullptr;
        uint8_t psl = 1;
        if (b[4] >= psl) {
            do {
                if (*reinterpret_cast<const int32_t*>(b + 8) == prov_id) {
                    const int64_t val = *reinterpret_cast<const int64_t*>(b + 16);
                    if (val != kSentinel) {
                        *out = val;
                        return out;
                    }
                    entry = b;
                    break;
                }
                b += 0x18;
                ++psl;
            } while (psl <= b[4]);
        }

        if (!supply_sys || !a4 || !g_fn_prov_get_dist || !g_supply_dist_mul_slot || !g_gamestate_slot ||
            !g_orig_rh24_try_emplace) {
            return g_orig_supply_memo(supply_sys, out, prov_id, a4, memo_map);
        }

        if (!entry) {
            TryEmplaceResult tr{};
            const uint64_t init_v = static_cast<uint64_t>(kSentinel);
            DetourRH24TryEmplace(memo_map, &tr, h, &prov_id, &init_v);
            entry = tr.bucket;
            const int64_t v = *reinterpret_cast<const int64_t*>(entry + 16);
            if (v != kSentinel) {
                *out = v;
                return out;
            }
        }
        val_slot = reinterpret_cast<int64_t*>(entry + 16);
    }

    int64_t best = kMaxDist;
    *val_slot = kMaxDist;

    const int32_t* const lut = *reinterpret_cast<const int32_t* const*>(supply_sys + 0x40);
    const int32_t sidx = lut[prov_id];
    if (sidx < 0) {
        *out = kMaxDist;
        return out;
    }
    const uint8_t* const prov_data = *reinterpret_cast<const uint8_t* const*>(supply_sys + 0x58) +
                                     static_cast<int64_t>(sidx) * 0xD8LL;
    if (!prov_data) {
        *out = kMaxDist;
        return out;
    }

    const int32_t cnt = *reinterpret_cast<const int32_t*>(prov_data + 0x3C);
    if (cnt > 0) {
        const uint8_t* const gs = *g_gamestate_slot;
        const uint32_t raw_tag = *reinterpret_cast<const uint32_t*>(a4);
        const uint32_t tag_idx = (raw_tag == 0u)
            ? 0u
            : (*reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx))[raw_tag];
        const uint8_t* const nodes_base = *reinterpret_cast<const uint8_t* const*>(supply_sys + 0xB8);
        const uint8_t* cur = *reinterpret_cast<const uint8_t* const*>(prov_data + 0x30);
        const uint8_t* const end = cur + static_cast<int64_t>(cnt) * 0x10LL;
        const int64_t mul_coeff = *g_supply_dist_mul_slot;
        const uint8_t* prov_obj = nullptr;

        for (; cur != end; cur += 0x10) {
            if (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(cur + 2)) != tag_idx) continue;
            const uint32_t node_idx = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(cur));
            const uint8_t* const node = nodes_base + static_cast<int64_t>(node_idx) * 0xE8LL;
            const int64_t node_dist = *reinterpret_cast<const int64_t*>(node + 0x98);
            if (node_dist == kSentinel) continue;
            if (!prov_obj) {
                const uint8_t* const gs8 = gs + 8;
                const auto vfn0 = (*reinterpret_cast<const FnGetProvByIdV0* const*>(gs8))[0];
                prov_obj = vfn0(gs8, prov_id);
            }
            int64_t dist_tmp = 0;
            g_fn_prov_get_dist(prov_obj, &dist_tmp, *reinterpret_cast<const int32_t*>(node + 4));
            const int64_t total = node_dist + FixedDiv100kExact(dist_tmp * mul_coeff);
            if (total < best) {
                best = total;
            }
        }
        *val_slot = best;
    }

    *out = best;
    return out;
}

using FnArr4Resize = void(__fastcall*)(PdxArray4* arr, int32_t new_size, const int32_t* fill_val);
FnArr4Resize g_orig_arr4_resize = nullptr;

void __fastcall DetourArr4Resize(PdxArray4* arr, int32_t new_size, const int32_t* fill_val) noexcept {
    const int32_t old_sz = arr->size;
    if (new_size <= old_sz) {
        arr->size = new_size;
        return;
    }
    if (new_size <= arr->cap) {
        int32_t* dst = arr->data + static_cast<int64_t>(old_sz);
        int32_t rem = new_size - old_sz;
        const int32_t val = *fill_val;
        const __m128i v4 = _mm_set1_epi32(val);
        while (rem >= 16) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), v4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4), v4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), v4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 12), v4);
            dst += 16;
            rem -= 16;
        }
        while (rem >= 4) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), v4);
            dst += 4;
            rem -= 4;
        }
        while (rem > 0) {
            *dst++ = val;
            --rem;
        }
        arr->size = new_size;
        return;
    }
    g_orig_arr4_resize(arr, new_size, fill_val);
}

using FnMissingRefLookup = int64_t*(__fastcall*)(
    const uint8_t* obj, int64_t* out, int32_t id1, int32_t id2);
FnMissingRefLookup g_orig_missing_ref_lookup = nullptr;

__forceinline int64_t LookupArr7A0ZeroAlloc(const uint8_t* obj, int32_t id1, int32_t id2) noexcept {
    const int32_t cnt = *reinterpret_cast<const int32_t*>(obj + 0x7AC);
    if (cnt <= 0) return 0;
    const uint8_t* e = *reinterpret_cast<const uint8_t* const*>(obj + 0x7A0);
    const uint8_t* const end = e + static_cast<int64_t>(cnt) * 0x20;
    for (; e != end; e += 0x20) {
        if (*reinterpret_cast<const int32_t*>(e) != id1) continue;
        const int32_t sub_cnt = *reinterpret_cast<const int32_t*>(e + 0x14);
        if (sub_cnt <= 0) continue;
        const uint8_t* s = *reinterpret_cast<const uint8_t* const*>(e + 8);
        const uint8_t* const send = s + static_cast<int64_t>(sub_cnt) * 0x10;
        for (; s != send; s += 0x10) {
            if (*reinterpret_cast<const int32_t*>(s) == id2) {
                return *reinterpret_cast<const int64_t*>(s + 8);
            }
        }
    }
    return 0;
}

int64_t* __fastcall DetourMissingRefLookup(
    const uint8_t* obj, int64_t* out, int32_t id1, int32_t id2) noexcept {
    *out = LookupArr7A0ZeroAlloc(obj, id1, id2);
    return out;
}

using FnResourceCalc = void(__fastcall*)(
    const uint8_t* self, const uint32_t* tag, uint8_t* out_res_arr);
FnResourceCalc g_orig_resource_calc = nullptr;

void __fastcall DetourResourceCalc(
    const uint8_t* self, const uint32_t* tag, uint8_t* out_res_arr) noexcept {
    const int32_t outer_cnt = *reinterpret_cast<const int32_t*>(self + 0x44);
    if (outer_cnt <= 0) return;

    const uint8_t* const gs  = *g_gamestate_slot;
    const uint32_t* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const int32_t raw_t = static_cast<int32_t>(*tag);
    const int32_t cidx  = (raw_t == 0) ? 0 : static_cast<int32_t>(tbl[raw_t]);
    const uint8_t* const* const countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);
    const uint8_t* const r8_obj = *reinterpret_cast<const uint8_t* const*>(countries[cidx] + 0x11F8);

    const uint8_t* const* const items = *reinterpret_cast<const uint8_t* const* const*>(self + 0x38);
    uint8_t* const out_base = *reinterpret_cast<uint8_t* const*>(out_res_arr + 8);
    const int32_t a7_cnt = *reinterpret_cast<const int32_t*>(r8_obj + 0x7AC);
    const uint8_t* const a7_base = (a7_cnt > 0) ? *reinterpret_cast<const uint8_t* const*>(r8_obj + 0x7A0) : nullptr;
    const uint8_t* const a7_end  = a7_base + static_cast<int64_t>(a7_cnt) * 0x20;

    for (int32_t i = 0; i < outer_cnt; ++i) {
        const uint8_t* const r13 = items[i];
        const int64_t mult = static_cast<int64_t>(*reinterpret_cast<const int16_t*>(r13 + 0x42));
        if (mult <= 0) continue;

        const uint8_t* const sub_rsi = *reinterpret_cast<const uint8_t* const*>(r13 + 0x1E0);
        const int32_t rcnt = *reinterpret_cast<const int32_t*>(sub_rsi + 0x204);
        if (rcnt <= 0) continue;

        const int32_t id8 = *reinterpret_cast<const int32_t*>(r13 + 8);
        bool has_override = false;
        if (a7_base) {
            for (const uint8_t* e = a7_base; e != a7_end; e += 0x20) {
                if (*reinterpret_cast<const int32_t*>(e) == id8) {
                    has_override = (*reinterpret_cast<const int32_t*>(e + 0x14) != 0);
                    break;
                }
            }
        }

        const uint8_t* const res_arr = *reinterpret_cast<const uint8_t* const*>(sub_rsi + 0x1F8);
        if (!has_override) {
            for (int32_t k = 0; k < rcnt; ++k) {
                const uint8_t* const p = res_arr + static_cast<int64_t>(k) * 0x10;
                const int64_t rid = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(p));
                const int64_t val = *reinterpret_cast<const int64_t*>(p + 8);
                *reinterpret_cast<int64_t*>(out_base + (rid << 4)) += mult * val;
            }
        } else {
            for (int32_t k = 0; k < rcnt; ++k) {
                const uint8_t* const p = res_arr + static_cast<int64_t>(k) * 0x10;
                const int32_t rid = *reinterpret_cast<const int32_t*>(p);
                const int64_t base_v = *reinterpret_cast<const int64_t*>(p + 8);
                const int64_t tot = LookupArr7A0ZeroAlloc(r8_obj, id8, rid) + base_v;
                if (tot > 0) {
                    const int64_t prod = mult * tot;
                    constexpr int64_t kSafeId = (1LL << 45);
                    const int64_t add = (prod <= kSafeId)
                        ? prod
                        : (static_cast<int64_t>(static_cast<uint64_t>(prod) * 100000ULL) / 100000LL);
                    *reinterpret_cast<int64_t*>(out_base + (static_cast<int64_t>(rid) << 4)) += add;
                }
            }
        }
    }
}

struct Heap8Array {
    uint64_t* data;
    int32_t   cap;
    int32_t   size;
};

using FnHeap8SiftDown = void(__fastcall*)(Heap8Array* heap, int32_t idx);
FnHeap8SiftDown g_orig_heap8_sift = nullptr;

void __fastcall DetourHeap8SiftDown(Heap8Array* heap, int32_t idx) noexcept {
    const int32_t n = heap->size;
    int32_t left = idx * 2 + 1;
    if (left >= n) return;

    uint64_t* const a = heap->data;
    const uint64_t item = a[idx];
    const uint32_t item_key = static_cast<uint32_t>(item);
    int32_t hole = idx;

    while (left + 1 < n) {
        const uint64_t lv = a[left];
        const uint64_t rv = a[left + 1];
        const uint32_t lk = static_cast<uint32_t>(lv);
        const uint32_t rk = static_cast<uint32_t>(rv);
        if (item_key < lk && item_key < rk) {
            a[hole] = item;
            return;
        }
        const bool pick_left = (lk < rk);
        a[hole] = pick_left ? lv : rv;
        hole = pick_left ? left : (left + 1);
        left = hole * 2 + 1;
    }
    if (left < n) {
        const uint64_t lv = a[left];
        if (item_key >= static_cast<uint32_t>(lv)) {
            a[hole] = lv;
            hole = left;
        }
    }
    a[hole] = item;
}

using FnStateCtrlMatch = uint8_t(__fastcall*)(const uint8_t* obj, const uint8_t* state);
using FnTagIsSame      = uint8_t(__fastcall*)(const uint32_t* tag_a, int32_t raw_b);
FnStateCtrlMatch g_orig_state_ctrl_match = nullptr;
FnTagIsSame      g_orig_tag_is_same      = nullptr;

uint8_t __fastcall DetourStateCtrlMatch(const uint8_t* obj, const uint8_t* state) noexcept {
    const int32_t target = *reinterpret_cast<const int32_t*>(state + 0xD8);
    int64_t n = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(obj + 0x3EC));
    const uint8_t* cur = *reinterpret_cast<const uint8_t* const*>(obj + 0x3E0);
    const uint8_t* const end = cur + n * 8;

    while (n > 0) {
        const int64_t half = n >> 1;
        const int64_t step = half + (n & 1);
        const bool lt = (*reinterpret_cast<const int32_t*>(cur + half * 8) < target);
        cur += lt ? (step * 8) : 0;
        n = half;
    }

    const int32_t a = (cur != end && target >= *reinterpret_cast<const int32_t*>(cur))
        ? *reinterpret_cast<const int32_t*>(cur + 4)
        : *reinterpret_cast<const int32_t*>(obj + 0x18);
    const int32_t b = *reinterpret_cast<const int32_t*>(obj + 0x18);
    if (a == b) return 1u;
    if (a == 0 || b == 0) return 0u;
    const uint8_t* const gs = *g_gamestate_slot;
    if (!gs) return 0u;
    const uint32_t* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    return (tbl[a] == tbl[b]) ? 1u : 0u;
}

uint8_t __fastcall DetourTagIsSame(const uint32_t* tag_a, int32_t raw_b) noexcept {
    const uint8_t* const gs = *g_gamestate_slot;
    if (!gs) return 0u;
    const uint32_t* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    return (tbl[static_cast<int32_t>(*tag_a)] == tbl[raw_b]) ? 1u : 0u;
}

using FnSupplyDijkstra  = void(__fastcall*)(
    uint8_t* r14_out, const uint8_t* r8_graph, const uint8_t* r12_sys,
    const uint8_t* r9_start, int32_t num_provs);
using FnDijkCalcHubCost = int64_t*(__fastcall*)(
    const uint8_t* r12_sys, int64_t* out, uint64_t pair_u32_u32);
using FnRH12TryEmplace  = TryEmplaceResult*(__fastcall*)(
    uint8_t* map, TryEmplaceResult* out_res, uint32_t hash,
    const int32_t* key_ptr, const int32_t* val_ptr);

FnSupplyDijkstra      g_orig_dijkstra1        = nullptr;
FnSupplyDijkstra      g_orig_dijkstra2        = nullptr;
const uint8_t* const* g_dijk_sea_dist_ptr     = nullptr;
const int64_t*        g_dijk_hub_cost_a       = nullptr;
const int64_t*        g_dijk_hub_cost_b       = nullptr;
const int64_t*        g_dijk_naval_mul        = nullptr;
const int64_t*        g_dijk_naval_add        = nullptr;
const int64_t*        g_dijk_naval_min        = nullptr;
FnDijkCalcHubCost     g_dijk_calc_hub_cost    = nullptr;
FnRH12TryEmplace      g_dijk_rh12_emplace     = nullptr;
FnRH24TryEmplace      g_dijk_rh24_fn          = nullptr;
FnArr4PushBack        g_dijk_arr4_push_fn     = nullptr;

struct alignas(16) HeapItem16 {
    uint64_t hi;
    uint64_t lo;
};
static_assert(sizeof(HeapItem16) == 16, "HeapItem16 must be 16 bytes (4 children = 64B cache line)");

struct NavalEntry {
    int64_t  dst_cap;
    int64_t  nhub_48;
    int32_t  dst_row;
    uint16_t v;
    int16_t  dz_raw;
    int16_t  dst_sea;
    uint16_t reg;
};
static_assert(sizeof(NavalEntry) == 32, "NavalEntry must be 32 bytes (2 entries per 64B cache line)");

constexpr int64_t  kDijkVal0Bias = 1LL << 60;
constexpr uint64_t kDijkVal0Max  = (1ULL << 61) - 1ULL;
constexpr int64_t  kDijkVal8Bias = 1LL << 38;
constexpr uint64_t kDijkVal8Max  = (1ULL << 40) - 1ULL;

__forceinline uint64_t PackHeapKeyLo(int64_t val8, uint8_t b1c, uint16_t node_id) noexcept {
    uint64_t u8 = static_cast<uint64_t>(val8 + kDijkVal8Bias);
    if (u8 > kDijkVal8Max) {
        u8 = (val8 < 0) ? 0ULL : kDijkVal8Max;
    }
    return (u8 << 24) | (static_cast<uint64_t>(b1c) << 16) | static_cast<uint64_t>(node_id);
}

template <bool IsMode2>
__forceinline HeapItem16 PackHeapKey(
    int64_t val0, int64_t val8, uint8_t b1c, uint8_t b1d, uint8_t b1e, uint16_t node_id) noexcept {
    uint64_t u0 = static_cast<uint64_t>(val0 + kDijkVal0Bias);
    if (u0 > kDijkVal0Max) {
        u0 = (val0 < 0) ? 0ULL : kDijkVal0Max;
    }
    const uint64_t u0_inv = kDijkVal0Max - u0;
    const uint64_t e0     = static_cast<uint64_t>(b1e & 1u);
    const uint64_t d7     = static_cast<uint64_t>(b1d >> 7);
    const uint64_t d5_inv = static_cast<uint64_t>(((b1d >> 5) & 1u) ^ 1u);

    uint64_t hi;
    if constexpr (IsMode2) {
        hi = (e0 << 63) | (d7 << 62) | (u0_inv << 1) | d5_inv;
    } else {
        hi = (e0 << 63) | (u0_inv << 2) | (d7 << 1) | d5_inv;
    }

    return HeapItem16{hi, PackHeapKeyLo(val8, b1c, node_id)};
}

__forceinline bool Better16(const HeapItem16& a, const HeapItem16& b) noexcept {
    return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
}

struct HubSlot8 {
    uint32_t stamp;
    int32_t  slot;
};
static_assert(sizeof(HubSlot8) == 8);

struct SupplyDijkstraScratch {
    uint16_t*   stamp     = nullptr;
    SupplyNode* best      = nullptr;
    HeapItem16* best_key  = nullptr;
    uint16_t*   heap_pos  = nullptr;
    HeapItem16* heap      = nullptr;
    HubSlot8*   hub_tbl   = nullptr;
    int32_t     prov_cap  = 0;
    uint16_t    gen       = 0u;
    uint32_t    hub_gen   = 0u;

    NavalEntry* nav_tmp   = nullptr;
    NavalEntry* nav_csr   = nullptr;
    int32_t     nav_cap   = 0;

    uint32_t*   reg_stamp  = nullptr;
    uint32_t*   reg_count  = nullptr;
    uint32_t*   reg_begin  = nullptr;
    uint32_t*   reg_end    = nullptr;
    uint16_t*   used_regs  = nullptr;
    int32_t     reg_cap    = 0;
    uint32_t    reg_gen    = 0;

    ~SupplyDijkstraScratch() noexcept {
        std::free(stamp);
        std::free(best);
        std::free(best_key);
        std::free(heap_pos);
        std::free(heap);
        std::free(hub_tbl);
        std::free(nav_tmp);
        std::free(nav_csr);
        std::free(reg_stamp);
        std::free(reg_count);
        std::free(reg_begin);
        std::free(reg_end);
        std::free(used_regs);
    }

    __declspec(noinline) bool GrowProvs(int32_t need) noexcept {
        int32_t cap = (prov_cap > 0) ? prov_cap : 16384;
        while (cap < need) cap *= 2;
        auto* ns  = static_cast<uint16_t*>(std::calloc(static_cast<size_t>(cap), sizeof(uint16_t)));
        auto* nb  = static_cast<SupplyNode*>(std::malloc(static_cast<size_t>(cap) * sizeof(SupplyNode)));
        auto* nbk = static_cast<HeapItem16*>(std::malloc(static_cast<size_t>(cap) * sizeof(HeapItem16)));
        auto* nhp = static_cast<uint16_t*>(std::malloc(static_cast<size_t>(cap) * sizeof(uint16_t)));
        auto* nh  = static_cast<HeapItem16*>(std::malloc(static_cast<size_t>(cap) * sizeof(HeapItem16)));
        auto* nht = static_cast<HubSlot8*>(std::calloc(static_cast<size_t>(cap), sizeof(HubSlot8)));
        if (!ns || !nb || !nbk || !nhp || !nh || !nht) {
            std::free(ns); std::free(nb); std::free(nbk); std::free(nhp);
            std::free(nh); std::free(nht);
            return false;
        }
        std::free(stamp); std::free(best); std::free(best_key); std::free(heap_pos);
        std::free(heap); std::free(hub_tbl);
        stamp     = ns;
        best      = nb;
        best_key  = nbk;
        heap_pos  = nhp;
        heap      = nh;
        hub_tbl   = nht;
        prov_cap  = cap;
        gen       = 0u;
        hub_gen   = 0u;
        return true;
    }

    __declspec(noinline) bool EnsureNaval(int32_t need) noexcept {
        if (need <= nav_cap) return true;
        int32_t cap = (nav_cap > 0) ? nav_cap : 512;
        while (cap < need) cap *= 2;
        auto* nt = static_cast<NavalEntry*>(std::malloc(static_cast<size_t>(cap) * sizeof(NavalEntry)));
        auto* nc = static_cast<NavalEntry*>(std::malloc(static_cast<size_t>(cap) * sizeof(NavalEntry)));
        if (!nt || !nc) {
            std::free(nt); std::free(nc);
            return false;
        }
        std::free(nav_tmp); std::free(nav_csr);
        nav_tmp = nt;
        nav_csr = nc;
        nav_cap = cap;
        return true;
    }

    __declspec(noinline) bool EnsureRegs(int32_t need) noexcept {
        if (need <= reg_cap) return true;
        const int32_t old_cap = reg_cap;
        int32_t cap = (old_cap > 0) ? old_cap : 1024;
        while (cap < need) cap *= 2;
        if (cap > 65536) cap = 65536;
        auto* rs = static_cast<uint32_t*>(std::realloc(reg_stamp, static_cast<size_t>(cap) * sizeof(uint32_t)));
        if (!rs) return false;
        reg_stamp = rs;
        std::memset(reg_stamp + old_cap, 0, static_cast<size_t>(cap - old_cap) * sizeof(uint32_t));
        auto* rc = static_cast<uint32_t*>(std::realloc(reg_count, static_cast<size_t>(cap) * sizeof(uint32_t)));
        if (!rc) return false;
        reg_count = rc;
        auto* rb = static_cast<uint32_t*>(std::realloc(reg_begin, static_cast<size_t>(cap) * sizeof(uint32_t)));
        if (!rb) return false;
        reg_begin = rb;
        auto* re = static_cast<uint32_t*>(std::realloc(reg_end, static_cast<size_t>(cap) * sizeof(uint32_t)));
        if (!re) return false;
        reg_end = re;
        auto* ur = static_cast<uint16_t*>(std::realloc(used_regs, static_cast<size_t>(cap) * sizeof(uint16_t)));
        if (!ur) return false;
        used_regs = ur;
        reg_cap   = cap;
        return true;
    }
};

thread_local SupplyDijkstraScratch t_dijk_scratch;

__forceinline uint32_t SupplyMurmur32(uint32_t x) noexcept {
    x = (x ^ (x >> 16)) * 0x45D9F3Bu;
    x = (x ^ (x >> 16)) * 0x45D9F3Bu;
    return x ^ (x >> 16);
}

__forceinline void InlineRH12TryEmplace(
    uint8_t* map, uint32_t hash, int32_t key, int32_t val) noexcept {
    uint8_t* const buckets = *reinterpret_cast<uint8_t* const*>(map + 0x08);
    const int32_t  mask    = *reinterpret_cast<const int32_t*>(map + 0x14);
    if (buckets && mask >= 0) {
        const int64_t idx = static_cast<int64_t>(mask) & static_cast<int64_t>(static_cast<int32_t>(hash));
        uint8_t* b = buckets + idx * 12;

        uint8_t psl = 1u;
        if (b[0] >= psl) {
            do {
                if (*reinterpret_cast<const int32_t*>(b + 4) == key) {
                    return;
                }
                b += 12;
                ++psl;
            } while (psl <= b[0]);
        }

        const uint8_t max_psl = map[0x18];
        if (psl <= max_psl && mask > 0) {
            const int32_t next_sz = *reinterpret_cast<const int32_t*>(map + 0x10) + 1;
            const float max_load  = *reinterpret_cast<const float*>(map + 0x1C);
            if (static_cast<float>(next_sz) < static_cast<float>(mask) * max_load) {
                const uint8_t cur_psl = b[0];
                if (cur_psl == 0u) {
                    b[0] = psl;
                    *reinterpret_cast<int32_t*>(b + 4) = key;
                    *reinterpret_cast<int32_t*>(b + 8) = val;
                    *reinterpret_cast<int32_t*>(map + 0x10) = next_sz;
                    return;
                }
                if (b[12] == 0u) {
                    b[12] = static_cast<uint8_t>(cur_psl + 1u);
                    *reinterpret_cast<uint64_t*>(b + 16) = *reinterpret_cast<const uint64_t*>(b + 4);
                    b[0] = psl;
                    *reinterpret_cast<int32_t*>(b + 4) = key;
                    *reinterpret_cast<int32_t*>(b + 8) = val;
                    *reinterpret_cast<int32_t*>(map + 0x10) = next_sz;
                    return;
                }
            }
        }
    }

    TryEmplaceResult dummy{};
    g_dijk_rh12_emplace(map, &dummy, hash, &key, &val);
}

template <bool IsMode2>
void RunSupplyDijkstra(
    uint8_t* r14_out, const uint8_t* r8_graph, const uint8_t* r12_sys,
    const uint8_t* r9_start, int32_t num_provs) noexcept {
    if (num_provs <= 0 || num_provs > 65530 || !r14_out || !r8_graph || !r12_sys || !r9_start) {
        if constexpr (IsMode2) g_orig_dijkstra2(r14_out, r8_graph, r12_sys, r9_start, num_provs);
        else                   g_orig_dijkstra1(r14_out, r8_graph, r12_sys, r9_start, num_provs);
        return;
    }

    const uint16_t start_id = *reinterpret_cast<const uint16_t*>(r9_start + 0x18);
    if (static_cast<int32_t>(start_id) >= num_provs) {
        if constexpr (IsMode2) g_orig_dijkstra2(r14_out, r8_graph, r12_sys, r9_start, num_provs);
        else                   g_orig_dijkstra1(r14_out, r8_graph, r12_sys, r9_start, num_provs);
        return;
    }

    if (hoi4_accel::TryReplaySupplyDijkstraWitness(IsMode2, r14_out, r8_graph, r12_sys, r9_start, num_provs)) {
        return;
    }
    hoi4_accel::DijkWitnessCapture pwc_cap;
    const bool pwc_rec = pwc_cap.Begin(IsMode2, r14_out, r8_graph, r12_sys, r9_start, num_provs);

    SupplyDijkstraScratch& sc = t_dijk_scratch;
    const int32_t pre_total_nav =
        *reinterpret_cast<const int32_t*>(r14_out + 0x2FC) +
        *reinterpret_cast<const int32_t*>(r14_out + 0x284);
    if ((num_provs > sc.prov_cap && !sc.GrowProvs(num_provs)) ||
        (pre_total_nav > 0 && (!sc.EnsureNaval(pre_total_nav) || !sc.EnsureRegs(1024)))) {
        if constexpr (IsMode2) g_orig_dijkstra2(r14_out, r8_graph, r12_sys, r9_start, num_provs);
        else                   g_orig_dijkstra1(r14_out, r8_graph, r12_sys, r9_start, num_provs);
        return;
    }

    uint16_t gen = static_cast<uint16_t>(sc.gen + 4u);
    if (gen == 0u) {
        std::memset(sc.stamp, 0, static_cast<size_t>(sc.prov_cap) * sizeof(uint16_t));
        gen = 4u;
    }
    sc.gen = gen;
    const uint16_t tag_best    = static_cast<uint16_t>(gen | 1u);
    const uint16_t tag_settled = static_cast<uint16_t>(gen | 3u);

    uint32_t hgen = sc.hub_gen + 1u;
    if (hgen == 0u) {
        std::memset(sc.hub_tbl, 0, static_cast<size_t>(sc.prov_cap) * sizeof(HubSlot8));
        hgen = 1u;
    }
    sc.hub_gen = hgen;

    uint16_t* const   stamp    = sc.stamp;
    SupplyNode* const best     = sc.best;
    HeapItem16* const best_key = sc.best_key;
    uint16_t* const   heap_pos = sc.heap_pos;
    HeapItem16* const heap     = sc.heap;
    HubSlot8* const   hub_tbl  = sc.hub_tbl;

    struct PairI32 { int32_t first; int32_t second; };
    const int32_t hub_cnt = *reinterpret_cast<const int32_t*>(r14_out + 0x2CC);
    if (hub_cnt > 0) {
        const auto* const hmap = *reinterpret_cast<const PairI32* const*>(r14_out + 0x2C0);
        for (int32_t i = hub_cnt - 1; i >= 0; --i) {
            const int32_t k = hmap[i].first;
            if (static_cast<uint32_t>(k) < static_cast<uint32_t>(num_provs)) {
                hub_tbl[k] = HubSlot8{ hgen, hmap[i].second };
            }
        }
    }

    SupplyNode start_node;
    CopySupplyNode32(&start_node, reinterpret_cast<const SupplyNode*>(r9_start));
    start_node.raw[0x1E] &= 0xFEu;
    const HeapItem16 start_key = PackHeapKey<IsMode2>(
        *reinterpret_cast<const int64_t*>(start_node.raw + 0x00),
        *reinterpret_cast<const int64_t*>(start_node.raw + 0x08),
        start_node.raw[0x1C], start_node.raw[0x1D], start_node.raw[0x1E], start_id);

    stamp[start_id]    = tag_best;
    CopySupplyNode32(&best[start_id], &start_node);
    best_key[start_id] = start_key;
    heap[0]            = start_key;
    heap_pos[start_id] = 0u;
    int32_t heap_sz    = 1;

    *reinterpret_cast<int32_t*>(r14_out + 0x154) = 0;
    *reinterpret_cast<int32_t*>(r14_out + 0x144) = 0;

    uint8_t* const       hubs_base   = *reinterpret_cast<uint8_t* const*>(r14_out + 0xB8);
    const uint8_t* const allow_arr   = *reinterpret_cast<const uint8_t* const*>(r14_out + 0xD0);
    const int16_t* const arr230      = *reinterpret_cast<const int16_t* const*>(r14_out + 0x230);
    const int16_t* const arr248      = *reinterpret_cast<const int16_t* const*>(r14_out + 0x248);
    const uint16_t* const arr260     = *reinterpret_cast<const uint16_t* const*>(r14_out + 0x260);
    const PairI32* const nav_list1   = *reinterpret_cast<const PairI32* const*>(r14_out + 0x2F0);
    const int32_t        nav_cnt1    = *reinterpret_cast<const int32_t*>(r14_out + 0x2FC);
    const int32_t* const nav_list2   = *reinterpret_cast<const int32_t* const*>(r14_out + 0x278);
    const int32_t        nav_cnt2    = *reinterpret_cast<const int32_t*>(r14_out + 0x284);
    const int32_t* const sys_arr160  = *reinterpret_cast<const int32_t* const*>(r12_sys + 0x160);
    const int32_t        sys_cnt160  = *reinterpret_cast<const int32_t*>(r12_sys + 0x16C);
    const uint8_t* const g_buckets   = *reinterpret_cast<const uint8_t* const*>(r8_graph + 0xF0);
    const int32_t        g_mask      = *reinterpret_cast<const int32_t*>(r8_graph + 0xFC);
    const uint8_t        g_max_psl   = r8_graph[0x100];
    const uint8_t* const g_end       = g_buckets + (static_cast<int64_t>(g_mask) + 1 + static_cast<int64_t>(g_max_psl)) * 0x30;
    const uint8_t* const sea_obj     = *g_dijk_sea_dist_ptr;
    const int16_t* const sea_p2i     = sea_obj ? *reinterpret_cast<const int16_t* const*>(sea_obj + 0x2C0) : nullptr;
    const int32_t        sea_width   = sea_obj ? *reinterpret_cast<const int32_t*>(sea_obj + 0x2A0) : 0;
    const uint16_t* const sea_mat    = sea_obj ? *reinterpret_cast<const uint16_t* const*>(sea_obj + 0x2A8) : nullptr;
    const int64_t        hub_cost_a  = *g_dijk_hub_cost_a;
    const int64_t        hub_cost_b  = *g_dijk_hub_cost_b;
    const int64_t        naval_mul   = *g_dijk_naval_mul;
    const int64_t        naval_add   = *g_dijk_naval_add;
    const int64_t        naval_min   = *g_dijk_naval_min;

    bool     naval_csr_ready = false;
    uint32_t rgen            = 0;
    int32_t  settled_count   = 0;

    auto heap_push_or_decrease = [&](uint16_t v, const HeapItem16& key, bool already_in_heap) noexcept {
        int32_t pos;
        if (already_in_heap) {
            pos = static_cast<int32_t>(heap_pos[v]);
        } else {
            stamp[v] = tag_best;
            pos = heap_sz++;
        }
        while (pos > 0) {
            const int32_t parent = (pos - 1) >> 2;
            if (Better16(heap[parent], key)) {
                break;
            }
            heap[pos] = heap[parent];
            heap_pos[static_cast<uint16_t>(heap[pos].lo)] = static_cast<uint16_t>(pos);
            pos = parent;
        }
        heap[pos]   = key;
        heap_pos[v] = static_cast<uint16_t>(pos);
    };

    while (heap_sz > 0) {
        const uint16_t u = static_cast<uint16_t>(heap[0].lo);
        --heap_sz;
        if (heap_sz > 0) {
            const HeapItem16 hole = heap[heap_sz];
            int32_t ci = 0;
            for (;;) {
                const int32_t c0 = (ci << 2) + 1;
                if (c0 >= heap_sz) break;
                int32_t bi;
                if (c0 + 3 < heap_sz) {
                    const int32_t b01 = Better16(heap[c0],     heap[c0 + 1]) ? c0       : (c0 + 1);
                    const int32_t b23 = Better16(heap[c0 + 2], heap[c0 + 3]) ? (c0 + 2) : (c0 + 3);
                    bi = Better16(heap[b01], heap[b23]) ? b01 : b23;
                } else {
                    bi = c0;
                    if (c0 + 1 < heap_sz && Better16(heap[c0 + 1], heap[bi])) bi = c0 + 1;
                    if (c0 + 2 < heap_sz && Better16(heap[c0 + 2], heap[bi])) bi = c0 + 2;
                }
                if (Better16(hole, heap[bi])) {
                    break;
                }
                heap[ci] = heap[bi];
                heap_pos[static_cast<uint16_t>(heap[ci].lo)] = static_cast<uint16_t>(ci);
                ci = bi;
            }
            heap[ci] = hole;
            heap_pos[static_cast<uint16_t>(hole.lo)] = static_cast<uint16_t>(ci);
        }

        ++settled_count;

        const SupplyNode& cur    = best[u];
        const int64_t  cur_val0  = *reinterpret_cast<const int64_t*>(cur.raw + 0x00);
        const int64_t  cur_val8  = *reinterpret_cast<const int64_t*>(cur.raw + 0x08);
        const int64_t  cur_val10 = *reinterpret_cast<const int64_t*>(cur.raw + 0x10);
        const uint16_t cur_par   = *reinterpret_cast<const uint16_t*>(cur.raw + 0x1A);
        const uint8_t  cur_b1c   = cur.raw[0x1C];
        const uint8_t  cur_b1d   = cur.raw[0x1D];
        const uint8_t  cur_b1e   = cur.raw[0x1E];

        const int32_t  u_i32 = static_cast<int32_t>(u);
        const uint32_t h_u   = SupplyMurmur32(static_cast<uint32_t>(u));

        const HubSlot8 hs     = hub_tbl[u];
        const int32_t hub_idx = (hs.stamp == hgen) ? hs.slot : -1;
        uint8_t* const hub    = (hub_idx >= 0) ? (hubs_base + static_cast<int64_t>(hub_idx) * 0xE8) : nullptr;

        if (hub != nullptr && *reinterpret_cast<const int32_t*>(hub + 0x80) <= 0) {
            bool pushed_arr148 = false;
            for (int32_t i = 0; i < sys_cnt160; ++i) {
                if (sys_arr160[i] == u_i32) {
                    g_dijk_arr4_push_fn(reinterpret_cast<PdxArray4*>(r14_out + 0x148), &u_i32);
                    pushed_arr148 = true;
                    break;
                }
            }
            if (pwc_rec) pwc_cap.NoteSettledLocalHub(hub_idx, pushed_arr148, u_i32);
            *reinterpret_cast<int64_t*>(hub + 0x78) = cur_val0;
            *reinterpret_cast<int64_t*>(hub + 0x18) = cur_val0;
            const int64_t base10 = *reinterpret_cast<const int64_t*>(hub + 0x10);
            const int64_t old48  = *reinterpret_cast<const int64_t*>(hub + 0x48);
            const int64_t tmp1   = base10 - old48 + cur_val0;
            *reinterpret_cast<int64_t*>(hub + 0x38) = tmp1;
            *reinterpret_cast<int64_t*>(hub + 0x40) = tmp1;
            *reinterpret_cast<int64_t*>(hub + 0x20) = cur_val10;

            uint64_t pair_u64 = 0;
            std::memcpy(&pair_u64, hub + 4, 8);
            int64_t new48_buf = 0;
            const int64_t new48 = *g_dijk_calc_hub_cost(r12_sys, &new48_buf, pair_u64);
            *reinterpret_cast<int64_t*>(hub + 0x48) = new48;
            const int64_t tmp2 = base10 - new48 + cur_val0;
            *reinterpret_cast<int64_t*>(hub + 0x38) = tmp2;
            *reinterpret_cast<int64_t*>(hub + 0x40) = tmp2;

            *reinterpret_cast<int32_t*>(hub + 0x90) = static_cast<int32_t>(cur_b1c);
            *reinterpret_cast<int32_t*>(hub + 0x94) = static_cast<int32_t>(cur_b1d & 0x1Fu);
            *reinterpret_cast<int64_t*>(hub + 0x88) = cur_val8;
            const int64_t c_term1 = static_cast<int64_t>(
                static_cast<uint64_t>(cur_b1c) * 100000ULL * static_cast<uint64_t>(hub_cost_a)) / 100000LL;
            const int64_t c_term2 = static_cast<int64_t>(
                static_cast<uint64_t>(cur_val8) * static_cast<uint64_t>(hub_cost_b)) / 100000LL;
            *reinterpret_cast<int64_t*>(hub + 0x98) = c_term1 + c_term2;
        } else {
            auto* const rh24 = reinterpret_cast<RobinHoodMap24*>(r14_out);
            bool updated = false;
            if (rh24->buckets) {
                const int64_t ridx = static_cast<int64_t>(rh24->mask) & static_cast<int64_t>(static_cast<int32_t>(h_u));
                uint8_t* rb = rh24->buckets + ridx * 0x18;
                uint8_t rpsl = 1u;
                if (rb[4] >= rpsl) {
                    do {
                        if (*reinterpret_cast<const int32_t*>(rb + 8) == u_i32) {
                            *reinterpret_cast<int64_t*>(rb + 0x10) = cur_val0;
                            updated = true;
                            break;
                        }
                        rb += 0x18;
                        ++rpsl;
                    } while (rpsl <= rb[4]);
                }
            }
            if (!updated) {
                TryEmplaceResult rh24_res{};
                const uint64_t v_u64 = static_cast<uint64_t>(cur_val0);
                g_dijk_rh24_fn(rh24, &rh24_res, h_u, &u_i32, &v_u64);
                if (!rh24_res.inserted) {
                    *reinterpret_cast<int64_t*>(rh24_res.bucket + 0x10) = cur_val0;
                }
            }
        }

        InlineRH12TryEmplace(r14_out + 0x20, h_u, u_i32, static_cast<int32_t>(cur_par));

        stamp[u] = tag_settled;

        if (g_buckets) {
            const int64_t g_idx = static_cast<int64_t>(g_mask) & static_cast<int64_t>(static_cast<int32_t>(h_u));
            const uint8_t* gb   = g_buckets + g_idx * 0x30;
            uint8_t gpsl = 1u;
            const uint8_t* found_outer = nullptr;
            if (gb[4] >= gpsl) {
                do {
                    if (*reinterpret_cast<const int32_t*>(gb + 8) == u_i32) {
                        if (gb != g_end) found_outer = gb;
                        break;
                    }
                    gb += 0x30;
                    ++gpsl;
                } while (gpsl <= gb[4]);
            }

            if (pwc_rec) pwc_cap.NoteRailLookup(u, found_outer != nullptr);
            if (found_outer) {
                const int64_t hub_cost_48 = (hub != nullptr) ? *reinterpret_cast<const int64_t*>(hub + 0x48) : 0LL;
                const uint8_t* const ibase = *reinterpret_cast<const uint8_t* const*>(found_outer + 0x18);
                const int32_t        imask = *reinterpret_cast<const int32_t*>(found_outer + 0x24);
                const uint8_t        imaxp = found_outer[0x28];
                const uint8_t* const iend  = ibase + (static_cast<int64_t>(imask) + 1 + static_cast<int64_t>(imaxp)) * 0xA0;

                const uint8_t cur_bit5 = static_cast<uint8_t>(cur_b1d & 0x20u);
                const uint8_t cur_bit6 = static_cast<uint8_t>(cur_b1d & 0x40u);
                const uint8_t cur_bit7 = static_cast<uint8_t>(cur_b1d & 0x80u);
                const uint8_t cur_e0   = static_cast<uint8_t>(cur_b1e & 1u);

                for (const uint8_t* edge = ibase; edge < iend; edge += 0xA0) {
                    _mm_prefetch(reinterpret_cast<const char*>(edge + 0x140), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(edge + 0x1C0), _MM_HINT_T0);
                    if (edge[4] == 0u) continue;
                    const uint16_t v = *reinterpret_cast<const uint16_t*>(edge + 0x92);
                    if (static_cast<int32_t>(v) >= num_provs) continue;
                    const uint16_t st_v = stamp[v];
                    if (st_v == tag_settled) continue;

                    const int32_t req_cnt = *reinterpret_cast<const int32_t*>(edge + 0x54);
                    if (req_cnt > 0) {
                        const int32_t* const reqs = *reinterpret_cast<const int32_t* const*>(edge + 0x48);
                        bool blocked = false;
                        for (int32_t k = 0; k < req_cnt; ++k) {
                            if (allow_arr[reqs[k]] == 0u) {
                                if (pwc_rec) pwc_cap.NoteAllowBlocked(reqs[k]);
                                blocked = true;
                                break;
                            }
                        }
                        if (blocked) continue;
                        if (pwc_rec) {
                            for (int32_t k = 0; k < req_cnt; ++k) {
                                pwc_cap.NoteAllowPassed(reqs[k]);
                            }
                        }
                    }

                    int64_t c_val0 = *reinterpret_cast<const int64_t*>(edge + 0x80);
                    if (cur_val0 < c_val0) c_val0 = cur_val0;
                    c_val0 -= hub_cost_48;
                    const uint8_t c_b1c = static_cast<uint8_t>(cur_b1c + edge[0x1C]);
                    const uint8_t b5    = (edge[0x98] != 0u || cur_bit5 != 0u) ? 0x20u : 0u;
                    const uint8_t b6    = (edge[0x99] != 0u || cur_bit6 != 0u) ? 0x40u : 0u;
                    const uint8_t c_b1d = static_cast<uint8_t>((edge[0x96] & 0x1Fu) | b5 | b6 | cur_bit7);

                    const HeapItem16 cand_key = PackHeapKey<IsMode2>(c_val0, cur_val8, c_b1c, c_b1d, cur_e0, v);
                    const bool v_has_best = (st_v == tag_best);
                    if (v_has_best && !Better16(cand_key, best_key[v])) {
                        continue;
                    }

                    best_key[v] = cand_key;
                    SupplyNode& dst = best[v];
                    *reinterpret_cast<int64_t*>(dst.raw + 0x00)  = c_val0;
                    *reinterpret_cast<int64_t*>(dst.raw + 0x08)  = cur_val8;
                    *reinterpret_cast<int64_t*>(dst.raw + 0x10)  = cur_val10 + hub_cost_48;
                    *reinterpret_cast<uint16_t*>(dst.raw + 0x18) = v;
                    *reinterpret_cast<uint16_t*>(dst.raw + 0x1A) = u;
                    dst.raw[0x1C] = c_b1c;
                    dst.raw[0x1D] = c_b1d;
                    dst.raw[0x1E] = cur_e0;
                    dst.raw[0x1F] = 0u;

                    heap_push_or_decrease(v, cand_key, v_has_best);
                }
            }
        } else if (pwc_rec) {
            pwc_cap.NoteRailLookup(u, false);
        }

        if (hub != nullptr && *reinterpret_cast<const int32_t*>(hub + 8) == 3) {
            const int16_t src_zone_raw = arr230[u];
            const int16_t src_zone     = (src_zone_raw >= 0) ? src_zone_raw : arr248[u];
            const int32_t total_nav    = nav_cnt1 + nav_cnt2;
            if (pwc_rec) pwc_cap.NoteNavalHubSettled(u, (src_zone >= 0 && total_nav > 0));
            if (src_zone >= 0 && total_nav > 0) {
                if (!naval_csr_ready) {
                    naval_csr_ready = true;
                    if (sc.EnsureNaval(total_nav) && sc.EnsureRegs(1024)) {
                        rgen = sc.reg_gen + 1u;
                        if (rgen == 0u) {
                            std::memset(sc.reg_stamp, 0, static_cast<size_t>(sc.reg_cap) * sizeof(uint32_t));
                            rgen = 1u;
                        }
                        sc.reg_gen = rgen;

                        uint32_t valid_cnt = 0;
                        uint32_t used_cnt  = 0;
                        auto ingest_naval = [&](int32_t nhub_idx) noexcept {
                            const uint8_t* const nhub = hubs_base + static_cast<int64_t>(nhub_idx) * 0xE8;
                            const int32_t v_i32 = *reinterpret_cast<const int32_t*>(nhub + 4);
                            if (static_cast<uint32_t>(v_i32) >= static_cast<uint32_t>(num_provs)) return;
                            if (stamp[v_i32] == tag_settled) return;
                            const int16_t dz_raw = arr230[v_i32];
                            const int16_t dz     = (dz_raw >= 0) ? dz_raw : arr248[v_i32];
                            if (dz < 0) return;
                            const uint16_t reg = arr260[static_cast<uint16_t>(dz)];
                            if (static_cast<int32_t>(reg) >= sc.reg_cap) {
                                if (!sc.EnsureRegs(static_cast<int32_t>(reg) + 1)) return;
                            }
                            const int64_t dcap = static_cast<int64_t>(
                                static_cast<uint64_t>(*reinterpret_cast<const int64_t*>(nhub + 0x50)) *
                                static_cast<uint64_t>(naval_mul)) / 100000LL + naval_add;
                            const int64_t nh48 = *reinterpret_cast<const int64_t*>(nhub + 0x48);
                            const int16_t dsea = sea_p2i ? sea_p2i[v_i32] : static_cast<int16_t>(-1);
                            const int32_t dsea32 = static_cast<int32_t>(dsea);
                            const int32_t drow = (dsea32 >= 0)
                                ? (dsea32 * sea_width - ((dsea32 * (dsea32 - 1)) >> 1) - dsea32) : 0;
                            sc.nav_tmp[valid_cnt++] = NavalEntry{
                                dcap, nh48, drow, static_cast<uint16_t>(v_i32), dz_raw, dsea, reg
                            };
                            if (sc.reg_stamp[reg] != rgen) {
                                sc.reg_stamp[reg] = rgen;
                                sc.reg_count[reg] = 1u;
                                sc.used_regs[used_cnt++] = reg;
                            } else {
                                ++sc.reg_count[reg];
                            }
                        };

                        for (int32_t i = 0; i < nav_cnt1; ++i) [[msvc::forceinline]] ingest_naval(nav_list1[i].second);
                        for (int32_t i = 0; i < nav_cnt2; ++i) [[msvc::forceinline]] ingest_naval(nav_list2[i]);

                        uint32_t cursor = 0;
                        for (uint32_t ui = 0; ui < used_cnt; ++ui) {
                            const uint16_t reg = sc.used_regs[ui];
                            sc.reg_begin[reg] = cursor;
                            sc.reg_end[reg]   = cursor;
                            cursor += sc.reg_count[reg];
                        }
                        for (uint32_t vi = 0; vi < valid_cnt; ++vi) {
                            const NavalEntry& e = sc.nav_tmp[vi];
                            sc.nav_csr[sc.reg_end[e.reg]++] = e;
                        }
                    }
                }

                const uint16_t src_region = arr260[static_cast<uint16_t>(src_zone)];
                if (rgen != 0u && static_cast<int32_t>(src_region) < sc.reg_cap && sc.reg_stamp[src_region] == rgen) {
                    const uint32_t b_beg = sc.reg_begin[src_region];
                    uint32_t       b_end = sc.reg_end[src_region];
                    const int64_t src_cap = static_cast<int64_t>(
                        static_cast<uint64_t>(*reinterpret_cast<const int64_t*>(hub + 0x50)) *
                        static_cast<uint64_t>(naval_mul)) / 100000LL + naval_add;
                    const uint8_t src_flag = static_cast<uint8_t>(((cur_b1e & 1u) != 0u) || (src_zone_raw < 0));
                    const uint8_t cand_b1d = static_cast<uint8_t>(cur_b1d | 0x80u);
                    const int32_t src_sea  = sea_p2i ? static_cast<int32_t>(sea_p2i[u]) : -1;
                    const int32_t src_row  = (src_sea >= 0)
                        ? (src_sea * sea_width - ((src_sea * (src_sea - 1)) >> 1) - src_sea) : 0;

                    NavalEntry* const csr = sc.nav_csr;
                    uint32_t ni = b_beg;
                    while (ni < b_end) {
                        const NavalEntry& ne = csr[ni];
                        const uint16_t v = ne.v;
                        const uint16_t st_v = stamp[v];
                        if (st_v == tag_settled) {
                            csr[ni] = csr[--b_end];
                            continue;
                        }
                        ++ni;

                        int64_t cap = (src_cap < ne.dst_cap) ? src_cap : ne.dst_cap;
                        if (cap < naval_min) cap = naval_min;
                        int64_t c_val0 = (cur_val0 < cap) ? cur_val0 : cap;
                        c_val0 -= ne.nhub_48;

                        const uint8_t c_b1e = static_cast<uint8_t>(
                            src_flag | static_cast<uint8_t>((ne.dz_raw < 0) || (src_zone_raw != ne.dz_raw)));

                        const HeapItem16 pre_key = PackHeapKey<IsMode2>(
                            c_val0, cur_val8, cur_b1c, cand_b1d, c_b1e, v);
                        const bool v_has_best = (st_v == tag_best);
                        if (v_has_best && !Better16(pre_key, best_key[v])) {
                            continue;
                        }

                        uint32_t sea_dist = 0u;
                        if (u != v) {
                            const int32_t dst_sea = static_cast<int32_t>(ne.dst_sea);
                            if (src_sea < 0 || dst_sea < 0 || !sea_mat) {
                                sea_dist = 0xFFFFu;
                            } else if (src_sea <= dst_sea) {
                                sea_dist = sea_mat[src_row + dst_sea];
                            } else {
                                sea_dist = sea_mat[ne.dst_row + src_sea];
                            }
                        }

                        int64_t c_val8 = cur_val8;
                        HeapItem16 fin_key = pre_key;
                        if (sea_dist != 0u) {
                            c_val8 += static_cast<int64_t>(sea_dist) * 100000LL;
                            fin_key.lo = PackHeapKeyLo(c_val8, cur_b1c, v);
                            if (v_has_best && !Better16(fin_key, best_key[v])) {
                                continue;
                            }
                        }

                        best_key[v] = fin_key;
                        SupplyNode& dst = best[v];
                        *reinterpret_cast<int64_t*>(dst.raw + 0x00)  = c_val0;
                        *reinterpret_cast<int64_t*>(dst.raw + 0x08)  = c_val8;
                        *reinterpret_cast<int64_t*>(dst.raw + 0x10)  = cur_val10 + ne.nhub_48;
                        *reinterpret_cast<uint16_t*>(dst.raw + 0x18) = v;
                        *reinterpret_cast<uint16_t*>(dst.raw + 0x1A) = u;
                        dst.raw[0x1C] = cur_b1c;
                        dst.raw[0x1D] = cand_b1d;
                        dst.raw[0x1E] = c_b1e;
                        dst.raw[0x1F] = 0u;

                        heap_push_or_decrease(v, fin_key, v_has_best);
                    }
                    sc.reg_end[src_region] = b_end;
                }
            }
        }
    }

    *reinterpret_cast<int32_t*>(r14_out + 0x144) = settled_count;
    if (pwc_rec) pwc_cap.Commit(r14_out, r8_graph, r12_sys, settled_count);
}

void __fastcall DetourSupplyDijkstra1(
    uint8_t* r14_out, const uint8_t* r8_graph, const uint8_t* r12_sys,
    const uint8_t* r9_start, int32_t num_provs) noexcept {
    RunSupplyDijkstra<false>(r14_out, r8_graph, r12_sys, r9_start, num_provs);
}

void __fastcall DetourSupplyDijkstra2(
    uint8_t* r14_out, const uint8_t* r8_graph, const uint8_t* r12_sys,
    const uint8_t* r9_start, int32_t num_provs) noexcept {
    RunSupplyDijkstra<true>(r14_out, r8_graph, r12_sys, r9_start, num_provs);
}

struct NavalNode24 {
    const uint8_t* prov;
    NavalNode24*   parent;
    uint32_t       f;
    uint32_t       g;
};
static_assert(sizeof(NavalNode24) == 24, "NavalNode24 must match hoi4 24-byte A* node");

using FnFindNavalPath   = void(__fastcall*)(
    const uint8_t* start_prov, const uint8_t* goal_prov, void* out_path,
    int32_t num_provs, const uint8_t* naval_ctx);
using FnCanNavalTrav    = uint8_t(__fastcall*)(
    const uint8_t* from_prov, const uint8_t* to_prov, const uint8_t* naval_ctx);
using FnNavalReconPath  = void(__fastcall*)(NavalNode24* node, void* out_path, int32_t depth);
using FnNavalCanalOk    = uint8_t(__fastcall*)(const void* canal, const void* ctx_8);
using FnNavalHasPort    = void*(__fastcall*)(const uint8_t* prov);
using FnGetProvArrayPtr = const uint8_t* const* const*(__fastcall*)(const void* gs_plus_8);

FnFindNavalPath   g_orig_naval_astar     = nullptr;
FnCanNavalTrav    g_orig_naval_can_trav  = nullptr;
FnNavalReconPath  g_naval_reconstruct    = nullptr;
FnNavalCanalOk    g_naval_canal_ok       = nullptr;
FnNavalHasPort    g_naval_has_port       = nullptr;
uint32_t          g_wave9_hooked         = 0;

struct NavalNode8 {
    uint32_t g;
    uint32_t parent;
};
static_assert(sizeof(NavalNode8) == 8);

struct NavalAStarScratch {
    uint32_t*               stamp    = nullptr;
    NavalNode8*             nodes    = nullptr;
    int32_t*                heap_pos = nullptr;
    uint64_t*               heap     = nullptr;
    int32_t                 cap      = 0;
    uint32_t                gen      = 0;
    std::vector<int32_t>    path_rev;
    std::vector<NavalNode24> recon_buf;

    ~NavalAStarScratch() noexcept {
        std::free(stamp);
        std::free(nodes);
        std::free(heap_pos);
        std::free(heap);
    }

    __declspec(noinline) bool Grow(int32_t need) noexcept {
        int32_t ncap = (cap > 0) ? cap : 16384;
        while (ncap < need) ncap *= 2;
        auto* ns  = static_cast<uint32_t*>(std::calloc(static_cast<size_t>(ncap), sizeof(uint32_t)));
        auto* nn  = static_cast<NavalNode8*>(std::malloc(static_cast<size_t>(ncap) * sizeof(NavalNode8)));
        auto* nhp = static_cast<int32_t*>(std::malloc(static_cast<size_t>(ncap) * sizeof(int32_t)));
        auto* nh  = static_cast<uint64_t*>(std::malloc(static_cast<size_t>(ncap) * sizeof(uint64_t)));
        if (!ns || !nn || !nhp || !nh) {
            std::free(ns); std::free(nn); std::free(nhp); std::free(nh);
            return false;
        }
        std::free(stamp); std::free(nodes); std::free(heap_pos); std::free(heap);
        stamp    = ns;
        nodes    = nn;
        heap_pos = nhp;
        heap     = nh;
        cap      = ncap;
        gen      = 0;
        return true;
    }
};

thread_local NavalAStarScratch t_naval_scratch;

__forceinline bool NavalRegionAllowed(const uint8_t* to_prov, const uint8_t* naval_ctx) noexcept {
    if (naval_ctx[0x18] == 0u) return true;
    const uint8_t* const reg = *reinterpret_cast<const uint8_t* const*>(to_prov + 0xC8);
    if (!reg ||
        reg == *reinterpret_cast<const uint8_t* const*>(naval_ctx + 0x20) ||
        reg == *reinterpret_cast<const uint8_t* const*>(naval_ctx + 0x28)) {
        return true;
    }
    const uint8_t* const nav_mgr = *reinterpret_cast<const uint8_t* const*>(naval_ctx);
    const uint8_t* const acc_arr = *reinterpret_cast<const uint8_t* const*>(nav_mgr + 0xB0);
    const uint8_t acc = acc_arr[*reinterpret_cast<const int32_t*>(reg + 0x58)];
    if (acc == 2u) return false;
    if (naval_ctx[0x19] != 0u && acc == 1u) return false;
    return true;
}

uint8_t __fastcall DetourCanNavalPathTraverse(
    const uint8_t* from_prov, const uint8_t* to_prov, const uint8_t* naval_ctx) noexcept {
    const uint8_t* const from_geo = *reinterpret_cast<const uint8_t* const*>(from_prov + 0xB8);
    const uint8_t* const to_geo   = *reinterpret_cast<const uint8_t* const*>(to_prov + 0xB8);
    const bool from_land = (from_geo[0xD2] & 1u) != 0u;
    const bool to_land   = (to_geo[0xD2] & 1u) != 0u;
    if (from_land && to_land) return 0u;

    const int32_t to_id = *reinterpret_cast<const int32_t*>(to_prov + 0xA4);
    if (from_land && *reinterpret_cast<const int32_t*>(from_geo + 0xC8) != to_id) return 0u;
    if (to_land && *reinterpret_cast<const int32_t*>(to_geo + 0xC8) != *reinterpret_cast<const int32_t*>(from_prov + 0xA4)) {
        return 0u;
    }

    const int32_t deg = *reinterpret_cast<const int32_t*>(from_geo + 0x7C);
    if (deg > 0) {
        const uint8_t* e = *reinterpret_cast<const uint8_t* const*>(from_geo + 0x70);
        const uint8_t* const end = e + static_cast<int64_t>(deg) * 0x30;
        for (; e < end; e += 0x30) {
            if (*reinterpret_cast<const int32_t*>(e + 8) == to_id) {
                const void* const canal = *reinterpret_cast<const void* const*>(e);
                if (canal && !g_naval_canal_ok(canal, *reinterpret_cast<const void* const*>(naval_ctx + 8))) {
                    return 0u;
                }
                break;
            }
        }
    }

    if (!NavalRegionAllowed(to_prov, naval_ctx)) return 0u;
    if (to_land) {
        return g_naval_has_port(to_prov) ? 1u : 0u;
    }
    return 1u;
}

struct NavalProvStatic {
    int32_t        x;
    int32_t        y;
    uint32_t       edge_begin;
    uint16_t       edge_cnt;
    uint8_t        is_land;
    uint8_t        pad;
    const uint8_t* reg;
    int32_t        reg_id;
    int32_t        port_sea_id;
};
static_assert(sizeof(NavalProvStatic) == 32);

struct NavalEdgeStatic {
    uint32_t    to_and_canal;
    int32_t     step;
    const void* canal;
};
static_assert(sizeof(NavalEdgeStatic) == 16);

constexpr uint32_t kNavalMaxRegBfs  = 1024u;
constexpr uint32_t kNavalRegWords   = kNavalMaxRegBfs / 64u;
constexpr uint32_t kNavalMemoMaxReg = 512u;
constexpr uint32_t kNavalMemoWords  = kNavalMemoMaxReg / 32u;
constexpr uint32_t kNavalMemoSlots  = 2048u;
constexpr uint32_t kNavalMemoMask   = kNavalMemoSlots - 1u;
constexpr uint32_t kNavalMemoMaxLen = 128u;

alignas(64) std::atomic<uint64_t> g_naval_hour_epoch{1u};

struct NavalMemoEntry {
    uint64_t       epoch      = 0ULL;
    int32_t        start_id   = 0;
    int32_t        goal_id    = 0;
    uint32_t       canal_mask = 0u;
    uint8_t        flags      = 0u;
    uint8_t        found      = 0u;
    uint16_t       path_len   = 0u;
    const uint8_t* allow_reg1 = nullptr;
    const uint8_t* allow_reg2 = nullptr;
    uint64_t       reg_acc[kNavalMemoWords]{};
    uint16_t       path_ids[kNavalMemoMaxLen]{};
};

struct NavalCompactGraph {
    const uint8_t* const* provs_key  = nullptr;
    const uint8_t*        prov0_key  = nullptr;
    const uint8_t*        sea_key    = nullptr;
    int32_t               num_provs  = 0;
    bool                  graph_symmetric = false;
    uint64_t              session_epoch = 0ULL;
    uint64_t              rebuild_gen = 0ULL;
    std::vector<NavalProvStatic> provs;
    std::vector<NavalEdgeStatic> edges;
    std::vector<uint32_t>        sea_comp;

    const void*           canals[32]{};
    uint32_t              num_canals      = 0u;
    bool                  canals_overflow = false;

    bool                  reg_graph_valid = false;
    int32_t               max_reg_id      = -1;
    int32_t               null_reg_id     = -1;
    uint32_t              reg_words       = 0u;
    std::vector<uint64_t> reg_adj;

    const uint8_t*        port_mgr_key   = nullptr;
    const uint8_t*        port_b_key     = nullptr;
    int32_t               port_sz_key    = -1;
    int64_t               port_msk_key   = -1;
    uint8_t               port_psl_key   = 0u;
    uint64_t              port_hour_key  = 0ULL;
    uint64_t              port_bits_gen  = 0ULL;
    std::vector<uint64_t> port_bits;

    std::vector<NavalMemoEntry> memo;

    __declspec(noinline) void RebuildPortBits(
        const uint8_t* port_mgr, const uint8_t* port_b, int32_t port_sz,
        int64_t port_msk, uint8_t port_psl, uint64_t cur_hour) noexcept {
        const size_t nwords = static_cast<size_t>((num_provs + 63) >> 6);
        port_bits.assign(nwords, 0ULL);
        if (port_b && port_msk >= 0) {
            const int64_t total_b = port_msk + 1 + static_cast<int64_t>(port_psl);
            const uint8_t* b = port_b;
            const uint8_t* const end_b = port_b + total_b * 0x18;
            for (; b < end_b; b += 0x18) {
                if (b[4] != 0u && *reinterpret_cast<const uint64_t*>(b + 0x10) != 0ULL) {
                    const int32_t pid = *reinterpret_cast<const int32_t*>(b + 8);
                    if (static_cast<uint32_t>(pid) < static_cast<uint32_t>(num_provs)) {
                        port_bits[static_cast<size_t>(pid) >> 6u] |= (1ULL << (static_cast<uint32_t>(pid) & 63u));
                    }
                }
            }
        }
        port_mgr_key  = port_mgr;
        port_b_key    = port_b;
        port_sz_key   = port_sz;
        port_msk_key  = port_msk;
        port_psl_key  = port_psl;
        port_hour_key = cur_hour;
        ++port_bits_gen;
    }

    __declspec(noinline) void Rebuild(
        const uint8_t* const* provs_arr, int32_t n_provs, const uint8_t* sea_obj, uint64_t sess_epoch) noexcept {
        provs.assign(static_cast<size_t>(n_provs), NavalProvStatic{});
        edges.clear();
        edges.reserve(static_cast<size_t>(n_provs) * 4u);
        num_canals      = 0u;
        canals_overflow = false;

        int32_t max_rid = -1;
        bool rid_valid  = true;

        for (int32_t u = 0; u < n_provs; ++u) {
            const uint8_t* const p = provs_arr[u];
            if (!p) continue;
            const uint8_t* const geo = *reinterpret_cast<const uint8_t* const*>(p + 0xB8);
            if (!geo) continue;
            const uint8_t* const reg = *reinterpret_cast<const uint8_t* const*>(p + 0xC8);
            NavalProvStatic& ps = provs[static_cast<size_t>(u)];
            ps.x           = *reinterpret_cast<const int32_t*>(geo + 0xB8);
            ps.y           = *reinterpret_cast<const int32_t*>(geo + 0xBC);
            ps.is_land     = static_cast<uint8_t>(geo[0xD2] & 1u);
            ps.reg         = reg;
            ps.reg_id      = reg ? *reinterpret_cast<const int32_t*>(reg + 0x58) : -1;
            ps.port_sea_id = ps.is_land ? *reinterpret_cast<const int32_t*>(geo + 0xC8) : u;
            if (reg) {
                if (ps.reg_id < 0 || ps.reg_id >= static_cast<int32_t>(kNavalMaxRegBfs - 1u)) {
                    rid_valid = false;
                } else if (ps.reg_id > max_rid) {
                    max_rid = ps.reg_id;
                }
            }
        }

        for (int32_t u = 0; u < n_provs; ++u) {
            const uint8_t* const p = provs_arr[u];
            if (!p) continue;
            const uint8_t* const geo = *reinterpret_cast<const uint8_t* const*>(p + 0xB8);
            if (!geo) continue;
            const int32_t deg = *reinterpret_cast<const int32_t*>(geo + 0x7C);
            const bool from_land = (geo[0xD2] & 1u) != 0u;
            const int32_t from_port = *reinterpret_cast<const int32_t*>(geo + 0xC8);
            const int32_t cur_pen   = *reinterpret_cast<const int32_t*>(geo + 0xC0);

            const uint32_t beg = static_cast<uint32_t>(edges.size());
            if (deg > 0) {
                const uint8_t* e = *reinterpret_cast<const uint8_t* const*>(geo + 0x70);
                const uint8_t* const end = e + static_cast<int64_t>(deg) * 0x30;
                for (; e < end; e += 0x30) {
                    const int32_t v = *reinterpret_cast<const int32_t*>(e + 8);
                    if (static_cast<uint32_t>(v) >= static_cast<uint32_t>(n_provs)) continue;
                    const uint8_t* const tp = provs_arr[v];
                    if (!tp) continue;
                    const uint8_t* const tgeo = *reinterpret_cast<const uint8_t* const*>(tp + 0xB8);
                    if (!tgeo) continue;
                    const bool to_land = (tgeo[0xD2] & 1u) != 0u;
                    if (from_land && to_land) continue;
                    if (from_land && from_port != v) continue;
                    if (to_land && *reinterpret_cast<const int32_t*>(tgeo + 0xC8) != u) continue;

                    const int64_t dist_fp = *reinterpret_cast<const int64_t*>(e + 0x18);
                    const int64_t q       = dist_fp / 100000LL;
                    const int64_t rem     = dist_fp - q * 100000LL;
                    const int32_t step    = (rem > 0 ? 2 : 1) + cur_pen + static_cast<int32_t>(q);
                    if (step < 0) continue;

                    const void* const canal = *reinterpret_cast<const void* const*>(e);
                    uint8_t cidx = 0xFFu;
                    if (canal != nullptr) {
                        uint32_t ci = 0u;
                        for (; ci < num_canals; ++ci) {
                            if (canals[ci] == canal) break;
                        }
                        if (ci < num_canals) {
                            cidx = static_cast<uint8_t>(ci);
                        } else if (num_canals < 32u) {
                            canals[num_canals] = canal;
                            cidx = static_cast<uint8_t>(num_canals++);
                        } else {
                            canals_overflow = true;
                            cidx = 0xFEu;
                        }
                    }

                    const uint32_t packed = (static_cast<uint32_t>(v) & 0x00FFFFFFu) |
                                            (static_cast<uint32_t>(cidx) << 24u);
                    edges.push_back(NavalEdgeStatic{packed, step, canal});
                }
            }
            const uint32_t cnt = static_cast<uint32_t>(edges.size()) - beg;
            provs[static_cast<size_t>(u)].edge_begin = beg;
            provs[static_cast<size_t>(u)].edge_cnt   = static_cast<uint16_t>(cnt <= 65535u ? cnt : 65535u);
        }

        sea_comp.resize(static_cast<size_t>(n_provs));
        for (int32_t i = 0; i < n_provs; ++i) {
            sea_comp[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
        auto uf_find = [&](uint32_t x) noexcept -> uint32_t {
            while (sea_comp[x] != x) {
                sea_comp[x] = sea_comp[sea_comp[x]];
                x = sea_comp[x];
            }
            return x;
        };
        bool sym = true;
        const NavalProvStatic* const sp = provs.data();
        const NavalEdgeStatic* const se = edges.data();

        reg_graph_valid = (rid_valid && max_rid >= 0);
        max_reg_id      = max_rid;
        null_reg_id     = max_rid + 1;
        reg_words       = reg_graph_valid ? static_cast<uint32_t>((null_reg_id + 64) >> 6) : 0u;
        if (reg_graph_valid) {
            reg_adj.assign(static_cast<size_t>(null_reg_id + 1) * kNavalRegWords, 0ULL);
        } else {
            reg_adj.clear();
        }

        for (int32_t u = 0; u < n_provs; ++u) {
            const uint32_t eb = sp[u].edge_begin;
            const uint32_t ec = sp[u].edge_cnt;
            const bool u_sea  = (sp[u].is_land == 0u);
            const int32_t  ru = sp[u].reg ? sp[u].reg_id : null_reg_id;
            for (uint32_t k = 0u; k < ec; ++k) {
                const int32_t v = static_cast<int32_t>(se[eb + k].to_and_canal & 0x00FFFFFFu);
                const uint32_t ru_c = uf_find(static_cast<uint32_t>(u));
                const uint32_t rv_c = uf_find(static_cast<uint32_t>(v));
                if (ru_c != rv_c) sea_comp[rv_c] = ru_c;
                if (reg_graph_valid && u_sea && sp[v].is_land == 0u) {
                    const int32_t rv = sp[v].reg ? sp[v].reg_id : null_reg_id;
                    reg_adj[static_cast<size_t>(ru) * kNavalRegWords + (static_cast<uint32_t>(rv) >> 6u)] |=
                        (1ULL << (static_cast<uint32_t>(rv) & 63u));
                }
                if (sym) {
                    const void* const want_canal = se[eb + k].canal;
                    const uint32_t vb = sp[v].edge_begin;
                    const uint32_t vc = sp[v].edge_cnt;
                    bool found_rev = false;
                    for (uint32_t j = 0u; j < vc; ++j) {
                        if (static_cast<int32_t>(se[vb + j].to_and_canal & 0x00FFFFFFu) == u &&
                            se[vb + j].canal == want_canal) {
                            found_rev = true;
                            break;
                        }
                    }
                    if (!found_rev) sym = false;
                }
            }
        }
        for (int32_t i = 0; i < n_provs; ++i) {
            sea_comp[static_cast<size_t>(i)] = uf_find(static_cast<uint32_t>(i));
        }
        graph_symmetric = sym;

        provs_key     = provs_arr;
        prov0_key     = (n_provs > 0) ? provs_arr[0] : nullptr;
        sea_key       = sea_obj;
        num_provs     = n_provs;
        session_epoch = sess_epoch;
        port_mgr_key  = nullptr;
        port_b_key    = nullptr;
        port_sz_key   = -1;
        port_msk_key  = -1;
        port_hour_key = 0ULL;
        ++rebuild_gen;
    }
};

thread_local NavalCompactGraph t_naval_graph;

alignas(64) bool g_e3_state_path_opt  = true;
bool             g_e3_naval_path_opt  = true;
bool             g_e3_state_trade_opt = true;
bool             g_e4_naval_opt       = true;

template <typename T>
struct alignas(64) PaddedAtomicSim {
    std::atomic<T> val;
    constexpr explicit PaddedAtomicSim(T init = T{}) noexcept : val(init) {}
    T load(std::memory_order mo = std::memory_order_seq_cst) const noexcept { return val.load(mo); }
    T fetch_add(T x, std::memory_order mo = std::memory_order_seq_cst) noexcept { return val.fetch_add(x, mo); }
};
static_assert(sizeof(PaddedAtomicSim<uint64_t>) == 64u, "PaddedAtomicSim must be 64B");

PaddedAtomicSim<uint64_t> g_e3_sp_comp_rejects{0};
PaddedAtomicSim<uint64_t> g_e3_sp_tgt_rejects{0};
PaddedAtomicSim<uint64_t> g_e3_sp_memo_hits{0};
PaddedAtomicSim<uint64_t> g_e3_np_pre_rejects{0};
PaddedAtomicSim<uint64_t> g_e3_sts_fast_hits{0};
PaddedAtomicSim<uint64_t> g_e4_nav_memo_hits{0};
PaddedAtomicSim<uint64_t> g_e4_nav_reg_rejects{0};

__forceinline void IncE3SpCompRejects() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n == 1u) {
        g_e3_sp_comp_rejects.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 65u) {
        g_e3_sp_comp_rejects.fetch_add(64u, std::memory_order_relaxed);
        t_cnt = 1u;
    }
}

__forceinline void IncE3SpTgtRejects() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n == 1u) {
        g_e3_sp_tgt_rejects.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 65u) {
        g_e3_sp_tgt_rejects.fetch_add(64u, std::memory_order_relaxed);
        t_cnt = 1u;
    }
}

__forceinline void IncE3NpPreRejects() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n <= 4u) {
        g_e3_np_pre_rejects.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 68u) {
        g_e3_np_pre_rejects.fetch_add(64u, std::memory_order_relaxed);
        t_cnt = 4u;
    }
}

__forceinline void IncE4NavMemoHits() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n <= 4u) {
        g_e4_nav_memo_hits.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 68u) {
        g_e4_nav_memo_hits.fetch_add(64u, std::memory_order_relaxed);
        t_cnt = 4u;
    }
}

__forceinline void IncE4NavRegRejects() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n <= 4u) {
        g_e4_nav_reg_rejects.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 68u) {
        g_e4_nav_reg_rejects.fetch_add(64u, std::memory_order_relaxed);
        t_cnt = 4u;
    }
}

__forceinline bool InlineProvinceHasPort(
    const uint8_t* buckets, int64_t mask, const uint8_t* end_b, int32_t prov_id) noexcept {
    uint32_t h = static_cast<uint32_t>(prov_id);
    h = (h ^ (h >> 16)) * 0x45D9F3Bu;
    h = (h ^ (h >> 16)) * 0x45D9F3Bu;
    h = h ^ (h >> 16);
    const int64_t idx = mask & static_cast<int64_t>(static_cast<int32_t>(h));
    const uint8_t* b = buckets + idx * 0x18;
    uint8_t psl = 1u;
    if (b[4] >= psl) {
        do {
            if (*reinterpret_cast<const int32_t*>(b + 8) == prov_id) {
                return (b != end_b) && (*reinterpret_cast<const uint64_t*>(b + 0x10) != 0ULL);
            }
            b += 0x18;
            ++psl;
        } while (psl <= b[4]);
    }
    return false;
}

void __fastcall DetourFindNavalPath(
    const uint8_t* start_prov, const uint8_t* goal_prov, void* out_path,
    int32_t num_provs, const uint8_t* naval_ctx) noexcept {
    if (!start_prov || !goal_prov) return;
    if (start_prov == goal_prov) {
        NavalNode24 single{start_prov, nullptr, 0u, 0u};
        g_naval_reconstruct(&single, out_path, 1);
        return;
    }
    if (num_provs <= 0 || num_provs > 262144) {
        g_orig_naval_astar(start_prov, goal_prov, out_path, num_provs, naval_ctx);
        return;
    }

    const int32_t start_id = *reinterpret_cast<const int32_t*>(start_prov + 0xA4);
    const int32_t goal_id  = *reinterpret_cast<const int32_t*>(goal_prov + 0xA4);
    if (static_cast<uint32_t>(start_id) >= static_cast<uint32_t>(num_provs) ||
        static_cast<uint32_t>(goal_id)  >= static_cast<uint32_t>(num_provs)) {
        g_orig_naval_astar(start_prov, goal_prov, out_path, num_provs, naval_ctx);
        return;
    }

    NavalAStarScratch& sc = t_naval_scratch;
    if (num_provs > sc.cap && !sc.Grow(num_provs)) {
        g_orig_naval_astar(start_prov, goal_prov, out_path, num_provs, naval_ctx);
        return;
    }

    uint32_t gen = sc.gen + 4u;
    if (gen == 0u) {
        std::memset(sc.stamp, 0, static_cast<size_t>(sc.cap) * sizeof(uint32_t));
        gen = 4u;
    }
    sc.gen = gen;
    const uint32_t tag_open   = gen | 1u;
    const uint32_t tag_closed = gen | 3u;

    const uint8_t* const gs = *g_gamestate_slot;
    const uint8_t* const gs8 = gs + 8;
    const auto vfn = (*reinterpret_cast<const FnGetProvArrayPtr* const*>(gs8))[2];
    const uint8_t* const* const provs = *vfn(gs8);

    const uint8_t* const sea_obj = *g_dijk_sea_dist_ptr;
    const int32_t map_width  = *reinterpret_cast<const int32_t*>(sea_obj + 0x40);
    const int32_t half_w     = map_width / 2;
    const int32_t neg_half_w = -half_w;

    const uint64_t cur_session_epoch = g_session_bus.read_epoch();
    if ((cur_session_epoch & 1ULL) != 0ULL && g_orig_naval_astar) {
        g_orig_naval_astar(start_prov, goal_prov, out_path, num_provs, naval_ctx);
        return;
    }
    NavalCompactGraph& ng = t_naval_graph;
    if ((cur_session_epoch & 1ULL) != 0ULL ||
        ng.provs_key != provs || ng.num_provs != num_provs ||
        ng.sea_key != sea_obj || ng.prov0_key != provs[0] ||
        ng.session_epoch != cur_session_epoch) {
        ng.Rebuild(provs, num_provs, sea_obj, (cur_session_epoch & 1ULL) != 0ULL ? ~0ULL : cur_session_epoch);
    }
    const NavalProvStatic* const s_provs = ng.provs.data();
    const NavalEdgeStatic* const s_edges = ng.edges.data();

    const int32_t goal_x = s_provs[goal_id].x;
    const int32_t goal_y = s_provs[goal_id].y;

    const void* const    canal_ctx    = *reinterpret_cast<const void* const*>(naval_ctx + 8);
    const bool           check_reg    = (naval_ctx[0x18] != 0u);
    const bool           avoid_yellow = (naval_ctx[0x19] != 0u);
    const uint8_t* const allow_reg1   = check_reg ? *reinterpret_cast<const uint8_t* const*>(naval_ctx + 0x20) : nullptr;
    const uint8_t* const allow_reg2   = check_reg ? *reinterpret_cast<const uint8_t* const*>(naval_ctx + 0x28) : nullptr;
    const uint8_t* const acc_arr      = check_reg
        ? *reinterpret_cast<const uint8_t* const*>((*reinterpret_cast<const uint8_t* const*>(naval_ctx)) + 0xB0)
        : nullptr;
    const uint8_t* const port_mgr     = *reinterpret_cast<const uint8_t* const*>(gs + 0x698);
    const uint8_t* const port_b       = port_mgr ? *reinterpret_cast<const uint8_t* const*>(port_mgr + 0x28) : nullptr;
    const int32_t        port_sz      = port_mgr ? *reinterpret_cast<const int32_t*>(port_mgr + 0x30) : -1;
    const int64_t        port_msk     = port_mgr ? static_cast<int64_t>(*reinterpret_cast<const int32_t*>(port_mgr + 0x34)) : 0;
    const uint8_t        port_psl     = port_mgr ? port_mgr[0x38] : 0u;
    const uint8_t* const port_end     = port_b ? (port_b + (port_msk + 1 + static_cast<int64_t>(port_psl)) * 0x18) : nullptr;
    const uint64_t       cur_hour     = g_naval_hour_epoch.load(std::memory_order_acquire);

    const bool use_port_bits = g_e4_naval_opt && (port_b != nullptr);
    if (use_port_bits) {
        if (ng.port_mgr_key != port_mgr || ng.port_b_key != port_b ||
            ng.port_sz_key != port_sz || ng.port_msk_key != port_msk ||
            ng.port_psl_key != port_psl || ng.port_hour_key != cur_hour) {
            ng.RebuildPortBits(port_mgr, port_b, port_sz, port_msk, port_psl, cur_hour);
        }
    }
    const uint64_t* const port_bits_ptr = use_port_bits ? ng.port_bits.data() : nullptr;

    auto prov_has_port_live = [&](int32_t v) noexcept -> bool {
        return port_b
            ? InlineProvinceHasPort(port_b, port_msk, port_end, v)
            : (g_naval_has_port(provs[v]) != 0u);
    };

    auto prov_has_port = [&](int32_t v) noexcept -> bool {
        if (port_bits_ptr) {
            return (port_bits_ptr[static_cast<size_t>(v) >> 6u] &
                    (1ULL << (static_cast<uint32_t>(v) & 63u))) != 0ULL;
        }
        return prov_has_port_live(v);
    };

    const bool use_canal_mask = g_e4_naval_opt && !ng.canals_overflow;
    uint32_t canal_mask = 0u;
    if (use_canal_mask) {
        for (uint32_t ci = 0u; ci < ng.num_canals; ++ci) {
            if (g_naval_canal_ok(ng.canals[ci], canal_ctx)) {
                canal_mask |= (1u << ci);
            }
        }
    }

    auto edge_canal_ok = [&](const NavalEdgeStatic& e) noexcept -> bool {
        const uint8_t cidx = static_cast<uint8_t>(e.to_and_canal >> 24u);
        if (cidx == 0xFFu) return true;
        if (use_canal_mask && cidx < 32u) {
            return ((canal_mask >> cidx) & 1u) != 0u;
        }
        return !e.canal || (g_naval_canal_ok(e.canal, canal_ctx) != 0u);
    };

    if (g_e3_naval_path_opt) {
        if (ng.sea_comp[static_cast<size_t>(start_id)] != ng.sea_comp[static_cast<size_t>(goal_id)]) {
            IncE3NpPreRejects();
            return;
        }
        auto is_prov_enterable = [&](int32_t v) noexcept -> bool {
            const NavalProvStatic& pv = s_provs[v];
            if (check_reg) {
                const uint8_t* const reg = pv.reg;
                if (reg && reg != allow_reg1 && reg != allow_reg2) {
                    const uint8_t acc = acc_arr[pv.reg_id];
                    if (acc == 2u || (avoid_yellow && acc == 1u)) return false;
                }
            }
            if (pv.is_land && !((v == goal_id) ? prov_has_port_live(v) : prov_has_port(v))) return false;
            return true;
        };
        if (!is_prov_enterable(goal_id)) {
            IncE3NpPreRejects();
            return;
        }
        if (ng.graph_symmetric) {
            const NavalProvStatic& pg = s_provs[goal_id];
            const NavalEdgeStatic* ge = s_edges + pg.edge_begin;
            const NavalEdgeStatic* const ge_end = ge + pg.edge_cnt;
            bool has_valid_in = false;
            for (; ge < ge_end; ++ge) {
                const int32_t w = static_cast<int32_t>(ge->to_and_canal & 0x00FFFFFFu);
                if (!edge_canal_ok(*ge)) continue;
                if (w == start_id || is_prov_enterable(w)) {
                    has_valid_in = true;
                    break;
                }
            }
            if (!has_valid_in) {
                IncE3NpPreRejects();
                return;
            }
        }
    } else if (s_provs[goal_id].is_land != 0u && !prov_has_port_live(goal_id)) {
        return;
    }

    const bool memo_eligible =
        g_e4_naval_opt && use_canal_mask && (port_b != nullptr) &&
        (!check_reg || (ng.reg_graph_valid && ng.max_reg_id < static_cast<int32_t>(kNavalMemoMaxReg)));
    uint64_t reg_acc_snap[kNavalMemoWords]{};
    uint64_t memo_epoch = 0ULL;
    uint32_t memo_slot  = 0u;
    const uint8_t q_flags = static_cast<uint8_t>((check_reg ? 1u : 0u) | (avoid_yellow ? 2u : 0u));

    if (memo_eligible) {
        if (ng.memo.empty()) {
            ng.memo.resize(kNavalMemoSlots);
        }
        memo_epoch = (cur_hour * 0x9E3779B97F4A7C15ULL) ^
                     (ng.rebuild_gen * 0xBF58476D1CE4E5B9ULL) ^
                     (ng.port_bits_gen * 0x94D049BB133111EBULL);
        if (memo_epoch == 0ULL) memo_epoch = 1ULL;

        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(start_id)) << 32u) |
                     static_cast<uint64_t>(static_cast<uint32_t>(goal_id));
        h ^= (static_cast<uint64_t>(canal_mask) * 0x9E3779B97F4A7C15ULL);
        h ^= static_cast<uint64_t>(q_flags) * 0xBF58476D1CE4E5B9ULL;
        h ^= reinterpret_cast<uintptr_t>(allow_reg1) ^ (reinterpret_cast<uintptr_t>(allow_reg2) << 1u);
        if (check_reg) {
            for (int32_t r = 0; r <= ng.max_reg_id; ++r) {
                const uint8_t a = acc_arr[r];
                const uint64_t code = (a == 2u) ? 2ULL : ((a == 1u) ? 1ULL : 0ULL);
                reg_acc_snap[static_cast<uint32_t>(r) >> 5u] |=
                    (code << ((static_cast<uint32_t>(r) & 31u) * 2u));
            }
            const uint32_t acc_words = (static_cast<uint32_t>(ng.max_reg_id) >> 5u) + 1u;
            for (uint32_t w = 0u; w < acc_words; ++w) {
                h ^= reg_acc_snap[w] * 0x9E3779B97F4A7C15ULL;
                h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            }
        } else {
            h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        }
        memo_slot = static_cast<uint32_t>(h ^ (h >> 32u)) & kNavalMemoMask;

        const NavalMemoEntry& me = ng.memo[memo_slot];
        if (me.epoch == memo_epoch &&
            me.start_id == start_id &&
            me.goal_id == goal_id &&
            me.canal_mask == canal_mask &&
            me.flags == q_flags &&
            me.allow_reg1 == allow_reg1 &&
            me.allow_reg2 == allow_reg2 &&
            (!check_reg || std::memcmp(me.reg_acc, reg_acc_snap, sizeof(reg_acc_snap)) == 0)) {
            IncE4NavMemoHits();
            if (me.found && me.path_len > 0u) {
                NavalNode24 chain[kNavalMemoMaxLen];
                const uint16_t plen = me.path_len;
                for (uint16_t i = 0u; i < plen; ++i) {
                    chain[i] = NavalNode24{ provs[me.path_ids[i]], (i > 0u) ? &chain[i - 1u] : nullptr, 0u, 0u };
                }
                g_naval_reconstruct(&chain[plen - 1u], out_path, 1);
            }
            return;
        }
    }

    if (g_e4_naval_opt && check_reg && ng.reg_graph_valid) {
        const bool start_land = (s_provs[start_id].is_land != 0u);
        const bool goal_land  = (s_provs[goal_id].is_land != 0u);
        const int32_t sea_start = start_land ? s_provs[start_id].port_sea_id : start_id;
        const int32_t sea_goal  = goal_land  ? s_provs[goal_id].port_sea_id  : goal_id;
        if (static_cast<uint32_t>(sea_start) < static_cast<uint32_t>(num_provs) &&
            static_cast<uint32_t>(sea_goal)  < static_cast<uint32_t>(num_provs) &&
            s_provs[sea_start].is_land == 0u && s_provs[sea_goal].is_land == 0u &&
            !(goal_land && sea_goal == start_id)) {
            const uint32_t rw = ng.reg_words;
            uint64_t allowed[kNavalRegWords]{};
            for (int32_t r = 0; r <= ng.max_reg_id; ++r) {
                const uint8_t acc = acc_arr[r];
                if (acc == 0u || (!avoid_yellow && acc == 1u)) {
                    allowed[static_cast<uint32_t>(r) >> 6u] |= (1ULL << (static_cast<uint32_t>(r) & 63u));
                }
            }
            allowed[static_cast<uint32_t>(ng.null_reg_id) >> 6u] |=
                (1ULL << (static_cast<uint32_t>(ng.null_reg_id) & 63u));
            if (allow_reg1) {
                const int32_t r1 = *reinterpret_cast<const int32_t*>(allow_reg1 + 0x58);
                if (static_cast<uint32_t>(r1) <= static_cast<uint32_t>(ng.max_reg_id)) {
                    allowed[static_cast<uint32_t>(r1) >> 6u] |= (1ULL << (static_cast<uint32_t>(r1) & 63u));
                }
            }
            if (allow_reg2) {
                const int32_t r2 = *reinterpret_cast<const int32_t*>(allow_reg2 + 0x58);
                if (static_cast<uint32_t>(r2) <= static_cast<uint32_t>(ng.max_reg_id)) {
                    allowed[static_cast<uint32_t>(r2) >> 6u] |= (1ULL << (static_cast<uint32_t>(r2) & 63u));
                }
            }

            const int32_t start_reg = s_provs[sea_start].reg ? s_provs[sea_start].reg_id : ng.null_reg_id;
            const int32_t goal_reg  = s_provs[sea_goal].reg  ? s_provs[sea_goal].reg_id  : ng.null_reg_id;
            const uint32_t sw   = static_cast<uint32_t>(start_reg) >> 6u;
            const uint64_t sbit = 1ULL << (static_cast<uint32_t>(start_reg) & 63u);
            const uint32_t gw   = static_cast<uint32_t>(goal_reg) >> 6u;
            const uint64_t gbit = 1ULL << (static_cast<uint32_t>(goal_reg) & 63u);

            bool reg_reached = true;
            if ((start_land && (allowed[sw] & sbit) == 0ULL) ||
                (goal_land  && (allowed[gw] & gbit) == 0ULL)) {
                reg_reached = false;
            } else if (start_reg != goal_reg) {
                reg_reached = false;
                uint64_t visited[kNavalRegWords]{};
                uint64_t frontier[kNavalRegWords]{};
                visited[sw]  |= sbit;
                frontier[sw] |= sbit;
                const uint64_t* const adj_base = ng.reg_adj.data();

                for (;;) {
                    uint64_t next_f[kNavalRegWords]{};
                    uint64_t any_next = 0ULL;
                    for (uint32_t w = 0u; w < rw; ++w) {
                        uint64_t bits = frontier[w];
                        while (bits != 0ULL) {
                            unsigned long bpos = 0u;
                            _BitScanForward64(&bpos, bits);
                            bits &= (bits - 1ULL);
                            const uint32_t r = (w << 6u) + static_cast<uint32_t>(bpos);
                            const uint64_t* const row = adj_base + static_cast<size_t>(r) * kNavalRegWords;
                            for (uint32_t j = 0u; j < rw; ++j) {
                                const uint64_t add = row[j] & allowed[j] & ~visited[j];
                                if (add != 0ULL) {
                                    next_f[j]  |= add;
                                    visited[j] |= add;
                                    any_next   |= add;
                                }
                            }
                        }
                    }
                    if ((visited[gw] & gbit) != 0ULL) {
                        reg_reached = true;
                        break;
                    }
                    if (any_next == 0ULL) break;
                    for (uint32_t w = 0u; w < rw; ++w) frontier[w] = next_f[w];
                }
            }

            if (!reg_reached) {
                IncE4NavRegRejects();
                if (memo_eligible) {
                    NavalMemoEntry& me = ng.memo[memo_slot];
                    me.epoch      = memo_epoch;
                    me.start_id   = start_id;
                    me.goal_id    = goal_id;
                    me.canal_mask = canal_mask;
                    me.flags      = q_flags;
                    me.found      = 0u;
                    me.path_len   = 0u;
                    me.allow_reg1 = allow_reg1;
                    me.allow_reg2 = allow_reg2;
                    std::memcpy(me.reg_acc, reg_acc_snap, sizeof(reg_acc_snap));
                }
                return;
            }
        }
    }

    uint32_t* const   stamp    = sc.stamp;
    NavalNode8* const nodes    = sc.nodes;
    int32_t* const    heap_pos = sc.heap_pos;
    uint64_t* const   heap     = sc.heap;

    stamp[start_id]    = tag_closed;
    nodes[start_id]    = NavalNode8{ 0u, 0xFFFFFFFFu };
    heap[0]            = static_cast<uint64_t>(static_cast<uint32_t>(start_id));
    heap_pos[start_id] = 0;
    int32_t heap_sz    = 1;

    while (heap_sz > 0) {
        const uint64_t top = heap[0];
        const int32_t  u   = static_cast<int32_t>(static_cast<uint32_t>(top));
        --heap_sz;
        if (heap_sz > 0) {
            const uint64_t hole = heap[heap_sz];
            int32_t ci = 0;
            for (;;) {
                const int32_t c0 = (ci << 2) + 1;
                if (c0 >= heap_sz) break;
                int32_t bi;
                if (c0 + 3 < heap_sz) {
                    const int32_t b01 = (heap[c0]     < heap[c0 + 1]) ? c0       : (c0 + 1);
                    const int32_t b23 = (heap[c0 + 2] < heap[c0 + 3]) ? (c0 + 2) : (c0 + 3);
                    bi = (heap[b01] < heap[b23]) ? b01 : b23;
                } else {
                    bi = c0;
                    if (c0 + 1 < heap_sz && heap[c0 + 1] < heap[bi]) bi = c0 + 1;
                    if (c0 + 2 < heap_sz && heap[c0 + 2] < heap[bi]) bi = c0 + 2;
                }
                if (hole < heap[bi]) break;
                const uint64_t mv = heap[bi];
                heap[ci] = mv;
                heap_pos[static_cast<uint32_t>(mv)] = ci;
                ci = bi;
            }
            heap[ci] = hole;
            heap_pos[static_cast<uint32_t>(hole)] = ci;
        }

        if (u == goal_id) {
            sc.path_rev.clear();
            int32_t cur = goal_id;
            bool ids_fit_u16 = true;
            while (cur != -1) {
                sc.path_rev.push_back(cur);
                if (static_cast<uint32_t>(cur) > 0xFFFFu) ids_fit_u16 = false;
                const uint32_t par = nodes[cur].parent;
                cur = (par == 0xFFFFFFFFu) ? -1 : static_cast<int32_t>(par);
            }
            const size_t plen = sc.path_rev.size();
            if (plen <= kNavalMemoMaxLen) {
                NavalNode24 chain[kNavalMemoMaxLen];
                for (size_t i = 0u; i < plen; ++i) {
                    const int32_t pid = sc.path_rev[plen - 1u - i];
                    chain[i] = NavalNode24{ provs[pid], (i > 0u) ? &chain[i - 1u] : nullptr, 0u, 0u };
                }
                if (memo_eligible && ids_fit_u16) {
                    NavalMemoEntry& me = ng.memo[memo_slot];
                    me.epoch      = memo_epoch;
                    me.start_id   = start_id;
                    me.goal_id    = goal_id;
                    me.canal_mask = canal_mask;
                    me.flags      = q_flags;
                    me.found      = 1u;
                    me.path_len   = static_cast<uint16_t>(plen);
                    me.allow_reg1 = allow_reg1;
                    me.allow_reg2 = allow_reg2;
                    if (check_reg) std::memcpy(me.reg_acc, reg_acc_snap, sizeof(reg_acc_snap));
                    for (size_t i = 0u; i < plen; ++i) {
                        me.path_ids[i] = static_cast<uint16_t>(sc.path_rev[plen - 1u - i]);
                    }
                }
                g_naval_reconstruct(&chain[plen - 1u], out_path, 1);
            } else {
                sc.recon_buf.resize(plen);
                for (size_t i = 0u; i < plen; ++i) {
                    const int32_t pid = sc.path_rev[plen - 1u - i];
                    sc.recon_buf[i] = NavalNode24{ provs[pid], (i > 0u) ? &sc.recon_buf[i - 1u] : nullptr, 0u, 0u };
                }
                g_naval_reconstruct(&sc.recon_buf[plen - 1u], out_path, 1);
            }
            return;
        }

        stamp[u] = tag_closed;
        const NavalProvStatic& pu = s_provs[u];
        const uint16_t ecnt = pu.edge_cnt;
        if (ecnt == 0u) continue;

        const uint32_t u_g = nodes[u].g;
        const NavalEdgeStatic* e = s_edges + pu.edge_begin;
        const NavalEdgeStatic* const e_end = e + ecnt;

        for (; e < e_end; ++e) {
            const int32_t v = static_cast<int32_t>(e->to_and_canal & 0x00FFFFFFu);
            const uint32_t st_v = stamp[v];
            if (st_v == tag_closed) continue;

            const uint32_t g_new  = u_g + static_cast<uint32_t>(e->step);
            const bool     v_open = (st_v == tag_open);
            const uint32_t g_old  = v_open ? nodes[v].g : 0x7FFFFFFFu;
            if (g_new >= g_old) continue;

            if (!edge_canal_ok(*e)) continue;

            const NavalProvStatic& pv = s_provs[v];
            if (check_reg) {
                const uint8_t* const reg = pv.reg;
                if (reg && reg != allow_reg1 && reg != allow_reg2) {
                    const uint8_t acc = acc_arr[pv.reg_id];
                    if (acc == 2u || (avoid_yellow && acc == 1u)) continue;
                }
            }
            if (pv.is_land && !((v == goal_id) ? prov_has_port_live(v) : prov_has_port(v))) continue;

            uint32_t h;
            if (!v_open) {
                int32_t dy = goal_y - pv.y;
                int32_t dx = goal_x - pv.x;
                if (dx < neg_half_w) dx += map_width;
                if (dx > half_w)     dx -= map_width;
                const int32_t d2 = dx * dx + dy * dy;
                const double  sd = static_cast<double>(static_cast<int64_t>(d2));
                h = static_cast<uint32_t>(_mm_cvttsd_si64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(sd))));
            } else {
                const uint32_t f_old = static_cast<uint32_t>(heap[heap_pos[v]] >> 32u);
                h = f_old - g_old;
            }

            const uint32_t f_new = h + g_new;
            nodes[v] = NavalNode8{ g_new, static_cast<uint32_t>(u) };

            const uint64_t item = (static_cast<uint64_t>(f_new) << 32) | static_cast<uint32_t>(v);
            int32_t pos;
            if (v_open) {
                pos = heap_pos[v];
            } else {
                stamp[v] = tag_open;
                pos = heap_sz++;
            }
            while (pos > 0) {
                const int32_t parent = (pos - 1) >> 2;
                const uint64_t pitem = heap[parent];
                if (pitem < item) break;
                heap[pos] = pitem;
                heap_pos[static_cast<uint32_t>(pitem)] = pos;
                pos = parent;
            }
            heap[pos]   = item;
            heap_pos[v] = pos;
        }
    }

    if (memo_eligible) {
        NavalMemoEntry& me = ng.memo[memo_slot];
        me.epoch      = memo_epoch;
        me.start_id   = start_id;
        me.goal_id    = goal_id;
        me.canal_mask = canal_mask;
        me.flags      = q_flags;
        me.found      = 0u;
        me.path_len   = 0u;
        me.allow_reg1 = allow_reg1;
        me.allow_reg2 = allow_reg2;
        if (check_reg) std::memcpy(me.reg_acc, reg_acc_snap, sizeof(reg_acc_snap));
    }
}

using FnStateResOutput = int64_t*(__fastcall*)(
    const uint8_t* state, int64_t* out, int32_t res_id,
    int64_t mult_b, int64_t mult_a, uint8_t use_slot90);

FnStateResOutput      g_orig_state_res_output = nullptr;
const uint8_t* const* g_game_static_slot      = nullptr;
FnModGetVal           g_sres_mod_get_fn       = nullptr;

__declspec(noinline) int64_t* StateResOutputFuelSlow(
    const uint8_t* state, int64_t* out, int64_t base_v, int64_t t2, int64_t mult_b) noexcept {
    const uint8_t* const owner_obj = *reinterpret_cast<const uint8_t* const*>(state + 0x80);
    const uint8_t* const ctry = static_cast<const uint8_t*>(
        DetourTagGetCountry(reinterpret_cast<const uint32_t*>(owner_obj + 0xCC)));
    int64_t mod_val = 0;
    g_sres_mod_get_fn(reinterpret_cast<const CModifierView*>(ctry + 0x5B8), &mod_val, 0xDDu);
    const int64_t adj_base = static_cast<int64_t>(
        static_cast<uint64_t>(mod_val + 100000LL) * static_cast<uint64_t>(base_v)) / 100000LL;
    *out = static_cast<int64_t>(
        static_cast<uint64_t>(adj_base + t2) * static_cast<uint64_t>(mult_b)) / 100000LL;
    return out;
}

int64_t* __fastcall DetourStateResOutput(
    const uint8_t* state, int64_t* out, int32_t res_id,
    int64_t mult_b, int64_t mult_a, uint8_t use_slot90) noexcept {
    const int64_t idx2 = static_cast<int64_t>(res_id) * 2;
    const int64_t* const arr2a0 = *reinterpret_cast<const int64_t* const*>(state + 0x2A0);
    const int64_t base_v = arr2a0[idx2];
    const int64_t* const arr_alt = *reinterpret_cast<const int64_t* const*>(
        state + (use_slot90 ? 0x90 : 0x140));
    const int64_t t1 = static_cast<int64_t>(
        static_cast<uint64_t>(mult_a) * static_cast<uint64_t>(arr_alt[idx2])) / 100000LL;
    const int64_t t2 = static_cast<int64_t>(
        static_cast<uint64_t>(t1) * static_cast<uint64_t>(*reinterpret_cast<const int64_t*>(state + 0x3D8))) / 100000LL;

    const uint8_t* const gstat = *g_game_static_slot;
    const uint8_t* const p60   = *reinterpret_cast<const uint8_t* const*>(gstat + 0x60);
    if (res_id == *reinterpret_cast<const int32_t*>(p60 + 0xD8)) {
        return StateResOutputFuelSlow(state, out, base_v, t2, mult_b);
    }
    *out = static_cast<int64_t>(
        static_cast<uint64_t>(base_v + t2) * static_cast<uint64_t>(mult_b)) / 100000LL;
    return out;
}

using FnHasActiveResItem = uint8_t(__fastcall*)(const uint8_t* self);
FnHasActiveResItem g_orig_has_active_res = nullptr;

uint8_t __fastcall DetourHasActiveResItem(const uint8_t* self) noexcept {
    const int32_t cnt = *reinterpret_cast<const int32_t*>(self + 0x17C);
    if (cnt <= 0) return 0u;
    const uint8_t* const* const arr = *reinterpret_cast<const uint8_t* const* const*>(self + 0x170);
    const uint8_t* r11f8 = nullptr;
    bool r11f8_loaded = false;

    for (int32_t i = 0; i < cnt; ++i) {
        const uint8_t* const item = arr[i];
        if (*reinterpret_cast<const int16_t*>(item + 0x42) <= 0) continue;

        const uint8_t* const sub = *reinterpret_cast<const uint8_t* const*>(item + 0x1E0);
        if (*reinterpret_cast<const int32_t*>(sub + 0x204) != 0) {
            return 1u;
        }

        if (!r11f8_loaded) {
            r11f8_loaded = true;
            const uint8_t* const ctry = static_cast<const uint8_t*>(
                DetourTagGetCountry(reinterpret_cast<const uint32_t*>(self + 0xCC)));
            r11f8 = *reinterpret_cast<const uint8_t* const*>(ctry + 0x11F8);
        }

        const int32_t n7 = *reinterpret_cast<const int32_t*>(r11f8 + 0x7AC);
        if (n7 > 0) {
            const uint8_t* p = *reinterpret_cast<const uint8_t* const*>(r11f8 + 0x7A0);
            const int32_t key = *reinterpret_cast<const int32_t*>(item + 8);
            for (int32_t k = 0; k < n7; ++k, p += 0x20) {
                if (*reinterpret_cast<const int32_t*>(p) == key) {
                    if (*reinterpret_cast<const int32_t*>(p + 0x14) != 0) return 1u;
                    break;
                }
            }
        }
    }
    return 0u;
}

struct StatePathNode40 {
    int64_t          f;
    int64_t          g;
    const uint8_t*   state;
    StatePathNode40* parent;
    int32_t          depth;
    uint32_t         pad;
};
static_assert(sizeof(StatePathNode40) == 40);

struct StateHeapEntry16 {
    int64_t  f;
    int32_t  id;
    uint32_t pad;
};
static_assert(sizeof(StateHeapEntry16) == 16);

using FnStateEdgePred  = uint8_t(__fastcall*)(const uint8_t* cur, const uint8_t* next, void* ctx);
using FnStatePathRecon = void(__fastcall*)(StatePathNode40* node, void* out_path, int32_t depth);
using FnFindStatePath  = uint8_t(__fastcall*)(
    void* alloc_slot, const uint8_t* starts_arr, const uint8_t* target_state, void* out_path,
    int32_t max_state_id, int32_t max_depth, void* pred_ctx, FnStateEdgePred edge_pred);

FnFindStatePath  g_orig_find_state_path = nullptr;
FnStatePathRecon g_state_path_recon     = nullptr;
FnStateEdgePred  g_rva_can_pass_state_own_addr = nullptr;
uint32_t         g_wave10_hooked        = 0;

uint8_t __fastcall DetourCanPassStateOwner(void* /*self*/, const uint8_t* state, const uint8_t* ctx) noexcept;

struct StatePathTls {
    StatePathNode40*  nodes       = nullptr;
    uint32_t*         node_gen    = nullptr;
    uint32_t*         vis_gen     = nullptr;
    int32_t           node_cap    = 0;
    uint32_t          gen         = 0;
    StateHeapEntry16* heap        = nullptr;
    int32_t           heap_cap    = 0;

    std::vector<uint32_t> land_comp;
    const uint8_t* const* land_key_pt = nullptr;
    int32_t               land_key_cnt = 0;
    const uint8_t*        land_key_s1 = nullptr;
    const uint8_t*        land_key_d1 = nullptr;
    bool                  land_comp_valid = false;
    static constexpr uint32_t kCtrlStampCap = 4096u;
    uint32_t              ctrl_stamp[kCtrlStampCap]{};
    uint32_t              ctrl_gen = 0u;

    ~StatePathTls() {
        std::free(nodes);
        std::free(node_gen);
        std::free(vis_gen);
        std::free(heap);
    }

    __declspec(noinline) bool GrowNodes(int32_t need) noexcept {
        int32_t nc = (node_cap > 0) ? node_cap : 2048;
        while (nc < need) nc <<= 1;
        auto* nn = static_cast<StatePathNode40*>(std::malloc(static_cast<size_t>(nc) * sizeof(StatePathNode40)));
        auto* ng = static_cast<uint32_t*>(std::calloc(static_cast<size_t>(nc), sizeof(uint32_t)));
        auto* vg = static_cast<uint32_t*>(std::calloc(static_cast<size_t>(nc), sizeof(uint32_t)));
        if (!nn || !ng || !vg) {
            std::free(nn);
            std::free(ng);
            std::free(vg);
            return false;
        }
        std::free(nodes);
        std::free(node_gen);
        std::free(vis_gen);
        nodes    = nn;
        node_gen = ng;
        vis_gen  = vg;
        node_cap = nc;
        gen      = 0;
        return true;
    }

    __declspec(noinline) bool GrowHeap(int32_t need) noexcept {
        int32_t nc = (heap_cap > 0) ? (heap_cap << 1) : 512;
        while (nc < need) nc <<= 1;
        auto* nh = static_cast<StateHeapEntry16*>(
            std::realloc(heap, static_cast<size_t>(nc) * sizeof(StateHeapEntry16)));
        if (!nh) return false;
        heap     = nh;
        heap_cap = nc;
        return true;
    }

    __forceinline uint32_t NextGen() noexcept {
        if (++gen == 0u) {
            std::memset(node_gen, 0, static_cast<size_t>(node_cap) * sizeof(uint32_t));
            std::memset(vis_gen, 0, static_cast<size_t>(node_cap) * sizeof(uint32_t));
            gen = 1u;
        }
        return gen;
    }

    __forceinline uint32_t NextCtrlGen() noexcept {
        ctrl_gen += 4u;
        if (ctrl_gen == 0u) {
            std::memset(ctrl_stamp, 0, sizeof(ctrl_stamp));
            ctrl_gen = 4u;
        }
        return ctrl_gen;
    }

    __declspec(noinline) void RebuildLandComp(const uint8_t* const* states_pt, int32_t states_cnt) noexcept {
        land_key_pt  = states_pt;
        land_key_cnt = states_cnt;
        land_key_s1  = (states_pt && states_cnt > 1) ? states_pt[1] : nullptr;
        land_key_d1  = land_key_s1 ? *reinterpret_cast<const uint8_t* const*>(land_key_s1 + 0x30) : nullptr;
        land_comp_valid = false;
        if (!states_pt || states_cnt <= 1 || states_cnt > 65536) return;

        land_comp.resize(static_cast<size_t>(states_cnt));
        for (int32_t i = 0; i < states_cnt; ++i) {
            land_comp[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
        auto uf_find = [&](uint32_t x) noexcept -> uint32_t {
            while (land_comp[x] != x) {
                land_comp[x] = land_comp[land_comp[x]];
                x = land_comp[x];
            }
            return x;
        };
        for (int32_t u = 1; u < states_cnt; ++u) {
            const uint8_t* const st = states_pt[u];
            if (!st) continue;
            if (*reinterpret_cast<const int32_t*>(st + 0x58) != u) {
                return;
            }
            const uint8_t* const def = *reinterpret_cast<const uint8_t* const*>(st + 0x30);
            if (!def) continue;
            const int32_t deg = *reinterpret_cast<const int32_t*>(def + 0x11C);
            if (deg <= 0) continue;
            const int32_t* const nids = *reinterpret_cast<const int32_t* const*>(def + 0x110);
            if (!nids) continue;
            for (int32_t e = 0; e < deg; ++e) {
                const int32_t nid = nids[e];
                if (nid >= 1 && nid < states_cnt && states_pt[nid] != nullptr) {
                    const uint32_t ru = uf_find(static_cast<uint32_t>(u));
                    const uint32_t rv = uf_find(static_cast<uint32_t>(nid));
                    if (ru != rv) land_comp[rv] = ru;
                }
            }
        }
        for (int32_t i = 0; i < states_cnt; ++i) {
            land_comp[static_cast<size_t>(i)] = uf_find(static_cast<uint32_t>(i));
        }
        land_comp_valid = true;
    }
};

thread_local StatePathTls t_state_path_tls;

static __forceinline int32_t ExactISqrt32(int32_t d2) noexcept {
    if (d2 <= 1) return d2;
    return static_cast<int32_t>(algo::ExactISqrt32(static_cast<uint32_t>(d2)));
}

uint8_t __fastcall DetourFindStatePath(
    void* alloc_slot, const uint8_t* starts_arr, const uint8_t* target_state, void* out_path,
    int32_t max_state_id, int32_t max_depth, void* pred_ctx, FnStateEdgePred edge_pred) noexcept {
    const int32_t n_starts = *reinterpret_cast<const int32_t*>(starts_arr + 0x0C);
    if (n_starts == 0 || !target_state) return 0u;

    const uint8_t* const gs         = *g_gamestate_slot;
    const int32_t states_cnt        = *reinterpret_cast<const int32_t*>(gs + 0x2D4);
    const uint8_t* const* states_pt = *reinterpret_cast<const uint8_t* const* const*>(gs + 0x2C8);

    StatePathTls& tls = t_state_path_tls;

    const uint8_t* const s1 = (states_pt && states_cnt > 1) ? states_pt[1] : nullptr;
    const uint8_t* const d1 = s1 ? *reinterpret_cast<const uint8_t* const*>(s1 + 0x30) : nullptr;
    if (g_e3_state_path_opt &&
        (tls.land_key_pt != states_pt || tls.land_key_cnt != states_cnt ||
         tls.land_key_s1 != s1 || tls.land_key_d1 != d1)) {
        tls.RebuildLandComp(states_pt, states_cnt);
    }

    const int32_t tgt_sid = *reinterpret_cast<const int32_t*>(target_state + 0x58);
    const bool use_comp = g_e3_state_path_opt && tls.land_comp_valid &&
                          tgt_sid >= 0 && tgt_sid < states_cnt;
    const uint32_t tgt_comp = use_comp ? tls.land_comp[static_cast<size_t>(tgt_sid)] : 0u;

    const uint8_t* const* const st_begin = *reinterpret_cast<const uint8_t* const* const*>(starts_arr);
    bool target_in_starts = false;
    int32_t matching_starts = 0;
    for (int32_t i = 0; i < n_starts; ++i) {
        const uint8_t* const s = st_begin[i];
        if (s == target_state) target_in_starts = true;
        if (use_comp) {
            const int32_t sid = *reinterpret_cast<const int32_t*>(s + 0x58);
            if (sid < 0 || sid >= states_cnt || tls.land_comp[static_cast<size_t>(sid)] == tgt_comp) {
                ++matching_starts;
            }
        }
    }
    if (use_comp && matching_starts == 0) {
        IncE3SpCompRejects();
        return 0u;
    }

    const bool use_inline_can_pass =
        g_e3_state_path_opt && pred_ctx != nullptr &&
        g_off_gs_tag_to_idx != 0u && g_off_gs_countries != 0u &&
        ((g_rva_can_pass_state_own_addr != nullptr && edge_pred == g_rva_can_pass_state_own_addr) ||
         edge_pred == reinterpret_cast<FnStateEdgePred>(&DetourCanPassStateOwner));

    uint32_t cp_t1 = 0u, cp_t2 = 0u;
    int32_t cp_idx_t1 = 0, cp_idx_t2 = 0;
    const int32_t* cp_tag_to_idx = nullptr;
    const uint8_t* const* cp_rels1 = nullptr;
    const uint8_t* const* cp_rels2 = nullptr;
    uint32_t cp_gen = 0u;
    uint32_t local_memo_hits = 0u;

    auto inline_can_pass = [&](const uint8_t* st) noexcept -> uint8_t {
        const uint32_t sc = *reinterpret_cast<const uint32_t*>(st + 0xCC);
        if (cp_t1 == sc || cp_t2 == sc) return 1u;
        const int32_t idx_sc = (sc != 0u) ? cp_tag_to_idx[sc] : 0;
        if (sc != 0u) {
            if ((cp_t1 != 0u && cp_idx_t1 == idx_sc) || (cp_t2 != 0u && cp_idx_t2 == idx_sc)) {
                return 1u;
            }
            if (static_cast<uint32_t>(idx_sc) < StatePathTls::kCtrlStampCap) {
                const uint32_t ent = tls.ctrl_stamp[static_cast<uint32_t>(idx_sc)];
                if ((ent & ~3u) == cp_gen) {
                    ++local_memo_hits;
                    return static_cast<uint8_t>(ent & 1u);
                }
            }
        }
        uint8_t pass = 1u;
        const uint8_t* const r1 = cp_rels1[idx_sc];
        const uint8_t* const r2 = cp_rels2[idx_sc];
        if (!r1 || !r2) {
            pass = 0u;
        } else {
            const uint8_t* const w1 = *reinterpret_cast<const uint8_t* const*>(r1 + 0x2E8);
            if (w1 && w1[0x49] == 0u) {
                pass = 0u;
            } else {
                const uint8_t* const w2 = *reinterpret_cast<const uint8_t* const*>(r2 + 0x2E8);
                if ((w2 && w2[0x49] == 0u) || *reinterpret_cast<const uint64_t*>(r2 + 0x2F8) != 0ULL) {
                    pass = 0u;
                }
            }
        }
        if (sc != 0u && static_cast<uint32_t>(idx_sc) < StatePathTls::kCtrlStampCap) {
            tls.ctrl_stamp[static_cast<uint32_t>(idx_sc)] = cp_gen | static_cast<uint32_t>(pass);
        }
        return pass;
    };

    if (use_inline_can_pass) {
        const auto* const ctx_b = reinterpret_cast<const uint8_t*>(pred_ctx);
        cp_t1 = *reinterpret_cast<const uint32_t*>(ctx_b + 0x30);
        cp_t2 = *reinterpret_cast<const uint32_t*>(ctx_b + 0x34);
        cp_tag_to_idx = *reinterpret_cast<const int32_t* const*>(gs + g_off_gs_tag_to_idx);
        const uint8_t* const* const countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);
        cp_idx_t1 = (cp_t1 != 0u) ? cp_tag_to_idx[cp_t1] : 0;
        cp_idx_t2 = (cp_t2 != 0u) ? cp_tag_to_idx[cp_t2] : 0;
        const uint8_t* const c1 = countries[cp_idx_t1];
        const uint8_t* const c2 = countries[cp_idx_t2];
        cp_rels1 = *reinterpret_cast<const uint8_t* const* const*>((*reinterpret_cast<const uint8_t* const*>(c1 + 0xF88)) + 8);
        cp_rels2 = *reinterpret_cast<const uint8_t* const* const*>((*reinterpret_cast<const uint8_t* const*>(c2 + 0xF88)) + 8);
        cp_gen   = tls.NextCtrlGen();

        if (!target_in_starts && !inline_can_pass(target_state)) {
            IncE3SpTgtRejects();
            return 0u;
        }
    }

    if (max_state_id > tls.node_cap) {
        if (!tls.GrowNodes(max_state_id)) {
            return g_orig_find_state_path(alloc_slot, starts_arr, target_state, out_path, max_state_id, max_depth, pred_ctx, edge_pred);
        }
    }
    if (tls.heap_cap < n_starts + 64) {
        if (!tls.GrowHeap(n_starts + 64)) {
            return g_orig_find_state_path(alloc_slot, starts_arr, target_state, out_path, max_state_id, max_depth, pred_ctx, edge_pred);
        }
    }

    const uint32_t cur_gen = tls.NextGen();
    StatePathNode40* const nodes = tls.nodes;
    uint32_t* const node_gen     = tls.node_gen;
    uint32_t* const vis_gen      = tls.vis_gen;

    const int32_t map_w             = *reinterpret_cast<const int32_t*>((*g_dijk_sea_dist_ptr) + 0x40);
    const int32_t half_w            = map_w / 2;
    const int32_t neg_half_w        = -half_w;

    const uint8_t* const tgt_def = *reinterpret_cast<const uint8_t* const*>(target_state + 0x30);
    const int32_t tgt_x          = *reinterpret_cast<const int32_t*>(tgt_def + 0x148);
    const int32_t tgt_y          = *reinterpret_cast<const int32_t*>(tgt_def + 0x14C);
    const int32_t depth_lim      = (max_depth > 0) ? max_depth : 0x7FFFFFFF;

    int32_t heap_sz = 0;
    for (int32_t i = 0; i < n_starts; ++i) {
        const uint8_t* const s = st_begin[i];
        const int32_t sid = *reinterpret_cast<const int32_t*>(s + 0x58);
        if (use_comp && sid >= 0 && sid < states_cnt &&
            tls.land_comp[static_cast<size_t>(sid)] != tgt_comp) {
            continue;
        }
        vis_gen[sid]  = cur_gen;
        node_gen[sid] = cur_gen;
        nodes[sid].f      = 0;
        nodes[sid].g      = 0;
        nodes[sid].state  = s;
        nodes[sid].parent = nullptr;
        nodes[sid].depth  = 0;

        if (heap_sz >= tls.heap_cap && !tls.GrowHeap(heap_sz + 1)) {
            return g_orig_find_state_path(alloc_slot, starts_arr, target_state, out_path, max_state_id, max_depth, pred_ctx, edge_pred);
        }
        StateHeapEntry16* const h = tls.heap;
        int32_t cur = heap_sz++;
        h[cur].f  = 0;
        h[cur].id = sid;
        while (cur > 0) {
            const int32_t par = (cur - 1) >> 1;
            if (h[par].f < h[cur].f) break;
            const StateHeapEntry16 tmp = h[cur];
            h[cur] = h[par];
            h[par] = tmp;
            cur = par;
        }
    }

    constexpr int64_t kInfCost = 0x53E2D620FB40LL;
    while (heap_sz > 0) {
        StateHeapEntry16* const h = tls.heap;
        const int32_t cur_id = h[0].id;
        --heap_sz;
        if (heap_sz > 0) {
            const StateHeapEntry16 hole = h[heap_sz];
            const int64_t hf = hole.f;
            int32_t p = 0;
            for (;;) {
                const int32_t l = (p << 1) + 1;
                if (l >= heap_sz) break;
                const int32_t r = l + 1;
                const int64_t lf = h[l].f;
                if (r < heap_sz) {
                    const int64_t rf = h[r].f;
                    if (hf < lf && hf < rf) break;
                    const int32_t best = (lf < rf) ? l : r;
                    h[p] = h[best];
                    p = best;
                } else {
                    if (hf < lf) break;
                    h[p] = h[l];
                    p = l;
                    break;
                }
            }
            h[p] = hole;
        }

        StatePathNode40* const cur_node = &nodes[cur_id];
        const uint8_t* const cur_state  = cur_node->state;
        if (!cur_state) continue;
        if (cur_state == target_state) {
            if (local_memo_hits) g_e3_sp_memo_hits.fetch_add(local_memo_hits, std::memory_order_relaxed);
            if (out_path) g_state_path_recon(cur_node, out_path, 1);
            return 1u;
        }
        if (cur_node->depth >= depth_lim) continue;

        vis_gen[cur_id] = cur_gen;
        const uint8_t* const cur_def  = *reinterpret_cast<const uint8_t* const*>(cur_state + 0x30);
        const int32_t deg             = *reinterpret_cast<const int32_t*>(cur_def + 0x11C);
        const int32_t* const neigh_id = *reinterpret_cast<const int32_t* const*>(cur_def + 0x110);
        const int64_t g_next          = cur_node->g + 100000LL;
        const int32_t depth_next      = cur_node->depth + 1;

        for (int32_t e = 0; e < deg; ++e) {
            const int32_t nid = neigh_id[e];
            const uint8_t* const next_st = (nid >= 1 && nid < states_cnt) ? states_pt[nid] : nullptr;
            if (!next_st) continue;
            const int32_t vid = *reinterpret_cast<const int32_t*>(next_st + 0x58);
            if (vis_gen[vid] == cur_gen) continue;
            if (use_inline_can_pass) {
                if (!inline_can_pass(next_st)) continue;
            } else {
                if (!edge_pred(cur_state, next_st, pred_ctx)) continue;
            }

            StatePathNode40* const vn = &nodes[vid];
            const bool is_new = (node_gen[vid] != cur_gen) || (vn->state == nullptr);
            const int64_t old_g = is_new ? kInfCost : vn->g;
            if (g_next >= old_g) continue;

            int64_t h_val;
            if (is_new) {
                const uint8_t* const ndef = *reinterpret_cast<const uint8_t* const*>(next_st + 0x30);
                int32_t dx = tgt_x - *reinterpret_cast<const int32_t*>(ndef + 0x148);
                int32_t dy = tgt_y - *reinterpret_cast<const int32_t*>(ndef + 0x14C);
                if (dx < neg_half_w) dx += map_w;
                if (dx > half_w)     dx -= map_w;
                const int32_t d2 = dx * dx + dy * dy;
                h_val = static_cast<int64_t>(ExactISqrt32(d2)) * 100000LL;
            } else {
                h_val = vn->f - old_g;
            }

            const int64_t f_new = g_next + h_val;
            node_gen[vid] = cur_gen;
            vn->f      = f_new;
            vn->g      = g_next;
            vn->state  = next_st;
            vn->parent = cur_node;
            vn->depth  = depth_next;

            if (heap_sz >= tls.heap_cap && !tls.GrowHeap(heap_sz + 1)) {
                return g_orig_find_state_path(alloc_slot, starts_arr, target_state, out_path, max_state_id, max_depth, pred_ctx, edge_pred);
            }
            StateHeapEntry16* const hp = tls.heap;
            int32_t pos = heap_sz++;
            hp[pos].f  = f_new;
            hp[pos].id = vid;
            while (pos > 0) {
                const int32_t par = (pos - 1) >> 1;
                if (hp[par].f < hp[pos].f) break;
                const StateHeapEntry16 tmp = hp[pos];
                hp[pos] = hp[par];
                hp[par] = tmp;
                pos = par;
            }
        }
    }
    if (local_memo_hits) g_e3_sp_memo_hits.fetch_add(local_memo_hits, std::memory_order_relaxed);
    return 0u;
}

struct OverlordPair16 {
    const uint8_t* country;
    int32_t        tag;
    uint32_t       pad;
};
static_assert(sizeof(OverlordPair16) == 16);

using FnFindOverlord = OverlordPair16*(__fastcall*)(OverlordPair16* out, const uint8_t* country_a, const int32_t* tag_b_ptr);
using FnIsAlliedSlow = uint8_t(__fastcall*)(const uint8_t* country, const int32_t* tag_with_idx, uint8_t r8, uint8_t r9);

FnFindOverlord g_orig_find_war_overlord  = nullptr;
FnFindOverlord g_orig_find_ally_overlord = nullptr;
FnIsAlliedSlow g_is_allied_slow          = nullptr;

static __forceinline int32_t InlineTagIdxSafe(uint32_t raw_tag) noexcept {
    if (raw_tag == 0u) return 0;
    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t* const tbl = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    return static_cast<int32_t>(tbl[raw_tag]);
}

static __forceinline const uint8_t* InlineTagToCountry(uint32_t raw_tag) noexcept {
    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t idx = (raw_tag != 0u)
        ? (*reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx))[raw_tag]
        : 0u;
    return (*reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries))[idx];
}

OverlordPair16* __fastcall DetourFindWarOverlord(
    OverlordPair16* out, const uint8_t* country_a, const int32_t* tag_b_ptr) noexcept {
    int32_t chain[64];
    int32_t n = 0;
    int32_t cur_tag = *tag_b_ptr;
    for (;;) {
        if (n < 64) chain[n++] = cur_tag;
        else return g_orig_find_war_overlord(out, country_a, tag_b_ptr);
        const uint8_t* const c   = InlineTagToCountry(static_cast<uint32_t>(cur_tag));
        const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(c + 0xF88);
        cur_tag = *reinterpret_cast<const int32_t*>(dip + 0x188);
        if (cur_tag <= 0) break;
    }

    const uint8_t* cur_c = country_a;
    for (;;) {
        for (int32_t i = 0; i < n; ++i) {
            int32_t twi[2];
            twi[0] = chain[i];
            twi[1] = InlineTagIdxSafe(static_cast<uint32_t>(chain[i]));
            if (DetourIsAtWarWith(cur_c, reinterpret_cast<const uint32_t*>(twi))) {
                out->country = cur_c;
                out->tag     = chain[i];
                out->pad     = 0u;
                return out;
            }
        }
        const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(cur_c + 0xF88);
        const int32_t ov = *reinterpret_cast<const int32_t*>(dip + 0x188);
        if (ov <= 0) break;
        cur_c = InlineTagToCountry(static_cast<uint32_t>(ov));
    }
    out->country = nullptr;
    out->tag     = 0;
    out->pad     = 0u;
    return out;
}

OverlordPair16* __fastcall DetourFindAllyOverlord(
    OverlordPair16* out, const uint8_t* country_a, const int32_t* tag_b_ptr) noexcept {
    int32_t chain[64];
    int32_t n = 0;
    int32_t cur_tag = *tag_b_ptr;
    for (;;) {
        if (n < 64) chain[n++] = cur_tag;
        else return g_orig_find_ally_overlord(out, country_a, tag_b_ptr);
        const uint8_t* const c   = InlineTagToCountry(static_cast<uint32_t>(cur_tag));
        const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(c + 0xF88);
        cur_tag = *reinterpret_cast<const int32_t*>(dip + 0x188);
        if (cur_tag <= 0) break;
    }

    const uint8_t* cur_c = country_a;
    for (;;) {
        const uint32_t c_tag = *reinterpret_cast<const uint32_t*>(cur_c + 8);
        const int32_t  c_idx = (c_tag != 0u) ? InlineTagIdxSafe(c_tag) : 0;
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t bt = static_cast<uint32_t>(chain[i]);
            const int32_t  bi = InlineTagIdxSafe(bt);
            bool allied = (bt == c_tag) || (bt != 0u && c_tag != 0u && bi == c_idx);
            if (!allied) {
                int32_t twi[2]{chain[i], bi};
                allied = (g_is_allied_slow(cur_c, twi, 1u, 0u) != 0u);
            }
            if (allied) {
                out->country = cur_c;
                out->tag     = chain[i];
                out->pad     = 0u;
                return out;
            }
        }
        const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(cur_c + 0xF88);
        const int32_t ov = *reinterpret_cast<const int32_t*>(dip + 0x188);
        if (ov <= 0) break;
        cur_c = InlineTagToCountry(static_cast<uint32_t>(ov));
    }
    out->country = nullptr;
    out->tag     = 0;
    out->pad     = 0u;
    return out;
}

using FnBSearch40 = const uint8_t*(__fastcall*)(const uint8_t* arr_hdr, const int32_t* key);
FnBSearch40 g_orig_bsearch40 = nullptr;

static __forceinline uint64_t PackSignedPair64(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a) ^ 0x80000000u) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b) ^ 0x80000000u);
}

const uint8_t* __fastcall DetourBSearch40(const uint8_t* arr_hdr, const int32_t* key) noexcept {
    const uint8_t* base = *reinterpret_cast<const uint8_t* const*>(arr_hdr);
    const int32_t  n    = *reinterpret_cast<const int32_t*>(arr_hdr + 0x0C);
    const uint8_t* const end = base + static_cast<ptrdiff_t>(n) * 40;
    if (n <= 0) return end;

    const uint64_t target = PackSignedPair64(key[0], key[1]);
    size_t len = static_cast<size_t>(n);
    while (len > 0u) {
        const size_t half = len >> 1;
        const uint8_t* const mid = base + half * 40u;
        const uint64_t mk = PackSignedPair64(
            *reinterpret_cast<const int32_t*>(mid),
            *reinterpret_cast<const int32_t*>(mid + 4));
        const bool less = (mk < target);
        base = less ? (mid + 40u) : base;
        len  = less ? (len - half - 1u) : half;
    }
    if (base != end) {
        const uint64_t bk = PackSignedPair64(
            *reinterpret_cast<const int32_t*>(base),
            *reinterpret_cast<const int32_t*>(base + 4));
        if (bk == target) return base;
    }
    return end;
}

using FnSupplyMotorReq = void(__fastcall*)(uint8_t* self, const uint8_t* arg2);
FnSupplyMotorReq g_orig_supply_motor_req = nullptr;

void __fastcall DetourSupplyMotorReq(uint8_t* self, const uint8_t* arg2) noexcept {
    const uint8_t* const r15 = *reinterpret_cast<const uint8_t* const*>(arg2 + 0x78);
    *reinterpret_cast<int64_t*>(self + 0x130) = 0;

    const uint8_t* const gs = *g_gamestate_slot;
    using FnGetProvArr = const uint8_t* const* const*(__fastcall*)(const void*);
    const void* const gs8  = gs + 8;
    const auto vfn = (*reinterpret_cast<const FnGetProvArr* const*>(gs8))[2];
    const uint8_t* const* const prov_ptrs = *vfn(gs8);

    const uint8_t* const sup_sys = *reinterpret_cast<const uint8_t* const*>(gs + 0x3D8);
    const uint32_t target_tag    = *reinterpret_cast<const uint32_t*>(r15 + 8);
    const int32_t  target_idx    = InlineTagIdxSafe(target_tag);

    const uint8_t* const arr40   = *reinterpret_cast<const uint8_t* const*>(sup_sys + 0x40);
    const uint8_t* const row40   = arr40 + static_cast<ptrdiff_t>(target_idx) * 0x78;
    const uint32_t* const tags_p = *reinterpret_cast<const uint32_t* const*>(row40 + 0x58);
    const int32_t  tags_n        = *reinterpret_cast<const int32_t*>(row40 + 0x64);
    const uint8_t* const* const arr108 = *reinterpret_cast<const uint8_t* const* const*>(sup_sys + 0x108);

    int64_t total_req = 0;
    for (int32_t ti = 0; ti < tags_n; ++ti) {
        const uint32_t raw_t = tags_p[ti];
        const int32_t  tidx  = InlineTagIdxSafe(raw_t);
        const uint8_t* const ctry = (*reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries))[tidx];
        const uint32_t c_tag = *reinterpret_cast<const uint32_t*>(ctry + 8);
        const int32_t  c_idx = (c_tag == raw_t) ? tidx : InlineTagIdxSafe(c_tag);

        const uint8_t* const node108 = arr108[tidx];
        const uint8_t* const node80  = *reinterpret_cast<const uint8_t* const*>(node108 + 0x80);
        const uint8_t* const items   = *reinterpret_cast<const uint8_t* const*>(node80 + 0xB8);
        const int32_t  n_items       = *reinterpret_cast<const int32_t*>(node80 + 0xC4);
        const uint8_t* const bs_hdr  = node108 + 0x188;
        const uint8_t* const bs_data = *reinterpret_cast<const uint8_t* const*>(bs_hdr);
        const int32_t  bs_n          = *reinterpret_cast<const int32_t*>(bs_hdr + 0x0C);
        const uint8_t* const bs_end  = bs_data + static_cast<ptrdiff_t>(bs_n) * 40;

        for (int32_t k = 0; k < n_items; ++k) {
            const uint8_t* const it = items + static_cast<ptrdiff_t>(k) * 0xE8;
            const uint32_t typ = *reinterpret_cast<const uint32_t*>(it + 8);
            if (typ - 2u > 1u) continue;

            const int32_t  prov_id  = *reinterpret_cast<const int32_t*>(it + 4);
            const uint32_t prov_tag = *reinterpret_cast<const uint32_t*>(prov_ptrs[prov_id] + 0x188);
            if (prov_tag != c_tag) {
                if (prov_tag == 0u || c_tag == 0u || InlineTagIdxSafe(prov_tag) != c_idx) continue;
            }

            uint8_t flag_byte = 0u;
            int32_t bkey[2]{prov_id, static_cast<int32_t>(typ)};
            const uint8_t* const hit = DetourBSearch40(bs_hdr, bkey);
            if (hit != bs_end) {
                const uint8_t* const sub_hdr = hit + 0x10;
                const uint8_t* base8 = *reinterpret_cast<const uint8_t* const*>(sub_hdr);
                const int32_t  n8    = *reinterpret_cast<const int32_t*>(sub_hdr + 0x0C);
                const uint8_t* const end8 = base8 + static_cast<ptrdiff_t>(n8) * 8;
                size_t len8 = static_cast<size_t>(n8);
                while (len8 > 0u) {
                    const size_t half = len8 >> 1;
                    const uint8_t* const mid = base8 + half * 8u;
                    const uint32_t mt = *reinterpret_cast<const uint32_t*>(mid);
                    const bool less = (mt != target_tag) && (InlineTagIdxSafe(mt) < target_idx);
                    base8 = less ? (mid + 8u) : base8;
                    len8  = less ? (len8 - half - 1u) : half;
                }
                if (base8 != end8) {
                    const uint32_t bt = *reinterpret_cast<const uint32_t*>(base8);
                    if (bt == target_tag || target_idx >= InlineTagIdxSafe(bt)) {
                        flag_byte = base8[4];
                    }
                }
            }

            int64_t mf = 0;
            DetourSupplyMotorFactor(it + 0x60, &mf, target_tag, flag_byte);
            total_req += mf;
        }
    }

    *reinterpret_cast<int64_t*>(self + 0x130) = total_req;
    const int64_t cap = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(arg2 + 0x138)) * 100000LL;
    int64_t ratio;
    if (total_req == 0) {
        ratio = 100000LL;
    } else if (cap <= static_cast<int64_t>(0x8000000000000001ULL)) {
        ratio = -1LL;
    } else {
        ratio = (cap * 100000LL) / total_req;
    }
    *reinterpret_cast<int64_t*>(self + 0x138) = (ratio < 100000LL) ? ratio : 100000LL;
}

using FnAirBaseUpdate = void(__fastcall*)(uint8_t* airbase, const uint8_t* arg2, int64_t cap_arg);
using FnAirWingCheck  = uint8_t(__fastcall*)(const uint8_t* ptr);
using FnAirWingStat   = int64_t*(__fastcall*)(const uint8_t* wing, int64_t* out, uint32_t zero);

FnAirBaseUpdate        g_orig_airbase_update = nullptr;
FnAirWingCheck         g_air_wing_check1     = nullptr;
FnAirWingCheck         g_air_wing_check2     = nullptr;
FnAirWingCheck         g_air_wing_check3     = nullptr;
FnAirWingStat          g_air_wing_stat       = nullptr;
const int64_t* const*  g_air_table_slot      = nullptr;
const int64_t*         g_air_mult_ptr        = nullptr;
uint32_t               g_off_airwing_supply  = 0x5B8u;

void __fastcall DetourAirBaseUpdate(uint8_t* airbase, const uint8_t* arg2, int64_t cap_arg) noexcept {
    *reinterpret_cast<int64_t*>(airbase + 0xE0) = 0;
    *reinterpret_cast<int64_t*>(airbase + 0xE8) = 0;

    const uint32_t tag  = *reinterpret_cast<const uint32_t*>(airbase + 0xB0);
    const int32_t  tidx = InlineTagIdxSafe(tag);
    const uint8_t* const* const arr30 = *reinterpret_cast<const uint8_t* const* const*>(arg2 + 0x30);
    const uint8_t* const ctry_dat = arr30[tidx];
    if (!ctry_dat || *reinterpret_cast<const int64_t*>(ctry_dat + 0xD0) <= 0) {
        *reinterpret_cast<int64_t*>(airbase + 0xD8) = 0;
        return;
    }
    const uint8_t* const p68 = *reinterpret_cast<const uint8_t* const*>(arg2 + 0x68);
    if (p68 && p68[0x864] != 0u) {
        *reinterpret_cast<int64_t*>(airbase + 0xD8) = 0;
        return;
    }

    *reinterpret_cast<int64_t*>(airbase + 0xD8) = cap_arg;
    const uint8_t* const* const grps = *reinterpret_cast<const uint8_t* const* const*>(airbase + 0xB8);
    const int32_t n_grps = *reinterpret_cast<const int32_t*>(airbase + 0xC4);
    if (n_grps <= 0) return;

    const int64_t* const air_tbl = *g_air_table_slot;
    const int64_t air_mult       = *g_air_mult_ptr;
    int64_t sum_e0 = 0;
    int64_t sum_e8 = 0;

    for (int32_t gi = 0; gi < n_grps; ++gi) {
        const uint8_t* const grp = grps[gi];
        const uint8_t* const* const wings = *reinterpret_cast<const uint8_t* const* const*>(grp + 0x28);
        const int32_t n_wings = *reinterpret_cast<const int32_t*>(grp + 0x34);
        for (int32_t wi = 0; wi < n_wings; ++wi) {
            const uint8_t* const w = wings[wi];
            const uint32_t a4 = *reinterpret_cast<const uint32_t*>(w + 0xA4);
            int32_t  count_e0;
            uint32_t mission_bits;
            if (a4 != 0u) {
                count_e0     = *reinterpret_cast<const int32_t*>(w + 0x170);
                mission_bits = a4;
            } else {
                const uint32_t flags = *reinterpret_cast<const uint32_t*>(w + 0xA0);
                if (((flags >> 11) & 1u) == 0u) continue;
                if (w[0x79] != 0u) continue;
                if (*reinterpret_cast<const int32_t*>(w + 0x64) < *reinterpret_cast<const int32_t*>(w + 0x60)) continue;
                if (g_air_wing_check1(w + 0x48) != 0u) continue;
                if (g_air_wing_check2(w + 0x90) == 0u) continue;
                if (g_air_wing_check3(w + 0x90) == 0u) continue;
                count_e0     = *reinterpret_cast<const int32_t*>(w + 0x7C);
                mission_bits = 0x800u;
            }

            unsigned long bsr_idx = 0;
            if (mission_bits != 0u) _BitScanReverse(&bsr_idx, mission_bits);
            const int64_t tbl_val = air_tbl[bsr_idx];
            int64_t stat_val = 0;
            g_air_wing_stat(w, &stat_val, 0u);
            const int64_t t1 = (static_cast<int64_t>(count_e0) * stat_val * air_mult) / 100000LL;
            sum_e0 += (t1 * tbl_val) / 100000LL;

            const int64_t w7c = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(w + 0x7C));
            const int64_t w5b = *reinterpret_cast<const int64_t*>(w + g_off_airwing_supply);
            sum_e8 += ((w7c * w5b) * 100000LL) / 100000LL;
        }
    }

    *reinterpret_cast<int64_t*>(airbase + 0xE0) = sum_e0;
    *reinterpret_cast<int64_t*>(airbase + 0xE8) = sum_e8;
}

using FnStateTradeSync  = void(__fastcall*)(uint8_t* self);
using FnHoi4OpNew       = void*(__fastcall*)(size_t sz);
using FnTradeItemCtor   = uint8_t*(__fastcall*)(void* mem, const uint32_t* tag_ptr, const uint8_t* state);
using FnTradeEntryDtor  = void(__fastcall*)(void* entry);
using FnTradeArrErase   = void(__fastcall*)(void* arr, int32_t idx);

FnStateTradeSync g_orig_state_trade_sync = nullptr;
FnHoi4OpNew      g_hoi4_op_new           = nullptr;
FnTradeItemCtor  g_trade_item_ctor       = nullptr;
FnTradeEntryDtor g_trade_entry_dtor      = nullptr;
FnTradeArrErase  g_trade_arr_erase       = nullptr;

struct StateTradeSyncTls {
    uint32_t*       seen_gen = nullptr;
    const uint8_t** seen_ptr = nullptr;
    int32_t         cap      = 0;
    uint32_t        gen      = 0;

    ~StateTradeSyncTls() {
        std::free(seen_gen);
        std::free(seen_ptr);
    }

    __declspec(noinline) bool EnsureCap(int32_t need) noexcept {
        if (need <= cap) return true;
        if (need > 65536) return false;
        int32_t nc = (cap > 0) ? cap : 2048;
        while (nc < need) nc <<= 1;
        if (nc > 65536) nc = 65536;
        auto* ng = static_cast<uint32_t*>(std::calloc(static_cast<size_t>(nc), sizeof(uint32_t)));
        auto* np = static_cast<const uint8_t**>(std::malloc(static_cast<size_t>(nc) * sizeof(const uint8_t*)));
        if (!ng || !np) {
            std::free(ng);
            std::free(np);
            return false;
        }
        if (cap > 0) {
            std::memcpy(ng, seen_gen, static_cast<size_t>(cap) * sizeof(uint32_t));
            std::memcpy(np, seen_ptr, static_cast<size_t>(cap) * sizeof(const uint8_t*));
        }
        std::free(seen_gen);
        std::free(seen_ptr);
        seen_gen = ng;
        seen_ptr = np;
        cap      = nc;
        return true;
    }

    __forceinline uint32_t NextGen() noexcept {
        if (++gen == 0u) {
            if (cap > 0) std::memset(seen_gen, 0, static_cast<size_t>(cap) * sizeof(uint32_t));
            gen = 1u;
        }
        return gen;
    }
};

thread_local StateTradeSyncTls t_state_trade_tls;

static __forceinline bool IsStateTradeEligible(const uint8_t* st) noexcept {
    const uint8_t* const st_def = *reinterpret_cast<const uint8_t* const*>(st + 0x30);
    if (*reinterpret_cast<const int32_t*>(st_def + 0x104) > 0 || st[0x1B4] != 0u) {
        return true;
    }
    const int32_t rcnt = *reinterpret_cast<const int32_t*>(st + 0x1CC);
    if (rcnt > 0) {
        const uint8_t* const rptr = *reinterpret_cast<const uint8_t* const*>(st + 0x1C0);
        for (int32_t r = 0; r < rcnt; ++r) {
            if (*reinterpret_cast<const int64_t*>(rptr + static_cast<ptrdiff_t>(r) * 16) > 0) {
                return true;
            }
        }
    }
    return (DetourHasActiveResItem(st) != 0u);
}

static __forceinline void AppendStateTradeItem710(uint8_t* self, const uint8_t* st) noexcept {
    void* const mem = g_hoi4_op_new(0x3F8u);
    uint8_t* const new_item = mem
        ? g_trade_item_ctor(mem, reinterpret_cast<const uint32_t*>(self + 0x20), st)
        : nullptr;

    int32_t sz71c  = *reinterpret_cast<int32_t*>(self + 0x71C);
    int32_t cap718 = *reinterpret_cast<int32_t*>(self + 0x718);
    if (sz71c == cap718) {
        int32_t ncap = static_cast<int32_t>(static_cast<float>(cap718) * 1.5f);
        if (sz71c + 1 > ncap) ncap = sz71c + 1;
        void* const alloc = *reinterpret_cast<void**>(self + 0x720);
        using FnAlloc = void*(__fastcall*)(void*, size_t, size_t);
        using FnFree  = void(__fastcall*)(void*, void*);
        void** const vtbl = *reinterpret_cast<void***>(alloc);
        auto** const nbuf = static_cast<uint8_t**>(reinterpret_cast<FnAlloc>(vtbl[1])(alloc, static_cast<size_t>(ncap) * 8u, 8u));
        auto** const obuf = *reinterpret_cast<uint8_t***>(self + 0x710);
        nbuf[sz71c] = new_item;
        if (sz71c > 0) std::memcpy(nbuf, obuf, static_cast<size_t>(sz71c) * 8u);
        *reinterpret_cast<int32_t*>(self + 0x71C) = 0;
        reinterpret_cast<FnFree>(vtbl[2])(alloc, obuf);
        *reinterpret_cast<uint8_t***>(self + 0x710) = nbuf;
        *reinterpret_cast<int32_t*>(self + 0x718)   = ncap;
        *reinterpret_cast<int32_t*>(self + 0x71C)   = sz71c + 1;
    } else {
        (*reinterpret_cast<uint8_t***>(self + 0x710))[sz71c] = new_item;
        *reinterpret_cast<int32_t*>(self + 0x71C) = sz71c + 1;
    }
}

__declspec(noinline) void StateTradeSyncAddFallback(
    uint8_t* self, const uint8_t* const* c_states, int32_t n_states) noexcept {
    const int32_t cur_71c = *reinterpret_cast<const int32_t*>(self + 0x71C);
    const bool use_hash   = (cur_71c >= 12 && cur_71c + n_states <= 640);
    const uint8_t* ht[1024];
    constexpr uint32_t kHtMask = 1023u;
    if (use_hash) {
        std::memset(ht, 0, sizeof(ht));
        const uint8_t* const* const arr710 = *reinterpret_cast<const uint8_t* const* const*>(self + 0x710);
        for (int32_t k = 0; k < cur_71c; ++k) {
            const uint8_t* const key = *reinterpret_cast<const uint8_t* const*>(arr710[k] + 0x80);
            uint32_t slot = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(key) * 0x9E3779B97F4A7C15ULL) >> 54) & kHtMask;
            while (ht[slot] && ht[slot] != key) slot = (slot + 1u) & kHtMask;
            ht[slot] = key;
        }
    }

    for (int32_t si = 0; si < n_states; ++si) {
        const uint8_t* const st = c_states[si];
        bool exists = false;
        if (use_hash) {
            uint32_t slot = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(st) * 0x9E3779B97F4A7C15ULL) >> 54) & kHtMask;
            while (ht[slot]) {
                if (ht[slot] == st) { exists = true; break; }
                slot = (slot + 1u) & kHtMask;
            }
        } else {
            const uint8_t* const* const arr710 = *reinterpret_cast<const uint8_t* const* const*>(self + 0x710);
            const int32_t c71c = *reinterpret_cast<const int32_t*>(self + 0x71C);
            for (int32_t k = 0; k < c71c; ++k) {
                if (*reinterpret_cast<const uint8_t* const*>(arr710[k] + 0x80) == st) {
                    exists = true;
                    break;
                }
            }
        }
        if (exists) continue;
        if (!IsStateTradeEligible(st)) continue;

        AppendStateTradeItem710(self, st);
        if (use_hash) {
            uint32_t slot = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(st) * 0x9E3779B97F4A7C15ULL) >> 54) & kHtMask;
            while (ht[slot] && ht[slot] != st) slot = (slot + 1u) & kHtMask;
            ht[slot] = st;
        }
    }
}

void __fastcall DetourStateTradeSync(uint8_t* self) noexcept {
    const uint32_t self_tag = *reinterpret_cast<const uint32_t*>(self + 0x20);
    const int32_t  self_idx = InlineTagIdxSafe(self_tag);
    const uint8_t* const gs = *g_gamestate_slot;
    const uint8_t* const country = (*reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries))[self_idx];
    const uint8_t* const dip     = *reinterpret_cast<const uint8_t* const*>(country + 0xF88);

    const uint32_t* const ban_tags = *reinterpret_cast<const uint32_t* const*>(dip + 0x98);
    const int32_t ban_cnt          = *reinterpret_cast<const int32_t*>(dip + 0xA4);
    for (int32_t i = 0; i < *reinterpret_cast<const int32_t*>(self + 0x7C4); ++i) {
        uint8_t* const arr7b8 = *reinterpret_cast<uint8_t**>(self + 0x7B8);
        uint8_t* const entry  = arr7b8 + static_cast<ptrdiff_t>(i) * 16;
        const uint8_t* const obj0   = *reinterpret_cast<const uint8_t* const*>(entry);
        const uint8_t* const st     = *reinterpret_cast<const uint8_t* const*>(obj0 + 0x80);
        const uint32_t ctrl_tag     = *reinterpret_cast<const uint32_t*>(st + 0xCC);
        const uint32_t entry_tag    = *reinterpret_cast<const uint32_t*>(entry + 8);
        bool remove = false;
        if (entry_tag != ctrl_tag) {
            if (entry_tag == 0u || ctrl_tag == 0u ||
                InlineTagIdxSafe(entry_tag) != InlineTagIdxSafe(ctrl_tag)) {
                remove = true;
            }
        }
        if (!remove && ban_cnt > 0) {
            const int32_t eidx = InlineTagIdxSafe(entry_tag);
            for (int32_t j = 0; j < ban_cnt; ++j) {
                const uint32_t bt = ban_tags[j];
                if (bt == entry_tag || (entry_tag != 0u && bt != 0u && InlineTagIdxSafe(bt) == eidx)) {
                    remove = true;
                    break;
                }
            }
        }
        if (remove) {
            g_trade_entry_dtor(entry);
            g_trade_arr_erase(self + 0x7B8, i);
            --i;
        }
    }

    const uint8_t* const* const c_states = *reinterpret_cast<const uint8_t* const* const*>(country + 0x460);
    const int32_t n_states               = *reinterpret_cast<const int32_t*>(country + 0x46C);
    if (n_states > 0) {
        if (!g_e3_state_trade_opt) {
            StateTradeSyncAddFallback(self, c_states, n_states);
        } else {
            StateTradeSyncTls& tls = t_state_trade_tls;
            const uint32_t cur_gen = tls.NextGen();
            const int32_t cur_71c  = *reinterpret_cast<const int32_t*>(self + 0x71C);
            const uint8_t* const* const arr710 = *reinterpret_cast<const uint8_t* const* const*>(self + 0x710);
            bool use_sid_set = true;
            for (int32_t k = 0; k < cur_71c; ++k) {
                const uint8_t* const key = *reinterpret_cast<const uint8_t* const*>(arr710[k] + 0x80);
                const int32_t sid = *reinterpret_cast<const int32_t*>(key + 0x58);
                if (sid < 0 || sid >= 65536 || (sid >= tls.cap && !tls.EnsureCap(sid + 1))) {
                    use_sid_set = false;
                    break;
                }
                if (tls.seen_gen[sid] == cur_gen && tls.seen_ptr[sid] != key) {
                    use_sid_set = false;
                    break;
                }
                tls.seen_gen[sid] = cur_gen;
                tls.seen_ptr[sid] = key;
            }
            if (!use_sid_set) {
                StateTradeSyncAddFallback(self, c_states, n_states);
            } else {
                uint32_t fast_skips = 0u;
                for (int32_t si = 0; si < n_states; ++si) {
                    const uint8_t* const st = c_states[si];
                    const int32_t sid = *reinterpret_cast<const int32_t*>(st + 0x58);
                    if (sid >= 0 && sid < tls.cap &&
                        tls.seen_gen[sid] == cur_gen && tls.seen_ptr[sid] == st) {
                        ++fast_skips;
                        continue;
                    }
                    if (!IsStateTradeEligible(st)) continue;

                    if (sid < 0 || sid >= 65536 || (sid >= tls.cap && !tls.EnsureCap(sid + 1)) ||
                        (tls.seen_gen[sid] == cur_gen && tls.seen_ptr[sid] != st)) {
                        const uint8_t* const* const a710 = *reinterpret_cast<const uint8_t* const* const*>(self + 0x710);
                        const int32_t c71c = *reinterpret_cast<const int32_t*>(self + 0x71C);
                        bool dup = false;
                        for (int32_t k = 0; k < c71c; ++k) {
                            if (*reinterpret_cast<const uint8_t* const*>(a710[k] + 0x80) == st) { dup = true; break; }
                        }
                        if (dup) continue;
                        AppendStateTradeItem710(self, st);
                    } else {
                        AppendStateTradeItem710(self, st);
                        tls.seen_gen[sid] = cur_gen;
                        tls.seen_ptr[sid] = st;
                    }
                }
                if (fast_skips) {
                    g_e3_sts_fast_hits.fetch_add(fast_skips, std::memory_order_relaxed);
                }
            }
        }
    }

    for (int32_t i = 0; i < *reinterpret_cast<const int32_t*>(self + 0x71C); ++i) {
        uint8_t** const arr710 = *reinterpret_cast<uint8_t***>(self + 0x710);
        uint8_t* const item    = arr710[i];
        const uint8_t* const st = *reinterpret_cast<const uint8_t* const*>(item + 0x80);
        const uint32_t ctrl_tag = *reinterpret_cast<const uint32_t*>(st + 0xCC);
        if (self_tag == ctrl_tag ||
            (self_tag != 0u && ctrl_tag != 0u && InlineTagIdxSafe(ctrl_tag) == self_idx)) {
            continue;
        }
        int32_t cnt = *reinterpret_cast<int32_t*>(self + 0x71C);
        arr710[i] = arr710[cnt - 1];
        if (cnt != 0) *reinterpret_cast<int32_t*>(self + 0x71C) = cnt - 1;
        using FnVirtDtor = void(__fastcall*)(void*, uint32_t);
        (*reinterpret_cast<FnVirtDtor* const*>(item))[0](item, 1u);
        --i;
    }
}

struct SortItem16 {
    uint16_t a;
    uint16_t b;
    uint32_t pad;
    int64_t  c;
};
static_assert(sizeof(SortItem16) == 16);

using FnSortItem16 = SortItem16*(__fastcall*)(SortItem16* first, SortItem16* last);
FnSortItem16 g_orig_sort_item16 = nullptr;

static __forceinline bool SortItem16Less(const SortItem16& x, const SortItem16& y) noexcept {
    const uint32_t kx = (static_cast<uint32_t>(x.a) << 16) | static_cast<uint32_t>(x.b);
    const uint32_t ky = (static_cast<uint32_t>(y.a) << 16) | static_cast<uint32_t>(y.b);
    return (kx != ky) ? (kx < ky) : (x.c < y.c);
}

struct Sort16Tls {
    SortItem16* buf = nullptr;
    size_t      cap = 0;
    ~Sort16Tls() { std::free(buf); }
};
thread_local Sort16Tls t_sort16_tls;

static __forceinline void InsertionSortItem16(SortItem16* first, SortItem16* last) noexcept {
    for (SortItem16* cur = first + 1; cur < last; ++cur) {
        const SortItem16 val = *cur;
        const __m128i v16    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur));
        if (SortItem16Less(val, *first)) {
            SortItem16* p = cur;
            do {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(p - 1)));
                --p;
            } while (p > first);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(first), v16);
        } else {
            SortItem16* hole = cur;
            SortItem16* prev = cur - 1;
            while (SortItem16Less(val, *prev)) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(hole),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev)));
                hole = prev;
                --prev;
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(hole), v16);
        }
    }
}

__declspec(noinline) SortItem16* StableMergeSortItem16(SortItem16* first, SortItem16* last, size_t n) noexcept {
    Sort16Tls& tls = t_sort16_tls;
    if (n > tls.cap) {
        size_t nc = (tls.cap > 0) ? tls.cap : 256u;
        while (nc < n) nc <<= 1;
        auto* nb = static_cast<SortItem16*>(std::malloc(nc * sizeof(SortItem16)));
        if (!nb) {
            InsertionSortItem16(first, last);
            return last;
        }
        std::free(tls.buf);
        tls.buf = nb;
        tls.cap = nc;
    }

    constexpr size_t kRun = 16u;
    for (size_t i = 0; i < n; i += kRun) {
        const size_t end = (i + kRun < n) ? (i + kRun) : n;
        InsertionSortItem16(first + i, first + end);
    }

    SortItem16* src = first;
    SortItem16* dst = tls.buf;
    for (size_t width = kRun; width < n; width <<= 1) {
        for (size_t lo = 0; lo < n; lo += (width << 1)) {
            const size_t mid = (lo + width < n) ? (lo + width) : n;
            const size_t hi  = (lo + (width << 1) < n) ? (lo + (width << 1)) : n;
            size_t i = lo, j = mid, k = lo;
            while (i < mid && j < hi) {
                if (SortItem16Less(src[j], src[i])) {
                    dst[k++] = src[j++];
                } else {
                    dst[k++] = src[i++];
                }
            }
            if (i < mid) std::memcpy(dst + k, src + i, (mid - i) * sizeof(SortItem16));
            else if (j < hi) std::memcpy(dst + k, src + j, (hi - j) * sizeof(SortItem16));
        }
        SortItem16* tmp = src;
        src = dst;
        dst = tmp;
    }
    if (src != first) {
        std::memcpy(first, src, n * sizeof(SortItem16));
    }
    return last;
}

SortItem16* __fastcall DetourSortItem16(SortItem16* first, SortItem16* last) noexcept {
    const ptrdiff_t n = last - first;
    if (n <= 1) return last;
    if (n <= 32) {
        InsertionSortItem16(first, last);
        return last;
    }
    return StableMergeSortItem16(first, last, static_cast<size_t>(n));
}

using FnFillU16 = void(__fastcall*)(uint16_t* first, uint16_t* last, const uint16_t* val_ptr);
FnFillU16 g_orig_fill_u16 = nullptr;

void __fastcall DetourFillU16(uint16_t* first, uint16_t* last, const uint16_t* val_ptr) noexcept {
    if (first >= last) return;
    const uint16_t v = *val_ptr;
    const size_t cnt = static_cast<size_t>(last - first);
    const uint8_t lo = static_cast<uint8_t>(v & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(v >> 8);
    if (lo == hi) {
        std::memset(first, lo, cnt * 2u);
        return;
    }
    const __m128i vv = _mm_set1_epi16(static_cast<short>(v));
    uint16_t* p = first;
    while (p + 32 <= last) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p),      vv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 8),  vv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 16), vv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 24), vv);
        p += 32;
    }
    while (p + 8 <= last) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), vv);
        p += 8;
    }
    while (p < last) {
        *p++ = v;
    }
}

using FnRingBufAccum64 = void(__fastcall*)(uint8_t* dst_arr, const uint8_t* ring, uint8_t include_cur);
FnRingBufAccum64 g_orig_ringbuf_accum64 = nullptr;

static __forceinline void AccumClamp64Row(int64_t* __restrict dst, const int64_t* __restrict src, int32_t m) noexcept {
    constexpr int64_t kMax64 =  0x53E2D620FB40LL;
    constexpr int64_t kMin64 = -0x53E2D620FB40LL;
    int32_t k = 0;
    for (; k + 1 < m; k += 2) {
        int64_t s0 = dst[k]     + src[k];
        int64_t s1 = dst[k + 1] + src[k + 1];
        if (s0 > kMax64) s0 = kMax64; else if (s0 < kMin64) s0 = kMin64;
        if (s1 > kMax64) s1 = kMax64; else if (s1 < kMin64) s1 = kMin64;
        dst[k]     = s0;
        dst[k + 1] = s1;
    }
    if (k < m) {
        int64_t s0 = dst[k] + src[k];
        if (s0 > kMax64) s0 = kMax64; else if (s0 < kMin64) s0 = kMin64;
        dst[k] = s0;
    }
}

void __fastcall DetourRingBufAccum64(uint8_t* dst_arr, const uint8_t* ring, uint8_t include_cur) noexcept {
    const uint8_t full   = ring[0x28];
    const int32_t cap    = *reinterpret_cast<const int32_t*>(ring + 0x20);
    const int32_t head   = *reinterpret_cast<const int32_t*>(ring + 0x24);
    const int32_t n_rows = full ? cap : head;
    int64_t* const dst   = *reinterpret_cast<int64_t**>(dst_arr);
    const int32_t m      = *reinterpret_cast<const int32_t*>(dst_arr + 0x0C);
    const uint8_t* const cur_row = *reinterpret_cast<const uint8_t* const*>(ring + 0x30);
    bool seen_cur = false;

    if (n_rows > 0) {
        const uint8_t* const* const rows = *reinterpret_cast<const uint8_t* const* const*>(ring + 0x08);
        int32_t idx = full ? (head % cap) : 0;
        for (int32_t i = 0; i < n_rows; ++i) {
            const uint8_t* const row = rows[idx];
            if (++idx == cap) idx = 0;
            if (row == cur_row) seen_cur = true;
            if (m > 0) {
                AccumClamp64Row(dst, *reinterpret_cast<const int64_t* const*>(row), m);
            }
        }
    }
    if (include_cur && !seen_cur && m > 0) {
        AccumClamp64Row(dst, *reinterpret_cast<const int64_t* const*>(cur_row), m);
    }
}

using FnGaussMulLeaf = int64_t*(__fastcall*)(
    const uint8_t* self, int64_t* out, const void* a3, const uint8_t* item);
FnGaussMulLeaf g_orig_gauss_mul_leaf = nullptr;

struct GaussNeg100kCache {
    int64_t a   = 0;
    int64_t b   = 0;
    int64_t c   = 0;
    int64_t val = 0;
    uint8_t ok  = 0;
};
thread_local GaussNeg100kCache t_gauss_neg100k;

int64_t* __fastcall DetourGaussMulLeaf(
    const uint8_t* self, int64_t* out, const void* /*a3*/, const uint8_t* item) noexcept {
    const int64_t ga = *g_gauss_a_ptr;
    const int64_t gb = *g_gauss_b_ptr;
    const int64_t gc = *g_gauss_c_ptr;
    GaussNeg100kCache& c = t_gauss_neg100k;
    int64_t g;
    if (c.ok && c.a == ga && c.b == gb && c.c == gc) {
        g = c.val;
    } else {
        g     = ComputeGaussSeriesExact(-100000LL);
        c.a   = ga;
        c.b   = gb;
        c.c   = gc;
        c.val = g;
        c.ok  = 1u;
    }
    const int64_t diff  = *reinterpret_cast<const int64_t*>(item + 8) - g;
    const int64_t idx   = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(item));
    const uint8_t* tbl  = *reinterpret_cast<const uint8_t* const*>(self + 0x10);
    const int64_t scale = *reinterpret_cast<const int64_t*>(tbl + (idx << 5));
    const int64_t res   = ((diff * scale) / 100000LL) + g;
    *out = (res > 0) ? res : 0;
    return out;
}

using FnAirBaseCountSum = int32_t(__fastcall*)(const uint8_t* self);
FnAirBaseCountSum g_orig_airbase_count_sum = nullptr;
uint32_t          g_wave11_hooked          = 0;

int32_t __fastcall DetourAirBaseCountSum(const uint8_t* self) noexcept {
    const uint8_t* const* const bases = *reinterpret_cast<const uint8_t* const* const*>(self + 0x48);
    const int32_t n_bases = *reinterpret_cast<const int32_t*>(self + 0x54);
    int32_t sum = 0;
    for (int32_t bi = 0; bi < n_bases; ++bi) {
        const uint8_t* const ab = bases[bi];
        const uint8_t* const* const grps = *reinterpret_cast<const uint8_t* const* const*>(ab + 0xB8);
        const int32_t n_grps = *reinterpret_cast<const int32_t*>(ab + 0xC4);
        for (int32_t gi = 0; gi < n_grps; ++gi) {
            const uint8_t* const grp = grps[gi];
            if (gi + 1 < n_grps) _mm_prefetch(reinterpret_cast<const char*>(grps[gi + 1]), _MM_HINT_T0);
            const uint8_t* const* const wings = *reinterpret_cast<const uint8_t* const* const*>(grp + 0x28);
            const int32_t n_wings = *reinterpret_cast<const int32_t*>(grp + 0x34);
            int32_t wi = 0;
            for (; wi + 3 < n_wings; wi += 4) {
                sum += *reinterpret_cast<const int32_t*>(wings[wi]     + 0x7C);
                sum += *reinterpret_cast<const int32_t*>(wings[wi + 1] + 0x7C);
                sum += *reinterpret_cast<const int32_t*>(wings[wi + 2] + 0x7C);
                sum += *reinterpret_cast<const int32_t*>(wings[wi + 3] + 0x7C);
            }
            for (; wi < n_wings; ++wi) {
                sum += *reinterpret_cast<const int32_t*>(wings[wi] + 0x7C);
            }
        }
    }
    return sum;
}

using FnStateGetModVal = int64_t*(__fastcall*)(
    const uint8_t* state, int64_t* out, const uint32_t* tag_ptr, uint32_t mod_id,
    void* tooltip, uint64_t arg6, void* arg7);
FnStateGetModVal g_orig_state_get_mod_val = nullptr;

int64_t* __fastcall DetourStateGetModVal(
    const uint8_t* state, int64_t* out, const uint32_t* tag_ptr, uint32_t mod_id,
    void* tooltip, uint64_t arg6, void* arg7) noexcept {
    if (tooltip != nullptr) {
        return g_orig_state_get_mod_val(state, out, tag_ptr, mod_id, tooltip, arg6, arg7);
    }
    const uint32_t raw_tag = *tag_ptr;
    const int32_t  tidx    = InlineTagIdxSafe(raw_tag);
    const uint32_t mask    = *reinterpret_cast<const uint32_t*>(state + 0x8DC);
    const uint8_t* const buckets = *reinterpret_cast<const uint8_t* const*>(state + 0x8D0);
    const uint8_t* b = buckets + static_cast<ptrdiff_t>(static_cast<uint32_t>(tidx) & mask) * 0xD0;
    uint8_t psl = 1u;
    const CModifierView* mod_view = reinterpret_cast<const CModifierView*>(state + 0x558);
    if (b[4] >= psl) {
        do {
            const uint32_t bt = *reinterpret_cast<const uint32_t*>(b + 8);
            if (bt == raw_tag || (raw_tag != 0u && bt != 0u && InlineTagIdxSafe(bt) == tidx)) {
                mod_view = reinterpret_cast<const CModifierView*>(b + 0x20);
                break;
            }
            b += 0xD0;
            ++psl;
        } while (psl <= b[4]);
    }
    return g_sres_mod_get_fn(mod_view, out, mod_id);
}

using FnStateGetResBase = int64_t*(__fastcall*)(
    const uint8_t* state, int64_t* out, const uint8_t* res_def, void* tooltip);
FnStateGetResBase g_orig_state_get_res_base = nullptr;

int64_t* __fastcall DetourStateGetResBase(
    const uint8_t* state, int64_t* out, const uint8_t* res_def, void* tooltip) noexcept {
    if (tooltip != nullptr) {
        return g_orig_state_get_res_base(state, out, res_def, tooltip);
    }
    const uint8_t* const st_def = *reinterpret_cast<const uint8_t* const*>(state + 0x30);
    const uint8_t* p = *reinterpret_cast<const uint8_t* const*>(st_def + 0xF8);
    const int32_t  n = *reinterpret_cast<const int32_t*>(st_def + 0x104);
    const uint8_t* const end = p + static_cast<ptrdiff_t>(n) * 16;
    const int32_t key_id = *reinterpret_cast<const int32_t*>(res_def + 8);
    while (p != end) {
        if (*reinterpret_cast<const int32_t*>(p + 8) == key_id) {
            *out = *reinterpret_cast<const int64_t*>(p);
            return out;
        }
        p += 16;
    }
    *out = 0;
    return out;
}

using FnResetSparseData = void(__fastcall*)(uint8_t* self);
using FnResetSupplyWork = void(__fastcall*)(uint8_t* self);
using FnClearArrSimple  = void(__fastcall*)(void* arr);
using FnClearArrRange   = void(__fastcall*)(void* arr, int32_t from, int32_t to);

FnResetSparseData g_orig_reset_sparse_data = nullptr;
FnResetSupplyWork g_orig_reset_supply_work = nullptr;
FnClearArrSimple  g_sparse_clear_arr       = nullptr;
FnClearArrSimple  g_supply_clear_b8        = nullptr;
FnClearArrRange   g_supply_clear_2a8       = nullptr;

void __fastcall DetourResetSparseData(uint8_t* self) noexcept {
    if (hoi4_accel::TryFastRetainResetSparseData(self)) {
        return;
    }
    int32_t* const idx_map = *reinterpret_cast<int32_t**>(self);
    const uint8_t* p = *reinterpret_cast<const uint8_t* const*>(self + 0x18);
    const int32_t  n = *reinterpret_cast<const int32_t*>(self + 0x24);
    const uint8_t* const end = p + static_cast<ptrdiff_t>(n) * 0xD8;
    while (p != end) {
        const uint16_t k = *reinterpret_cast<const uint16_t*>(p);
        idx_map[k] = -1;
        p += 0xD8;
    }
    g_sparse_clear_arr(self + 0x18);
    *reinterpret_cast<int32_t*>(self + 0x3C) = 0;
    *reinterpret_cast<int32_t*>(self + 0x54) = 0;

    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t neg1 = -1;
    DetourArr4Resize(reinterpret_cast<PdxArray4*>(self + 0x48),
                     *reinterpret_cast<const int32_t*>(gs + 0x2D4), &neg1);
    *reinterpret_cast<int32_t*>(self + 0x6C) = 0;
    DetourArr4Resize(reinterpret_cast<PdxArray4*>(self + 0x60),
                     *reinterpret_cast<const int32_t*>(gs + 0x2EC), &neg1);
    *reinterpret_cast<int32_t*>(self + 0x3C) = 0;
}

void __fastcall DetourResetSupplyWork(uint8_t* self) noexcept {
    DetourResetSparseData(self + 0x40);
    g_supply_clear_b8(self + 0xB8);

    *reinterpret_cast<int32_t*>(self + 0x2CC) = 0;
    *reinterpret_cast<int32_t*>(self + 0x2E4) = 0;
    *reinterpret_cast<int32_t*>(self + 0x2FC) = 0;
    *reinterpret_cast<int32_t*>(self + 0x0DC) = 0;
    *reinterpret_cast<int32_t*>(self + 0x10C) = 0;
    *reinterpret_cast<int32_t*>(self + 0x1DC) = 0;
    *reinterpret_cast<int32_t*>(self + 0x124) = 0;
    *reinterpret_cast<int32_t*>(self + 0x0F4) = 0;
    *reinterpret_cast<int32_t*>(self + 0x20C) = 0;
    *reinterpret_cast<int32_t*>(self + 0x1F4) = 0;
    *reinterpret_cast<int32_t*>(self + 0x29C) = 0;

    const int32_t cnt_2b4 = *reinterpret_cast<const int32_t*>(self + 0x2B4);
    g_supply_clear_2a8(self + 0x2A8, 0, cnt_2b4);
    *reinterpret_cast<int32_t*>(self + 0x2B4) = 0;

    *reinterpret_cast<int32_t*>(self + 0x1A8) = -1;
    *reinterpret_cast<int64_t*>(self + 0x1A0) = 0;
    *reinterpret_cast<int32_t*>(self + 0x314) = 0;
    *reinterpret_cast<int64_t*>(self + 0x130) = 0;
    *reinterpret_cast<int64_t*>(self + 0x138) = 0;
    *reinterpret_cast<int64_t*>(self + 0x1B0) = 0;
    *reinterpret_cast<int32_t*>(self + 0x1AC) = 0;
    *reinterpret_cast<int32_t*>(self + 0x140) = 0;
    *reinterpret_cast<int32_t*>(self + 0x184) = 0;

    int32_t c30 = *reinterpret_cast<const int32_t*>(self + 0x30);
    if (c30 > 0) {
        uint8_t* p = *reinterpret_cast<uint8_t**>(self + 0x28);
        do {
            if (*p != 0u) {
                *p = 0u;
                --c30;
            }
            p += 12;
        } while (c30 > 0);
        *reinterpret_cast<int32_t*>(self + 0x30) = 0;
    }

    int32_t c10 = *reinterpret_cast<const int32_t*>(self + 0x10);
    if (c10 > 0) {
        uint8_t* p = *reinterpret_cast<uint8_t**>(self + 0x08) + 4;
        do {
            if (*p != 0u) {
                *p = 0u;
                --c10;
            }
            p += 24;
        } while (c10 > 0);
        *reinterpret_cast<int32_t*>(self + 0x10) = 0;
    }

    *reinterpret_cast<int32_t*>(self + 0x180) = 0;
    *reinterpret_cast<int32_t*>(self + 0x174) = 0;
    *reinterpret_cast<int32_t*>(self + 0x194) = 0;
    *reinterpret_cast<int32_t*>(self + 0x1C4) = 0;
    *reinterpret_cast<int32_t*>(self + 0x224) = 0;
    *reinterpret_cast<int64_t*>(self + 0x160) = 100000LL;
}

using FnMurmurHash3Stream = void(__fastcall*)(uint32_t* h1_ptr, uint32_t* carry_ptr, const uint8_t* data, int32_t len);
using FnMd5Transform      = void(__fastcall*)(uint8_t* md5_ctx, const uint8_t* block64);
using FnMpSendChunk       = void(__fastcall*)(void* cmd);
using FnMpRecvChunk       = void(__fastcall*)(void* xfer, void* chunk_data, int32_t chunk_idx);

FnMurmurHash3Stream g_orig_murmurhash3  = nullptr;
FnMd5Transform      g_orig_md5_xform    = nullptr;
FnMpSendChunk       g_orig_mp_send      = nullptr;
FnMpRecvChunk       g_orig_mp_recv      = nullptr;
void              (*g_mp_activity_cb)() = nullptr;
uint32_t            g_wave12_hooked     = 0u;

void __fastcall DetourMurmurHash3Stream(uint32_t* h1_ptr, uint32_t* carry_ptr, const uint8_t* data, int32_t len) noexcept {
    if (len > 0) {
        ckit::crypto::MurmurHash3_32_StreamUpdate(h1_ptr, carry_ptr, data, static_cast<size_t>(len));
    }
}

void __fastcall DetourMd5Transform(uint8_t* md5_ctx, const uint8_t* block64) noexcept {
    if (md5_ctx[0x68] != 0u && g_orig_md5_xform) {
        g_orig_md5_xform(md5_ctx, block64);
        return;
    }
    ckit::crypto::Md5TransformFast(reinterpret_cast<uint32_t*>(md5_ctx), block64);
}

void __fastcall DetourMpSendChunk(void* cmd) {
    if (g_mp_activity_cb) g_mp_activity_cb();
    g_orig_mp_send(cmd);
}

void __fastcall DetourMpRecvChunk(void* xfer, void* chunk_data, int32_t chunk_idx) {
    if (g_mp_activity_cb) g_mp_activity_cb();
    g_orig_mp_recv(xfer, chunk_data, chunk_idx);
}

FnScriptValFormulaEval g_orig_sv_formula_eval = nullptr;
uintptr_t              g_jit_guard_ctor       = 0;
uintptr_t              g_jit_guard_dtor       = 0;
uintptr_t              g_jit_eval_sv_fn       = 0;
uintptr_t              g_jit_host_lo          = 0;
uintptr_t              g_jit_host_hi          = 0;
bool                   g_formula_jit_hooked   = false;

constexpr size_t kFormulaJitSlots = 4096u;
constexpr size_t kFormulaJitMask  = kFormulaJitSlots - 1u;
constexpr uint32_t kFormulaJitHotThresh = 16u;

inline bool IsPointerOnCurrentStack(uintptr_t p) noexcept {
    const uintptr_t hi = __readgsqword(0x08);
    const uintptr_t lo = __readgsqword(0x10);
    return (p >= lo && p < hi);
}

inline uint64_t MixJitFp64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    return h;
}

inline uint64_t FingerprintFormulaNodes(const uint8_t* const* node_arr, int32_t ncount) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(ncount);
    for (int32_t i = 0; i < ncount; ++i) {
        const uint8_t* node = node_arr[i];
        const uintptr_t np = reinterpret_cast<uintptr_t>(node);
        h = MixJitFp64(h, np);
        if (np < 0x10000ULL) return 0ULL;
        const uintptr_t vt = *reinterpret_cast<const uintptr_t*>(node);
        h = MixJitFp64(h, vt);
        const uint8_t* mul_sv = node + 0x58;
        const uint8_t* add_sv = node + 0x128;
        const uint64_t flags_tag = (static_cast<uint64_t>(mul_sv[9] != 0u) << 1) |
                                   static_cast<uint64_t>(add_sv[9] != 0u);
        h = MixJitFp64(h, flags_tag);
        if (mul_sv[9] != 0u) h = MixJitFp64(h, static_cast<uint64_t>(*reinterpret_cast<const int64_t*>(mul_sv + 0x40)));
        if (add_sv[9] != 0u) h = MixJitFp64(h, static_cast<uint64_t>(*reinterpret_cast<const int64_t*>(add_sv + 0x40)));
    }
    return h ? h : 1ULL;
}

inline uint64_t FingerprintBoolChildren(const uint8_t* const* arr, int32_t count) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(count);
    for (int32_t i = 0; i < count; ++i) {
        const uint8_t* ch = arr[i];
        const uintptr_t cp = reinterpret_cast<uintptr_t>(ch);
        h = MixJitFp64(h, cp);
        if (cp < 0x10000ULL) return 0ULL;
        h = MixJitFp64(h, *reinterpret_cast<const uintptr_t*>(ch));
    }
    return h ? h : 1ULL;
}

struct FormulaJitSlot {
    std::atomic<uintptr_t>           jit_fn{0};
    uintptr_t                        formula_ptr = 0;
    int64_t                          base_val    = 0;
    uintptr_t                        nodes_ptr   = 0;
    uint64_t                         nodes_fp    = 0;
    int32_t                          node_count  = 0;
    uint32_t                         pad_        = 0;
    ckit::dbsp::ClosedSourceIvmGuard nodes_guard{};
};

alignas(64) FormulaJitSlot        g_formula_jit_cache[kFormulaJitSlots]{};
alignas(64) std::atomic<uint16_t> g_formula_hot_cnt[kFormulaJitSlots]{};
SRWLOCK                           g_formula_jit_lock = SRWLOCK_INIT;
std::atomic<uint64_t>             g_formula_jit_compiled{0};

inline size_t HashFormulaPtr(uintptr_t p) noexcept {
    return static_cast<size_t>(((p >> 4) * 0x9E3779B97F4A7C15ULL) >> 52) & kFormulaJitMask;
}

__declspec(noinline)
int64_t* __fastcall SvFormulaJitCold(const void* formula, int64_t* out_val, void* scope_ctx, size_t slot_idx) {
    if (g_formula_hot_cnt[slot_idx].load(std::memory_order_relaxed) < kFormulaJitHotThresh) {
        const uint16_t hits = g_formula_hot_cnt[slot_idx].fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (hits == kFormulaJitHotThresh) {
            AcquireSRWLockExclusive(&g_formula_jit_lock);
            FormulaJitSlot& sl = g_formula_jit_cache[slot_idx];
            if (sl.jit_fn.load(std::memory_order_relaxed) == 0u) {
                const auto* f = reinterpret_cast<const uint8_t*>(formula);
                const int64_t   base_val = *reinterpret_cast<const int64_t*>(f + 0x18);
                const uintptr_t nodes_p  = *reinterpret_cast<const uintptr_t*>(f + 0x20);
                const int32_t   ncount   = *reinterpret_cast<const int32_t*>(f + 0x2C);

                bool ok = (ncount >= 0 && ncount <= 64);
                ckit::jit::FormulaNodeDesc nodes_desc[64]{};
                if (ok && ncount > 0) {
                    if (nodes_p < 0x10000ULL) {
                        ok = false;
                    } else {
                        const auto* const* node_arr = reinterpret_cast<const uint8_t* const*>(nodes_p);
                        for (int32_t i = 0; i < ncount; ++i) {
                            const uint8_t* node = node_arr[i];
                            if (reinterpret_cast<uintptr_t>(node) < 0x10000ULL) { ok = false; break; }
                            const uintptr_t vtbl = *reinterpret_cast<const uintptr_t*>(node);
                            if (vtbl < 0x10000ULL) { ok = false; break; }
                            const uintptr_t trig = *reinterpret_cast<const uintptr_t*>(vtbl + 0x18);
                            if (trig < 0x10000ULL) { ok = false; break; }
                            if (g_jit_host_hi > g_jit_host_lo &&
                                (trig < g_jit_host_lo || trig >= g_jit_host_hi)) {
                                ok = false;
                                break;
                            }
                            auto& nd = nodes_desc[i];
                            nd.node_ptr   = reinterpret_cast<uintptr_t>(node);
                            nd.trigger_fn = trig;

                            const uint8_t* mul_sv = node + 0x58;
                            if (mul_sv[9] != 0u) {
                                nd.mul_is_const = true;
                                nd.mul_const    = *reinterpret_cast<const int64_t*>(mul_sv + 0x40);
                            } else {
                                nd.mul_is_const = false;
                                nd.mul_sv_ptr   = reinterpret_cast<uintptr_t>(mul_sv);
                            }

                            const uint8_t* add_sv = node + 0x128;
                            if (add_sv[9] != 0u) {
                                nd.add_is_const = true;
                                nd.add_const    = *reinterpret_cast<const int64_t*>(add_sv + 0x40);
                            } else {
                                nd.add_is_const = false;
                                nd.add_sv_ptr   = reinterpret_cast<uintptr_t>(add_sv);
                            }
                        }
                    }
                }

                uintptr_t compiled_fn = 1u;
                if (ok) {
                    const uint64_t nfp = (ncount > 0)
                        ? FingerprintFormulaNodes(reinterpret_cast<const uint8_t* const*>(nodes_p), ncount)
                        : 1ULL;
                    ckit::jit::FormulaDesc fdesc{};
                    fdesc.base_val         = base_val;
                    fdesc.scope_guard_ctor = g_jit_guard_ctor;
                    fdesc.scope_guard_dtor = g_jit_guard_dtor;
                    fdesc.eval_sv_fn       = g_jit_eval_sv_fn;
                    fdesc.nodes            = (ncount > 0) ? nodes_desc : nullptr;
                    fdesc.node_count       = static_cast<uint32_t>(ncount);
                    if (nfp != 0ULL) {
                        if (auto fn = ckit::jit::CompileFormulaToX64(fdesc)) {
                            compiled_fn = reinterpret_cast<uintptr_t>(fn);
                            sl.formula_ptr = reinterpret_cast<uintptr_t>(formula);
                            sl.base_val    = base_val;
                            sl.nodes_ptr   = nodes_p;
                            sl.nodes_fp    = nfp;
                            sl.node_count  = ncount;
                            sl.nodes_guard.Capture(reinterpret_cast<const void*>(nodes_p),
                                                   static_cast<uint32_t>(ncount),
                                                   sizeof(void*),
                                                   static_cast<uint32_t>(ncount));
                            g_formula_jit_compiled.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                sl.jit_fn.store(compiled_fn, std::memory_order_release);
            }
            ReleaseSRWLockExclusive(&g_formula_jit_lock);

            const auto* f = reinterpret_cast<const uint8_t*>(formula);
            const uintptr_t fp = reinterpret_cast<uintptr_t>(formula);
            const int32_t ncount = *reinterpret_cast<const int32_t*>(f + 0x2C);
            const uintptr_t nodes_p = *reinterpret_cast<const uintptr_t*>(f + 0x20);
            const FormulaJitSlot& sl_now = g_formula_jit_cache[slot_idx];
            const uintptr_t fn_now = sl_now.jit_fn.load(std::memory_order_acquire);
            if (fn_now > 1u &&
                sl_now.formula_ptr == fp &&
                sl_now.node_count == ncount &&
                sl_now.base_val == *reinterpret_cast<const int64_t*>(f + 0x18) &&
                sl_now.nodes_ptr == nodes_p &&
                (ncount == 0 || (nodes_p >= 0x10000ULL &&
                 sl_now.nodes_fp == FingerprintFormulaNodes(reinterpret_cast<const uint8_t* const*>(nodes_p), ncount)))) {
                return reinterpret_cast<ckit::jit::JitFormulaFn>(fn_now)(formula, out_val, scope_ctx);
            }
        }
    }
    return g_orig_sv_formula_eval(reinterpret_cast<const uint8_t*>(formula), out_val, scope_ctx);
}

int64_t* __fastcall DetourSvFormulaEval(const void* formula, int64_t* out_val, void* scope_ctx) {
    const auto* f = reinterpret_cast<const uint8_t*>(formula);
    const int32_t ncount = *reinterpret_cast<const int32_t*>(f + 0x2C);
    if (ncount == 0) {
        *out_val = *reinterpret_cast<const int64_t*>(f + 0x18);
        return out_val;
    }
    const uintptr_t fp = reinterpret_cast<uintptr_t>(formula);
    if (IsPointerOnCurrentStack(fp) || hoi4_accel::IsInMetaEvalScope()) {
        return g_orig_sv_formula_eval(f, out_val, scope_ctx);
    }
    const uintptr_t nodes_p = *reinterpret_cast<const uintptr_t*>(f + 0x20);
    const size_t idx = HashFormulaPtr(fp);
    const FormulaJitSlot& sl = g_formula_jit_cache[idx];
    const uintptr_t fn = sl.jit_fn.load(std::memory_order_acquire);
    if (fn > 1u &&
        sl.formula_ptr == fp &&
        sl.node_count == ncount &&
        sl.base_val == *reinterpret_cast<const int64_t*>(f + 0x18) &&
        sl.nodes_ptr == nodes_p &&
        nodes_p >= 0x10000ULL &&
        sl.nodes_guard.Matches(reinterpret_cast<const void*>(nodes_p),
                               static_cast<uint32_t>(ncount),
                               sizeof(void*),
                               static_cast<uint32_t>(ncount))) {
        return reinterpret_cast<ckit::jit::JitFormulaFn>(fn)(formula, out_val, scope_ctx);
    }
    if (fn == 0u) {
        return SvFormulaJitCold(formula, out_val, scope_ctx, idx);
    }
    return g_orig_sv_formula_eval(f, out_val, scope_ctx);
}

using FnBoolTrigEval = uint8_t(__fastcall*)(const void* self, void* scope_ctx);
using FnTrigOpt      = uint8_t(__fastcall*)(const void* child);

FnBoolTrigEval g_orig_and_trig_eval = nullptr;
FnBoolTrigEval g_orig_nor_trig_eval = nullptr;
FnBoolTrigEval g_orig_or_trig_eval  = nullptr;
uint32_t       g_bool_trig_hooked   = 0u;

constexpr size_t   kBoolTrigJitSlots = 4096u;
constexpr size_t   kBoolTrigJitMask  = kBoolTrigJitSlots - 1u;
constexpr uint16_t kBoolTrigHotThresh = 16u;

struct BoolTrigJitSlot {
    std::atomic<uintptr_t> jit_fn{0};
    uintptr_t              self_ptr  = 0;
    uintptr_t              arr_ptr   = 0;
    uint64_t               child_fp  = 0;
    int32_t                count     = 0;
    uint8_t                mode      = 0;
    uint8_t                pad_[3]{};
};

alignas(64) BoolTrigJitSlot       g_bool_trig_cache[kBoolTrigJitSlots]{};
alignas(64) std::atomic<uint16_t> g_bool_trig_hits[kBoolTrigJitSlots]{};
SRWLOCK                           g_bool_trig_lock = SRWLOCK_INIT;
std::atomic<uint64_t>             g_bool_trig_compiled{0};

template <ckit::jit::TrigBoolMode Mode>
inline uint8_t EvalBoolTriggerHoisted(const uint8_t* const* arr, int32_t count, void* scope_ctx) {
    for (int32_t i = 0; i < count; ++i) {
        const uint8_t* ch = arr[i];
        const auto* vt = *reinterpret_cast<const uintptr_t* const*>(ch);
        const uint8_t ev = reinterpret_cast<FnBoolTrigEval>(vt[3])(ch, scope_ctx);
        if constexpr (Mode == ckit::jit::TrigBoolMode::And) {
            if (!ev) {
                if (!reinterpret_cast<FnTrigOpt>(vt[2])(ch)) return 0u;
            }
        } else if constexpr (Mode == ckit::jit::TrigBoolMode::Nor) {
            if (ev) {
                if (!reinterpret_cast<FnTrigOpt>(vt[2])(ch)) return 0u;
            }
        } else {
            if (ev) {
                if (!reinterpret_cast<FnTrigOpt>(vt[2])(ch)) return 1u;
            }
        }
    }
    return (Mode == ckit::jit::TrigBoolMode::Or) ? 0u : 1u;
}

template <ckit::jit::TrigBoolMode Mode>
__declspec(noinline)
uint8_t __fastcall BoolTrigJitCold(const void* self, void* scope_ctx, size_t slot_idx) {
    const auto* s = reinterpret_cast<const uint8_t*>(self);
    const int32_t count = *reinterpret_cast<const int32_t*>(s + 0x14);
    const auto* const* arr = *reinterpret_cast<const uint8_t* const* const*>(s + 0x08);
    if (g_bool_trig_hits[slot_idx].load(std::memory_order_relaxed) < kBoolTrigHotThresh) {
        const uint16_t h = g_bool_trig_hits[slot_idx].fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (h == kBoolTrigHotThresh) {
            AcquireSRWLockExclusive(&g_bool_trig_lock);
            BoolTrigJitSlot& sl = g_bool_trig_cache[slot_idx];
            if (sl.jit_fn.load(std::memory_order_relaxed) == 0u) {
                bool ok = (count >= 0 && count <= 64 && (count == 0 || reinterpret_cast<uintptr_t>(arr) >= 0x10000ULL));
                ckit::jit::BoolTriggerChildDesc descs[64]{};
                if (ok) {
                    for (int32_t i = 0; i < count; ++i) {
                        const uint8_t* ch = arr[i];
                        if (reinterpret_cast<uintptr_t>(ch) < 0x10000ULL) { ok = false; break; }
                        const uintptr_t vt = *reinterpret_cast<const uintptr_t*>(ch);
                        if (vt < 0x10000ULL) { ok = false; break; }
                        const uintptr_t fn_eval = *reinterpret_cast<const uintptr_t*>(vt + 0x18);
                        const uintptr_t fn_opt  = *reinterpret_cast<const uintptr_t*>(vt + 0x10);
                        if (fn_eval < 0x10000ULL || fn_opt < 0x10000ULL) { ok = false; break; }
                        if (g_jit_host_hi > g_jit_host_lo &&
                            (fn_eval < g_jit_host_lo || fn_eval >= g_jit_host_hi ||
                             fn_opt < g_jit_host_lo || fn_opt >= g_jit_host_hi)) {
                            ok = false;
                            break;
                        }
                        descs[i].child_ptr = reinterpret_cast<uintptr_t>(ch);
                        descs[i].eval_fn   = fn_eval;
                        descs[i].opt_fn    = fn_opt;
                    }
                }
                uintptr_t compiled = 1u;
                if (ok) {
                    const uint64_t cfp = (count > 0) ? FingerprintBoolChildren(arr, count) : 1ULL;
                    if (cfp != 0ULL) {
                        if (auto fn = ckit::jit::CompileBoolTriggerToX64(descs, static_cast<uint32_t>(count), Mode)) {
                            compiled    = reinterpret_cast<uintptr_t>(fn);
                            sl.self_ptr = reinterpret_cast<uintptr_t>(self);
                            sl.arr_ptr  = reinterpret_cast<uintptr_t>(arr);
                            sl.child_fp = cfp;
                            sl.count    = count;
                            sl.mode     = static_cast<uint8_t>(Mode);
                            g_bool_trig_compiled.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                sl.jit_fn.store(compiled, std::memory_order_release);
            }
            ReleaseSRWLockExclusive(&g_bool_trig_lock);

            const BoolTrigJitSlot& sl_now = g_bool_trig_cache[slot_idx];
            const uintptr_t fn_now = sl_now.jit_fn.load(std::memory_order_acquire);
            if (fn_now > 1u &&
                sl_now.self_ptr == reinterpret_cast<uintptr_t>(self) &&
                sl_now.arr_ptr == reinterpret_cast<uintptr_t>(arr) &&
                sl_now.count == count &&
                sl_now.mode == static_cast<uint8_t>(Mode) &&
                (count == 0 || (reinterpret_cast<uintptr_t>(arr) >= 0x10000ULL &&
                 sl_now.child_fp == FingerprintBoolChildren(arr, count)))) {
                return reinterpret_cast<ckit::jit::JitBoolTriggerFn>(fn_now)(self, scope_ctx);
            }
        }
    }
    return EvalBoolTriggerHoisted<Mode>(arr, count, scope_ctx);
}

template <ckit::jit::TrigBoolMode Mode>
uint8_t __fastcall FallbackBoolTriggerHoisted(void* self, void* scope_ctx) noexcept {
    const auto* s = reinterpret_cast<const uint8_t*>(self);
    const int32_t count = *reinterpret_cast<const int32_t*>(s + 0x14);
    if (count <= 0) {
        return (Mode == ckit::jit::TrigBoolMode::Or) ? 0u : 1u;
    }
    const auto* const* arr = *reinterpret_cast<const uint8_t* const* const*>(s + 0x08);
    return EvalBoolTriggerHoisted<Mode>(arr, count, scope_ctx);
}

template <ckit::jit::TrigBoolMode Mode>
uint8_t __fastcall DetourBoolTriggerEval(const void* self, void* scope_ctx) {
    constexpr uint8_t kMode = (Mode == ckit::jit::TrigBoolMode::And) ? 0u
                            : (Mode == ckit::jit::TrigBoolMode::Nor) ? 1u : 2u;
    return hoi4_accel::EvalBoolTriggerL2Jit(
        const_cast<void*>(self), scope_ctx, kMode, &FallbackBoolTriggerHoisted<Mode>);
}

using RenderKey16 = eng::algo::KeyVal16;

using FnSortRender16 = void(__fastcall*)(RenderKey16* first, RenderKey16* last, ptrdiff_t ideal, uint8_t pred);
FnSortRender16 g_orig_sort_render16 = nullptr;
bool           g_par_render_sort_hooked = false;

std::atomic<eng::par::DeterministicPool*> g_render_sort_pool{nullptr};

eng::par::DeterministicPool& GetRenderSortPool() {
    eng::par::DeterministicPool* p = g_render_sort_pool.load(std::memory_order_acquire);
    if (!p) {
        auto* created = new eng::par::DeterministicPool();
        eng::par::PoolConfig pcfg{};
        const uint32_t rec = eng::os::GetRecommendedParForWorkers();
        pcfg.max_threads         = static_cast<int>(std::clamp<uint32_t>(rec, 2u, 6u));
        pcfg.hard_pin_perf_cores = false;
        pcfg.single_thread_mode  = false;
        pcfg.spin_window_us      = 0u;
        pcfg.inline_threshold    = 1u;
        created->Configure(pcfg);
        eng::par::DeterministicPool* expected = nullptr;
        if (g_render_sort_pool.compare_exchange_strong(expected, created, std::memory_order_acq_rel)) {
            p = created;
        } else {
            delete created;
            p = expected;
        }
    }
    return *p;
}

inline bool RenderKey16Less(const RenderKey16& a, const RenderKey16& b) noexcept {
    return eng::algo::KeyVal16Less(a, b);
}

inline void SortRender16Sequential(RenderKey16* a, size_t n, std::vector<RenderKey16>& tmp) {
    eng::algo::RadixSortKeyVal16Sequential(a, n, tmp);
}

void __fastcall DetourSortRenderKeys16(RenderKey16* first, RenderKey16* last, ptrdiff_t /*ideal*/, uint8_t /*pred*/) {
    if (!first || last <= first + 1) return;
    const size_t n = static_cast<size_t>(last - first);

    thread_local std::vector<RenderKey16> tls_tmp;
    if (n < 4096u) {
        SortRender16Sequential(first, n, tls_tmp);
        return;
    }

    constexpr size_t kChunks = 4u;
    struct RenderSortCtx {
        RenderKey16* first;
        size_t       bounds[kChunks + 1u];
    };
    RenderSortCtx sctx{};
    sctx.first = first;
    for (size_t c = 0u; c <= kChunks; ++c) {
        sctx.bounds[c] = (n * c) / kChunks;
    }

    auto& pool = GetRenderSortPool();
    pool.DispatchOrInline(0, static_cast<int32_t>(kChunks), &sctx,
        [](void* raw_ctx, int32_t c_idx, std::atomic<int32_t>* /*cancel*/) {
            auto* sc = static_cast<RenderSortCtx*>(raw_ctx);
            const size_t c = static_cast<size_t>(c_idx);
            thread_local std::vector<RenderKey16> w_tmp;
            SortRender16Sequential(sc->first + sc->bounds[c], sc->bounds[c + 1u] - sc->bounds[c], w_tmp);
        });

    if (tls_tmp.size() < n) tls_tmp.resize(n);
    std::merge(first + sctx.bounds[0], first + sctx.bounds[1],
               first + sctx.bounds[1], first + sctx.bounds[2],
               tls_tmp.data() + sctx.bounds[0], RenderKey16Less);
    std::merge(first + sctx.bounds[2], first + sctx.bounds[3],
               first + sctx.bounds[3], first + sctx.bounds[4],
               tls_tmp.data() + sctx.bounds[2], RenderKey16Less);
    std::merge(tls_tmp.data() + sctx.bounds[0], tls_tmp.data() + sctx.bounds[2],
               tls_tmp.data() + sctx.bounds[2], tls_tmp.data() + sctx.bounds[4],
               first, RenderKey16Less);
}

using FnGetTokenStr    = const void*(__fastcall*)(int32_t idx);
using FnGrowStrTable   = void(__fastcall*)(void* ctx);
using FnFlipDir        = int32_t(__fastcall*)(int32_t x);
using FnSupParTask     = void(__fastcall*)(void* task_wrap);
using FnSupArrInsRange = void(__fastcall*)(void* arr, int32_t pos, const void* src, int32_t count);
using FnHasBlockOrder  = uint8_t(__fastcall*)(const uint8_t* self, int32_t mode);
using FnFindHashStr    = void*(__fastcall*)(const uint8_t* vals_arr, const uint8_t* needle, const uint8_t* keys_arr);

FnGetTokenStr    g_orig_get_token_str  = nullptr;
FnGrowStrTable   g_orig_grow_str_table = nullptr;
const uint8_t*   g_tok_init_flag       = nullptr;
const int32_t*   g_tok_max_idx         = nullptr;
const void*      g_tok_empty_str       = nullptr;
const int32_t*   g_tok_rwlock          = nullptr;
const uint8_t* const* g_tok_str_table  = nullptr;
ckit::SeqLockVersion  g_tok_seqlock;

FnFlipDir        g_orig_flip_dir       = nullptr;
FnSupParTask     g_orig_sup_par_reset  = nullptr;
FnSupParTask     g_orig_sup_par_merge  = nullptr;
FnSupArrInsRange g_sup_arr_ins1        = nullptr;
FnSupArrInsRange g_sup_arr_ins2        = nullptr;
FnHasBlockOrder  g_orig_has_block_ord  = nullptr;
uint32_t         g_wave14_hooked       = 0u;

// Zero-lock SeqLock GetTokenString (backed by clausewitz_kit::SeqLockVersion)
void __fastcall DetourGrowStrTable(void* ctx) {
    ckit::SeqLockVersion::WriteGuard guard(g_tok_seqlock);
    g_orig_grow_str_table(ctx);
}

const void* __fastcall DetourGetTokenString(int32_t idx) noexcept {
    if (*g_tok_init_flag == 0u) {
        return g_orig_get_token_str(idx);
    }
    if (idx > *g_tok_max_idx) {
        return g_tok_empty_str;
    }
    const uint64_t s1 = g_tok_seqlock.ReadBegin();
    const volatile int32_t* writer_cnt = g_tok_rwlock + 1;
    if (!ckit::SeqLockVersion::IsWriterActive(s1) && *writer_cnt == 0) {
        const uint8_t* tbl = *g_tok_str_table;
        if (!g_tok_seqlock.ReadRetry(s1) && *writer_cnt == 0) {
            return tbl + (static_cast<int64_t>(idx) << 5);
        }
    }
    return g_orig_get_token_str(idx);
}

thread_local algo::TlsHashedStrIndex t_hashed_str_idx{};

void* __fastcall DetourFindByHashedString(const uint8_t* vals_arr,
                                          const uint8_t* needle,
                                          const uint8_t* keys_arr) noexcept {
    void* const* const vals = *reinterpret_cast<void* const* const*>(vals_arr);
    const int32_t n         = *reinterpret_cast<const int32_t*>(keys_arr + 0x0C);
    if (n <= 0) return vals[0];

    const uint8_t* const keys = *reinterpret_cast<const uint8_t* const*>(keys_arr);
    const int32_t keys_cap    = *reinterpret_cast<const int32_t*>(keys_arr + 0x08);
    const uint32_t nhash      = *reinterpret_cast<const uint32_t*>(needle + 0x20);
    const uint64_t nlen       = *reinterpret_cast<const uint64_t*>(needle + 0x10);
    const char* const nstr    = algo::TlsHashedStrIndex::KeyData(needle);

    const int32_t idx = t_hashed_str_idx.Find(keys, n, nhash, nlen, nstr, g_session_bus.read_epoch(), keys_cap);
    return (idx >= 0) ? vals[static_cast<size_t>(idx) + 1u] : vals[0];
}

int32_t __fastcall DetourFlipDir(int32_t x) noexcept {
    if (x == 2) return 0;
    if (x == 0) return 2;
    return 1;
}

void __fastcall DetourSupplyParallelReset(void* task_wrap) {
    auto* ctx = *reinterpret_cast<uint8_t**>(reinterpret_cast<uint8_t*>(task_wrap) + 8);
    const int32_t stride = *reinterpret_cast<const int32_t*>(ctx + 0x20);
    const int32_t total  = *reinterpret_cast<const int32_t*>(ctx + 0x18);
    auto* counter = reinterpret_cast<std::atomic<int32_t>*>(ctx);

    int32_t idx = counter->fetch_add(stride, std::memory_order_acq_rel);
    if (idx >= total) return;

    const uint8_t* lambda   = *reinterpret_cast<const uint8_t* const*>(ctx + 0x28);
    const uint8_t* sup_obj  = *reinterpret_cast<const uint8_t* const*>(lambda);
    uint8_t* const arr_base = *reinterpret_cast<uint8_t* const*>(sup_obj + 0x138);
    void* const    prov_map = *reinterpret_cast<uint8_t* const*>(lambda + 8) + 8;
    using FnGetProv = const uint8_t*(__fastcall*)(void* pmap, int32_t id);
    const FnGetProv get_prov = (*reinterpret_cast<const FnGetProv* const*>(prov_map))[0];

    const uint8_t* gs = g_gamestate_slot ? *g_gamestate_slot : nullptr;
    const int32_t* tag_to_idx = (gs && g_off_gs_tag_to_idx)
        ? *reinterpret_cast<const int32_t* const*>(gs + g_off_gs_tag_to_idx) : nullptr;

    do {
        const int32_t end = (idx + stride < total) ? (idx + stride) : total;
        for (int32_t i = idx; i < end; ++i) {
            uint8_t* elem = arr_base + static_cast<size_t>(i) * 0xD8u;
            *reinterpret_cast<uint64_t*>(elem + 0x00) = 0ULL;
            *reinterpret_cast<uint64_t*>(elem + 0x08) = 0ULL;
            *reinterpret_cast<uint16_t*>(elem + 0x14) = 0u;
            *reinterpret_cast<uint32_t*>(elem + 0x24) = 0u;
            *reinterpret_cast<uint32_t*>(elem + 0x3C) = 0u;
            uint16_t owner_idx = 0u;
            if (const uint8_t* prov = get_prov(prov_map, i)) {
                const uint32_t tag = *reinterpret_cast<const uint32_t*>(prov + 0x188);
                if (tag != 0u) {
                    if (tag_to_idx) {
                        owner_idx = static_cast<uint16_t>(tag_to_idx[tag]);
                    } else if (g_orig_tag_get_index) {
                        owner_idx = static_cast<uint16_t>(g_orig_tag_get_index(reinterpret_cast<const uint32_t*>(prov + 0x188)));
                    }
                }
            }
            *reinterpret_cast<uint16_t*>(elem + 0x10) = owner_idx;
        }
        if (end == total) break;
        idx = counter->fetch_add(stride, std::memory_order_acq_rel);
    } while (idx < total);
}

void __fastcall DetourSupplyParallelMerge(void* task_wrap) {
    auto* ctx = *reinterpret_cast<uint8_t**>(reinterpret_cast<uint8_t*>(task_wrap) + 8);
    const int32_t stride = *reinterpret_cast<const int32_t*>(ctx + 0x20);
    const int32_t total  = *reinterpret_cast<const int32_t*>(ctx + 0x18);
    auto* counter = reinterpret_cast<std::atomic<int32_t>*>(ctx);

    int32_t idx = counter->fetch_add(stride, std::memory_order_acq_rel);
    if (idx >= total) return;

    const uint8_t* const* node_arr_ptr = *reinterpret_cast<const uint8_t* const* const*>(*reinterpret_cast<const uint8_t* const*>(ctx + 0x28));
    const uint8_t* sup_obj  = *reinterpret_cast<const uint8_t* const*>(ctx + 0x30);
    uint8_t* const arr_base = *reinterpret_cast<uint8_t* const*>(sup_obj + 0x138);
    auto* const    locks    = *reinterpret_cast<std::atomic<int32_t>* const*>(sup_obj + 0x150);

    do {
        const int32_t end = (idx + stride < total) ? (idx + stride) : total;
        for (int32_t i = idx; i < end; ++i) {
            const uint8_t* node = node_arr_ptr[i];
            const uint8_t* sub  = *reinterpret_cast<const uint8_t* const*>(node + 0x80);
            const uint8_t* p    = *reinterpret_cast<const uint8_t* const*>(sub + 0x58);
            const int32_t  cnt  = *reinterpret_cast<const int32_t*>(sub + 0x64);
            const uint8_t* pend = p + static_cast<size_t>(cnt) * 0xD8u;

            for (; p < pend; p += 0xD8u) {
                const int64_t delta  = *reinterpret_cast<const int64_t*>(p + 0x08);
                const int32_t count1 = *reinterpret_cast<const int32_t*>(p + 0x24);
                const int32_t count2 = *reinterpret_cast<const int32_t*>(p + 0x3C);
                if ((delta | static_cast<int64_t>(count1) | static_cast<int64_t>(count2)) == 0) {
                    continue;
                }

                const uint32_t prov_id = *reinterpret_cast<const uint16_t*>(p);
                uint8_t* dst = arr_base + static_cast<size_t>(prov_id) * 0xD8u;
                std::atomic<int32_t>& lk = locks[prov_id];

                for (;;) {
                    if (lk.load(std::memory_order_relaxed) == 0) {
                        int32_t exp = 0;
                        if (lk.compare_exchange_weak(exp, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                            break;
                        }
                    }
                    _mm_pause();
                }

                *reinterpret_cast<int64_t*>(dst) += delta;
                if (count1 > 0) {
                    const void* src1 = *reinterpret_cast<const void* const*>(p + 0x18);
                    const int32_t dst1_sz = *reinterpret_cast<const int32_t*>(dst + 0x18 + 0x0C);
                    g_sup_arr_ins1(dst + 0x18, dst1_sz, src1, count1);
                }
                if (count2 > 0) {
                    const void* src2 = *reinterpret_cast<const void* const*>(p + 0x30);
                    const int32_t dst2_sz = *reinterpret_cast<const int32_t*>(dst + 0x3C);
                    g_sup_arr_ins2(dst + 0x30, dst2_sz, src2, count2);
                }
                lk.store(0, std::memory_order_release);
            }
        }
        if (end == total) break;
        idx = counter->fetch_add(stride, std::memory_order_acq_rel);
    } while (idx < total);
}

uint8_t __fastcall DetourHasBlockingUnitOrder(const uint8_t* self, int32_t mode) noexcept {
    if (*reinterpret_cast<const int32_t*>(self + 0xA4) != 0 && mode == 0) {
        return 1u;
    }
    const int32_t n = *reinterpret_cast<const int32_t*>(self + 0x2C);
    if (n <= 0) return 0u;
    const uint8_t* const* arr = *reinterpret_cast<const uint8_t* const* const*>(self + 0x20);

    const uint8_t* gs = g_gamestate_slot ? *g_gamestate_slot : nullptr;
    const int32_t* tag_to_idx = (gs && g_off_gs_tag_to_idx)
        ? *reinterpret_cast<const int32_t* const*>(gs + g_off_gs_tag_to_idx) : nullptr;
    const uint8_t* const* countries = (gs && g_off_gs_countries)
        ? *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries) : nullptr;

    for (int32_t i = 0; i < n; ++i) {
        const uint8_t* obj = arr[i];
        if (*reinterpret_cast<const int32_t*>(obj + 8) == 0x380A) {
            if (mode != 1) return 1u;
            const uint8_t* country = nullptr;
            if (tag_to_idx && countries) {
                const uint32_t tag = *reinterpret_cast<const uint32_t*>(obj + 0x14);
                country = countries[tag_to_idx[tag]];
            } else if (g_orig_tag_get_country) {
                country = reinterpret_cast<const uint8_t*>(g_orig_tag_get_country(reinterpret_cast<const uint32_t*>(obj + 0x14)));
            }
            if (country) {
                const uint8_t* sub = *reinterpret_cast<const uint8_t* const*>(country + 0xF88);
                if (*reinterpret_cast<const int32_t*>(sub + 0x1F0) <= 0) return 1u;
            }
        }
    }
    return 0u;
}

using FnEnemiesRebuildDirty = void(__fastcall*)();
using FnPeaceApplyTreaty    = void(__fastcall*)(void* peace_conf);
using FnPeaceOnActions      = void(__fastcall*)(void* peace_conf);
using FnPeaceReturnOcc      = void(__fastcall*)(const void* tagA, uint8_t flagA, const void* tagB, uint8_t flagB);
using FnStateReturnOcc      = void(__fastcall*)(void* state, const void* tag, uint8_t flag);
using FnStateSetCtrl        = void(__fastcall*)(void* state, uint32_t new_ctrl_tag, uint8_t update_provs, uint8_t flag);
using FnEnemiesRegProvs     = void(__fastcall*)(void* area_mgr);
using FnArr8PushBack        = void(__fastcall*)(void* arr, const void* item_ptr);

FnEnemiesRebuildDirty g_orig_enemies_rebuild_dty = nullptr;
FnPeaceApplyTreaty    g_orig_peace_apply_treaty  = nullptr;
FnPeaceOnActions      g_orig_peace_on_actions    = nullptr;
FnPeaceReturnOcc      g_orig_peace_return_occ    = nullptr;
FnStateReturnOcc      g_orig_state_return_occ    = nullptr;
FnStateSetCtrl        g_orig_state_set_ctrl      = nullptr;
FnEnemiesRegProvs     g_orig_enemies_reg_provs   = nullptr;
FnArr8PushBack        g_arr8_push_back           = nullptr;
FnSupParTask          g_orig_sup_par_score_accum = nullptr;

uint32_t g_wave15_hooked              = 0;
uint64_t g_peace_area_rebuilds_saved  = 0;

thread_local ckit::ScopedDeferredCoalescer t_enemies_area_coalescer;

inline void FlushDeferredEnemiesAreaNow() {
    t_enemies_area_coalescer.FlushNow([]() {
        if (g_orig_enemies_rebuild_dty) {
            g_orig_enemies_rebuild_dty();
        }
    });
}

struct ScopedDeferEnemiesArea {
    ScopedDeferEnemiesArea() noexcept { t_enemies_area_coalescer.Enter(); }
    ~ScopedDeferEnemiesArea() {
        t_enemies_area_coalescer.Leave([]() {
            if (g_orig_enemies_rebuild_dty) {
                g_orig_enemies_rebuild_dty();
            }
        });
    }
};

void __fastcall DetourEnemiesRebuildDirty() {
    if (t_enemies_area_coalescer.DeferOrRun([]() {
            if (g_orig_enemies_rebuild_dty) {
                g_orig_enemies_rebuild_dty();
            }
        })) {
        ++g_peace_area_rebuilds_saved;
    }
}

void __fastcall DetourPeaceApplyTreaty(void* peace_conf) {
    ScopedDeferEnemiesArea guard;
    g_orig_peace_apply_treaty(peace_conf);
}

void __fastcall DetourPeaceOnActions(void* peace_conf) {
    FlushDeferredEnemiesAreaNow();
    g_orig_peace_on_actions(peace_conf);
}

struct PeaceReturnOccArgs {
    const void* tagA;
    uint8_t     flagA;
    const void* tagB;
    uint8_t     flagB;
};

void CallOrigPeaceReturnOcc(void* raw) {
    auto* a = static_cast<PeaceReturnOccArgs*>(raw);
    ScopedDeferEnemiesArea guard;
    g_orig_peace_return_occ(a->tagA, a->flagA, a->tagB, a->flagB);
}

void __fastcall DetourPeaceReturnOcc(const void* tagA, uint8_t flagA, const void* tagB, uint8_t flagB) {
    PeaceReturnOccArgs args{ tagA, flagA, tagB, flagB };
    RunWithCollapseTheatreBundle(&CallOrigPeaceReturnOcc, &args);
}

struct StateReturnOccArgs {
    void*       state;
    const void* tag;
    uint8_t     flag;
};

void CallOrigStateReturnOcc(void* raw) {
    auto* a = static_cast<StateReturnOccArgs*>(raw);
    ScopedDeferEnemiesArea guard;
    g_orig_state_return_occ(a->state, a->tag, a->flag);
}

void __fastcall DetourStateReturnOcc(void* state, const void* tag, uint8_t flag) {
    StateReturnOccArgs args{ state, tag, flag };
    RunWithCollapseTheatreBundle(&CallOrigStateReturnOcc, &args);
}

struct StateSetCtrlArgs {
    void*    state;
    uint32_t new_ctrl_tag;
    uint8_t  update_provs;
    uint8_t  flag;
};

void CallOrigStateSetCtrl(void* raw) {
    auto* a = static_cast<StateSetCtrlArgs*>(raw);
    ScopedDeferEnemiesArea guard;
    g_orig_state_set_ctrl(a->state, a->new_ctrl_tag, a->update_provs, a->flag);
}

void __fastcall DetourStateSetCtrl(void* state, uint32_t new_ctrl_tag, uint8_t update_provs, uint8_t flag) {
    StateSetCtrlArgs args{ state, new_ctrl_tag, update_provs, flag };
    RunWithCollapseTheatreBundle(&CallOrigStateSetCtrl, &args);
}

void __fastcall DetourEnemiesRegisterProvinces(void* area_mgr_raw) {
    auto* mgr = reinterpret_cast<uint8_t*>(area_mgr_raw);
    const int32_t area_cnt = *reinterpret_cast<const int32_t*>(mgr + 0x584);
    if (area_cnt <= 0) return;

    auto* const* areas = *reinterpret_cast<uint8_t* const* const*>(mgr + 0x578);
    const uint8_t* gs = g_gamestate_slot ? *g_gamestate_slot : nullptr;
    const int32_t* tag_to_idx = (gs && g_off_gs_tag_to_idx)
        ? *reinterpret_cast<const int32_t* const*>(gs + g_off_gs_tag_to_idx) : nullptr;

    for (int32_t a = 0; a < area_cnt; ++a) {
        uint8_t* area = areas[a];
        const int32_t prov_cnt = *reinterpret_cast<const int32_t*>(area + 0x2C);
        if (prov_cnt <= 0) continue;

        int32_t tag_idx = 0;
        const uint32_t tag = *reinterpret_cast<const uint32_t*>(area);
        if (tag != 0u) {
            if (tag_to_idx) {
                tag_idx = tag_to_idx[tag];
            } else if (g_orig_tag_get_index) {
                tag_idx = g_orig_tag_get_index(reinterpret_cast<const uint32_t*>(area));
            }
        }
        const int32_t need_sz = tag_idx + 1;

        auto* const* provs = *reinterpret_cast<uint8_t* const* const*>(area + 0x20);
        for (int32_t i = 0; i < prov_cnt; ++i) {
            uint8_t* prov = provs[i];
            const int32_t arr_cap  = *reinterpret_cast<const int32_t*>(prov + 0xD0);
            const int32_t arr_size = *reinterpret_cast<const int32_t*>(prov + 0xD4);
            if (arr_size < arr_cap) {
                auto** arr_data = *reinterpret_cast<uint8_t***>(prov + 0xC8);
                arr_data[arr_size] = area;
                *reinterpret_cast<int32_t*>(prov + 0xD4) = arr_size + 1;
            } else {
                const void* item_ptr = area;
                g_arr8_push_back(prov + 0xC8, &item_ptr);
            }

            int32_t idx_sz = *reinterpret_cast<const int32_t*>(prov + 0xEC);
            if (idx_sz < need_sz) {
                int32_t idx_cap = *reinterpret_cast<const int32_t*>(prov + 0xE8);
                int32_t* idx_data = *reinterpret_cast<int32_t**>(prov + 0xE0);
                if (need_sz > idx_cap) {
                    int32_t new_cap = static_cast<int32_t>(static_cast<float>(idx_cap) * 1.5f);
                    if (need_sz > new_cap) new_cap = need_sz;
                    void* alloc_obj = *reinterpret_cast<void* const*>(prov + 0xF0);
                    auto** vt = *reinterpret_cast<void***>(alloc_obj);
                    using FnAlloc = void*(__fastcall*)(void*, size_t, size_t);
                    using FnFree  = void(__fastcall*)(void*, void*);
                    auto* new_buf = static_cast<int32_t*>(
                        reinterpret_cast<FnAlloc>(vt[1])(alloc_obj, static_cast<size_t>(new_cap) * 4u, 4u));
                    if (idx_sz > 0 && idx_data) {
                        std::memcpy(new_buf, idx_data, static_cast<size_t>(idx_sz) * 4u);
                    }
                    reinterpret_cast<FnFree>(vt[2])(alloc_obj, idx_data);
                    idx_data = new_buf;
                    *reinterpret_cast<int32_t**>(prov + 0xE0) = new_buf;
                    *reinterpret_cast<int32_t*>(prov + 0xE8) = new_cap;
                }
                const int32_t fill_n = need_sz - idx_sz;
                if (fill_n > 0) {
                    std::memset(idx_data + idx_sz, 0xFF, static_cast<size_t>(fill_n) * 4u);
                }
                *reinterpret_cast<int32_t*>(prov + 0xEC) = need_sz;
            }

            const int32_t new_elem_idx = *reinterpret_cast<const int32_t*>(prov + 0xD4) - 1;
            (*reinterpret_cast<int32_t**>(prov + 0xE0))[tag_idx] = new_elem_idx;
        }
    }
}

struct HubScoreMemoEntry {
    uint32_t gen;
    uint32_t key;
    int64_t  base_score;
    int64_t  factor;
};
static_assert(sizeof(HubScoreMemoEntry) == 24);
constexpr uint32_t kHubScoreMemoSlots = 4096u;
constexpr uint32_t kHubScoreMemoMask  = kHubScoreMemoSlots - 1u;
alignas(64) thread_local HubScoreMemoEntry t_hub_score_memo[kHubScoreMemoSlots]{};
thread_local uint32_t t_hub_score_gen = 0u;
bool g_e4_score_accum_opt = true;
alignas(64) std::atomic<uint64_t> g_e4_score_fast_hits{0};

void __fastcall DetourSupplyParallelScoreAccum(void* task_wrap) {
    auto* ctx = *reinterpret_cast<uint8_t**>(reinterpret_cast<uint8_t*>(task_wrap) + 8);
    const int32_t stride = *reinterpret_cast<const int32_t*>(ctx + 0x20);
    const int32_t total  = *reinterpret_cast<const int32_t*>(ctx + 0x18);
    int32_t step = (stride > 0) ? stride : 1;
    if (g_e4_score_accum_opt && total >= 128) {
        int32_t want = total >> 6;
        if (want > 32) want = 32;
        if (want > step) step = want;
    }
    auto* counter = reinterpret_cast<std::atomic<int32_t>*>(ctx);

    int32_t idx = counter->fetch_add(step, std::memory_order_acq_rel);
    if (idx >= total) return;

    uint32_t hgen = ++t_hub_score_gen;
    if (hgen == 0u) {
        std::memset(t_hub_score_memo, 0, sizeof(t_hub_score_memo));
        hgen = 1u;
        t_hub_score_gen = 1u;
    }
    HubScoreMemoEntry* const hmemo = t_hub_score_memo;

    uint8_t* const arr_base = *reinterpret_cast<uint8_t* const*>(*reinterpret_cast<const uint8_t* const*>(ctx + 0x28));
    const uint8_t* const sup_obj = *reinterpret_cast<const uint8_t* const*>(ctx + 0x30);
    const uint8_t* const* const nodes_arr = *reinterpret_cast<const uint8_t* const* const*>(sup_obj + 0x108);
    const int32_t cur_day   = *g_score_day_ptr;
    const int64_t score_mul = *g_score_mul_ptr;
    const int64_t g2        = ComputeGaussSeriesExact(-100000LL);
    constexpr int64_t kHalfSafe    = (1LL << 45);
    constexpr int64_t kFactorSafe  = INT64_MAX / 100000LL;
    uint64_t local_fast_hits = 0u;

    do {
        const int32_t end = (idx + step < total) ? (idx + step) : total;
        for (int32_t i = idx; i < end; ++i) {
            uint8_t* const elem = arr_base + static_cast<size_t>(i) * 0xD8u;
            const int32_t cnt = *reinterpret_cast<const int32_t*>(elem + 0x3C);
            if (cnt <= 0) continue;

            const uint8_t* item = *reinterpret_cast<const uint8_t* const*>(elem + 0x30);
            const uint8_t* const item_end = item + static_cast<size_t>(cnt) * 16u;
            int64_t acc_sum = *reinterpret_cast<const int64_t*>(elem + 0x08);
            uint16_t acc_cnt = *reinterpret_cast<const uint16_t*>(elem + 0x14);

            for (; item != item_end; item += 16u) {
                const uint32_t obj_idx  = *reinterpret_cast<const uint16_t*>(item);
                const uint32_t node_idx = *reinterpret_cast<const uint16_t*>(item + 2);
                const int64_t  bonus    = *reinterpret_cast<const int64_t*>(item + 8);

                const uint32_t hkey = (node_idx << 16) | obj_idx;
                HubScoreMemoEntry& me = hmemo[((hkey * 2654435761u) >> 20) & kHubScoreMemoMask];
                int64_t base_score;
                int64_t factor;
                if (me.gen == hgen && me.key == hkey) {
                    base_score = me.base_score;
                    factor     = me.factor;
                } else {
                    const uint8_t* const node = nodes_arr[node_idx];
                    const uint8_t* const sub  = *reinterpret_cast<const uint8_t* const*>(node + 0x80);
                    const uint8_t* const obj  = *reinterpret_cast<const uint8_t* const*>(sub + 0xB8) +
                                                static_cast<size_t>(obj_idx) * 0xE8u;

                    const int32_t scnt = *reinterpret_cast<const int32_t*>(obj + 0x6C);
                    int64_t ssum = 0;
                    if (scnt > 0) {
                        const uint8_t* p = *reinterpret_cast<const uint8_t* const*>(obj + 0x60);
                        const uint8_t* const pend = p + static_cast<int64_t>(scnt) * 8;
                        do {
                            const uint8_t typ = p[4];
                            if (typ == 1u) {
                                const int32_t id = *reinterpret_cast<const int32_t*>(p);
                                const uint8_t* const n80 = *reinterpret_cast<const uint8_t* const*>(nodes_arr[id] + 0x80);
                                const int64_t v = *reinterpret_cast<const int64_t*>(n80 + 0x138);
                                ssum += (v >= -kHalfSafe && v <= kHalfSafe) ? (v / 2) : ((v * 50000LL) / 100000LL);
                            } else if (typ == 2u) {
                                const int32_t id = *reinterpret_cast<const int32_t*>(p);
                                const uint8_t* const n80 = *reinterpret_cast<const uint8_t* const*>(nodes_arr[id] + 0x80);
                                ssum += *reinterpret_cast<const int64_t*>(n80 + 0x138);
                            }
                            p += 8;
                        } while (p != pend);
                    }

                    const int64_t g1 = ComputeGaussSeriesExact(ssum);
                    const int64_t day_diff = static_cast<int64_t>(cur_day - *reinterpret_cast<const int32_t*>(obj + 0x94));
                    const int64_t term = ((day_diff * score_mul) * 100000LL) / 100000LL;
                    base_score = g1 - term - g2;

                    const int64_t c48 = *reinterpret_cast<const int64_t*>(obj + 0x48);
                    factor = 100000LL;
                    if (c48 != 0LL) {
                        const int64_t denom = *reinterpret_cast<const int64_t*>(obj + 0x38) +
                                              *reinterpret_cast<const int64_t*>(obj + 0x20) + c48;
                        if (denom > 0) {
                            const uint64_t chk = static_cast<uint64_t>(c48) + 0x7FFFFFFFFFFFFFFEULL;
                            const int64_t q = (chk > 0xFFFFFFFFFFFFFFFCULL) ? 0xFFFFFFFFLL : ((c48 * 100000LL) / denom);
                            const int64_t rem = 100000LL - q;
                            if (rem < 0) factor = 0;
                            else if (rem <= 100000LL) factor = rem;
                        }
                    }

                    me.gen        = hgen;
                    me.key        = hkey;
                    me.base_score = base_score;
                    me.factor     = factor;
                }

                const int64_t raw_score = base_score + bonus;
                if (raw_score <= 0) continue;

                int64_t res;
                if (g_e4_score_accum_opt) {
                    if (factor == 0LL) {
                        ++local_fast_hits;
                        continue;
                    }
                    if (factor == 100000LL && raw_score >= -kFactorSafe && raw_score <= kFactorSafe) {
                        res = raw_score;
                        ++local_fast_hits;
                    } else {
                        res = static_cast<int64_t>(
                            static_cast<uint64_t>(raw_score) * static_cast<uint64_t>(factor)) / 100000LL;
                    }
                } else {
                    res = static_cast<int64_t>(
                        static_cast<uint64_t>(raw_score) * static_cast<uint64_t>(factor)) / 100000LL;
                }
                acc_sum += res;
                if (res > 0) ++acc_cnt;
            }
            *reinterpret_cast<int64_t*>(elem + 0x08)  = acc_sum;
            *reinterpret_cast<uint16_t*>(elem + 0x14) = acc_cnt;
        }
        if (end == total) break;
        idx = counter->fetch_add(step, std::memory_order_acq_rel);
    } while (idx < total);

    if (local_fast_hits != 0u) {
        g_e4_score_fast_hits.fetch_add(local_fast_hits, std::memory_order_relaxed);
    }
}

using FnStateGetResAmt    = int64_t*(__fastcall*)(const uint8_t* state, int64_t* out, const uint8_t* res_def, void* tooltip);
using FnStateResExport    = int64_t*(__fastcall*)(const uint8_t* self, int64_t* out, const uint8_t* res_def, int64_t ratio_fp, int64_t arg5, int64_t arg6);
using FnStateExtraRes     = int64_t*(__fastcall*)(const uint8_t* state, int64_t* out, const uint8_t* res_def, void* tooltip);
using FnFixedSqrtWrap     = int64_t*(__fastcall*)(const int64_t* in, int64_t* out);
using FnMapGetDist        = int64_t*(__fastcall*)(const uint8_t* map, int64_t* out, int32_t prov_a, int32_t prov_b);
using FnSupScoreEmplace16 = void*(__fastcall*)(uint8_t* arr, const uint16_t* w0, const uint16_t* w2, const int64_t* v8);
using FnHeap32SiftDown    = void(__fastcall*)(uint8_t* heap_arr, int32_t start_idx);
using FnCanPassStateOwn   = uint8_t(__fastcall*)(void* self, const uint8_t* state, const uint8_t* ctx);
using FnCanNavalSupAdj    = int32_t(__fastcall*)(const uint8_t* p1, const uint8_t* p2, const uint8_t* ctx);

using FnAdjGetEdge        = const uint8_t*(__fastcall*)(const uint8_t* p1, const uint8_t* p2);
using FnAdjCanPassA       = uint8_t(__fastcall*)(const void* elem, const uint8_t* tag_ptr);
using FnAdjGetStratNavy   = const uint8_t*(__fastcall*)(const uint8_t* country);
using FnAdjCheckSea1      = int32_t(__fastcall*)(const void* sea_zone, const uint8_t* tag_ptr);
using FnAdjCheckSea2      = uint8_t(__fastcall*)(const void* sea_zone, const uint8_t* tag_ptr, const void* item);
using FnAdjCheckRule      = uint8_t(__fastcall*)(const uint8_t* tag_ptr, const uint8_t* rule, uint8_t flag);
using FnAdjCanPassB       = uint8_t(__fastcall*)(const void* obj, const uint8_t* tag_ptr);

FnStateGetResAmt    g_orig_state_get_res_amt   = nullptr;
FnStateResExport    g_orig_state_res_export    = nullptr;
FnStateExtraRes     g_state_extra_res_fn       = nullptr;
FnFixedSqrtWrap     g_orig_fixed_sqrt_wrap     = nullptr;
FnMapGetDist        g_orig_map_get_dist        = nullptr;
FnSupScoreEmplace16 g_orig_sup_score_emplace16 = nullptr;
FnHeap32SiftDown    g_orig_heap32_sift_down    = nullptr;
FnCanPassStateOwn   g_orig_can_pass_state_own  = nullptr;
FnCanNavalSupAdj    g_orig_can_naval_sup_adj   = nullptr;

FnAdjGetEdge        g_adj_get_edge             = nullptr;
FnAdjCanPassA       g_adj_can_pass_a           = nullptr;
FnAdjGetStratNavy   g_adj_get_strat_navy       = nullptr;
FnAdjCheckSea1      g_adj_check_sea_1          = nullptr;
FnAdjCheckSea2      g_adj_check_sea_2          = nullptr;
FnAdjCheckRule      g_adj_check_rule           = nullptr;
FnAdjCanPassB       g_adj_can_pass_b           = nullptr;

uint32_t            g_mod_local_res_factor_id  = 0x223u;
uint32_t            g_wave16_17_hooked         = 0;
uint32_t            g_erms_patches             = 0;

inline int64_t FixedSqrtMemoInline(int64_t v) noexcept {
    return FixedSqrtMemoLookup(v);
}

inline int64_t FixedSqrtWrapperCore(int64_t v) noexcept {
    if (v <= 10000LL) {
        const int64_t s = FixedSqrtMemoInline(v * 100LL);
        return (s * 10000LL) / 100000LL;
    }
    int32_t scale_pow = 0;
    while (v >= 3000000000LL) {
        v = (v * 1000LL) / 100000LL;
        ++scale_pow;
    }
    int64_t res = FixedSqrtMemoInline(v);
    for (int32_t i = 0; i < scale_pow; ++i) {
        res *= 10LL;
    }
    return res;
}

int64_t* __fastcall DetourStateGetResourceAmount(
    const uint8_t* state, int64_t* out, const uint8_t* res_def, void* tooltip) noexcept {
    if (tooltip != nullptr) {
        return g_orig_state_get_res_amt(state, out, res_def, tooltip);
    }
    int64_t base_v = 0;
    DetourStateGetResBase(state, &base_v, res_def, nullptr);

    const auto* mod_view = reinterpret_cast<const CModifierView*>(state + 0x558);
    const FnModGetVal mod_get_fn = (g_mod_hooked && g_mod_def_db_slot)
        ? &DetourModifierGetValue
        : (g_sres_mod_get_fn ? g_sres_mod_get_fn : &DetourModifierGetValue);
    int64_t add_v = 0;
    if (state[0x1B4] != 0u) {
        mod_get_fn(mod_view, &add_v, *reinterpret_cast<const uint32_t*>(res_def + 0xF0));
    }

    const int64_t res_idx = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(res_def + 0xD8));
    const uint8_t* const arr1c0 = *reinterpret_cast<const uint8_t* const*>(state + 0x1C0);
    const int64_t extra_v = *reinterpret_cast<const int64_t*>(arr1c0 + (res_idx << 4));

    int64_t m1_raw = 0;
    mod_get_fn(mod_view, &m1_raw, *reinterpret_cast<const uint32_t*>(res_def + 0xF4));
    const int64_t m1 = (m1_raw + 100000LL > 0) ? (m1_raw + 100000LL) : 0;

    int64_t m2_raw = 0;
    mod_get_fn(mod_view, &m2_raw, g_mod_local_res_factor_id);
    const int64_t m2 = (m2_raw + 100000LL > 0) ? (m2_raw + 100000LL) : 0;

    const int64_t sum = base_v + add_v + extra_v;
    const int64_t t1  = (sum * m1) / 100000LL;
    *out = (t1 * m2) / 100000LL;
    return out;
}

int64_t* __fastcall DetourStateResourceExportCalc(
    const uint8_t* self, int64_t* out, const uint8_t* res_def,
    int64_t ratio_fp, int64_t arg5_mult, int64_t arg6_mult) noexcept {
    if (!DetourStateCtrlMatch(self, res_def)) {
        *out = 0;
        return out;
    }
    const uint8_t* const state = *reinterpret_cast<const uint8_t* const*>(self + 0x80);
    int64_t extra_v = 0;
    if (*reinterpret_cast<const int32_t*>(state + 0x8BC) != 0 || state[0x1B5] != 0u) {
        g_state_extra_res_fn(state, &extra_v, res_def, nullptr);
    }

    const int32_t res_id = *reinterpret_cast<const int32_t*>(res_def + 0xD8);
    const int64_t* const arr90 = *reinterpret_cast<const int64_t* const*>(self + 0x90);
    const int64_t slot90_v = arr90[static_cast<int64_t>(res_id) * 2];

    int64_t res_out = 0;
    DetourStateResOutput(self, &res_out, res_id, ratio_fp, arg6_mult, 1u);

    const int64_t t1 = (slot90_v * arg5_mult) / 100000LL;
    const int64_t t2 = (t1 * ratio_fp) / 100000LL;
    const int64_t net = (res_out - t2) + extra_v;

    int64_t mod_fc = 0;
    const FnModGetVal mod_get_fn = (g_mod_hooked && g_mod_def_db_slot)
        ? &DetourModifierGetValue
        : (g_sres_mod_get_fn ? g_sres_mod_get_fn : &DetourModifierGetValue);
    mod_get_fn(reinterpret_cast<const CModifierView*>(state + 0x558),
               &mod_fc, *reinterpret_cast<const uint32_t*>(res_def + 0xFC));

    const int64_t pos = (net > 0) ? net : 0;
    const int64_t scaled = (pos * (*reinterpret_cast<const int64_t*>(self + 0x348))) / 100000LL;
    *out = scaled - mod_fc;
    return out;
}

int64_t* __fastcall DetourFixedSqrtWrapper(const int64_t* in, int64_t* out) noexcept {
    *out = FixedSqrtWrapperCore(*in);
    return out;
}

constexpr uint32_t kD2LutLoSize  = 262144u;
constexpr uint32_t kD2LutHiSize  = 16384u;
constexpr uint32_t kD2LutMidSize = 65536u;
constexpr uint32_t kD2LutMidMask = kD2LutMidSize - 1u;

bool g_e4_d2_lut_enabled = true;
alignas(64) std::atomic<uint32_t> g_d2_lut_lo[kD2LutLoSize]{};
alignas(64) std::atomic<uint32_t> g_d2_lut_hi[kD2LutHiSize]{};
alignas(64) std::atomic<uint64_t> g_d2_lut_mid[kD2LutMidSize]{};
alignas(64) std::atomic<uint64_t> g_e4_d2_lut_hits{0};

__forceinline void IncD2LutHitBatched() noexcept {
    thread_local uint32_t t_cnt = 0u;
    const uint32_t n = ++t_cnt;
    if (n == 1u) {
        g_e4_d2_lut_hits.fetch_add(1u, std::memory_order_relaxed);
    } else if (n >= 257u) {
        g_e4_d2_lut_hits.fetch_add(256u, std::memory_order_relaxed);
        t_cnt = 1u;
    }
}

__forceinline int64_t LookupMapDistD2Exact(int32_t d2) noexcept {
    if (d2 <= 0) return 0LL;
    const uint32_t ud2 = static_cast<uint32_t>(d2);
    if (!g_e4_d2_lut_enabled) {
        if ((ud2 & 0xFFE00000u) != 0u) {
            return FixedSqrtWrapperCore(static_cast<int64_t>(ud2 >> 10u) * 100000LL) << 5;
        }
        return FixedSqrtWrapperCore(static_cast<int64_t>(ud2) * 100000LL);
    }
    if (ud2 < kD2LutLoSize) {
        uint32_t v = g_d2_lut_lo[ud2].load(std::memory_order_relaxed);
        if (v != 0u) {
            IncD2LutHitBatched();
            return static_cast<int64_t>(v);
        }
        v = static_cast<uint32_t>(FixedSqrtWrapperCore(static_cast<int64_t>(ud2) * 100000LL));
        g_d2_lut_lo[ud2].store(v, std::memory_order_relaxed);
        return static_cast<int64_t>(v);
    }
    if ((ud2 & 0xFFE00000u) != 0u) {
        const uint32_t k = ud2 >> 10u;
        if (k < kD2LutHiSize) {
            uint32_t v = g_d2_lut_hi[k].load(std::memory_order_relaxed);
            if (v != 0u) {
                IncD2LutHitBatched();
                return static_cast<int64_t>(v);
            }
            const int64_t res = FixedSqrtWrapperCore(static_cast<int64_t>(k) * 100000LL) << 5;
            g_d2_lut_hi[k].store(static_cast<uint32_t>(res), std::memory_order_relaxed);
            return res;
        }
        return FixedSqrtWrapperCore(static_cast<int64_t>(k) * 100000LL) << 5;
    }
    const uint32_t mid_idx = ((ud2 * 2654435761u) >> 16u) & kD2LutMidMask;
    const uint64_t cur = g_d2_lut_mid[mid_idx].load(std::memory_order_relaxed);
    if (static_cast<uint32_t>(cur >> 32u) == ud2) {
        IncD2LutHitBatched();
        return static_cast<int64_t>(static_cast<uint32_t>(cur));
    }
    const uint32_t v = static_cast<uint32_t>(FixedSqrtWrapperCore(static_cast<int64_t>(ud2) * 100000LL));
    g_d2_lut_mid[mid_idx].store((static_cast<uint64_t>(ud2) << 32u) | static_cast<uint64_t>(v),
                                std::memory_order_relaxed);
    return static_cast<int64_t>(v);
}

int64_t* __fastcall DetourMapGetDistance(
    const uint8_t* map, int64_t* out, int32_t prov_a, int32_t prov_b) noexcept {
    if (prov_a == prov_b) {
        *out = 0;
        return out;
    }
    const int32_t max_p = *reinterpret_cast<const int32_t*>(map + 0x274);
    const uint8_t* const* const provs = *reinterpret_cast<const uint8_t* const* const*>(map + 0x268);
    const uint8_t* const pb = provs[(prov_b >= 1 && prov_b < max_p) ? prov_b : 0];
    const uint8_t* const pa = provs[(prov_a >= 1 && prov_a < max_p) ? prov_a : 0];

    const uint64_t pos_b = *reinterpret_cast<const uint64_t*>(pb + 0xB0);
    const uint64_t pos_a = *reinterpret_cast<const uint64_t*>(pa + 0xB0);
    const int32_t bx = static_cast<int32_t>(pos_b & 0xFFFFFFFFu);
    const int32_t by = static_cast<int32_t>(pos_b >> 32);
    const int32_t ax = static_cast<int32_t>(pos_a & 0xFFFFFFFFu);
    const int32_t ay = static_cast<int32_t>(pos_a >> 32);

    const int32_t dx = ax - bx;
    const int32_t dy = ay - by;
    const int32_t abs_dx = (dx < 0) ? -dx : dx;
    const int32_t map_w = *reinterpret_cast<const int32_t*>(map + 0x40);
    const int32_t eff_dx = (abs_dx <= (map_w / 2)) ? dx : (map_w - abs_dx);
    const int32_t d2 = eff_dx * eff_dx + dy * dy;

    *out = LookupMapDistD2Exact(d2);
    return out;
}

struct SupplyScoreItem16 {
    uint16_t w0;
    uint16_t w2;
    uint32_t pad4;
    int64_t  v8;
};
static_assert(sizeof(SupplyScoreItem16) == 16);

void* __fastcall DetourSupplyScoreEmplace16(
    uint8_t* arr, const uint16_t* w0, const uint16_t* w2, const int64_t* v8) noexcept {
    const int32_t sz  = *reinterpret_cast<const int32_t*>(arr + 0x0C);
    const int32_t cap = *reinterpret_cast<const int32_t*>(arr + 0x08);
    if (sz != cap) {
        auto* const dst = *reinterpret_cast<SupplyScoreItem16**>(arr) + sz;
        dst->w0 = *w0;
        dst->w2 = *w2;
        dst->v8 = *v8;
        *reinterpret_cast<int32_t*>(arr + 0x0C) = sz + 1;
        return dst;
    }
    return g_orig_sup_score_emplace16(arr, w0, w2, v8);
}

uint8_t __fastcall DetourCanPassStateOwner(void* /*self*/, const uint8_t* state, const uint8_t* ctx) noexcept {
    const uint32_t t1 = *reinterpret_cast<const uint32_t*>(ctx + 0x30);
    const uint32_t t2 = *reinterpret_cast<const uint32_t*>(ctx + 0x34);
    const uint32_t sc = *reinterpret_cast<const uint32_t*>(state + 0xCC);
    if (t1 == sc || t2 == sc) return 1u;

    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t* const tag_to_idx = *reinterpret_cast<const int32_t* const*>(gs + g_off_gs_tag_to_idx);
    const int32_t idx_sc = (sc != 0u) ? tag_to_idx[sc] : 0;
    const int32_t idx_t1 = (t1 != 0u) ? tag_to_idx[t1] : 0;
    if (t1 != 0u && sc != 0u && idx_t1 == idx_sc) return 1u;
    const int32_t idx_t2 = (t2 != 0u) ? tag_to_idx[t2] : 0;
    if (t2 != 0u && sc != 0u && idx_t2 == idx_sc) return 1u;

    const uint8_t* const* const countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);
    const uint8_t* const c1 = countries[idx_t1];
    const uint8_t* const rels1 = *reinterpret_cast<const uint8_t* const*>(c1 + 0xF88);
    const uint8_t* const r1 = (*reinterpret_cast<const uint8_t* const* const*>(rels1 + 8))[idx_sc];
    const uint8_t* const c2 = countries[idx_t2];
    const uint8_t* const rels2 = *reinterpret_cast<const uint8_t* const*>(c2 + 0xF88);
    const uint8_t* const r2 = (*reinterpret_cast<const uint8_t* const* const*>(rels2 + 8))[idx_sc];
    if (!r1 || !r2) return 0u;

    const uint8_t* const w1 = *reinterpret_cast<const uint8_t* const*>(r1 + 0x2E8);
    if (w1 && w1[0x49] == 0u) return 0u;

    const uint8_t* const w2 = *reinterpret_cast<const uint8_t* const*>(r2 + 0x2E8);
    if (w2 && w2[0x49] == 0u) return 0u;

    return (*reinterpret_cast<const uint64_t*>(r2 + 0x2F8) != 0ULL) ? 0u : 1u;
}

uint32_t g_off_sr_naval_valid = 0xA0u;
uint32_t g_off_sr_sea_zone    = 0xE8u;

int32_t __fastcall DetourCanNavalSupplyAdj(const uint8_t* p1, const uint8_t* p2, const uint8_t* ctx) {
    if (!p2 || *reinterpret_cast<const int64_t*>(p2 + g_off_sr_naval_valid) <= 0) return 2;

    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t* const tag_to_idx = *reinterpret_cast<const int32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint8_t* const* const countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);

    if (!p1) {
        const uint32_t tag8 = *reinterpret_cast<const uint32_t*>(ctx + 8);
        if (static_cast<int32_t>(tag8) <= 0) return 3;
        const uint8_t* const ctry = countries[tag_to_idx[tag8]];
        const uint8_t* const snavy = g_adj_get_strat_navy(ctry);
        const uint8_t* const arr_b0 = *reinterpret_cast<const uint8_t* const*>(snavy + 0xB0);
        const uint8_t st = arr_b0[*reinterpret_cast<const int32_t*>(p2 + 0x58)];
        if (st == 2u) return 0;
        if (st == 1u) return (ctx[0x58] == 0u) ? 1 : 0;
        return 3;
    }

    const uint8_t* const edge = g_adj_get_edge(p1, p2);
    if (!edge || (edge[0] & 2u) == 0u) return 0;

    uint8_t flag78 = 0u;
    const uint32_t tag8 = *reinterpret_cast<const uint32_t*>(ctx + 8);
    if (static_cast<int32_t>(tag8) > 0) {
        if (edge[0x58] == 0u) {
            const void* const* it  = *reinterpret_cast<const void* const* const*>(edge + 0x40);
            const int32_t      cnt = *reinterpret_cast<const int32_t*>(edge + 0x4C);
            bool ok = false;
            for (int32_t i = 0; i < cnt; ++i) {
                if (g_adj_can_pass_a(it[i], ctx + 8)) { ok = true; break; }
            }
            if (!ok) return 2;
        }

        const uint8_t* const ctry = countries[tag_to_idx[tag8]];
        const uint8_t* const snavy = g_adj_get_strat_navy(ctry);
        const uint8_t* const arr_b0 = *reinterpret_cast<const uint8_t* const*>(snavy + 0xB0);
        const uint8_t st2 = arr_b0[*reinterpret_cast<const int32_t*>(p2 + 0x58)];
        if (st2 == 2u) return 0;
        const uint8_t st1 = arr_b0[*reinterpret_cast<const int32_t*>(p1 + 0x58)];
        if (st1 == 2u) return 0;
        if (st1 == 1u || (*reinterpret_cast<const uint8_t* const*>(ctx + 0x60) != p2 && st2 == 1u)) {
            flag78 = 1u;
            if (ctx[0x58] != 0u) return 0;
        }

        const int32_t n1c = *reinterpret_cast<const int32_t*>(ctx + 0x1C);
        if (n1c != 0) {
            const void* const sz2 = *reinterpret_cast<const void* const*>(p2 + g_off_sr_sea_zone);
            const void* const sz1 = *reinterpret_cast<const void* const*>(p1 + g_off_sr_sea_zone);
            if (g_adj_check_sea_1(sz2, ctx + 8) == 2 || g_adj_check_sea_1(sz1, ctx + 8) == 2) return 0;
            const uint8_t* const items = *reinterpret_cast<const uint8_t* const*>(ctx + 0x10);
            for (int32_t i = 0; i < n1c; ++i) {
                if (g_adj_check_sea_2(sz2, ctx + 8, items + static_cast<size_t>(i) * 8u)) return 0;
            }
            for (int32_t i = 0; i < n1c; ++i) {
                if (g_adj_check_sea_2(sz1, ctx + 8, items + static_cast<size_t>(i) * 8u)) return 0;
            }
        }
    }

    if (edge[0x58] == 0u) {
        const int32_t n1c = *reinterpret_cast<const int32_t*>(edge + 0x1C);
        const uint8_t* const* const rules = *reinterpret_cast<const uint8_t* const* const*>(edge + 0x10);
        bool passed = false;
        for (int32_t i = 0; i < n1c; ++i) {
            const uint8_t* const rule = rules[i];
            const void* const obj = *reinterpret_cast<const void* const*>(rule);
            if (rule[0x10] == 1u) {
                if (g_adj_check_rule(ctx, rule, 1u)) continue;
                if (obj && !g_adj_can_pass_b(obj, ctx)) continue;
                if (g_adj_check_rule(ctx + 4, rule, 1u)) continue;
                if (obj && !g_adj_can_pass_b(obj, ctx + 4)) continue;
                passed = true;
                break;
            } else {
                if (!obj) { passed = true; break; }
                if (!g_adj_can_pass_b(obj, ctx)) continue;
                if (g_adj_can_pass_b(obj, ctx + 4)) { passed = true; break; }
            }
        }
        if (!passed) return 2;
    }

    return (flag78 != 0u) ? 1 : 3;
}

struct Heap32Elem {
    int64_t  cost;
    uint64_t data08;
    uint16_t w10;
    uint16_t w12;
    uint16_t w14;
    uint16_t w16;
    uint8_t  b18;
    uint8_t  flags19;
    uint8_t  pad[6];
};
static_assert(sizeof(Heap32Elem) == 32);
static_assert(alignof(Heap32Elem) <= 8);

__forceinline void CopyHeap32Unaligned(Heap32Elem* dst, const Heap32Elem* src) noexcept {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(reinterpret_cast<const uint8_t*>(src) + 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), lo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(reinterpret_cast<uint8_t*>(dst) + 16), hi);
}

inline bool Heap32Higher(const Heap32Elem& a, const Heap32Elem& b) noexcept {
    if (a.cost != b.cost) return a.cost > b.cost;
    const uint8_t ab = (a.flags19 >> 2) & 1u;
    const uint8_t bb = (b.flags19 >> 2) & 1u;
    if (ab != bb) return ab > bb;
    if (a.w16 != b.w16) return a.w16 < b.w16;
    return a.w10 < b.w10;
}

void __fastcall DetourHeap32SiftDown(uint8_t* heap_arr, int32_t start_idx) noexcept {
    const int32_t n = *reinterpret_cast<const int32_t*>(heap_arr + 0x0C);
    int32_t left = start_idx * 2 + 1;
    if (left >= n) return;

    auto* const arr = *reinterpret_cast<Heap32Elem**>(heap_arr);
    Heap32Elem val;
    CopyHeap32Unaligned(&val, &arr[start_idx]);
    int32_t hole = start_idx;

    while (left + 1 < n) {
        const int32_t best = Heap32Higher(arr[left], arr[left + 1]) ? left : (left + 1);
        CopyHeap32Unaligned(&arr[hole], &arr[best]);
        hole = best;
        left = hole * 2 + 1;
    }
    if (left < n) {
        CopyHeap32Unaligned(&arr[hole], &arr[left]);
        hole = left;
    }

    while (hole > start_idx) {
        const int32_t parent = (hole - 1) >> 1;
        if (!Heap32Higher(val, arr[parent])) break;
        CopyHeap32Unaligned(&arr[hole], &arr[parent]);
        hole = parent;
    }
    CopyHeap32Unaligned(&arr[hole], &val);
}

uint32_t g_wave18_19_hooked = 0;
uint32_t g_wx_micro_stubs   = 0;

using FnIsAlliedSlowW18 = uint8_t(__fastcall*)(const uint8_t* ctry, const uint32_t* other_tag, uint8_t chk_mil, uint8_t chk_sub);
FnIsAlliedSlowW18 g_orig_is_allied_slow = nullptr;
uint32_t          g_ally_rel_type_id    = 0x30D1u;

uint8_t __fastcall DetourIsAlliedSlow(
    const uint8_t* ctry, const uint32_t* other_tag, uint8_t chk_mil, uint8_t chk_sub) noexcept {
    const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(ctry + 0xF88);
    const int64_t oidx = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(other_tag + 1));
    const uint8_t* const* const rels = *reinterpret_cast<const uint8_t* const* const*>(dip + 8);
    const uint8_t* const rel = rels[oidx];

    const uint8_t* const p2e8 = *reinterpret_cast<const uint8_t* const*>(rel + 0x2E8);
    if (p2e8 != nullptr && p2e8[0x49] == 0u) return 0u;

    if (chk_mil != 0u) {
        if (*reinterpret_cast<const uint64_t*>(rel + 0x2A0) != 0ULL) return 1u;
        if (chk_sub != 0u && *reinterpret_cast<const uint64_t*>(rel + 0x2B0) != 0ULL) return 1u;
    }

    const uint64_t faction_a = *reinterpret_cast<const uint64_t*>(dip + 0x2D8);
    if (faction_a != 0ULL) {
        const uint8_t* const other_ctry = reinterpret_cast<const uint8_t*>(DetourTagGetCountry(other_tag));
        const uint8_t* const other_dip  = *reinterpret_cast<const uint8_t* const*>(other_ctry + 0xF88);
        if (*reinterpret_cast<const uint64_t*>(other_dip + 0x2D8) == faction_a) return 1u;
    }

    const uint8_t* const p288 = *reinterpret_cast<const uint8_t* const*>(rel + 0x288);
    if (p288 != nullptr && *reinterpret_cast<const uint32_t*>(p288 + 8) == g_ally_rel_type_id) {
        const uint32_t rtag = *reinterpret_cast<const uint32_t*>(rel + 0x50);
        const uint32_t a10  = *reinterpret_cast<const uint32_t*>(p288 + 0x10);
        if (a10 == rtag || (a10 != 0u && rtag != 0u &&
            DetourTagIsSame(reinterpret_cast<const uint32_t*>(p288 + 0x10), rtag))) {
            return 1u;
        }
        const uint32_t a14  = *reinterpret_cast<const uint32_t*>(p288 + 0x14);
        if (a14 == rtag || (a14 != 0u && rtag != 0u &&
            DetourTagIsSame(reinterpret_cast<const uint32_t*>(p288 + 0x14), rtag))) {
            return 1u;
        }
    }
    return 0u;
}

using FnWeatherHourly    = void(__fastcall*)(uint8_t* self, int32_t id, const int64_t* vec3, int32_t hour);
using FnWeatherModClear  = void(__fastcall*)(uint8_t* mod);
using FnWeatherModGetDef = const uint8_t*(__fastcall*)();
using FnWeatherModAdd    = void(__fastcall*)(uint8_t* mod, const void* def, int64_t val, int32_t a4, void* a5);

FnWeatherHourly    g_orig_weather_hourly  = nullptr;
const int64_t*     g_weather_const_sub    = nullptr;
const int64_t*     g_weather_const_mul    = nullptr;
const uint8_t*     g_weather_log_flag     = nullptr;
FnWeatherModClear  g_weather_mod_clear    = nullptr;
FnWeatherModGetDef g_weather_mod_getdef   = nullptr;
FnWeatherModAdd    g_weather_mod_add      = nullptr;

void __fastcall DetourWeatherHourlyMath(uint8_t* self, int32_t id, const int64_t* vec3, int32_t hour) noexcept {
    if (g_weather_log_flag && *g_weather_log_flag != 0u) {
        g_orig_weather_hourly(self, id, vec3, hour);
        return;
    }
    const int32_t h_mod = hour % 24;
    const int64_t h_fp  = static_cast<int64_t>(h_mod) * 100000LL;
    const int64_t day_frac = (h_fp * 100000LL) / 2400000LL;
    int64_t phase = *reinterpret_cast<const int64_t*>(self + 0x248) + day_frac;
    phase -= (phase / 100000LL) * 100000LL;

    const int64_t* const row = reinterpret_cast<const int64_t*>(self + static_cast<int64_t>(h_mod) * 24LL);
    const int64_t dot = (vec3[2] * row[2]) / 100000LL
                      + (vec3[1] * row[1]) / 100000LL
                      + (vec3[0] * row[0]) / 100000LL;
    int64_t val = ((dot - *g_weather_const_sub) * (*g_weather_const_mul)) / 100000LL;
    if (val < 0LL) val = 0LL;
    else if (val > 100000LL) val = 100000LL;

    *reinterpret_cast<int64_t*>(self + 0x240) = val;
    *reinterpret_cast<int32_t*>(self + 0x260) = (static_cast<int32_t>(phase) * 3) / 12500 + 1;

    if (*reinterpret_cast<const int64_t*>(self + 0x268) != val) {
        g_weather_mod_clear(self + 0x280);
        const int64_t cur_v = *reinterpret_cast<const int64_t*>(self + 0x240);
        if (cur_v > 0LL) {
            const uint8_t* def_obj = g_weather_mod_getdef();
            g_weather_mod_add(self + 0x280, *reinterpret_cast<const void* const*>(def_obj + 0x58), cur_v, -1, nullptr);
        }
        *reinterpret_cast<int64_t*>(self + 0x268) = *reinterpret_cast<const int64_t*>(self + 0x240);
    }
}

using FnSupUnitWeight = void(__fastcall*)(const uint8_t* const* ctx_ptr, const int32_t* range);
FnSupUnitWeight g_orig_sup_unit_weight  = nullptr;
const int64_t*  g_sup_unit_weight_mul   = nullptr;

uint32_t g_off_sr_weight_a = 0x98u;
uint32_t g_off_sr_weight_b = 0xA8u;

void __fastcall DetourSupplyUnitWeight(const uint8_t* const* ctx_ptr, const int32_t* range) noexcept {
    int32_t cur = range[0];
    const int32_t end = range[1];
    if (cur == end) return;

    const uint8_t* const ctx     = *ctx_ptr;
    const uint8_t* const map_obj = *reinterpret_cast<const uint8_t* const*>(ctx);
    const int32_t prov_cnt       = *reinterpret_cast<const int32_t*>(map_obj + 0x2EC);
    const uint8_t* const* const provs = *reinterpret_cast<const uint8_t* const* const*>(map_obj + 0x2E0);
    uint8_t* const out_flags     = *reinterpret_cast<uint8_t* const*>(ctx + 8);
    const uint32_t my_tag        = *reinterpret_cast<const uint32_t*>(ctx + 0x10);
    const uint8_t* const allied_lut = *reinterpret_cast<const uint8_t* const*>(ctx + 0x18);
    const int32_t target_cidx    = *reinterpret_cast<const int32_t*>(ctx + 0x20);
    const uint64_t target_d0     = *reinterpret_cast<const uint64_t*>(ctx + 0x28);
    const int64_t weight_mul     = *g_sup_unit_weight_mul;

    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint32_t my_idx = my_tag ? tag_to_idx[my_tag] : 0u;

    for (; cur != end; ++cur) {
        const uint8_t* const prov = (cur >= 1 && cur < prov_cnt) ? provs[cur] : nullptr;
        if (!prov) {
            out_flags[cur] = 0u;
            continue;
        }
        const int64_t v98 = *reinterpret_cast<const int64_t*>(prov + g_off_sr_weight_a);
        if (v98 <= 0LL) {
            out_flags[cur] = 0u;
            continue;
        }
        const int32_t ucnt = *reinterpret_cast<const int32_t*>(prov + 0x24);
        const int64_t va8  = *reinterpret_cast<const int64_t*>(prov + g_off_sr_weight_b);
        const uint8_t* const* ucur = *reinterpret_cast<const uint8_t* const* const*>(prov + 0x18);
        const uint8_t* const* const uend = ucur + ucnt;

        const int64_t prod = (static_cast<int64_t>(ucnt) * v98 * weight_mul) / 100000LL;
        int64_t q = prod / 100000LL;
        if (prod - q * 100000LL < 0LL) --q;
        const int32_t thresh = (static_cast<int32_t>(q) < 1) ? 1 : static_cast<int32_t>(q);

        uint8_t flags = 0u;
        uint8_t has_target = 0u;
        int32_t allied_cnt = 0;

        for (; ucur != uend; ++ucur) {
            const uint8_t* const u = *ucur;
            if (va8 < 100000LL) {
                const uint8_t* const def = *reinterpret_cast<const uint8_t* const*>(u + 0xB8);
                if ((def[0xD2] & 1u) == 0u) continue;
            }
            const uint32_t utag = *reinterpret_cast<const uint32_t*>(u + 0x188);
            const uint32_t uidx = utag ? tag_to_idx[utag] : 0u;
            if (my_tag == utag || (my_tag != 0u && utag != 0u && my_idx == uidx)) {
                flags |= 1u;
                if (flags == 7u) break;
                continue;
            }
            if (allied_lut[uidx] != 0u) {
                ++allied_cnt;
                if (!has_target && static_cast<int32_t>(uidx) == target_cidx &&
                    *reinterpret_cast<const uint64_t*>(u + 0xD0) == target_d0) {
                    has_target = 1u;
                }
                if (allied_cnt >= thresh) {
                    flags |= 2u;
                    if (has_target) flags |= 4u;
                }
                if (flags == 7u) break;
            }
        }
        if (allied_cnt > 0 && flags == 0u) {
            flags = has_target ? 6u : 2u;
        }
        out_flags[cur] = flags;
    }
}

using FnSupProvCollect = void(__fastcall*)(uint8_t* self, const uint8_t* prov, const uint8_t* const* sys_ptr, RobinHoodMap24* memo_map);
FnSupProvCollect g_orig_sup_prov_collect = nullptr;

void __fastcall DetourSupplyProvCollect(
    uint8_t* self, const uint8_t* prov, const uint8_t* const* sys_ptr, RobinHoodMap24* memo_map) noexcept {
    const uint32_t* tcur = *reinterpret_cast<const uint32_t* const*>(self + 0xE8);
    const uint32_t* const tend = tcur + *reinterpret_cast<const int32_t*>(self + 0xF4);
    if (tcur == tend) return;

    const uint8_t* const p78 = *reinterpret_cast<const uint8_t* const*>(prov + 0x78);
    int32_t local_id = *reinterpret_cast<const int32_t*>(p78 + 8);
    const uint8_t* const sys_base = *sys_ptr;
    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    constexpr int64_t kSentinel = 0x53E2D620FB40LL;

    for (; tcur != tend; ++tcur) {
        const uint32_t raw_tag = *tcur;
        const int64_t tidx = raw_tag ? static_cast<int64_t>(tag_to_idx[raw_tag]) : 0LL;
        const uint8_t* const ctry_sup = sys_base + tidx * 0x320LL;
        const uint8_t* ecur = *reinterpret_cast<const uint8_t* const*>(ctry_sup + 0x1B8);
        const uint8_t* const eend = ecur + static_cast<int64_t>(*reinterpret_cast<const int32_t*>(ctry_sup + 0x1C4)) * 16LL;

        for (; ecur != eend; ecur += 16) {
            const uint8_t* const node = *reinterpret_cast<const uint8_t* const*>(ecur + 8);
            if (node[0x1E] != 0u) continue;

            const int32_t pid = *reinterpret_cast<const int32_t*>(node + 0x18);
            int64_t dist_val = -100000LL;
            if (pid < 0 || !hoi4_accel::TryTlsSupplyMemoProbe(memo_map, static_cast<uint32_t>(pid), dist_val)) {
                uint32_t h = static_cast<uint32_t>(pid);
                h = (h ^ (h >> 16)) * 0x45D9F3Bu;
                h = (h ^ (h >> 16)) * 0x45D9F3Bu;
                h = h ^ (h >> 16);
                const int64_t midx = static_cast<int64_t>(memo_map->mask) & static_cast<int64_t>(static_cast<int32_t>(h));
                const uint8_t* b = memo_map->buckets + midx * 0x18;
                uint8_t psl = 1u;
                if (b[4] >= psl) {
                    do {
                        if (*reinterpret_cast<const int32_t*>(b + 8) == pid) {
                            dist_val = *reinterpret_cast<const int64_t*>(b + 16);
                            break;
                        }
                        b += 0x18;
                        ++psl;
                    } while (psl <= b[4]);
                }
            }
            if (dist_val == -100000LL) {
                DetourSupplyMemoLookup(self, &dist_val, pid, &local_id, memo_map);
            }
            if (dist_val == kSentinel) continue;

            const int32_t cap = *reinterpret_cast<const int32_t*>(self + 0x220);
            const int32_t sz  = *reinterpret_cast<const int32_t*>(self + 0x224);
            if (sz != cap) {
                uint8_t* const dst = *reinterpret_cast<uint8_t* const*>(self + 0x218) + static_cast<int64_t>(sz) * 24LL;
                std::memcpy(dst, ecur, 16u);
                *reinterpret_cast<int64_t*>(dst + 16) = dist_val;
                *reinterpret_cast<int32_t*>(self + 0x224) = sz + 1;
            } else {
                int32_t new_cap = static_cast<int32_t>(static_cast<float>(cap) * 1.5f);
                if (new_cap < sz + 1) new_cap = sz + 1;
                void* const alloc = *reinterpret_cast<void* const*>(self + 0x228);
                auto* const vtbl = *reinterpret_cast<void* const* const*>(alloc);
                using FnAlloc = uint8_t*(__fastcall*)(void*, size_t, size_t);
                using FnFree  = void(__fastcall*)(void*, void*);
                uint8_t* const nbuf = reinterpret_cast<FnAlloc>(vtbl[1])(alloc, static_cast<size_t>(new_cap) * 24u, 8u);
                std::memcpy(nbuf + static_cast<int64_t>(sz) * 24LL, ecur, 16u);
                *reinterpret_cast<int64_t*>(nbuf + static_cast<int64_t>(sz) * 24LL + 16) = dist_val;
                uint8_t* const old_buf = *reinterpret_cast<uint8_t* const*>(self + 0x218);
                if (sz > 0) std::memcpy(nbuf, old_buf, static_cast<size_t>(sz) * 24u);
                *reinterpret_cast<int32_t*>(self + 0x224) = 0;
                reinterpret_cast<FnFree>(vtbl[2])(alloc, old_buf);
                *reinterpret_cast<uint8_t**>(self + 0x218) = nbuf;
                *reinterpret_cast<int32_t*>(self + 0x220) = new_cap;
                *reinterpret_cast<int32_t*>(self + 0x224) = sz + 1;
            }
        }
    }
}

using FnAirWingFlagSum   = int32_t(__fastcall*)(const uint8_t* ctry, uint64_t flag_mask);
using FnAirGetBasesList  = const uint8_t*(__fastcall*)(const uint8_t* ctry);
FnAirWingFlagSum  g_orig_air_wing_flag_sum = nullptr;
FnAirGetBasesList g_air_get_bases_list     = nullptr;
uint32_t          g_off_airwing_def_flags  = 0x5A8u;

int32_t __fastcall DetourAirWingFlagSum(const uint8_t* ctry, uint64_t flag_mask) noexcept {
    const uint8_t* const list = g_air_get_bases_list(ctry);
    const uint8_t* const* cur = *reinterpret_cast<const uint8_t* const* const*>(list + 0x10);
    const uint8_t* const* const end = cur + *reinterpret_cast<const int32_t*>(list + 0x1C);
    if (cur == end) return 0;

    const uint32_t raw_tag = *reinterpret_cast<const uint32_t*>(ctry + 8);
    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const int32_t tidx = raw_tag ? static_cast<int32_t>(tag_to_idx[raw_tag]) : 0;

    int32_t total = 0;
    for (; cur != end; ++cur) {
        const uint8_t* const ab = *cur;
        if (tidx >= *reinterpret_cast<const int32_t*>(ab + 0x3C)) continue;
        const uint8_t* const* const entries = *reinterpret_cast<const uint8_t* const* const*>(ab + 0x30);
        const uint8_t* const entry = entries[tidx];
        if (!entry) continue;

        const uint8_t* const* wcur = *reinterpret_cast<const uint8_t* const* const*>(entry + 0xB8);
        const uint8_t* const* const wend = wcur + *reinterpret_cast<const int32_t*>(entry + 0xC4);
        for (; wcur != wend; ++wcur) {
            const uint8_t* const w   = *wcur;
            const uint8_t* const def = *reinterpret_cast<const uint8_t* const*>(w + 0x20);
            if ((*reinterpret_cast<const uint64_t*>(def + g_off_airwing_def_flags) & flag_mask) == 0ULL) continue;
            const uint8_t* const* scur = *reinterpret_cast<const uint8_t* const* const*>(w + 0x28);
            const uint8_t* const* const send = scur + *reinterpret_cast<const int32_t*>(w + 0x34);
            for (; scur != send; ++scur) {
                total += *reinterpret_cast<const int32_t*>(*scur + 0x7C);
            }
        }
    }
    return total;
}

using FnEntityDirtyCheck = void(__fastcall*)(const uint8_t* unit);
using FnEntityChk1       = int32_t(__fastcall*)(const uint8_t* obj, const uint32_t* tag_pair);
using FnEntityChk2       = uint8_t(__fastcall*)(const uint8_t* obj);
using FnEntityChk3       = void(__fastcall*)(const uint8_t* obj, int32_t tidx, uint8_t flag, int32_t zero);
FnEntityDirtyCheck g_orig_entity_dirty_check = nullptr;
FnEntityChk1       g_entity_chk_fn1          = nullptr;
FnEntityChk2       g_entity_chk_fn2          = nullptr;
FnEntityChk3       g_entity_chk_fn3          = nullptr;

void __fastcall DetourEntityDirtyCheck(const uint8_t* unit) noexcept {
    if (*reinterpret_cast<const uint64_t*>(unit + 0x2F8) != 0ULL) return;
    const uint8_t* const p1f0 = *reinterpret_cast<const uint8_t* const*>(unit + 0x1F0);
    const uint8_t* const pb8  = *reinterpret_cast<const uint8_t* const*>(p1f0 + 0xB8);
    if ((pb8[0xD2] & 8u) == 0u) return;

    const uint8_t* const gs = *g_gamestate_slot;
    const uint8_t* const gs_sub = gs + 8;
    using FnGetProvTbl = const uint8_t* const*(__fastcall*)(const uint8_t*);
    const uint8_t* const* const prov_tbl_wrap =
        reinterpret_cast<FnGetProvTbl>((*reinterpret_cast<void* const* const*>(gs_sub))[2])(gs_sub);
    const uint8_t* const* const provs = *reinterpret_cast<const uint8_t* const* const*>(prov_tbl_wrap);

    const uint8_t* adj = *reinterpret_cast<const uint8_t* const*>(pb8 + 0x70);
    const uint8_t* const adj_end = adj + static_cast<int64_t>(*reinterpret_cast<const int32_t*>(pb8 + 0x7C)) * 0x30LL;
    if (adj == adj_end) return;

    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint32_t raw_tag = *reinterpret_cast<const uint32_t*>(unit + 0x1D8);
    const uint32_t tag_idx = raw_tag ? tag_to_idx[raw_tag] : 0u;
    uint32_t tag_pair[2]   = { raw_tag, tag_idx };

    for (; adj != adj_end; adj += 0x30) {
        const int64_t pid = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(adj + 8));
        const uint8_t* const prov = provs[pid];
        const uint8_t* const* ucur = *reinterpret_cast<const uint8_t* const* const*>(prov + 0xF8);
        const uint8_t* const* const uend = ucur + *reinterpret_cast<const int32_t*>(prov + 0x104);
        for (; ucur != uend; ++ucur) {
            const uint8_t* const other = *ucur;
            if (*reinterpret_cast<const int32_t*>(other + 0x20C) > 0) continue;
            if (*reinterpret_cast<const int32_t*>(other + 0x374) != 0) continue;
            if (g_entity_chk_fn1(other, tag_pair) > 1) continue;
            if (g_entity_chk_fn2(other) != 0u) continue;
            g_entity_chk_fn3(other, static_cast<int32_t>(tag_idx), 1u, 0);
        }
    }
}

using FnBurningToggle  = void(__fastcall*)(uint8_t* self, uint8_t enable);
using FnBurningSetOn   = void(__fastcall*)(uint8_t* item);
using FnBurningAnim1   = void(__fastcall*)(void* mesh, const char* state_name, uint32_t zero);
using FnBurningAnim2   = void(__fastcall*)(void* mesh, uint32_t zero);
FnBurningToggle g_orig_burning_toggle = nullptr;
FnBurningSetOn  g_burning_set_on      = nullptr;
FnBurningAnim1  g_burning_anim_fn1    = nullptr;
FnBurningAnim2  g_burning_anim_fn2    = nullptr;
const char*     g_burning_idle_str    = nullptr;

void __fastcall DetourBurningToggle(uint8_t* self, uint8_t enable) noexcept {
    if (enable != 0u) {
        uint8_t* const* cur = *reinterpret_cast<uint8_t* const* const*>(self + 0x1530);
        uint8_t* const* const end = cur + *reinterpret_cast<const int32_t*>(self + 0x153C);
        for (; cur != end; ++cur) {
            g_burning_set_on(*cur);
        }
        self[0x1761] = static_cast<uint8_t>(self[0x1761] | 0x0Cu);
        return;
    }
    uint8_t flags = self[0x1761];
    if ((flags & 4u) != 0u || (flags & 8u) == 0u) {
        uint8_t* const* cur = *reinterpret_cast<uint8_t* const* const*>(self + 0x1530);
        uint8_t* const* const end = cur + *reinterpret_cast<const int32_t*>(self + 0x153C);
        for (; cur != end; ++cur) {
            uint8_t* const item = *cur;
            *reinterpret_cast<int32_t*>(item + 0x0C) = 0;
            void* const mesh = *reinterpret_cast<void* const*>(item);
            if (mesh != nullptr) {
                g_burning_anim_fn1(mesh, g_burning_idle_str, 0u);
                g_burning_anim_fn2(*reinterpret_cast<void* const*>(item), 0u);
            }
        }
        flags = self[0x1761];
    }
    self[0x1761] = static_cast<uint8_t>((flags & 0xFBu) | 8u);
}

using FnVarMapGetVar = int64_t*(__fastcall*)(const uint8_t* vmap, int64_t* out, const StringViewArg* key, int64_t def_val);
using FnVarMapHasVar = uint8_t(__fastcall*)(const uint8_t* vmap, const StringViewArg* key);
FnVarMapGetVar g_orig_varmap_get_var = nullptr;
FnVarMapHasVar g_orig_varmap_has_var = nullptr;

int64_t* __fastcall DetourVarMapGetVar(
    const uint8_t* vmap, int64_t* out, const StringViewArg* key, int64_t def_val) noexcept {
    const uint8_t* const hit = VarMapProbeInline(
        reinterpret_cast<const RobinHoodMap*>(vmap + 0x10), key->ptr, key->len);
    *out = hit ? *reinterpret_cast<const int64_t*>(hit + 0x28) : def_val;
    return out;
}

uint8_t __fastcall DetourVarMapHasVar(const uint8_t* vmap, const StringViewArg* key) noexcept {
    const uint8_t* const hit = VarMapProbeInline(
        reinterpret_cast<const RobinHoodMap*>(vmap + 0x10), key->ptr, key->len);
    return (hit != nullptr) ? 1u : 0u;
}

struct RH160Result { uint8_t* slot; uint8_t inserted; uint8_t pad[7]; };
using FnRH160TryEmplace = RH160Result*(__fastcall*)(uint8_t* map, RH160Result* out, int32_t hash, const uint16_t* key_ptr);
FnRH160TryEmplace g_orig_rh160_try_emplace = nullptr;

RH160Result* __fastcall DetourRH160TryEmplace(
    uint8_t* map, RH160Result* out, int32_t hash, const uint16_t* key_ptr) noexcept {
    const int64_t mask = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(map + 0x14));
    const int64_t idx  = mask & static_cast<int64_t>(hash);
    uint8_t* b = *reinterpret_cast<uint8_t* const*>(map + 0x08) + idx * 0xA0LL;
    uint8_t psl = 1u;
    if (b[4] >= psl) {
        const uint32_t k = static_cast<uint32_t>(*key_ptr);
        do {
            if (*reinterpret_cast<const uint32_t*>(b + 8) == k) {
                out->slot     = b;
                out->inserted = 0u;
                return out;
            }
            b += 0xA0;
            ++psl;
        } while (psl <= b[4]);
    }
    return g_orig_rh160_try_emplace(map, out, hash, key_ptr);
}

bool InstallStartupPairPreFilterStub(uintptr_t host_base, uint32_t rva_loop, uint32_t rva_cont) noexcept {
    if (!rva_loop || !rva_cont) return false;
    const uintptr_t site = host_base + rva_loop;
    const uintptr_t cont = host_base + rva_cont;
    const uintptr_t back = site + 7u;
    static constexpr uint8_t kExp[7] = {0x89, 0x45, 0xA0, 0x44, 0x89, 0x6D, 0xA4};

    bool is_near = false;
    auto* stub = static_cast<uint8_t*>(eng::patch::AllocNearStubForAnchor(site, 48u, &is_near));
    if (!stub || !is_near) {
        eng::patch::SealNearPool();
        return false;
    }

    uint8_t* p = stub;
    const uint8_t pre[] = {
        0x8B, 0x0E,
        0x2B, 0x4F, 0x04,
        0x8B, 0x56, 0xFC,
        0x2B, 0x17,
        0x0F, 0xAF, 0xC9,
        0x0F, 0xAF, 0xD2,
        0x01, 0xD1,
        0x44, 0x39, 0xF1
    };
    std::memcpy(p, pre, sizeof(pre)); p += sizeof(pre);

    const int64_t rel_cont = static_cast<int64_t>(cont) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) + 6u);
    if (rel_cont < -0x7FFF0000LL || rel_cont > 0x7FFF0000LL) {
        eng::patch::SealNearPool();
        return false;
    }
    p[0] = 0x0Fu; p[1] = 0x8Du;
    const int32_t rc32 = static_cast<int32_t>(rel_cont);
    std::memcpy(p + 2, &rc32, 4u); p += 6u;

    std::memcpy(p, kExp, 7u); p += 7u;
    const int64_t rel_back = static_cast<int64_t>(back) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) + 5u);
    if (rel_back < -0x7FFF0000LL || rel_back > 0x7FFF0000LL) {
        eng::patch::SealNearPool();
        return false;
    }
    p[0] = 0xE9u;
    const int32_t rb32 = static_cast<int32_t>(rel_back);
    std::memcpy(p + 1, &rb32, 4u);

    const bool ok = eng::patch::InstallRawNear5Jump("HOI4_StartupPairPreFilter", site, kExp, 7u, stub);
    if (!ok) eng::patch::SealNearPool();
    return ok;
}

bool InstallWorker3FrustumSimdStub(
    uintptr_t host_base, uint32_t rva_loop, uint32_t rva_cull, uint32_t rva_pass) noexcept {
    if (!rva_loop || !rva_cull || !rva_pass) return false;
    const uintptr_t site = host_base + rva_loop;
    const uintptr_t cull = host_base + rva_cull;
    const uintptr_t pass = host_base + rva_pass;
    static constexpr uint8_t kExp[5] = {0xF3, 0x0F, 0x10, 0x62, 0xF8};

    bool is_near = false;
    auto* stub = static_cast<uint8_t*>(eng::patch::AllocNearStubForAnchor(site, 96u, &is_near));
    if (!stub || !is_near) {
        eng::patch::SealNearPool();
        return false;
    }

    uint8_t* p = stub;
    static constexpr uint8_t kHead[] = {
        0x0F, 0x10, 0x01,
        0x0F, 0x10, 0x49, 0x0C
    };
    std::memcpy(p, kHead, sizeof(kHead)); p += sizeof(kHead);
    const uintptr_t loop_top = reinterpret_cast<uintptr_t>(p);

    static constexpr uint8_t kBody[] = {
        0x0F, 0x10, 0x52, 0xF8,
        0x0F, 0x57, 0xDB,
        0x0F, 0xC2, 0xDA, 0x01,
        0x0F, 0x28, 0xE0,
        0x0F, 0x54, 0xE3,
        0x0F, 0x55, 0xD9,
        0x0F, 0x56, 0xE3,
        0x0F, 0x59, 0xE2,
        0x0F, 0x28, 0xDC,
        0x0F, 0xC6, 0xDB, 0x55,
        0xF3, 0x0F, 0x58, 0xE3,
        0x0F, 0x12, 0xDC,
        0xF3, 0x0F, 0x58, 0xE3,
        0x0F, 0xC6, 0xD2, 0xFF,
        0xF3, 0x0F, 0x58, 0xE2,
        0x0F, 0x2F, 0xE6
    };
    std::memcpy(p, kBody, sizeof(kBody)); p += sizeof(kBody);

    const int64_t rel_cull = static_cast<int64_t>(cull) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) + 6u);
    if (rel_cull < -0x7FFF0000LL || rel_cull > 0x7FFF0000LL) {
        eng::patch::SealNearPool();
        return false;
    }
    p[0] = 0x0Fu; p[1] = 0x87u;
    const int32_t rc32 = static_cast<int32_t>(rel_cull);
    std::memcpy(p + 2, &rc32, 4u); p += 6u;

    static constexpr uint8_t kStep[] = {
        0x48, 0x83, 0xC2, 0x10,
        0x49, 0xFF, 0xC1,
        0x49, 0x83, 0xF9, 0x04
    };
    std::memcpy(p, kStep, sizeof(kStep)); p += sizeof(kStep);

    const int64_t rel_lp = static_cast<int64_t>(loop_top) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) + 2u);
    if (rel_lp < -128 || rel_lp > 127) {
        eng::patch::SealNearPool();
        return false;
    }
    p[0] = 0x7Cu; p[1] = static_cast<uint8_t>(static_cast<int8_t>(rel_lp)); p += 2u;

    const int64_t rel_pass = static_cast<int64_t>(pass) - static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) + 5u);
    if (rel_pass < -0x7FFF0000LL || rel_pass > 0x7FFF0000LL) {
        eng::patch::SealNearPool();
        return false;
    }
    p[0] = 0xE9u;
    const int32_t rp32 = static_cast<int32_t>(rel_pass);
    std::memcpy(p + 1, &rp32, 4u);

    const bool ok = eng::patch::InstallRawNear5Jump("HOI4_Worker3FrustumSIMD", site, kExp, 5u, stub);
    if (!ok) eng::patch::SealNearPool();
    return ok;
}

using FnTradeEligibleScan = void(__fastcall*)(void* ctx, const int32_t* range);
using FnArr24Resize       = void(__fastcall*)(void* arr, int32_t new_size);
using FnBldgHealthRatio   = int64_t*(__fastcall*)(const uint8_t* self, int64_t* out);

FnTradeEligibleScan g_orig_trade_eligible_scan = nullptr;
FnArr24Resize       g_arr24_resize             = nullptr;
FnBldgHealthRatio   g_orig_bldg_health_ratio   = nullptr;
uint32_t            g_wave20_hooked            = 0;

struct TradePairItem24 {
    void* other_ptr;
    void* self_ptr;
    void* route_ptr;
};
static_assert(sizeof(TradePairItem24) == 24);

struct TradeScanTls {
    std::vector<TradePairItem24> local_items;
};
thread_local TradeScanTls t_trade_scan_tls;

void __fastcall DetourTradeEligibleScan(void* ctx_raw, const int32_t* range) noexcept {
    if (hoi4_accel::TryFastTradeEligibleScan(ctx_raw, range)) {
        return;
    }
    const int32_t start_i = range[0];
    const int32_t end_i   = range[1];
    if (start_i == end_i) return;

    auto* const ctx = reinterpret_cast<uint8_t*>(ctx_raw);
    const uint8_t* const* const countries_src =
        *reinterpret_cast<const uint8_t* const* const*>(*reinterpret_cast<const uint8_t* const*>(ctx + 0x00));
    uint8_t* const out_arr = *reinterpret_cast<uint8_t* const*>(ctx + 0x08);
    uint8_t* const r13_obj = *reinterpret_cast<uint8_t* const*>(ctx + 0x10);
    auto* const spinlock   = *reinterpret_cast<std::atomic<int32_t>* const*>(ctx + 0x18);

    void* const* const ptr_tbl =
        *reinterpret_cast<void* const* const*>(*reinterpret_cast<const uint8_t* const*>(r13_obj + 0x00));
    auto* const total_cnt_atom = *reinterpret_cast<std::atomic<int32_t>* const*>(r13_obj + 0x08);

    const uint8_t* const gs = *g_gamestate_slot;
    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint8_t* const* const all_countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);

    TradeScanTls& tls = t_trade_scan_tls;
    tls.local_items.clear();
    int32_t total_matched = 0;

    for (int32_t i = start_i; i != end_i; ++i) {
        const uint8_t* const ctry = countries_src[i];
        const uint32_t c_raw = *reinterpret_cast<const uint32_t*>(ctry + 8);
        const int32_t  c_idx = (c_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[c_raw]);
        void* const self_ptr = ptr_tbl[c_idx];
        if (!self_ptr) continue;

        const uint8_t* const sub = *reinterpret_cast<const uint8_t* const*>(ctry + 0x11F8);
        const int32_t rcnt = *reinterpret_cast<const int32_t*>(sub + 0x794);
        if (rcnt <= 0) continue;

        uint8_t* const* const routes = *reinterpret_cast<uint8_t* const* const*>(sub + 0x788);
        const uint8_t* const dip     = *reinterpret_cast<const uint8_t* const*>(ctry + 0xF88);
        const uint8_t* const* const rels = *reinterpret_cast<const uint8_t* const* const*>(dip + 8);

        const int32_t        c_ti_cnt = *reinterpret_cast<const int32_t*>(ctry + 0xFC);
        const int64_t* const c_ti_arr = *reinterpret_cast<const int64_t* const*>(ctry + 0xF0);

        const int32_t prime_r = (rcnt < 4) ? rcnt : 4;
        for (int32_t p = 0; p < prime_r; ++p) {
            if (uint8_t* const rp = routes[p]) {
                _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp + 0x40), _MM_HINT_T0);
            }
        }
        const int32_t prime_rel = (rcnt < 2) ? rcnt : 2;
        for (int32_t p = 0; p < prime_rel; ++p) {
            if (uint8_t* const rp = routes[p]) {
                const uint32_t oraw = *reinterpret_cast<const uint32_t*>(rp + 0x34);
                const int32_t  oidx = (oraw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[oraw]);
                if (const uint8_t* const relp = rels[oidx]) {
                    _mm_prefetch(reinterpret_cast<const char*>(relp + 0x2E8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(relp + 0x260), _MM_HINT_T0);
                }
            }
        }

        int32_t last_o_idx = -1;
        uint8_t last_can   = 0u;

        for (int32_t k = 0; k < rcnt; ++k) {
            if (k + 4 < rcnt) {
                if (uint8_t* const r4 = routes[k + 4]) {
                    _mm_prefetch(reinterpret_cast<const char*>(r4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r4 + 0x40), _MM_HINT_T0);
                }
            }
            if (k + 2 < rcnt) {
                if (uint8_t* const r2 = routes[k + 2]) {
                    const uint32_t o2_raw = *reinterpret_cast<const uint32_t*>(r2 + 0x34);
                    const int32_t  o2_idx = (o2_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[o2_raw]);
                    if (const uint8_t* const rel2 = rels[o2_idx]) {
                        _mm_prefetch(reinterpret_cast<const char*>(rel2 + 0x2E8), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rel2 + 0x260), _MM_HINT_T0);
                    }
                }
            }

            uint8_t* const route = routes[k];
            if (!route) continue;
            const uint32_t o_raw = *reinterpret_cast<const uint32_t*>(route + 0x34);
            const int32_t  o_idx = (o_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[o_raw]);

            uint8_t can_trade;
            if (o_idx == last_o_idx) {
                can_trade = last_can;
            } else {
                const uint8_t* const rel = rels[o_idx];
                can_trade = 0u;
                const uint64_t block_flags =
                    *reinterpret_cast<const uint64_t*>(rel + 0x2F8) |
                    *reinterpret_cast<const uint64_t*>(rel + 0x260) |
                    *reinterpret_cast<const uint64_t*>(rel + 0x268);
                if (block_flags == 0ULL) {
                    const uint8_t* const war = *reinterpret_cast<const uint8_t* const*>(rel + 0x2E8);
                    if (!war || war[0x49] != 0u) {
                        const uint32_t owner_raw = *reinterpret_cast<const uint32_t*>(rel + 0x50);
                        int32_t ti_cnt;
                        const int64_t* ti_arr;
                        if (owner_raw == c_raw) {
                            ti_cnt = c_ti_cnt;
                            ti_arr = c_ti_arr;
                        } else {
                            const int32_t owner_idx = (owner_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[owner_raw]);
                            const uint8_t* const owner_ctry = all_countries[owner_idx];
                            ti_cnt = *reinterpret_cast<const int32_t*>(owner_ctry + 0xFC);
                            ti_arr = *reinterpret_cast<const int64_t* const*>(owner_ctry + 0xF0);
                        }
                        if (ti_cnt != 0) {
                            const uint8_t* const tgt_obj = *reinterpret_cast<const uint8_t* const*>(rel + 0x1F0);
                            const uint8_t* const tgt_tag = *reinterpret_cast<const uint8_t* const*>(tgt_obj + 0x2D0);
                            const uint32_t tgt_raw = *reinterpret_cast<const uint32_t*>(tgt_tag + 8);
                            const int32_t  tgt_idx = (tgt_raw == o_raw)
                                ? o_idx
                                : ((tgt_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[tgt_raw]));
                            can_trade = (ti_arr[tgt_idx] > 0) ? 1u : 0u;
                        }
                    }
                }
                last_o_idx = o_idx;
                last_can   = can_trade;
            }
            if (!can_trade) continue;

            ++total_matched;
            if (route[0x78] == 0u) continue;

            void* const other_ptr = ptr_tbl[o_idx];
            if (!other_ptr) {
                route[0x78] = 0u;
                continue;
            }
            tls.local_items.push_back(TradePairItem24{other_ptr, self_ptr, route});
        }
    }

    if (total_matched != 0) {
        total_cnt_atom->fetch_add(total_matched, std::memory_order_acq_rel);
    }

    const int32_t local_cnt = static_cast<int32_t>(tls.local_items.size());
    if (local_cnt > 0) {
        for (;;) {
            if (spinlock->load(std::memory_order_relaxed) == 0) {
                int32_t exp = 0;
                if (spinlock->compare_exchange_weak(exp, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                    break;
                }
            }
            _mm_pause();
        }
        const int32_t old_sz = *reinterpret_cast<const int32_t*>(out_arr + 0x0C);
        g_arr24_resize(out_arr, old_sz + local_cnt);
        auto* const dst_base = *reinterpret_cast<TradePairItem24* const*>(out_arr);
        std::memcpy(dst_base + old_sz, tls.local_items.data(), static_cast<size_t>(local_cnt) * sizeof(TradePairItem24));
        spinlock->store(0, std::memory_order_release);
    }
}

int64_t* __fastcall DetourBuildingHealthRatio(const uint8_t* self, int64_t* out) noexcept {
    const uint8_t* const sub = *reinterpret_cast<const uint8_t* const*>(self + 0x18);
    if (!sub) {
        *out = 0LL;
        return out;
    }
    const int16_t max_v = *reinterpret_cast<const int16_t*>(sub + 0x40);
    if (max_v == 0) {
        *out = 0LL;
        return out;
    }
    const int16_t cur_v = *reinterpret_cast<const int16_t*>(sub + 0x42);
    if (max_v == cur_v) {
        *out = 100000LL;
        return out;
    }
    const int64_t dmg_raw = *reinterpret_cast<const int64_t*>(sub + 0x48);
    const uint64_t chk1 = static_cast<uint64_t>(dmg_raw) + 0x7FFFFFFFFFFFFFFEULL;
    const int64_t q = (chk1 > 0xFFFFFFFFFFFFFFFCULL)
        ? 0xFFFFFFFFLL
        : (static_cast<int64_t>(static_cast<uint64_t>(dmg_raw) * 100000ULL) / 10000000LL);
    const int64_t sum = q + static_cast<int64_t>(cur_v) * 100000LL;
    const uint64_t chk2 = static_cast<uint64_t>(sum) + 0x7FFFFFFFFFFFFFFEULL;
    if (chk2 > 0xFFFFFFFFFFFFFFFCULL) {
        *out = 0xFFFFFFFFLL;
        return out;
    }
    constexpr int64_t kSafeMulLim = 90000000000000LL;
    if (sum >= -kSafeMulLim && sum <= kSafeMulLim) {
        switch (max_v) {
            case 1:  *out = sum; return out;
            case 2:  *out = sum / 2LL; return out;
            case 3:  *out = sum / 3LL; return out;
            case 4:  *out = sum / 4LL; return out;
            case 5:  *out = sum / 5LL; return out;
            case 6:  *out = sum / 6LL; return out;
            case 7:  *out = sum / 7LL; return out;
            case 8:  *out = sum / 8LL; return out;
            case 9:  *out = sum / 9LL; return out;
            case 10: *out = sum / 10LL; return out;
            default: *out = sum / static_cast<int64_t>(max_v); return out;
        }
    }
    *out = static_cast<int64_t>(static_cast<uint64_t>(sum) * 100000ULL) / (static_cast<int64_t>(max_v) * 100000LL);
    return out;
}

using FnStrHashMapFind = void*(__fastcall*)(const uint8_t* map, const uint8_t* key_str);
FnStrHashMapFind g_orig_str_hashmap_find = nullptr;

void* __fastcall DetourStringHashMapFind(const uint8_t* map, const uint8_t* key_str) noexcept {
    void* cached_res = nullptr;
    if (hoi4_accel::TryFastStrHashMapFind(map, key_str, &cached_res)) {
        return cached_res;
    }
    const uint64_t key_len = *reinterpret_cast<const uint64_t*>(key_str + 0x10);
    const uint64_t key_cap = *reinterpret_cast<const uint64_t*>(key_str + 0x18);
    const char* const kptr = (key_cap > 0xFu)
        ? *reinterpret_cast<const char* const*>(key_str)
        : reinterpret_cast<const char*>(key_str);

    uint32_t h = 0u;
    const char* p = kptr;
    for (;;) {
        const uint8_t ch = static_cast<uint8_t>(*p++);
        if (ch == 0u) break;
        h = static_cast<uint32_t>(static_cast<int32_t>(h) + static_cast<int32_t>(static_cast<int8_t>(ch))) * 0x3Du;
    }

    const uint32_t cap = *reinterpret_cast<const uint32_t*>(map + 4);
    const uint32_t bidx = ((cap & (cap - 1u)) == 0u) ? (h & (cap - 1u)) : (h % cap);
    const uint8_t* const* const buckets = *reinterpret_cast<const uint8_t* const* const*>(map + 8);
    const uint8_t* node = buckets[bidx];
    while (node) {
        uint8_t* const val = *reinterpret_cast<uint8_t* const*>(node);
        const uint8_t* const s = val + 0x10;
        const uint64_t slen = *reinterpret_cast<const uint64_t*>(s + 0x10);
        if (slen == key_len) {
            if (key_len == 0u) return val;
            const uint64_t scap = *reinterpret_cast<const uint64_t*>(s + 0x18);
            const char* const sptr = (scap > 0xFu)
                ? *reinterpret_cast<const char* const*>(s)
                : reinterpret_cast<const char*>(s);
            if (FastMemEq(sptr, kptr, static_cast<size_t>(key_len))) {
                return val;
            }
        }
        node = *reinterpret_cast<const uint8_t* const*>(node + 8);
    }
    return nullptr;
}

uint32_t g_wave22_hooked = 0;

using FnPdxVtblAlloc = void*(__fastcall*)(void* alloc, size_t bytes, size_t align);
using FnPdxVtblFree  = void(__fastcall*)(void* alloc, void* ptr);

__forceinline void PdxGrowInt32Array(uint8_t* arr_hdr, int32_t min_cap) noexcept {
    const int32_t old_cap = *reinterpret_cast<const int32_t*>(arr_hdr + 0x08);
    if (min_cap <= old_cap) return;
    int32_t new_cap = old_cap + (old_cap >> 1) + 4;
    if (new_cap < min_cap) new_cap = min_cap;
    void* const alloc = *reinterpret_cast<void* const*>(arr_hdr + 0x10);
    void* const* const vt = *reinterpret_cast<void* const* const*>(alloc);
    auto fn_alloc = reinterpret_cast<FnPdxVtblAlloc>(vt[1]);
    auto fn_free  = reinterpret_cast<FnPdxVtblFree>(vt[2]);
    void* const new_buf = fn_alloc(alloc, static_cast<size_t>(new_cap) * 4u, 4u);
    void* const old_buf = *reinterpret_cast<void* const*>(arr_hdr + 0x00);
    const int32_t old_sz = *reinterpret_cast<const int32_t*>(arr_hdr + 0x0C);
    if (old_sz > 0 && old_buf) {
        std::memcpy(new_buf, old_buf, static_cast<size_t>(old_sz) * 4u);
    }
    if (old_buf) fn_free(alloc, old_buf);
    *reinterpret_cast<void**>(arr_hdr + 0x00)   = new_buf;
    *reinterpret_cast<int32_t*>(arr_hdr + 0x08) = new_cap;
}

__forceinline void PdxGrowInt16Array(uint8_t* arr_hdr, int32_t min_cap) noexcept {
    const int32_t old_cap = *reinterpret_cast<const int32_t*>(arr_hdr + 0x08);
    if (min_cap <= old_cap) return;
    int32_t new_cap = old_cap + (old_cap >> 1) + 4;
    if (new_cap < min_cap) new_cap = min_cap;
    void* const alloc = *reinterpret_cast<void* const*>(arr_hdr + 0x10);
    void* const* const vt = *reinterpret_cast<void* const* const*>(alloc);
    auto fn_alloc = reinterpret_cast<FnPdxVtblAlloc>(vt[1]);
    auto fn_free  = reinterpret_cast<FnPdxVtblFree>(vt[2]);
    void* const new_buf = fn_alloc(alloc, static_cast<size_t>(new_cap) * 2u, 2u);
    void* const old_buf = *reinterpret_cast<void* const*>(arr_hdr + 0x00);
    const int32_t old_sz = *reinterpret_cast<const int32_t*>(arr_hdr + 0x0C);
    if (old_sz > 0 && old_buf) {
        std::memcpy(new_buf, old_buf, static_cast<size_t>(old_sz) * 2u);
    }
    if (old_buf) fn_free(alloc, old_buf);
    *reinterpret_cast<void**>(arr_hdr + 0x00)   = new_buf;
    *reinterpret_cast<int32_t*>(arr_hdr + 0x08) = new_cap;
}

using FnGetNavalAccess     = const uint8_t*(__fastcall*)(const uint8_t* ctry);
using FnCanPassNavalRegion = int32_t(__fastcall*)(const uint8_t* cur_sr, const uint8_t* adj_sr, const void* ctx);
using FnUpdateNavalZones   = void(__fastcall*)(uint8_t* supply_sys, const uint8_t* arg_rdx);

FnUpdateNavalZones   g_orig_update_naval_zones = nullptr;
FnGetNavalAccess     g_fn_get_naval_access     = nullptr;
FnCanPassNavalRegion g_fn_can_pass_naval_reg   = nullptr;

struct NavalPortKey16 {
    int64_t score;
    int32_t id;
    int32_t pad;
};
static_assert(sizeof(NavalPortKey16) == 16 && alignof(NavalPortKey16) <= 8);

struct NavalAvoidSeed16 {
    const uint8_t* sr;
    int16_t        id;
    int16_t        pad[3];
};
static_assert(sizeof(NavalAvoidSeed16) == 16 && alignof(NavalAvoidSeed16) <= 8);

struct PairU32I32 {
    uint32_t raw;
    int32_t  idx;
};
static_assert(sizeof(PairU32I32) == 8);

struct SNavalPassContext {
    uint32_t    tag[3];
    uint32_t    pad0;
    PairU32I32* allies_data;
    int32_t     allies_cap;
    int32_t     allies_size;
    void*       allies_alloc;
    uint8_t     small_buf[0x30];
    uint8_t     flag;
    uint8_t     pad1[7];
    uint64_t    field60;
};
static_assert(offsetof(SNavalPassContext, allies_data) == 0x10);
static_assert(offsetof(SNavalPassContext, allies_size) == 0x1C);
static_assert(offsetof(SNavalPassContext, flag)        == 0x58);
static_assert(offsetof(SNavalPassContext, field60)     == 0x60);

struct NavalZonesTls {
    std::vector<int16_t>          zone_id;
    std::vector<int16_t>          avoid_zone;
    std::vector<uint16_t>         seen_reg_epoch;
    std::vector<uint16_t>         queued_avoid_epoch;
    std::vector<int32_t>          seed_regs;
    std::vector<NavalPortKey16>   ports;
    struct PortNode8 {
        int32_t prov_id;
        int32_t sr_idx;
    };
    std::vector<PortNode8>        port_nodes;
    std::vector<PairU32I32>       allies;
    std::vector<const uint8_t*>   work_q;
    std::vector<NavalAvoidSeed16> avoid_seeds;
    uint16_t marker_epoch = 0u;
};
thread_local NavalZonesTls t_naval_zones_tls;

uint16_t NextNavalZonesEpoch(NavalZonesTls& tls, size_t region_count) noexcept {
    uint16_t next = static_cast<uint16_t>(tls.marker_epoch + 1u);
    if (next == 0u) {
        // Clear only on 16-bit wrap; normal rebuilds avoid the two O(N) clears.
        std::fill(tls.seen_reg_epoch.begin(),
                  tls.seen_reg_epoch.begin() + region_count, 0u);
        std::fill(tls.queued_avoid_epoch.begin(),
                  tls.queued_avoid_epoch.begin() + region_count, 0u);
        next = 1u;
    }
    tls.marker_epoch = next;
    return next;
}

uint32_t g_off_sr_adjs    = 0xB0u;
uint32_t g_off_sr_adj_cnt = 0xBCu;

void __fastcall DetourUpdateNavalSupplyZones(uint8_t* supply_sys, const uint8_t* arg_rdx) noexcept {
    const uint8_t* const ctry = *reinterpret_cast<const uint8_t* const*>(arg_rdx + 0x78);
    const uint8_t* const naval_access = g_fn_get_naval_access(ctry);
    if (!naval_access) return;

    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t num_regions = *reinterpret_cast<const int32_t*>(gs + 0x2EC);
    if (num_regions <= 0) return;

    const uint8_t* const* const all_regions = *reinterpret_cast<const uint8_t* const* const*>(gs + 0x2E0);
    const uint8_t* const gs8 = gs + 8;
    const auto vfn2 = (*reinterpret_cast<const FnGetProvArrayPtr* const*>(gs8))[2];
    const auto* const prov_arr_hdr = reinterpret_cast<const uint8_t*>(vfn2(gs8));
    const uint8_t* const* const provs = *reinterpret_cast<const uint8_t* const* const*>(prov_arr_hdr);
    const int32_t prov_cnt = *reinterpret_cast<const int32_t*>(prov_arr_hdr + 0x0C);
    auto get_prov = [&](int32_t pid) noexcept -> const uint8_t* {
        return (pid > 0 && pid < prov_cnt) ? provs[pid] : nullptr;
    };

    NavalZonesTls& tls = t_naval_zones_tls;
    const size_t nr = static_cast<size_t>(num_regions);
    if (tls.zone_id.size() < nr) {
        tls.zone_id.resize(nr);
        tls.avoid_zone.resize(nr);
        tls.seen_reg_epoch.resize(nr);
        tls.queued_avoid_epoch.resize(nr);
        tls.seed_regs.resize(nr);
    }
    int16_t* const zone_id = tls.zone_id.data();
    int16_t* const avoid_zone = tls.avoid_zone.data();
    uint16_t* const seen_reg_epoch = tls.seen_reg_epoch.data();
    uint16_t* const queued_avoid_epoch = tls.queued_avoid_epoch.data();
    int32_t* const seed_regs = tls.seed_regs.data();
    const uint16_t marker_epoch = NextNavalZonesEpoch(tls, nr);

    // Keep result arrays initialized because they are passed to the verified
    // scatter-diff path; only the private boolean work flags use epochs.
    std::memset(zone_id, 0xFF, nr * sizeof(int16_t));

    if (tls.work_q.capacity() < nr) tls.work_q.reserve(nr);
    if (tls.avoid_seeds.capacity() < nr) tls.avoid_seeds.reserve(nr);

    int16_t* const prov_zone = *reinterpret_cast<int16_t* const*>(supply_sys + 0x230);
    const int32_t pz_cnt = *reinterpret_cast<const int32_t*>(supply_sys + 0x23C);
    *reinterpret_cast<int32_t*>(supply_sys + 0x284) = 0;

    const uint8_t* const nodes_base = *reinterpret_cast<const uint8_t* const*>(supply_sys + 0xB8);
    const int32_t node_cnt = *reinterpret_cast<const int32_t*>(supply_sys + 0xC4);
    int32_t seed_cnt = 0;
    tls.ports.clear();
    tls.port_nodes.clear();
    if (node_cnt > 0) {
        const size_t node_hint = static_cast<size_t>(node_cnt);
        if (tls.ports.capacity() < node_hint) tls.ports.reserve(node_hint);
        if (tls.port_nodes.capacity() < node_hint) tls.port_nodes.reserve(node_hint);
        const uint8_t* cur = nodes_base;
        const uint8_t* const end = cur + static_cast<int64_t>(node_cnt) * 0xE8LL;
        size_t node_index = 0u;
        for (; cur != end; cur += 0xE8, ++node_index) {
            if ((node_index & 3u) == 0u && (node_index + 4u) < node_hint) {
                _mm_prefetch(reinterpret_cast<const char*>(cur + 0xE8u * 4u), _MM_HINT_T0);
            }
            const int32_t t = *reinterpret_cast<const int32_t*>(cur + 8);
            if (((t - 3) & ~2) != 0) continue;
            const int32_t np = *reinterpret_cast<const int32_t*>(cur + 4);
            const uint8_t* const p = get_prov(np);
            if (!p) continue;
            const uint8_t* const p_b8 = *reinterpret_cast<const uint8_t* const*>(p + 0xB8);
            if (!p_b8) continue;
            const uint8_t* const sp = get_prov(*reinterpret_cast<const int32_t*>(p_b8 + 0xC8));
            if (!sp) continue;
            const uint8_t* const sr = *reinterpret_cast<const uint8_t* const*>(sp + 0xC8);
            if (!sr) continue;
            tls.port_nodes.push_back(NavalZonesTls::PortNode8{
                np,
                *reinterpret_cast<const int32_t*>(sr + 0x58)
            });
            if (t == 3) {
                const int32_t reg_id = *reinterpret_cast<const int32_t*>(sr + 0x60);
                if (seen_reg_epoch[reg_id] != marker_epoch) {
                    seen_reg_epoch[reg_id] = marker_epoch;
                    seed_regs[seed_cnt++] = reg_id;
                }
                tls.ports.push_back(NavalPortKey16{
                    *reinterpret_cast<const int64_t*>(cur + 0x10),
                    *reinterpret_cast<const int32_t*>(cur + 0x00),
                    0
                });
            }
        }
    }

    int16_t* const prov_avoid = *reinterpret_cast<int16_t* const*>(supply_sys + 0x248);
    const int32_t pa_cnt = *reinterpret_cast<const int32_t*>(supply_sys + 0x254);

    if (seed_cnt == 0) {
        PdxGrowInt16Array(supply_sys + 0x260, 2);
        *reinterpret_cast<int32_t*>(supply_sys + 0x26C) = 2;
        int16_t* const uf = *reinterpret_cast<int16_t* const*>(supply_sys + 0x260);
        uf[0] = 0;
        uf[1] = 1;

        std::memset(avoid_zone, 0xFF, nr * sizeof(int16_t));
        const uint32_t cidx = hoi4_accel::ResolveSupplyCountryIndex(arg_rdx);
        if (!hoi4_accel::TrySkipNavalSupplyScatter(supply_sys, zone_id, avoid_zone,
                                                   static_cast<uint32_t>(num_regions), cidx)) {
            if (pz_cnt > 0 && prov_zone) {
                std::memset(prov_zone, 0xFF, static_cast<size_t>(pz_cnt) * sizeof(int16_t));
            }
            if (pa_cnt > 0 && prov_avoid) {
                std::memset(prov_avoid, 0xFF, static_cast<size_t>(pa_cnt) * sizeof(int16_t));
            }
        }
        for (const auto& pn : tls.port_nodes) {
            if (prov_zone)  prov_zone[pn.prov_id]  = -1;
            if (prov_avoid) prov_avoid[pn.prov_id] = -1;
        }
        return;
    }

    // queued_avoid_epoch is already logically clear for this marker_epoch.

    const int32_t ports_cnt = static_cast<int32_t>(tls.ports.size());
    if (ports_cnt > 1) {
        std::sort(tls.ports.begin(), tls.ports.end(),
                  [](const NavalPortKey16& a, const NavalPortKey16& b) noexcept {
                      if (a.score != b.score) return a.score > b.score;
                      return a.id < b.id;
                  });
    }
    if (ports_cnt > 0) {
        PdxGrowInt32Array(supply_sys + 0x278, ports_cnt);
        int32_t* const out_ports = *reinterpret_cast<int32_t* const*>(supply_sys + 0x278);
        for (int32_t i = 0; i < ports_cnt; ++i) {
            out_ports[i] = tls.ports[static_cast<size_t>(i)].id;
        }
        *reinterpret_cast<int32_t*>(supply_sys + 0x284) = ports_cnt;
    }

    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint32_t c_raw = *reinterpret_cast<const uint32_t*>(ctry + 8);
    tls.allies.clear();
    const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(ctry + 0xF88);
    const uint8_t* const* const rels = *reinterpret_cast<const uint8_t* const* const*>(dip + 8);
    const int32_t rel_cnt = *reinterpret_cast<const int32_t*>(dip + 0x14);
    if (rel_cnt > 0 && tls.allies.capacity() < static_cast<size_t>(rel_cnt)) {
        tls.allies.reserve(static_cast<size_t>(rel_cnt));
    }
    for (int32_t i = 0; i < rel_cnt; ++i) {
        if ((i & 7) == 0 && (i + 8) < rel_cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(rels + i + 8), _MM_HINT_T0);
        }
        const uint8_t* const rel = rels[i];
        if (*reinterpret_cast<const int64_t*>(rel + 0x268) != 0) {
            const uint32_t rtag = *reinterpret_cast<const uint32_t*>(rel + 0x50);
            const int32_t ridx = (rtag == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[rtag]);
            tls.allies.push_back(PairU32I32{rtag, ridx});
        }
    }

    SNavalPassContext ctx{};
    ctx.tag[0]      = c_raw;
    ctx.tag[1]      = c_raw;
    ctx.tag[2]      = c_raw;
    ctx.allies_data = tls.allies.empty() ? nullptr : tls.allies.data();
    ctx.allies_cap  = static_cast<int32_t>(tls.allies.capacity());
    ctx.allies_size = static_cast<int32_t>(tls.allies.size());
    ctx.allies_alloc = nullptr;
    ctx.flag        = 0u;
    ctx.field60     = 0ULL;

    const uint8_t* const region_access = *reinterpret_cast<const uint8_t* const*>(naval_access + 0xB0);
    int16_t pos_id = 1;
    int16_t neg_id = -1;
    tls.avoid_seeds.clear();

    for (int32_t s = 0; s < seed_cnt; ++s) {
        const int32_t reg_id = seed_regs[s];
        if (zone_id[reg_id] >= 0 || queued_avoid_epoch[reg_id] == marker_epoch) continue;
        const uint8_t acc = region_access[reg_id];
        ++pos_id;
        --neg_id;
        const int16_t my_id = (acc == 2u) ? neg_id : pos_id;
        const uint8_t* const sr = (reg_id >= 1 && reg_id < num_regions) ? all_regions[reg_id] : nullptr;

        if (acc == 2u) {
            zone_id[reg_id] = my_id;
        } else if (acc == 1u) {
            if (queued_avoid_epoch[reg_id] != marker_epoch) {
                tls.avoid_seeds.push_back(NavalAvoidSeed16{sr, my_id, {0, 0, 0}});
                queued_avoid_epoch[reg_id] = marker_epoch;
            }
        } else {
            tls.work_q.clear();
            tls.work_q.push_back(sr);
            for (size_t qi = 0; qi < tls.work_q.size(); ++qi) {
                const uint8_t* const cur = tls.work_q[qi];
                const int32_t cid = *reinterpret_cast<const int32_t*>(cur + 0x60);
                if (zone_id[cid] != -1) continue;
                zone_id[cid] = my_id;

                const uint8_t* const* const adjs = *reinterpret_cast<const uint8_t* const* const*>(cur + g_off_sr_adjs);
                const int32_t acnt = *reinterpret_cast<const int32_t*>(cur + g_off_sr_adj_cnt);
                if (!adjs || acnt <= 0) continue;
                for (int32_t a = 0; a < acnt; ++a) {
                    if ((a & 3) == 0 && (a + 4) < acnt) {
                        _mm_prefetch(reinterpret_cast<const char*>(adjs + a + 4), _MM_HINT_T0);
                    }
                    const uint8_t* const adj = adjs[a];
                    const int32_t aid = *reinterpret_cast<const int32_t*>(adj + 0x60);
                    if (zone_id[aid] != -1) continue;
                    const int32_t res = g_fn_can_pass_naval_reg(cur, adj, &ctx);
                    if (res == 1) {
                        if (queued_avoid_epoch[aid] != marker_epoch) {
                            tls.avoid_seeds.push_back(NavalAvoidSeed16{adj, my_id, {0, 0, 0}});
                            queued_avoid_epoch[aid] = marker_epoch;
                        }
                    } else if (res == 3) {
                        tls.work_q.push_back(adj);
                    }
                }
            }
        }
    }

    const int32_t uf_len = static_cast<int32_t>(pos_id) + 1;
    PdxGrowInt16Array(supply_sys + 0x260, uf_len);
    *reinterpret_cast<int32_t*>(supply_sys + 0x26C) = uf_len;
    int16_t* const uf = *reinterpret_cast<int16_t* const*>(supply_sys + 0x260);
    for (int32_t i = 0; i < uf_len; ++i) {
        uf[i] = static_cast<int16_t>(i);
    }

    std::memset(avoid_zone, 0xFF, nr * sizeof(int16_t));

    for (const auto& seed : tls.avoid_seeds) {
        tls.work_q.clear();
        tls.work_q.push_back(seed.sr);
        while (!tls.work_q.empty()) {
            const uint8_t* const cur = tls.work_q.back();
            tls.work_q.pop_back();
            const int32_t cid = *reinterpret_cast<const int32_t*>(cur + 0x60);
            if (avoid_zone[cid] != -1) continue;
            avoid_zone[cid] = seed.id;

            const uint8_t* const* const adjs = *reinterpret_cast<const uint8_t* const* const*>(cur + g_off_sr_adjs);
            const int32_t acnt = *reinterpret_cast<const int32_t*>(cur + g_off_sr_adj_cnt);
            if (!adjs || acnt <= 0) continue;
            for (int32_t a = 0; a < acnt; ++a) {
                if ((a & 3) == 0 && (a + 4) < acnt) {
                    _mm_prefetch(reinterpret_cast<const char*>(adjs + a + 4), _MM_HINT_T0);
                }
                const uint8_t* const adj = adjs[a];
                const int32_t res = g_fn_can_pass_naval_reg(cur, adj, &ctx);
                if (((res - 1) & ~2) != 0) continue;
                const int32_t aid = *reinterpret_cast<const int32_t*>(adj + 0x60);
                int16_t existing = zone_id[aid];
                if (existing <= 0) existing = avoid_zone[aid];
                if (existing > 0) {
                    if (seed.id != existing) {
                        const int16_t mn = (seed.id > existing) ? existing : seed.id;
                        uf[seed.id] = mn;
                        uf[static_cast<uint16_t>(existing)] = mn;
                    }
                } else {
                    tls.work_q.push_back(adj);
                }
            }
        }
    }

    for (int32_t i = 2; i < uf_len; ++i) {
        uf[i] = uf[uf[i]];
    }

    const uint32_t cidx = hoi4_accel::ResolveSupplyCountryIndex(arg_rdx);
    if (!hoi4_accel::TrySkipNavalSupplyScatter(supply_sys, zone_id, avoid_zone,
                                               static_cast<uint32_t>(num_regions), cidx)) {
        if (pz_cnt > 0 && prov_zone) {
            std::memset(prov_zone, 0xFF, static_cast<size_t>(pz_cnt) * sizeof(int16_t));
        }
        if (pa_cnt > 0 && prov_avoid) {
            std::memset(prov_avoid, 0xFF, static_cast<size_t>(pa_cnt) * sizeof(int16_t));
        }
        for (int32_t r = 1; r < num_regions; ++r) {
            const int16_t zid = zone_id[r];
            const int16_t aid = avoid_zone[r];
            if (zid == -1 && aid == -1) continue;
            const uint8_t* const sr = all_regions[r];
            if (!sr) continue;
            if (zid != -1 && prov_zone) {
                const uint8_t* const p_obj = *reinterpret_cast<const uint8_t* const*>(sr + 0x30);
                if (p_obj) {
                    const int32_t* const ps = *reinterpret_cast<const int32_t* const*>(p_obj + 8);
                    const int32_t pcnt = *reinterpret_cast<const int32_t*>(p_obj + 0x14);
                    for (int32_t k = 0; k < pcnt; ++k) prov_zone[ps[k]] = zid;
                }
            }
            if (aid != -1 && prov_avoid) {
                const uint8_t* const* const p_arr = *reinterpret_cast<const uint8_t* const* const*>(sr + 0x18);
                const int32_t pcnt = *reinterpret_cast<const int32_t*>(sr + 0x24);
                for (int32_t k = 0; k < pcnt; ++k) {
                    prov_avoid[*reinterpret_cast<const int32_t*>(p_arr[k] + 0xA4)] = aid;
                }
            }
        }
    }

    for (const auto& pn : tls.port_nodes) {
        if (prov_zone)  prov_zone[pn.prov_id]  = zone_id[pn.sr_idx];
        if (prov_avoid) prov_avoid[pn.prov_id] = avoid_zone[pn.sr_idx];
    }
}

struct RailHeapNode32 {
    int64_t  cap;
    int64_t  bottleneck;
    uint16_t prov;
    uint16_t prev_prov;
    uint16_t river_id;
    uint16_t hops;
    uint8_t  rail_lvl;
    uint8_t  flags;
    uint8_t  pad[6];
};
static_assert(sizeof(RailHeapNode32) == 32 && alignof(RailHeapNode32) <= 8);

__forceinline bool RailHeapHigher(const RailHeapNode32& a, const RailHeapNode32& b) noexcept {
    if (a.cap != b.cap) return a.cap > b.cap;
    const uint8_t a2 = (a.flags >> 2) & 1u;
    const uint8_t b2 = (b.flags >> 2) & 1u;
    if (a2 != b2) return (a2 != 0u && b2 == 0u);
    if (a.hops != b.hops) return a.hops < b.hops;
    return a.prov < b.prov;
}

__forceinline void RailHeapPush(std::vector<RailHeapNode32>& h, const RailHeapNode32& item) noexcept {
    size_t idx = h.size();
    h.push_back(item);
    RailHeapNode32* const data = h.data();
    while (idx > 0u) {
        const size_t parent = (idx - 1u) >> 1;
        if (RailHeapHigher(data[parent], item)) break;
        data[idx] = data[parent];
        idx = parent;
    }
    data[idx] = item;
}

__forceinline RailHeapNode32 RailHeapPop(std::vector<RailHeapNode32>& h) noexcept {
    RailHeapNode32* const data = h.data();
    const RailHeapNode32 top = data[0];
    const size_t last = h.size() - 1u;
    if (last == 0u) {
        h.pop_back();
        return top;
    }
    const RailHeapNode32 tail = data[last];
    h.pop_back();

    size_t hole = 0u;
    for (;;) {
        const size_t left = (hole << 1) + 1u;
        if (left >= last) break;
        const size_t right = left + 1u;
        const size_t best = (right < last && RailHeapHigher(data[right], data[left])) ? right : left;
        data[hole] = data[best];
        hole = best;
    }
    while (hole > 0u) {
        const size_t parent = (hole - 1u) >> 1;
        if (RailHeapHigher(data[parent], tail)) break;
        data[hole] = data[parent];
        hole = parent;
    }
    data[hole] = tail;
    return top;
}

struct RailDijkstraTls {
    std::vector<RailHeapNode32> heap;
    std::vector<uint8_t>        visited;
    std::vector<uint32_t>       parents;
    std::vector<uint16_t>       dirty;
};
thread_local RailDijkstraTls t_rail_dijk_tls;

using FnRailRiverDijkstra = void(__fastcall*)(const uint8_t* seeds_arr, int32_t start_prov, uint8_t* out_map);
using FnRailResArrCtor    = void*(__fastcall*)(void* arr);
using FnRailResAssign     = void(__fastcall*)(void* dst, const void* src);

FnRailRiverDijkstra g_orig_rail_river_dijk = nullptr;
FnRailResArrCtor    g_fn_rail_res_arr_ctor = nullptr;
FnRailResAssign     g_fn_rail_res_assign   = nullptr;
const uint8_t* const* g_river_mgr_slot     = nullptr;
const int32_t*      g_river_lvl_slot       = nullptr;
const int64_t*      g_rail_cap_g1          = nullptr;
const int64_t*      g_rail_cap_g2          = nullptr;
const int64_t*      g_rail_cap_g3          = nullptr;

__forceinline int64_t InlineRailCap(int32_t lvl, int64_t health_ratio) noexcept {
    const int64_t lvl_fp = static_cast<int64_t>(lvl) * 100000LL;
    const int64_t dmg    = 100000LL - health_ratio;
    const int64_t t1     = FixedDiv100kExact(dmg * (*g_rail_cap_g1));
    const int64_t pen    = FixedDiv100kExact(t1 * lvl_fp);
    const int64_t base   = FixedDiv100kExact(lvl_fp * (*g_rail_cap_g2));
    return base - pen + (*g_rail_cap_g3);
}

__forceinline int64_t InlineRh24PenaltyMax(const uint8_t* prov_owner_sup, uint32_t prov) noexcept {
    const uint32_t mask = *reinterpret_cast<const uint32_t*>(prov_owner_sup + 0x9C);
    const uint8_t* const buckets = *reinterpret_cast<const uint8_t* const*>(prov_owner_sup + 0x90);
    int64_t pen = 0LL;

    {
        const uint32_t idx = (prov * 13u + 3u) & mask;
        const uint8_t* b = buckets + static_cast<int64_t>(idx) * 0x18LL;
        uint8_t psl = 1u;
        if (b[4] >= psl) {
            do {
                if (*reinterpret_cast<const uint32_t*>(b + 8) == prov &&
                    *reinterpret_cast<const uint32_t*>(b + 0x0C) == 3u) {
                    const int64_t v = *reinterpret_cast<const int64_t*>(b + 0x10);
                    pen = v;
                    break;
                }
                b += 0x18;
                ++psl;
            } while (psl <= b[4]);
        }
    }
    {
        const uint32_t idx = (prov * 13u + 2u) & mask;
        const uint8_t* b = buckets + static_cast<int64_t>(idx) * 0x18LL;
        uint8_t psl = 1u;
        if (b[4] >= psl) {
            do {
                if (*reinterpret_cast<const uint32_t*>(b + 8) == prov &&
                    *reinterpret_cast<const uint32_t*>(b + 0x0C) == 2u) {
                    const int64_t v = *reinterpret_cast<const int64_t*>(b + 0x10);
                    if (v > pen) pen = v;
                    break;
                }
                b += 0x18;
                ++psl;
            } while (psl <= b[4]);
        }
    }
    return pen;
}

void __fastcall DetourRailRiverDijkstra(
    const uint8_t* seeds_arr, int32_t start_prov, uint8_t* out_map) noexcept {
    const uint8_t* const gs = *g_gamestate_slot;
    const int32_t num_provs = *reinterpret_cast<const int32_t*>(gs + 0x2BC);
    if (num_provs <= 0) return;

    const uint8_t* const supply_graph = *reinterpret_cast<const uint8_t* const*>(gs + 0x3D8);
    const uint8_t* const* const ctry_sup_arr = *reinterpret_cast<const uint8_t* const* const*>(supply_graph + 0x108);
    const uint8_t* const prov_flags_base = *reinterpret_cast<const uint8_t* const*>(supply_graph + 0x10);
    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);

    const uint8_t* const gs8 = gs + 8;
    const auto vfn2 = (*reinterpret_cast<const FnGetProvArrayPtr* const*>(gs8))[2];
    const uint8_t* const* const provs = *vfn2(gs8);

    const uint8_t* const root_prov_obj = provs[start_prov];
    const uint32_t root_owner_raw = *reinterpret_cast<const uint32_t*>(root_prov_obj + 0x188);
    const int32_t root_owner_idx = (root_owner_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[root_owner_raw]);
    const uint8_t* const access_info = *reinterpret_cast<const uint8_t* const*>(ctry_sup_arr[root_owner_idx] + 0x80);
    const uint8_t* const access_lut = *reinterpret_cast<const uint8_t* const*>(access_info + 0xD0);
    const uint32_t* const access_extra = *reinterpret_cast<const uint32_t* const*>(access_info + 0xE8);
    const int32_t access_extra_cnt = *reinterpret_cast<const int32_t*>(access_info + 0xF4);

    const uint8_t* const rail_mgr = *reinterpret_cast<const uint8_t* const*>(gs + 0x3E0);
    const uint8_t* const* const rail_arr = *reinterpret_cast<const uint8_t* const* const*>(rail_mgr + 8);
    const uint8_t* const river_mgr = *g_river_mgr_slot;
    const uint8_t* const* const river_arr = *reinterpret_cast<const uint8_t* const* const*>(river_mgr + 0x268);
    const int32_t river_lvl = *g_river_lvl_slot;
    const int64_t river_base_cap = InlineRailCap(river_lvl, 100000LL);

    RailDijkstraTls& tls = t_rail_dijk_tls;
    const size_t np = static_cast<size_t>(num_provs);
    if (tls.visited.size() < np) {
        tls.visited.assign(np, 0u);
        tls.parents.assign(np, 0u);
    }
    tls.heap.clear();
    tls.dirty.clear();

    uint8_t* const visited = tls.visited.data();
    uint32_t* const parents = tls.parents.data();

    const auto* const seed_ptr = *reinterpret_cast<const RailHeapNode32* const*>(seeds_arr);
    const int32_t seed_cnt = *reinterpret_cast<const int32_t*>(seeds_arr + 0x0C);
    if (seed_cnt > 0) {
        if (tls.heap.capacity() < static_cast<size_t>(seed_cnt) + 256u) {
            tls.heap.reserve(static_cast<size_t>(seed_cnt) + 256u);
        }
        for (int32_t i = 0; i < seed_cnt; ++i) {
            RailHeapPush(tls.heap, seed_ptr[i]);
        }
    }

    while (!tls.heap.empty()) {
        const RailHeapNode32 cur = RailHeapPop(tls.heap);
        const uint8_t vbit = (cur.flags & 1u) ? 1u : ((cur.flags & 4u) ? 2u : ((cur.flags & 8u) ? 4u : 2u));
        const uint16_t cur_p = cur.prov;
        const uint8_t old_v = visited[cur_p];
        if ((old_v & vbit) != 0u) continue;

        if (old_v == 0u) {
            tls.dirty.push_back(cur_p);
        }
        if ((cur.flags & 4u) != 0u) {
            parents[cur_p] = (parents[cur_p] & 0xFFFF0000u) | static_cast<uint32_t>(cur.prev_prov);
        } else if ((cur.flags & 8u) != 0u) {
            parents[cur_p] = (parents[cur_p] & 0x0000FFFFu) | (static_cast<uint32_t>(cur.prev_prov) << 16);
        }
        visited[cur_p] = old_v | vbit;

        if ((cur.flags & 1u) != 0u && static_cast<int32_t>(cur_p) != start_prov) {
            uint32_t h = static_cast<uint32_t>(cur_p);
            h ^= (h >> 16);
            h *= 0x45D9F3Bu;
            h ^= (h >> 16);
            h *= 0x45D9F3Bu;
            h ^= (h >> 16);

            const int32_t mask = *reinterpret_cast<const int32_t*>(out_map + 0x14);
            uint8_t* const obuckets = *reinterpret_cast<uint8_t* const*>(out_map + 0x08);
            const uint8_t* b = obuckets + static_cast<int64_t>(static_cast<int32_t>(h) & mask) * 0xA0LL;
            uint8_t psl = 1u;
            bool found = false;
            if (b[4] >= psl) {
                do {
                    if (*reinterpret_cast<const uint32_t*>(b + 8) == static_cast<uint32_t>(cur_p)) {
                        found = (b[4] != 0xFFu);
                        break;
                    }
                    b += 0xA0;
                    ++psl;
                } while (psl <= b[4]);
            }
            if (found) continue;

            RH160Result emp{};
            const uint16_t key16 = cur_p;
            DetourRH160TryEmplace(out_map, &emp, static_cast<int32_t>(h), &key16);
            if (emp.inserted == 0u) {
                alignas(8) uint8_t tmp_res[0x90]{};
                g_fn_rail_res_arr_ctor(tmp_res);
                g_fn_rail_res_arr_ctor(tmp_res + 0x38);
                *reinterpret_cast<uint32_t*>(tmp_res + 0x84) = 0x00FFFFFFu;
                g_fn_rail_res_assign(emp.slot + 0x10, tmp_res);
                void* const p1 = *reinterpret_cast<void* const*>(tmp_res + 0x38);
                if (p1) {
                    void* const a1 = *reinterpret_cast<void* const*>(tmp_res + 0x48);
                    reinterpret_cast<FnPdxVtblFree>((*reinterpret_cast<void* const* const*>(a1))[2])(a1, p1);
                }
                void* const p0 = *reinterpret_cast<void* const*>(tmp_res);
                if (p0) {
                    void* const a0 = *reinterpret_cast<void* const*>(tmp_res + 0x10);
                    reinterpret_cast<FnPdxVtblFree>((*reinterpret_cast<void* const* const*>(a0))[2])(a0, p0);
                }
            }

            uint8_t* const slot = emp.slot;
            *reinterpret_cast<uint16_t*>(slot + 0x90) = static_cast<uint16_t>(start_prov);
            *reinterpret_cast<uint16_t*>(slot + 0x92) = cur_p;
            *reinterpret_cast<int64_t*>(slot + 0x80)  = cur.cap;
            slot[0x96] = cur.rail_lvl;
            *reinterpret_cast<int64_t*>(slot + 0x88)  = cur.bottleneck;
            slot[0x98] = (cur.flags >> 2) & 1u;
            slot[0x99] = (cur.flags >> 3) & 1u;
            slot[0x97] = (cur.flags >> 1) & 1u;
            *reinterpret_cast<uint16_t*>(slot + 0x94) = cur.river_id;

            if ((cur.flags & 0x0Cu) != 0u) {
                uint32_t trace_p = static_cast<uint32_t>(cur_p);
                const bool is_riv = (cur.flags & 8u) != 0u;
                while (trace_p != 0u) {
                    const int32_t psz = *reinterpret_cast<const int32_t*>(slot + 0x1C);
                    if (psz == *reinterpret_cast<const int32_t*>(slot + 0x18)) {
                        PdxGrowInt32Array(slot + 0x10, psz + 1);
                    }
                    (*reinterpret_cast<int32_t* const*>(slot + 0x10))[psz] = static_cast<int32_t>(trace_p);
                    *reinterpret_cast<int32_t*>(slot + 0x1C) = psz + 1;

                    const uint32_t o_raw = *reinterpret_cast<const uint32_t*>(provs[trace_p] + 0x188);
                    const int32_t o_idx = (o_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[o_raw]);
                    const int32_t csz = *reinterpret_cast<const int32_t*>(slot + 0x54);
                    int32_t* const carr = *reinterpret_cast<int32_t* const*>(slot + 0x48);
                    bool seen_c = false;
                    for (int32_t j = 0; j < csz; ++j) {
                        if (carr[j] == o_idx) { seen_c = true; break; }
                    }
                    if (!seen_c) {
                        if (csz == *reinterpret_cast<const int32_t*>(slot + 0x50)) {
                            PdxGrowInt32Array(slot + 0x48, csz + 1);
                        }
                        (*reinterpret_cast<int32_t* const*>(slot + 0x48))[csz] = o_idx;
                        *reinterpret_cast<int32_t*>(slot + 0x54) = csz + 1;
                    }

                    const uint32_t par = parents[trace_p];
                    trace_p = is_riv ? (par >> 16) : (par & 0xFFFFu);
                }
            }
            continue;
        }

        const uint32_t cur_owner_raw = *reinterpret_cast<const uint32_t*>(provs[cur_p] + 0x188);
        const int32_t cur_owner_idx = (cur_owner_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[cur_owner_raw]);
        const uint8_t* const cur_owner_sup = ctry_sup_arr[cur_owner_idx];
        const int64_t penalty = InlineRh24PenaltyMax(cur_owner_sup, static_cast<uint32_t>(cur_p));

        const bool do_rail  = ((cur.flags & 5u) != 0u);
        const bool do_river = ((cur.flags & 9u) != 0u);

        if (do_rail) {
            const uint8_t* const rn = rail_arr[cur_p];
            if (rn && *reinterpret_cast<const int32_t*>(rn + 0x68) <= 0) {
                int64_t health = 0;
                DetourBuildingHealthRatio(rn, &health);
                if (health > 0) {
                    const int32_t ecnt = *reinterpret_cast<const int32_t*>(rn + 0x44);
                    const uint8_t* const edges = *reinterpret_cast<const uint8_t* const*>(rn + 0x38);
                    for (int32_t e = 0; e < ecnt; ++e) {
                        const int32_t next_p = *reinterpret_cast<const int32_t*>(edges + static_cast<int64_t>(e) * 8);
                        const int32_t r_lvl  = *reinterpret_cast<const int32_t*>(edges + static_cast<int64_t>(e) * 8 + 4);
                        const uint8_t* const next_rn = rail_arr[next_p];
                        if (!next_rn || *reinterpret_cast<const int32_t*>(next_rn + 0x68) > 0) continue;
                        if ((visited[static_cast<uint16_t>(next_p)] & 2u) != 0u) continue;

                        const uint32_t np_owner_raw = *reinterpret_cast<const uint32_t*>(provs[next_p] + 0x188);
                        const int32_t np_owner_idx = (np_owner_raw == 0u) ? 0 : static_cast<int32_t>(tag_to_idx[np_owner_raw]);
                        bool allowed = (access_lut[np_owner_idx] != 0u);
                        if (!allowed && access_extra_cnt > 0) {
                            for (int32_t b = 0; b < access_extra_cnt; ++b) {
                                const uint32_t a = access_extra[b];
                                if (a == np_owner_raw ||
                                    (a != 0u && np_owner_raw != 0u && static_cast<int32_t>(tag_to_idx[a]) == np_owner_idx)) {
                                    allowed = true;
                                    break;
                                }
                            }
                        }
                        if (!allowed) continue;

                        const uint8_t* const pf = prov_flags_base + static_cast<int64_t>(next_p) * 32LL;
                        const uint8_t nflags = (pf[0x14] != 0u || pf[0x15] != 0u ||
                                                *reinterpret_cast<const uint16_t*>(pf + 0x12) != 0u ||
                                                (pf[0x18] & 1u) != 0u) ? 5u : 4u;
                        const int64_t edge_cap = InlineRailCap(r_lvl, health);
                        int64_t new_cap = cur.cap;
                        int64_t new_bn  = cur.bottleneck;
                        uint8_t new_lvl = cur.rail_lvl;
                        if (edge_cap < new_cap) {
                            new_cap = edge_cap;
                            new_bn  = health;
                            new_lvl = static_cast<uint8_t>(r_lvl);
                        }
                        RailHeapNode32 nxt{};
                        nxt.cap        = new_cap - penalty;
                        nxt.bottleneck = new_bn;
                        nxt.prov       = static_cast<uint16_t>(next_p);
                        nxt.prev_prov  = cur_p;
                        nxt.river_id   = 0xFFFFu;
                        nxt.hops       = static_cast<uint16_t>(cur.hops + 1u);
                        nxt.rail_lvl   = new_lvl;
                        nxt.flags      = nflags;
                        RailHeapPush(tls.heap, nxt);
                    }
                }
            }
        }

        if (do_river) {
            const uint8_t* const rn = river_arr[cur_p];
            const int32_t cur_rcnt = *reinterpret_cast<const int32_t*>(rn + 0x34);
            if (cur_rcnt != 0) {
                const uint8_t* const redges = *reinterpret_cast<const uint8_t* const*>(rn + 0x70);
                const int32_t redge_cnt = *reinterpret_cast<const int32_t*>(rn + 0x7C);
                const int32_t* const cur_rivs = *reinterpret_cast<const int32_t* const*>(rn + 0x28);
                const int64_t rcap = (cur.cap < river_base_cap) ? cur.cap : river_base_cap;
                const uint8_t rlvl_out = (static_cast<int32_t>(cur.rail_lvl) < river_lvl)
                    ? cur.rail_lvl : static_cast<uint8_t>(river_lvl);

                for (int32_t e = 0; e < redge_cnt; ++e) {
                    const int32_t next_p = *reinterpret_cast<const int32_t*>(redges + static_cast<int64_t>(e) * 0x30LL + 8);
                    if ((visited[static_cast<uint16_t>(next_p)] & 4u) != 0u) continue;
                    const uint8_t* const next_rn = river_arr[next_p];
                    const int32_t next_rcnt = *reinterpret_cast<const int32_t*>(next_rn + 0x34);
                    if (next_rcnt == 0) continue;

                    const uint8_t* const pf = prov_flags_base + static_cast<int64_t>(next_p) * 32LL;
                    const uint8_t nflags = (pf[0x14] != 0u || pf[0x15] != 0u ||
                                            *reinterpret_cast<const uint16_t*>(pf + 0x12) != 0u ||
                                            (pf[0x18] & 1u) != 0u) ? 9u : 8u;
                    const int32_t* const next_rivs = *reinterpret_cast<const int32_t* const*>(next_rn + 0x28);

                    if ((cur.flags & 1u) != 0u) {
                        for (int32_t r = 0; r < cur_rcnt; ++r) {
                            const int32_t rid = cur_rivs[r];
                            bool shared = false;
                            for (int32_t j = 0; j < next_rcnt; ++j) {
                                if (next_rivs[j] == rid) { shared = true; break; }
                            }
                            if (!shared) continue;
                            RailHeapNode32 nxt{};
                            nxt.cap        = rcap - penalty;
                            nxt.bottleneck = 100000LL;
                            nxt.prov       = static_cast<uint16_t>(next_p);
                            nxt.prev_prov  = cur_p;
                            nxt.river_id   = static_cast<uint16_t>(rid);
                            nxt.hops       = static_cast<uint16_t>(cur.hops + 1u);
                            nxt.rail_lvl   = rlvl_out;
                            nxt.flags      = nflags;
                            RailHeapPush(tls.heap, nxt);
                        }
                    } else {
                        const int32_t want_rid = static_cast<int32_t>(static_cast<int16_t>(cur.river_id));
                        bool shared = false;
                        for (int32_t j = 0; j < next_rcnt; ++j) {
                            if (next_rivs[j] == want_rid) { shared = true; break; }
                        }
                        if (!shared) continue;
                        RailHeapNode32 nxt{};
                        nxt.cap        = rcap;
                        nxt.bottleneck = 0LL;
                        nxt.prov       = static_cast<uint16_t>(next_p);
                        nxt.prev_prov  = cur_p;
                        nxt.river_id   = cur.river_id;
                        nxt.hops       = static_cast<uint16_t>(cur.hops + 1u);
                        nxt.rail_lvl   = rlvl_out;
                        nxt.flags      = nflags;
                        RailHeapPush(tls.heap, nxt);
                    }
                }
            }
        }
    }

    for (uint16_t dp : tls.dirty) {
        visited[dp] = 0u;
        parents[dp] = 0u;
    }
}

uint32_t g_wave23_hooked = 0;
bool     g_supply_prov_range_dtor_hooked = false;

using FnPdxAllocFree = void(__fastcall*)(void* alloc, void* ptr);

__forceinline void FastPdxAllocFree(void* alloc, void* ptr) noexcept {
    const void* const new_del = g_pdx_new_del_alloc;
    if (alloc == new_del) {
        if (mi_is_in_heap_region(ptr)) {
            mi_free(ptr);
            return;
        }
    } else if (g_small_alloc_vtbl &&
               *reinterpret_cast<const void* const*>(alloc) == g_small_alloc_vtbl) {
        if (ptr == reinterpret_cast<uint8_t*>(alloc) + 8) {
            return;
        }
        if (mi_is_in_heap_region(ptr)) {
            mi_free(ptr);
            return;
        }
    }
    const auto vfree = (*reinterpret_cast<const FnPdxAllocFree* const*>(alloc))[2];
    vfree(alloc, ptr);
}

void __fastcall DetourSupplyProvRangeDtor(uint8_t** arr_slot, int32_t begin_idx, int32_t end_idx) noexcept {
    end_idx = hoi4_accel::ExpandSparseRangeDtorEnd(arr_slot, begin_idx, end_idx);
    if (begin_idx >= end_idx) return;
    uint8_t* const base = *arr_slot;
    uint8_t* cur = base + static_cast<int64_t>(begin_idx) * 0xD8LL;
    int64_t rem = static_cast<int64_t>(end_idx) - static_cast<int64_t>(begin_idx);
    do {
        if (rem > 2) {
            _mm_prefetch(reinterpret_cast<const char*>(cur + 2 * 0xD8), _MM_HINT_T0);
        }
        void* const p30 = *reinterpret_cast<void**>(cur + 0x30);
        if (p30) {
            *reinterpret_cast<int32_t*>(cur + 0x3C) = 0;
            void* const alloc30 = *reinterpret_cast<void**>(cur + 0x40);
            FastPdxAllocFree(alloc30, p30);
            *reinterpret_cast<void**>(cur + 0x30) = nullptr;
            *reinterpret_cast<int32_t*>(cur + 0x38) = 0;
        }
        void* const p18 = *reinterpret_cast<void**>(cur + 0x18);
        if (p18) {
            *reinterpret_cast<int32_t*>(cur + 0x24) = 0;
            void* const alloc18 = *reinterpret_cast<void**>(cur + 0x28);
            FastPdxAllocFree(alloc18, p18);
            *reinterpret_cast<void**>(cur + 0x18) = nullptr;
            *reinterpret_cast<int32_t*>(cur + 0x20) = 0;
        }
        cur += 0xD8;
    } while (--rem != 0);
}

void* __fastcall DetourSupplyObjE8Dtor(uint8_t* obj, uint32_t flags) noexcept {
    if (void* const p = *reinterpret_cast<void**>(obj + 0xD0)) {
        *reinterpret_cast<int32_t*>(obj + 0xDC) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0xE0), p);
        *reinterpret_cast<void**>(obj + 0xD0) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0xD8) = 0;
    }
    if (void* const p = *reinterpret_cast<void**>(obj + 0xB8)) {
        *reinterpret_cast<int32_t*>(obj + 0xC4) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0xC8), p);
        *reinterpret_cast<void**>(obj + 0xB8) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0xC0) = 0;
    }
    if (void* const p = *reinterpret_cast<void**>(obj + 0xA0)) {
        *reinterpret_cast<int32_t*>(obj + 0xAC) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0xB0), p);
        *reinterpret_cast<void**>(obj + 0xA0) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0xA8) = 0;
    }
    if (void* const p = *reinterpret_cast<void**>(obj + 0x60)) {
        *reinterpret_cast<int32_t*>(obj + 0x6C) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0x70), p);
        *reinterpret_cast<void**>(obj + 0x60) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0x68) = 0;
    }
    if ((flags & 1u) != 0u) {
        FastFreeSized(obj, 0xE8u);
    }
    return obj;
}

void __fastcall DetourSupplyObj60Dtor(uint8_t** obj_slot) noexcept {
    uint8_t* const obj = *obj_slot;
    if (!obj) return;
    if (void* const p = *reinterpret_cast<void**>(obj + 0x40)) {
        *reinterpret_cast<int32_t*>(obj + 0x4C) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0x50), p);
        *reinterpret_cast<void**>(obj + 0x40) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0x48) = 0;
    }
    if (void* const p = *reinterpret_cast<void**>(obj + 0x28)) {
        *reinterpret_cast<int32_t*>(obj + 0x34) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0x38), p);
        *reinterpret_cast<void**>(obj + 0x28) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0x30) = 0;
    }
    if (void* const p = *reinterpret_cast<void**>(obj + 0x10)) {
        *reinterpret_cast<int32_t*>(obj + 0x1C) = 0;
        FastPdxAllocFree(*reinterpret_cast<void**>(obj + 0x20), p);
        *reinterpret_cast<void**>(obj + 0x10) = nullptr;
        *reinterpret_cast<int32_t*>(obj + 0x18) = 0;
    }
    FastFreeSized(obj, 0x60u);
}

int32_t __fastcall DetourGsFindInt32Arr(const uint8_t* obj, int32_t target) noexcept {
    const int32_t cnt = *reinterpret_cast<const int32_t*>(obj + 0x34C);
    if (cnt == 0) return target;
    if (cnt > 0) {
        const int32_t* const arr = *reinterpret_cast<const int32_t* const*>(obj + 0x340);
        const int32_t idx = algo::SimdFindInt32_SSE2(arr, cnt, target);
        if (idx >= 0) return idx;
    }
    return 0;
}

void* __fastcall DetourRH24Pair64Find(const uint8_t* map, const uint32_t* key_ptr) noexcept {
    return algo::RobinHoodPair64Find(map, algo::PackPair64(key_ptr[0], key_ptr[1]));
}

void __fastcall DetourClearCountrySlotF0(uint8_t* obj, const uint32_t* tag_ptr) noexcept {
    const uint32_t raw = *tag_ptr;
    int32_t idx = 0;
    if (raw != 0u) {
        const uint8_t* const gs = *g_gamestate_slot;
        const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
        idx = static_cast<int32_t>(tag_to_idx[raw]);
    }
    uint8_t* const* const tbl = *reinterpret_cast<uint8_t* const* const*>(obj + 0x30);
    if (uint8_t* const slot = tbl[idx]) {
        *reinterpret_cast<uint64_t*>(slot + 0xF0) = 0ULL;
    }
}

using FnTriggerIsValid     = uint8_t(__fastcall*)(const uint8_t* trig, void* scope);
using FnCheckScopeValid    = uint8_t(__fastcall*)(const uint8_t* trig, void* scope);
using FnAcquireTempVarMap  = uint8_t(__fastcall*)();
using FnSvGuardCtorW25     = void*(__fastcall*)(void* guard, void* scope, uint8_t write_back);
using FnSvGuardDtorW25     = void(__fastcall*)(void* guard);
using FnDecisionVisible    = uint8_t(__fastcall*)(const uint8_t* decision, const void* tag);
using FnScopeCtorW25       = void*(__fastcall*)(void* scope, uint32_t zero);
using FnScopeSetCtryW25    = void(__fastcall*)(void* scope, const void* tag, uint8_t flag);
using FnScopeDtorW25       = void(__fastcall*)(void* scope);

FnTriggerIsValid    g_orig_trigger_is_valid    = nullptr;
FnCheckScopeValid   g_fn_check_scope_valid     = nullptr;
FnAcquireTempVarMap g_orig_acquire_temp_varmap = nullptr;
FnSvGuardCtorW25    g_fn_sv_guard_ctor_w25     = nullptr;
FnSvGuardDtorW25    g_fn_sv_guard_dtor_w25     = nullptr;
FnDecisionVisible   g_orig_decision_visible    = nullptr;
FnScopeCtorW25      g_fn_scope_ctor_w25        = nullptr;
FnScopeSetCtryW25   g_fn_scope_set_ctry_w25    = nullptr;
FnScopeDtorW25      g_fn_scope_dtor_w25        = nullptr;
const uint8_t*      g_prof_enabled_slot        = nullptr;
const uint8_t*      g_trig_log_slot            = nullptr;
const uint8_t*      g_decision_nochecks_slot   = nullptr;
uint32_t            g_wave25_hooked            = 0;

using FnHasWarBetweenProvs = uint8_t(__fastcall*)(const uint8_t* list, void* out_desc);
using FnCatIdToMask        = uint64_t(__fastcall*)(int32_t cat_id);
using FnSubUnitCatMask     = uint64_t(__fastcall*)(const uint8_t* sub_unit);

FnHasWarBetweenProvs g_orig_has_war_between_provs = nullptr;
FnCatIdToMask        g_fn_cat_id_to_mask          = nullptr;
FnSubUnitCatMask     g_fn_subunit_cat_mask        = nullptr;
FnSvGuardCtorW25     g_orig_sv_guard_ctor_w26     = nullptr;
FnSvGuardDtorW25     g_orig_sv_guard_dtor_w26     = nullptr;
FnDecisionVisible    g_orig_decision_available    = nullptr;
uint32_t             g_dec_can_take_mod_id        = 0;
uint32_t             g_wave26_hooked              = 0;

thread_local algo::TlsArrayIdCache<128u, 8u> t_id8_cache{};

const uint8_t* __fastcall DetourFindObjById8(const uint8_t* arr_obj, int32_t target_id) noexcept {
    const int32_t sz = *reinterpret_cast<const int32_t*>(arr_obj + 0x0C);
    const uint8_t* const* const data = *reinterpret_cast<const uint8_t* const* const*>(arr_obj);
    return t_id8_cache.Find<8u>(data, sz, target_id);
}

uint8_t __fastcall DetourAcquireTempVarMap() noexcept {
    const uint32_t tls_idx = *g_hoi4_tls_index_slot;
    auto* const tls_base = reinterpret_cast<uint8_t**>(__readgsqword(0x58))[tls_idx];
    if (tls_base[0x28] != 0u) {
        return 0u;
    }
    if (tls_base[0x20E8] == 0u) {
        return g_orig_acquire_temp_varmap();
    }
    uint8_t* const vmap = tls_base + 0x30;
    if (*reinterpret_cast<const int32_t*>(vmap + 0x20) > 0) {
        DetourVarMapClear(vmap);
    }
    t_temp_vm_dirty.map_vmap   = vmap;
    t_temp_vm_dirty.buckets    = *reinterpret_cast<uint8_t**>(vmap + 0x18);
    t_temp_vm_dirty.mask       = *reinterpret_cast<const int32_t*>(vmap + 0x24);
    t_temp_vm_dirty.max_psl    = vmap[0x28];
    t_temp_vm_dirty.count      = 0u;
    t_temp_vm_dirty.overflowed = false;
    tls_base[0x28] = 1u;
    return 1u;
}

uint8_t __fastcall DetourTriggerIsValid(const uint8_t* trig, void* scope) noexcept {
    hoi4_accel::FlushDeferredCountryTrades();
    if (*g_prof_enabled_slot != 0u || *g_trig_log_slot != 0u) {
        return g_orig_trigger_is_valid(trig, scope);
    }

    using FnGetScopeMask = uint32_t(__fastcall*)(const uint8_t*);
    using FnEvalTrig22   = uint8_t(__fastcall*)(const uint8_t*, void*);
    const void* const* const vt = *reinterpret_cast<const void* const* const*>(trig);
    const uint32_t req = reinterpret_cast<FnGetScopeMask>(vt[14])(trig);
    if (req != 0u) {
        const auto* const sc = reinterpret_cast<const uint8_t*>(scope);
        bool ok = false;
        if ((req & 2u) != 0u && *reinterpret_cast<const int32_t*>(sc + 0xA8) > 0) ok = true;
        else if ((req & 4u) != 0u && *reinterpret_cast<const int32_t*>(sc + 8) > 0) ok = true;
        else if ((req & 0x10u) != 0u && *reinterpret_cast<const void* const*>(sc + 0x60) != nullptr) ok = true;
        else if ((req & 0x40u) != 0u && *reinterpret_cast<const void* const*>(sc + 0x48) != nullptr) ok = true;
        else ok = (g_fn_check_scope_valid(trig, scope) != 0u);
        if (!ok) {
            return g_orig_trigger_is_valid(trig, scope);
        }
    }

    const auto eval22 = reinterpret_cast<FnEvalTrig22>(vt[22]);
    const uint32_t tls_idx = *g_hoi4_tls_index_slot;
    auto* const tls_base = reinterpret_cast<uint8_t**>(__readgsqword(0x58))[tls_idx];
    if (tls_base[0x28] != 0u) {
        return eval22(trig, scope);
    }

    alignas(8) uint8_t guard[0x20]{};
    const auto ctor_fn = g_orig_sv_guard_ctor_w26 ? g_orig_sv_guard_ctor_w26 : g_fn_sv_guard_ctor_w25;
    ctor_fn(guard, scope, 0u);
    const uint8_t res = eval22(trig, scope);
    if (guard[0] != 0u) {
        tls_base[0x28] = 0u;
    }
    return res;
}

uint32_t g_off_equip_ratio_key = 0x478u;
uint32_t g_off_subunit_arch    = 0x538u;
uint32_t g_off_arch_parent     = 0x548u;

template <size_t OtherStride, size_t OtherValOff>
int64_t* __fastcall DetourSortedEquipRatio(
    const uint8_t* self, int64_t* out, const uint8_t* other) noexcept {
    const int32_t n_other = *reinterpret_cast<const int32_t*>(other + 0x14);
    if (n_other <= 0) {
        *out = 0LL;
        return out;
    }

    const int32_t n_self = *reinterpret_cast<const int32_t*>(self + 0x14);
    if (n_self <= 0) {
        *out = 0LL;
        return out;
    }

    const uint8_t* cur_o = *reinterpret_cast<const uint8_t* const*>(other + 8);
    const uint8_t* const self_data = *reinterpret_cast<const uint8_t* const*>(self + 8);

    int64_t sum_num = 0LL;
    int64_t sum_den = 0LL;
    const uint32_t key_off = g_off_equip_ratio_key;

    for (int32_t i = 0; i < n_other; ++i) {
        const uint8_t* const o_obj = *reinterpret_cast<const uint8_t* const*>(cur_o);
        sum_den += *reinterpret_cast<const int64_t*>(cur_o + OtherValOff);
        const int32_t key = *reinterpret_cast<const int32_t*>(o_obj + key_off);
        int32_t lo = 0;
        int32_t hi = n_self;
        while (lo < hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            const uint8_t* const s_obj = *reinterpret_cast<const uint8_t* const*>(
                self_data + static_cast<int64_t>(mid) * 0x18LL);
            if (*reinterpret_cast<const int32_t*>(s_obj + key_off) < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < n_self) {
            const uint8_t* const entry = self_data + static_cast<int64_t>(lo) * 0x18LL;
            const uint8_t* const s_obj = *reinterpret_cast<const uint8_t* const*>(entry);
            if (*reinterpret_cast<const int32_t*>(s_obj + key_off) == key) {
                sum_num += *reinterpret_cast<const int64_t*>(entry + 0x10);
            }
        }
        cur_o += OtherStride;
    }

    if (sum_den == 0LL) {
        *out = 0LL;
        return out;
    }
    if (static_cast<uint64_t>(sum_num) + 0x7FFFFFFFFFFFFFFEULL > 0xFFFFFFFFFFFFFFFCULL) {
        *out = 0xFFFFFFFFLL;
        return out;
    }
    *out = (sum_num * 100000LL) / sum_den;
    return out;
}

uint8_t __fastcall DetourDecisionVisible(const uint8_t* decision, const void* tag) noexcept {
    if (*g_decision_nochecks_slot != 0u || *g_prof_enabled_slot != 0u) {
        return g_orig_decision_visible(decision, tag);
    }
    if (*reinterpret_cast<const int32_t*>(decision + 0x9D4) == 0) {
        return 1u;
    }
    alignas(8) uint8_t scope_buf[0xC0]{};
    g_fn_scope_ctor_w25(scope_buf, 0u);
    g_fn_scope_set_ctry_w25(scope_buf, tag, 1u);
    const uint8_t* const trig = decision + 0x9C0;
    const void* const* const vt = *reinterpret_cast<const void* const* const*>(trig);
    const uint8_t res = reinterpret_cast<FnTriggerIsValid>(vt[3])(trig, scope_buf);
    g_fn_scope_dtor_w25(scope_buf);
    return res;
}

uint8_t __fastcall DetourHasWarBetweenProvinces(const uint8_t* list, void* out_desc) noexcept {
    const int32_t n = *reinterpret_cast<const int32_t*>(list + 0x1C);
    if (n <= 1) {
        return 0u;
    }
    const uint8_t* const gs = *g_gamestate_slot;
    const uint8_t* const map_iface = gs + 8;
    using FnGetProv = const uint8_t*(__fastcall*)(const uint8_t*, int32_t);
    const auto get_prov = reinterpret_cast<FnGetProv>(
        (*reinterpret_cast<const void* const* const*>(map_iface))[0]);
    const int32_t* const prov_ids = *reinterpret_cast<const int32_t* const*>(list + 0x10);

    int32_t uniq_tags[64];
    uint32_t u = 0u;
    bool dup_seen = false;

    for (int32_t i = 0; i < n; ++i) {
        const uint8_t* const prov = get_prov(map_iface, prov_ids[i]);
        const int32_t tag = *reinterpret_cast<const int32_t*>(prov + 0x188);
        bool exists = false;
        for (uint32_t k = 0; k < u; ++k) {
            if (uniq_tags[k] == tag) {
                exists = true;
                dup_seen = true;
                break;
            }
        }
        if (!exists) {
            if (u >= 64u) {
                return g_orig_has_war_between_provs(list, out_desc);
            }
            uniq_tags[u++] = tag;
        }
    }

    if (u == 1u) {
        const uint8_t* const c0 = InlineTagToCountry(static_cast<uint32_t>(uniq_tags[0]));
        const uint8_t* const dip0 = *reinterpret_cast<const uint8_t* const*>(c0 + 0xF88);
        if (*reinterpret_cast<const int32_t*>(dip0 + 0x188) <= 0) {
            return 0u;
        }
        if (dup_seen) {
            OverlordPair16 pair{};
            DetourFindWarOverlord(&pair, c0, &uniq_tags[0]);
            if (pair.country != nullptr) {
                return out_desc ? g_orig_has_war_between_provs(list, out_desc) : 1u;
            }
        }
        return 0u;
    }

    const uint8_t* ctrys[64];
    for (uint32_t a = 0; a < u; ++a) {
        ctrys[a] = InlineTagToCountry(static_cast<uint32_t>(uniq_tags[a]));
    }
    for (uint32_t a = 0; a < u; ++a) {
        const uint8_t* const ca = ctrys[a];
        for (uint32_t b = a + 1u; b < u; ++b) {
            OverlordPair16 pair{};
            DetourFindWarOverlord(&pair, ca, &uniq_tags[b]);
            if (pair.country != nullptr) {
                return out_desc ? g_orig_has_war_between_provs(list, out_desc) : 1u;
            }
        }
    }
    if (dup_seen) {
        for (uint32_t a = 0; a < u; ++a) {
            const uint8_t* const ca = ctrys[a];
            const uint8_t* const dip = *reinterpret_cast<const uint8_t* const*>(ca + 0xF88);
            if (*reinterpret_cast<const int32_t*>(dip + 0x188) > 0) {
                OverlordPair16 pair{};
                DetourFindWarOverlord(&pair, ca, &uniq_tags[a]);
                if (pair.country != nullptr) {
                    return out_desc ? g_orig_has_war_between_provs(list, out_desc) : 1u;
                }
            }
        }
    }
    return 0u;
}

uint8_t __fastcall DetourSubUnitMatchesList(const uint8_t* sub_unit, const uint8_t* list) noexcept {
    const int32_t n = *reinterpret_cast<const int32_t*>(list + 0x0C);
    if (n <= 0) {
        return 0u;
    }
    const int32_t* const data = *reinterpret_cast<const int32_t* const*>(list);
    const int32_t id0 = *reinterpret_cast<const int32_t*>(sub_unit + 8);
    const uint8_t* const arch = *reinterpret_cast<const uint8_t* const*>(sub_unit + g_off_subunit_arch);
    const int32_t id1 = arch ? *reinterpret_cast<const int32_t*>(arch + 8) : id0;
    const uint8_t* const parent = arch ? *reinterpret_cast<const uint8_t* const*>(arch + g_off_arch_parent) : nullptr;
    const int32_t id2 = parent ? *reinterpret_cast<const int32_t*>(parent + 8) : id1;

    if (algo::SimdAnyOf3Int32_SSE2(data, n, id0, id1, id2)) {
        return 1u;
    }

    const uint64_t unit_mask = g_fn_subunit_cat_mask(sub_unit);
    if (unit_mask == 0ULL) {
        return 0u;
    }
    for (int32_t j = 0; j < n; ++j) {
        if ((g_fn_cat_id_to_mask(data[j]) & unit_mask) != 0ULL) {
            return 1u;
        }
    }
    return 0u;
}

void* __fastcall DetourSvGuardCtor(uint8_t* guard, void* scope, uint8_t is_effect) noexcept {
    const uint32_t tls_idx = *g_hoi4_tls_index_slot;
    const auto* const tls_base = reinterpret_cast<const uint8_t* const*>(__readgsqword(0x58))[tls_idx];
    if (tls_base[0x28] != 0u) {
        guard[0] = 0u;
        guard[1] = is_effect;
        *reinterpret_cast<uint64_t*>(guard + 8) = 0u;
        *reinterpret_cast<uint64_t*>(guard + 16) = 0u;
        return guard;
    }
    return g_orig_sv_guard_ctor_w26(guard, scope, is_effect);
}

void __fastcall DetourSvGuardDtor(uint8_t* guard) noexcept {
    if (guard[0] == 0u) {
        return;
    }
    if (guard[1] == 0u || *reinterpret_cast<const uint64_t*>(guard + 8) == 0u) {
        const uint32_t tls_idx = *g_hoi4_tls_index_slot;
        auto* const tls_base = reinterpret_cast<uint8_t**>(__readgsqword(0x58))[tls_idx];
        tls_base[0x28] = 0u;
        return;
    }
    g_orig_sv_guard_dtor_w26(guard);
}

uint8_t __fastcall DetourDecisionAvailable(const uint8_t* decision, const void* tag) noexcept {
    if (*g_decision_nochecks_slot != 0u || *g_prof_enabled_slot != 0u) {
        return g_orig_decision_available(decision, tag);
    }
    const uint8_t* const ctry = InlineTagToCountry(*reinterpret_cast<const uint32_t*>(tag));
    const uint8_t* const mgr  = *reinterpret_cast<const uint8_t* const*>(ctry + 0xF90);
    const uint8_t* const cmod = *reinterpret_cast<const uint8_t* const*>(mgr + 0xC8) + 0x5B8;
    int64_t mod_val = 0LL;
    DetourModifierGetValue(reinterpret_cast<const CModifierView*>(cmod), &mod_val, g_dec_can_take_mod_id);
    if (mod_val != 0LL) {
        return 0u;
    }
    if (*reinterpret_cast<const int32_t*>(decision + 0x8CC) == 0) {
        return 1u;
    }
    alignas(8) uint8_t scope_buf[0xC0]{};
    g_fn_scope_ctor_w25(scope_buf, 0u);
    g_fn_scope_set_ctry_w25(scope_buf, tag, 1u);
    const uint8_t* const trig = decision + 0x8B8;
    const void* const* const vt = *reinterpret_cast<const void* const* const*>(trig);
    const uint8_t res = reinterpret_cast<FnTriggerIsValid>(vt[3])(trig, scope_buf);
    g_fn_scope_dtor_w25(scope_buf);
    return res;
}

int64_t* __fastcall DetourSupplyMaxProvVal(
    const uint8_t* self, int64_t* out, const uint8_t* prov_list) noexcept {
    *out = 0LL;
    const int32_t n_list = *reinterpret_cast<const int32_t*>(prov_list + 0x24);
    if (n_list <= 0) {
        return out;
    }
    const uint8_t* const sub = *reinterpret_cast<const uint8_t* const*>(self + 0x80);
    const int32_t cnt = *reinterpret_cast<const int32_t*>(sub + 0x2CC);
    if (cnt <= 0) {
        return out;
    }
    const int32_t* const pairs = *reinterpret_cast<const int32_t* const*>(sub + 0x2C0);
    const uint8_t* const nodes = *reinterpret_cast<const uint8_t* const*>(sub + 0xB8);
    const uint8_t* const* const ptrs = *reinterpret_cast<const uint8_t* const* const*>(prov_list + 0x18);

    int64_t best = 0LL;
    for (int32_t i = 0; i < n_list; ++i) {
        if (i + 2 < n_list) {
            _mm_prefetch(reinterpret_cast<const char*>(ptrs[i + 2] + 0xA4), _MM_HINT_T0);
        }
        const int32_t key = *reinterpret_cast<const int32_t*>(ptrs[i] + 0xA4);
        int32_t lo = 0;
        int32_t rem = cnt;
        while (rem > 0) {
            const int32_t half = rem >> 1;
            const int32_t mid = lo + half;
            if (pairs[mid * 2] < key) {
                lo = mid + 1;
                rem = rem - half - 1;
            } else {
                rem = half;
            }
        }
        if (lo < cnt && pairs[lo * 2] == key) {
            const int32_t idx = pairs[lo * 2 + 1];
            if (idx != -1) {
                const int64_t v = *reinterpret_cast<const int64_t*>(
                    nodes + static_cast<int64_t>(idx) * 0xE8LL + 0x78);
                if (v > best) {
                    best = v;
                }
            }
        }
    }
    *out = best;
    return out;
}

void __fastcall DetourUpdateFrontFlags(uint8_t* self) noexcept {
    *reinterpret_cast<int32_t*>(self + 0x124) = 0;
    const int32_t n_fronts = *reinterpret_cast<const int32_t*>(self + 0x94);
    if (n_fronts <= 1) {
        return;
    }
    uint8_t* const fronts = *reinterpret_cast<uint8_t* const*>(self + 0x88);
    const uint8_t* const table70 = *reinterpret_cast<const uint8_t* const*>(self + 0x70);

    for (int32_t fi = 1; fi < n_fronts; ++fi) {
        uint8_t* const fe = fronts + static_cast<int64_t>(fi) * 0x38LL;
        uint32_t* const data = *reinterpret_cast<uint32_t* const*>(fe);
        const int32_t m = *reinterpret_cast<const int32_t*>(fe + 0x0C);
        uint8_t c30 = 0u;
        uint8_t c31 = 0u;
        for (int32_t j = 0; j < m; ++j) {
            if (j + 2 < m) {
                const uint32_t pv = data[j + 2];
                if ((pv & 0x08000000u) != 0u) {
                    _mm_prefetch(
                        reinterpret_cast<const char*>(
                            table70 + static_cast<int64_t>(pv & 0x07FFFFFFu) * 0x38LL + 0x30),
                        _MM_HINT_T0);
                }
            }
            uint32_t v = data[j];
            if ((v & 0x08000000u) == 0u) {
                continue;
            }
            const uint8_t* const nd = table70 + static_cast<int64_t>(v & 0x07FFFFFFu) * 0x38LL;
            if (nd[0x30] != 0u) {
                ++c30;
                v |= 0x10000000u;
                if (nd[0x31] != 0u) {
                    ++c31;
                    v |= 0x20000000u;
                } else {
                    v &= ~0x20000000u;
                }
            } else {
                v &= ~0x30000000u;
            }
            data[j] = v;
        }
        fe[0x30] = c30;
        fe[0x31] = c31;
        if (c31 > 0u) {
            const int32_t cur_sz  = *reinterpret_cast<const int32_t*>(self + 0x124);
            const int32_t cur_cap = *reinterpret_cast<const int32_t*>(self + 0x120);
            const uint64_t val = static_cast<uint64_t>(static_cast<uint32_t>(fi));
            if (cur_sz < cur_cap) {
                uint64_t* const out_buf = *reinterpret_cast<uint64_t* const*>(self + 0x118);
                out_buf[cur_sz] = val;
                *reinterpret_cast<int32_t*>(self + 0x124) = cur_sz + 1;
            } else {
                const int32_t grow1 = cur_sz + 1;
                const int32_t grow2 = static_cast<int32_t>(static_cast<float>(cur_cap) * 1.5f);
                const int32_t new_cap = (grow1 > grow2) ? grow1 : grow2;
                void* const alloc = *reinterpret_cast<void* const*>(self + 0x128);
                const void* const* const avt = *reinterpret_cast<const void* const* const*>(alloc);
                using FnAlloc = void*(__fastcall*)(void*, size_t, size_t);
                using FnFree  = void(__fastcall*)(void*, void*);
                auto* const nb = reinterpret_cast<uint64_t*>(
                    reinterpret_cast<FnAlloc>(avt[1])(alloc, static_cast<size_t>(new_cap) * 8u, 8u));
                nb[cur_sz] = val;
                void* const old_buf = *reinterpret_cast<void* const*>(self + 0x118);
                if (cur_sz > 0) {
                    std::memcpy(nb, old_buf, static_cast<size_t>(cur_sz) * 8u);
                }
                *reinterpret_cast<int32_t*>(self + 0x124) = 0;
                reinterpret_cast<FnFree>(avt[2])(alloc, old_buf);
                *reinterpret_cast<uint64_t**>(self + 0x118) = nb;
                *reinterpret_cast<int32_t*>(self + 0x120) = new_cap;
                *reinterpret_cast<int32_t*>(self + 0x124) = cur_sz + 1;
            }
        }
    }
}

using FnUnregister2DObj = void(__fastcall*)(void* obj);
FnUnregister2DObj g_fn_unregister_2d_obj = nullptr;
uint32_t          g_wave27_hooked        = 0;

uint32_t g_supply_pwch_hooked = 0u;
uint32_t g_kswi_jit_hooked    = 0u;
uint32_t g_jzmc_accel_hooked  = 0u;
uint32_t g_unit_ai_accel_hooked = 0u;
uint32_t g_render_accel_hooked = 0u;

void OnSessionReadOnlyReset() noexcept {
    hoi4_save::FlushSaveSpoolBarrier();
    ResetLptSchedHistory();
    hoi4_accel::OnSupplyPwchSessionReset();
    hoi4_accel::OnKswiJitSessionReset();
    hoi4_accel::OnJzmcSessionReset();
    hoi4_accel::OnUnitAiSessionReset();
    hoi4_accel::OnRenderAccelSessionReset();
    while (g_mod_flags_reset_lock.test_and_set(std::memory_order_acquire)) {
        _mm_pause();
    }
    for (uint32_t i = 0u; i < kMaxCachedModIds; ++i) {
        std::atomic_ref<uint8_t>(g_mod_flags[i]).store(0u, std::memory_order_relaxed);
    }
    g_cached_db_ptr.store(nullptr, std::memory_order_release);
    g_cached_dlc_mask.store(0xFFFFFFFFu, std::memory_order_release);
    g_mod_flags_reset_lock.clear(std::memory_order_release);
}

void __fastcall DetourUpdate2DTreeTransform(uint8_t* root,
                                            const float* parent_pos,
                                            float parent_alpha) noexcept {
    const float rx = *reinterpret_cast<const float*>(root + 0x80) + parent_pos[0];
    const float ry = *reinterpret_cast<const float*>(root + 0x84) + parent_pos[1];
    const float ra = parent_alpha * *reinterpret_cast<const float*>(root + 0x124);
    *reinterpret_cast<uint32_t*>(root + 0xC8) = 0u;
    *reinterpret_cast<float*>(root + 0xC0) = rx;
    *reinterpret_cast<float*>(root + 0xC4) = ry;
    *reinterpret_cast<float*>(root + 0x90) = ra;
    *reinterpret_cast<float*>(root + 0xA4) = ra;

    const int32_t root_cnt = *reinterpret_cast<const int32_t*>(root + 0xDC);
    if (root_cnt <= 0) return;

    struct Frame {
        uint8_t* const* ch;
        int32_t         cnt;
        float           px;
        float           py;
        float           pa;
    };
    Frame inline_stack[256];
    std::vector<Frame> spill_stack;
    size_t sp = 0u;
    bool using_spill = false;

    auto push_frame = [&](uint8_t* const* ch, int32_t cnt, float x, float y, float a) {
        if (!using_spill && sp < 256u) {
            inline_stack[sp++] = Frame{ ch, cnt, x, y, a };
        } else {
            if (!using_spill) {
                spill_stack.clear();
                spill_stack.reserve(sp + 64u);
                spill_stack.assign(inline_stack, inline_stack + sp);
                using_spill = true;
            }
            spill_stack.push_back(Frame{ ch, cnt, x, y, a });
        }
    };

    push_frame(*reinterpret_cast<uint8_t* const* const*>(root + 0xD0), root_cnt, rx, ry, ra);

    while (using_spill ? !spill_stack.empty() : (sp > 0u)) {
        Frame f;
        if (using_spill) {
            f = spill_stack.back();
            spill_stack.pop_back();
        } else {
            f = inline_stack[--sp];
        }

        uint8_t* const* const ch = f.ch;
        const int32_t cnt = f.cnt;
        const float px = f.px;
        const float py = f.py;
        const float pa = f.pa;

        for (int32_t i = 0; i < cnt; ++i) {
            if (i + 2 < cnt) {
                const uint8_t* const pf = ch[i + 2];
                _mm_prefetch(reinterpret_cast<const char*>(pf + 0x80), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 0xC0), _MM_HINT_T0);
            }
            uint8_t* const c = ch[i];
            const float cx = *reinterpret_cast<const float*>(c + 0x80) + px;
            const float cy = *reinterpret_cast<const float*>(c + 0x84) + py;
            const float ca = pa * *reinterpret_cast<const float*>(c + 0x124);
            *reinterpret_cast<uint32_t*>(c + 0xC8) = 0u;
            *reinterpret_cast<float*>(c + 0xC0) = cx;
            *reinterpret_cast<float*>(c + 0xC4) = cy;
            *reinterpret_cast<float*>(c + 0x90) = ca;
            *reinterpret_cast<float*>(c + 0xA4) = ca;

            const int32_t c_cnt = *reinterpret_cast<const int32_t*>(c + 0xDC);
            if (c_cnt > 0) {
                push_frame(*reinterpret_cast<uint8_t* const* const*>(c + 0xD0), c_cnt, cx, cy, ca);
            }
        }
    }

    if (using_spill) {
        spill_stack.clear();
    }
}

__forceinline int32_t FindPtrSse2(void* const* data, int32_t count, void* needle) noexcept {
    return algo::SimdFindPtr64_SSE2(data, count, needle);
}

int32_t __fastcall DetourRemovePtrArr(uint8_t* arr, void* const* target_ptr) noexcept {
    const int32_t count = *reinterpret_cast<const int32_t*>(arr + 0x0C);
    if (count <= 0) return 0;
    void** const data = *reinterpret_cast<void***>(arr);
    void* const needle = *target_ptr;

    const int32_t first = FindPtrSse2(data, count, needle);
    if (first >= count) return 0;

    int32_t dst = first;
    for (int32_t src = first + 1; src < count; ++src) {
        void* const p = data[src];
        if (p != needle) {
            data[dst++] = p;
        }
    }
    const int32_t removed = count - dst;
    if (removed > 0) {
        *reinterpret_cast<int32_t*>(arr + 0x0C) = dst;
        return removed;
    }
    return 0;
}

using FnLockedRemLock   = void(__fastcall*)(uint8_t* out_locked);
using FnLockedRemUnlock = void(__fastcall*)(void* mtx);
FnLockedRemLock   g_fn_locked_rem_lock   = nullptr;
FnLockedRemUnlock g_fn_locked_rem_unlock = nullptr;
void*             g_ptr_locked_rem_mtx   = nullptr;

uint8_t __fastcall DetourLockedSwapRemovePtr(uint8_t* arr, void* needle) {
    uint8_t locked = 0u;
    g_fn_locked_rem_lock(&locked);

    uint8_t removed_any = 0u;
    const int32_t count = *reinterpret_cast<const int32_t*>(arr + 0x0C);
    if (count > 0) {
        void** const data = *reinterpret_cast<void***>(arr);
        int32_t idx = FindPtrSse2(data, count, needle);
        if (idx < count) {
            removed_any = 1u;
            int32_t end = count;
            while (idx < end) {
                if (data[idx] == needle) {
                    --end;
                    data[idx] = data[end];
                } else {
                    ++idx;
                    if (idx < end) {
                        idx += FindPtrSse2(data + idx, end - idx, needle);
                    }
                }
            }
            *reinterpret_cast<int32_t*>(arr + 0x0C) = end;
        }
    }

    if (locked != 0u) {
        g_fn_locked_rem_unlock(g_ptr_locked_rem_mtx);
    }
    return removed_any;
}

void __fastcall DetourDelete2DObject(uint8_t* mgr, uint8_t* obj, uint8_t defer) {
    if (!obj || obj[0x145] != 0u) return;

    using FnV60 = void(__fastcall*)(void*);
    const void* const* vt = *reinterpret_cast<const void* const* const*>(obj);
    reinterpret_cast<FnV60>(vt[0x60 / 8])(obj);

    if (defer == 0u) {
        const int32_t cnt = *reinterpret_cast<const int32_t*>(mgr + 0x11C);
        if (cnt > 0) {
            void** const list = *reinterpret_cast<void***>(mgr + 0x110);
            const int32_t idx = FindPtrSse2(list, cnt, obj);
            if (idx < cnt) {
                g_fn_unregister_2d_obj(obj);
                void** const list2 = *reinterpret_cast<void***>(mgr + 0x110);
                const int32_t cnt2 = *reinterpret_cast<const int32_t*>(mgr + 0x11C);
                if (cnt2 > 0 && list2 != nullptr) {
                    const int32_t cur_idx = (idx < cnt2 && list2[idx] == obj)
                        ? idx
                        : FindPtrSse2(list2, cnt2, obj);
                    if (cur_idx < cnt2) {
                        list2[cur_idx] = list2[cnt2 - 1];
                        *reinterpret_cast<int32_t*>(mgr + 0x11C) = cnt2 - 1;
                    }
                }
            }
        }
    } else {
        obj[0x145] = 1u;
    }

    void* p_obj = obj;
    DetourRemovePtrArr(mgr + 0x68, &p_obj);
    DetourRemovePtrArr(mgr + 0x50, &p_obj);
    *reinterpret_cast<uint64_t*>(obj + 0x148) = 0u;

    if (defer == 0u) {
        using FnDeletingDtor = void(__fastcall*)(void*, uint32_t);
        const void* const* vt2 = *reinterpret_cast<const void* const* const*>(obj);
        reinterpret_cast<FnDeletingDtor>(vt2[0x48 / 8])(obj, 1u);
    } else {
        g_arr8_push_back(mgr + 0x10, &p_obj);
    }
}

uint8_t __fastcall DetourAnyCtryRelState2(void*, const uint8_t* self_ctry) noexcept {
    const uint8_t* const diplo = *reinterpret_cast<const uint8_t* const*>(self_ctry + 0x11F8);
    const uint8_t* const gs = *g_gamestate_slot;
    const uint8_t* const* const countries = *reinterpret_cast<const uint8_t* const* const*>(gs + g_off_gs_countries);
    const int32_t cnt = *reinterpret_cast<const int32_t*>(gs + g_off_gs_countries + 0x0Cu);
    if (cnt <= 0) return 0u;

    const uint32_t* const tag_to_idx = *reinterpret_cast<const uint32_t* const*>(gs + g_off_gs_tag_to_idx);
    const uint8_t* const* const rels = *reinterpret_cast<const uint8_t* const* const*>(diplo + 0x788);

    for (int32_t i = 0; i < cnt; ++i) {
        const uint8_t* const c = countries[i];
        if (c == self_ctry) continue;
        const uint32_t raw_tag = *reinterpret_cast<const uint32_t*>(c + 8);
        const int64_t idx = raw_tag ? static_cast<int64_t>(static_cast<int32_t>(tag_to_idx[raw_tag])) : 0LL;
        const uint8_t* const rel = rels[idx];
        if (rel && rel[8] == 2u) return 1u;
    }
    return 0u;
}

void* __fastcall DetourGetProvEdgeTarget(const uint8_t* self, int32_t idx) {
    uint8_t* const gs_obj = const_cast<uint8_t*>(*g_gamestate_slot) + 8u;
    const uint8_t* const sub = *reinterpret_cast<const uint8_t* const*>(self + 0xB8);
    const uint8_t* const arr = *reinterpret_cast<const uint8_t* const*>(sub + 0x70);
    const int32_t target_id = *reinterpret_cast<const int32_t*>(arr + static_cast<int64_t>(idx) * 48LL + 8LL);
    using FnV0 = void*(__fastcall*)(void*, int32_t);
    const void* const* vt = *reinterpret_cast<const void* const* const*>(gs_obj);
    return reinterpret_cast<FnV0>(vt[0])(gs_obj, target_id);
}

const uint8_t* __fastcall DetourFindSortedEntry12(const uint8_t* arr, const uint8_t* needle) noexcept {
    const uint8_t* base = *reinterpret_cast<const uint8_t* const*>(arr);
    const int64_t count = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(arr + 0x0C));
    const uint8_t* const end = base + count * 12LL;
    if (count <= 0) return end;

    uint64_t key = 0;
    std::memcpy(&key, needle + 4, sizeof(key));

    size_t len = static_cast<size_t>(count);
    while (len > 0u) {
        const size_t half = len >> 1;
        const uint8_t* const mid = base + half * 12u;
        uint64_t mid_key = 0;
        std::memcpy(&mid_key, mid + 4, sizeof(mid_key));
        if (mid_key < key) {
            base = mid + 12u;
            len -= half + 1u;
        } else {
            len = half;
        }
    }

    if (base != end) {
        uint64_t base_key = 0;
        std::memcpy(&base_key, base + 4, sizeof(base_key));
        if (!(key < base_key)) return base;
    }
    return end;
}

}

void PollGameWorldLifecycle(void* game_state) noexcept {
    if (!game_state) return;
    const auto* const gs = reinterpret_cast<const uint8_t*>(game_state);
    const uintptr_t gs_u = reinterpret_cast<uintptr_t>(game_state);

    const uintptr_t cur_ctry = (g_off_gs_countries != 0u)
        ? *reinterpret_cast<const uintptr_t*>(gs + g_off_gs_countries) : 0u;
    const uintptr_t cur_tidx = (g_off_gs_tag_to_idx != 0u)
        ? *reinterpret_cast<const uintptr_t*>(gs + g_off_gs_tag_to_idx) : 0u;

    const uintptr_t obs_before = g_session_bus.observed_world();
    const bool world_changed = g_session_bus.PollWorldPointer(gs_u);
    const uintptr_t prev_ctry = g_last_gs_countries_ptr.exchange(cur_ctry, std::memory_order_acq_rel);
    const uintptr_t prev_tidx = g_last_gs_tag_idx_ptr.exchange(cur_tidx, std::memory_order_acq_rel);

    bool secondary_changed = false;
    if (!world_changed && obs_before != 0u) {
        if ((prev_ctry != 0u && cur_ctry != 0u && prev_ctry != cur_ctry) ||
            (prev_tidx != 0u && cur_tidx != 0u && prev_tidx != cur_tidx)) {
            secondary_changed = true;
            g_session_bus.NotifyPostSaveLoad(gs_u);
        }
    }

    if (world_changed || secondary_changed) {
        g_naval_hour_epoch.fetch_add(1u, std::memory_order_acq_rel);
        g_lifecycle_world_resets.fetch_add(1u, std::memory_order_relaxed);
    }
}

void NotifyHourlyTickSimCaches() noexcept {
    g_naval_hour_epoch.fetch_add(1u, std::memory_order_release);
}

void RefreshModifierShadowIfNeeded() noexcept {
    if ((!g_mod_hooked && !g_unit_supply_scan_hooked) || !g_mod_def_db_slot) return;
    const uint8_t* const cur_db = *g_mod_def_db_slot;
    const FnGetDlcMask fn = g_dlc_mask_fn_slot ? *g_dlc_mask_fn_slot : nullptr;
    const uint32_t cur_dlc = fn ? fn() : 0u;
    EnsureModFlagsSynced(cur_db, cur_dlc);
}

bool InitSimAccel(uintptr_t host_base, const SimAccelConfig& cfg) {
    const auto& s = hoi4_sigs::g_sigs;
    bool any = false;

    if (cfg.modifier_getvalue_accel &&
        s.rva_modifier_get_value && s.near_modifier_get_val >= 5 &&
        s.rva_mod_def_db_ptr && s.rva_dlc_mask_fn_ptr) {
        g_mod_def_db_slot  = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_mod_def_db_ptr);
        g_dlc_mask_fn_slot = reinterpret_cast<FnGetDlcMask const*>(host_base + s.rva_dlc_mask_fn_ptr);
        std::memset(g_mod_flags, 0, sizeof(g_mod_flags));
        const uintptr_t addr = host_base + s.rva_modifier_get_value;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CModifier_GetValue",
                                          addr,
                                          s.near_modifier_get_val,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourModifierGetValue),
                                          &orig)) {
            g_orig_mod_get = reinterpret_cast<FnModGetVal>(orig);
            g_mod_hooked = true;
            any = true;
        }
    }

    if (!g_mod_def_db_slot && s.rva_mod_def_db_ptr && s.rva_dlc_mask_fn_ptr) {
        g_mod_def_db_slot  = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_mod_def_db_ptr);
        g_dlc_mask_fn_slot = reinterpret_cast<FnGetDlcMask const*>(host_base + s.rva_dlc_mask_fn_ptr);
        std::memset(g_mod_flags, 0, sizeof(g_mod_flags));
    }
    if (s.rva_game_static_ptr) {
        g_game_static_slot = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_game_static_ptr);
    }
    if (s.rva_modifier_get_value) {
        g_sres_mod_get_fn = g_mod_hooked
            ? &DetourModifierGetValue
            : reinterpret_cast<FnModGetVal>(host_base + s.rva_modifier_get_value);
    }
    if (s.rva_prov_get_dist && s.rva_sup_dist_mul_ptr) {
        g_fn_prov_get_dist     = reinterpret_cast<FnProvGetDist>(host_base + s.rva_prov_get_dist);
        g_supply_dist_mul_slot = reinterpret_cast<const int64_t*>(host_base + s.rva_sup_dist_mul_ptr);
    }

    if (cfg.array_insert_memmove && s.array_insert_8_count > 0) {
        void* detours[hoi4_sigs::kMaxArrayInsertSites] = {
            reinterpret_cast<void*>(&DetourArrayInsert8<0>),
            reinterpret_cast<void*>(&DetourArrayInsert8<1>),
            reinterpret_cast<void*>(&DetourArrayInsert8<2>),
            reinterpret_cast<void*>(&DetourArrayInsert8<3>),
        };
        for (uint32_t i = 0; i < s.array_insert_8_count && i < hoi4_sigs::kMaxArrayInsertSites; ++i) {
            if (!s.rva_array_insert_8[i] || s.near_array_insert_8[i] < 5) continue;
            const uintptr_t addr = host_base + s.rva_array_insert_8[i];
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            char nm[48];
            _snprintf_s(nm, sizeof(nm), _TRUNCATE, "HOI4_ArrayInsert8_%u", i);
            if (eng::patch::InstallInlineAuto(nm,
                                              addr,
                                              s.near_array_insert_8[i],
                                              abs_len ? abs_len : 14,
                                              detours[i],
                                              &orig)) {
                g_orig_insert8[i] = reinterpret_cast<FnArrayInsert8>(orig);
                ++g_insert8_hooked;
                any = true;
            }
        }
    }

    if (cfg.varmap_find_accel && s.rva_var_map_find && s.near_var_map_find >= 5) {
        const uintptr_t addr = host_base + s.rva_var_map_find;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CVariableMap_Find",
                                          addr,
                                          s.near_var_map_find,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourVarMapFind),
                                          &orig)) {
            g_orig_varmap_find = reinterpret_cast<FnVarMapFind>(orig);
            g_varmap_hooked = true;
            any = true;
        }
    }

    if (cfg.supply_heap_floyd_sift && s.rva_supply_heap_sift && s.near_supply_heap_sift >= 5) {
        const uintptr_t addr = host_base + s.rva_supply_heap_sift;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SupplyHeap_SiftDown",
                                          addr,
                                          s.near_supply_heap_sift,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSupplyHeapSiftDown),
                                          &orig)) {
            g_orig_supply_sift = reinterpret_cast<FnSupplySiftDown>(orig);
            g_supply_sift_hooked = true;
            any = true;
        }
    }

    if (cfg.strategic_air_invert && s.rva_strategic_air_upd && s.near_strategic_air_upd >= 5) {
        const uintptr_t addr = host_base + s.rva_strategic_air_upd;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CStrategicAir_HourlyUpdate",
                                          addr,
                                          s.near_strategic_air_upd,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourStrategicAirHourlyUpdate),
                                          &orig)) {
            g_orig_strategic_air_upd = reinterpret_cast<FnStrategicAirUpdate>(orig);
            g_air_invert_hooked = true;
            any = true;
        }
    }

    if (cfg.supply_heap_floyd_sift && s.rva_supply_heap_sift2 && s.near_supply_heap_sift2 >= 5) {
        const uintptr_t addr = host_base + s.rva_supply_heap_sift2;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SupplyHeap_SiftDown2",
                                          addr,
                                          s.near_supply_heap_sift2,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSupplyHeapSiftDown2),
                                          &orig)) {
            g_orig_supply_sift2 = reinterpret_cast<FnSupplySiftDown>(orig);
            g_supply_sift2_hooked = true;
            any = true;
        }
    }

    g_off_gs_tag_to_idx = s.off_gs_tag_to_idx;
    g_off_gs_countries  = s.off_gs_countries;
    if (s.rva_gamestate_ptr && s.off_gs_tag_to_idx) {
        g_gamestate_slot = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_gamestate_ptr);
    }

    if (cfg.sparse_remove_o1 && g_gamestate_slot &&
        s.rva_sparse_remove_all && s.near_sparse_remove_all >= 5) {
        const uintptr_t addr = host_base + s.rva_sparse_remove_all;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SparseSet_RemoveAll",
                                          addr,
                                          s.near_sparse_remove_all,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSparseRemoveAll),
                                          &orig)) {
            g_orig_sparse_remove = reinterpret_cast<FnSparseRemoveAll>(orig);
            g_sparse_rem_hooked = true;
            any = true;
        }
    }

    if (cfg.varmap_write_fastpath && s.rva_varmap_try_emplace && s.near_varmap_try_empl >= 5) {
        const uintptr_t addr = host_base + s.rva_varmap_try_emplace;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CVariableMap_TryEmplace",
                                          addr,
                                          s.near_varmap_try_empl,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourVarMapTryEmplace),
                                          &orig)) {
            g_orig_varmap_try_emplace = reinterpret_cast<FnVarMapTryEmplace>(orig);
            g_varmap_emp_hooked = true;
            any = true;
        }
    }
    if (cfg.varmap_write_fastpath && s.rva_varmap_get_or_ins && s.near_varmap_get_or_ins >= 5) {
        const uintptr_t addr = host_base + s.rva_varmap_get_or_ins;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CVariableMap_InsertOrGet",
                                          addr,
                                          s.near_varmap_get_or_ins,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourVarMapGetOrIns),
                                          &orig)) {
            g_orig_varmap_get_or_ins = reinterpret_cast<FnVarMapGetOrIns>(orig);
            g_varmap_ins_hooked = true;
            any = true;
        }
    }

    if (cfg.leaf_assert_bypass) {
        if (g_gamestate_slot && s.rva_tag_get_index && s.near_tag_get_index >= 5) {
            const uintptr_t addr = host_base + s.rva_tag_get_index;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_Tag_GetIndex",
                                              addr,
                                              s.near_tag_get_index,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourTagGetIndex),
                                              &orig)) {
                g_orig_tag_get_index = reinterpret_cast<FnTagGetIndex>(orig);
                ++g_leaf_fast_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.off_gs_countries &&
            s.rva_tag_get_country && s.near_tag_get_country >= 5) {
            const uintptr_t addr = host_base + s.rva_tag_get_country;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_Tag_GetCountry",
                                              addr,
                                              s.near_tag_get_country,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourTagGetCountry),
                                              &orig)) {
                g_orig_tag_get_country = reinterpret_cast<FnTagGetCountry>(orig);
                ++g_leaf_fast_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.off_gs_countries &&
            s.rva_tag_get_country2 && s.near_tag_get_country2 >= 5) {
            const uintptr_t addr = host_base + s.rva_tag_get_country2;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_Tag_GetCountry2",
                                              addr,
                                              s.near_tag_get_country2,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourTagGetCountry),
                                              &orig)) {
                ++g_leaf_fast_hooked;
                any = true;
            }
        }
        if (s.rva_trade_influence && s.near_trade_influence >= 5) {
            const uintptr_t addr = host_base + s.rva_trade_influence;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_GetCachedTradeInfluence",
                                              addr,
                                              s.near_trade_influence,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourGetCachedTradeInfluence),
                                              &orig)) {
                g_orig_trade_influence = reinterpret_cast<FnTradeInfluence>(orig);
                ++g_leaf_fast_hooked;
                any = true;
            }
        }
        if (s.rva_sparse_lookup && s.near_sparse_lookup >= 5) {
            const uintptr_t addr = host_base + s.rva_sparse_lookup;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SparseIndexedLookup",
                                              addr,
                                              s.near_sparse_lookup,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSparseIndexedLookup),
                                              &orig)) {
                g_orig_sparse_lookup = reinterpret_cast<FnSparseLookup>(orig);
                ++g_leaf_fast_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.rva_is_at_war_with && s.near_is_at_war_with >= 5) {
            const uintptr_t addr = host_base + s.rva_is_at_war_with;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_IsAtWarWith",
                                              addr,
                                              s.near_is_at_war_with,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourIsAtWarWith),
                                              &orig)) {
                g_orig_is_at_war = reinterpret_cast<FnIsAtWarWith>(orig);
                ++g_leaf_fast_hooked;
                any = true;
            }
        }
    }

    if (cfg.frustum_cull_simd && s.rva_frustum_cull && s.near_frustum_cull >= 5) {
        const uintptr_t addr = host_base + s.rva_frustum_cull;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_MapGraph_FrustumCull",
                                          addr,
                                          s.near_frustum_cull,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourFrustumCullRange),
                                          &orig)) {
            g_orig_frustum_cull = reinterpret_cast<FnFrustumCull>(orig);
            g_frustum_cull_hooked = true;
            any = true;
        }
    }

    if (s.rva_get_temp_varmap) {
        g_get_temp_varmap = reinterpret_cast<FnGetTempVarMap>(host_base + s.rva_get_temp_varmap);
    }
    if (s.rva_resolve_varmap) {
        g_fn_resolve_varmap = reinterpret_cast<FnResolveVarMap>(host_base + s.rva_resolve_varmap);
    }
    if (s.rva_hoi4_tls_index) {
        g_hoi4_tls_index_slot = reinterpret_cast<const uint32_t*>(host_base + s.rva_hoi4_tls_index);
    }
    if (s.rva_hoi4_op_new) {
        g_hoi4_op_new = reinterpret_cast<FnHoi4OpNew>(host_base + s.rva_hoi4_op_new);
    }
    if (s.rva_prof_enabled_flag) {
        g_prof_enabled_slot = reinterpret_cast<const uint8_t*>(host_base + s.rva_prof_enabled_flag);
    }
    {
        LateAccelContext pre_lctx{};
        pre_lctx.eval_sv_fn        = s.rva_script_val_eval
            ? reinterpret_cast<LateAccelContext::FnScriptValEval>(host_base + s.rva_script_val_eval)
            : nullptr;
        pre_lctx.get_temp_vm_fn    = g_get_temp_varmap;
        pre_lctx.resolve_vm_fn     = g_fn_resolve_varmap;
        pre_lctx.op_new_fn         = g_hoi4_op_new;
        pre_lctx.tls_index_slot    = g_hoi4_tls_index_slot;
        pre_lctx.prof_enabled_slot = g_prof_enabled_slot;
        pre_lctx.gamestate_slot    = g_gamestate_slot;
        pre_lctx.off_gs_tag_to_idx = g_off_gs_tag_to_idx;
        pre_lctx.off_gs_countries  = g_off_gs_countries;
        PrepareLateAccelContext(host_base, pre_lctx);
    }

    if (cfg.script_const_fastpath && s.rva_script_val_eval && s.near_script_val_eval >= 5) {
        if (s.rva_sv_formula_eval) {
            g_sv_formula_eval = reinterpret_cast<FnScriptValFormulaEval>(host_base + s.rva_sv_formula_eval);
        }
        const uintptr_t addr = host_base + s.rva_script_val_eval;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        if (eng::patch::InstallInlineAuto("HOI4_ScriptVal_Eval",
                                          addr,
                                          s.near_script_val_eval,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourScriptValEval),
                                          reinterpret_cast<void**>(&g_orig_script_val_eval))) {
            g_script_val_hooked = true;
            any = true;
        }
    }

    if (cfg.rel_can_trade_hoist && g_gamestate_slot && s.off_gs_countries &&
        s.rva_rel_can_trade && s.near_rel_can_trade >= 5) {
        const uintptr_t addr = host_base + s.rva_rel_can_trade;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_Rel_CanTrade",
                                          addr,
                                          s.near_rel_can_trade,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourRelCanTrade),
                                          &orig)) {
            g_orig_rel_can_trade = reinterpret_cast<FnRelCanTrade>(orig);
            g_rel_trade_hooked = true;
            any = true;
        }
    }

    if (cfg.gauss_score_closedform && s.rva_gauss_a_ptr && s.rva_gauss_b_ptr && s.rva_gauss_c_ptr) {
        g_gauss_a_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_gauss_a_ptr);
        g_gauss_b_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_gauss_b_ptr);
        g_gauss_c_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_gauss_c_ptr);
        if (s.rva_gauss_series && s.near_gauss_series >= 5) {
            const uintptr_t addr = host_base + s.rva_gauss_series;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_GaussSeries",
                                              addr,
                                              s.near_gauss_series,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourGaussSeries),
                                              &orig)) {
                g_orig_gauss_series = reinterpret_cast<FnGaussSeries>(orig);
                ++g_gauss_score_hooked;
                any = true;
            }
        }
        if (s.rva_score_day_ptr && s.rva_score_mul_ptr && s.rva_score_eval && s.near_score_eval >= 5) {
            g_score_day_ptr = reinterpret_cast<const int32_t*>(host_base + s.rva_score_day_ptr);
            g_score_mul_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_score_mul_ptr);
            const uintptr_t addr = host_base + s.rva_score_eval;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyScoreEval",
                                              addr,
                                              s.near_score_eval,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourScoreEval),
                                              &orig)) {
                g_orig_score_eval = reinterpret_cast<FnScoreEval>(orig);
                ++g_gauss_score_hooked;
                any = true;
            }
        }
    }

    if (cfg.supply_helpers_accel) {
        if (s.rva_rh24_try_emplace && s.near_rh24_try_emplace >= 5) {
            const uintptr_t addr = host_base + s.rva_rh24_try_emplace;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_RH24_TryEmplace",
                                              addr,
                                              s.near_rh24_try_emplace,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourRH24TryEmplace),
                                              &orig)) {
                g_orig_rh24_try_emplace = reinterpret_cast<FnRH24TryEmplace>(orig);
                ++g_supply_help_hooked;
                any = true;
            }
        }
        if (s.rva_arr4_push_back && s.near_arr4_push_back >= 5) {
            const uintptr_t addr = host_base + s.rva_arr4_push_back;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_Arr4_PushBack",
                                              addr,
                                              s.near_arr4_push_back,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourArr4PushBack),
                                              &orig)) {
                g_orig_arr4_push_back = reinterpret_cast<FnArr4PushBack>(orig);
                ++g_supply_help_hooked;
                any = true;
            }
        }
    }

    if (!g_orig_rh24_try_emplace && s.rva_rh24_try_emplace) {
        g_orig_rh24_try_emplace = reinterpret_cast<FnRH24TryEmplace>(host_base + s.rva_rh24_try_emplace);
    }

    if (s.rva_hoi4_op_delete) {
        g_hoi4_op_delete = reinterpret_cast<FnHoi4OpDelete>(host_base + s.rva_hoi4_op_delete);
    }

    if (cfg.tree48_clear_iterative && g_hoi4_op_delete &&
        s.rva_tree48_clear && s.near_tree48_clear >= 5) {
        const uintptr_t addr = host_base + s.rva_tree48_clear;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_Tree48_Clear",
                                          addr,
                                          s.near_tree48_clear,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourTree48Clear),
                                          &orig)) {
            g_orig_tree48_clear = reinterpret_cast<FnTree48Clear>(orig);
            ++g_wave6_hooked;
            any = true;
        }
    }

    if (cfg.supply_motor_simd && g_gamestate_slot && s.rva_supply_motor_ptr &&
        s.rva_supply_motor_fac && s.near_supply_motor_fac >= 5) {
        g_supply_motor_scale = reinterpret_cast<const int64_t*>(host_base + s.rva_supply_motor_ptr);
        const uintptr_t addr = host_base + s.rva_supply_motor_fac;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SupplyMotorFactor",
                                          addr,
                                          s.near_supply_motor_fac,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSupplyMotorFactor),
                                          &orig)) {
            g_orig_supply_motor_factor = reinterpret_cast<FnSupplyMotorFactor>(orig);
            ++g_wave6_hooked;
            any = true;
        }
    }

    if (cfg.sound_fade_leaf && s.rva_sound_set_flag && s.rva_sound_get_inner && s.rva_sound_destroy &&
        s.rva_sound_fade_upd && s.near_sound_fade_upd >= 5) {
        g_sound_set_flag  = reinterpret_cast<FnSoundSetFlag>(host_base + s.rva_sound_set_flag);
        g_sound_get_inner = reinterpret_cast<FnSoundGetTimeInn>(host_base + s.rva_sound_get_inner);
        g_sound_destroy   = reinterpret_cast<FnSoundDestroy>(host_base + s.rva_sound_destroy);
        const uintptr_t addr = host_base + s.rva_sound_fade_upd;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SoundFadeUpdate",
                                          addr,
                                          s.near_sound_fade_upd,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSoundFadeUpdate),
                                          &orig)) {
            g_orig_sound_fade_upd = reinterpret_cast<FnSoundFadeUpdate>(orig);
            ++g_wave6_hooked;
            any = true;
        }
    }

    if (cfg.unit_supply_shadow_scan && s.rva_mod_def_db_ptr && s.rva_dlc_mask_fn_ptr &&
        s.rva_unit_supply_scan && s.near_unit_supply_scan >= 5) {
        if (!g_mod_def_db_slot) {
            g_mod_def_db_slot  = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_mod_def_db_ptr);
            g_dlc_mask_fn_slot = reinterpret_cast<FnGetDlcMask const*>(host_base + s.rva_dlc_mask_fn_ptr);
            std::memset(g_mod_flags, 0, sizeof(g_mod_flags));
        }
        const uintptr_t addr = host_base + s.rva_unit_supply_scan;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_UnitNeedSupplyScan",
                                          addr,
                                          s.near_unit_supply_scan,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourUnitNeedSupplyScan),
                                          &orig)) {
            g_orig_unit_supply_scan = reinterpret_cast<FnUnitNeedSupplyScan>(orig);
            g_unit_supply_scan_hooked = true;
            ++g_wave6_hooked;
            any = true;
        }
    }

    if (cfg.varmap_clear_sso && g_hoi4_op_delete &&
        s.rva_varmap_clear && s.near_varmap_clear >= 5) {
        const uintptr_t addr = host_base + s.rva_varmap_clear;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_CVariableMap_Clear",
                                          addr,
                                          s.near_varmap_clear,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourVarMapClear),
                                          &orig)) {
            g_orig_varmap_clear = reinterpret_cast<FnVarMapClear>(orig);
            ++g_wave6_hooked;
            any = true;
        }
    }

    if (cfg.fixed_sqrt_tls_memo && s.rva_fixed_sqrt && s.near_fixed_sqrt >= 5) {
        const uintptr_t addr = host_base + s.rva_fixed_sqrt;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_FixedPoint_Sqrt",
                                          addr,
                                          s.near_fixed_sqrt,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourFixedSqrt),
                                          &orig)) {
            g_orig_fixed_sqrt = reinterpret_cast<FnFixedSqrt>(orig);
            ++g_wave7_hooked;
            any = true;
        }
    }

    if (cfg.supply_memo_fastpath && s.rva_supply_memo_lookup && s.near_supply_memo_lk >= 5) {
        const uintptr_t addr = host_base + s.rva_supply_memo_lookup;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SupplyMemoLookup",
                                          addr,
                                          s.near_supply_memo_lk,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSupplyMemoLookup),
                                          &orig)) {
            g_orig_supply_memo = reinterpret_cast<FnSupplyMemoLookup>(orig);
            ++g_wave7_hooked;
            any = true;
        }
    }

    if (cfg.arr4_resize_sse2 && s.rva_arr4_resize && s.near_arr4_resize >= 5) {
        const uintptr_t addr = host_base + s.rva_arr4_resize;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_Arr4_Resize",
                                          addr,
                                          s.near_arr4_resize,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourArr4Resize),
                                          &orig)) {
            g_orig_arr4_resize = reinterpret_cast<FnArr4Resize>(orig);
            ++g_wave7_hooked;
            any = true;
        }
    }

    if (cfg.missing_ref_copy_fix) {
        if (s.rva_missing_ref_lookup && s.near_missing_ref_lk >= 5) {
            const uintptr_t addr = host_base + s.rva_missing_ref_lookup;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_MissingRefLookup",
                                              addr,
                                              s.near_missing_ref_lk,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourMissingRefLookup),
                                              &orig)) {
                g_orig_missing_ref_lookup = reinterpret_cast<FnMissingRefLookup>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.off_gs_countries &&
            s.rva_resource_calc && s.near_resource_calc >= 5) {
            const uintptr_t addr = host_base + s.rva_resource_calc;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_ResourceCalc",
                                              addr,
                                              s.near_resource_calc,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourResourceCalc),
                                              &orig)) {
                g_orig_resource_calc = reinterpret_cast<FnResourceCalc>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
    }

    if (cfg.heap8_sift_and_tag_eq) {
        if (s.rva_heap8_sift_down && s.near_heap8_sift_down >= 5) {
            const uintptr_t addr = host_base + s.rva_heap8_sift_down;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_Heap8_SiftDown",
                                              addr,
                                              s.near_heap8_sift_down,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourHeap8SiftDown),
                                              &orig)) {
                g_orig_heap8_sift = reinterpret_cast<FnHeap8SiftDown>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.rva_state_ctrl_match && s.near_state_ctrl_match >= 5) {
            const uintptr_t addr = host_base + s.rva_state_ctrl_match;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_StateCtrlMatch",
                                              addr,
                                              s.near_state_ctrl_match,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourStateCtrlMatch),
                                              &orig)) {
                g_orig_state_ctrl_match = reinterpret_cast<FnStateCtrlMatch>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.rva_tag_is_same && s.near_tag_is_same >= 5) {
            const uintptr_t addr = host_base + s.rva_tag_is_same;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_Tag_IsSameCountry",
                                              addr,
                                              s.near_tag_is_same,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourTagIsSame),
                                              &orig)) {
                g_orig_tag_is_same = reinterpret_cast<FnTagIsSame>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
    }

    if (cfg.supply_dijkstra_engine &&
        s.rva_dijk_sea_dist_ptr && s.rva_dijk_hub_cost_a && s.rva_dijk_hub_cost_b &&
        s.rva_dijk_naval_mul && s.rva_dijk_naval_add && s.rva_dijk_naval_min &&
        s.rva_dijk_calc_hub_cost && s.rva_rh12_try_emplace &&
        s.rva_rh24_try_emplace && s.rva_arr4_push_back) {
        g_dijk_sea_dist_ptr  = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_dijk_sea_dist_ptr);
        g_dijk_hub_cost_a    = reinterpret_cast<const int64_t*>(host_base + s.rva_dijk_hub_cost_a);
        g_dijk_hub_cost_b    = reinterpret_cast<const int64_t*>(host_base + s.rva_dijk_hub_cost_b);
        g_dijk_naval_mul     = reinterpret_cast<const int64_t*>(host_base + s.rva_dijk_naval_mul);
        g_dijk_naval_add     = reinterpret_cast<const int64_t*>(host_base + s.rva_dijk_naval_add);
        g_dijk_naval_min     = reinterpret_cast<const int64_t*>(host_base + s.rva_dijk_naval_min);
        g_dijk_calc_hub_cost = reinterpret_cast<FnDijkCalcHubCost>(host_base + s.rva_dijk_calc_hub_cost);
        g_dijk_rh12_emplace  = reinterpret_cast<FnRH12TryEmplace>(host_base + s.rva_rh12_try_emplace);
        g_dijk_rh24_fn       = g_orig_rh24_try_emplace
            ? &DetourRH24TryEmplace
            : reinterpret_cast<FnRH24TryEmplace>(host_base + s.rva_rh24_try_emplace);
        g_dijk_arr4_push_fn  = g_orig_arr4_push_back
            ? &DetourArr4PushBack
            : reinterpret_cast<FnArr4PushBack>(host_base + s.rva_arr4_push_back);

        if (s.rva_supply_dijkstra1 && s.near_supply_dijkstra1 >= 5) {
            const uintptr_t addr = host_base + s.rva_supply_dijkstra1;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyDijkstra1",
                                              addr,
                                              s.near_supply_dijkstra1,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSupplyDijkstra1),
                                              &orig)) {
                g_orig_dijkstra1 = reinterpret_cast<FnSupplyDijkstra>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
        if (s.rva_supply_dijkstra2 && s.near_supply_dijkstra2 >= 5) {
            const uintptr_t addr = host_base + s.rva_supply_dijkstra2;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyDijkstra2",
                                              addr,
                                              s.near_supply_dijkstra2,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSupplyDijkstra2),
                                              &orig)) {
                g_orig_dijkstra2 = reinterpret_cast<FnSupplyDijkstra>(orig);
                ++g_wave7_hooked;
                any = true;
            }
        }
    }

    if (cfg.naval_astar_engine && g_gamestate_slot &&
        s.rva_dijk_sea_dist_ptr && s.rva_naval_reconstruct && s.rva_naval_canal_ok && s.rva_naval_has_port) {
        if (!g_dijk_sea_dist_ptr) {
            g_dijk_sea_dist_ptr = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_dijk_sea_dist_ptr);
        }
        g_naval_reconstruct = reinterpret_cast<FnNavalReconPath>(host_base + s.rva_naval_reconstruct);
        g_naval_canal_ok    = reinterpret_cast<FnNavalCanalOk>(host_base + s.rva_naval_canal_ok);
        g_naval_has_port    = reinterpret_cast<FnNavalHasPort>(host_base + s.rva_naval_has_port);

        if (s.rva_naval_astar && s.near_naval_astar >= 5) {
            const uintptr_t addr = host_base + s.rva_naval_astar;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_FindNavalPath",
                                              addr,
                                              s.near_naval_astar,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourFindNavalPath),
                                              &orig)) {
                g_orig_naval_astar = reinterpret_cast<FnFindNavalPath>(orig);
                ++g_wave9_hooked;
                any = true;
            }
        }
        if (s.rva_naval_can_traverse && s.near_naval_can_trav >= 5) {
            const uintptr_t addr = host_base + s.rva_naval_can_traverse;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_CanNavalPathTraverse",
                                              addr,
                                              s.near_naval_can_trav,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourCanNavalPathTraverse),
                                              &orig)) {
                g_orig_naval_can_trav = reinterpret_cast<FnCanNavalTrav>(orig);
                ++g_wave9_hooked;
                any = true;
            }
        }
    }

    if (cfg.main_spike_leaves && g_gamestate_slot && s.off_gs_countries) {
        if (s.rva_state_res_output && s.near_state_res_output >= 5 &&
            s.rva_game_static_ptr && s.rva_modifier_get_value) {
            g_game_static_slot = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_game_static_ptr);
            g_sres_mod_get_fn  = g_mod_hooked
                ? &DetourModifierGetValue
                : reinterpret_cast<FnModGetVal>(host_base + s.rva_modifier_get_value);
            const uintptr_t addr = host_base + s.rva_state_res_output;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_StateResOutput",
                                              addr,
                                              s.near_state_res_output,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourStateResOutput),
                                              &orig)) {
                g_orig_state_res_output = reinterpret_cast<FnStateResOutput>(orig);
                ++g_wave9_hooked;
                any = true;
            }
        }
        if (s.rva_has_active_res && s.near_has_active_res >= 5) {
            const uintptr_t addr = host_base + s.rva_has_active_res;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_HasActiveResItem",
                                              addr,
                                              s.near_has_active_res,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourHasActiveResItem),
                                              &orig)) {
                g_orig_has_active_res = reinterpret_cast<FnHasActiveResItem>(orig);
                ++g_wave9_hooked;
                any = true;
            }
        }
    }

    if (cfg.state_astar_engine && g_gamestate_slot && s.rva_dijk_sea_dist_ptr &&
        s.rva_find_state_path && s.near_find_state_path >= 5 && s.rva_state_path_recon) {
        if (!g_dijk_sea_dist_ptr) {
            g_dijk_sea_dist_ptr = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_dijk_sea_dist_ptr);
        }
        g_state_path_recon = reinterpret_cast<FnStatePathRecon>(host_base + s.rva_state_path_recon);
        const uintptr_t addr = host_base + s.rva_find_state_path;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_FindStatePath",
                                          addr,
                                          s.near_find_state_path,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourFindStatePath),
                                          &orig)) {
            g_orig_find_state_path = reinterpret_cast<FnFindStatePath>(orig);
            ++g_wave10_hooked;
            any = true;
        }
    }

    if (cfg.overlord_stack_accel && g_gamestate_slot && s.off_gs_countries) {
        if (s.rva_find_war_overlord && s.near_find_war_overlord >= 5) {
            const uintptr_t addr = host_base + s.rva_find_war_overlord;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_FindWarOverlord",
                                              addr,
                                              s.near_find_war_overlord,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourFindWarOverlord),
                                              &orig)) {
                g_orig_find_war_overlord = reinterpret_cast<FnFindOverlord>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
        if (s.rva_find_ally_overlord && s.near_find_ally_overlord >= 5 && s.rva_is_allied_slow) {
            g_is_allied_slow = reinterpret_cast<FnIsAlliedSlow>(host_base + s.rva_is_allied_slow);
            const uintptr_t addr = host_base + s.rva_find_ally_overlord;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_FindAllyOverlord",
                                              addr,
                                              s.near_find_ally_overlord,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourFindAllyOverlord),
                                              &orig)) {
                g_orig_find_ally_overlord = reinterpret_cast<FnFindOverlord>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
    }

    if (cfg.supply_motor_bsearch) {
        if (s.rva_bsearch40 && s.near_bsearch40 >= 5) {
            const uintptr_t addr = host_base + s.rva_bsearch40;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_BSearch40",
                                              addr,
                                              s.near_bsearch40,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourBSearch40),
                                              &orig)) {
                g_orig_bsearch40 = reinterpret_cast<FnBSearch40>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.off_gs_countries && s.rva_supply_motor_ptr &&
            s.rva_supply_motor_req && s.near_supply_motor_req >= 5) {
            if (!g_supply_motor_scale) {
                g_supply_motor_scale = reinterpret_cast<const int64_t*>(host_base + s.rva_supply_motor_ptr);
            }
            if (!g_orig_supply_motor_factor && s.rva_supply_motor_fac) {
                g_orig_supply_motor_factor = reinterpret_cast<FnSupplyMotorFactor>(host_base + s.rva_supply_motor_fac);
            }
            const uintptr_t addr = host_base + s.rva_supply_motor_req;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyMotorReq",
                                              addr,
                                              s.near_supply_motor_req,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSupplyMotorReq),
                                              &orig)) {
                g_orig_supply_motor_req = reinterpret_cast<FnSupplyMotorReq>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
    }

    if (cfg.airbase_fused_update && g_gamestate_slot &&
        s.rva_airbase_update && s.near_airbase_update >= 5 &&
        s.rva_air_wing_check1 && s.rva_air_wing_check2 && s.rva_air_wing_check3 &&
        s.rva_air_wing_stat && s.rva_air_table_ptr && s.rva_air_mult_ptr) {
        g_air_wing_check1 = reinterpret_cast<FnAirWingCheck>(host_base + s.rva_air_wing_check1);
        g_air_wing_check2 = reinterpret_cast<FnAirWingCheck>(host_base + s.rva_air_wing_check2);
        g_air_wing_check3 = reinterpret_cast<FnAirWingCheck>(host_base + s.rva_air_wing_check3);
        g_air_wing_stat   = reinterpret_cast<FnAirWingStat>(host_base + s.rva_air_wing_stat);
        g_air_table_slot  = reinterpret_cast<const int64_t* const*>(host_base + s.rva_air_table_ptr);
        g_air_mult_ptr    = reinterpret_cast<const int64_t*>(host_base + s.rva_air_mult_ptr);
        bool air_off_ok = false;
        uint8_t ab_code[0x1C0]{};
        if (eng::patch::SafeReadBytes(host_base + s.rva_airbase_update, ab_code, sizeof(ab_code))) {
            for (size_t k = 16u; k + 7u <= sizeof(ab_code); ++k) {
                if (ab_code[k] == 0x48u && ab_code[k + 1] == 0x01u && ab_code[k + 2] == 0x87u &&
                    ab_code[k + 3] == 0xE8u && ab_code[k + 4] == 0x00u && ab_code[k + 5] == 0x00u && ab_code[k + 6] == 0x00u) {
                    for (size_t b = 5u; b <= 18u && k >= b; ++b) {
                        if (ab_code[k - b] == 0xE8u) {
                            int32_t rel = 0;
                            std::memcpy(&rel, ab_code + (k - b) + 1u, 4u);
                            const uintptr_t hlp = host_base + s.rva_airbase_update + (k - b) + 5u + rel;
                            uint8_t h_code[0xE0]{};
                            if (eng::patch::SafeReadBytes(hlp, h_code, sizeof(h_code))) {
                                for (size_t j = 0u; j + 8u <= sizeof(h_code); ++j) {
                                    if (h_code[j] == 0x48u && h_code[j + 1] == 0x0Fu &&
                                        h_code[j + 2] == 0xAFu && h_code[j + 3] == 0x83u) {
                                        uint32_t disp = 0u;
                                        std::memcpy(&disp, h_code + j + 4u, 4u);
                                        if (disp >= 0x400u && disp <= 0x800u) {
                                            g_off_airwing_supply = disp;
                                            air_off_ok = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                    }
                    break;
                }
            }
        }
        const uintptr_t addr = host_base + s.rva_airbase_update;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (air_off_ok && eng::patch::InstallInlineAuto("HOI4_AirBaseUpdate",
                                          addr,
                                          s.near_airbase_update,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourAirBaseUpdate),
                                          &orig)) {
            g_orig_airbase_update = reinterpret_cast<FnAirBaseUpdate>(orig);
            ++g_wave10_hooked;
            any = true;
        }
    }

    if (cfg.state_trade_hash_sync && g_gamestate_slot && s.off_gs_countries &&
        s.rva_state_trade_sync && s.near_state_trade_sync >= 5 &&
        s.rva_hoi4_op_new && s.rva_trade_item_ctor && s.rva_trade_entry_dtor && s.rva_trade_arr_erase) {
        g_hoi4_op_new      = reinterpret_cast<FnHoi4OpNew>(host_base + s.rva_hoi4_op_new);
        g_trade_item_ctor  = reinterpret_cast<FnTradeItemCtor>(host_base + s.rva_trade_item_ctor);
        g_trade_entry_dtor = reinterpret_cast<FnTradeEntryDtor>(host_base + s.rva_trade_entry_dtor);
        g_trade_arr_erase  = reinterpret_cast<FnTradeArrErase>(host_base + s.rva_trade_arr_erase);
        const uintptr_t addr = host_base + s.rva_state_trade_sync;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_StateTradeSync",
                                          addr,
                                          s.near_state_trade_sync,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourStateTradeSync),
                                          &orig)) {
            g_orig_state_trade_sync = reinterpret_cast<FnStateTradeSync>(orig);
            ++g_wave10_hooked;
            any = true;
        }
    }

    if (cfg.sort16_fill16_simd) {
        if (s.rva_sort_item16 && s.near_sort_item16 >= 5) {
            const uintptr_t addr = host_base + s.rva_sort_item16;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SortItem16",
                                              addr,
                                              s.near_sort_item16,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSortItem16),
                                              &orig)) {
                g_orig_sort_item16 = reinterpret_cast<FnSortItem16>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
        if (s.rva_fill_u16 && s.near_fill_u16 >= 5) {
            const uintptr_t addr = host_base + s.rva_fill_u16;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_FillU16",
                                              addr,
                                              s.near_fill_u16,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourFillU16),
                                              &orig)) {
                g_orig_fill_u16 = reinterpret_cast<FnFillU16>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
        if (s.rva_ringbuf_accum64 && s.near_ringbuf_accum64 >= 5) {
            const uintptr_t addr = host_base + s.rva_ringbuf_accum64;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_RingBufAccum64",
                                              addr,
                                              s.near_ringbuf_accum64,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourRingBufAccum64),
                                              &orig)) {
                g_orig_ringbuf_accum64 = reinterpret_cast<FnRingBufAccum64>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
        if (s.rva_gauss_mul_leaf && s.near_gauss_mul_leaf >= 5 &&
            s.rva_gauss_a_ptr && s.rva_gauss_b_ptr && s.rva_gauss_c_ptr) {
            if (!g_gauss_a_ptr) g_gauss_a_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_gauss_a_ptr);
            if (!g_gauss_b_ptr) g_gauss_b_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_gauss_b_ptr);
            if (!g_gauss_c_ptr) g_gauss_c_ptr = reinterpret_cast<const int64_t*>(host_base + s.rva_gauss_c_ptr);
            const uintptr_t addr = host_base + s.rva_gauss_mul_leaf;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_GaussMulLeaf",
                                              addr,
                                              s.near_gauss_mul_leaf,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourGaussMulLeaf),
                                              &orig)) {
                g_orig_gauss_mul_leaf = reinterpret_cast<FnGaussMulLeaf>(orig);
                ++g_wave10_hooked;
                any = true;
            }
        }
    }

    if (cfg.wave11_final_sweep) {
        if (s.rva_airbase_count_sum && s.near_airbase_count_sum >= 5) {
            const uintptr_t addr = host_base + s.rva_airbase_count_sum;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_AirBaseCountSum",
                                              addr,
                                              s.near_airbase_count_sum,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourAirBaseCountSum),
                                              &orig)) {
                g_orig_airbase_count_sum = reinterpret_cast<FnAirBaseCountSum>(orig);
                ++g_wave11_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.rva_modifier_get_value &&
            s.rva_state_get_mod_val && s.near_state_get_mod_val >= 5) {
            if (!g_sres_mod_get_fn) {
                g_sres_mod_get_fn = g_mod_hooked
                    ? &DetourModifierGetValue
                    : reinterpret_cast<FnModGetVal>(host_base + s.rva_modifier_get_value);
            }
            const uintptr_t addr = host_base + s.rva_state_get_mod_val;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_StateGetModVal",
                                              addr,
                                              s.near_state_get_mod_val,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourStateGetModVal),
                                              &orig)) {
                g_orig_state_get_mod_val = reinterpret_cast<FnStateGetModVal>(orig);
                ++g_wave11_hooked;
                any = true;
            }
        }
        if (s.rva_state_get_res_base && s.near_state_get_res_base >= 5) {
            const uintptr_t addr = host_base + s.rva_state_get_res_base;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_StateGetResBase",
                                              addr,
                                              s.near_state_get_res_base,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourStateGetResBase),
                                              &orig)) {
                g_orig_state_get_res_base = reinterpret_cast<FnStateGetResBase>(orig);
                ++g_wave11_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.rva_sparse_clear_arr && s.rva_arr4_resize &&
            s.rva_reset_sparse_data && s.near_reset_sparse_data >= 5) {
            g_sparse_clear_arr = reinterpret_cast<FnClearArrSimple>(host_base + s.rva_sparse_clear_arr);
            if (!g_orig_arr4_resize) {
                g_orig_arr4_resize = reinterpret_cast<FnArr4Resize>(host_base + s.rva_arr4_resize);
            }
            const uintptr_t addr = host_base + s.rva_reset_sparse_data;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_ResetSparseData",
                                              addr,
                                              s.near_reset_sparse_data,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourResetSparseData),
                                              &orig)) {
                g_orig_reset_sparse_data = reinterpret_cast<FnResetSparseData>(orig);
                ++g_wave11_hooked;
                any = true;
            }
            if (s.rva_reset_supply_work && s.near_reset_supply_work >= 5 &&
                s.rva_supply_clear_b8 && s.rva_supply_clear_2a8) {
                g_supply_clear_b8  = reinterpret_cast<FnClearArrSimple>(host_base + s.rva_supply_clear_b8);
                g_supply_clear_2a8 = reinterpret_cast<FnClearArrRange>(host_base + s.rva_supply_clear_2a8);
                const uintptr_t addr2 = host_base + s.rva_reset_supply_work;
                const size_t abs2 = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr2), 24, 14);
                void* orig2 = nullptr;
                if (eng::patch::InstallInlineAuto("HOI4_ResetSupplyWork",
                                                  addr2,
                                                  s.near_reset_supply_work,
                                                  abs2 ? abs2 : 14,
                                                  reinterpret_cast<void*>(&DetourResetSupplyWork),
                                                  &orig2)) {
                    g_orig_reset_supply_work = reinterpret_cast<FnResetSupplyWork>(orig2);
                    ++g_wave11_hooked;
                    any = true;
                }
            }
        }
    }

    if (cfg.hash_and_mp_accel) {
        g_mp_activity_cb = cfg.mp_activity_cb;
        if (s.rva_murmurhash3_stream && s.near_murmurhash3_stream >= 5) {
            const uintptr_t addr = host_base + s.rva_murmurhash3_stream;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_MurmurHash3_Stream",
                                              addr,
                                              s.near_murmurhash3_stream,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourMurmurHash3Stream),
                                              &orig)) {
                g_orig_murmurhash3 = reinterpret_cast<FnMurmurHash3Stream>(orig);
                ++g_wave12_hooked;
                any = true;
            }
        }
        if (s.rva_md5_transform && s.near_md5_transform >= 5) {
            const uintptr_t addr = host_base + s.rva_md5_transform;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_MD5_Transform",
                                              addr,
                                              s.near_md5_transform,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourMd5Transform),
                                              &orig)) {
                g_orig_md5_xform = reinterpret_cast<FnMd5Transform>(orig);
                ++g_wave12_hooked;
                any = true;
            }
        }
        if (g_mp_activity_cb && s.rva_mp_send_chunk && s.near_mp_send_chunk >= 5) {
            const uintptr_t addr = host_base + s.rva_mp_send_chunk;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_MP_SendChunk",
                                              addr,
                                              s.near_mp_send_chunk,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourMpSendChunk),
                                              &orig)) {
                g_orig_mp_send = reinterpret_cast<FnMpSendChunk>(orig);
                ++g_wave12_hooked;
                any = true;
            }
        }
        if (g_mp_activity_cb && s.rva_mp_recv_chunk && s.near_mp_recv_chunk >= 5) {
            const uintptr_t addr = host_base + s.rva_mp_recv_chunk;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_MP_RecvChunk",
                                              addr,
                                              s.near_mp_recv_chunk,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourMpRecvChunk),
                                              &orig)) {
                g_orig_mp_recv = reinterpret_cast<FnMpRecvChunk>(orig);
                ++g_wave12_hooked;
                any = true;
            }
        }
    }

    if (cfg.formula_micro_jit &&
        s.rva_sv_formula_eval && s.near_sv_formula_eval >= 5 &&
        s.rva_sv_guard_ctor && s.rva_sv_guard_dtor && s.rva_script_val_eval) {
        g_jit_guard_ctor = host_base + s.rva_sv_guard_ctor;
        g_jit_guard_dtor = host_base + s.rva_sv_guard_dtor;
        g_jit_eval_sv_fn = g_script_val_hooked
            ? reinterpret_cast<uintptr_t>(&DetourScriptValEval)
            : (host_base + s.rva_script_val_eval);
        g_jit_host_lo    = host_base;
        g_jit_host_hi    = host_base + s.pe_size_of_image;

        const uintptr_t addr = host_base + s.rva_sv_formula_eval;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SvFormula_MicroJIT",
                                          addr,
                                          s.near_sv_formula_eval,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSvFormulaEval),
                                          &orig)) {
            g_orig_sv_formula_eval = reinterpret_cast<FnScriptValFormulaEval>(orig);
            g_formula_jit_hooked = true;
            any = true;
        }
    }

    if (cfg.bool_trigger_micro_jit) {
        g_jit_host_lo = host_base;
        g_jit_host_hi = host_base + s.pe_size_of_image;
        if (s.rva_and_trig_eval && s.near_and_trig_eval >= 5) {
            const uintptr_t addr = host_base + s.rva_and_trig_eval;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_AndTrigger_MicroJIT", addr, s.near_and_trig_eval,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourBoolTriggerEval<ckit::jit::TrigBoolMode::And>),
                                              &orig)) {
                g_orig_and_trig_eval = reinterpret_cast<FnBoolTrigEval>(orig);
                ++g_bool_trig_hooked;
                any = true;
            }
        }
        if (s.rva_nor_trig_eval && s.near_nor_trig_eval >= 5) {
            const uintptr_t addr = host_base + s.rva_nor_trig_eval;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_NorTrigger_MicroJIT", addr, s.near_nor_trig_eval,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourBoolTriggerEval<ckit::jit::TrigBoolMode::Nor>),
                                              &orig)) {
                g_orig_nor_trig_eval = reinterpret_cast<FnBoolTrigEval>(orig);
                ++g_bool_trig_hooked;
                any = true;
            }
        }
        if (s.rva_or_trig_eval && s.near_or_trig_eval >= 5) {
            const uintptr_t addr = host_base + s.rva_or_trig_eval;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_OrTrigger_MicroJIT", addr, s.near_or_trig_eval,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourBoolTriggerEval<ckit::jit::TrigBoolMode::Or>),
                                              &orig)) {
                g_orig_or_trig_eval = reinterpret_cast<FnBoolTrigEval>(orig);
                ++g_bool_trig_hooked;
                any = true;
            }
        }
        {
            uint32_t meta_inst = 0u, meta_fail = 0u;
            hoi4_accel::InstallMetaEvalGuardHooks(host_base, s, meta_inst, meta_fail);
        }
    }

    if (cfg.parallel_render_sort && s.rva_sort_render16 && s.near_sort_render16 >= 5) {
        const uintptr_t addr = host_base + s.rva_sort_render16;
        const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
        void* orig = nullptr;
        if (eng::patch::InstallInlineAuto("HOI4_SortRenderKeys16_ParRadix", addr, s.near_sort_render16,
                                          abs_len ? abs_len : 14,
                                          reinterpret_cast<void*>(&DetourSortRenderKeys16), &orig)) {
            g_orig_sort_render16 = reinterpret_cast<FnSortRender16>(orig);
            g_par_render_sort_hooked = true;
            any = true;
        }
    }

    if (cfg.wave14_deep_sweep) {
        if (s.rva_get_token_str && s.near_get_token_str >= 5 &&
            s.rva_grow_str_table && s.near_grow_str_table >= 5 &&
            s.rva_tok_init_flag && s.rva_tok_max_idx && s.rva_tok_empty_str &&
            s.rva_tok_rwlock && s.rva_tok_str_table) {
            g_tok_init_flag = reinterpret_cast<const uint8_t*>(host_base + s.rva_tok_init_flag);
            g_tok_max_idx   = reinterpret_cast<const int32_t*>(host_base + s.rva_tok_max_idx);
            g_tok_empty_str = reinterpret_cast<const void*>(host_base + s.rva_tok_empty_str);
            g_tok_rwlock    = reinterpret_cast<const int32_t*>(host_base + s.rva_tok_rwlock);
            g_tok_str_table = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_tok_str_table);

            const uintptr_t addr_g = host_base + s.rva_grow_str_table;
            const size_t abs_g = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr_g), 24, 14);
            void* orig_g = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_GrowStrTable_SeqLock", addr_g, s.near_grow_str_table,
                                              abs_g ? abs_g : 14,
                                              reinterpret_cast<void*>(&DetourGrowStrTable), &orig_g)) {
                g_orig_grow_str_table = reinterpret_cast<FnGrowStrTable>(orig_g);
                ++g_wave14_hooked;
                any = true;

                const uintptr_t addr_r = host_base + s.rva_get_token_str;
                const size_t abs_r = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr_r), 24, 14);
                void* orig_r = nullptr;
                if (eng::patch::InstallInlineAuto("HOI4_GetTokenString_SeqLock", addr_r, s.near_get_token_str,
                                                  abs_r ? abs_r : 14,
                                                  reinterpret_cast<void*>(&DetourGetTokenString), &orig_r)) {
                    g_orig_get_token_str = reinterpret_cast<FnGetTokenStr>(orig_r);
                    ++g_wave14_hooked;
                }
            }
        }
        if (s.rva_flip_dir && s.near_flip_dir >= 5) {
            const uintptr_t addr = host_base + s.rva_flip_dir;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_FlipDir_Leaf", addr, s.near_flip_dir,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourFlipDir), &orig)) {
                g_orig_flip_dir = reinterpret_cast<FnFlipDir>(orig);
                ++g_wave14_hooked;
                any = true;
            }
        }
        if (s.rva_sup_par_reset && s.near_sup_par_reset >= 5) {
            const uintptr_t addr = host_base + s.rva_sup_par_reset;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyParReset", addr, s.near_sup_par_reset,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSupplyParallelReset), &orig)) {
                g_orig_sup_par_reset = reinterpret_cast<FnSupParTask>(orig);
                ++g_wave14_hooked;
                any = true;
            }
        }
        if (s.rva_sup_par_merge && s.near_sup_par_merge >= 5 &&
            s.rva_sup_arr_ins1 && s.rva_sup_arr_ins2) {
            g_sup_arr_ins1 = reinterpret_cast<FnSupArrInsRange>(host_base + s.rva_sup_arr_ins1);
            g_sup_arr_ins2 = reinterpret_cast<FnSupArrInsRange>(host_base + s.rva_sup_arr_ins2);
            const uintptr_t addr = host_base + s.rva_sup_par_merge;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyParMerge", addr, s.near_sup_par_merge,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSupplyParallelMerge), &orig)) {
                g_orig_sup_par_merge = reinterpret_cast<FnSupParTask>(orig);
                ++g_wave14_hooked;
                any = true;
            }
        }
        if (g_gamestate_slot && s.off_gs_countries &&
            s.rva_has_block_order && s.near_has_block_order >= 5) {
            const uintptr_t addr = host_base + s.rva_has_block_order;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_HasBlockingUnitOrder", addr, s.near_has_block_order,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourHasBlockingUnitOrder), &orig)) {
                g_orig_has_block_ord = reinterpret_cast<FnHasBlockOrder>(orig);
                ++g_wave14_hooked;
                any = true;
            }
        }
        for (uint32_t i = 0u; i < s.find_hash_str_count && i < hoi4_sigs::kMaxFindHashStrSites; ++i) {
            if (!s.rva_find_hash_str[i] || s.near_find_hash_str[i] < 5) continue;
            const uintptr_t addr = host_base + s.rva_find_hash_str[i];
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            char nm[48];
            _snprintf_s(nm, sizeof(nm), _TRUNCATE, "HOI4_FindByHashedStr_%u", i);
            if (eng::patch::InstallInlineAuto(nm, addr, s.near_find_hash_str[i],
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourFindByHashedString), &orig)) {
                ++g_wave14_hooked;
                any = true;
            }
        }
    }

    if (cfg.peace_and_area_accel) {
        bool rebuild_hooked = false;
        if (s.rva_enemies_rebuild_dty && s.near_enemies_rebuild_dty >= 5) {
            const uintptr_t addr = host_base + s.rva_enemies_rebuild_dty;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_EnemiesRebuildDirty", addr, s.near_enemies_rebuild_dty,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourEnemiesRebuildDirty), &orig)) {
                g_orig_enemies_rebuild_dty = reinterpret_cast<FnEnemiesRebuildDirty>(orig);
                rebuild_hooked = true;
                ++g_wave15_hooked;
                any = true;
            }
        }
        if (rebuild_hooked) {
            auto hook_w15 = [&](const char* nm, uint32_t rva, uint8_t nlen, void* detour, void** orig_out) {
                if (!rva || nlen < 5) return;
                const uintptr_t addr = host_base + rva;
                const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
                void* orig = nullptr;
                if (eng::patch::InstallInlineAuto(nm, addr, nlen, abs_len ? abs_len : 14, detour, &orig)) {
                    *orig_out = orig;
                    ++g_wave15_hooked;
                    any = true;
                }
            };
            hook_w15("HOI4_PeaceApplyTreaty", s.rva_peace_apply_treaty, s.near_peace_apply_treaty,
                     reinterpret_cast<void*>(&DetourPeaceApplyTreaty),
                     reinterpret_cast<void**>(&g_orig_peace_apply_treaty));
            hook_w15("HOI4_PeaceOnActions", s.rva_peace_on_actions, s.near_peace_on_actions,
                     reinterpret_cast<void*>(&DetourPeaceOnActions),
                     reinterpret_cast<void**>(&g_orig_peace_on_actions));
            hook_w15("HOI4_PeaceReturnOcc", s.rva_peace_return_occ, s.near_peace_return_occ,
                     reinterpret_cast<void*>(&DetourPeaceReturnOcc),
                     reinterpret_cast<void**>(&g_orig_peace_return_occ));
            hook_w15("HOI4_StateReturnOcc", s.rva_state_return_occ, s.near_state_return_occ,
                     reinterpret_cast<void*>(&DetourStateReturnOcc),
                     reinterpret_cast<void**>(&g_orig_state_return_occ));
            hook_w15("HOI4_StateSetCtrl", s.rva_state_set_ctrl, s.near_state_set_ctrl,
                     reinterpret_cast<void*>(&DetourStateSetCtrl),
                     reinterpret_cast<void**>(&g_orig_state_set_ctrl));
        }

        if (s.rva_enemies_reg_provs && s.near_enemies_reg_provs >= 5 && s.rva_arr8_push_back) {
            g_arr8_push_back = reinterpret_cast<FnArr8PushBack>(host_base + s.rva_arr8_push_back);
            const uintptr_t addr = host_base + s.rva_enemies_reg_provs;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_EnemiesRegProvs", addr, s.near_enemies_reg_provs,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourEnemiesRegisterProvinces), &orig)) {
                g_orig_enemies_reg_provs = reinterpret_cast<FnEnemiesRegProvs>(orig);
                ++g_wave15_hooked;
                any = true;
            }
        }

        if (g_score_day_ptr && g_score_mul_ptr && g_gauss_a_ptr && g_gauss_b_ptr && g_gauss_c_ptr &&
            s.rva_sup_par_score_accum && s.near_sup_par_score_accum >= 5) {
            const uintptr_t addr = host_base + s.rva_sup_par_score_accum;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto("HOI4_SupplyParScoreAccum", addr, s.near_sup_par_score_accum,
                                              abs_len ? abs_len : 14,
                                              reinterpret_cast<void*>(&DetourSupplyParallelScoreAccum), &orig)) {
                g_orig_sup_par_score_accum = reinterpret_cast<FnSupParTask>(orig);
                ++g_wave15_hooked;
                any = true;
            }
        }
    }

    if (cfg.wave16_17_spikes_workers) {
        auto hook_w16 = [&](const char* nm, uint32_t rva, uint8_t nlen, void* detour, void** orig_out) -> bool {
            if (!rva || nlen < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(nm, addr, nlen, abs_len ? abs_len : 14, detour, &orig)) {
                if (orig_out) *orig_out = orig;
                ++g_wave16_17_hooked;
                any = true;
                return true;
            }
            return false;
        };

        if (s.rva_state_get_res_amt && s.mod_local_res_factor_id && g_sres_mod_get_fn) {
            g_mod_local_res_factor_id = s.mod_local_res_factor_id;
            hook_w16("HOI4_StateGetResAmt", s.rva_state_get_res_amt, s.near_state_get_res_amt,
                     reinterpret_cast<void*>(&DetourStateGetResourceAmount),
                     reinterpret_cast<void**>(&g_orig_state_get_res_amt));
        }
        if (g_gamestate_slot && g_game_static_slot && g_sres_mod_get_fn &&
            s.off_gs_tag_to_idx && s.off_gs_countries &&
            s.rva_state_res_export && s.rva_state_extra_res_fn) {
            g_state_extra_res_fn = reinterpret_cast<FnStateExtraRes>(host_base + s.rva_state_extra_res_fn);
            hook_w16("HOI4_StateResExport", s.rva_state_res_export, s.near_state_res_export,
                     reinterpret_cast<void*>(&DetourStateResourceExportCalc),
                     reinterpret_cast<void**>(&g_orig_state_res_export));
        }
        hook_w16("HOI4_MapGetDistance", s.rva_map_get_dist, s.near_map_get_dist,
                 reinterpret_cast<void*>(&DetourMapGetDistance),
                 reinterpret_cast<void**>(&g_orig_map_get_dist));
        hook_w16("HOI4_FixedSqrtWrap", s.rva_fixed_sqrt_wrap, s.near_fixed_sqrt_wrap,
                 reinterpret_cast<void*>(&DetourFixedSqrtWrapper),
                 reinterpret_cast<void**>(&g_orig_fixed_sqrt_wrap));
        hook_w16("HOI4_SupplyScoreEmplace16", s.rva_sup_score_emplace16, s.near_sup_score_emplace16,
                 reinterpret_cast<void*>(&DetourSupplyScoreEmplace16),
                 reinterpret_cast<void**>(&g_orig_sup_score_emplace16));
        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries) {
            if (s.rva_can_pass_state_own) {
                g_rva_can_pass_state_own_addr = reinterpret_cast<FnStateEdgePred>(host_base + s.rva_can_pass_state_own);
            }
            hook_w16("HOI4_CanPassStateOwner", s.rva_can_pass_state_own, s.near_can_pass_state_own,
                     reinterpret_cast<void*>(&DetourCanPassStateOwner),
                     reinterpret_cast<void**>(&g_orig_can_pass_state_own));
        }
        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries &&
            s.rva_adj_get_edge && s.rva_adj_can_pass_a && s.rva_adj_get_strat_navy &&
            s.rva_adj_check_sea_1 && s.rva_adj_check_sea_2 && s.rva_adj_check_rule && s.rva_adj_can_pass_b) {
            g_adj_get_edge       = reinterpret_cast<FnAdjGetEdge>(host_base + s.rva_adj_get_edge);
            g_adj_can_pass_a     = reinterpret_cast<FnAdjCanPassA>(host_base + s.rva_adj_can_pass_a);
            g_adj_get_strat_navy = reinterpret_cast<FnAdjGetStratNavy>(host_base + s.rva_adj_get_strat_navy);
            g_adj_check_sea_1    = reinterpret_cast<FnAdjCheckSea1>(host_base + s.rva_adj_check_sea_1);
            g_adj_check_sea_2    = reinterpret_cast<FnAdjCheckSea2>(host_base + s.rva_adj_check_sea_2);
            g_adj_check_rule     = reinterpret_cast<FnAdjCheckRule>(host_base + s.rva_adj_check_rule);
            g_adj_can_pass_b     = reinterpret_cast<FnAdjCanPassB>(host_base + s.rva_adj_can_pass_b);
            uint32_t dec_nv = 0u, dec_sz = 0u;
            {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(host_base + s.rva_can_naval_sup_adj);
                for (size_t k = 0; k + 14 < 0x1D0u; ++k) {
                    if (!dec_nv && p[k] == 0x48u && p[k + 1] == 0x83u && p[k + 2] == 0xBAu && p[k + 7] == 0x00u) {
                        uint32_t d = 0u;
                        std::memcpy(&d, p + k + 3, 4);
                        if (d >= 0x90u && d <= 0xD0u && (d & 7u) == 0u) dec_nv = d;
                    }
                    if (!dec_sz && p[k] == 0x4Cu && p[k + 1] == 0x8Bu && p[k + 2] == 0xB6u &&
                        p[k + 7] == 0x4Du && p[k + 8] == 0x8Bu && p[k + 9] == 0xBFu) {
                        uint32_t d1 = 0u, d2 = 0u;
                        std::memcpy(&d1, p + k + 3, 4);
                        std::memcpy(&d2, p + k + 10, 4);
                        if (d1 == d2 && d1 >= 0xD0u && d1 <= 0x130u && (d1 & 7u) == 0u) dec_sz = d1;
                    }
                }
            }
            if (dec_nv && dec_sz) {
                g_off_sr_naval_valid = dec_nv;
                g_off_sr_sea_zone    = dec_sz;
                hook_w16("HOI4_CanNavalSupplyAdj", s.rva_can_naval_sup_adj, s.near_can_naval_sup_adj,
                         reinterpret_cast<void*>(&DetourCanNavalSupplyAdj),
                         reinterpret_cast<void**>(&g_orig_can_naval_sup_adj));
            }
        }
        static constexpr uint8_t kExpSite7_r15[7]  = {0x49, 0x0F, 0xBF, 0xC7, 0x66, 0xF3, 0xAB};
        static constexpr uint8_t kExpSite7_r14[7]  = {0x49, 0x0F, 0xBF, 0xC6, 0x66, 0xF3, 0xAB};
        static constexpr uint8_t kPatSite7[7]      = {0xB0, 0xFF, 0x48, 0x01, 0xC9, 0xF3, 0xAA};
        static constexpr uint8_t kExpSite10_r14[10]= {0x49, 0x0F, 0xBF, 0xC6, 0x49, 0x8B, 0xFD, 0x66, 0xF3, 0xAB};
        static constexpr uint8_t kPatSite10[10]    = {0x49, 0x8B, 0xFD, 0xB0, 0xFF, 0x48, 0x01, 0xC9, 0xF3, 0xAA};
        for (int k = 0; k < 3; ++k) {
            if (!s.rva_sup_erms_site[k]) continue;
            const uintptr_t addr = host_base + s.rva_sup_erms_site[k];
            char nm[40];
            _snprintf_s(nm, sizeof(nm), _TRUNCATE, "HOI4_SupplyERMS_%d", k);
            bool ok = false;
            if (s.erms_site_len[k] == 7u) {
                const uint8_t* exp = (*reinterpret_cast<const uint8_t*>(addr + 3) == 0xC7u) ? kExpSite7_r15 : kExpSite7_r14;
                ok = eng::patch::InstallCodeBytesPatch(nm, addr, exp, kPatSite7, 7u);
            } else if (s.erms_site_len[k] == 10u) {
                ok = eng::patch::InstallCodeBytesPatch(nm, addr, kExpSite10_r14, kPatSite10, 10u);
            }
            if (ok) { ++g_erms_patches; any = true; }
        }
        hook_w16("HOI4_Heap32SiftDown", s.rva_heap32_sift_down, s.near_heap32_sift_down,
                 reinterpret_cast<void*>(&DetourHeap32SiftDown),
                 reinterpret_cast<void**>(&g_orig_heap32_sift_down));
    }

    if (cfg.wave18_19_all_tiers) {
        auto hook_w18 = [&](const char* nm, uint32_t rva, uint8_t nlen, void* detour, void** orig_out) -> bool {
            if (!rva || nlen < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(nm, addr, nlen, abs_len ? abs_len : 14, detour, &orig)) {
                if (orig_out) *orig_out = orig;
                ++g_wave18_19_hooked;
                any = true;
                return true;
            }
            return false;
        };

        if (s.rva_get_temp_varmap) {
            g_get_temp_varmap = reinterpret_cast<FnGetTempVarMap>(host_base + s.rva_get_temp_varmap);
        }
        hook_w18("HOI4_VarMapGetVar", s.rva_varmap_get_var, s.near_varmap_get_var,
                 reinterpret_cast<void*>(&DetourVarMapGetVar),
                 reinterpret_cast<void**>(&g_orig_varmap_get_var));
        hook_w18("HOI4_VarMapHasVar", s.rva_varmap_has_var, s.near_varmap_has_var,
                 reinterpret_cast<void*>(&DetourVarMapHasVar),
                 reinterpret_cast<void**>(&g_orig_varmap_has_var));

        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries && s.ally_rel_type_id) {
            g_ally_rel_type_id = s.ally_rel_type_id;
            hook_w18("HOI4_IsAlliedSlow", s.rva_is_allied_slow, s.near_is_allied_slow,
                     reinterpret_cast<void*>(&DetourIsAlliedSlow),
                     reinterpret_cast<void**>(&g_orig_is_allied_slow));
        }

        if (s.rva_weather_hourly_math && s.rva_weather_const_sub && s.rva_weather_const_mul &&
            s.rva_weather_log_flag && s.rva_weather_mod_clear && s.rva_weather_mod_getdef && s.rva_weather_mod_add) {
            g_weather_const_sub  = reinterpret_cast<const int64_t*>(host_base + s.rva_weather_const_sub);
            g_weather_const_mul  = reinterpret_cast<const int64_t*>(host_base + s.rva_weather_const_mul);
            g_weather_log_flag   = reinterpret_cast<const uint8_t*>(host_base + s.rva_weather_log_flag);
            g_weather_mod_clear  = reinterpret_cast<FnWeatherModClear>(host_base + s.rva_weather_mod_clear);
            g_weather_mod_getdef = reinterpret_cast<FnWeatherModGetDef>(host_base + s.rva_weather_mod_getdef);
            g_weather_mod_add    = reinterpret_cast<FnWeatherModAdd>(host_base + s.rva_weather_mod_add);
            hook_w18("HOI4_WeatherHourlyMath", s.rva_weather_hourly_math, s.near_weather_hourly,
                     reinterpret_cast<void*>(&DetourWeatherHourlyMath),
                     reinterpret_cast<void**>(&g_orig_weather_hourly));
        }

        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.rva_sup_unit_weight_mul) {
            uint32_t dec_wa = 0u, dec_wb = 0u;
            {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(host_base + s.rva_sup_unit_weight);
                for (size_t k = 0; k + 8 < 0x100u; ++k) {
                    if (!dec_wa && p[k] == 0x49u && p[k + 1] == 0x8Bu && p[k + 2] == 0x84u && p[k + 3] == 0x24u) {
                        uint32_t d = 0u;
                        std::memcpy(&d, p + k + 4, 4);
                        if (d >= 0x80u && d <= 0xD0u && (d & 7u) == 0u) dec_wa = d;
                    }
                    if (!dec_wb && p[k] == 0x4Du && p[k + 1] == 0x8Bu && p[k + 2] == 0x94u && p[k + 3] == 0x24u) {
                        uint32_t d = 0u;
                        std::memcpy(&d, p + k + 4, 4);
                        if (d >= 0x90u && d <= 0xE0u && (d & 7u) == 0u) dec_wb = d;
                    }
                }
            }
            if (dec_wa && dec_wb && dec_wb == dec_wa + 0x10u) {
                g_off_sr_weight_a = dec_wa;
                g_off_sr_weight_b = dec_wb;
                g_sup_unit_weight_mul = reinterpret_cast<const int64_t*>(host_base + s.rva_sup_unit_weight_mul);
                hook_w18("HOI4_SupplyUnitWeight", s.rva_sup_unit_weight, s.near_sup_unit_weight,
                         reinterpret_cast<void*>(&DetourSupplyUnitWeight),
                         reinterpret_cast<void**>(&g_orig_sup_unit_weight));
            }
        }

        if (g_gamestate_slot && s.off_gs_tag_to_idx && g_orig_supply_memo != nullptr) {
            hook_w18("HOI4_SupplyProvCollect", s.rva_sup_prov_collect, s.near_sup_prov_collect,
                     reinterpret_cast<void*>(&DetourSupplyProvCollect),
                     reinterpret_cast<void**>(&g_orig_sup_prov_collect));
        }

        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.rva_air_get_bases_list && s.rva_air_wing_flag_sum) {
            bool aw_off_ok = false;
            uint8_t aw_code[0x120]{};
            if (eng::patch::SafeReadBytes(host_base + s.rva_air_wing_flag_sum, aw_code, sizeof(aw_code))) {
                for (size_t k = 0u; k + 14u <= sizeof(aw_code); ++k) {
                    if (aw_code[k] == 0x48u && aw_code[k + 1] == 0x8Bu && aw_code[k + 2] == 0x0Bu &&
                        aw_code[k + 3] == 0x48u && aw_code[k + 4] == 0x8Bu && aw_code[k + 5] == 0x41u &&
                        aw_code[k + 6] == 0x20u && aw_code[k + 7] == 0x48u && aw_code[k + 8] == 0x85u &&
                        aw_code[k + 9] == 0xA8u) {
                        uint32_t disp = 0u;
                        std::memcpy(&disp, aw_code + k + 10u, 4u);
                        if (disp >= 0x400u && disp <= 0x800u) {
                            g_off_airwing_def_flags = disp;
                            aw_off_ok = true;
                            break;
                        }
                    }
                }
            }
            if (aw_off_ok) {
                g_air_get_bases_list = reinterpret_cast<FnAirGetBasesList>(host_base + s.rva_air_get_bases_list);
                hook_w18("HOI4_AirWingFlagSum", s.rva_air_wing_flag_sum, s.near_air_wing_flag_sum,
                         reinterpret_cast<void*>(&DetourAirWingFlagSum),
                         reinterpret_cast<void**>(&g_orig_air_wing_flag_sum));
            }
        }

        if (g_gamestate_slot && s.off_gs_tag_to_idx &&
            s.rva_entity_chk_fn1 && s.rva_entity_chk_fn2 && s.rva_entity_chk_fn3) {
            g_entity_chk_fn1 = reinterpret_cast<FnEntityChk1>(host_base + s.rva_entity_chk_fn1);
            g_entity_chk_fn2 = reinterpret_cast<FnEntityChk2>(host_base + s.rva_entity_chk_fn2);
            g_entity_chk_fn3 = reinterpret_cast<FnEntityChk3>(host_base + s.rva_entity_chk_fn3);
            hook_w18("HOI4_EntityDirtyCheck", s.rva_entity_dirty_check, s.near_entity_dirty_check,
                     reinterpret_cast<void*>(&DetourEntityDirtyCheck),
                     reinterpret_cast<void**>(&g_orig_entity_dirty_check));
        }

        if (s.rva_burning_set_on && s.rva_burning_anim_fn1 && s.rva_burning_anim_fn2 && s.rva_burning_idle_str) {
            g_burning_set_on   = reinterpret_cast<FnBurningSetOn>(host_base + s.rva_burning_set_on);
            g_burning_anim_fn1 = reinterpret_cast<FnBurningAnim1>(host_base + s.rva_burning_anim_fn1);
            g_burning_anim_fn2 = reinterpret_cast<FnBurningAnim2>(host_base + s.rva_burning_anim_fn2);
            g_burning_idle_str = reinterpret_cast<const char*>(host_base + s.rva_burning_idle_str);
            hook_w18("HOI4_BurningToggle", s.rva_burning_toggle, s.near_burning_toggle,
                     reinterpret_cast<void*>(&DetourBurningToggle),
                     reinterpret_cast<void**>(&g_orig_burning_toggle));
        }

        hook_w18("HOI4_RH160TryEmplace", s.rva_rh160_try_emplace, s.near_rh160_try_emplace,
                 reinterpret_cast<void*>(&DetourRH160TryEmplace),
                 reinterpret_cast<void**>(&g_orig_rh160_try_emplace));

        if (InstallStartupPairPreFilterStub(host_base, s.rva_startup_pair_loop, s.rva_startup_pair_cont)) {
            ++g_wx_micro_stubs;
            any = true;
        }
        if (InstallWorker3FrustumSimdStub(host_base, s.rva_w3_frustum_loop, s.rva_w3_frustum_cull, s.rva_w3_frustum_pass)) {
            ++g_wx_micro_stubs;
            any = true;
        }
    }

    if (cfg.wave20_self_and_workers) {
        auto hook_w20 = [&](const char* name, uint32_t rva, uint8_t near_len, void* detour, void** orig_out) -> bool {
            if (!rva || near_len < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len ? abs_len : 14, detour, &orig)) {
                if (orig_out) *orig_out = orig;
                ++g_wave20_hooked;
                any = true;
                return true;
            }
            return false;
        };

        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries && s.rva_arr24_resize) {
            g_arr24_resize = reinterpret_cast<FnArr24Resize>(host_base + s.rva_arr24_resize);
            hook_w20("HOI4_TradeEligibleScan", s.rva_trade_eligible_scan, s.near_trade_eligible_scan,
                     reinterpret_cast<void*>(&DetourTradeEligibleScan),
                     reinterpret_cast<void**>(&g_orig_trade_eligible_scan));
        }
        hook_w20("HOI4_BuildingHealthRatio", s.rva_bldg_health_ratio, s.near_bldg_health_ratio,
                 reinterpret_cast<void*>(&DetourBuildingHealthRatio),
                 reinterpret_cast<void**>(&g_orig_bldg_health_ratio));
        hook_w20("HOI4_StrHashMapFind", s.rva_str_hashmap_find, s.near_str_hashmap_find,
                 reinterpret_cast<void*>(&DetourStringHashMapFind),
                 reinterpret_cast<void**>(&g_orig_str_hashmap_find));

        if (s.rva_pdx_new_del_alloc && s.rva_small_alloc_vtbl) {
            g_pdx_new_del_alloc = reinterpret_cast<const void*>(host_base + s.rva_pdx_new_del_alloc);
            g_small_alloc_vtbl  = reinterpret_cast<const void*>(host_base + s.rva_small_alloc_vtbl);
        }
        if (s.rva_prov_get_dist && s.rva_sup_dist_mul_ptr) {
            g_fn_prov_get_dist     = reinterpret_cast<FnProvGetDist>(host_base + s.rva_prov_get_dist);
            g_supply_dist_mul_slot = reinterpret_cast<const int64_t*>(host_base + s.rva_sup_dist_mul_ptr);
        }

        auto hook_w22 = [&](const char* name, uint32_t rva, uint8_t near_len, void* detour, void** orig_out) -> bool {
            if (!rva || near_len < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len ? abs_len : 14, detour, &orig)) {
                if (orig_out) *orig_out = orig;
                ++g_wave22_hooked;
                any = true;
                return true;
            }
            return false;
        };

        if (g_gamestate_slot && s.off_gs_tag_to_idx &&
            s.rva_get_naval_access && s.rva_can_pass_naval_reg) {
            g_fn_get_naval_access   = reinterpret_cast<FnGetNavalAccess>(host_base + s.rva_get_naval_access);
            g_fn_can_pass_naval_reg = reinterpret_cast<FnCanPassNavalRegion>(host_base + s.rva_can_pass_naval_reg);
            uint32_t dec_adjs = 0u, dec_acnt = 0u;
            {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(host_base + s.rva_update_naval_zones);
                for (size_t k = 0xD00u; k + 14 < 0x1400u; ++k) {
                    if (p[k] == 0x49u && p[k + 1] == 0x8Bu && p[k + 2] == 0x98u &&
                        p[k + 7] == 0x49u && p[k + 8] == 0x63u && p[k + 9] == 0x80u) {
                        uint32_t d1 = 0u, d2 = 0u;
                        std::memcpy(&d1, p + k + 3, 4);
                        std::memcpy(&d2, p + k + 10, 4);
                        if (d1 >= 0xA0u && d1 <= 0xE0u && (d1 & 7u) == 0u && d2 == d1 + 0x0Cu) {
                            dec_adjs = d1;
                            dec_acnt = d2;
                            break;
                        }
                    }
                }
            }
            if (dec_adjs && dec_acnt) {
                g_off_sr_adjs    = dec_adjs;
                g_off_sr_adj_cnt = dec_acnt;
                hook_w22("HOI4_UpdateNavalZones", s.rva_update_naval_zones, s.near_update_naval_zones,
                         reinterpret_cast<void*>(&DetourUpdateNavalSupplyZones),
                         reinterpret_cast<void**>(&g_orig_update_naval_zones));
            }
        }

        if (g_gamestate_slot && s.off_gs_tag_to_idx && g_orig_rh160_try_emplace &&
            s.rva_rail_res_arr_ctor && s.rva_rail_res_assign &&
            s.rva_river_mgr_ptr && s.rva_river_lvl_ptr &&
            s.rva_rail_cap_g1 && s.rva_rail_cap_g2 && s.rva_rail_cap_g3) {
            g_fn_rail_res_arr_ctor = reinterpret_cast<FnRailResArrCtor>(host_base + s.rva_rail_res_arr_ctor);
            g_fn_rail_res_assign   = reinterpret_cast<FnRailResAssign>(host_base + s.rva_rail_res_assign);
            g_river_mgr_slot       = reinterpret_cast<const uint8_t* const*>(host_base + s.rva_river_mgr_ptr);
            g_river_lvl_slot       = reinterpret_cast<const int32_t*>(host_base + s.rva_river_lvl_ptr);
            g_rail_cap_g1          = reinterpret_cast<const int64_t*>(host_base + s.rva_rail_cap_g1);
            g_rail_cap_g2          = reinterpret_cast<const int64_t*>(host_base + s.rva_rail_cap_g2);
            g_rail_cap_g3          = reinterpret_cast<const int64_t*>(host_base + s.rva_rail_cap_g3);
            hook_w22("HOI4_RailRiverDijkstra", s.rva_rail_river_dijk, s.near_rail_river_dijk,
                     reinterpret_cast<void*>(&DetourRailRiverDijkstra),
                     reinterpret_cast<void**>(&g_orig_rail_river_dijk));
        }

        auto hook_w23 = [&](const char* name, uint32_t rva, uint8_t near_len, void* detour) -> bool {
            if (!rva || near_len < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len ? abs_len : 14, detour, &orig)) {
                ++g_wave23_hooked;
                any = true;
                return true;
            }
            return false;
        };
        if (g_pdx_new_del_alloc && g_small_alloc_vtbl) {
            g_supply_prov_range_dtor_hooked = hook_w23(
                "HOI4_SupplyProvRangeDtor", s.rva_supply_prov_range_dtor, s.near_supply_prov_range_dtor,
                reinterpret_cast<void*>(&DetourSupplyProvRangeDtor));
            if (g_hoi4_op_delete) {
                hook_w23("HOI4_SupplyObjE8Dtor", s.rva_supply_obj_e8_dtor, s.near_supply_obj_e8_dtor,
                         reinterpret_cast<void*>(&DetourSupplyObjE8Dtor));
                hook_w23("HOI4_SupplyObj60Dtor", s.rva_supply_obj_60_dtor, s.near_supply_obj_60_dtor,
                         reinterpret_cast<void*>(&DetourSupplyObj60Dtor));
            }
        }
        hook_w23("HOI4_GsFindInt32Arr", s.rva_gs_find_int32_arr, s.near_gs_find_int32_arr,
                 reinterpret_cast<void*>(&DetourGsFindInt32Arr));
        hook_w23("HOI4_RH24Pair64Find", s.rva_rh24_pair64_find, s.near_rh24_pair64_find,
                 reinterpret_cast<void*>(&DetourRH24Pair64Find));
        if (g_gamestate_slot && s.off_gs_tag_to_idx) {
            hook_w23("HOI4_ClearCountrySlotF0", s.rva_clear_ctry_slot_f0, s.near_clear_ctry_slot_f0,
                     reinterpret_cast<void*>(&DetourClearCountrySlotF0));
        }

        auto hook_w25 = [&](const char* name, uint32_t rva, uint8_t near_len, void* detour, void** orig_out) -> bool {
            if (!rva || near_len < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len ? abs_len : 14, detour, &orig)) {
                if (orig_out) *orig_out = orig;
                ++g_wave25_hooked;
                any = true;
                return true;
            }
            return false;
        };
        for (uint32_t i = 0; i < s.find_obj_by_id8_count && i < hoi4_sigs::ResolvedSigs::kMaxFindObjById8Sites; ++i) {
            char nm[40];
            _snprintf_s(nm, sizeof(nm), _TRUNCATE, "HOI4_FindObjById8_%u", i);
            hook_w25(nm, s.rva_find_obj_by_id8[i], s.near_find_obj_by_id8[i],
                     reinterpret_cast<void*>(&DetourFindObjById8), nullptr);
        }

        if (s.rva_hoi4_tls_index) {
            g_hoi4_tls_index_slot = reinterpret_cast<const uint32_t*>(host_base + s.rva_hoi4_tls_index);
            hook_w25("HOI4_AcquireTempVarMap", s.rva_acquire_temp_varmap, s.near_acquire_temp_varmap,
                     reinterpret_cast<void*>(&DetourAcquireTempVarMap),
                     reinterpret_cast<void**>(&g_orig_acquire_temp_varmap));
        }

        if (s.rva_prof_enabled_flag && s.rva_trig_log_flag && s.rva_check_scope_valid &&
            s.rva_hoi4_tls_index && s.rva_sv_guard_ctor && s.rva_sv_guard_dtor) {
            g_prof_enabled_slot    = reinterpret_cast<const uint8_t*>(host_base + s.rva_prof_enabled_flag);
            g_trig_log_slot        = reinterpret_cast<const uint8_t*>(host_base + s.rva_trig_log_flag);
            g_fn_check_scope_valid = reinterpret_cast<FnCheckScopeValid>(host_base + s.rva_check_scope_valid);
            g_hoi4_tls_index_slot  = reinterpret_cast<const uint32_t*>(host_base + s.rva_hoi4_tls_index);
            g_fn_sv_guard_ctor_w25 = reinterpret_cast<FnSvGuardCtorW25>(host_base + s.rva_sv_guard_ctor);
            g_fn_sv_guard_dtor_w25 = reinterpret_cast<FnSvGuardDtorW25>(host_base + s.rva_sv_guard_dtor);
            hook_w25("HOI4_TriggerIsValid", s.rva_trigger_is_valid, s.near_trigger_is_valid,
                     reinterpret_cast<void*>(&DetourTriggerIsValid),
                     reinterpret_cast<void**>(&g_orig_trigger_is_valid));
        }

        {
            uint32_t eq_key16 = 0u, eq_key24 = 0u;
            uint8_t rcode[0x60]{};
            if (s.rva_sorted_equip_ratio16 &&
                eng::patch::SafeReadBytes(host_base + s.rva_sorted_equip_ratio16, rcode, sizeof(rcode)) &&
                rcode[0x47] == 0x8Bu && rcode[0x48] == 0x99u) {
                std::memcpy(&eq_key16, rcode + 0x49, 4u);
            }
            if (s.rva_sorted_equip_ratio24 &&
                eng::patch::SafeReadBytes(host_base + s.rva_sorted_equip_ratio24, rcode, sizeof(rcode)) &&
                rcode[0x47] == 0x8Bu && rcode[0x48] == 0x99u) {
                std::memcpy(&eq_key24, rcode + 0x49, 4u);
            }
            const uint32_t eq_key = eq_key16 ? eq_key16 : eq_key24;
            if (eq_key >= 0x380u && eq_key <= 0x700u) {
                g_off_equip_ratio_key = eq_key;
                if (eq_key16 == eq_key) {
                    hook_w25("HOI4_SortedEquipRatio16", s.rva_sorted_equip_ratio16, s.near_sorted_equip_ratio16,
                             reinterpret_cast<void*>(&DetourSortedEquipRatio<0x10u, 0x08u>), nullptr);
                }
                if (eq_key24 == eq_key) {
                    hook_w25("HOI4_SortedEquipRatio24", s.rva_sorted_equip_ratio24, s.near_sorted_equip_ratio24,
                             reinterpret_cast<void*>(&DetourSortedEquipRatio<0x18u, 0x10u>), nullptr);
                }
            }
        }

        if (s.rva_decision_nochecks && s.rva_prof_enabled_flag &&
            s.rva_scope_ctor && s.rva_scope_set_ctry && s.rva_scope_dtor) {
            g_decision_nochecks_slot = reinterpret_cast<const uint8_t*>(host_base + s.rva_decision_nochecks);
            g_prof_enabled_slot      = reinterpret_cast<const uint8_t*>(host_base + s.rva_prof_enabled_flag);
            g_fn_scope_ctor_w25      = reinterpret_cast<FnScopeCtorW25>(host_base + s.rva_scope_ctor);
            g_fn_scope_set_ctry_w25  = reinterpret_cast<FnScopeSetCtryW25>(host_base + s.rva_scope_set_ctry);
            g_fn_scope_dtor_w25      = reinterpret_cast<FnScopeDtorW25>(host_base + s.rva_scope_dtor);
            hook_w25("HOI4_DecisionVisible", s.rva_decision_visible, s.near_decision_visible,
                     reinterpret_cast<void*>(&DetourDecisionVisible),
                     reinterpret_cast<void**>(&g_orig_decision_visible));
        }

        auto hook_w26 = [&](const char* name, uint32_t rva, uint8_t near_len, void* detour, void** orig_out) -> bool {
            if (!rva || near_len < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len ? abs_len : 14, detour, &orig)) {
                if (orig_out) *orig_out = orig;
                ++g_wave26_hooked;
                any = true;
                return true;
            }
            return false;
        };

        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries &&
            g_orig_find_war_overlord) {
            hook_w26("HOI4_HasWarBetweenProvs", s.rva_has_war_between_provs, s.near_has_war_between_provs,
                     reinterpret_cast<void*>(&DetourHasWarBetweenProvinces),
                     reinterpret_cast<void**>(&g_orig_has_war_between_provs));
        }

        if (s.rva_cat_id_to_mask && s.rva_subunit_cat_mask) {
            bool sub_off_ok = false;
            uint8_t su_code[0x100]{};
            if (s.rva_subunit_matches_list &&
                eng::patch::SafeReadBytes(host_base + s.rva_subunit_matches_list, su_code, sizeof(su_code))) {
                uint32_t arch_off = 0u, parent_off = 0u;
                for (size_t k = 0u; k + 7u <= sizeof(su_code); ++k) {
                    if (!arch_off && su_code[k] == 0x48u && su_code[k + 1] == 0x8Bu && su_code[k + 2] == 0x85u) {
                        uint32_t d = 0u;
                        std::memcpy(&d, su_code + k + 3u, 4u);
                        if (d >= 0x400u && d <= 0x800u) arch_off = d;
                    }
                    if (arch_off && !parent_off && su_code[k] == 0x48u && su_code[k + 1] == 0x8Bu && su_code[k + 2] == 0x80u) {
                        uint32_t d = 0u;
                        std::memcpy(&d, su_code + k + 3u, 4u);
                        if (d >= 0x400u && d <= 0x800u) parent_off = d;
                    }
                }
                if (arch_off && parent_off) {
                    g_off_subunit_arch = arch_off;
                    g_off_arch_parent  = parent_off;
                    sub_off_ok = true;
                }
            }
            if (sub_off_ok) {
                g_fn_cat_id_to_mask   = reinterpret_cast<FnCatIdToMask>(host_base + s.rva_cat_id_to_mask);
                g_fn_subunit_cat_mask = reinterpret_cast<FnSubUnitCatMask>(host_base + s.rva_subunit_cat_mask);
                hook_w26("HOI4_SubUnitMatchesList", s.rva_subunit_matches_list, s.near_subunit_matches_list,
                         reinterpret_cast<void*>(&DetourSubUnitMatchesList), nullptr);
            }
        }

        if (s.rva_hoi4_tls_index) {
            g_hoi4_tls_index_slot = reinterpret_cast<const uint32_t*>(host_base + s.rva_hoi4_tls_index);
            hook_w26("HOI4_SvGuardCtor", s.rva_sv_guard_ctor, s.near_sv_guard_ctor,
                     reinterpret_cast<void*>(&DetourSvGuardCtor),
                     reinterpret_cast<void**>(&g_orig_sv_guard_ctor_w26));
            hook_w26("HOI4_SvGuardDtor", s.rva_sv_guard_dtor, s.near_sv_guard_dtor,
                     reinterpret_cast<void*>(&DetourSvGuardDtor),
                     reinterpret_cast<void**>(&g_orig_sv_guard_dtor_w26));
        }

        if (g_mod_hooked && g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries &&
            s.rva_decision_nochecks && s.rva_prof_enabled_flag && s.dec_can_take_mod_id &&
            s.rva_scope_ctor && s.rva_scope_set_ctry && s.rva_scope_dtor) {
            g_decision_nochecks_slot = reinterpret_cast<const uint8_t*>(host_base + s.rva_decision_nochecks);
            g_prof_enabled_slot      = reinterpret_cast<const uint8_t*>(host_base + s.rva_prof_enabled_flag);
            g_dec_can_take_mod_id    = s.dec_can_take_mod_id;
            g_fn_scope_ctor_w25      = reinterpret_cast<FnScopeCtorW25>(host_base + s.rva_scope_ctor);
            g_fn_scope_set_ctry_w25  = reinterpret_cast<FnScopeSetCtryW25>(host_base + s.rva_scope_set_ctry);
            g_fn_scope_dtor_w25      = reinterpret_cast<FnScopeDtorW25>(host_base + s.rva_scope_dtor);
            hook_w26("HOI4_DecisionAvailable", s.rva_decision_available, s.near_decision_available,
                     reinterpret_cast<void*>(&DetourDecisionAvailable),
                     reinterpret_cast<void**>(&g_orig_decision_available));
        }

        hook_w26("HOI4_SupplyMaxProvVal", s.rva_supply_max_prov_val, s.near_supply_max_prov_val,
                 reinterpret_cast<void*>(&DetourSupplyMaxProvVal), nullptr);

        hook_w26("HOI4_UpdateFrontFlags", s.rva_update_front_flags, s.near_update_front_flags,
                 reinterpret_cast<void*>(&DetourUpdateFrontFlags), nullptr);
    }

    g_session_bus.RegisterReadOnlyCache(&OnSessionReadOnlyReset);
    if (cfg.wave27_stutter_and_workers) {
        auto hook_w27 = [&](const char* name, uint32_t rva, uint8_t near_len, void* detour) -> bool {
            if (!rva || near_len < 5) return false;
            const uintptr_t addr = host_base + rva;
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(addr), 24, 14);
            void* orig = nullptr;
            if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len ? abs_len : 14, detour, &orig)) {
                ++g_wave27_hooked;
                any = true;
                return true;
            }
            return false;
        };

        hook_w27("HOI4_RemovePtrArr", s.rva_remove_ptr_arr, s.near_remove_ptr_arr,
                 reinterpret_cast<void*>(&DetourRemovePtrArr));

        if (s.rva_unregister_2d_obj && s.rva_arr8_push_back) {
            g_fn_unregister_2d_obj = reinterpret_cast<FnUnregister2DObj>(host_base + s.rva_unregister_2d_obj);
            if (!g_arr8_push_back) {
                g_arr8_push_back = reinterpret_cast<FnArr8PushBack>(host_base + s.rva_arr8_push_back);
            }
            hook_w27("HOI4_Delete2DObject", s.rva_delete_2d_object, s.near_delete_2d_object,
                     reinterpret_cast<void*>(&DetourDelete2DObject));
        }

        if (g_gamestate_slot && s.off_gs_tag_to_idx && s.off_gs_countries) {
            hook_w27("HOI4_AnyCtryRelState2", s.rva_any_ctry_rel_state2, s.near_any_ctry_rel_state2,
                     reinterpret_cast<void*>(&DetourAnyCtryRelState2));
        }

        if (g_gamestate_slot) {
            hook_w27("HOI4_GetProvEdgeTarget", s.rva_get_prov_edge_target, s.near_get_prov_edge_target,
                     reinterpret_cast<void*>(&DetourGetProvEdgeTarget));
        }

        hook_w27("HOI4_FindSortedEntry12", s.rva_find_sorted_entry12, s.near_find_sorted_entry12,
                 reinterpret_cast<void*>(&DetourFindSortedEntry12));

        hook_w27("HOI4_Update2DTreeTransform", s.rva_update_2d_tree, s.near_update_2d_tree,
                 reinterpret_cast<void*>(&DetourUpdate2DTreeTransform));

        if (s.rva_locked_remove_ptr && s.rva_locked_rem_lock && s.rva_locked_rem_unlock && s.rva_locked_rem_mtx) {
            g_fn_locked_rem_lock   = reinterpret_cast<FnLockedRemLock>(host_base + s.rva_locked_rem_lock);
            g_fn_locked_rem_unlock = reinterpret_cast<FnLockedRemUnlock>(host_base + s.rva_locked_rem_unlock);
            g_ptr_locked_rem_mtx   = reinterpret_cast<void*>(host_base + s.rva_locked_rem_mtx);
            hook_w27("HOI4_LockedSwapRemovePtr", s.rva_locked_remove_ptr, s.near_locked_remove_ptr,
                     reinterpret_cast<void*>(&DetourLockedSwapRemovePtr));
        }
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_late_accel) {
        if (!g_fn_sv_guard_ctor_w25 && s.rva_sv_guard_ctor) {
            g_fn_sv_guard_ctor_w25 = reinterpret_cast<FnSvGuardCtorW25>(host_base + s.rva_sv_guard_ctor);
        }
        if (!g_fn_sv_guard_dtor_w25 && s.rva_sv_guard_dtor) {
            g_fn_sv_guard_dtor_w25 = reinterpret_cast<FnSvGuardDtorW25>(host_base + s.rva_sv_guard_dtor);
        }
        LateAccelContext lctx{};
        lctx.eval_sv_fn        = g_script_val_hooked
            ? &DetourScriptValEval
            : (s.rva_script_val_eval
                ? reinterpret_cast<LateAccelContext::FnScriptValEval>(host_base + s.rva_script_val_eval)
                : nullptr);
        lctx.get_temp_vm_fn    = g_get_temp_varmap;
        lctx.resolve_vm_fn     = g_fn_resolve_varmap;
        lctx.op_new_fn         = g_hoi4_op_new;
        lctx.sv_guard_ctor_fn        = g_orig_sv_guard_ctor_w26 ? g_orig_sv_guard_ctor_w26 : g_fn_sv_guard_ctor_w25;
        lctx.sv_guard_dtor_fn        = g_orig_sv_guard_dtor_w26 ? g_orig_sv_guard_dtor_w26 : g_fn_sv_guard_dtor_w25;
        lctx.state_path_recon_fn     = s.rva_state_path_recon
            ? reinterpret_cast<LateAccelContext::FnStatePathRecon>(host_base + s.rva_state_path_recon)
            : nullptr;
        lctx.get_prov_edge_target_fn = (g_gamestate_slot && s.rva_get_prov_edge_target)
            ? &DetourGetProvEdgeTarget
            : (s.rva_get_prov_edge_target
                ? reinterpret_cast<LateAccelContext::FnGetProvEdgeTarget>(host_base + s.rva_get_prov_edge_target)
                : nullptr);
        lctx.tls_index_slot          = g_hoi4_tls_index_slot;
        lctx.prof_enabled_slot       = g_prof_enabled_slot;
        lctx.gamestate_slot          = g_gamestate_slot;
        lctx.sea_dist_slot           = g_dijk_sea_dist_ptr
            ? g_dijk_sea_dist_ptr
            : (s.rva_dijk_sea_dist_ptr
                ? reinterpret_cast<const uint8_t* const*>(host_base + s.rva_dijk_sea_dist_ptr)
                : nullptr);
        lctx.off_gs_tag_to_idx       = g_off_gs_tag_to_idx;
        lctx.off_gs_countries        = g_off_gs_countries;
        lctx.enable_prod_arena_opt      = cfg.prod_arena_opt;
        lctx.enable_supply_lambdas_opt  = cfg.supply_lambdas_opt;
        lctx.enable_can_produce_opt     = cfg.can_produce_opt;
        lctx.enable_crt_memcmp_sse2     = cfg.crt_memcmp_sse2;
        lctx.enable_sim_leaf_inlines    = cfg.sim_leaf_inlines;
        lctx.enable_air_hotspot_opt     = cfg.air_hotspot_opt;
        if (InitLateAccel(host_base, lctx)) {
            any = true;
        }
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_lpt_sched) {
        LptSchedContext lpt_ctx{};
        lpt_ctx.is_ecore_fn         = cfg.is_ecore_fn;
        lpt_ctx.get_pool_split_fn   = cfg.get_pool_split_fn;
        lpt_ctx.off_gs_countries    = g_off_gs_countries;
        lpt_ctx.static_shadow_steal = cfg.lpt_static_shadow_steal;
        if (InitLptSched(host_base, lpt_ctx)) {
            any = true;
        }
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_collapse_accel) {
        CollapseAccelContext cctx{};
        cctx.gamestate_slot       = g_gamestate_slot;
        cctx.tag_get_country_fn   = g_orig_tag_get_country
            ? reinterpret_cast<CollapseAccelContext::FnTagGetCountry>(g_orig_tag_get_country)
            : (s.rva_tag_get_country
                ? reinterpret_cast<CollapseAccelContext::FnTagGetCountry>(host_base + s.rva_tag_get_country)
                : nullptr);
        cctx.pre_theatre_flush_fn = &FlushDeferredEnemiesAreaNow;
        cctx.off_gs_tag_to_idx    = g_off_gs_tag_to_idx;
        cctx.main_thread_id       = GetCurrentThreadId();
        if (InitCollapseAccel(host_base, cctx)) {
            any = true;
        }
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_supply_pwch) {
        hoi4_accel::SupplyPwchContext pwch_ctx{};
        pwch_ctx.calc_hub_cost_fn              = g_dijk_calc_hub_cost;
        pwch_ctx.arr4_push_fn                  = reinterpret_cast<hoi4_accel::SupplyPwchContext::FnArr4PushBack>(g_dijk_arr4_push_fn);
        pwch_ctx.arr4_resize_fn                = g_orig_arr4_resize
            ? reinterpret_cast<hoi4_accel::SupplyPwchContext::FnArr4Resize>(&DetourArr4Resize)
            : nullptr;
        pwch_ctx.rh24_emplace_fn               = reinterpret_cast<hoi4_accel::SupplyPwchContext::FnRH24TryEmplace>(g_dijk_rh24_fn);
        pwch_ctx.rh12_emplace_fn               = nullptr;
        pwch_ctx.gauss_mul_leaf_fn             = (g_gauss_a_ptr && g_gauss_b_ptr && g_gauss_c_ptr)
            ? reinterpret_cast<hoi4_accel::SupplyPwchContext::FnGaussMulLeaf>(&DetourGaussMulLeaf)
            : nullptr;
        pwch_ctx.sparse_lookup_fn              = g_orig_sparse_lookup ? &DetourSparseIndexedLookup : nullptr;
        pwch_ctx.score_emplace16_fn            = nullptr;
        pwch_ctx.sparse_lookup_hooked          = (g_orig_sparse_lookup != nullptr);
        pwch_ctx.supply_prov_range_dtor_hooked = g_supply_prov_range_dtor_hooked;
        uint32_t inst = 0u, fail = 0u;
        hoi4_accel::InstallSupplyPwchHooks(host_base, s, pwch_ctx, inst, fail);
        g_supply_pwch_hooked = inst;
        if (inst > 0u) any = true;
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_kswi_jit) {
        uint32_t inst = 0u, fail = 0u;
        hoi4_accel::InstallKswiJitHooks(host_base, s, inst, fail);
        g_kswi_jit_hooked = inst;
        if (inst > 0u) any = true;
    }

    g_e3_state_path_opt    = cfg.state_path_opt;
    g_e3_naval_path_opt    = cfg.naval_path_opt;
    g_e3_state_trade_opt   = cfg.state_trade_opt;
    g_e4_tree48_empty_fast = cfg.tree48_empty_fast;
    g_e4_score_accum_opt   = cfg.score_accum_opt;
    g_e4_naval_opt         = cfg.naval_memo_bfs_opt;
    g_e4_d2_lut_enabled    = cfg.map_dist_d2_lut;
    hoi4_accel::SetRvmFastEnabled(cfg.rvm_fast_opt);
    hoi4_accel::SetTradeBitmatrixEnabled(cfg.trade_bitmatrix_opt);
    hoi4_accel::SetScriptValOptEnabled(cfg.scriptval_micro_opt);
    hoi4_accel::SetModAddBatchEnabled(cfg.mod_add_batch_opt);

    if (cfg.wave27_stutter_and_workers && cfg.enable_jzmc_accel) {
        uint32_t inst = 0u, fail = 0u;
        hoi4_accel::InstallJzmcAccelHooks(host_base, s, inst, fail);
        g_jzmc_accel_hooked = inst;
        if (inst > 0u) any = true;
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_unit_ai_accel) {
        uint32_t inst = 0u, fail = 0u;
        hoi4_accel::InstallUnitAiAccelHooks(host_base, s, inst, fail);
        g_unit_ai_accel_hooked = inst;
        if (inst > 0u) any = true;
    }

    if (cfg.wave27_stutter_and_workers && cfg.enable_render_accel) {
        uint32_t inst = 0u, fail = 0u;
        hoi4_accel::InstallRenderAccelHooks(host_base, s, inst, fail);
        g_render_accel_hooked = inst;
        if (inst > 0u) any = true;
    }

    return any;
}

SimAccelStats GetSimAccelStats() {
    const LateAccelStats late_st = GetLateAccelStats();
    const LptSchedStats  lpt_st  = GetLptSchedStats();
    SimAccelStats st{};
    st.mod_get_hooked      = g_mod_hooked;
    st.varmap_find_hooked  = g_varmap_hooked;
    st.array_insert_hooked = g_insert8_hooked;
    st.supply_sift_hooked  = g_supply_sift_hooked;
    st.supply_sift2_hooked = g_supply_sift2_hooked;
    st.air_invert_hooked   = g_air_invert_hooked;
    st.sparse_rem_hooked   = g_sparse_rem_hooked;
    st.varmap_ins_hooked   = g_varmap_ins_hooked;
    st.varmap_emp_hooked   = g_varmap_emp_hooked;
    st.leaf_fast_hooked    = g_leaf_fast_hooked;
    st.frustum_cull_hooked = g_frustum_cull_hooked;
    st.script_val_hooked   = g_script_val_hooked;
    st.rel_trade_hooked    = g_rel_trade_hooked;
    st.gauss_score_hooked  = g_gauss_score_hooked;
    st.supply_help_hooked  = g_supply_help_hooked;
    st.wave6_hooked        = g_wave6_hooked;
    st.wave7_hooked        = g_wave7_hooked;
    st.wave9_hooked        = g_wave9_hooked;
    st.wave10_hooked       = g_wave10_hooked;
    st.wave11_hooked       = g_wave11_hooked;
    st.wave12_hooked       = g_wave12_hooked;
    st.formula_jit_hooked  = g_formula_jit_hooked;
    st.formula_jit_count   = g_formula_jit_compiled.load(std::memory_order_relaxed);
    hoi4_accel::KswiJitStats ksw_st{};
    hoi4_accel::GetKswiJitStats(ksw_st);
    st.bool_trig_jit_hooked = g_bool_trig_hooked;
    st.bool_trig_jit_count  = g_bool_trig_compiled.load(std::memory_order_relaxed) + ksw_st.l2_jit_compiled;
    st.par_render_sort_hooked = g_par_render_sort_hooked;
    st.wave14_hooked       = g_wave14_hooked;
    st.wave15_hooked       = g_wave15_hooked;
    st.peace_area_rebuilds_saved = g_peace_area_rebuilds_saved;
    st.wave16_17_hooked    = g_wave16_17_hooked;
    st.erms_patches        = g_erms_patches + late_st.erms_patches;
    st.wave18_19_hooked    = g_wave18_19_hooked;
    st.wx_micro_stubs      = g_wx_micro_stubs;
    st.wave20_hooked       = g_wave20_hooked;
    st.wave22_hooked       = g_wave22_hooked;
    st.wave23_hooked       = g_wave23_hooked;
    st.wave25_hooked       = g_wave25_hooked;
    st.wave26_hooked       = g_wave26_hooked;
    st.wave27_hooked       = g_wave27_hooked;
    st.late_game_hooked    = late_st.hooks_installed;
    st.lpt_sched_hooked    = lpt_st.hooks_installed;
    st.supply_pwch_hooked  = g_supply_pwch_hooked;
    st.kswi_jit_hooked     = g_kswi_jit_hooked;
    st.jzmc_accel_hooked   = g_jzmc_accel_hooked;
    st.unit_ai_accel_hooked = g_unit_ai_accel_hooked;
    st.render_accel_hooked = g_render_accel_hooked;
    st.cgui_null_rescued   = late_st.cgui_null_rescued;
    st.lifecycle_world_resets = g_lifecycle_world_resets.load(std::memory_order_relaxed);
    st.e3_sp_comp_rejects  = g_e3_sp_comp_rejects.load(std::memory_order_relaxed);
    st.e3_sp_tgt_rejects   = g_e3_sp_tgt_rejects.load(std::memory_order_relaxed);
    st.e3_sp_memo_hits     = g_e3_sp_memo_hits.load(std::memory_order_relaxed);
    st.e3_np_pre_rejects   = g_e3_np_pre_rejects.load(std::memory_order_relaxed);
    st.e3_sts_fast_hits    = g_e3_sts_fast_hits.load(std::memory_order_relaxed);
    st.e4_t48_empty_hits   = g_e4_t48_empty_hits.load(std::memory_order_relaxed);
    st.e4_score_fast_hits  = g_e4_score_fast_hits.load(std::memory_order_relaxed);
    st.e4_nav_memo_hits    = g_e4_nav_memo_hits.load(std::memory_order_relaxed);
    st.e4_nav_reg_rejects  = g_e4_nav_reg_rejects.load(std::memory_order_relaxed);
    st.e4_d2_lut_hits      = g_e4_d2_lut_hits.load(std::memory_order_relaxed);
    return st;
}

static uint32_t __fastcall FakeDlcMaskFn() { return 0x05u; }

bool RunSimAccelUnitTests() {
    {
        NavalZonesTls markers{};
        markers.seen_reg_epoch.resize(8u);
        markers.queued_avoid_epoch.resize(8u);
        const uint16_t e1 = NextNavalZonesEpoch(markers, 8u);
        markers.seen_reg_epoch[2] = e1;
        markers.queued_avoid_epoch[5] = e1;
        const uint16_t e2 = NextNavalZonesEpoch(markers, 8u);
        if (e1 == 0u || e2 == e1 ||
            markers.seen_reg_epoch[2] == e2 ||
            markers.queued_avoid_epoch[5] == e2) {
            printf("[FAIL] Naval region marker epoch separation\n");
            return false;
        }

        markers.marker_epoch = 0xFFFFu;
        std::fill(markers.seen_reg_epoch.begin(), markers.seen_reg_epoch.end(), 7u);
        std::fill(markers.queued_avoid_epoch.begin(), markers.queued_avoid_epoch.end(), 9u);
        const uint16_t wrapped = NextNavalZonesEpoch(markers, 8u);
        const bool cleared =
            wrapped == 1u &&
            std::all_of(markers.seen_reg_epoch.begin(), markers.seen_reg_epoch.end(),
                        [](uint16_t v) noexcept { return v == 0u; }) &&
            std::all_of(markers.queued_avoid_epoch.begin(), markers.queued_avoid_epoch.end(),
                        [](uint16_t v) noexcept { return v == 0u; });
        if (!cleared) {
            printf("[FAIL] Naval region marker epoch wrap clear\n");
            return false;
        }
    }

    alignas(64) uint8_t fake_db[64 * 0x78]{};
    *reinterpret_cast<uint32_t*>(fake_db + 2 * 0x78 + 0x60) = (1u << 4);
    *reinterpret_cast<uint32_t*>(fake_db + 3 * 0x78 + 0x68) = 0x02u;
    *reinterpret_cast<uint32_t*>(fake_db + 4 * 0x78 + 0x68) = 0x04u;
    *reinterpret_cast<uint32_t*>(fake_db + 4 * 0x78 + 0x60) = (1u << 4);

    const uint8_t* db_ptr = fake_db;
    FnGetDlcMask dlc_fn = &FakeDlcMaskFn;
    g_mod_def_db_slot = &db_ptr;
    g_dlc_mask_fn_slot = &dlc_fn;
    std::memset(g_mod_flags, 0, 64);

    ModEntry entries[24]{};
    for (int i = 0; i < 24; ++i) {
        entries[i].id  = static_cast<uint32_t>(i * 2 + 1);
        entries[i].val = 200000;
    }
    entries[0].id = 1; entries[0].val = -500;
    entries[1].id = 2; entries[1].val = 250000;
    entries[2].id = 3; entries[2].val = 9999;
    entries[3].id = 4; entries[3].val = -42;

    for (int sz : {5, 24}) {
        CModifierView mv{entries, sz, sz};
        int64_t v = -1;
        DetourModifierGetValue(&mv, &v, 1); if (v != -500) return false;
        DetourModifierGetValue(&mv, &v, 2); if (v != 100000) return false;
        DetourModifierGetValue(&mv, &v, 3); if (v != 0) return false;
        DetourModifierGetValue(&mv, &v, 4); if (v != 0) return false;
        DetourModifierGetValue(&mv, &v, 999); if (v != 0) return false;
    }

    uint64_t buf[32]{};
    for (int i = 0; i < 20; ++i) buf[i] = static_cast<uint64_t>(i * 10);
    PdxArray8 arr{buf, 32, 20, nullptr};
    uint64_t ins = 15;
    uint64_t* ins_res = DetourArrayInsert8<0>(&arr, 2, &ins);
    if (ins_res != &buf[2] || arr.size != 21 || buf[1] != 10 || buf[2] != 15 || buf[3] != 20) return false;
    ins_res = DetourArrayInsert8<0>(&arr, 18, &buf[2]);
    if (ins_res != &buf[18] || arr.size != 22 || buf[18] != 15) return false;

    uint32_t ref = 0x811c9dc5u;
    for (const char* p = "GER_gdp"; *p; ++p) ref = (ref ^ static_cast<uint8_t>(*p)) * 0x01000193u;
    if (Fnv1a32Exact("GER_gdp", 7) != ref) return false;

    constexpr int32_t kMask = 7;
    alignas(64) uint8_t buckets[(kMask + 4) * 0x30]{};
    const char* s1 = "short_var";
    const char* s2 = "a_very_long_tno_economic_variable_name";
    const uint32_t h1 = Fnv1a32Exact(s1, static_cast<int32_t>(std::strlen(s1)));
    const uint32_t h2 = Fnv1a32Exact(s2, static_cast<int32_t>(std::strlen(s2)));
    uint8_t* b1 = buckets + (static_cast<int64_t>(static_cast<int32_t>(h1)) & kMask) * 0x30;
    b1[4] = 1;
    std::memcpy(b1 + 8, s1, std::strlen(s1) + 1);
    *reinterpret_cast<uint64_t*>(b1 + 0x18) = std::strlen(s1);
    *reinterpret_cast<uint64_t*>(b1 + 0x20) = 15;
    *reinterpret_cast<int64_t*>(b1 + 0x28) = 12345;

    uint32_t slot2 = static_cast<uint32_t>(static_cast<int64_t>(static_cast<int32_t>(h2)) & kMask);
    uint8_t psl2 = 1;
    while (buckets[slot2 * 0x30 + 4] != 0) { ++slot2; ++psl2; }
    uint8_t* b2 = buckets + slot2 * 0x30;
    b2[4] = psl2;
    *reinterpret_cast<const char**>(b2 + 8) = s2;
    *reinterpret_cast<uint64_t*>(b2 + 0x18) = std::strlen(s2);
    *reinterpret_cast<uint64_t*>(b2 + 0x20) = 63;
    *reinterpret_cast<int64_t*>(b2 + 0x28) = 67890;

    RobinHoodMap rmap{0, buckets, 0, kMask, 2};
    uint8_t* it = nullptr;
    StringViewArg k1{s1, std::strlen(s1)};
    StringViewArg k2{s2, std::strlen(s2)};
    StringViewArg k3{"nonexistent_var", 15};
    DetourVarMapFind(&rmap, &it, &k1); if (it != b1) return false;
    DetourVarMapFind(&rmap, &it, &k2); if (it != b2) return false;
    DetourVarMapFind(&rmap, &it, &k3);
    if (it != buckets + (kMask + 1 + rmap.max_psl) * 0x30) return false;

    printf("[PASS] SimAccel core unit tests (CModifier, ArrayInsert8, VarMapFind)\n");

    auto next_rng = [](uint64_t& st) -> uint64_t {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };

    auto vanilla_sift_down = [](SupplyHeapView* heap, int32_t cur) {
        while (true) {
            const int32_t left = cur * 2 + 1;
            const int32_t right = left + 1;
            if (right < heap->size) {
                if (SupplyNodePrior(&heap->data[cur], &heap->data[left]) &&
                    SupplyNodePrior(&heap->data[cur], &heap->data[right])) {
                    break;
                }
                const int32_t best = SupplyNodePrior(&heap->data[left], &heap->data[right]) ? left : right;
                std::swap(heap->data[cur], heap->data[best]);
                cur = best;
            } else {
                if (left < heap->size && !SupplyNodePrior(&heap->data[cur], &heap->data[left])) {
                    std::swap(heap->data[cur], heap->data[left]);
                }
                break;
            }
        }
    };

    uint64_t rng = 0x5EED1234CAFEBABEULL;
    const int32_t test_sizes[] = {0, 1, 2, 3, 4, 7, 15, 31, 32, 64, 127};
    for (int iter = 0; iter < 500; ++iter) {
        const int32_t sz = test_sizes[iter % (sizeof(test_sizes) / sizeof(test_sizes[0]))];
        SupplyNode buf_ref[128]{};
        SupplyNode buf_opt[128]{};
        for (int32_t i = 0; i < sz; ++i) {
            const uint64_t rv = next_rng(rng);
            *reinterpret_cast<int64_t*>(buf_ref[i].raw + 0x00) = static_cast<int64_t>((rv & 3u) - 1);
            *reinterpret_cast<int64_t*>(buf_ref[i].raw + 0x08) = static_cast<int64_t>(((rv >> 2) & 3u) - 1);
            *reinterpret_cast<uint64_t*>(buf_ref[i].raw + 0x10) = static_cast<uint64_t>(i);
            *reinterpret_cast<uint16_t*>(buf_ref[i].raw + 0x18) = static_cast<uint16_t>((rv >> 4) & 3u);
            buf_ref[i].raw[0x1C] = static_cast<uint8_t>((rv >> 6) & 3u);
            buf_ref[i].raw[0x1D] = static_cast<uint8_t>((rv >> 8) & 0xFFu);
            buf_ref[i].raw[0x1E] = static_cast<uint8_t>((rv >> 16) & 3u);
            buf_ref[i].raw[0x1F] = static_cast<uint8_t>(i & 0xFF);
            buf_opt[i] = buf_ref[i];
        }
        SupplyHeapView h_ref{buf_ref, 128, sz};
        SupplyHeapView h_opt{buf_opt, 128, sz};
        for (int32_t idx = (sz / 2); idx >= 0; --idx) {
            if (idx < sz) {
                vanilla_sift_down(&h_ref, idx);
                DetourSupplyHeapSiftDown(&h_opt, idx);
                if (std::memcmp(buf_ref, buf_opt, static_cast<size_t>(sz) * sizeof(SupplyNode)) != 0) {
                    printf("[FAIL] SupplyHeapSiftDown mismatch (iter=%d sz=%d idx=%d)\n", iter, sz, idx);
                    return false;
                }
            }
        }
    }

    {
        constexpr int32_t kCountries = 150;
        constexpr int32_t kRegions   = 12;
        constexpr int32_t kMaxWings  = 8;
        constexpr int32_t kMaxTargs  = 10;

        struct FakeOwner { uint8_t pad[0x60]; int32_t id; };
        FakeOwner owners[kCountries]{};
        for (int32_t c = 0; c < kCountries; ++c) owners[c].id = c;

        struct FakeWingStorage {
            uint8_t body[0x70]{};
            uint64_t targets[kMaxTargs]{};
        };
        struct FakeRegionStorage {
            uint8_t body[0xF0]{};
            const uint8_t* wing_ptrs[kMaxWings]{};
            FakeWingStorage wings[kMaxWings]{};
            uint8_t cdata_ref[kCountries * 0xA0]{};
            uint8_t cdata_opt[kCountries * 0xA0]{};
        };

        auto* regs = new FakeRegionStorage[kRegions]{};
        const uint8_t* reg_ptrs[kRegions]{};

        for (int32_t r = 0; r < kRegions; ++r) {
            reg_ptrs[r] = regs[r].body;
            for (int32_t c = 0; c < kCountries; ++c) {
                const uint8_t init_flag = ((next_rng(rng) & 15u) == 0u) ? 1u : 0u;
                regs[r].cdata_ref[c * 0xA0 + 0x9A] = init_flag;
                regs[r].cdata_opt[c * 0xA0 + 0x9A] = init_flag;
            }
            const int32_t wcnt = (r == 0 || r == 5) ? 0 : static_cast<int32_t>(1 + (next_rng(rng) % kMaxWings));
            *reinterpret_cast<const uint8_t***>(regs[r].body + 0xB0) = regs[r].wing_ptrs;
            *reinterpret_cast<int32_t*>(regs[r].body + 0xBC) = wcnt;
            for (int32_t w = 0; w < wcnt; ++w) {
                regs[r].wing_ptrs[w] = regs[r].wings[w].body;
                const int32_t sz14 = ((next_rng(rng) & 3u) == 0u) ? 0 : 100;
                const uint8_t fl12 = static_cast<uint8_t>(next_rng(rng) & 1u);
                const int32_t own  = static_cast<int32_t>(next_rng(rng) % kCountries);
                const int32_t tcnt = static_cast<int32_t>(next_rng(rng) % (kMaxTargs + 1));
                regs[r].wings[w].body[0x12] = fl12;
                *reinterpret_cast<int32_t*>(regs[r].wings[w].body + 0x14) = sz14;
                *reinterpret_cast<const uint8_t**>(regs[r].wings[w].body + 0x30) =
                    reinterpret_cast<const uint8_t*>(&owners[own]);
                *reinterpret_cast<uint64_t**>(regs[r].wings[w].body + 0x58) = regs[r].wings[w].targets;
                *reinterpret_cast<int32_t*>(regs[r].wings[w].body + 0x64) = tcnt;
                for (int32_t t = 0; t < tcnt; ++t) {
                    const int32_t tc = static_cast<int32_t>(next_rng(rng) % kCountries);
                    *reinterpret_cast<int32_t*>(&regs[r].wings[w].targets[t]) = tc;
                }
            }
        }

        for (int32_t r = 0; r < kRegions; ++r) {
            *reinterpret_cast<uint8_t**>(regs[r].body + 0xE0) = regs[r].cdata_ref;
        }
        for (int32_t c = 0; c < kCountries; ++c) {
            for (int32_t r = 0; r < kRegions; ++r) {
                if (regs[r].cdata_ref[c * 0xA0 + 0x9A] != 0) continue;
                const int32_t wcnt = *reinterpret_cast<const int32_t*>(regs[r].body + 0xBC);
                bool done_region = false;
                for (int32_t w = 0; w < wcnt && !done_region; ++w) {
                    const uint8_t* wing = regs[r].wing_ptrs[w];
                    if (*reinterpret_cast<const int32_t*>(wing + 0x14) == 0) continue;
                    const int32_t tcnt = *reinterpret_cast<const int32_t*>(wing + 0x64);
                    const uint8_t* tdata = *reinterpret_cast<const uint8_t* const*>(wing + 0x58);
                    for (int32_t t = 0; t < tcnt; ++t) {
                        const int32_t tc = *reinterpret_cast<const int32_t*>(tdata + t * 8);
                        if (tc == c) {
                            const uint8_t* ownp = *reinterpret_cast<const uint8_t* const*>(wing + 0x30);
                            if (*reinterpret_cast<const int32_t*>(ownp + 0x60) != c) {
                                regs[r].cdata_ref[c * 0xA0 + 0x9A] = static_cast<uint8_t>((~wing[0x12]) & 1u);
                                done_region = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        for (int32_t r = 0; r < kRegions; ++r) {
            *reinterpret_cast<uint8_t**>(regs[r].body + 0xE0) = regs[r].cdata_opt;
        }
        uint8_t reg_arr_struct[0x18]{};
        *reinterpret_cast<const uint8_t***>(reg_arr_struct + 0x00) = reg_ptrs;
        *reinterpret_cast<int32_t*>(reg_arr_struct + 0x0C) = kRegions;
        const uint8_t* reg_arr_ptr = reg_arr_struct;

        alignas(64) uint8_t state_buf[0x40]{};
        *reinterpret_cast<int32_t*>(state_buf + 0x00) = 0;
        *reinterpret_cast<int32_t*>(state_buf + 0x18) = kCountries;
        *reinterpret_cast<int32_t*>(state_buf + 0x20) = 73;
        *reinterpret_cast<const uint8_t***>(state_buf + 0x28) = &reg_arr_ptr;

        uint8_t func_obj[0x18]{};
        *reinterpret_cast<uint8_t**>(func_obj + 0x08) = state_buf;

        DetourStrategicAirHourlyUpdate(func_obj);

        bool air_ok = true;
        for (int32_t r = 0; r < kRegions; ++r) {
            if (std::memcmp(regs[r].cdata_ref, regs[r].cdata_opt, sizeof(regs[r].cdata_ref)) != 0) {
                printf("[FAIL] StrategicAir S-FOLD mismatch in region %d\n", r);
                air_ok = false;
                break;
            }
        }
        delete[] regs;
        if (!air_ok) return false;
    }

    printf("[PASS] SimAccel supply/air unit tests (500x SupplyHeap Floyd-Sift, StrategicAir S-FOLD)\n");

    auto vanilla_sift_down2 = [](SupplyHeapView* heap, int32_t cur) {
        while (true) {
            const int32_t left = cur * 2 + 1;
            const int32_t right = left + 1;
            if (right < heap->size) {
                if (SupplyNodePrior2(&heap->data[cur], &heap->data[left]) &&
                    SupplyNodePrior2(&heap->data[cur], &heap->data[right])) {
                    break;
                }
                const int32_t best = SupplyNodePrior2(&heap->data[left], &heap->data[right]) ? left : right;
                std::swap(heap->data[cur], heap->data[best]);
                cur = best;
            } else {
                if (left < heap->size && !SupplyNodePrior2(&heap->data[cur], &heap->data[left])) {
                    std::swap(heap->data[cur], heap->data[left]);
                }
                break;
            }
        }
    };
    for (int iter = 0; iter < 500; ++iter) {
        const int32_t sz = test_sizes[iter % (sizeof(test_sizes) / sizeof(test_sizes[0]))];
        SupplyNode buf_ref[128]{};
        SupplyNode buf_opt[128]{};
        for (int32_t i = 0; i < sz; ++i) {
            const uint64_t rv = next_rng(rng);
            *reinterpret_cast<int64_t*>(buf_ref[i].raw + 0x00) = static_cast<int64_t>((rv & 3u) - 1);
            *reinterpret_cast<int64_t*>(buf_ref[i].raw + 0x08) = static_cast<int64_t>(((rv >> 2) & 3u) - 1);
            *reinterpret_cast<uint64_t*>(buf_ref[i].raw + 0x10) = static_cast<uint64_t>(i);
            *reinterpret_cast<uint16_t*>(buf_ref[i].raw + 0x18) = static_cast<uint16_t>((rv >> 4) & 3u);
            buf_ref[i].raw[0x1C] = static_cast<uint8_t>((rv >> 6) & 3u);
            buf_ref[i].raw[0x1D] = static_cast<uint8_t>((rv >> 8) & 0xFFu);
            buf_ref[i].raw[0x1E] = static_cast<uint8_t>((rv >> 16) & 3u);
            buf_ref[i].raw[0x1F] = static_cast<uint8_t>(i & 0xFF);
            buf_opt[i] = buf_ref[i];
        }
        SupplyHeapView h_ref{buf_ref, 128, sz};
        SupplyHeapView h_opt{buf_opt, 128, sz};
        for (int32_t idx = (sz / 2); idx >= 0; --idx) {
            if (idx < sz) {
                vanilla_sift_down2(&h_ref, idx);
                DetourSupplyHeapSiftDown2(&h_opt, idx);
                if (std::memcmp(buf_ref, buf_opt, static_cast<size_t>(sz) * sizeof(SupplyNode)) != 0) {
                    printf("[FAIL] SupplyHeapSiftDown2 mismatch (iter=%d sz=%d idx=%d)\n", iter, sz, idx);
                    return false;
                }
            }
        }
    }

    {
        uint32_t tag_to_idx[16]{0, 5, 2, 7, 1, 3, 4, 6};
        void* fake_countries[16]{};
        for (int i = 0; i < 8; ++i) fake_countries[i] = reinterpret_cast<void*>(0x10000ULL + i * 0x100ULL);
        alignas(64) uint8_t fake_gs[0x400]{};
        *reinterpret_cast<uint32_t**>(fake_gs + 0x340) = tag_to_idx;
        *reinterpret_cast<void***>(fake_gs + 0x310)    = fake_countries;
        const uint8_t* gs_ptr = fake_gs;
        g_gamestate_slot    = &gs_ptr;
        g_off_gs_tag_to_idx = 0x340u;
        g_off_gs_countries  = 0x310u;

        uint32_t t0 = 0, t2 = 2, t3 = 3;
        if (DetourTagGetIndex(&t2) != 2u || DetourTagGetIndex(&t3) != 7u) return false;
        if (DetourTagGetCountry(&t0) != fake_countries[0]) return false;
        if (DetourTagGetCountry(&t3) != fake_countries[7]) return false;

        alignas(64) uint8_t fake_ti[0x110]{};
        void* ti_arr[8]{nullptr, reinterpret_cast<void*>(0xBEEF), reinterpret_cast<void*>(0xCAFE)};
        *reinterpret_cast<void***>(fake_ti + 0xF0) = ti_arr;
        *reinterpret_cast<int32_t*>(fake_ti + 0xFC) = 0;
        uint8_t fake_key[16]{};
        *reinterpret_cast<int32_t*>(fake_key + 4) = 2;
        void* out_ti = reinterpret_cast<void*>(0xDEAD);
        DetourGetCachedTradeInfluence(fake_ti, &out_ti, fake_key);
        if (out_ti != nullptr) return false;
        *reinterpret_cast<int32_t*>(fake_ti + 0xFC) = 3;
        DetourGetCachedTradeInfluence(fake_ti, &out_ti, fake_key);
        if (out_ti != reinterpret_cast<void*>(0xCAFE)) return false;

        alignas(64) uint8_t ent_a[0x40]{}, ent_b[0x40]{}, ent_c[0x40]{};
        *reinterpret_cast<uint32_t*>(ent_a) = 1;
        *reinterpret_cast<uint32_t*>(ent_b) = 2;
        *reinterpret_cast<uint32_t*>(ent_c) = 3;

        alignas(64) uint8_t cont[0x100]{};
        void* dense[8]{ent_a, ent_b, ent_c};
        int32_t imap[16]{-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
        imap[5] = 0; imap[2] = 1; imap[7] = 2;
        *reinterpret_cast<void***>(cont + 0xC8) = dense;
        *reinterpret_cast<int32_t*>(cont + 0xD4) = 3;
        *reinterpret_cast<int32_t**>(cont + 0xE0) = imap;
        *reinterpret_cast<int32_t*>(cont + 0xEC) = 16;

        uint8_t* cont_list[1]{cont};
        *reinterpret_cast<uint8_t***>(ent_b + 0x20) = cont_list;
        *reinterpret_cast<int32_t*>(ent_b + 0x2C) = 1;
        *reinterpret_cast<int32_t*>(ent_b + 0x14) = 1;

        DetourSparseRemoveAll(ent_b);
        if (*reinterpret_cast<int32_t*>(ent_b + 0x2C) != 0 || *reinterpret_cast<int32_t*>(ent_b + 0x14) != 0) return false;
        if (*reinterpret_cast<int32_t*>(cont + 0xD4) != 2) return false;
        if (dense[0] != ent_a || dense[1] != ent_c) return false;
        if (imap[2] != -1 || imap[7] != 1 || imap[5] != 0) return false;

        uint8_t fake_var_obj[0x40]{};
        std::memcpy(fake_var_obj + 0x10, &rmap, sizeof(rmap));
        TryEmplaceResult tres{};
        DetourVarMapTryEmplace(&rmap, &tres, h1, &k1, nullptr);
        if (tres.bucket != b1 || tres.inserted != 0) return false;
        int64_t* vp = DetourVarMapGetOrIns(fake_var_obj, &k2, 0);
        if (vp != reinterpret_cast<int64_t*>(b2 + 0x28) || *vp != 67890) return false;
    }

    printf("[PASS] SimAccel sparse/varmap unit tests (500x SupplySift2, SparseSet O(1), VarMapWrite, LeafFastpaths)\n");

    {
        uint8_t fake_sv[0x50]{};
        fake_sv[9] = 1;
        *reinterpret_cast<int64_t*>(fake_sv + 0x40) = 987654321LL;
        int64_t out_sv = 0;
        if (DetourScriptValEval(fake_sv, &out_sv, nullptr, nullptr, 0) != &out_sv || out_sv != 987654321LL) {
            return false;
        }

        int32_t sl_map[8]{-1, 2, 0, -1, 1, -1, -1, -1};
        uint8_t sl_pool[4 * 0xD8]{};
        uint8_t sl_obj[0x30]{};
        *reinterpret_cast<int32_t**>(sl_obj + 0x00) = sl_map;
        *reinterpret_cast<uint8_t**>(sl_obj + 0x18) = sl_pool;
        if (DetourSparseIndexedLookup(sl_obj, 1) != sl_pool + 2 * 0xD8) return false;
        if (DetourSparseIndexedLookup(sl_obj, 4) != sl_pool + 1 * 0xD8) return false;

        uint32_t tag_to_idx[8]{0, 3, 5, 1, 2, 4, 6, 7};
        alignas(64) uint8_t fake_gs[0x400]{};
        *reinterpret_cast<uint32_t**>(fake_gs + 0x340) = tag_to_idx;
        const uint8_t* gs_ptr = fake_gs;
        g_gamestate_slot    = &gs_ptr;
        g_off_gs_tag_to_idx = 0x340u;

        uint8_t fake_war_active[0x60]{}; fake_war_active[0x49] = 0;
        uint8_t fake_war_ended[0x60]{};  fake_war_ended[0x49]  = 1;
        uint8_t fake_rel_a[0x300]{}; *reinterpret_cast<uint8_t**>(fake_rel_a + 0x2E8) = fake_war_active;
        uint8_t fake_rel_b[0x300]{}; *reinterpret_cast<uint8_t**>(fake_rel_b + 0x2E8) = fake_war_ended;
        const uint8_t* rel_ptrs[8]{nullptr, nullptr, nullptr, nullptr, nullptr, fake_rel_a, fake_rel_b, nullptr};
        uint8_t fake_diplo[0x18]{}; *reinterpret_cast<const uint8_t***>(fake_diplo + 8) = rel_ptrs;
        auto* fake_ctry = new uint8_t[0x1000]{};
        *reinterpret_cast<int32_t*>(fake_ctry + 8) = 1;
        *reinterpret_cast<uint8_t**>(fake_ctry + 0xF88) = fake_diplo;

        uint32_t other_same[2]{1, 3};
        uint32_t other_war[2]{2, 5};
        uint32_t other_ended[2]{6, 6};
        bool war_ok = (DetourIsAtWarWith(fake_ctry, other_same) == 0) &&
                      (DetourIsAtWarWith(fake_ctry, other_war) == 1) &&
                      (DetourIsAtWarWith(fake_ctry, other_ended) == 0);
        delete[] fake_ctry;
        if (!war_ok) return false;

        constexpr int32_t kProvs = 200;
        for (int mode = 0; mode < 2; ++mode) {
            auto* cam_base = new uint8_t[0x800]{};
            cam_base[0x6F8] = static_cast<uint8_t>(mode);
            cam_base[0x670] = 1;
            cam_base[0x671] = 1;
            const int32_t cam_offs[3] = {0x10, 0x230, 0x450};
            for (int c = 0; c < 3; ++c) {
                uint8_t* cp = cam_base + cam_offs[c];
                *reinterpret_cast<float*>(cp + 0x180) = static_cast<float>((c - 1) * 800 + 250);
                *reinterpret_cast<float*>(cp + 0x184) = 120.0f + c * 15.0f;
                *reinterpret_cast<float*>(cp + 0x188) = 300.0f - c * 40.0f;
                auto* pl = reinterpret_cast<float*>(cp + 0x1B8);
                for (int p = 0; p < 4; ++p) {
                    const uint64_t r1 = next_rng(rng);
                    pl[p * 4 + 0] = static_cast<float>(static_cast<int32_t>(r1 & 7) - 3) * 0.25f;
                    pl[p * 4 + 1] = static_cast<float>(static_cast<int32_t>((r1 >> 3) & 7) - 3) * 0.1f;
                    pl[p * 4 + 2] = static_cast<float>(static_cast<int32_t>((r1 >> 6) & 7) - 3) * 0.25f;
                    pl[p * 4 + 3] = static_cast<float>(static_cast<int32_t>((r1 >> 9) & 127) - 64);
                }
            }

            auto* prov_storage = new uint8_t[kProvs * 0x1780]{};
            auto* bnd_storage  = new uint8_t[kProvs * 0xD0]{};
            const uint8_t* prov_ptrs[kProvs]{};
            const uint8_t* bnd_ptrs[kProvs]{};
            uint8_t flags_ref[kProvs]{}, flags_opt[kProvs]{};

            for (int i = 0; i < kProvs; ++i) {
                prov_ptrs[i] = prov_storage + i * 0x1780;
                bnd_ptrs[i]  = bnd_storage + i * 0xD0;
                prov_storage[i * 0x1780 + 0x1761] = ((next_rng(rng) & 7u) == 0u) ? 2u : 0u;
                flags_ref[i] = flags_opt[i] = static_cast<uint8_t>(next_rng(rng) & 1u);
                const uint64_t rb = next_rng(rng);
                *reinterpret_cast<int32_t*>(bnd_storage + i * 0xD0 + 0x88) = static_cast<int32_t>((rb & 255) - 128);
                *reinterpret_cast<int32_t*>(bnd_storage + i * 0xD0 + 0x8C) = static_cast<int32_t>(((rb >> 8) & 255) - 128);
                *reinterpret_cast<int32_t*>(bnd_storage + i * 0xD0 + 0x90) = static_cast<int32_t>(1 + ((rb >> 16) & 63));
                *reinterpret_cast<int32_t*>(bnd_storage + i * 0xD0 + 0x94) = static_cast<int32_t>(1 + ((rb >> 22) & 63));
                *reinterpret_cast<int32_t*>(bnd_storage + i * 0xD0 + 0xB8) = static_cast<int32_t>((rb >> 28) & 511);
                *reinterpret_cast<int32_t*>(bnd_storage + i * 0xD0 + 0xBC) = static_cast<int32_t>((rb >> 37) & 511);
            }

            FrustumVisEntry vis_ref[kProvs]{}, vis_opt[kProvs]{};
            int32_t ext_ref[kProvs]{}, ext_opt[kProvs]{};
            LONG vcnt_ref = 0, ecnt_ref = 0, vcnt_opt = 0, ecnt_opt = 0;

            for (int i = 0; i < kProvs; ++i) {
                const uint8_t* bnd = bnd_ptrs[i];
                const int32_t min_x = *reinterpret_cast<const int32_t*>(bnd + 0x88);
                const int32_t min_z = *reinterpret_cast<const int32_t*>(bnd + 0x8C);
                const int32_t max_x = min_x + *reinterpret_cast<const int32_t*>(bnd + 0x90);
                const int32_t max_z = min_z + *reinterpret_cast<const int32_t*>(bnd + 0x94);
                const float cx = static_cast<float>(*reinterpret_cast<const int32_t*>(bnd + 0xB8));
                const float cz = static_cast<float>(*reinterpret_cast<const int32_t*>(bnd + 0xBC));

                const uint8_t* best_cam = cam_base + 0x10;
                int32_t best_idx = 0;
                bool vis = false;
                float best_d = -1.0f;

                for (int c = 0; c < 3; ++c) {
                    if (c == 1 && (cam_base[0x6F8] == 0 || cam_base[0x670] == 0)) continue;
                    if (c == 2 && (cam_base[0x6F8] == 0 || cam_base[0x671] == 0)) break;
                    const uint8_t* cp = cam_base + cam_offs[c];
                    const float dx = *reinterpret_cast<const float*>(cp + 0x180) - cx;
                    const float dy = (*reinterpret_cast<const float*>(cp + 0x184) - 9.5f) * 0.5f;
                    const float dz = *reinterpret_cast<const float*>(cp + 0x188) - cz;
                    const float dsq = (dy * dy + dx * dx) + dz * dz;
                    const auto* pl = reinterpret_cast<const float*>(cp + 0x1B8);
                    bool culled = false;
                    for (int p = 0; p < 4; ++p) {
                        const float nx = pl[p * 4 + 0], ny = pl[p * 4 + 1], nz = pl[p * 4 + 2], d = pl[p * 4 + 3];
                        const float px = (nx > 0.0f) ? static_cast<float>(min_x) : static_cast<float>(max_x);
                        const float py = (ny > 0.0f) ? 0.0f : 70.0f;
                        const float pz = (nz > 0.0f) ? static_cast<float>(min_z) : static_cast<float>(max_z);
                        if (((px * nx + py * ny) + pz * nz) + d > 0.0f) { culled = true; break; }
                    }
                    if (!culled) {
                        if (!vis || best_d > dsq) { best_cam = cp; vis = true; best_idx = c; best_d = dsq; }
                    } else if (0.0f > best_d) {
                        best_d = dsq;
                    }
                }
                const bool fl2 = (prov_ptrs[i][0x1761] & 2u) != 0;
                flags_ref[i] = static_cast<uint8_t>(flags_ref[i] | (vis ? 2u : 0u) | (1u << (best_idx + 2)));
                if (vis || fl2) {
                    vis_ref[vcnt_ref++] = {i, 0, best_cam};
                    if (!vis) ext_ref[ecnt_ref++] = i;
                }
            }

            uint8_t r9_buf[0x80]{};
            *reinterpret_cast<const uint8_t**>(r9_buf + 0x20) = cam_base;
            *reinterpret_cast<const uint8_t***>(r9_buf + 0x68) = prov_ptrs;
            const uint8_t* const* bnd_ptr_ref = bnd_ptrs;
            uint8_t* fl_ptr_ref = flags_opt;
            FrustumVisEntry* vl_ptr_ref = vis_opt;
            int32_t* el_ptr_ref = ext_opt;

            uint8_t ctx_buf[0x40]{};
            *reinterpret_cast<uint8_t**>(ctx_buf + 0x00) = r9_buf;
            *reinterpret_cast<const uint8_t* const***>(ctx_buf + 0x08) = &bnd_ptr_ref;
            *reinterpret_cast<uint8_t***>(ctx_buf + 0x10) = &fl_ptr_ref;
            *reinterpret_cast<volatile LONG**>(ctx_buf + 0x18) = &vcnt_opt;
            *reinterpret_cast<FrustumVisEntry***>(ctx_buf + 0x20) = &vl_ptr_ref;
            *reinterpret_cast<volatile LONG**>(ctx_buf + 0x28) = &ecnt_opt;
            *reinterpret_cast<int32_t***>(ctx_buf + 0x30) = &el_ptr_ref;

            int32_t rng_arg[2]{0, kProvs};
            DetourFrustumCullRange(ctx_buf, rng_arg);

            bool ok = (vcnt_ref == vcnt_opt) && (ecnt_ref == ecnt_opt) &&
                      (std::memcmp(flags_ref, flags_opt, kProvs) == 0) &&
                      (std::memcmp(ext_ref, ext_opt, static_cast<size_t>(ecnt_ref) * sizeof(int32_t)) == 0);
            for (LONG k = 0; ok && k < vcnt_ref; ++k) {
                if (vis_ref[k].prov_idx != vis_opt[k].prov_idx || vis_ref[k].cam_ptr != vis_opt[k].cam_ptr) ok = false;
            }
            delete[] cam_base;
            delete[] prov_storage;
            delete[] bnd_storage;
            if (!ok) {
                printf("[FAIL] FrustumCullRange SSE2 mismatch (mode=%d vcnt=%ld/%ld ecnt=%ld/%ld)\n",
                       mode, vcnt_ref, vcnt_opt, ecnt_ref, ecnt_opt);
                return false;
            }
        }
    }

    printf("[PASS] SimAccel frustum/script unit tests (200x 1/3-Cam SSE2 FrustumCull, ScriptConst, SparseLookup, IsAtWar)\n");

    {
        int64_t ga = 0, gb = 0, gc = 0;
        g_gauss_a_ptr = &ga; g_gauss_b_ptr = &gb; g_gauss_c_ptr = &gc;
        for (int iter = 0; iter < 2000; ++iter) {
            const uint64_t r1 = next_rng(rng);
            ga = ((r1 & 7u) == 0u) ? static_cast<int64_t>((r1 >> 3) & 0xFFFF) : 0;
            gb = static_cast<int64_t>((r1 >> 10) & 0x1FFFF);
            gc = static_cast<int64_t>((r1 >> 27) & 0x7FFFF);
            const int64_t arg = ((r1 >> 46) & 3u) == 0u ? -100000LL
                              : static_cast<int64_t>((r1 >> 48) * 137LL);

            int64_t ref_val = 0;
            if (arg < 0 && ga > 0) {
                ref_val = ga;
            } else {
                int64_t cap = 1000000LL;
                if (gb != 0) {
                    const int64_t q = (gc * 100000LL) / gb;
                    if (q < cap) cap = q;
                }
                int64_t rem = (arg >= 0) ? arg : cap;
                int64_t rt  = gc;
                while (rem > 0 && rt > 0) {
                    const int64_t ch = (static_cast<uint64_t>(rem) < 100000ULL) ? rem : 100000LL;
                    rem -= 100000LL;
                    ref_val += (ch * rt) / 100000LL;
                    rt -= gb;
                }
            }
            int64_t opt_val = 0;
            DetourGaussSeries(&opt_val, arg);
            if (opt_val != ref_val) {
                printf("[FAIL] GaussSeries mismatch iter=%d arg=%lld gb=%lld gc=%lld ref=%lld opt=%lld\n",
                       iter, static_cast<long long>(arg), static_cast<long long>(gb),
                       static_cast<long long>(gc), static_cast<long long>(ref_val),
                       static_cast<long long>(opt_val));
                return false;
            }
        }

        uint32_t t2i[8]{0, 2, 1, 3, 4, 5, 6, 7};
        int64_t ti_vals[8]{0, 50000, -100, 0};
        alignas(64) uint8_t fake_owner[0x120]{};
        *reinterpret_cast<int64_t**>(fake_owner + 0xF0) = ti_vals;
        *reinterpret_cast<int32_t*>(fake_owner + 0xFC)  = 4;
        const uint8_t* ctry_ptrs[8]{fake_owner, fake_owner, fake_owner, fake_owner};
        alignas(64) uint8_t fake_gs5[0x400]{};
        *reinterpret_cast<uint32_t**>(fake_gs5 + 0x340)       = t2i;
        *reinterpret_cast<const uint8_t***>(fake_gs5 + 0x310) = ctry_ptrs;
        const uint8_t* gs5_ptr = fake_gs5;
        g_gamestate_slot    = &gs5_ptr;
        g_off_gs_tag_to_idx = 0x340u;
        g_off_gs_countries  = 0x310u;

        alignas(64) uint8_t tgt_tag[0x10]{}; *reinterpret_cast<int32_t*>(tgt_tag + 8) = 2;
        alignas(64) uint8_t tgt_obj[0x300]{}; *reinterpret_cast<uint8_t**>(tgt_obj + 0x2D0) = tgt_tag;
        auto* rel = new uint8_t[0x320]{};
        *reinterpret_cast<int32_t*>(rel + 0x50) = 1;
        *reinterpret_cast<uint8_t**>(rel + 0x1F0) = tgt_obj;
        bool rt_ok = (DetourRelCanTrade(rel) == 1u);
        *reinterpret_cast<int64_t*>(rel + 0x260) = 1;
        rt_ok = rt_ok && (DetourRelCanTrade(rel) == 0u);
        *reinterpret_cast<int64_t*>(rel + 0x260) = 0;
        *reinterpret_cast<int64_t*>(rel + 0x268) = 1;
        rt_ok = rt_ok && (DetourRelCanTrade(rel) == 0u);
        delete[] rel;
        if (!rt_ok) return false;

        alignas(64) uint8_t rh_b[16 * 0x18]{};
        RobinHoodMap24 rh24{0, rh_b, 0, 7, 4, {0,0,0}, 0.75f};
        int32_t rk = 42;
        uint64_t rv_in = 0x123456789ULL;
        TryEmplaceResult rres{};
        DetourRH24TryEmplace(&rh24, &rres, 0x3u, &rk, &rv_in);
        if (rres.inserted != 1 || rh24.size != 1 || *reinterpret_cast<uint64_t*>(rres.bucket + 0x10) != rv_in) return false;
        uint64_t rv_in2 = 0x999ULL;
        DetourRH24TryEmplace(&rh24, &rres, 0x3u, &rk, &rv_in2);
        if (rres.inserted != 0 || rh24.size != 1 || *reinterpret_cast<uint64_t*>(rres.bucket + 0x10) != rv_in) return false;

        int32_t a4_buf[8]{};
        PdxArray4 a4{a4_buf, 8, 0, nullptr};
        int32_t v4 = 777;
        if (DetourArr4PushBack(&a4, &v4) != &a4_buf[0] || a4.size != 1 || a4_buf[0] != 777) return false;
    }

    printf("[PASS] SimAccel gauss/trade/rh24 unit tests (2000x GaussSeries O(1), RelCanTrade, RH24, Arr4Push)\n");

    {
        static uint32_t s_mock_del_cnt = 0;
        static size_t   s_mock_del_sz  = 0;
        s_mock_del_cnt = 0;
        s_mock_del_sz  = 0;
        g_hoi4_op_delete = [](void* p, size_t sz) noexcept {
            ++s_mock_del_cnt;
            s_mock_del_sz = sz;
            std::free(p);
        };
        for (int mode = 0; mode < 3; ++mode) {
            Tree48Node head{};
            head.left = &head; head.parent = &head; head.right = &head; head.isnil = 1;
            Tree48 tree{&head, 0};
            const int n = (mode == 2) ? 160 : 80;
            std::vector<Tree48Node*> nodes;
            nodes.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                auto* nd = reinterpret_cast<Tree48Node*>((mode == 0) ? mi_malloc(0x30) : std::malloc(0x30));
                nd->left = &head; nd->parent = &head; nd->right = &head; nd->color = 0; nd->isnil = 0;
                nodes.push_back(nd);
            }
            if (mode == 2) {
                head.parent = nodes[0];
                for (int i = 0; i + 1 < n; ++i) {
                    nodes[static_cast<size_t>(i)]->right = nodes[static_cast<size_t>(i + 1)];
                }
            } else {
                head.parent = nodes[0];
                for (int i = 0; i < n; ++i) {
                    const int l = 2 * i + 1, r = 2 * i + 2;
                    if (l < n) nodes[static_cast<size_t>(i)]->left  = nodes[static_cast<size_t>(l)];
                    if (r < n) nodes[static_cast<size_t>(i)]->right = nodes[static_cast<size_t>(r)];
                }
            }
            tree.size = static_cast<uint64_t>(n);
            const uint32_t before = s_mock_del_cnt;
            DetourTree48Clear(&tree);
            if (tree.size != 0 || head.parent != &head || head.left != &head || head.right != &head) {
                printf("[FAIL] Tree48Clear sentinel/size mismatch mode=%d\n", mode);
                return false;
            }
            if (mode != 0 && (s_mock_del_cnt - before != static_cast<uint32_t>(n) || s_mock_del_sz != 0x30u)) {
                printf("[FAIL] Tree48Clear free count mismatch mode=%d got=%u exp=%d\n",
                       mode, s_mock_del_cnt - before, n);
                return false;
            }
        }

        uint32_t t2i6[32]{};
        for (uint32_t i = 0; i < 32; ++i) t2i6[i] = i * 3u + 1u;
        alignas(64) uint8_t fake_gs6[0x400]{};
        *reinterpret_cast<uint32_t**>(fake_gs6 + 0x340) = t2i6;
        const uint8_t* gs6_ptr = fake_gs6;
        g_gamestate_slot    = &gs6_ptr;
        g_off_gs_tag_to_idx = 0x340u;
        int64_t motor_scale = 250000LL;
        g_supply_motor_scale = &motor_scale;

        for (int iter = 0; iter < 500; ++iter) {
            const uint64_t r = next_rng(rng);
            const int32_t cnt = static_cast<int32_t>(r % 38u);
            motor_scale = static_cast<int64_t>(static_cast<int32_t>((r >> 8) & 0xFFFFF) - 500000);
            uint8_t pairs[38 * 8]{};
            for (int32_t i = 0; i < cnt; ++i) {
                const uint64_t rv = next_rng(rng);
                *reinterpret_cast<uint32_t*>(pairs + i * 8) = t2i6[rv & 31u];
                pairs[i * 8 + 4] = static_cast<uint8_t>((rv >> 5) % 3u);
            }
            alignas(16) uint8_t arr_hdr[16]{};
            *reinterpret_cast<uint8_t**>(arr_hdr)     = pairs;
            *reinterpret_cast<int32_t*>(arr_hdr + 12) = cnt;
            const uint32_t tag_raw = static_cast<uint32_t>((r >> 28) & 31u);
            const uint8_t  def_m   = static_cast<uint8_t>((r >> 33) % 3u);

            const uint32_t key = (tag_raw == 0) ? 0u : t2i6[tag_raw];
            uint8_t ref_m = def_m;
            bool found = false;
            for (int32_t i = 0; i < cnt; ++i) {
                if (*reinterpret_cast<const uint32_t*>(pairs + i * 8) == key) { found = true; break; }
            }
            if (found) {
                for (int32_t i = 0; i < cnt; ++i) {
                    if (*reinterpret_cast<const uint32_t*>(pairs + i * 8) == key) { ref_m = pairs[i * 8 + 4]; break; }
                }
            }
            const int64_t ref_fac = (ref_m == 1u) ? 50000LL : ((ref_m == 2u) ? 100000LL : 0LL);
            const int64_t ref_out = (ref_fac * motor_scale) / 100000LL;
            int64_t opt_out = -999999;
            DetourSupplyMotorFactor(arr_hdr, &opt_out, tag_raw, def_m);
            if (opt_out != ref_out) {
                printf("[FAIL] SupplyMotorFactor mismatch iter=%d cnt=%d ref=%lld opt=%lld\n",
                       iter, cnt, static_cast<long long>(ref_out), static_cast<long long>(opt_out));
                return false;
            }
        }

        static uint32_t s_sf_set = 0, s_sf_des = 0;
        static double s_sf_cur = 0.0, s_sf_dur = 0.0;
        s_sf_set = 0; s_sf_des = 0;
        g_sound_set_flag  = [](uint8_t* p, uint8_t f) noexcept { ++s_sf_set; p[0xE8] = f; };
        g_sound_get_inner = [](void*, double* out_d) noexcept -> double { *out_d = s_sf_dur; return s_sf_cur; };
        g_sound_destroy   = [](uint8_t*) noexcept { ++s_sf_des; };

        alignas(16) uint8_t sf_obj[0x20]{};
        alignas(16) uint8_t sf_p[0x100]{};
        alignas(16) uint8_t sf_r8[0x80]{};
        alignas(16) uint8_t sf_rax[0x20]{};
        int dummy70 = 1;
        *reinterpret_cast<int32_t*>(sf_rax + 8) = 0x180;
        *reinterpret_cast<uint8_t**>(sf_r8 + 0x58) = sf_rax;
        *reinterpret_cast<void**>(sf_r8 + 0x70)    = &dummy70;
        *reinterpret_cast<uint8_t**>(sf_p + 0x50)  = sf_r8;
        *reinterpret_cast<void**>(sf_p + 0x48)     = &dummy70;
        *reinterpret_cast<uint8_t**>(sf_obj + 0x10) = sf_p;
        sf_obj[8] = 1;
        sf_p[0xE8] = 1;
        DetourSoundFadeUpdate(sf_obj, 0);
        if (sf_p[0xE8] != 0 || s_sf_set != 0 || s_sf_des != 0) return false;
        s_sf_cur = 1.0; s_sf_dur = 2.0;
        DetourSoundFadeUpdate(sf_obj, 1);
        if (sf_p[0xE8] != 1 || s_sf_des != 0 || *reinterpret_cast<void**>(sf_obj + 0x10) != sf_p) return false;
        const double qnan = std::strtod("NAN", nullptr);
        s_sf_cur = qnan; s_sf_dur = 1.0;
        DetourSoundFadeUpdate(sf_obj, 1);
        if (s_sf_des != 0) return false;
        s_sf_cur = 2.5; s_sf_dur = 2.0;
        DetourSoundFadeUpdate(sf_obj, 1);
        if (s_sf_des != 1 || *reinterpret_cast<void**>(sf_obj + 0x10) != nullptr) return false;

        g_mod_def_db_slot  = &db_ptr;
        g_dlc_mask_fn_slot = &dlc_fn;
        std::memset(g_mod_flags, 0, 64);
        ModEntry m_disabled[1]{{3u, 0u, 100}};
        ModEntry m_active[1]{{4u, 0u, 100}};
        alignas(64) uint8_t obj_a[0x360]{}, obj_b[0x360]{};
        *reinterpret_cast<uint64_t*>(obj_a + 0x338) = 1;
        *reinterpret_cast<ModEntry**>(obj_a + 0x130) = m_disabled;
        *reinterpret_cast<int32_t*>(obj_a + 0x13C)   = 1;
        *reinterpret_cast<uint64_t*>(obj_b + 0x338) = 1;
        *reinterpret_cast<ModEntry**>(obj_b + 0x130) = m_active;
        *reinterpret_cast<int32_t*>(obj_b + 0x13C)   = 1;
        alignas(64) uint8_t unit_a[0x200]{}, unit_b[0x200]{};
        *reinterpret_cast<uint8_t**>(unit_a + 0x1E0) = obj_a;
        *reinterpret_cast<uint8_t**>(unit_b + 0x1E0) = obj_b;
        const uint8_t* unit_arr[2]{unit_a, unit_b};
        alignas(64) uint8_t grp0[0x200]{};
        *reinterpret_cast<const uint8_t***>(grp0 + 0x1E0) = unit_arr;
        *reinterpret_cast<int32_t*>(grp0 + 0x1EC)         = 2;
        const uint8_t* grp_arr[1]{grp0};
        alignas(64) uint8_t cont[0x40]{};
        *reinterpret_cast<const uint8_t***>(cont + 0x18) = grp_arr;
        *reinterpret_cast<int32_t*>(cont + 0x24)         = 1;
        if (DetourUnitNeedSupplyScan(cont) != unit_b) {
            printf("[FAIL] UnitNeedSupplyScan did not skip DLC-disabled unit_a to find unit_b\n");
            return false;
        }
        if (DetourUnitNeedSupplyScan(cont) != unit_b) return false;

        alignas(64) uint8_t vm_slots[8 * 0x30]{};
        vm_slots[1 * 0x30 + 4] = 1;
        vm_slots[1 * 0x30 + 8] = 'x';
        *reinterpret_cast<uint64_t*>(vm_slots + 1 * 0x30 + 0x18) = 1;
        *reinterpret_cast<uint64_t*>(vm_slots + 1 * 0x30 + 0x20) = 15;
        vm_slots[5 * 0x30 + 4] = 2;
        void* heap_s = std::malloc(32);
        *reinterpret_cast<void**>(vm_slots + 5 * 0x30 + 8) = heap_s;
        *reinterpret_cast<uint64_t*>(vm_slots + 5 * 0x30 + 0x18) = 20;
        *reinterpret_cast<uint64_t*>(vm_slots + 5 * 0x30 + 0x20) = 31;
        alignas(16) uint8_t vm_hdr[0x30]{};
        *reinterpret_cast<uint8_t**>(vm_hdr + 0x18) = vm_slots;
        *reinterpret_cast<int32_t*>(vm_hdr + 0x20)  = 2;
        const uint32_t del_before_vm = s_mock_del_cnt;
        DetourVarMapClear(vm_hdr);
        if (*reinterpret_cast<int32_t*>(vm_hdr + 0x20) != 0 ||
            vm_slots[1 * 0x30 + 4] != 0 || vm_slots[5 * 0x30 + 4] != 0 ||
            *reinterpret_cast<uint64_t*>(vm_slots + 5 * 0x30 + 0x20) != 15u ||
            (s_mock_del_cnt - del_before_vm) != 1u) {
            printf("[FAIL] CVariableMap::Clear mismatch\n");
            return false;
        }

        alignas(64) uint8_t ref_b[48 * 0x18]{}, opt_b[48 * 0x18]{};
        static bool s_rh_overflow_hit = false;
        g_orig_rh24_try_emplace = [](RobinHoodMap24*, TryEmplaceResult* out, uint32_t, const int32_t*, const uint64_t*) noexcept -> TryEmplaceResult* {
            s_rh_overflow_hit = true;
            out->bucket = nullptr; out->inserted = 0;
            return out;
        };
        for (int trial = 0; trial < 25; ++trial) {
            std::memset(ref_b, 0, sizeof(ref_b));
            std::memset(opt_b, 0, sizeof(opt_b));
            RobinHoodMap24 m_ref{0, ref_b, 0, 15, 6, {0,0,0}, 0.85f};
            RobinHoodMap24 m_opt{0, opt_b, 0, 15, 6, {0,0,0}, 0.85f};
            for (int op = 0; op < 20; ++op) {
                const uint64_t r = next_rng(rng);
                const int32_t k = static_cast<int32_t>(r % 18u);
                const uint32_t h = static_cast<uint32_t>(k & 3);
                const uint64_t v = (r >> 8) | 1ULL;

                bool ref_overflow = false;
                TryEmplaceResult ref_res{};
                {
                    uint8_t* b = m_ref.buckets + (static_cast<int64_t>(m_ref.mask) & static_cast<int64_t>(static_cast<int32_t>(h))) * 0x18;
                    uint8_t psl = 1;
                    bool hit = false;
                    if (b[4] >= psl) {
                        do {
                            if (*reinterpret_cast<int32_t*>(b + 8) == k) {
                                ref_res.bucket = b; ref_res.inserted = 0; hit = true; break;
                            }
                            b += 0x18; ++psl;
                        } while (psl <= b[4]);
                    }
                    if (!hit) {
                        if (psl > m_ref.max_psl || static_cast<float>(m_ref.size + 1) > static_cast<float>(m_ref.mask) * m_ref.max_load) {
                            ref_overflow = true;
                        } else if (b[4] == 0) {
                            *reinterpret_cast<uint32_t*>(b) = h; b[4] = psl;
                            *reinterpret_cast<int32_t*>(b + 8) = k; *reinterpret_cast<uint64_t*>(b + 16) = v;
                            ++m_ref.size; ref_res.bucket = b; ref_res.inserted = 1;
                        } else {
                            uint8_t backup[48 * 0x18];
                            std::memcpy(backup, ref_b, sizeof(ref_b));
                            uint32_t ch = *reinterpret_cast<uint32_t*>(b);
                            uint8_t  cp = static_cast<uint8_t>(b[4] + 1u);
                            int32_t  ck = *reinterpret_cast<int32_t*>(b + 8);
                            uint64_t cv = *reinterpret_cast<uint64_t*>(b + 16);
                            *reinterpret_cast<uint32_t*>(b) = h; b[4] = psl;
                            *reinterpret_cast<int32_t*>(b + 8) = k; *reinterpret_cast<uint64_t*>(b + 16) = v;
                            uint8_t* q = b + 0x18;
                            for (;;) {
                                if (q[4] == 0) {
                                    *reinterpret_cast<uint32_t*>(q) = ch; q[4] = cp;
                                    *reinterpret_cast<int32_t*>(q + 8) = ck; *reinterpret_cast<uint64_t*>(q + 16) = cv;
                                    ++m_ref.size; ref_res.bucket = b; ref_res.inserted = 1;
                                    break;
                                }
                                if (q[4] < cp) {
                                    std::swap(ch, *reinterpret_cast<uint32_t*>(q));
                                    uint8_t qp = q[4]; q[4] = cp; cp = static_cast<uint8_t>(qp + 1u);
                                    std::swap(ck, *reinterpret_cast<int32_t*>(q + 8));
                                    std::swap(cv, *reinterpret_cast<uint64_t*>(q + 16));
                                } else {
                                    ++cp;
                                    if (cp > m_ref.max_psl) {
                                        std::memcpy(ref_b, backup, sizeof(ref_b));
                                        ref_overflow = true;
                                        break;
                                    }
                                }
                                q += 0x18;
                            }
                        }
                    }
                }

                s_rh_overflow_hit = false;
                TryEmplaceResult opt_res{};
                DetourRH24TryEmplace(&m_opt, &opt_res, h, &k, &v);
                if (s_rh_overflow_hit != ref_overflow ||
                    m_opt.size != m_ref.size ||
                    std::memcmp(opt_b, ref_b, sizeof(ref_b)) != 0 ||
                    (!ref_overflow && (opt_res.inserted != ref_res.inserted ||
                                       (opt_res.bucket - opt_b) != (ref_res.bucket - ref_b)))) {
                    printf("[FAIL] W6.6 Multi-Hop RH24 mismatch trial=%d op=%d ovf=%d/%d\n",
                           trial, op, s_rh_overflow_hit ? 1 : 0, ref_overflow ? 1 : 0);
                    return false;
                }
            }
        }

        static uint32_t s_svf_calls = 0;
        s_svf_calls = 0;
        g_sv_formula_eval = [](const uint8_t* f, int64_t* out, void*) noexcept -> int64_t* {
            ++s_svf_calls;
            *out = *reinterpret_cast<const int64_t*>(f + 0x18) + 777;
            return out;
        };
        alignas(16) uint8_t sv6[0xC0]{}, form6[0x40]{};
        *reinterpret_cast<int64_t*>(form6 + 0x18) = 123456;
        *reinterpret_cast<int32_t*>(form6 + 0x2C) = 0;
        *reinterpret_cast<uint8_t**>(sv6 + 0xA8)  = form6;
        int64_t sv_out = 0;
        DetourScriptValEval(sv6, &sv_out, nullptr, nullptr, 0);
        if (sv_out != 123456 || s_svf_calls != 0) return false;
        *reinterpret_cast<int32_t*>(form6 + 0x2C) = 2;
        DetourScriptValEval(sv6, &sv_out, nullptr, nullptr, 0);
        if (sv_out != 123456 + 777 || s_svf_calls != 1) return false;
    }

    printf("[PASS] SimAccel tree/motor/sound unit tests (Tree48Clear, 500x SSE2 MotorFactor, SoundFade, UnitSupplyShadow, VarMapClear, 500x MultiHop RH24, SVFormula)\n");

    {
        t_sqrt_memo.Reset();
        for (int iter = 0; iter < 1000; ++iter) {
            const uint64_t r = next_rng(rng);
            int64_t v = (iter < 10) ? static_cast<int64_t>(iter - 3)
                      : ((iter & 3) == 0 ? static_cast<int64_t>((r & 63u) * 100000LL)
                                         : static_cast<int64_t>(r & 0x3FFFFFFFULL));
            int64_t ref_sq = 0;
            if (v > 1) {
                int64_t x = (v < 0x7FFFFFFFFFFFFFFFLL)
                    ? (static_cast<int64_t>(static_cast<uint64_t>(v) * 100000ULL) / 200000LL)
                    : 0xFFFFFFFFLL;
                const int64_t tol = static_cast<int64_t>(static_cast<uint64_t>(v) * 1000ULL) / 100000LL;
                for (;;) {
                    const int64_t sq  = static_cast<int64_t>(static_cast<uint64_t>(x) * static_cast<uint64_t>(x));
                    const int64_t err = (sq / 100000LL) - v;
                    const int64_t den = x + x;
                    int64_t stp = (den != 0 && (static_cast<uint64_t>(err) + 0x7FFFFFFFFFFFFFFEULL) <= 0xFFFFFFFFFFFFFFFCULL)
                        ? (static_cast<int64_t>(static_cast<uint64_t>(err) * 100000ULL) / den) : 0xFFFFFFFFLL;
                    x -= stp;
                    if ((err <= tol && err >= -tol) || stp == 0) break;
                }
                ref_sq = x;
            }
            int64_t opt1 = -1, opt2 = -1;
            DetourFixedSqrt(&v, &opt1);
            DetourFixedSqrt(&v, &opt2);
            if (opt1 != ref_sq || opt2 != ref_sq) {
                printf("[FAIL] W7.1 FixedSqrt mismatch iter=%d v=%lld ref=%lld opt1=%lld opt2=%lld\n",
                       iter, static_cast<long long>(v), static_cast<long long>(ref_sq),
                       static_cast<long long>(opt1), static_cast<long long>(opt2));
                return false;
            }
        }

        static uint32_t s_memo_miss_calls = 0;
        s_memo_miss_calls = 0;
        g_orig_supply_memo = [](const uint8_t*, int64_t* out, int32_t, void*, RobinHoodMap24*) noexcept -> int64_t* {
            ++s_memo_miss_calls;
            *out = 999999LL;
            return out;
        };
        alignas(64) uint8_t memo_b[32 * 0x18]{};
        RobinHoodMap24 memo_map{0, memo_b, 0, 15, 6, {0,0,0}, 0.85f};
        auto hash_p = [](int32_t id) -> uint32_t {
            uint32_t h = static_cast<uint32_t>(id);
            h = (h ^ (h >> 16)) * 0x45D9F3Bu;
            h = (h ^ (h >> 16)) * 0x45D9F3Bu;
            return h ^ (h >> 16);
        };
        int32_t pid_hit = 1234, pid_sent = 5678, pid_miss = 9999;
        uint64_t v_hit = 424242ULL, v_sent = static_cast<uint64_t>(-100000LL);
        TryEmplaceResult tr{};
        DetourRH24TryEmplace(&memo_map, &tr, hash_p(pid_hit), &pid_hit, &v_hit);
        DetourRH24TryEmplace(&memo_map, &tr, hash_p(pid_sent), &pid_sent, &v_sent);
        int64_t mout = 0;
        DetourSupplyMemoLookup(nullptr, &mout, pid_hit, nullptr, &memo_map);
        if (mout != 424242LL || s_memo_miss_calls != 0) return false;
        DetourSupplyMemoLookup(nullptr, &mout, pid_sent, nullptr, &memo_map);
        if (mout != 999999LL || s_memo_miss_calls != 1) return false;
        DetourSupplyMemoLookup(nullptr, &mout, pid_miss, nullptr, &memo_map);
        if (mout != 999999LL || s_memo_miss_calls != 2) return false;

        for (int iter = 0; iter < 200; ++iter) {
            const uint64_t r = next_rng(rng);
            const int32_t old_sz = static_cast<int32_t>(r % 40u);
            const int32_t new_sz = static_cast<int32_t>((r >> 8) % 76u);
            const int32_t fv = static_cast<int32_t>((r >> 16) & 3u) == 0 ? 0 : static_cast<int32_t>(r >> 20);
            int32_t ref_a[80]{}, opt_a[80]{};
            for (int i = 0; i < 80; ++i) ref_a[i] = opt_a[i] = i * 17 - 999;
            if (new_sz > old_sz) {
                for (int i = old_sz; i < new_sz; ++i) ref_a[i] = fv;
            }
            PdxArray4 a4{opt_a, 80, old_sz, nullptr};
            DetourArr4Resize(&a4, new_sz, &fv);
            if (a4.size != new_sz || std::memcmp(ref_a, opt_a, sizeof(ref_a)) != 0) {
                printf("[FAIL] W7.3 Arr4Resize mismatch iter=%d old=%d new=%d\n", iter, old_sz, new_sz);
                return false;
            }
        }

        alignas(16) uint8_t sub_e[2 * 0x10]{};
        *reinterpret_cast<int32_t*>(sub_e + 0x00) = 2; *reinterpret_cast<int64_t*>(sub_e + 0x08) = 50000;
        *reinterpret_cast<int32_t*>(sub_e + 0x10) = 5; *reinterpret_cast<int64_t*>(sub_e + 0x18) = -30000;
        alignas(16) uint8_t a7_e[2 * 0x20]{};
        *reinterpret_cast<int32_t*>(a7_e + 0x00) = 10;
        *reinterpret_cast<uint8_t**>(a7_e + 0x08) = sub_e;
        *reinterpret_cast<int32_t*>(a7_e + 0x14) = 2;
        *reinterpret_cast<int32_t*>(a7_e + 0x20) = 20;
        *reinterpret_cast<int32_t*>(a7_e + 0x34) = 0;
        auto* r8_o = new uint8_t[0x800]{};
        *reinterpret_cast<uint8_t**>(r8_o + 0x7A0) = a7_e;
        *reinterpret_cast<int32_t*>(r8_o + 0x7AC)  = 2;
        int64_t lk_out = 0;
        DetourMissingRefLookup(r8_o, &lk_out, 10, 2);
        if (lk_out != 50000) { delete[] r8_o; return false; }
        DetourMissingRefLookup(r8_o, &lk_out, 10, 5);
        if (lk_out != -30000) { delete[] r8_o; return false; }
        DetourMissingRefLookup(r8_o, &lk_out, 10, 9);
        if (lk_out != 0) { delete[] r8_o; return false; }

        auto* fake_ctry = new uint8_t[0x1210]{};
        *reinterpret_cast<uint8_t**>(fake_ctry + 0x11F8) = r8_o;
        const uint8_t* ctry_arr7[4]{fake_ctry, fake_ctry, fake_ctry, fake_ctry};
        uint32_t t2i7[4]{0, 1, 2, 3};
        alignas(64) uint8_t fake_gs7[0x400]{};
        *reinterpret_cast<uint32_t**>(fake_gs7 + 0x340)       = t2i7;
        *reinterpret_cast<const uint8_t***>(fake_gs7 + 0x310) = ctry_arr7;
        const uint8_t* gs7_ptr = fake_gs7;
        g_gamestate_slot    = &gs7_ptr;
        g_off_gs_tag_to_idx = 0x340u;
        g_off_gs_countries  = 0x310u;

        alignas(16) uint8_t res_items[2 * 0x10]{};
        *reinterpret_cast<int32_t*>(res_items + 0x00) = 2; *reinterpret_cast<int64_t*>(res_items + 0x08) = 10000;
        *reinterpret_cast<int32_t*>(res_items + 0x10) = 5; *reinterpret_cast<int64_t*>(res_items + 0x18) = 20000;
        auto* sub_r = new uint8_t[0x210]{};
        *reinterpret_cast<uint8_t**>(sub_r + 0x1F8) = res_items;
        *reinterpret_cast<int32_t*>(sub_r + 0x204)  = 2;
        auto* r13_o = new uint8_t[0x200]{};
        *reinterpret_cast<int32_t*>(r13_o + 8)      = 10;
        *reinterpret_cast<int16_t*>(r13_o + 0x42)   = 3;
        *reinterpret_cast<uint8_t**>(r13_o + 0x1E0) = sub_r;
        const uint8_t* r13_list[1]{r13_o};
        alignas(16) uint8_t rc_self[0x50]{};
        *reinterpret_cast<const uint8_t***>(rc_self + 0x38) = r13_list;
        *reinterpret_cast<int32_t*>(rc_self + 0x44)         = 1;
        alignas(16) uint8_t out_slots[8 * 0x10]{};
        alignas(16) uint8_t out_hdr[0x10]{};
        *reinterpret_cast<uint8_t**>(out_hdr + 8) = out_slots;
        uint32_t tag7 = 1;
        DetourResourceCalc(rc_self, &tag7, out_hdr);
        const bool rc_ok = (*reinterpret_cast<int64_t*>(out_slots + 2 * 0x10) == 180000LL) &&
                           (*reinterpret_cast<int64_t*>(out_slots + 5 * 0x10) == 0LL);
        delete[] r13_o; delete[] sub_r; delete[] fake_ctry; delete[] r8_o;
        if (!rc_ok) return false;

        for (int iter = 0; iter < 500; ++iter) {
            const uint64_t r = next_rng(rng);
            const int32_t n = static_cast<int32_t>((r % 64u) + 1u);
            const int32_t idx = static_cast<int32_t>((r >> 8) % static_cast<uint32_t>(n));
            uint64_t ref_h[64]{}, opt_h[64]{};
            for (int i = 0; i < n; ++i) {
                const uint64_t rv = next_rng(rng);
                const uint64_t e = (rv & 7ULL) | (static_cast<uint64_t>(i + 1) << 32);
                ref_h[i] = opt_h[i] = e;
            }
            int32_t cur = idx;
            int32_t l = cur * 2 + 1;
            while (l < n) {
                if (l + 1 < n) {
                    const uint32_t ck = static_cast<uint32_t>(ref_h[cur]);
                    const uint32_t lk = static_cast<uint32_t>(ref_h[l]);
                    const uint32_t rk = static_cast<uint32_t>(ref_h[l + 1]);
                    if (ck < lk && ck < rk) break;
                    const int32_t pick = (lk < rk) ? l : (l + 1);
                    std::swap(ref_h[cur], ref_h[pick]);
                    cur = pick;
                    l = cur * 2 + 1;
                } else {
                    if (static_cast<uint32_t>(ref_h[cur]) < static_cast<uint32_t>(ref_h[l])) break;
                    std::swap(ref_h[cur], ref_h[l]);
                    break;
                }
            }
            Heap8Array ha{opt_h, 64, n};
            DetourHeap8SiftDown(&ha, idx);
            if (std::memcmp(ref_h, opt_h, static_cast<size_t>(n) * sizeof(uint64_t)) != 0) {
                printf("[FAIL] W7.5 Heap8SiftDown mismatch iter=%d n=%d idx=%d\n", iter, n, idx);
                return false;
            }
        }

        uint32_t t2i_eq[6]{0, 10, 10, 20, 30, 20};
        *reinterpret_cast<uint32_t**>(fake_gs7 + 0x340) = t2i_eq;
        uint32_t ta = 1;
        if (DetourTagIsSame(&ta, 2) != 1u || DetourTagIsSame(&ta, 3) != 0u) return false;
        struct PairI4 { int32_t k; int32_t v; };
        PairI4 ctrl_arr[3]{{10, 2}, {25, 3}, {50, 0}};
        auto* sc_obj = new uint8_t[0x400]{};
        *reinterpret_cast<int32_t*>(sc_obj + 0x18)  = 1;
        *reinterpret_cast<PairI4**>(sc_obj + 0x3E0) = ctrl_arr;
        *reinterpret_cast<int32_t*>(sc_obj + 0x3EC) = 3;
        alignas(16) uint8_t st_buf[0x100]{};
        *reinterpret_cast<int32_t*>(st_buf + 0xD8) = 10;
        bool sc_ok = (DetourStateCtrlMatch(sc_obj, st_buf) == 1u);
        *reinterpret_cast<int32_t*>(st_buf + 0xD8) = 25;
        sc_ok = sc_ok && (DetourStateCtrlMatch(sc_obj, st_buf) == 0u);
        *reinterpret_cast<int32_t*>(st_buf + 0xD8) = 99;
        sc_ok = sc_ok && (DetourStateCtrlMatch(sc_obj, st_buf) == 1u);
        *reinterpret_cast<int32_t*>(st_buf + 0xD8) = 50;
        sc_ok = sc_ok && (DetourStateCtrlMatch(sc_obj, st_buf) == 0u);
        delete[] sc_obj;
        if (!sc_ok) return false;

        for (int iter = 0; iter < 10000; ++iter) {
            auto mk_node = [&](SupplyNode& n) {
                const uint64_t r1 = next_rng(rng);
                const uint64_t r2 = next_rng(rng);
                const int64_t v0 = static_cast<int64_t>(static_cast<int32_t>(r1 & 7u) - 3) * 100000LL;
                const int64_t v8 = static_cast<int64_t>(static_cast<int32_t>((r1 >> 3) & 7u) - 2) * 100000LL;
                *reinterpret_cast<int64_t*>(n.raw + 0x00) = v0;
                *reinterpret_cast<int64_t*>(n.raw + 0x08) = v8;
                *reinterpret_cast<int64_t*>(n.raw + 0x10) = 0;
                *reinterpret_cast<uint16_t*>(n.raw + 0x18) = static_cast<uint16_t>(r2 & 15u);
                *reinterpret_cast<uint16_t*>(n.raw + 0x1A) = 0;
                n.raw[0x1C] = static_cast<uint8_t>((r2 >> 4) & 3u);
                n.raw[0x1D] = static_cast<uint8_t>((r2 >> 6) & 0xFFu);
                n.raw[0x1E] = static_cast<uint8_t>((r2 >> 14) & 3u);
                n.raw[0x1F] = 0;
            };
            SupplyNode a{}, b{};
            mk_node(a); mk_node(b);
            const HeapItem16 ka1 = PackHeapKey<false>(
                *reinterpret_cast<const int64_t*>(a.raw), *reinterpret_cast<const int64_t*>(a.raw + 8),
                a.raw[0x1C], a.raw[0x1D], a.raw[0x1E], *reinterpret_cast<const uint16_t*>(a.raw + 0x18));
            const HeapItem16 kb1 = PackHeapKey<false>(
                *reinterpret_cast<const int64_t*>(b.raw), *reinterpret_cast<const int64_t*>(b.raw + 8),
                b.raw[0x1C], b.raw[0x1D], b.raw[0x1E], *reinterpret_cast<const uint16_t*>(b.raw + 0x18));
            if (Better16(ka1, kb1) != SupplyNodePrior(&a, &b)) {
                printf("[FAIL] W8.2 PackHeapKey<false> mismatch iter=%d\n", iter);
                return false;
            }
            const HeapItem16 ka2 = PackHeapKey<true>(
                *reinterpret_cast<const int64_t*>(a.raw), *reinterpret_cast<const int64_t*>(a.raw + 8),
                a.raw[0x1C], a.raw[0x1D], a.raw[0x1E], *reinterpret_cast<const uint16_t*>(a.raw + 0x18));
            const HeapItem16 kb2 = PackHeapKey<true>(
                *reinterpret_cast<const int64_t*>(b.raw), *reinterpret_cast<const int64_t*>(b.raw + 8),
                b.raw[0x1C], b.raw[0x1D], b.raw[0x1E], *reinterpret_cast<const uint16_t*>(b.raw + 0x18));
            if (Better16(ka2, kb2) != SupplyNodePrior2(&a, &b)) {
                printf("[FAIL] W8.2 PackHeapKey<true> mismatch iter=%d\n", iter);
                return false;
            }
        }

        {
            constexpr int32_t kProvs = 16;
            constexpr int32_t kHubs  = 5;
            struct PairI32T { int32_t first; int32_t second; };

            int64_t g_ha = 120000LL, g_hb = 50000LL;
            int64_t g_nmul = 150000LL, g_nadd = 200000LL, g_nmin = 100000LL;
            uint16_t sea_mat_buf[16]{0, 10, 25, 40, 0, 15, 30, 0, 12, 0};
            int16_t  sea_p2i_buf[kProvs]{};
            for (int i = 0; i < kProvs; ++i) sea_p2i_buf[i] = -1;
            sea_p2i_buf[0] = 0; sea_p2i_buf[5] = 1; sea_p2i_buf[7] = 2; sea_p2i_buf[10] = -1;
            auto* sea_obj_buf = new uint8_t[0x300]{};
            *reinterpret_cast<int32_t*>(sea_obj_buf + 0x2A0)   = 4;
            *reinterpret_cast<uint16_t**>(sea_obj_buf + 0x2A8) = sea_mat_buf;
            *reinterpret_cast<int16_t**>(sea_obj_buf + 0x2C0)  = sea_p2i_buf;
            const uint8_t* sea_obj_ptr = sea_obj_buf;

            g_dijk_sea_dist_ptr = &sea_obj_ptr;
            g_dijk_hub_cost_a   = &g_ha;
            g_dijk_hub_cost_b   = &g_hb;
            g_dijk_naval_mul    = &g_nmul;
            g_dijk_naval_add    = &g_nadd;
            g_dijk_naval_min    = &g_nmin;
            g_dijk_calc_hub_cost = [](const uint8_t*, int64_t* out, uint64_t pair) noexcept -> int64_t* {
                const int32_t pid = static_cast<int32_t>(pair & 0xFFFFFFFFULL);
                const int32_t typ = static_cast<int32_t>(pair >> 32);
                *out = static_cast<int64_t>(pid + typ) * 10000LL;
                return out;
            };
            g_dijk_rh12_emplace = [](uint8_t* map, TryEmplaceResult* out, uint32_t hash,
                                     const int32_t* kp, const int32_t* vp) noexcept -> TryEmplaceResult* {
                const int32_t mask = *reinterpret_cast<const int32_t*>(map + 0x14);
                uint8_t* b = *reinterpret_cast<uint8_t* const*>(map + 0x08) +
                             (static_cast<int64_t>(mask) & static_cast<int64_t>(static_cast<int32_t>(hash))) * 12;
                uint8_t psl = 1u;
                while (b[0] >= psl) {
                    if (*reinterpret_cast<const int32_t*>(b + 4) == *kp) {
                        out->bucket = b; out->inserted = 0; return out;
                    }
                    b += 12; ++psl;
                }
                uint8_t cp = psl; int32_t ck = *kp, cv = *vp;
                while (b[0] != 0u) {
                    if (b[0] < cp) {
                        uint8_t tp = b[0]; b[0] = cp; cp = static_cast<uint8_t>(tp + 1u);
                        std::swap(ck, *reinterpret_cast<int32_t*>(b + 4));
                        std::swap(cv, *reinterpret_cast<int32_t*>(b + 8));
                    } else { ++cp; }
                    b += 12;
                }
                b[0] = cp;
                *reinterpret_cast<int32_t*>(b + 4) = ck;
                *reinterpret_cast<int32_t*>(b + 8) = cv;
                ++*reinterpret_cast<int32_t*>(map + 0x10);
                out->bucket = b; out->inserted = 1;
                return out;
            };
            g_dijk_rh24_fn      = &DetourRH24TryEmplace;
            g_dijk_arr4_push_fn = &DetourArr4PushBack;

            struct InnerGraph {
                alignas(64) uint8_t buckets[16 * 0xA0]{};
                int32_t mask = 7;
                uint8_t max_psl = 4;
                void AddEdge(int32_t slot, uint16_t dst, int64_t cap, uint8_t hop, uint8_t b96,
                             uint8_t b98, uint8_t b99, const int32_t* reqs, int32_t req_cnt) {
                    uint8_t* e = buckets + slot * 0xA0;
                    e[4] = 1;
                    e[0x1C] = hop;
                    *reinterpret_cast<const int32_t**>(e + 0x48) = reqs;
                    *reinterpret_cast<int32_t*>(e + 0x54)        = req_cnt;
                    *reinterpret_cast<int64_t*>(e + 0x80)        = cap;
                    *reinterpret_cast<uint16_t*>(e + 0x92)       = dst;
                    e[0x96] = b96; e[0x98] = b98; e[0x99] = b99;
                }
            };
            auto* inners = new InnerGraph[6]{};
            static const int32_t req_ok[1]{1};
            static const int32_t req_blk[1]{2};
            inners[0].AddEdge(0, 1, 400000LL, 1, 3, 1, 0, req_ok, 1);
            inners[0].AddEdge(2, 2, 900000LL, 1, 1, 0, 0, req_blk, 1);
            inners[1].AddEdge(1, 2, 350000LL, 2, 4, 0, 1, nullptr, 0);
            inners[2].AddEdge(0, 5, 300000LL, 1, 2, 0, 0, req_ok, 1);
            inners[3].AddEdge(0, 6, 500000LL, 1, 1, 0, 0, nullptr, 0);
            inners[4].AddEdge(0, 8, 500000LL, 1, 1, 0, 0, nullptr, 0);
            inners[5].AddEdge(0, 11, 500000LL, 1, 1, 0, 0, nullptr, 0);

            constexpr int32_t kGMask = 31;
            auto* g_outer = new uint8_t[48 * 0x30]{};
            auto put_outer = [&](int32_t u_key, InnerGraph& ig) {
                const uint32_t h = SupplyMurmur32(static_cast<uint32_t>(u_key));
                int32_t slot = static_cast<int32_t>(h & static_cast<uint32_t>(kGMask));
                uint8_t psl = 1u;
                while (g_outer[slot * 0x30 + 4] != 0u) { ++slot; ++psl; }
                uint8_t* b = g_outer + slot * 0x30;
                b[4] = psl;
                *reinterpret_cast<int32_t*>(b + 8)     = u_key;
                *reinterpret_cast<uint8_t**>(b + 0x18) = ig.buckets;
                *reinterpret_cast<int32_t*>(b + 0x24)  = ig.mask;
                b[0x28] = ig.max_psl;
            };
            put_outer(0, inners[0]); put_outer(1, inners[1]); put_outer(2, inners[2]);
            put_outer(5, inners[3]); put_outer(7, inners[4]); put_outer(10, inners[5]);
            auto* r8_graph = new uint8_t[0x120]{};
            *reinterpret_cast<uint8_t**>(r8_graph + 0xF0) = g_outer;
            *reinterpret_cast<int32_t*>(r8_graph + 0xFC)  = kGMask;
            r8_graph[0x100] = 8u;

            int32_t sys160_arr[2]{0, 5};
            auto* r12_sys = new uint8_t[0x180]{};
            *reinterpret_cast<int32_t**>(r12_sys + 0x160) = sys160_arr;
            *reinterpret_cast<int32_t*>(r12_sys + 0x16C)  = 2;

            uint8_t  allow_buf[8]{0, 1, 0, 1, 1, 1, 1, 1};
            int16_t  arr230_buf[kProvs]{};
            int16_t  arr248_buf[kProvs]{};
            uint16_t arr260_buf[8]{0, 10, 10, 20, 10, 10, 10, 10};
            for (int i = 0; i < kProvs; ++i) { arr230_buf[i] = -1; arr248_buf[i] = -1; }
            arr230_buf[0]  = 1;
            arr230_buf[5]  = 1;
            arr230_buf[7]  = -1; arr248_buf[7] = 2;
            arr230_buf[10] = 4;

            PairI32T hub_map_arr[6]{{0, 0}, {2, 1}, {2, 99}, {5, 2}, {7, 3}, {10, 4}};
            PairI32T nav1_arr[2]{{100, 2}, {101, 3}};
            int32_t  nav2_arr[2]{4, 0};

            auto setup_state = [&](uint8_t* r14, uint8_t* hubs, uint8_t* rh24_b, uint8_t* rh12_b, int32_t* a148_b) {
                std::memset(r14, 0, 0x310);
                std::memset(hubs, 0, kHubs * 0xE8);
                std::memset(rh24_b, 0, 64 * 0x18);
                std::memset(rh12_b, 0, 64 * 12);
                std::memset(a148_b, 0, 16 * 4);
                auto* m24 = reinterpret_cast<RobinHoodMap24*>(r14);
                m24->buckets = rh24_b; m24->size = 0; m24->mask = 31; m24->max_psl = 8; m24->max_load = 0.85f;
                *reinterpret_cast<uint8_t**>(r14 + 0x28) = rh12_b;
                *reinterpret_cast<int32_t*>(r14 + 0x30)  = 0;
                *reinterpret_cast<int32_t*>(r14 + 0x34)  = 31;
                r14[0x38] = 8u;
                *reinterpret_cast<float*>(r14 + 0x3C)    = 0.85f;
                auto init_hub = [&](int idx, int32_t prov, int32_t typ, int64_t b10, int64_t o48, int64_t c50, int32_t f80) {
                    uint8_t* h = hubs + idx * 0xE8;
                    *reinterpret_cast<int32_t*>(h + 0x04) = prov;
                    *reinterpret_cast<int32_t*>(h + 0x08) = typ;
                    *reinterpret_cast<int64_t*>(h + 0x10) = b10;
                    *reinterpret_cast<int64_t*>(h + 0x48) = o48;
                    *reinterpret_cast<int64_t*>(h + 0x50) = c50;
                    *reinterpret_cast<int32_t*>(h + 0x80) = f80;
                };
                init_hub(0,  0, 3, 500000LL, 10000LL, 400000LL, 0);
                init_hub(1,  2, 1, 200000LL, 15000LL, 100000LL, 0);
                init_hub(2,  5, 3, 300000LL, 20000LL, 300000LL, 0);
                init_hub(3,  7, 3, 250000LL, 25000LL, 250000LL, 1);
                init_hub(4, 10, 3, 150000LL, 12000LL, 200000LL, 0);

                *reinterpret_cast<uint8_t**>(r14 + 0xB8)  = hubs;
                *reinterpret_cast<uint8_t**>(r14 + 0xD0)  = allow_buf;
                *reinterpret_cast<int32_t**>(r14 + 0x148) = a148_b;
                *reinterpret_cast<int32_t*>(r14 + 0x150)  = 16;
                *reinterpret_cast<int32_t*>(r14 + 0x154)  = 9;
                *reinterpret_cast<int16_t**>(r14 + 0x230) = arr230_buf;
                *reinterpret_cast<int16_t**>(r14 + 0x248) = arr248_buf;
                *reinterpret_cast<uint16_t**>(r14 + 0x260) = arr260_buf;
                *reinterpret_cast<int32_t**>(r14 + 0x278) = nav2_arr;
                *reinterpret_cast<int32_t*>(r14 + 0x284)  = 2;
                *reinterpret_cast<PairI32T**>(r14 + 0x2C0) = hub_map_arr;
                *reinterpret_cast<int32_t*>(r14 + 0x2CC)  = 6;
                *reinterpret_cast<PairI32T**>(r14 + 0x2F0) = nav1_arr;
                *reinterpret_cast<int32_t*>(r14 + 0x2FC)  = 2;
            };

            auto run_vanilla_ref = [&](bool is_mode2, uint8_t* r14, const SupplyNode& start_in) {
                uint8_t vis[kProvs]{};
                SupplyNode bbest[kProvs]{};
                std::vector<SupplyNode> hq;
                SupplyNode st = start_in;
                st.raw[0x1E] &= 0xFEu;
                const uint16_t sid = *reinterpret_cast<const uint16_t*>(st.raw + 0x18);
                vis[sid] |= 1u;
                bbest[sid] = st;
                hq.push_back(st);
                *reinterpret_cast<int32_t*>(r14 + 0x154) = 0;
                *reinterpret_cast<int32_t*>(r14 + 0x144) = 0;

                auto cmp = [&](const SupplyNode& a, const SupplyNode& b) {
                    return is_mode2 ? SupplyNodePrior2(&a, &b) : SupplyNodePrior(&a, &b);
                };
                auto lookup_hub_lb = [&](int32_t u) -> int32_t {
                    const int32_t cnt = *reinterpret_cast<const int32_t*>(r14 + 0x2CC);
                    const auto* arr = *reinterpret_cast<const PairI32T* const*>(r14 + 0x2C0);
                    int32_t lo = 0, hi = cnt;
                    while (lo < hi) {
                        int32_t mid = lo + ((hi - lo) >> 1);
                        if (arr[mid].first < u) lo = mid + 1;
                        else hi = mid;
                    }
                    return (lo < cnt && arr[lo].first == u) ? arr[lo].second : -1;
                };

                while (!hq.empty()) {
                    SupplyNode cur = hq[0];
                    hq[0] = hq.back();
                    hq.pop_back();
                    int32_t ci = 0, sz = static_cast<int32_t>(hq.size());
                    while (true) {
                        int32_t li = ci * 2 + 1, ri = li + 1;
                        if (ri < sz) {
                            if (cmp(hq[ci], hq[li]) && cmp(hq[ci], hq[ri])) break;
                            int32_t bi = cmp(hq[li], hq[ri]) ? li : ri;
                            std::swap(hq[ci], hq[bi]); ci = bi;
                        } else {
                            if (li < sz && !cmp(hq[ci], hq[li])) std::swap(hq[ci], hq[li]);
                            break;
                        }
                    }
                    const uint16_t u = *reinterpret_cast<const uint16_t*>(cur.raw + 0x18);
                    if (vis[u] & 2u) continue;
                    ++*reinterpret_cast<int32_t*>(r14 + 0x144);
                    const int32_t ui = static_cast<int32_t>(u);
                    const int64_t cv0 = *reinterpret_cast<const int64_t*>(cur.raw + 0x00);
                    const int64_t cv8 = *reinterpret_cast<const int64_t*>(cur.raw + 0x08);
                    const int64_t cv10 = *reinterpret_cast<const int64_t*>(cur.raw + 0x10);
                    const uint16_t cpar = *reinterpret_cast<const uint16_t*>(cur.raw + 0x1A);
                    const uint8_t cb1c = cur.raw[0x1C], cb1d = cur.raw[0x1D], cb1e = cur.raw[0x1E];

                    uint8_t* const hb = *reinterpret_cast<uint8_t* const*>(r14 + 0xB8);
                    const int32_t hidx = lookup_hub_lb(ui);
                    uint8_t* hub = (hidx >= 0) ? (hb + hidx * 0xE8) : nullptr;
                    if (hub && *reinterpret_cast<int32_t*>(hub + 0x80) <= 0) {
                        for (int32_t i = 0; i < 2; ++i) {
                            if (sys160_arr[i] == ui) { DetourArr4PushBack(reinterpret_cast<PdxArray4*>(r14 + 0x148), &ui); break; }
                        }
                        *reinterpret_cast<int64_t*>(hub + 0x78) = cv0;
                        *reinterpret_cast<int64_t*>(hub + 0x18) = cv0;
                        *reinterpret_cast<int64_t*>(hub + 0x20) = cv10;
                        uint64_t p64 = 0; std::memcpy(&p64, hub + 4, 8);
                        int64_t n48 = 0; g_dijk_calc_hub_cost(r12_sys, &n48, p64);
                        *reinterpret_cast<int64_t*>(hub + 0x48) = n48;
                        int64_t t2 = *reinterpret_cast<int64_t*>(hub + 0x10) - n48 + cv0;
                        *reinterpret_cast<int64_t*>(hub + 0x38) = t2;
                        *reinterpret_cast<int64_t*>(hub + 0x40) = t2;
                        *reinterpret_cast<int32_t*>(hub + 0x90) = cb1c;
                        *reinterpret_cast<int32_t*>(hub + 0x94) = cb1d & 0x1F;
                        *reinterpret_cast<int64_t*>(hub + 0x88) = cv8;
                        *reinterpret_cast<int64_t*>(hub + 0x98) = (static_cast<int64_t>(cb1c) * 100000LL * g_ha) / 100000LL + (cv8 * g_hb) / 100000LL;
                    } else {
                        TryEmplaceResult r{}; uint64_t vu = static_cast<uint64_t>(cv0);
                        DetourRH24TryEmplace(reinterpret_cast<RobinHoodMap24*>(r14), &r, SupplyMurmur32(u), &ui, &vu);
                        if (!r.inserted) *reinterpret_cast<int64_t*>(r.bucket + 0x10) = cv0;
                    }
                    TryEmplaceResult r12{}; int32_t pi = cpar;
                    g_dijk_rh12_emplace(r14 + 0x20, &r12, SupplyMurmur32(u), &ui, &pi);
                    vis[u] |= 2u;

                    std::vector<int32_t> dnodes;
                    const uint32_t hu = SupplyMurmur32(u);
                    const uint8_t* gb = g_outer + (static_cast<int64_t>(kGMask) & static_cast<int64_t>(static_cast<int32_t>(hu))) * 0x30;
                    uint8_t gp = 1u;
                    const uint8_t* fo = nullptr;
                    if (gb[4] >= gp) {
                        do {
                            if (*reinterpret_cast<const int32_t*>(gb + 8) == ui) { fo = gb; break; }
                            gb += 0x30; ++gp;
                        } while (gp <= gb[4]);
                    }
                    if (fo) {
                        const int64_t hc48 = hub ? *reinterpret_cast<int64_t*>(hub + 0x48) : 0LL;
                        const uint8_t* ib = *reinterpret_cast<const uint8_t* const*>(fo + 0x18);
                        const int32_t cnt_i = *reinterpret_cast<const int32_t*>(fo + 0x24) + 1 + fo[0x28];
                        for (int32_t e = 0; e < cnt_i; ++e) {
                            const uint8_t* ed = ib + e * 0xA0;
                            if (ed[4] == 0u) continue;
                            uint16_t v = *reinterpret_cast<const uint16_t*>(ed + 0x92);
                            if (vis[v] & 2u) continue;
                            int32_t rc = *reinterpret_cast<const int32_t*>(ed + 0x54);
                            bool blk = false;
                            if (rc > 0) {
                                const int32_t* rq = *reinterpret_cast<const int32_t* const*>(ed + 0x48);
                                for (int32_t k = 0; k < rc; ++k) if (allow_buf[rq[k]] == 0u) { blk = true; break; }
                            }
                            if (blk) continue;
                            SupplyNode cd{};
                            *reinterpret_cast<int64_t*>(cd.raw + 0x00) = std::min(cv0, *reinterpret_cast<const int64_t*>(ed + 0x80)) - hc48;
                            *reinterpret_cast<int64_t*>(cd.raw + 0x08) = cv8;
                            *reinterpret_cast<int64_t*>(cd.raw + 0x10) = cv10 + hc48;
                            *reinterpret_cast<uint16_t*>(cd.raw + 0x18) = v;
                            *reinterpret_cast<uint16_t*>(cd.raw + 0x1A) = u;
                            cd.raw[0x1C] = static_cast<uint8_t>(cb1c + ed[0x1C]);
                            cd.raw[0x1D] = static_cast<uint8_t>((ed[0x96] & 0x1Fu) | ((ed[0x98] || (cb1d & 0x20u)) ? 0x20u : 0u) |
                                                                ((ed[0x99] || (cb1d & 0x40u)) ? 0x40u : 0u) | (cb1d & 0x80u));
                            cd.raw[0x1E] = cb1e & 1u;
                            if ((vis[v] & 1u) && cmp(bbest[v], cd)) continue;
                            vis[v] |= 1u; bbest[v] = cd; dnodes.push_back(v);
                        }
                    }
                    if (hub && *reinterpret_cast<int32_t*>(hub + 8) == 3) {
                        int16_t szr = arr230_buf[u];
                        int16_t szn = (szr >= 0) ? szr : arr248_buf[u];
                        if (szn >= 0) {
                            uint16_t sreg = arr260_buf[szn];
                            int64_t scap = (*reinterpret_cast<int64_t*>(hub + 0x50) * g_nmul) / 100000LL + g_nadd;
                            uint8_t sfl  = ((cb1e & 1u) || szr < 0) ? 1u : 0u;
                            int32_t nidxs[4]{nav1_arr[0].second, nav1_arr[1].second, nav2_arr[0], nav2_arr[1]};
                            for (int32_t nh_i : nidxs) {
                                uint8_t* nh = hb + nh_i * 0xE8;
                                int32_t vi = *reinterpret_cast<int32_t*>(nh + 4);
                                if (vis[vi] & 2u) continue;
                                int16_t dzr = arr230_buf[vi];
                                int16_t dzn = (dzr >= 0) ? dzr : arr248_buf[vi];
                                if (dzn < 0 || arr260_buf[dzn] != sreg) continue;
                                uint8_t dfl = (dzr < 0 || szr != dzr) ? 1u : 0u;
                                int64_t dcap = (*reinterpret_cast<int64_t*>(nh + 0x50) * g_nmul) / 100000LL + g_nadd;
                                int64_t cap = std::max(g_nmin, std::min(scap, dcap));
                                int64_t nh48 = *reinterpret_cast<int64_t*>(nh + 0x48);
                                SupplyNode cd{};
                                *reinterpret_cast<int64_t*>(cd.raw + 0x00) = std::min(cv0, cap) - nh48;
                                *reinterpret_cast<int64_t*>(cd.raw + 0x08) = cv8;
                                *reinterpret_cast<int64_t*>(cd.raw + 0x10) = cv10 + nh48;
                                *reinterpret_cast<uint16_t*>(cd.raw + 0x18) = static_cast<uint16_t>(vi);
                                *reinterpret_cast<uint16_t*>(cd.raw + 0x1A) = u;
                                cd.raw[0x1C] = cb1c;
                                cd.raw[0x1D] = static_cast<uint8_t>(cb1d | 0x80u);
                                cd.raw[0x1E] = static_cast<uint8_t>(sfl | dfl);
                                if ((vis[vi] & 1u) && cmp(bbest[vi], cd)) continue;
                                uint32_t sd = 0u;
                                if (ui != vi) {
                                    int32_t s0 = sea_p2i_buf[ui], s1 = sea_p2i_buf[vi];
                                    if (s0 < 0 || s1 < 0) sd = 0xFFFFu;
                                    else {
                                        int32_t lo = std::min(s0, s1), hi = std::max(s0, s1);
                                        sd = sea_mat_buf[lo * 4 - ((lo * (lo - 1)) >> 1) - lo + hi];
                                    }
                                }
                                *reinterpret_cast<int64_t*>(cd.raw + 0x08) = cv8 + static_cast<int64_t>(sd) * 100000LL;
                                if ((vis[vi] & 1u) && cmp(bbest[vi], cd)) continue;
                                vis[vi] |= 1u; bbest[vi] = cd; dnodes.push_back(vi);
                            }
                        }
                    }
                    for (int32_t dn : dnodes) {
                        hq.push_back(bbest[dn]);
                        int32_t p = static_cast<int32_t>(hq.size()) - 1;
                        while (p > 0) {
                            int32_t par = (p - 1) >> 1;
                            if (cmp(hq[par], hq[p])) break;
                            std::swap(hq[par], hq[p]);
                            p = par;
                        }
                    }
                }
            };

            SupplyNode start_st{};
            *reinterpret_cast<int64_t*>(start_st.raw + 0x00)  = 600000LL;
            *reinterpret_cast<int64_t*>(start_st.raw + 0x08)  = 0LL;
            *reinterpret_cast<int64_t*>(start_st.raw + 0x10)  = 0LL;
            *reinterpret_cast<uint16_t*>(start_st.raw + 0x18) = 0u;
            *reinterpret_cast<uint16_t*>(start_st.raw + 0x1A) = 0u;
            start_st.raw[0x1E] = 1u;

            auto* r14_ref = new uint8_t[0x310]; auto* r14_opt = new uint8_t[0x310];
            auto* hubs_ref = new uint8_t[kHubs * 0xE8]; auto* hubs_opt = new uint8_t[kHubs * 0xE8];
            auto* rh24_ref = new uint8_t[64 * 0x18]; auto* rh24_opt = new uint8_t[64 * 0x18];
            auto* rh12_ref = new uint8_t[64 * 12]; auto* rh12_opt = new uint8_t[64 * 12];
            int32_t a148_ref[16]{}, a148_opt[16]{};

            bool dijk_ok = true;
            for (int run = 0; run < 6 && dijk_ok; ++run) {
                const bool is_mode2 = (run & 1) != 0;
                setup_state(r14_ref, hubs_ref, rh24_ref, rh12_ref, a148_ref);
                setup_state(r14_opt, hubs_opt, rh24_opt, rh12_opt, a148_opt);
                run_vanilla_ref(is_mode2, r14_ref, start_st);
                if (is_mode2) DetourSupplyDijkstra2(r14_opt, r8_graph, r12_sys, start_st.raw, kProvs);
                else          DetourSupplyDijkstra1(r14_opt, r8_graph, r12_sys, start_st.raw, kProvs);

                const int32_t cnt_ref = *reinterpret_cast<int32_t*>(r14_ref + 0x144);
                const int32_t cnt_opt = *reinterpret_cast<int32_t*>(r14_opt + 0x144);
                const int32_t a4_ref  = *reinterpret_cast<int32_t*>(r14_ref + 0x154);
                const int32_t a4_opt  = *reinterpret_cast<int32_t*>(r14_opt + 0x154);
                if (cnt_ref != cnt_opt || cnt_ref < 8 ||
                    a4_ref != a4_opt || std::memcmp(a148_ref, a148_opt, static_cast<size_t>(a4_ref) * 4) != 0 ||
                    std::memcmp(hubs_ref, hubs_opt, kHubs * 0xE8) != 0 ||
                    *reinterpret_cast<int32_t*>(r14_ref + 0x10) != *reinterpret_cast<int32_t*>(r14_opt + 0x10) ||
                    std::memcmp(rh24_ref, rh24_opt, 64 * 0x18) != 0 ||
                    *reinterpret_cast<int32_t*>(r14_ref + 0x30) != *reinterpret_cast<int32_t*>(r14_opt + 0x30) ||
                    std::memcmp(rh12_ref, rh12_opt, 64 * 12) != 0) {
                    printf("[FAIL] W7.7 SupplyDijkstra mismatch run=%d mode2=%d settled=%d/%d a4=%d/%d hubs=%d rh24=%d/%d/%d rh12=%d/%d/%d\n",
                           run, is_mode2 ? 1 : 0, cnt_ref, cnt_opt, a4_ref, a4_opt,
                           std::memcmp(hubs_ref, hubs_opt, kHubs * 0xE8) != 0 ? 1 : 0,
                           *reinterpret_cast<int32_t*>(r14_ref + 0x10), *reinterpret_cast<int32_t*>(r14_opt + 0x10),
                           std::memcmp(rh24_ref, rh24_opt, 64 * 0x18) != 0 ? 1 : 0,
                           *reinterpret_cast<int32_t*>(r14_ref + 0x30), *reinterpret_cast<int32_t*>(r14_opt + 0x30),
                           std::memcmp(rh12_ref, rh12_opt, 64 * 12) != 0 ? 1 : 0);
                    for (int bi = 0; bi < 64; ++bi) {
                        if (std::memcmp(rh12_ref + bi * 12, rh12_opt + bi * 12, 12) != 0) {
                            printf("  rh12[%d] ref=(psl=%u k=%d v=%d) opt=(psl=%u k=%d v=%d)\n", bi,
                                   rh12_ref[bi*12], *reinterpret_cast<int32_t*>(rh12_ref + bi*12 + 4), *reinterpret_cast<int32_t*>(rh12_ref + bi*12 + 8),
                                   rh12_opt[bi*12], *reinterpret_cast<int32_t*>(rh12_opt + bi*12 + 4), *reinterpret_cast<int32_t*>(rh12_opt + bi*12 + 8));
                        }
                    }
                    dijk_ok = false;
                }
            }

            delete[] r14_ref; delete[] r14_opt;
            delete[] hubs_ref; delete[] hubs_opt;
            delete[] rh24_ref; delete[] rh24_opt;
            delete[] rh12_ref; delete[] rh12_opt;
            delete[] r12_sys; delete[] r8_graph; delete[] g_outer;
            delete[] inners; delete[] sea_obj_buf;
            if (!dijk_ok) return false;
        }
    }

    printf("[PASS] SimAccel sqrt/memo/dijkstra unit tests (1000x FixedSqrt, SupplyMemo, 200x Arr4Resize, MissingRef+ResourceCalc, 500x Heap8Sift, StateCtrl+TagEq, SupplyDijkstra1+2)\n");

    {
        static const uint8_t* s_provs9[6]{};
        static const uint8_t* const* s_provs9_ptr = s_provs9;
        static const uint8_t* const* const* (__fastcall *s_vfn9)(const void*) =
            [](const void*) noexcept -> const uint8_t* const* const* { return &s_provs9_ptr; };
        static const void* s_vtbl9[3]{nullptr, nullptr, reinterpret_cast<const void*>(s_vfn9)};
        alignas(16) uint8_t fake_gs9[0x400]{};
        *reinterpret_cast<const void**>(fake_gs9 + 8) = s_vtbl9;
        const uint8_t* gs9_ptr = fake_gs9;
        g_gamestate_slot = &gs9_ptr;

        alignas(16) uint8_t sea_obj9[0x60]{};
        *reinterpret_cast<int32_t*>(sea_obj9 + 0x40) = 1000;
        const uint8_t* sea_obj9_ptr = sea_obj9;
        g_dijk_sea_dist_ptr = &sea_obj9_ptr;

        alignas(16) uint8_t reg_ok[0x60]{}, reg_ban[0x60]{};
        *reinterpret_cast<int32_t*>(reg_ok + 0x58)  = 0;
        *reinterpret_cast<int32_t*>(reg_ban + 0x58) = 1;
        uint8_t acc_tbl[4]{0, 2, 0, 0};
        alignas(16) uint8_t nav_mgr9[0xC0]{};
        *reinterpret_cast<uint8_t**>(nav_mgr9 + 0xB0) = acc_tbl;
        alignas(16) uint8_t nav_ctx9[0x40]{};
        *reinterpret_cast<uint8_t**>(nav_ctx9 + 0x00) = nav_mgr9;
        nav_ctx9[0x18] = 1u;

        int canal_blocked_tag = 1;
        g_naval_canal_ok = [](const void* canal, const void*) noexcept -> uint8_t {
            return (canal == nullptr) ? 1u : 0u;
        };
        alignas(16) uint8_t provs_buf[6][0xE0]{};
        alignas(16) uint8_t geos_buf[6][0xE0]{};
        alignas(16) uint8_t edges_buf[6][3 * 0x30]{};
        for (int i = 0; i < 6; ++i) {
            s_provs9[i] = provs_buf[i];
            *reinterpret_cast<int32_t*>(provs_buf[i] + 0xA4)  = i;
            *reinterpret_cast<uint8_t**>(provs_buf[i] + 0xB8) = geos_buf[i];
            *reinterpret_cast<uint8_t**>(provs_buf[i] + 0xC8) = (i == 3) ? reg_ban : reg_ok;
        }
        geos_buf[0][0xD2] = 1u; *reinterpret_cast<int32_t*>(geos_buf[0] + 0xC8) = 1;
        geos_buf[5][0xD2] = 1u; *reinterpret_cast<int32_t*>(geos_buf[5] + 0xC8) = 4;
        const int32_t px[6]{10, 10, 90, 30, 990, 990};
        const int32_t py[6]{10, 10, 10, 20,  10,  10};
        for (int i = 0; i < 6; ++i) {
            *reinterpret_cast<int32_t*>(geos_buf[i] + 0xB8) = px[i];
            *reinterpret_cast<int32_t*>(geos_buf[i] + 0xBC) = py[i];
        }
        auto add_e = [&](int from, int slot, int to, int64_t dist_fp, const void* canal) {
            uint8_t* e = edges_buf[from] + slot * 0x30;
            *reinterpret_cast<const void**>(e + 0x00) = canal;
            *reinterpret_cast<int32_t*>(e + 0x08)     = to;
            *reinterpret_cast<int64_t*>(e + 0x18)     = dist_fp;
        };
        add_e(0, 0, 1, 150000LL, nullptr);
        *reinterpret_cast<uint8_t**>(geos_buf[0] + 0x70) = edges_buf[0];
        *reinterpret_cast<int32_t*>(geos_buf[0] + 0x7C)  = 1;
        add_e(1, 0, 2, 100000LL, &canal_blocked_tag);
        add_e(1, 1, 3, 100000LL, nullptr);
        add_e(1, 2, 4, 250000LL, nullptr);
        *reinterpret_cast<uint8_t**>(geos_buf[1] + 0x70) = edges_buf[1];
        *reinterpret_cast<int32_t*>(geos_buf[1] + 0x7C)  = 3;
        add_e(4, 0, 5, 100000LL, nullptr);
        *reinterpret_cast<uint8_t**>(geos_buf[4] + 0x70) = edges_buf[4];
        *reinterpret_cast<int32_t*>(geos_buf[4] + 0x7C)  = 1;

        static const uint8_t* s_port_prov9 = provs_buf[5];
        g_naval_has_port = [](const uint8_t* p) noexcept -> void* {
            return (p == s_port_prov9) ? const_cast<uint8_t*>(p) : nullptr;
        };
        static std::vector<int32_t> s_path9;
        g_naval_reconstruct = [](NavalNode24* nd, void*, int32_t) noexcept {
            s_path9.clear();
            for (NavalNode24* c = nd; c != nullptr; c = c->parent) {
                s_path9.push_back(*reinterpret_cast<const int32_t*>(c->prov + 0xA4));
            }
            std::reverse(s_path9.begin(), s_path9.end());
        };

        if (DetourCanNavalPathTraverse(provs_buf[0], provs_buf[1], nav_ctx9) != 1u ||
            DetourCanNavalPathTraverse(provs_buf[1], provs_buf[2], nav_ctx9) != 0u ||
            DetourCanNavalPathTraverse(provs_buf[1], provs_buf[3], nav_ctx9) != 0u ||
            DetourCanNavalPathTraverse(provs_buf[1], provs_buf[4], nav_ctx9) != 1u ||
            DetourCanNavalPathTraverse(provs_buf[4], provs_buf[5], nav_ctx9) != 1u) {
            printf("[FAIL] W9.1b CanNavalPathTraverse mismatch\n");
            return false;
        }
        for (int r = 0; r < 3; ++r) {
            s_path9.clear();
            DetourFindNavalPath(provs_buf[0], provs_buf[5], nullptr, 6, nav_ctx9);
            if (s_path9.size() != 4 || s_path9[0] != 0 || s_path9[1] != 1 || s_path9[2] != 4 || s_path9[3] != 5) {
                printf("[FAIL] W9.1a FindNavalPath path mismatch run=%d len=%zu\n", r, s_path9.size());
                return false;
            }
        }

        alignas(16) uint8_t p60_9[0x100]{};
        *reinterpret_cast<int32_t*>(p60_9 + 0xD8) = 3;
        alignas(16) uint8_t gstat9[0x80]{};
        *reinterpret_cast<uint8_t**>(gstat9 + 0x60) = p60_9;
        const uint8_t* gstat9_ptr = gstat9;
        g_game_static_slot = &gstat9_ptr;
        g_sres_mod_get_fn  = [](const CModifierView*, int64_t* out, uint32_t id) noexcept -> int64_t* {
            *out = (id == 0xDDu) ? 50000LL : 0LL;
            return out;
        };
        uint32_t t2i9[4]{0, 1, 2, 3};
        auto* ctry9 = new uint8_t[0x1210]{};
        const uint8_t* ctry_arr9[4]{ctry9, ctry9, ctry9, ctry9};
        *reinterpret_cast<uint32_t**>(fake_gs9 + 0x340)       = t2i9;
        *reinterpret_cast<const uint8_t***>(fake_gs9 + 0x310) = ctry_arr9;
        g_off_gs_tag_to_idx = 0x340u;
        g_off_gs_countries  = 0x310u;

        int64_t arr2a0_9[8]{}; arr2a0_9[2] = 200000LL; arr2a0_9[6] = 200000LL;
        int64_t arr90_9[8]{};  arr90_9[2]  = 100000LL; arr90_9[6]  = 100000LL;
        int64_t arr140_9[8]{}; arr140_9[2] = 50000LL;  arr140_9[6] = 50000LL;
        alignas(16) uint8_t own9[0xE0]{};
        *reinterpret_cast<uint32_t*>(own9 + 0xCC) = 1u;
        auto* st9 = new uint8_t[0x400]{};
        *reinterpret_cast<uint8_t**>(st9 + 0x80)  = own9;
        *reinterpret_cast<int64_t**>(st9 + 0x90)  = arr90_9;
        *reinterpret_cast<int64_t**>(st9 + 0x140) = arr140_9;
        *reinterpret_cast<int64_t**>(st9 + 0x2A0) = arr2a0_9;
        *reinterpret_cast<int64_t*>(st9 + 0x3D8)  = 200000LL;
        int64_t sres_out = 0;
        DetourStateResOutput(st9, &sres_out, 1, 150000LL, 100000LL, 0u);
        const bool sres_ok1 = (sres_out == 450000LL);
        DetourStateResOutput(st9, &sres_out, 3, 100000LL, 100000LL, 1u);
        const bool sres_ok2 = (sres_out == 500000LL);
        delete[] st9;

        auto* r11f8_9 = new uint8_t[0x800]{};
        alignas(16) uint8_t r7a0_9[2 * 0x20]{};
        *reinterpret_cast<int32_t*>(r7a0_9 + 0x00) = 77;
        *reinterpret_cast<int32_t*>(r7a0_9 + 0x14) = 1;
        *reinterpret_cast<uint8_t**>(r11f8_9 + 0x7A0) = r7a0_9;
        *reinterpret_cast<int32_t*>(r11f8_9 + 0x7AC)  = 1;
        *reinterpret_cast<uint8_t**>(ctry9 + 0x11F8)  = r11f8_9;

        auto* sub_empty = new uint8_t[0x210]{};
        auto* it_dead   = new uint8_t[0x200]{}; *reinterpret_cast<int32_t*>(it_dead + 8) = 77; *reinterpret_cast<int16_t*>(it_dead + 0x42) = 0; *reinterpret_cast<uint8_t**>(it_dead + 0x1E0) = sub_empty;
        auto* it_live   = new uint8_t[0x200]{}; *reinterpret_cast<int32_t*>(it_live + 8) = 77; *reinterpret_cast<int16_t*>(it_live + 0x42) = 2; *reinterpret_cast<uint8_t**>(it_live + 0x1E0) = sub_empty;
        const uint8_t* it_arr_dead[1]{it_dead};
        const uint8_t* it_arr_live[2]{it_dead, it_live};
        auto* hact_obj = new uint8_t[0x190]{};
        *reinterpret_cast<uint32_t*>(hact_obj + 0xCC)       = 1u;
        *reinterpret_cast<const uint8_t***>(hact_obj + 0x170) = it_arr_dead;
        *reinterpret_cast<int32_t*>(hact_obj + 0x17C)       = 1;
        const bool hact_ok1 = (DetourHasActiveResItem(hact_obj) == 0u);
        *reinterpret_cast<const uint8_t***>(hact_obj + 0x170) = it_arr_live;
        *reinterpret_cast<int32_t*>(hact_obj + 0x17C)       = 2;
        const bool hact_ok2 = (DetourHasActiveResItem(hact_obj) == 1u);

        delete[] hact_obj; delete[] it_dead; delete[] it_live; delete[] sub_empty;
        delete[] r11f8_9; delete[] ctry9;
        if (!sres_ok1 || !sres_ok2 || !hact_ok1 || !hact_ok2) {
            printf("[FAIL] W9.2/W9.3 unit test failed (%d/%d/%d/%d)\n", sres_ok1, sres_ok2, hact_ok1, hact_ok2);
            return false;
        }
    }

    printf("[PASS] SimAccel naval/resource unit tests (FindNavalPath 4-ary TLS A*, CanNavalPathTraverse, StateResOutput, HasActiveResItem)\n");

    {
        auto vanilla_isqrt = [](int32_t d2) -> int32_t {
            if (d2 <= 1) return d2;
            int32_t c = d2 / 2;
            int32_t prev;
            do {
                prev = c;
                c = (d2 / c + c) / 2;
            } while (c < prev);
            return prev;
        };
        const int32_t edge_vals[] = {0, 1, 2, 3, 4, 5, 8, 9, 10, 15, 16, 17, 65535, 65536, 999999, 1000000, 100000000, 2147395599, 2147395600, 2147483647};
        for (int32_t v : edge_vals) {
            if (ExactISqrt32(v) != vanilla_isqrt(v)) {
                printf("[FAIL] W10.1 ExactISqrt32 mismatch on v=%d (%d vs %d)\n", v, ExactISqrt32(v), vanilla_isqrt(v));
                return false;
            }
        }
        for (int32_t i = 0; i < 5000; ++i) {
            const int32_t v = static_cast<int32_t>(next_rng(rng) & 0x3FFFFFFFu);
            if (ExactISqrt32(v) != vanilla_isqrt(v)) {
                printf("[FAIL] W10.1 ExactISqrt32 rand mismatch on v=%d\n", v);
                return false;
            }
        }

        alignas(16) uint8_t st10[6][0x80]{};
        alignas(16) uint8_t def10[6][0x160]{};
        int32_t neigh10[6][4]{};
        const uint8_t* st_ptrs10[6]{};
        const int32_t sx10[6]{0, 10, 50, 990, 980, 970};
        const int32_t sy10[6]{0, 10, 10,  10,  10,  10};
        for (int i = 1; i < 6; ++i) {
            st_ptrs10[i] = st10[i];
            *reinterpret_cast<int32_t*>(st10[i] + 0x58)  = i;
            *reinterpret_cast<uint8_t**>(st10[i] + 0x30) = def10[i];
            *reinterpret_cast<int32_t*>(def10[i] + 0x148) = sx10[i];
            *reinterpret_cast<int32_t*>(def10[i] + 0x14C) = sy10[i];
            *reinterpret_cast<int32_t**>(def10[i] + 0x110) = neigh10[i];
        }
        neigh10[1][0] = 2; neigh10[1][1] = 3; *reinterpret_cast<int32_t*>(def10[1] + 0x11C) = 2;
        neigh10[2][0] = 5;                    *reinterpret_cast<int32_t*>(def10[2] + 0x11C) = 1;
        neigh10[3][0] = 4;                    *reinterpret_cast<int32_t*>(def10[3] + 0x11C) = 1;
        neigh10[4][0] = 5;                    *reinterpret_cast<int32_t*>(def10[4] + 0x11C) = 1;

        alignas(16) uint8_t gs10[0x360]{};
        *reinterpret_cast<const uint8_t***>(gs10 + 0x2C8) = st_ptrs10;
        *reinterpret_cast<int32_t*>(gs10 + 0x2D4)         = 6;
        const uint8_t* gs10_ptr = gs10;
        g_gamestate_slot = &gs10_ptr;

        alignas(16) uint8_t sea10[0x60]{};
        *reinterpret_cast<int32_t*>(sea10 + 0x40) = 1000;
        const uint8_t* sea10_ptr = sea10;
        g_dijk_sea_dist_ptr = &sea10_ptr;

        static std::vector<int32_t> s_spath10;
        g_state_path_recon = [](StatePathNode40* nd, void*, int32_t) noexcept {
            s_spath10.clear();
            for (StatePathNode40* c = nd; c != nullptr; c = c->parent) {
                s_spath10.push_back(*reinterpret_cast<const int32_t*>(c->state + 0x58));
            }
            std::reverse(s_spath10.begin(), s_spath10.end());
        };
        auto pred10 = [](const uint8_t*, const uint8_t* nxt, void*) noexcept -> uint8_t {
            return (*reinterpret_cast<const int32_t*>(nxt + 0x58) != 2) ? 1u : 0u;
        };
        const uint8_t* starts10_data[1]{st10[1]};
        struct FakeArr { const uint8_t** data; int32_t cap; int32_t size; } starts10{starts10_data, 1, 1};
        int dummy_out10 = 0;
        for (int r = 0; r < 3; ++r) {
            s_spath10.clear();
            const uint8_t ok = DetourFindStatePath(nullptr, reinterpret_cast<const uint8_t*>(&starts10), st10[5], &dummy_out10, 6, 0, nullptr, pred10);
            if (!ok || s_spath10.size() != 4 || s_spath10[0] != 1 || s_spath10[1] != 3 || s_spath10[2] != 4 || s_spath10[3] != 5) {
                printf("[FAIL] W10.1 FindStatePath mismatch run=%d ok=%u len=%zu\n", r, ok, s_spath10.size());
                return false;
            }
        }
        if (DetourFindStatePath(nullptr, reinterpret_cast<const uint8_t*>(&starts10), st10[5], &dummy_out10, 6, 2, nullptr, pred10) != 0u) {
            printf("[FAIL] W10.1 FindStatePath depth_lim failed\n");
            return false;
        }

        struct Elem40 { int32_t k0; int32_t k1; uint8_t pad[32]; };
        static_assert(sizeof(Elem40) == 40);
        for (int sz : {0, 1, 2, 3, 7, 16, 63, 128}) {
            std::vector<Elem40> vec(static_cast<size_t>(sz));
            for (int i = 0; i < sz; ++i) {
                vec[i].k0 = static_cast<int32_t>((i / 3) - 10);
                vec[i].k1 = static_cast<int32_t>((i % 3) * 2 - 2);
            }
            struct Arr40Hdr { Elem40* data; int32_t cap; int32_t size; } hdr{vec.data(), sz, sz};
            const uint8_t* const end_p = reinterpret_cast<const uint8_t*>(vec.data() + sz);
            for (int q = 0; q < 60; ++q) {
                int32_t key[2]{
                    static_cast<int32_t>(static_cast<int>(next_rng(rng) % 50) - 15),
                    static_cast<int32_t>(static_cast<int>(next_rng(rng) % 7) - 3)
                };
                const uint8_t* ref_p = end_p;
                for (int i = 0; i < sz; ++i) {
                    if (vec[i].k0 == key[0] && vec[i].k1 == key[1]) {
                        ref_p = reinterpret_cast<const uint8_t*>(&vec[i]);
                        break;
                    }
                }
                const uint8_t* opt_p = DetourBSearch40(reinterpret_cast<const uint8_t*>(&hdr), key);
                if (opt_p != ref_p) {
                    printf("[FAIL] W10.5 BSearch40 mismatch sz=%d key=(%d,%d)\n", sz, key[0], key[1]);
                    return false;
                }
            }
        }

        for (int n : {0, 1, 2, 17, 32, 33, 129, 250}) {
            std::vector<SortItem16> a(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                const uint64_t r = next_rng(rng);
                a[i].a   = static_cast<uint16_t>(r & 7u);
                a[i].b   = static_cast<uint16_t>((r >> 3) & 7u);
                a[i].pad = static_cast<uint32_t>(i);
                a[i].c   = static_cast<int64_t>((r >> 6) & 7u) - 4;
            }
            std::vector<SortItem16> ref16 = a;
            std::stable_sort(ref16.begin(), ref16.end(), SortItem16Less);
            SortItem16* ret = DetourSortItem16(a.data(), a.data() + n);
            if (ret != a.data() + n || std::memcmp(a.data(), ref16.data(), static_cast<size_t>(n) * sizeof(SortItem16)) != 0) {
                printf("[FAIL] W10.8 SortItem16 mismatch on n=%d\n", n);
                return false;
            }
        }

        for (uint16_t val : {uint16_t(0x0000), uint16_t(0xFFFF), uint16_t(0x1234)}) {
            for (int n : {0, 1, 7, 8, 31, 32, 77}) {
                std::vector<uint16_t> buf16(static_cast<size_t>(n) + 2, 0x5A5Au);
                buf16[0] = val;
                const uint16_t* vp = (n > 5) ? &buf16[3] : &buf16[0];
                if (n > 5) buf16[3] = val;
                DetourFillU16(buf16.data(), buf16.data() + n, vp);
                for (int i = 0; i < n; ++i) {
                    if (buf16[i] != val) {
                        printf("[FAIL] W10.9 FillU16 mismatch val=0x%04X n=%d i=%d\n", val, n, i);
                        return false;
                    }
                }
            }
        }

        int64_t r0[5]{10, -20, 0x53E2D620FB00LL, -0x53E2D620FB00LL, 5};
        int64_t r1[5]{30,  40, 1000LL,           -1000LL,          -5};
        int64_t r2[5]{ 1,   2, 3,                 4,                5};
        const int64_t* rp0 = r0; const int64_t* rp1 = r1; const int64_t* rp2 = r2;
        const uint8_t* rows_ring[2]{reinterpret_cast<const uint8_t*>(&rp0), reinterpret_cast<const uint8_t*>(&rp1)};
        alignas(16) uint8_t ring_obj[0x40]{};
        *reinterpret_cast<const uint8_t***>(ring_obj + 0x08) = rows_ring;
        *reinterpret_cast<int32_t*>(ring_obj + 0x20)         = 2;
        *reinterpret_cast<int32_t*>(ring_obj + 0x24)         = 1;
        ring_obj[0x28]                                       = 1u;
        *reinterpret_cast<const uint8_t**>(ring_obj + 0x30)  = reinterpret_cast<const uint8_t*>(&rp2);
        int64_t dst64[5]{0, 0, 0, 0, 0};
        struct DstArr64 { int64_t* data; int32_t cap; int32_t size; } dst_hdr{dst64, 5, 5};
        DetourRingBufAccum64(reinterpret_cast<uint8_t*>(&dst_hdr), ring_obj, 1u);
        if (dst64[0] != 41 || dst64[1] != 22 || dst64[2] != 0x53E2D620FB40LL ||
            dst64[3] != -0x53E2D620FB40LL + 4 || dst64[4] != 5) {
            printf("[FAIL] W10.10a RingBufAccum64 mismatch (%lld,%lld,%lld,%lld,%lld)\n",
                   (long long)dst64[0], (long long)dst64[1], (long long)dst64[2], (long long)dst64[3], (long long)dst64[4]);
            return false;
        }

        int64_t ga10 = 100000LL, gb10 = 1000000LL, gc10 = 20000LL;
        g_gauss_a_ptr = &ga10; g_gauss_b_ptr = &gb10; g_gauss_c_ptr = &gc10;
        t_gauss_neg100k.ok = 0u;
        alignas(16) uint8_t gm_tbl[64]{};
        *reinterpret_cast<int64_t*>(gm_tbl + 32) = 50000LL;
        alignas(16) uint8_t gm_self[32]{};
        *reinterpret_cast<uint8_t**>(gm_self + 0x10) = gm_tbl;
        alignas(16) uint8_t gm_item[16]{};
        *reinterpret_cast<int32_t*>(gm_item + 0) = 1;
        *reinterpret_cast<int64_t*>(gm_item + 8) = 400000LL;
        int64_t gm_out = 0;
        const int64_t exp_g1 = ComputeGaussSeriesExact(-100000LL);
        const int64_t exp_r1 = ((400000LL - exp_g1) * 50000LL) / 100000LL + exp_g1;
        DetourGaussMulLeaf(gm_self, &gm_out, nullptr, gm_item);
        if (gm_out != (exp_r1 > 0 ? exp_r1 : 0)) {
            printf("[FAIL] W10.10b GaussMulLeaf cold mismatch\n");
            return false;
        }
        DetourGaussMulLeaf(gm_self, &gm_out, nullptr, gm_item);
        if (gm_out != (exp_r1 > 0 ? exp_r1 : 0)) {
            printf("[FAIL] W10.10b GaussMulLeaf warm mismatch\n");
            return false;
        }
        ga10 = 50000LL;
        const int64_t exp_g2 = ComputeGaussSeriesExact(-100000LL);
        const int64_t exp_r2 = ((400000LL - exp_g2) * 50000LL) / 100000LL + exp_g2;
        DetourGaussMulLeaf(gm_self, &gm_out, nullptr, gm_item);
        if (gm_out != (exp_r2 > 0 ? exp_r2 : 0)) {
            printf("[FAIL] W10.10b GaussMulLeaf invalidation mismatch\n");
            return false;
        }
    }

    printf("[PASS] SimAccel path/sort/ring unit tests (5000x ExactISqrt32, FindStatePath A*, BSearch40, SortItem16 stable, FillU16, RingBufAccum64, GaussMulLeaf)\n");

    {
        alignas(16) uint8_t w11[5][0x80]{};
        const uint8_t* wp11[5]{};
        for (int i = 0; i < 5; ++i) {
            wp11[i] = w11[i];
            *reinterpret_cast<int32_t*>(w11[i] + 0x7C) = (i + 1) * 10;
        }
        alignas(16) uint8_t grp11[2][0x40]{};
        *reinterpret_cast<const uint8_t***>(grp11[0] + 0x28) = &wp11[0];
        *reinterpret_cast<int32_t*>(grp11[0] + 0x34)         = 4;
        *reinterpret_cast<const uint8_t***>(grp11[1] + 0x28) = &wp11[4];
        *reinterpret_cast<int32_t*>(grp11[1] + 0x34)         = 1;
        const uint8_t* gp11[2]{grp11[0], grp11[1]};
        alignas(16) uint8_t ab11[0xD0]{};
        *reinterpret_cast<const uint8_t***>(ab11 + 0xB8) = gp11;
        *reinterpret_cast<int32_t*>(ab11 + 0xC4)         = 2;
        const uint8_t* abp11[1]{ab11};
        alignas(16) uint8_t mgr11[0x60]{};
        *reinterpret_cast<const uint8_t***>(mgr11 + 0x48) = abp11;
        *reinterpret_cast<int32_t*>(mgr11 + 0x54)         = 1;
        if (DetourAirBaseCountSum(mgr11) != 150) {
            printf("[FAIL] W11.1 AirBaseCountSum mismatch\n");
            return false;
        }

        alignas(16) uint8_t rarr11[2 * 16]{};
        *reinterpret_cast<int64_t*>(rarr11 + 0)  = 777000LL; *reinterpret_cast<int32_t*>(rarr11 + 8)  = 3;
        *reinterpret_cast<int64_t*>(rarr11 + 16) = 999000LL; *reinterpret_cast<int32_t*>(rarr11 + 24) = 5;
        alignas(16) uint8_t sdef11[0x110]{};
        *reinterpret_cast<uint8_t**>(sdef11 + 0xF8) = rarr11;
        *reinterpret_cast<int32_t*>(sdef11 + 0x104) = 2;
        alignas(16) uint8_t st11[0x40]{};
        *reinterpret_cast<uint8_t**>(st11 + 0x30) = sdef11;
        alignas(16) uint8_t rdef_hit[16]{}; *reinterpret_cast<int32_t*>(rdef_hit + 8) = 5;
        alignas(16) uint8_t rdef_mis[16]{}; *reinterpret_cast<int32_t*>(rdef_mis + 8) = 9;
        int64_t rb_out = -1;
        DetourStateGetResBase(st11, &rb_out, rdef_hit, nullptr);
        if (rb_out != 999000LL) { printf("[FAIL] W11.3 StateGetResBase hit mismatch\n"); return false; }
        DetourStateGetResBase(st11, &rb_out, rdef_mis, nullptr);
        if (rb_out != 0LL) { printf("[FAIL] W11.3 StateGetResBase miss mismatch\n"); return false; }
    }

    printf("[PASS] SimAccel airbase/state unit tests (AirBaseCountSum, StateGetResBase)\n");

    {
        auto ref_mm3 = [](uint32_t& h1, uint32_t& carry, const uint8_t* p, int32_t len) {
            uint32_t rem = carry & 3u;
            for (int32_t i = 0; i < len; ++i) {
                carry = (static_cast<uint32_t>(p[i]) << 24) | (carry >> 8);
                if (++rem == 4u) {
                    uint32_t k = carry * 0xCC9E2D51u;
                    k = _rotl(k, 15) * 0x1B873593u;
                    h1 ^= k;
                    h1 = (_rotl(h1, 13) + 0xFADDAF14u) * 5u;
                    rem = 0u;
                }
            }
            carry = (carry & 0xFFFFFF00u) | rem;
        };
        uint64_t rng12 = 0x123456789ABCDEF0ULL;
        auto nxt12 = [&]() -> uint64_t {
            rng12 ^= rng12 << 13; rng12 ^= rng12 >> 7; rng12 ^= rng12 << 17; return rng12;
        };
        uint8_t buf12[300];
        for (size_t i = 0; i < sizeof(buf12); ++i) buf12[i] = static_cast<uint8_t>(nxt12());
        for (int t = 0; t < 200; ++t) {
            const uint32_t seed = static_cast<uint32_t>(nxt12());
            uint32_t h_ref = seed, c_ref = 0u;
            uint32_t h_opt = seed, c_opt = 0u;
            int32_t pos = static_cast<int32_t>(nxt12() % 7u);
            const int32_t end = pos + static_cast<int32_t>(nxt12() % 256u);
            while (pos < end) {
                int32_t chunk = static_cast<int32_t>(nxt12() % 41u);
                if (pos + chunk > end) chunk = end - pos;
                ref_mm3(h_ref, c_ref, buf12 + pos, chunk);
                DetourMurmurHash3Stream(&h_opt, &c_opt, buf12 + pos, chunk);
                const uint32_t r_ref = c_ref & 3u, r_opt = c_opt & 3u;
                const uint32_t live_mask = (r_ref == 0u) ? 0xFFu : (0xFFu | (0xFFFFFFFFu << (32u - r_ref * 8u)));
                if (h_ref != h_opt || r_ref != r_opt || (c_ref & live_mask) != (c_opt & live_mask)) {
                    printf("[FAIL] W12.1 MurmurHash3_stream mismatch t=%d chunk=%d h=%08X/%08X c=%08X/%08X\n",
                           t, chunk, h_ref, h_opt, c_ref, c_opt);
                    return false;
                }
                pos += chunk;
            }
            const uint8_t flush4[4] = {0x11, 0x22, 0x33, 0x44};
            ref_mm3(h_ref, c_ref, flush4, 4);
            DetourMurmurHash3Stream(&h_opt, &c_opt, flush4, 4);
            if (h_ref != h_opt) {
                printf("[FAIL] W12.1 MurmurHash3_stream final flush mismatch t=%d\n", t);
                return false;
            }
        }

        alignas(16) uint8_t md5_ctx[0x70]{};
        auto* ms = reinterpret_cast<uint32_t*>(md5_ctx);
        ms[0] = 0x67452301u; ms[1] = 0xefcdab89u; ms[2] = 0x98badcfeu; ms[3] = 0x10325476u;
        uint8_t blk[64]{};
        blk[0] = 'a'; blk[1] = 'b'; blk[2] = 'c'; blk[3] = 0x80u;
        blk[56] = 24u;
        DetourMd5Transform(md5_ctx, blk);
        if (ms[0] != 0x98500190u || ms[1] != 0xb04fd23cu || ms[2] != 0x7d3f96d6u || ms[3] != 0x727fe128u) {
            printf("[FAIL] W12.2 MD5::transform RFC 1321 mismatch: %08X %08X %08X %08X\n",
                   ms[0], ms[1], ms[2], ms[3]);
            return false;
        }

        const uint8_t check9[9] = {'1','2','3','4','5','6','7','8','9'};
        if (ckit::zng::BridgeCrc32(0u, check9, 9u) != 0xCBF43926u) {
            printf("[FAIL] W12.3 zlib-ng CRC32 mismatch\n");
            return false;
        }
        if (ckit::zng::BridgeAdler32(1u, check9, 9u) != 0x091E01DEu) {
            printf("[FAIL] W12.3 zlib-ng Adler32 mismatch\n");
            return false;
        }
        std::vector<uint8_t> raw_in(16384u);
        for (size_t i = 0; i < raw_in.size(); ++i) {
            raw_in[i] = static_cast<uint8_t>((i * 131u + (i >> 5)) ^ ((i & 31u) < 20u ? 0x41u : 0x00u));
        }
        for (int wbits : {-15, 15, 31}) {
            ckit::zng::LegacyZStream zs_def{};
            if (ckit::zng::BridgeDeflateInit2(&zs_def, 3, 8, wbits, 8, 0, "1.2.8", sizeof(zs_def)) != 0) {
                printf("[FAIL] W12.3 BridgeDeflateInit2 failed wbits=%d\n", wbits);
                return false;
            }
            std::vector<uint8_t> comp(raw_in.size() + 512u);
            zs_def.next_in   = raw_in.data();
            zs_def.avail_in  = static_cast<uint32_t>(raw_in.size());
            zs_def.next_out  = comp.data();
            zs_def.avail_out = static_cast<uint32_t>(comp.size());
            if (ckit::zng::BridgeDeflate(&zs_def, 4 /*Z_FINISH*/) != 1 /*Z_STREAM_END*/) {
                printf("[FAIL] W12.3 BridgeDeflate failed wbits=%d\n", wbits);
                return false;
            }
            const size_t comp_sz = zs_def.total_out;
            if (ckit::zng::BridgeDeflateReset(&zs_def) != 0 ||
                ckit::zng::BridgeDeflateEnd(&zs_def) != 0) {
                printf("[FAIL] W12.3 BridgeDeflateReset/End failed wbits=%d\n", wbits);
                return false;
            }

            ckit::zng::LegacyZStream zs_inf{};
            if (ckit::zng::BridgeInflateInit2(&zs_inf, wbits, "1.2.8", sizeof(zs_inf)) != 0) {
                printf("[FAIL] W12.3 BridgeInflateInit2 failed wbits=%d\n", wbits);
                return false;
            }
            std::vector<uint8_t> decomp(raw_in.size() + 64u, 0u);
            zs_inf.next_in   = comp.data();
            zs_inf.avail_in  = static_cast<uint32_t>(comp_sz);
            zs_inf.next_out  = decomp.data();
            zs_inf.avail_out = static_cast<uint32_t>(decomp.size());
            if (ckit::zng::BridgeInflate(&zs_inf, 4 /*Z_FINISH*/) != 1 /*Z_STREAM_END*/ ||
                zs_inf.total_out != raw_in.size() ||
                std::memcmp(decomp.data(), raw_in.data(), raw_in.size()) != 0) {
                printf("[FAIL] W12.3 BridgeInflate round-trip mismatch wbits=%d\n", wbits);
                return false;
            }
            std::memset(decomp.data(), 0, decomp.size());
            zs_inf.next_in   = comp.data();
            zs_inf.avail_in  = static_cast<uint32_t>(comp_sz);
            zs_inf.next_out  = decomp.data();
            zs_inf.avail_out = static_cast<uint32_t>(decomp.size());
            if (ckit::zng::BridgeInflateReset(&zs_inf) != 0 ||
                zs_inf.next_in != comp.data() ||
                zs_inf.avail_in != static_cast<uint32_t>(comp_sz) ||
                ckit::zng::BridgeInflate(&zs_inf, 4 /*Z_FINISH*/) != 1 /*Z_STREAM_END*/ ||
                zs_inf.total_out != raw_in.size() ||
                std::memcmp(decomp.data(), raw_in.data(), raw_in.size()) != 0 ||
                ckit::zng::BridgeInflateEnd(&zs_inf) != 0) {
                printf("[FAIL] W12.3 BridgeInflateReset round-trip mismatch wbits=%d\n", wbits);
                return false;
            }
        }
    }
    printf("[PASS] SimAccel crypto/zlib unit tests (200x MurmurHash3_stream, MD5 RFC1321, zlib-ng raw/zlib/gzip + CRC32 + Adler32)\n");

    {
        struct MockGuard { uint64_t a, b, c; };
        static uint32_t s_ctor_cnt = 0, s_dtor_cnt = 0, s_trig3_cnt = 0;
        s_ctor_cnt = s_dtor_cnt = s_trig3_cnt = 0;

        auto mock_ctor = +[](void* g, void*, uint8_t) {
            ++s_ctor_cnt;
            static_cast<MockGuard*>(g)->a = 0x1111ULL;
        };
        auto mock_dtor = +[](void* g) {
            if (static_cast<MockGuard*>(g)->a == 0x1111ULL) ++s_dtor_cnt;
        };
        auto mock_eval_sv = +[](const void* sv, int64_t* out, void* scope, uint8_t, uint8_t) -> int64_t* {
            const int64_t base_v = *reinterpret_cast<const int64_t*>(reinterpret_cast<const uint8_t*>(sv) + 0x40);
            const int64_t sc_v   = scope ? *static_cast<const int64_t*>(scope) : 0LL;
            *out = base_v + sc_v;
            return out;
        };
        auto trig_true  = +[](const void*, void*) -> uint8_t { return 1u; };
        auto trig_false = +[](const void*, void*) -> uint8_t { return 0u; };
        auto trig_track = +[](const void*, void*) -> uint8_t { ++s_trig3_cnt; return 1u; };

        ckit::jit::FormulaDesc d0{};
        d0.base_val = 420000LL;
        auto fn0 = ckit::jit::CompileFormulaToX64(d0);
        int64_t out0 = 0;
        if (!fn0 || ckit::jit::GetJitCodeProtectionForTest(reinterpret_cast<const void*>(fn0)) != PAGE_EXECUTE_READ) {
            printf("[FAIL] W13.1 0-node JIT compile or W^X check failed\n");
            return false;
        }
        if (fn0(nullptr, &out0, nullptr) != &out0 || out0 != 420000LL) {
            printf("[FAIL] W13.1 0-node JIT result mismatch (%lld)\n", (long long)out0);
            return false;
        }

        alignas(16) uint8_t dyn_mul_sv[0x60]{}; *reinterpret_cast<int64_t*>(dyn_mul_sv + 0x40) = 100000LL;
        alignas(16) uint8_t dyn_add_sv[0x60]{}; *reinterpret_cast<int64_t*>(dyn_add_sv + 0x40) =  50000LL;
        ckit::jit::FormulaNodeDesc nd[4]{};
        nd[0].trigger_fn = reinterpret_cast<uintptr_t>(trig_true);
        nd[0].mul_is_const = true; nd[0].mul_const = 150000LL;
        nd[0].add_is_const = true; nd[0].add_const = -50000LL;
        nd[1].trigger_fn = reinterpret_cast<uintptr_t>(trig_false);
        nd[1].mul_is_const = true; nd[1].mul_const = 0LL;
        nd[1].add_is_const = true; nd[1].add_const = 999999LL;
        nd[2].trigger_fn = reinterpret_cast<uintptr_t>(trig_true);
        nd[2].mul_is_const = false; nd[2].mul_sv_ptr = reinterpret_cast<uintptr_t>(dyn_mul_sv);
        nd[2].add_is_const = false; nd[2].add_sv_ptr = reinterpret_cast<uintptr_t>(dyn_add_sv);
        nd[3].trigger_fn = reinterpret_cast<uintptr_t>(trig_true);
        nd[3].mul_is_const = true; nd[3].mul_const = 100000LL;
        nd[3].add_is_const = true; nd[3].add_const = 0LL;

        ckit::jit::FormulaDesc d4{};
        d4.base_val         = -200000LL;
        d4.scope_guard_ctor = reinterpret_cast<uintptr_t>(mock_ctor);
        d4.scope_guard_dtor = reinterpret_cast<uintptr_t>(mock_dtor);
        d4.eval_sv_fn       = reinterpret_cast<uintptr_t>(mock_eval_sv);
        d4.nodes            = nd;
        d4.node_count       = 4u;

        auto fn4 = ckit::jit::CompileFormulaToX64(d4);
        int64_t scope_val = 100000LL, out4 = 0;
        if (!fn4 || ckit::jit::GetJitCodeProtectionForTest(reinterpret_cast<const void*>(fn4)) != PAGE_EXECUTE_READ) {
            printf("[FAIL] W13.2 4-node JIT compile or W^X check failed\n");
            return false;
        }
        if (fn4(nullptr, &out4, &scope_val) != &out4 || out4 != -550000LL || s_ctor_cnt != 1u || s_dtor_cnt != 1u) {
            printf("[FAIL] W13.2 4-node JIT mismatch out=%lld ctor=%u dtor=%u\n", (long long)out4, s_ctor_cnt, s_dtor_cnt);
            return false;
        }

        ckit::jit::FormulaNodeDesc nz[2]{};
        nz[0].trigger_fn = reinterpret_cast<uintptr_t>(trig_true);
        nz[0].mul_is_const = true; nz[0].mul_const = 0LL;
        nz[0].add_is_const = true; nz[0].add_const = 0LL;
        nz[1].trigger_fn = reinterpret_cast<uintptr_t>(trig_track);
        nz[1].mul_is_const = true; nz[1].mul_const = 100000LL;
        nz[1].add_is_const = true; nz[1].add_const = 123456LL;
        ckit::jit::FormulaDesc dz{};
        dz.base_val = 500000LL; dz.nodes = nz; dz.node_count = 2u;
        auto fnz = ckit::jit::CompileFormulaToX64(dz);
        int64_t outz = 999;
        if (!fnz || fnz(nullptr, &outz, nullptr) != &outz || outz != 0LL || s_trig3_cnt != 0u) {
            printf("[FAIL] W13.3 early-zero JIT mismatch out=%lld trig=%u\n", (long long)outz, s_trig3_cnt);
            return false;
        }
    }
    printf("[PASS] SimAccel Formula W^X Micro-JIT unit tests (0-node, 4-node mixed const/dynamic/negative, early-zero, PAGE_EXECUTE_READ)\n");

    {
        auto ev_t = +[](const void*, void*) -> uint8_t { return 1u; };
        auto ev_f = +[](const void*, void*) -> uint8_t { return 0u; };
        auto op_t = +[](const void*) -> uint8_t { return 1u; };
        auto op_f = +[](const void*) -> uint8_t { return 0u; };
        ckit::jit::BoolTriggerChildDesc ch_and_pass[2]{
            { 0x10000ULL, reinterpret_cast<uintptr_t>(ev_t), reinterpret_cast<uintptr_t>(op_f) },
            { 0x10010ULL, reinterpret_cast<uintptr_t>(ev_f), reinterpret_cast<uintptr_t>(op_t) },
        };
        ckit::jit::BoolTriggerChildDesc ch_and_fail[2]{
            { 0x10000ULL, reinterpret_cast<uintptr_t>(ev_t), reinterpret_cast<uintptr_t>(op_f) },
            { 0x10010ULL, reinterpret_cast<uintptr_t>(ev_f), reinterpret_cast<uintptr_t>(op_f) },
        };
        auto j_and_p = ckit::jit::CompileBoolTriggerToX64(ch_and_pass, 2u, ckit::jit::TrigBoolMode::And);
        auto j_and_f = ckit::jit::CompileBoolTriggerToX64(ch_and_fail, 2u, ckit::jit::TrigBoolMode::And);
        auto j_nor_f = ckit::jit::CompileBoolTriggerToX64(ch_and_pass, 2u, ckit::jit::TrigBoolMode::Nor);
        auto j_or_p  = ckit::jit::CompileBoolTriggerToX64(ch_and_pass, 2u, ckit::jit::TrigBoolMode::Or);
        if (!j_and_p || !j_and_f || !j_nor_f || !j_or_p ||
            ckit::jit::GetJitCodeProtectionForTest(reinterpret_cast<const void*>(j_and_p)) != PAGE_EXECUTE_READ ||
            j_and_p(nullptr, nullptr) != 1u || j_and_f(nullptr, nullptr) != 0u ||
            j_nor_f(nullptr, nullptr) != 0u || j_or_p(nullptr, nullptr) != 1u) {
            printf("[FAIL] W13b AND/NOR/OR Micro-JIT mismatch\n");
            return false;
        }

        uint64_t r13 = 0xDEADBEEFCAFE1234ULL;
        auto nx13 = [&]() -> uint64_t {
            r13 ^= r13 << 13; r13 ^= r13 >> 7; r13 ^= r13 << 17; return r13;
        };
        for (size_t n : {size_t(0), size_t(1), size_t(31), size_t(512), size_t(10000)}) {
            std::vector<RenderKey16> a(n);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t v = nx13();
                a[i].key = static_cast<int32_t>((v & 63u) - 32u) * ((i & 7u) == 0u ? 100000 : 1);
                a[i].pad = 0u;
                a[i].val = nx13();
            }
            std::vector<RenderKey16> ref_rk = a;
            std::sort(ref_rk.begin(), ref_rk.end(), RenderKey16Less);
            DetourSortRenderKeys16(a.data(), a.data() + n, static_cast<ptrdiff_t>(n), 0u);
            if (n > 0u && std::memcmp(a.data(), ref_rk.data(), n * sizeof(RenderKey16)) != 0) {
                printf("[FAIL] W13c SortRenderKeys16 mismatch n=%zu\n", n);
                return false;
            }
        }

        struct MsvcHashedStr {
            union { char buf[16]; char* ptr; };
            size_t   len;
            size_t   cap;
            uint32_t hash;
            uint32_t pad;
        };
        static_assert(sizeof(MsvcHashedStr) == 0x28);
        MsvcHashedStr ks[2]{};
        std::memcpy(ks[0].buf, "steel", 6); ks[0].len = 5; ks[0].cap = 15; ks[0].hash = 0x1111u;
        char long_s[] = "very_long_hoi4_modifier_token_name_2026";
        ks[1].ptr = long_s; ks[1].len = sizeof(long_s) - 1; ks[1].cap = 63; ks[1].hash = 0x2222u;
        struct ArrHdr { void* data; int32_t cap; int32_t size; } khdr{ks, 2, 2};
        void* vals_buf[3] = { reinterpret_cast<void*>(0xAA), reinterpret_cast<void*>(0xBB), reinterpret_cast<void*>(0xCC) };
        void* vals_ptr = vals_buf;
        MsvcHashedStr q1 = ks[0], q2 = ks[1], q3 = ks[0];
        q3.hash = 0x9999u;
        if (DetourFindByHashedString(reinterpret_cast<const uint8_t*>(&vals_ptr), reinterpret_cast<const uint8_t*>(&q1), reinterpret_cast<const uint8_t*>(&khdr)) != reinterpret_cast<void*>(0xBB) ||
            DetourFindByHashedString(reinterpret_cast<const uint8_t*>(&vals_ptr), reinterpret_cast<const uint8_t*>(&q2), reinterpret_cast<const uint8_t*>(&khdr)) != reinterpret_cast<void*>(0xCC) ||
            DetourFindByHashedString(reinterpret_cast<const uint8_t*>(&vals_ptr), reinterpret_cast<const uint8_t*>(&q3), reinterpret_cast<const uint8_t*>(&khdr)) != reinterpret_cast<void*>(0xAA)) {
            printf("[FAIL] W14.2 FindByHashedString mismatch\n");
            return false;
        }

        if (DetourFlipDir(0) != 2 || DetourFlipDir(1) != 1 || DetourFlipDir(2) != 0 || DetourFlipDir(99) != 1) {
            printf("[FAIL] W14.3 FlipDir mismatch\n");
            return false;
        }
    }
    printf("[PASS] SimAccel Bool-JIT/Sort/Hash unit tests (AND/NOR/OR Micro-JIT W^X, 10000x Parallel+Radix SortRender16, FindByHashedStr, FlipDir)\n");

    {
        static uint32_t s_rebuild_calls = 0u;
        s_rebuild_calls = 0u;
        const auto saved_orig = g_orig_enemies_rebuild_dty;
        const uint64_t saved_cnt = g_peace_area_rebuilds_saved;
        g_orig_enemies_rebuild_dty = +[]() { ++s_rebuild_calls; };
        {
            ScopedDeferEnemiesArea outer;
            for (int k = 0; k < 250; ++k) {
                ScopedDeferEnemiesArea inner;
                DetourEnemiesRebuildDirty();
            }
            if (s_rebuild_calls != 0u) {
                printf("[FAIL] W15.1 rebuilt prematurely inside batch scope\n");
                return false;
            }
            FlushDeferredEnemiesAreaNow();
            if (s_rebuild_calls != 1u) {
                printf("[FAIL] W15.1 FlushDeferredEnemiesAreaNow failed (%u)\n", s_rebuild_calls);
                return false;
            }
            DetourEnemiesRebuildDirty();
            DetourEnemiesRebuildDirty();
        }
        g_orig_enemies_rebuild_dty = saved_orig;
        if (s_rebuild_calls != 2u || (g_peace_area_rebuilds_saved - saved_cnt) != 252u) {
            printf("[FAIL] W15.1 Peace batch rebuild count mismatch (%u)\n", s_rebuild_calls);
            return false;
        }
        g_peace_area_rebuilds_saved = saved_cnt;

        alignas(64) uint8_t fake_gs[0x400]{};
        int32_t tag_map[8] = {0, 5, 2, 0, 0, 0, 0, 0};
        *reinterpret_cast<int32_t**>(fake_gs + 0x340) = tag_map;
        const uint8_t* fake_gs_ptr = fake_gs;
        const auto saved_gs = g_gamestate_slot;
        const auto saved_off_ti = g_off_gs_tag_to_idx;
        g_gamestate_slot = &fake_gs_ptr;
        g_off_gs_tag_to_idx = 0x340;

        alignas(64) uint8_t prov[0x100]{};
        void* p_areas_buf[8]{};
        int32_t p_idx_buf[8]{};
        *reinterpret_cast<void***>(prov + 0xC8) = p_areas_buf;
        *reinterpret_cast<int32_t*>(prov + 0xD0) = 8;
        *reinterpret_cast<int32_t*>(prov + 0xD4) = 0;
        *reinterpret_cast<int32_t**>(prov + 0xE0) = p_idx_buf;
        *reinterpret_cast<int32_t*>(prov + 0xE8) = 8;
        *reinterpret_cast<int32_t*>(prov + 0xEC) = 0;

        alignas(64) uint8_t area[0x40]{};
        uint8_t* prov_list[1] = { prov };
        *reinterpret_cast<uint32_t*>(area + 0x00) = 1u;
        *reinterpret_cast<uint8_t***>(area + 0x20) = prov_list;
        *reinterpret_cast<int32_t*>(area + 0x2C) = 1;

        alignas(64) uint8_t mgr[0x600]{};
        uint8_t* area_list[1] = { area };
        *reinterpret_cast<uint8_t***>(mgr + 0x578) = area_list;
        *reinterpret_cast<int32_t*>(mgr + 0x584) = 1;

        DetourEnemiesRegisterProvinces(mgr);
        g_gamestate_slot = saved_gs;
        g_off_gs_tag_to_idx = saved_off_ti;

        if (*reinterpret_cast<int32_t*>(prov + 0xD4) != 1 || p_areas_buf[0] != area ||
            *reinterpret_cast<int32_t*>(prov + 0xEC) != 6 ||
            p_idx_buf[0] != -1 || p_idx_buf[4] != -1 || p_idx_buf[5] != 0) {
            printf("[FAIL] W15.2 RegisterProvinces mismatch\n");
            return false;
        }
    }
    printf("[PASS] SimAccel peace/area unit tests (Peace Area-Rebuild Batching 252->2, RegisterProvinces hoisted+SSE2)\n");

    {
        auto ref_sqrt_wrap = [](int64_t v) -> int64_t {
            if (v <= 10000LL) {
                int64_t in = v * 100LL, out = 0;
                DetourFixedSqrt(&in, &out);
                return (out * 10000LL) / 100000LL;
            }
            int32_t k = 0;
            while (v >= 3000000000LL) {
                v = (v * 1000LL) / 100000LL;
                ++k;
            }
            int64_t out = 0;
            DetourFixedSqrt(&v, &out);
            for (int32_t i = 0; i < k; ++i) out *= 10LL;
            return out;
        };
        const int64_t sq_vals[] = {0, 1, 2, 99, 10000, 10001, 100000, 2999999999LL, 3000000000LL, 123456789012LL};
        for (int64_t v : sq_vals) {
            int64_t got = -1;
            DetourFixedSqrtWrapper(&v, &got);
            if (got != ref_sqrt_wrap(v)) {
                printf("[FAIL] W16.4 FixedSqrtWrapper mismatch v=%lld\n", static_cast<long long>(v));
                return false;
            }
        }

        alignas(64) uint8_t fake_map[0x300]{};
        alignas(64) uint8_t p1[0x100]{}, p2[0x100]{};
        const uint8_t* parrs[3] = {p1, p1, p2};
        *reinterpret_cast<const uint8_t***>(fake_map + 0x268) = parrs;
        *reinterpret_cast<int32_t*>(fake_map + 0x274) = 3;
        *reinterpret_cast<int32_t*>(fake_map + 0x40)  = 5632;
        *reinterpret_cast<int32_t*>(p1 + 0xB0) = 10;   *reinterpret_cast<int32_t*>(p1 + 0xB4) = 100;
        *reinterpret_cast<int32_t*>(p2 + 0xB0) = 5622; *reinterpret_cast<int32_t*>(p2 + 0xB4) = 100;
        int64_t d_out = -1;
        DetourMapGetDistance(fake_map, &d_out, 1, 2);
        int64_t d_ref = ref_sqrt_wrap(20LL * 20LL * 100000LL);
        if (d_out != d_ref) {
            printf("[FAIL] W16.3 MapGetDistance wrap mismatch (%lld vs %lld)\n",
                   static_cast<long long>(d_out), static_cast<long long>(d_ref));
            return false;
        }

        SupplyScoreItem16 sb[4]{};
        struct Arr16Hdr { void* data; int32_t cap; int32_t size; } ah{sb, 4, 0};
        uint16_t w0 = 7u, w2 = 13u; int64_t v8 = 987654LL;
        void* p_ins = DetourSupplyScoreEmplace16(reinterpret_cast<uint8_t*>(&ah), &w0, &w2, &v8);
        if (p_ins != &sb[0] || ah.size != 1 || sb[0].w0 != 7u || sb[0].w2 != 13u || sb[0].v8 != 987654LL) {
            printf("[FAIL] W16.5 SupplyScoreEmplace16 mismatch\n");
            return false;
        }

        uint64_t r17 = 0xCAFEBABE12345678ULL;
        auto nx17 = [&]() -> uint64_t { r17 ^= r17 << 13; r17 ^= r17 >> 7; r17 ^= r17 << 17; return r17; };
        alignas(16) uint8_t heap32_misaligned_raw[64 * sizeof(Heap32Elem) + 16]{};
        for (int iter = 0; iter < 1000; ++iter) {
            const int32_t n = 1 + static_cast<int32_t>(nx17() % 48u);
            auto* const heap32_a = reinterpret_cast<Heap32Elem*>(heap32_misaligned_raw + 8);
            std::memset(heap32_a, 0, static_cast<size_t>(n) * sizeof(Heap32Elem));
            for (int32_t i = 0; i < n; ++i) {
                heap32_a[i].cost    = static_cast<int64_t>((nx17() % 11u) - 5);
                heap32_a[i].flags19 = static_cast<uint8_t>((nx17() & 1u) << 2);
                heap32_a[i].w16     = static_cast<uint16_t>(i);
                heap32_a[i].w10     = static_cast<uint16_t>(nx17() & 0xFFFFu);
            }
            std::vector<Heap32Elem> heap32_b(heap32_a, heap32_a + n);
            struct HeapHdr { Heap32Elem* data; int32_t cap; int32_t size; } hh{heap32_a, n, n};
            for (int32_t s = n / 2 - 1; s >= 0; --s) {
                DetourHeap32SiftDown(reinterpret_cast<uint8_t*>(&hh), s);
                int32_t p = s;
                for (;;) {
                    const int32_t l = p * 2 + 1, r = l + 1;
                    if (l >= n) break;
                    int32_t b = l;
                    if (r < n && Heap32Higher(heap32_b[r], heap32_b[l])) b = r;
                    if (!Heap32Higher(heap32_b[b], heap32_b[p])) break;
                    std::swap(heap32_b[p], heap32_b[b]);
                    p = b;
                }
            }
            if (std::memcmp(heap32_a, heap32_b.data(), static_cast<size_t>(n) * sizeof(Heap32Elem)) != 0) {
                printf("[FAIL] W17.4 Heap32::SiftDown mismatch iter=%d n=%d\n", iter, n);
                return false;
            }
        }
    }
    printf("[PASS] SimAccel dist/emplace/heap32 unit tests (FixedSqrtWrap, MapGetDist, Emplace16, 1000x Heap32 Floyd-Sift)\n");

    {
        for (int64_t ph = -99999LL; ph <= 99999LL; ++ph) {
            const int32_t ref_p = static_cast<int32_t>((ph * 0x249F00LL) / 0x2540BE400LL) + 1;
            const int32_t opt_p = (static_cast<int32_t>(ph) * 3) / 12500 + 1;
            if (ref_p != opt_p) {
                printf("[FAIL] W18.2 WeatherHourly zero-IDIV mismatch phase=%lld (%d vs %d)\n",
                       static_cast<long long>(ph), ref_p, opt_p);
                return false;
            }
        }

        alignas(64) uint8_t vm_buckets[16 * 0x30]{};
        alignas(16) uint8_t fake_vmap[0x40]{};
        auto* rm = reinterpret_cast<RobinHoodMap*>(fake_vmap + 0x10);
        rm->buckets = vm_buckets; rm->pad10 = 1u; rm->mask = 7; rm->max_psl = 1;
        const char* kname = "GER_industrial_mobilization_var_2026";
        const uint64_t klen = std::strlen(kname);
        const uint32_t kh = Fnv1a32Exact(kname, static_cast<int32_t>(klen));
        uint8_t* slot = vm_buckets + (static_cast<int64_t>(kh & 7u) * 0x30);
        slot[4] = 1u;
        *reinterpret_cast<const char**>(slot + 0x08) = kname;
        *reinterpret_cast<uint64_t*>(slot + 0x18)    = klen;
        *reinterpret_cast<uint64_t*>(slot + 0x20)    = 63ULL;
        *reinterpret_cast<int64_t*>(slot + 0x28)     = 314159LL;

        StringViewArg sv_hit{kname, klen};
        StringViewArg sv_mis{"missing_var_name_xyz", 20};
        int64_t gv = 0;
        DetourVarMapGetVar(fake_vmap, &gv, &sv_hit, -777LL);
        if (gv != 314159LL || DetourVarMapHasVar(fake_vmap, &sv_hit) != 1u || DetourVarMapHasVar(fake_vmap, &sv_mis) != 0u) {
            printf("[FAIL] W18.9/W18.10 VarMapGetVar/HasVar mismatch\n");
            return false;
        }
        DetourVarMapGetVar(fake_vmap, &gv, &sv_mis, -777LL);
        if (gv != -777LL) {
            printf("[FAIL] W18.9 VarMapGetVar default mismatch\n");
            return false;
        }

        static const uint8_t* s_mock_tmap = nullptr;
        s_mock_tmap = fake_vmap;
        const auto saved_gtv = g_get_temp_varmap;
        g_get_temp_varmap = +[]() -> const uint8_t* { return s_mock_tmap; };
        alignas(16) uint8_t sv_obj[0xC0]{};
        *reinterpret_cast<uint32_t*>(sv_obj + 0x34) = 0x4C17u;
        *reinterpret_cast<uint32_t*>(sv_obj + 0x38) = 0x4C17u;
        sv_obj[0x0E] = 1u;
        *reinterpret_cast<const char**>(sv_obj + 0x70) = kname;
        *reinterpret_cast<uint64_t*>(sv_obj + 0x80)    = klen;
        *reinterpret_cast<uint64_t*>(sv_obj + 0x88)    = 63ULL;
        int64_t sv_out = -1;
        DetourScriptValEval(sv_obj, &sv_out, nullptr, nullptr, 0);
        if (sv_out != 314159LL) {
            g_get_temp_varmap = saved_gtv;
            printf("[FAIL] W18.8 ScriptValEval temp_var hit mismatch (%lld)\n", static_cast<long long>(sv_out));
            return false;
        }
        *reinterpret_cast<const char**>(sv_obj + 0x70) = sv_mis.ptr;
        *reinterpret_cast<uint64_t*>(sv_obj + 0x80)    = sv_mis.len;
        DetourScriptValEval(sv_obj, &sv_out, nullptr, nullptr, 0);
        g_get_temp_varmap = saved_gtv;
        if (sv_out != 0LL) {
            printf("[FAIL] W18.8 ScriptValEval temp_var miss mismatch (%lld)\n", static_cast<long long>(sv_out));
            return false;
        }

        alignas(64) uint8_t rh160_b[8 * 0xA0]{};
        alignas(16) uint8_t rh160_m[0x28]{};
        *reinterpret_cast<uint8_t**>(rh160_m + 0x08) = rh160_b;
        *reinterpret_cast<int32_t*>(rh160_m + 0x14)  = 3;
        rh160_b[2 * 0xA0 + 4] = 1u;
        *reinterpret_cast<uint32_t*>(rh160_b + 2 * 0xA0 + 8) = 77u;
        uint16_t k160 = 77u;
        RH160Result res160{};
        DetourRH160TryEmplace(rh160_m, &res160, 2, &k160);
        if (res160.slot != rh160_b + 2 * 0xA0 || res160.inserted != 0u) {
            printf("[FAIL] W19.3 RH160::TryEmplace hit fastpath mismatch\n");
            return false;
        }

        uint64_t r19 = 0x9E3779B97F4A7C15ULL;
        auto nx19 = [&]() -> float {
            r19 ^= r19 << 13; r19 ^= r19 >> 7; r19 ^= r19 << 17;
            return static_cast<float>(static_cast<int32_t>(r19 & 0x3FFu) - 512) * 0.25f;
        };
        for (int iter = 0; iter < 2000; ++iter) {
            float aabb[8]{};
            aabb[0] = nx19(); aabb[1] = nx19(); aabb[2] = nx19();
            aabb[3] = aabb[0] + std::abs(nx19()) + 0.1f;
            aabb[4] = aabb[1] + std::abs(nx19()) + 0.1f;
            aabb[5] = aabb[2] + std::abs(nx19()) + 0.1f;
            float pl[4][4]{};
            for (int p = 0; p < 4; ++p) {
                for (int c = 0; c < 4; ++c) pl[p][c] = nx19();
            }
            bool ref_cull = false;
            for (int p = 0; p < 4; ++p) {
                const float px = (pl[p][0] > 0.0f) ? aabb[0] : aabb[3];
                const float py = (pl[p][1] > 0.0f) ? aabb[1] : aabb[4];
                const float pz = (pl[p][2] > 0.0f) ? aabb[2] : aabb[5];
                const float dot = ((px * pl[p][0] + py * pl[p][1]) + pz * pl[p][2]) + pl[p][3];
                if (dot > 0.0f) { ref_cull = true; break; }
            }
            const __m128 vmin = _mm_loadu_ps(aabb);
            const __m128 vmax = _mm_loadu_ps(aabb + 3);
            const __m128 vzero = _mm_setzero_ps();
            bool sse_cull = false;
            for (int p = 0; p < 4; ++p) {
                const __m128 vp = _mm_loadu_ps(pl[p]);
                const __m128 m  = _mm_cmplt_ps(vzero, vp);
                __m128 v = _mm_or_ps(_mm_and_ps(vmin, m), _mm_andnot_ps(m, vmax));
                v = _mm_mul_ps(v, vp);
                v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55));
                v = _mm_add_ss(v, _mm_movehl_ps(v, v));
                v = _mm_add_ss(v, _mm_shuffle_ps(vp, vp, 0xFF));
                if (_mm_comigt_ss(v, vzero)) { sse_cull = true; break; }
            }
            if (ref_cull != sse_cull) {
                printf("[FAIL] W19.2 SSE2 Frustum parity mismatch iter=%d\n", iter);
                return false;
            }
        }
    }
    printf("[PASS] SimAccel weather/rh160/frustum unit tests (199999x Weather zero-IDIV, ScriptVal/VarMap zero-malloc, RH160 hit, 2000x SSE2 Frustum)\n");

    {
        alignas(16) uint8_t b_obj[0x30]{};
        alignas(16) uint8_t b_sub[0x60]{};
        *reinterpret_cast<uint8_t**>(b_obj + 0x18) = nullptr;
        int64_t b_out = -1;
        DetourBuildingHealthRatio(b_obj, &b_out);
        if (b_out != 0LL) {
            printf("[FAIL] W20.6 BuildingHealthRatio null sub mismatch\n");
            return false;
        }
        *reinterpret_cast<uint8_t**>(b_obj + 0x18) = b_sub;
        const int64_t dmgs[] = {0LL, 100LL, 50000LL, 99999LL, 1234567LL, -50000LL};
        for (int16_t mv = 0; mv <= 15; ++mv) {
            for (int16_t cv = 0; cv <= mv; ++cv) {
                for (int64_t dmg : dmgs) {
                    *reinterpret_cast<int16_t*>(b_sub + 0x40) = mv;
                    *reinterpret_cast<int16_t*>(b_sub + 0x42) = cv;
                    *reinterpret_cast<int64_t*>(b_sub + 0x48) = dmg;
                    int64_t got = -1;
                    DetourBuildingHealthRatio(b_obj, &got);
                    int64_t b_ref = 0;
                    if (mv == 0) {
                        b_ref = 0;
                    } else if (mv == cv) {
                        b_ref = 100000LL;
                    } else {
                        const int64_t q = (dmg * 100000LL) / 10000000LL;
                        b_ref = ((q + static_cast<int64_t>(cv) * 100000LL) * 100000LL) / (static_cast<int64_t>(mv) * 100000LL);
                    }
                    if (got != b_ref) {
                        printf("[FAIL] W20.6 BuildingHealthRatio mismatch mv=%d cv=%d dmg=%lld (%lld vs %lld)\n",
                               mv, cv, static_cast<long long>(dmg),
                               static_cast<long long>(got), static_cast<long long>(b_ref));
                        return false;
                    }
                }
            }
        }

        int64_t sq_a = 400000LL, sq_b = 900000LL, out_a = 0, out_b = 0;
        DetourFixedSqrt(&sq_a, &out_a);
        DetourFixedSqrt(&sq_b, &out_b);
        int64_t out_a2 = 0, out_b2 = 0;
        DetourFixedSqrt(&sq_a, &out_a2);
        DetourFixedSqrt(&sq_b, &out_b2);
        if (out_a != out_a2 || out_b != out_b2 || out_a <= 0 || out_b <= 0) {
            printf("[FAIL] W20.7a 2-way FixedSqrt cache mismatch\n");
            return false;
        }
    }
    printf("[PASS] SimAccel health/sqrt/csr unit tests (BuildingHealthRatio 0-IDIV parity, 2-way 4096 FixedSqrt, Naval Static CSR, Dijkstra Active-Port Shrink, SupplyScore Hub-Memo)\n");

    {
        alignas(64) uint8_t pb[16 * 0x18]{};
        const int64_t pmask = 7;
        const uint8_t* const pend = pb + (pmask + 1 + 2) * 0x18;
        auto ins_port = [&](int32_t pid, uint64_t val) {
            uint32_t h = static_cast<uint32_t>(pid);
            h = (h ^ (h >> 16)) * 0x45D9F3Bu;
            h = (h ^ (h >> 16)) * 0x45D9F3Bu;
            h = h ^ (h >> 16);
            int64_t idx = pmask & static_cast<int64_t>(static_cast<int32_t>(h));
            uint8_t psl = 1u;
            while (pb[idx * 0x18 + 4] != 0u) { ++idx; ++psl; }
            pb[idx * 0x18 + 4] = psl;
            *reinterpret_cast<int32_t*>(pb + idx * 0x18 + 8) = pid;
            *reinterpret_cast<uint64_t*>(pb + idx * 0x18 + 0x10) = val;
        };
        ins_port(101, 0x123456ULL);
        ins_port(202, 0ULL);
        if (!InlineProvinceHasPort(pb, pmask, pend, 101) ||
            InlineProvinceHasPort(pb, pmask, pend, 202) ||
            InlineProvinceHasPort(pb, pmask, pend, 303)) {
            printf("[FAIL] W21.2 InlineProvinceHasPort parity mismatch\n");
            return false;
        }

        struct FakeStr {
            union { char buf[16]; const char* ptr; };
            uint64_t len;
            uint64_t cap;
        };
        struct FakeVal { uint64_t pad0; uint64_t pad1; FakeStr key; };
        struct FakeNode { FakeVal* val; FakeNode* next; };
        FakeVal v1{}, v2{};
        std::memcpy(v1.key.buf, "GFX_btn", 8); v1.key.len = 7; v1.key.cap = 15;
        const char* long_s = "GFX_very_long_texture_name_12345";
        v2.key.ptr = long_s; v2.key.len = std::strlen(long_s); v2.key.cap = 63;
        auto hash61 = [](const char* s) -> uint32_t {
            uint32_t h = 0u;
            for (; *s; ++s) h = static_cast<uint32_t>(static_cast<int32_t>(h) + static_cast<int32_t>(static_cast<int8_t>(*s))) * 0x3Du;
            return h;
        };
        for (uint32_t cap : {16u, 17u}) {
            std::vector<FakeNode*> bkts(cap, nullptr);
            FakeNode n1{&v1, nullptr}, n2{&v2, nullptr};
            uint32_t bk1 = hash61("GFX_btn") % cap;
            uint32_t bk2 = hash61(long_s) % cap;
            n1.next = bkts[bk1]; bkts[bk1] = &n1;
            n2.next = bkts[bk2]; bkts[bk2] = &n2;
            struct FakeMap { uint32_t pad; uint32_t cap; FakeNode** bkts; } fm{0, cap, bkts.data()};
            FakeStr q_miss{}; std::memcpy(q_miss.buf, "GFX_nope", 9); q_miss.len = 8; q_miss.cap = 15;
            if (DetourStringHashMapFind(reinterpret_cast<const uint8_t*>(&fm), reinterpret_cast<const uint8_t*>(&v1.key)) != &v1 ||
                DetourStringHashMapFind(reinterpret_cast<const uint8_t*>(&fm), reinterpret_cast<const uint8_t*>(&v2.key)) != &v2 ||
                DetourStringHashMapFind(reinterpret_cast<const uint8_t*>(&fm), reinterpret_cast<const uint8_t*>(&q_miss)) != nullptr) {
                printf("[FAIL] W21.4 DetourStringHashMapFind mismatch cap=%u\n", cap);
                return false;
            }
        }
    }
    printf("[PASS] SimAccel port/strhash unit tests (InlineProvinceHasPort RH24, CPdxStringHashMap::Find SSO/heap/pow2+prime)\n");

    {
        const int64_t div_cases[] = {
            0LL, 1LL, -1LL, 99999LL, -99999LL, 100000LL, -100000LL,
            100001LL, -100001LL, 12345678901234LL, -12345678901234LL,
            90000000000000000LL, -90000000000000000LL
        };
        for (int64_t x : div_cases) {
            if (FixedDiv100kExact(x) != (x / 100000LL)) {
                printf("[FAIL] W22 FixedDiv100kExact mismatch x=%lld (%lld vs %lld)\n",
                       static_cast<long long>(x),
                       static_cast<long long>(FixedDiv100kExact(x)),
                       static_cast<long long>(x / 100000LL));
                return false;
            }
        }

        int32_t sp_lut[8] = {-1, 2, -1, 0, -1, -1, 1, -1};
        int32_t st_head[4] = {-1, 9, -1, -1};
        int32_t sr_head[4] = {-1, -1, 7, -1};
        alignas(8) uint8_t sp_arr[4 * 0xD8]{};
        alignas(8) uint8_t sp_map[0x70]{};
        *reinterpret_cast<int32_t**>(sp_map + 0x00) = sp_lut;
        *reinterpret_cast<uint8_t**>(sp_map + 0x18) = sp_arr;
        *reinterpret_cast<int32_t*>(sp_map + 0x20)  = 4;
        *reinterpret_cast<int32_t*>(sp_map + 0x24)  = 3;
        *reinterpret_cast<int32_t**>(sp_map + 0x48) = st_head;
        *reinterpret_cast<int32_t**>(sp_map + 0x60) = sr_head;

        alignas(8) uint8_t fake_st[0x60]{}; *reinterpret_cast<int32_t*>(fake_st + 0x58) = 1;
        alignas(8) uint8_t fake_sr[0x60]{}; *reinterpret_cast<int32_t*>(fake_sr + 0x58) = 2;
        alignas(8) uint8_t fake_prov5[0xE0]{};
        *reinterpret_cast<uint8_t**>(fake_prov5 + 0xC0) = fake_st;
        *reinterpret_cast<uint8_t**>(fake_prov5 + 0xC8) = fake_sr;
        static const uint8_t* s_w22_provs[8]{};
        s_w22_provs[5] = fake_prov5;
        static const uint8_t* const* s_w22_prov_arr_ptr = s_w22_provs;
        auto w22_vfn2 = [](const void*) -> const uint8_t* const* const* { return &s_w22_prov_arr_ptr; };
        using FnV2 = const uint8_t* const* const*(__fastcall*)(const void*);
        FnV2 w22_vtbl[3] = {nullptr, nullptr, +w22_vfn2};
        alignas(8) uint8_t fake_gs22[0x20]{};
        *reinterpret_cast<FnV2**>(fake_gs22 + 8) = w22_vtbl;
        const uint8_t* gs22_ptr = fake_gs22;
        const auto saved_gs22 = g_gamestate_slot;
        const void* fake_alloc_sig = reinterpret_cast<const void*>(0x12340000ULL);
        const void* fake_vtbl_sig  = reinterpret_cast<const void*>(0x56780000ULL);
        g_gamestate_slot    = &gs22_ptr;
        g_pdx_new_del_alloc = fake_alloc_sig;
        g_small_alloc_vtbl  = fake_vtbl_sig;

        uint8_t* ins_p = DetourSparseIndexedLookup(sp_map, 5);
        g_gamestate_slot    = saved_gs22;
        g_pdx_new_del_alloc = nullptr;
        g_small_alloc_vtbl  = nullptr;

        if (DetourSparseIndexedLookup(sp_map, 1) != sp_arr + 2 * 0xD8 ||
            ins_p != sp_arr + 3 * 0xD8 || sp_lut[5] != 3 ||
            *reinterpret_cast<uint16_t*>(ins_p + 0x00) != 5u ||
            *reinterpret_cast<int32_t*>(ins_p + 0x10) != 9 || st_head[1] != 5 ||
            *reinterpret_cast<int32_t*>(ins_p + 0x14) != 7 || sr_head[2] != 5 ||
            *reinterpret_cast<const void**>(ins_p + 0x28) != fake_alloc_sig ||
            *reinterpret_cast<void**>(ins_p + 0x30) != ins_p + 0x50 ||
            *reinterpret_cast<int32_t*>(ins_p + 0x38) != 8 ||
            *reinterpret_cast<const void**>(ins_p + 0x48) != fake_vtbl_sig ||
            *reinterpret_cast<const void**>(ins_p + 0xD0) != fake_alloc_sig) {
            printf("[FAIL] W22.3 DetourSparseIndexedLookup inline insert mismatch\n");
            return false;
        }

        alignas(8) uint8_t md_buckets[16 * 0x18]{};
        RobinHoodMap24 md_map{};
        md_map.buckets = md_buckets;
        md_map.mask    = 7;
        const int32_t test_pid = 42;
        uint32_t mh = static_cast<uint32_t>(test_pid);
        mh = (mh ^ (mh >> 16)) * 0x45D9F3Bu;
        mh = (mh ^ (mh >> 16)) * 0x45D9F3Bu;
        mh ^= (mh >> 16);
        uint8_t* mb = md_buckets + (static_cast<int32_t>(mh) & 7) * 0x18;
        mb[4] = 1u;
        *reinterpret_cast<int32_t*>(mb + 8) = test_pid;
        *reinterpret_cast<int64_t*>(mb + 0x10) = 777777LL;
        int64_t md_out = 0;
        uint32_t fake_tag = 0;
        DetourSupplyMemoLookup(nullptr, &md_out, test_pid, &fake_tag, &md_map);
        if (md_out != 777777LL) {
            printf("[FAIL] W22.4 DetourSupplyMemoLookup cache hit mismatch (%lld)\n",
                   static_cast<long long>(md_out));
            return false;
        }

        std::vector<RailHeapNode32> rh;
        RailHeapNode32 n_a{500000LL, 0, 10, 0, 0, 3, 2, 4, {}};
        RailHeapNode32 n_b{500000LL, 0,  5, 0, 0, 3, 2, 4, {}};
        RailHeapNode32 n_c{500000LL, 0, 99, 0, 0, 2, 2, 4, {}};
        RailHeapNode32 n_d{500000LL, 0,  1, 0, 0, 1, 2, 8, {}};
        RailHeapNode32 n_e{900000LL, 0, 50, 0, 0, 9, 3, 8, {}};
        RailHeapPush(rh, n_d);
        RailHeapPush(rh, n_a);
        RailHeapPush(rh, n_b);
        RailHeapPush(rh, n_e);
        RailHeapPush(rh, n_c);
        const uint16_t exp_order[5] = {50, 99, 5, 10, 1};
        for (int i = 0; i < 5; ++i) {
            const RailHeapNode32 top = RailHeapPop(rh);
            if (top.prov != exp_order[i]) {
                printf("[FAIL] W22.7 RailHeapPop order mismatch at %d (got %u, exp %u)\n",
                       i, top.prov, exp_order[i]);
                return false;
            }
        }
        const int64_t g1 = 50000LL, g2 = 500000LL, g3 = 1500000LL;
        const auto saved_g1 = g_rail_cap_g1, saved_g2 = g_rail_cap_g2, saved_g3 = g_rail_cap_g3;
        g_rail_cap_g1 = &g1; g_rail_cap_g2 = &g2; g_rail_cap_g3 = &g3;
        const int64_t rc = InlineRailCap(3, 80000LL);
        g_rail_cap_g1 = saved_g1; g_rail_cap_g2 = saved_g2; g_rail_cap_g3 = saved_g3;
        if (rc != 2970000LL) {
            printf("[FAIL] W22.7 InlineRailCap mismatch (%lld vs 2970000)\n", static_cast<long long>(rc));
            return false;
        }
    }
    printf("[PASS] SimAccel div/sparse/railheap unit tests (FixedDiv100kExact, SupplySparseProvGet, GetMinSupplyDist RH24, RailHeap Floyd-Sift, InlineRailCap)\n");

    {
        int32_t arr32[20];
        for (int32_t i = 0; i < 20; ++i) arr32[i] = 1000 + i * 7;
        alignas(8) uint8_t fake_obj32[0x360]{};
        *reinterpret_cast<int32_t**>(fake_obj32 + 0x340) = arr32;
        *reinterpret_cast<int32_t*>(fake_obj32 + 0x34C)  = 0;
        if (DetourGsFindInt32Arr(fake_obj32, 777) != 777) return false;
        *reinterpret_cast<int32_t*>(fake_obj32 + 0x34C)  = 20;
        for (int32_t i = 0; i < 20; ++i) {
            if (DetourGsFindInt32Arr(fake_obj32, 1000 + i * 7) != i) return false;
        }
        if (DetourGsFindInt32Arr(fake_obj32, 999999) != 0) return false;

        alignas(8) uint8_t p64_buckets[24 * 0x18]{};
        alignas(8) uint8_t p64_map[0x20]{};
        *reinterpret_cast<uint8_t**>(p64_map + 8) = p64_buckets;
        *reinterpret_cast<int32_t*>(p64_map + 0x14) = 15;
        const uint32_t k_hit[2]  = {1234u, 5678u};
        const uint32_t k_miss[2] = {1234u, 5679u};
        const uint64_t comb = (static_cast<uint64_t>(k_hit[0]) << 32) + static_cast<uint64_t>(k_hit[1]);
        const uint64_t prod = comb * 0x49631A45ULL;
        const int64_t bidx = (static_cast<int64_t>(static_cast<int32_t>(prod >> 32)) ^
                              static_cast<int64_t>(static_cast<int32_t>(prod))) & 15LL;
        uint8_t* pb0 = p64_buckets + bidx * 0x18LL;
        uint8_t* pb1 = pb0 + 0x18;
        pb0[4] = 1u; *reinterpret_cast<uint32_t*>(pb0 + 8) = 1u; *reinterpret_cast<uint32_t*>(pb0 + 12) = 2u;
        pb1[4] = 2u; *reinterpret_cast<uint32_t*>(pb1 + 8) = k_hit[0]; *reinterpret_cast<uint32_t*>(pb1 + 12) = k_hit[1];
        *reinterpret_cast<uint64_t*>(pb1 + 0x10) = 0xCAFEBABE12345678ULL;
        void* found_v = DetourRH24Pair64Find(p64_map, k_hit);
        if (found_v != pb1 + 0x10 || *reinterpret_cast<uint64_t*>(found_v) != 0xCAFEBABE12345678ULL) return false;
        if (DetourRH24Pair64Find(p64_map, k_miss) != nullptr) return false;

        alignas(8) uint8_t rng_elems[2 * 0xD8]{};
        const void* fake_svt = reinterpret_cast<const void*>(0xAABBCCDDULL);
        const auto saved_svt = g_small_alloc_vtbl;
        g_small_alloc_vtbl = fake_svt;
        for (int e = 0; e < 2; ++e) {
            uint8_t* el = rng_elems + e * 0xD8;
            *reinterpret_cast<void**>(el + 0x30) = el + 0x50;
            *reinterpret_cast<int32_t*>(el + 0x38) = 8;
            *reinterpret_cast<int32_t*>(el + 0x3C) = 3;
            *reinterpret_cast<void**>(el + 0x40) = el + 0x48;
            *reinterpret_cast<const void**>(el + 0x48) = fake_svt;
        }
        uint8_t* rng_ptr = rng_elems;
        DetourSupplyProvRangeDtor(&rng_ptr, 0, 2);
        g_small_alloc_vtbl = saved_svt;
        for (int e = 0; e < 2; ++e) {
            uint8_t* el = rng_elems + e * 0xD8;
            if (*reinterpret_cast<void**>(el + 0x30) != nullptr ||
                *reinterpret_cast<int32_t*>(el + 0x38) != 0 ||
                *reinterpret_cast<int32_t*>(el + 0x3C) != 0) return false;
        }

        uint32_t t2i23[8] = {0, 2, 1, 3, 0, 0, 0, 0};
        alignas(8) uint8_t fgs23[0x360]{};
        *reinterpret_cast<uint32_t**>(fgs23 + 0x340) = t2i23;
        const uint8_t* fgs23_ptr = fgs23;
        const auto saved_gs23 = g_gamestate_slot;
        const auto saved_off23 = g_off_gs_tag_to_idx;
        g_gamestate_slot = &fgs23_ptr;
        g_off_gs_tag_to_idx = 0x340u;
        alignas(8) uint8_t cslot2[0x100]{};
        *reinterpret_cast<uint64_t*>(cslot2 + 0xF0) = 0x1122334455667788ULL;
        uint8_t* tbl23[4] = {nullptr, nullptr, cslot2, nullptr};
        alignas(8) uint8_t obj23[0x40]{};
        *reinterpret_cast<uint8_t***>(obj23 + 0x30) = tbl23;
        uint32_t tag_arg = 1u;
        DetourClearCountrySlotF0(obj23, &tag_arg);
        g_gamestate_slot = saved_gs23;
        g_off_gs_tag_to_idx = saved_off23;
        if (*reinterpret_cast<uint64_t*>(cslot2 + 0xF0) != 0ULL) return false;
    }
    printf("[PASS] SimAccel sse2/pair64/dtor unit tests (8-Wide SSE2 FindInt32Arr, RH24Pair64Find, SupplyProvRangeDtor SmallBuf, ClearCountrySlotF0)\n");

    {
        alignas(8) uint8_t objs25[16 * 0x10]{};
        const uint8_t* ptrs25[16]{};
        for (int32_t i = 0; i < 16; ++i) {
            ptrs25[i] = objs25 + i * 0x10;
            *reinterpret_cast<int32_t*>(objs25 + i * 0x10 + 8) = (i == 0) ? -1 : (100 + i * 13);
        }
        alignas(8) uint8_t arr25[0x18]{};
        *reinterpret_cast<const uint8_t***>(arr25) = ptrs25;
        *reinterpret_cast<int32_t*>(arr25 + 0x0C)  = 16;
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t i = 1; i < 16; ++i) {
                if (DetourFindObjById8(arr25, 100 + i * 13) != ptrs25[i]) return false;
            }
            if (DetourFindObjById8(arr25, 99999) != ptrs25[0]) return false;
        }

        struct EquipKeyObj { uint8_t pad[0x478]; int32_t id; };
        auto* eobjs = new EquipKeyObj[12]{};
        for (int32_t i = 0; i < 12; ++i) eobjs[i].id = 10 + i * 5;
        struct SelfEnt24 { const EquipKeyObj* obj; int64_t pad8; int64_t val10; };
        SelfEnt24 self_ents[8]{};
        for (int32_t i = 0; i < 8; ++i) {
            self_ents[i].obj   = &eobjs[i + 1];
            self_ents[i].val10 = 1000LL * (i + 1);
        }
        alignas(8) uint8_t self_vec[0x20]{};
        *reinterpret_cast<SelfEnt24**>(self_vec + 8) = self_ents;
        *reinterpret_cast<int32_t*>(self_vec + 0x14) = 8;

        struct OtherEnt16 { const EquipKeyObj* obj; int64_t val8; };
        OtherEnt16 o16[4] = {
            {&eobjs[0], 1000LL},
            {&eobjs[2], 2000LL},
            {&eobjs[7], 3000LL},
            {&eobjs[11], 4000LL}
        };
        alignas(8) uint8_t o16_vec[0x20]{};
        *reinterpret_cast<OtherEnt16**>(o16_vec + 8) = o16;
        *reinterpret_cast<int32_t*>(o16_vec + 0x14)  = 4;
        int64_t out16 = 0;
        DetourSortedEquipRatio<0x10u, 0x08u>(self_vec, &out16, o16_vec);
        if (out16 != 90000LL) { delete[] eobjs; return false; }

        struct OtherEnt24 { const EquipKeyObj* obj; int64_t pad8; int64_t val10; };
        OtherEnt24 o24[3] = {
            {&eobjs[1], 0, 5000LL},
            {&eobjs[8], 0, 5000LL},
            {&eobjs[9], 0, 10000LL}
        };
        alignas(8) uint8_t o24_vec[0x20]{};
        *reinterpret_cast<OtherEnt24**>(o24_vec + 8) = o24;
        *reinterpret_cast<int32_t*>(o24_vec + 0x14)  = 3;
        int64_t out24 = 0;
        DetourSortedEquipRatio<0x18u, 0x10u>(self_vec, &out24, o24_vec);
        delete[] eobjs;
        if (out24 != 45000LL) return false;
    }
    printf("[PASS] SimAccel objid/equipratio unit tests (FindObjById8 TLS O(1) Cache, SortedEquipRatio16/24 Binary Search)\n");

    {
        static uint32_t s_cat_mask_calls = 0;
        s_cat_mask_calls = 0;
        auto fake_sub_mask = [](const uint8_t*) noexcept -> uint64_t {
            ++s_cat_mask_calls;
            return 0x10ULL;
        };
        auto fake_id_mask = [](int32_t id) noexcept -> uint64_t {
            return (id == 777) ? 0x10ULL : 0x01ULL;
        };
        const auto saved_sm = g_fn_subunit_cat_mask;
        const auto saved_im = g_fn_cat_id_to_mask;
        g_fn_subunit_cat_mask = fake_sub_mask;
        g_fn_cat_id_to_mask   = fake_id_mask;

        auto* su_buf = new uint8_t[0x600]{};
        auto* ar_buf = new uint8_t[0x600]{};
        auto* pa_buf = new uint8_t[0x20]{};
        *reinterpret_cast<int32_t*>(su_buf + 8) = 101;
        *reinterpret_cast<uint8_t**>(su_buf + 0x538) = ar_buf;
        *reinterpret_cast<int32_t*>(ar_buf + 8) = 202;
        *reinterpret_cast<uint8_t**>(ar_buf + 0x548) = pa_buf;
        *reinterpret_cast<int32_t*>(pa_buf + 8) = 303;

        int32_t lst_a[6] = {1, 2, 3, 4, 202, 5};
        int32_t lst_b[5] = {1, 2, 3, 777, 5};
        int32_t lst_c[5] = {1, 2, 3, 4, 5};
        alignas(8) uint8_t arr_w26[0x18]{};
        *reinterpret_cast<int32_t**>(arr_w26) = lst_a;
        *reinterpret_cast<int32_t*>(arr_w26 + 0x0C) = 6;
        const uint8_t r_a = DetourSubUnitMatchesList(su_buf, arr_w26);
        *reinterpret_cast<int32_t**>(arr_w26) = lst_b;
        *reinterpret_cast<int32_t*>(arr_w26 + 0x0C) = 5;
        const uint8_t r_b = DetourSubUnitMatchesList(su_buf, arr_w26);
        *reinterpret_cast<int32_t**>(arr_w26) = lst_c;
        *reinterpret_cast<int32_t*>(arr_w26 + 0x0C) = 5;
        const uint8_t r_c = DetourSubUnitMatchesList(su_buf, arr_w26);

        g_fn_subunit_cat_mask = saved_sm;
        g_fn_cat_id_to_mask   = saved_im;
        delete[] su_buf;
        delete[] ar_buf;
        delete[] pa_buf;
        if (r_a != 1u || r_b != 1u || r_c != 0u || s_cat_mask_calls != 2u) return false;

        auto* p0 = new uint8_t[0xB0]{};
        auto* p1 = new uint8_t[0xB0]{};
        auto* p2 = new uint8_t[0xB0]{};
        *reinterpret_cast<int32_t*>(p0 + 0xA4) = 10;
        *reinterpret_cast<int32_t*>(p1 + 0xA4) = 50;
        *reinterpret_cast<int32_t*>(p2 + 0xA4) = 99;
        const uint8_t* plist_ptrs[3] = {p0, p1, p2};
        alignas(8) uint8_t plist[0x30]{};
        *reinterpret_cast<const uint8_t***>(plist + 0x18) = plist_ptrs;
        *reinterpret_cast<int32_t*>(plist + 0x24) = 3;

        int32_t pairs26[8] = {10, 0, 30, 1, 50, 2, 70, -1};
        auto* nodes26 = new uint8_t[3 * 0xE8]{};
        *reinterpret_cast<int64_t*>(nodes26 + 0 * 0xE8 + 0x78) = 12000LL;
        *reinterpret_cast<int64_t*>(nodes26 + 1 * 0xE8 + 0x78) = 99000LL;
        *reinterpret_cast<int64_t*>(nodes26 + 2 * 0xE8 + 0x78) = 45000LL;
        auto* sub26 = new uint8_t[0x300]{};
        *reinterpret_cast<uint8_t**>(sub26 + 0xB8) = nodes26;
        *reinterpret_cast<int32_t**>(sub26 + 0x2C0) = pairs26;
        *reinterpret_cast<int32_t*>(sub26 + 0x2CC) = 4;
        auto* self26 = new uint8_t[0x90]{};
        *reinterpret_cast<uint8_t**>(self26 + 0x80) = sub26;
        int64_t max_out = -1;
        DetourSupplyMaxProvVal(self26, &max_out, plist);
        delete[] p0; delete[] p1; delete[] p2; delete[] nodes26; delete[] sub26; delete[] self26;
        if (max_out != 45000LL) return false;

        auto* tbl70 = new uint8_t[4 * 0x38]{};
        tbl70[1 * 0x38 + 0x30] = 1; tbl70[1 * 0x38 + 0x31] = 0;
        tbl70[2 * 0x38 + 0x30] = 1; tbl70[2 * 0x38 + 0x31] = 1;
        tbl70[3 * 0x38 + 0x30] = 0; tbl70[3 * 0x38 + 0x31] = 1;
        uint32_t f1_data[3] = {0x08000001u, 0x00000002u, 0x38000003u};
        uint32_t f2_data[2] = {0x08000002u, 0x08000001u};
        auto* fronts26 = new uint8_t[3 * 0x38]{};
        *reinterpret_cast<uint32_t**>(fronts26 + 1 * 0x38) = f1_data;
        *reinterpret_cast<int32_t*>(fronts26 + 1 * 0x38 + 0x0C) = 3;
        *reinterpret_cast<uint32_t**>(fronts26 + 2 * 0x38) = f2_data;
        *reinterpret_cast<int32_t*>(fronts26 + 2 * 0x38 + 0x0C) = 2;
        uint64_t out_arr26[4]{};
        auto* fself26 = new uint8_t[0x140]{};
        *reinterpret_cast<uint8_t**>(fself26 + 0x70) = tbl70;
        *reinterpret_cast<uint8_t**>(fself26 + 0x88) = fronts26;
        *reinterpret_cast<int32_t*>(fself26 + 0x94)  = 3;
        *reinterpret_cast<uint64_t**>(fself26 + 0x118) = out_arr26;
        *reinterpret_cast<int32_t*>(fself26 + 0x120) = 4;
        *reinterpret_cast<int32_t*>(fself26 + 0x124) = 99;
        DetourUpdateFrontFlags(fself26);
        const bool ok_f =
            f1_data[0] == 0x18000001u && f1_data[1] == 0x00000002u && f1_data[2] == 0x08000003u &&
            fronts26[1 * 0x38 + 0x30] == 1u && fronts26[1 * 0x38 + 0x31] == 0u &&
            f2_data[0] == 0x38000002u && f2_data[1] == 0x18000001u &&
            fronts26[2 * 0x38 + 0x30] == 2u && fronts26[2 * 0x38 + 0x31] == 1u &&
            *reinterpret_cast<int32_t*>(fself26 + 0x124) == 1 && out_arr26[0] == 2ULL;
        delete[] tbl70; delete[] fronts26; delete[] fself26;
        if (!ok_f) return false;
    }
    printf("[PASS] SimAccel subunit/front unit tests (SubUnitMatchesList SSE2+Hoist, SupplyMaxProvVal, UpdateFrontFlags)\n");

    {
        void* pA = reinterpret_cast<void*>(0x1111);
        void* pB = reinterpret_cast<void*>(0x2222);
        void* pC = reinterpret_cast<void*>(0x3333);
        void* pZ = reinterpret_cast<void*>(0x9999);
        void* ptrs[7] = { pA, pB, pC, pB, pA, pB, pC };
        alignas(8) uint8_t arr27[0x18]{};
        *reinterpret_cast<void***>(arr27) = ptrs;
        *reinterpret_cast<int32_t*>(arr27 + 0x0C) = 7;
        if (DetourRemovePtrArr(arr27, &pZ) != 0) return false;
        if (*reinterpret_cast<int32_t*>(arr27 + 0x0C) != 7) return false;
        if (DetourRemovePtrArr(arr27, &pB) != 3) return false;
        if (*reinterpret_cast<int32_t*>(arr27 + 0x0C) != 4) return false;
        if (ptrs[0] != pA || ptrs[1] != pC || ptrs[2] != pA || ptrs[3] != pC) return false;

        struct Entry12 { uint32_t pad; uint32_t lo; uint32_t hi; };
        static_assert(sizeof(Entry12) == 12);
        Entry12 ents[5] = {
            {0, 10u, 1u}, {0, 20u, 1u}, {0, 5u, 2u}, {0, 0xFFFFFFFFu, 2u}, {0, 0u, 3u}
        };
        alignas(8) uint8_t e12_arr[0x18]{};
        *reinterpret_cast<Entry12**>(e12_arr) = ents;
        *reinterpret_cast<int32_t*>(e12_arr + 0x0C) = 5;
        Entry12 q_hit{0, 0xFFFFFFFFu, 2u};
        Entry12 q_miss{0, 6u, 2u};
        if (DetourFindSortedEntry12(e12_arr, reinterpret_cast<const uint8_t*>(&q_hit)) !=
            reinterpret_cast<const uint8_t*>(&ents[3])) return false;
        if (DetourFindSortedEntry12(e12_arr, reinterpret_cast<const uint8_t*>(&q_miss)) !=
            reinterpret_cast<const uint8_t*>(ents + 5)) return false;

        auto* gs27 = new uint8_t[0x400]{};
        auto* c0   = new uint8_t[0x1210]{};
        auto* c1   = new uint8_t[0x1210]{};
        auto* d0   = new uint8_t[0x800]{};
        uint8_t rel_no[16]{}; rel_no[8] = 1u;
        uint8_t rel_yes[16]{}; rel_yes[8] = 2u;
        const uint8_t* rel_tbl[8]{};
        rel_tbl[3] = rel_no;
        rel_tbl[5] = rel_yes;
        *reinterpret_cast<const uint8_t***>(d0 + 0x788) = rel_tbl;
        *reinterpret_cast<uint8_t**>(c0 + 0x11F8) = d0;
        *reinterpret_cast<uint32_t*>(c0 + 8) = 1u;
        *reinterpret_cast<uint32_t*>(c1 + 8) = 2u;
        uint32_t t2i[8]{}; t2i[1] = 3u; t2i[2] = 5u;
        const uint8_t* clist[2] = { c0, c1 };
        *reinterpret_cast<const uint8_t***>(gs27 + 0x310) = clist;
        *reinterpret_cast<int32_t*>(gs27 + 0x31C) = 2;
        *reinterpret_cast<uint32_t**>(gs27 + 0x340) = t2i;
        const uint8_t* saved_gs_ptr = gs27;
        const auto saved_slot = g_gamestate_slot;
        const auto saved_oc   = g_off_gs_countries;
        const auto saved_ot   = g_off_gs_tag_to_idx;
        g_gamestate_slot = &saved_gs_ptr;
        g_off_gs_countries = 0x310u;
        g_off_gs_tag_to_idx = 0x340u;
        const uint8_t hit_r2 = DetourAnyCtryRelState2(nullptr, c0);
        rel_yes[8] = 0u;
        const uint8_t miss_r2 = DetourAnyCtryRelState2(nullptr, c0);
        g_gamestate_slot = saved_slot;
        g_off_gs_countries = saved_oc;
        g_off_gs_tag_to_idx = saved_ot;
        delete[] gs27; delete[] c0; delete[] c1; delete[] d0;
        if (hit_r2 != 1u || miss_r2 != 0u) return false;

        g_session_bus.Reset();
        g_last_gs_countries_ptr.store(0u, std::memory_order_relaxed);
        g_last_gs_tag_idx_ptr.store(0u, std::memory_order_relaxed);
        g_session_bus.RegisterReadOnlyCache(&OnSessionReadOnlyReset);
        g_lifecycle_world_resets.store(0u, std::memory_order_relaxed);
        auto* mock_gs_a = new uint8_t[0x400]{};
        auto* mock_gs_b = new uint8_t[0x400]{};
        *reinterpret_cast<uintptr_t*>(mock_gs_a + g_off_gs_countries)  = 0xAAA10000ULL;
        *reinterpret_cast<uintptr_t*>(mock_gs_a + g_off_gs_tag_to_idx) = 0xAAA20000ULL;
        *reinterpret_cast<uintptr_t*>(mock_gs_b + g_off_gs_countries)  = 0xBBB10000ULL;
        *reinterpret_cast<uintptr_t*>(mock_gs_b + g_off_gs_tag_to_idx) = 0xBBB20000ULL;
        PollGameWorldLifecycle(mock_gs_a);
        PollGameWorldLifecycle(mock_gs_a);
        PollGameWorldLifecycle(mock_gs_b);
        delete[] mock_gs_a;
        delete[] mock_gs_b;
        if (g_lifecycle_world_resets.load(std::memory_order_relaxed) != 1u) return false;
        auto* n_root = new uint8_t[0x140]{};
        auto* n_ch0  = new uint8_t[0x140]{};
        auto* n_ch1  = new uint8_t[0x140]{};
        auto* n_gc0  = new uint8_t[0x140]{};
        *reinterpret_cast<float*>(n_root + 0x80) = 10.0f;
        *reinterpret_cast<float*>(n_root + 0x84) = 20.0f;
        *reinterpret_cast<float*>(n_root + 0x124) = 0.5f;
        *reinterpret_cast<float*>(n_ch0 + 0x80) = 3.0f;
        *reinterpret_cast<float*>(n_ch0 + 0x84) = 4.0f;
        *reinterpret_cast<float*>(n_ch0 + 0x124) = 0.5f;
        *reinterpret_cast<float*>(n_ch1 + 0x80) = -2.0f;
        *reinterpret_cast<float*>(n_ch1 + 0x84) = 5.0f;
        *reinterpret_cast<float*>(n_ch1 + 0x124) = 1.0f;
        *reinterpret_cast<float*>(n_gc0 + 0x80) = 1.5f;
        *reinterpret_cast<float*>(n_gc0 + 0x84) = 2.5f;
        *reinterpret_cast<float*>(n_gc0 + 0x124) = 0.5f;
        uint8_t* root_ch[2] = { n_ch0, n_ch1 };
        uint8_t* ch0_ch[1]  = { n_gc0 };
        *reinterpret_cast<uint8_t***>(n_root + 0xD0) = root_ch;
        *reinterpret_cast<int32_t*>(n_root + 0xDC)   = 2;
        *reinterpret_cast<uint8_t***>(n_ch0 + 0xD0)  = ch0_ch;
        *reinterpret_cast<int32_t*>(n_ch0 + 0xDC)    = 1;
        *reinterpret_cast<uint32_t*>(n_gc0 + 0xC8)   = 99u;
        const float base_pos[2] = { 100.0f, 200.0f };
        DetourUpdate2DTreeTransform(n_root, base_pos, 0.8f);
        const bool ok_2d =
            *reinterpret_cast<float*>(n_root + 0xC0) == 110.0f &&
            *reinterpret_cast<float*>(n_root + 0xC4) == 220.0f &&
            *reinterpret_cast<float*>(n_root + 0x90) == (0.8f * 0.5f) &&
            *reinterpret_cast<float*>(n_ch1 + 0xC0)  == 108.0f &&
            *reinterpret_cast<float*>(n_ch1 + 0xC4)  == 225.0f &&
            *reinterpret_cast<float*>(n_gc0 + 0xC0)  == 114.5f &&
            *reinterpret_cast<float*>(n_gc0 + 0xC4)  == 226.5f &&
            *reinterpret_cast<uint32_t*>(n_gc0 + 0xC8) == 0u &&
            *reinterpret_cast<float*>(n_gc0 + 0xA4)  == (((0.8f * 0.5f) * 0.5f) * 0.5f);
        delete[] n_root; delete[] n_ch0; delete[] n_ch1; delete[] n_gc0;
        if (!ok_2d) return false;

        {
            struct FakeChild {
                const void* const* vt;
                int id;
            };
            static auto eval_true  = +[](const void* p, void*) -> uint8_t { return (*reinterpret_cast<const FakeChild*>(p)).id == 1 ? 1u : 0u; };
            static auto eval_false = +[](const void* p, void*) -> uint8_t { return (*reinterpret_cast<const FakeChild*>(p)).id == 2 ? 1u : 0u; };
            static auto opt_zero   = +[](const void*) -> uint8_t { return 0u; };
            static const void* vt_a[4] = { nullptr, nullptr, reinterpret_cast<const void*>(opt_zero), reinterpret_cast<const void*>(eval_true) };
            static const void* vt_b[4] = { nullptr, nullptr, reinterpret_cast<const void*>(opt_zero), reinterpret_cast<const void*>(eval_false) };

            const uint64_t compiled_before = g_bool_trig_compiled.load(std::memory_order_relaxed);
            alignas(8) uint8_t stack_trig[0x40]{};
            FakeChild ch_s{ vt_a, 1 };
            const void* arr_s[1] = { &ch_s };
            *reinterpret_cast<const void***>(stack_trig + 0x08) = arr_s;
            *reinterpret_cast<int32_t*>(stack_trig + 0x14) = 1;
            for (int jit_i = 0; jit_i < 32; ++jit_i) {
                if (DetourBoolTriggerEval<ckit::jit::TrigBoolMode::And>(stack_trig, nullptr) != 1u) return false;
            }
            if (g_bool_trig_compiled.load(std::memory_order_relaxed) != compiled_before) return false;

            auto* meta_trig = new uint8_t[0x40]{};
            *reinterpret_cast<const void***>(meta_trig + 0x08) = arr_s;
            *reinterpret_cast<int32_t*>(meta_trig + 0x14) = 1;
            *reinterpret_cast<uint32_t*>(meta_trig + 0x24) = 0x800u;
            for (int jit_i = 0; jit_i < 32; ++jit_i) {
                if (DetourBoolTriggerEval<ckit::jit::TrigBoolMode::And>(meta_trig, nullptr) != 1u) {
                    delete[] meta_trig;
                    return false;
                }
            }
            delete[] meta_trig;
            if (g_bool_trig_compiled.load(std::memory_order_relaxed) != compiled_before) return false;

            FakeChild ch1{ vt_a, 1 };
            FakeChild ch2{ vt_b, 2 };
            const uint8_t* arr_h[1] = { reinterpret_cast<const uint8_t*>(&ch1) };
            const uint64_t fp1 = FingerprintBoolChildren(arr_h, 1);
            ch1.vt = vt_b;
            const uint64_t fp2 = FingerprintBoolChildren(arr_h, 1);
            arr_h[0] = reinterpret_cast<const uint8_t*>(&ch2);
            const uint64_t fp3 = FingerprintBoolChildren(arr_h, 1);
            if (fp1 == 0ULL || fp1 == fp2 || fp1 == fp3 || fp2 == fp3) return false;
        }
    }
    printf("[PASS] SimAccel main-thread/2d/bus unit tests (SSE2 RemovePtrArr, 64-bit FindSortedEntry12, Inlined AnyCtryRelState2, Iterative 2DTree, SessionLifecycleBus, JIT Stack/Meta/LIFO Guard)\n");

    if (!RunLateAccelUnitTests()) {
        return false;
    }
    if (!RunLptSchedUnitTests()) {
        return false;
    }
    if (!RunCollapseAccelUnitTests()) {
        return false;
    }

    {
        for (uint32_t i = 0u; i < 128u; ++i) g_mod_flags[i] = 0x81u;
        ModEntry mod_buf[65]{};
        for (int32_t n = 1; n <= 65; ++n) {
            for (int32_t i = 0; i < n; ++i) {
                mod_buf[i].id  = static_cast<uint32_t>((i / 2) * 3 + 2);
                mod_buf[i].val = static_cast<int64_t>(i + 1) * 100LL;
            }
            const CModifierView mv{ mod_buf, n, n };
            for (uint32_t q = 0u; q <= 105u; ++q) {
                int64_t expected = 0LL;
                for (int32_t i = 0; i < n; ++i) {
                    if (mod_buf[i].id == q) { expected = mod_buf[i].val; break; }
                }
                int64_t got = -1LL;
                DetourModifierGetValue(&mv, &got, q);
                if (got != expected) {
                    printf("[FAIL] DetourModifierGetValue branchless mismatch n=%d q=%u got=%lld exp=%lld\n",
                           n, q, static_cast<long long>(got), static_cast<long long>(expected));
                    return false;
                }
            }
        }
    }

    {
        auto make_key = [](uint8_t* slot, const char* s, uint32_t h) {
            std::memset(slot, 0, 40u);
            const size_t len = std::strlen(s);
            if (len <= 15u) {
                std::memcpy(slot, s, len + 1u);
                *reinterpret_cast<uint64_t*>(slot + 0x18) = 15ULL;
            } else {
                *reinterpret_cast<const char**>(slot) = s;
                *reinterpret_cast<uint64_t*>(slot + 0x18) = 31ULL;
            }
            *reinterpret_cast<uint64_t*>(slot + 0x10) = len;
            *reinterpret_cast<uint32_t*>(slot + 0x20) = h;
        };
        algo::TlsHashedStrIndex idx_cache;
        uint8_t keys_buf[32 * 40]{};
        char names[32][32]{};
        for (int i = 0; i < 20; ++i) {
            _snprintf_s(names[i], sizeof(names[i]), _TRUNCATE, "token_key_%02d", i);
            make_key(keys_buf + i * 40, names[i], Fnv1a32Exact(names[i], static_cast<int32_t>(std::strlen(names[i]))));
        }
        for (int i = 0; i < 20; ++i) {
            const uint32_t h = Fnv1a32Exact(names[i], static_cast<int32_t>(std::strlen(names[i])));
            if (idx_cache.Find(keys_buf, 20, h, std::strlen(names[i]), names[i], 2ULL) != i) {
                printf("[FAIL] TlsHashedStrIndex initial lookup failed at %d\n", i);
                return false;
            }
        }
        make_key(keys_buf + 20 * 40, names[3], Fnv1a32Exact(names[3], static_cast<int32_t>(std::strlen(names[3]))));
        const char* long_tok = "very_long_database_token_name_21";
        const uint32_t h_long = Fnv1a32Exact(long_tok, static_cast<int32_t>(std::strlen(long_tok)));
        make_key(keys_buf + 21 * 40, long_tok, h_long);
        const uint32_t h3 = Fnv1a32Exact(names[3], static_cast<int32_t>(std::strlen(names[3])));
        if (idx_cache.Find(keys_buf, 22, h3, std::strlen(names[3]), names[3], 2ULL) != 3 ||
            idx_cache.Find(keys_buf, 22, h_long, std::strlen(long_tok), long_tok, 2ULL) != 21 ||
            idx_cache.Find(keys_buf, 22, 0x12345678u, 4ULL, "nope", 2ULL) != -1) {
            printf("[FAIL] TlsHashedStrIndex incremental append/first-occurrence check failed\n");
            return false;
        }
        const char* repl_tok = "replaced_token_05";
        const uint32_t h_repl = Fnv1a32Exact(repl_tok, static_cast<int32_t>(std::strlen(repl_tok)));
        make_key(keys_buf + 5 * 40, repl_tok, h_repl);
        if (idx_cache.Find(keys_buf, 22, h_repl, std::strlen(repl_tok), repl_tok, 4ULL) != 5 ||
            idx_cache.Find(keys_buf, 22, h_repl, std::strlen(repl_tok), repl_tok, 5ULL) != 5) {
            printf("[FAIL] TlsHashedStrIndex epoch rebuild / odd-epoch bypass failed\n");
            return false;
        }
    }

    {
        alignas(16) uint8_t bkts[12 * 0x30]{};
        bkts[11 * 0x30 + 4] = 0xFFu;
        alignas(8) uint8_t vmap[0x40]{};
        *reinterpret_cast<uint8_t**>(vmap + 0x18) = bkts;
        *reinterpret_cast<int32_t*>(vmap + 0x20)  = 3;
        *reinterpret_cast<int32_t*>(vmap + 0x24)  = 7;
        vmap[0x28] = 3u;
        bkts[2 * 0x30 + 4] = 1u; bkts[2 * 0x30 + 8] = 'a'; *reinterpret_cast<uint64_t*>(bkts + 2 * 0x30 + 0x18) = 1ULL; *reinterpret_cast<uint64_t*>(bkts + 2 * 0x30 + 0x20) = 15ULL;
        bkts[3 * 0x30 + 4] = 2u; bkts[3 * 0x30 + 8] = 'b'; *reinterpret_cast<uint64_t*>(bkts + 3 * 0x30 + 0x18) = 1ULL; *reinterpret_cast<uint64_t*>(bkts + 3 * 0x30 + 0x20) = 15ULL;
        bkts[8 * 0x30 + 4] = 1u; bkts[8 * 0x30 + 8] = 'c'; *reinterpret_cast<uint64_t*>(bkts + 8 * 0x30 + 0x18) = 1ULL; *reinterpret_cast<uint64_t*>(bkts + 8 * 0x30 + 0x20) = 15ULL;

        t_temp_vm_dirty.map_vmap   = vmap;
        t_temp_vm_dirty.buckets    = bkts;
        t_temp_vm_dirty.mask       = 7;
        t_temp_vm_dirty.max_psl    = 3u;
        t_temp_vm_dirty.count      = 1u;
        t_temp_vm_dirty.overflowed = false;
        t_temp_vm_dirty.slots[0]   = 2u;

        DetourVarMapClear(vmap);
        const bool clr_ok = (*reinterpret_cast<int32_t*>(vmap + 0x20) == 0) &&
                            (bkts[2 * 0x30 + 4] == 0u) && (bkts[3 * 0x30 + 4] == 0u) &&
                            (bkts[8 * 0x30 + 4] == 0u) && (bkts[11 * 0x30 + 4] == 0xFFu);
        t_temp_vm_dirty.map_vmap = nullptr;
        if (!clr_ok) {
            printf("[FAIL] DetourVarMapClear self-verifying fallback mismatch\n");
            return false;
        }
    }

    {
        const auto saved_gs   = g_gamestate_slot;
        const auto saved_sea  = g_dijk_sea_dist_ptr;
        const auto saved_rec  = g_state_path_recon;
        const auto saved_cp   = g_rva_can_pass_state_own_addr;
        const auto saved_tag  = g_off_gs_tag_to_idx;
        const auto saved_ctry = g_off_gs_countries;
        const auto saved_opt  = g_e3_state_path_opt;
        g_e3_state_path_opt   = true;

        alignas(16) uint8_t st[5][0xE0]{};
        alignas(16) uint8_t def[5][0x160]{};
        int32_t nbr[5][4]{};
        const uint8_t* st_ptrs[5]{ nullptr, st[1], st[2], st[3], st[4] };
        for (int i = 1; i <= 4; ++i) {
            *reinterpret_cast<int32_t*>(st[i] + 0x58)     = i;
            *reinterpret_cast<uint8_t**>(st[i] + 0x30)    = def[i];
            *reinterpret_cast<uint32_t*>(st[i] + 0xCC)    = static_cast<uint32_t>(i <= 2 ? 1u : 2u);
            *reinterpret_cast<int32_t*>(def[i] + 0x148)   = i * 10;
            *reinterpret_cast<int32_t*>(def[i] + 0x14C)   = 10;
            *reinterpret_cast<int32_t**>(def[i] + 0x110)  = nbr[i];
        }
        nbr[1][0] = 2; *reinterpret_cast<int32_t*>(def[1] + 0x11C) = 1;
        nbr[2][0] = 1; nbr[2][1] = 3; *reinterpret_cast<int32_t*>(def[2] + 0x11C) = 2;
        nbr[3][0] = 2; *reinterpret_cast<int32_t*>(def[3] + 0x11C) = 1;
        *reinterpret_cast<int32_t*>(def[4] + 0x11C) = 0;

        uint32_t t2i[4]{ 0u, 1u, 2u, 3u };
        alignas(16) uint8_t rel_ok[0x310]{};
        alignas(16) uint8_t rel_blk[0x310]{};
        *reinterpret_cast<uint64_t*>(rel_blk + 0x2F8) = 1ULL;
        const uint8_t* rels1[4]{ rel_ok, rel_ok, rel_blk, rel_ok };
        alignas(16) uint8_t dip1[0x40]{};
        *reinterpret_cast<const uint8_t* const**>(dip1 + 8) = rels1;
        auto* ctry1 = new uint8_t[0xFA0]{};
        *reinterpret_cast<uint8_t**>(ctry1 + 0xF88) = dip1;
        const uint8_t* ctrys[4]{ ctry1, ctry1, ctry1, ctry1 };

        alignas(16) uint8_t gs[0x360]{};
        *reinterpret_cast<const uint8_t***>(gs + 0x2C8) = st_ptrs;
        *reinterpret_cast<int32_t*>(gs + 0x2D4)         = 5;
        *reinterpret_cast<const uint8_t***>(gs + 0x310) = ctrys;
        *reinterpret_cast<uint32_t**>(gs + 0x340)       = t2i;
        const uint8_t* gs_ptr = gs;
        alignas(16) uint8_t sea[0x60]{};
        *reinterpret_cast<int32_t*>(sea + 0x40) = 1000;
        const uint8_t* sea_ptr = sea;

        g_gamestate_slot              = &gs_ptr;
        g_dijk_sea_dist_ptr           = &sea_ptr;
        g_off_gs_tag_to_idx           = 0x340u;
        g_off_gs_countries            = 0x310u;
        g_state_path_recon            = +[](StatePathNode40*, void*, int32_t) noexcept {};
        const auto cp_pred            = reinterpret_cast<FnStateEdgePred>(&DetourCanPassStateOwner);
        g_rva_can_pass_state_own_addr = cp_pred;

        static uint32_t s_pred_calls = 0u;
        s_pred_calls = 0u;
        auto counting_pred = +[](const uint8_t*, const uint8_t*, void*) noexcept -> uint8_t { ++s_pred_calls; return 1u; };
        const uint8_t* starts_data[1]{ st[1] };
        struct FakeArrSp { const uint8_t** data; int32_t cap; int32_t size; } starts_arr{ starts_data, 1, 1 };
        int dummy_out = 0;

        const uint64_t comp_before = g_e3_sp_comp_rejects.load(std::memory_order_relaxed);
        const uint8_t r_comp = DetourFindStatePath(nullptr, reinterpret_cast<const uint8_t*>(&starts_arr),
                                                   st[4], &dummy_out, 5, 0, nullptr, counting_pred);
        const bool comp_ok = (r_comp == 0u) && (s_pred_calls == 0u) &&
                             (g_e3_sp_comp_rejects.load(std::memory_order_relaxed) == comp_before + 1u);

        alignas(16) uint8_t cp_ctx[0x40]{};
        *reinterpret_cast<uint32_t*>(cp_ctx + 0x30) = 1u;
        *reinterpret_cast<uint32_t*>(cp_ctx + 0x34) = 1u;
        const uint64_t tgt_before = g_e3_sp_tgt_rejects.load(std::memory_order_relaxed);
        const uint8_t r_tgt = DetourFindStatePath(nullptr, reinterpret_cast<const uint8_t*>(&starts_arr),
                                                  st[3], &dummy_out, 5, 0, cp_ctx, cp_pred);
        const bool tgt_ok = (r_tgt == 0u) &&
                            (g_e3_sp_tgt_rejects.load(std::memory_order_relaxed) == tgt_before + 1u);

        *reinterpret_cast<uint64_t*>(rel_blk + 0x2F8) = 0ULL;
        const uint8_t r_ok = DetourFindStatePath(nullptr, reinterpret_cast<const uint8_t*>(&starts_arr),
                                                 st[3], &dummy_out, 5, 0, cp_ctx, cp_pred);

        delete[] ctry1;
        g_gamestate_slot              = saved_gs;
        g_dijk_sea_dist_ptr           = saved_sea;
        g_state_path_recon            = saved_rec;
        g_rva_can_pass_state_own_addr = saved_cp;
        g_off_gs_tag_to_idx           = saved_tag;
        g_off_gs_countries            = saved_ctry;
        g_e3_state_path_opt           = saved_opt;
        if (!comp_ok || !tgt_ok || r_ok != 1u) {
            printf("[FAIL] FindStatePath opt mismatch comp=%d tgt=%d ok=%u\n", comp_ok, tgt_ok, r_ok);
            return false;
        }
    }

    {
        const auto saved_gs    = g_gamestate_slot;
        const auto saved_sea   = g_dijk_sea_dist_ptr;
        const auto saved_port  = g_naval_has_port;
        const auto saved_canal = g_naval_canal_ok;
        const auto saved_rec   = g_naval_reconstruct;
        const auto saved_opt   = g_e3_naval_path_opt;
        g_e3_naval_path_opt    = true;

        alignas(16) uint8_t provs[5][0xE0]{};
        alignas(16) uint8_t geos[5][0xE0]{};
        alignas(16) uint8_t edges[5][2 * 0x30]{};
        alignas(16) uint8_t reg_ok[0x40]{};
        *reinterpret_cast<int32_t*>(reg_ok + 0x10) = 1;
        alignas(16) uint8_t canal_obj[0x40]{};
        const uint8_t* prov_ptrs[5]{ provs[0], provs[1], provs[2], provs[3], provs[4] };
        const uint8_t* const* prov_hdr = prov_ptrs;

        for (int i = 0; i < 5; ++i) {
            *reinterpret_cast<int32_t*>(provs[i] + 0xA4)  = i;
            *reinterpret_cast<uint8_t**>(provs[i] + 0xB8) = geos[i];
            *reinterpret_cast<uint8_t**>(provs[i] + 0xC8) = reg_ok;
            *reinterpret_cast<int32_t*>(geos[i] + 0xB8)   = i * 10;
            *reinterpret_cast<int32_t*>(geos[i] + 0xBC)   = 10;
            *reinterpret_cast<uint8_t**>(geos[i] + 0x70)  = edges[i];
        }
        auto set_e = [&](int u, int k, int v, const void* canal) {
            uint8_t* e = edges[u] + k * 0x30;
            *reinterpret_cast<const void**>(e + 0x00) = canal;
            *reinterpret_cast<int32_t*>(e + 0x08)     = v;
            *reinterpret_cast<int64_t*>(e + 0x18)     = 100000LL;
        };
        set_e(0, 0, 1, nullptr);   *reinterpret_cast<int32_t*>(geos[0] + 0x7C) = 1;
        set_e(1, 0, 0, nullptr);   set_e(1, 1, 2, canal_obj); *reinterpret_cast<int32_t*>(geos[1] + 0x7C) = 2;
        set_e(2, 0, 1, canal_obj); *reinterpret_cast<int32_t*>(geos[2] + 0x7C) = 1;
        set_e(3, 0, 4, nullptr);   *reinterpret_cast<int32_t*>(geos[3] + 0x7C) = 1;
        set_e(4, 0, 3, nullptr);   *reinterpret_cast<int32_t*>(geos[4] + 0x7C) = 1;

        static const uint8_t* const** s_hdr_e35 = nullptr;
        s_hdr_e35 = &prov_hdr;
        using FnGetProvArr = const uint8_t* const**(__fastcall*)(const void*);
        static FnGetProvArr s_gs_vtbl_e35[4]{ nullptr, nullptr, +[](const void*) noexcept { return s_hdr_e35; }, nullptr };
        auto* gs = new uint8_t[0x700]{};
        *reinterpret_cast<FnGetProvArr**>(gs + 0x08) = s_gs_vtbl_e35;
        const uint8_t* gs_ptr = gs;
        alignas(16) uint8_t sea[0x60]{};
        *reinterpret_cast<int32_t*>(sea + 0x40) = 1000;
        const uint8_t* sea_ptr = sea;

        uint8_t acc_tbl[8]{};
        alignas(16) uint8_t nav_mgr[0xC0]{};
        *reinterpret_cast<uint8_t**>(nav_mgr + 0xB0) = acc_tbl;
        alignas(16) uint8_t nav_ctx[0x40]{};
        *reinterpret_cast<uint8_t**>(nav_ctx + 0x00) = nav_mgr;
        nav_ctx[0x18] = 1u;

        static bool s_found_e35 = false;
        static bool s_allow_canal_e35 = false;
        s_found_e35 = false;
        s_allow_canal_e35 = false;

        g_gamestate_slot    = &gs_ptr;
        g_dijk_sea_dist_ptr = &sea_ptr;
        g_naval_has_port    = +[](const uint8_t*) noexcept -> void* { return nullptr; };
        g_naval_canal_ok    = +[](const void* canal, const void*) noexcept -> uint8_t {
            return (!canal || s_allow_canal_e35) ? 1u : 0u;
        };
        g_naval_reconstruct = +[](NavalNode24*, void*, int32_t) noexcept { s_found_e35 = true; };
        t_naval_graph.provs_key = nullptr;

        const uint64_t pre0 = g_e3_np_pre_rejects.load(std::memory_order_relaxed);
        DetourFindNavalPath(provs[0], provs[4], nullptr, 5, nav_ctx);
        const bool np_comp_ok = !s_found_e35 && (g_e3_np_pre_rejects.load(std::memory_order_relaxed) == pre0 + 1u);

        const uint64_t pre1 = g_e3_np_pre_rejects.load(std::memory_order_relaxed);
        DetourFindNavalPath(provs[0], provs[2], nullptr, 5, nav_ctx);
        const bool np_1hop_ok = !s_found_e35 && (g_e3_np_pre_rejects.load(std::memory_order_relaxed) == pre1 + 1u);

        s_allow_canal_e35 = true;
        geos[2][0xD2] = 1u;
        t_naval_graph.provs_key = nullptr;
        const uint64_t pre2 = g_e3_np_pre_rejects.load(std::memory_order_relaxed);
        DetourFindNavalPath(provs[0], provs[2], nullptr, 5, nav_ctx);
        const bool np_goal_ok = !s_found_e35 && (g_e3_np_pre_rejects.load(std::memory_order_relaxed) == pre2 + 1u);

        geos[2][0xD2] = 0u;
        t_naval_graph.provs_key = nullptr;
        DetourFindNavalPath(provs[0], provs[2], nullptr, 5, nav_ctx);
        const bool np_reach_ok = s_found_e35;

        delete[] gs;
        t_naval_graph.provs_key = nullptr;
        g_gamestate_slot    = saved_gs;
        g_dijk_sea_dist_ptr = saved_sea;
        g_naval_has_port    = saved_port;
        g_naval_canal_ok    = saved_canal;
        g_naval_reconstruct = saved_rec;
        g_e3_naval_path_opt = saved_opt;
        if (!np_comp_ok || !np_1hop_ok || !np_goal_ok || !np_reach_ok) {
            printf("[FAIL] FindNavalPath pre-check mismatch comp=%d 1hop=%d goal=%d reach=%d\n",
                   np_comp_ok, np_1hop_ok, np_goal_ok, np_reach_ok);
            return false;
        }
    }

    {
        const auto saved_gs   = g_gamestate_slot;
        const auto saved_tag  = g_off_gs_tag_to_idx;
        const auto saved_ctry = g_off_gs_countries;
        const auto saved_new  = g_hoi4_op_new;
        const auto saved_ctor = g_trade_item_ctor;
        const auto saved_opt  = g_e3_state_trade_opt;
        g_e3_state_trade_opt  = true;

        constexpr int32_t kNumStates = 700;
        std::vector<std::vector<uint8_t>> states_mem(kNumStates, std::vector<uint8_t>(0x1E0, 0u));
        std::vector<std::vector<uint8_t>> defs_mem(kNumStates, std::vector<uint8_t>(0x120, 0u));
        std::vector<const uint8_t*> state_ptrs(kNumStates);
        std::vector<std::vector<uint8_t>> items_mem(kNumStates, std::vector<uint8_t>(0xA0, 0u));
        std::vector<uint8_t*> item_ptrs;
        item_ptrs.reserve(kNumStates + 16);

        for (int32_t i = 0; i < kNumStates; ++i) {
            *reinterpret_cast<int32_t*>(states_mem[i].data() + 0x58)  = i + 1;
            *reinterpret_cast<uint8_t**>(states_mem[i].data() + 0x30) = defs_mem[i].data();
            *reinterpret_cast<uint32_t*>(states_mem[i].data() + 0xCC) = 1u;
            state_ptrs[i] = states_mem[i].data();
            if (i < kNumStates - 1) {
                *reinterpret_cast<const uint8_t**>(items_mem[i].data() + 0x80) = states_mem[i].data();
                item_ptrs.push_back(items_mem[i].data());
            } else {
                *reinterpret_cast<int32_t*>(defs_mem[i].data() + 0x104) = 5;
            }
        }
        *reinterpret_cast<uint8_t**>(states_mem[0].data() + 0x30) = nullptr;

        static int32_t s_ctor_calls_e36 = 0;
        static std::vector<uint8_t*> s_created_items_e36;
        s_ctor_calls_e36 = 0;
        s_created_items_e36.clear();
        g_hoi4_op_new = +[](size_t sz) noexcept -> void* { return std::calloc(1u, sz); };
        g_trade_item_ctor = +[](void* mem, const uint32_t*, const uint8_t* st) noexcept -> uint8_t* {
            ++s_ctor_calls_e36;
            auto* p = reinterpret_cast<uint8_t*>(mem);
            *reinterpret_cast<const uint8_t**>(p + 0x80) = st;
            s_created_items_e36.push_back(p);
            return p;
        };

        alignas(16) uint8_t dip[0xC0]{};
        auto* ctry = new uint8_t[0xFA0]{};
        *reinterpret_cast<const uint8_t* const**>(ctry + 0x460) = state_ptrs.data();
        *reinterpret_cast<int32_t*>(ctry + 0x46C)               = kNumStates;
        *reinterpret_cast<uint8_t**>(ctry + 0xF88)              = dip;
        const uint8_t* ctrys[4]{ nullptr, ctry, nullptr, nullptr };
        uint32_t t2i[4]{ 0u, 1u, 0u, 0u };
        alignas(16) uint8_t gs[0x360]{};
        *reinterpret_cast<const uint8_t***>(gs + 0x310) = ctrys;
        *reinterpret_cast<uint32_t**>(gs + 0x340)       = t2i;
        const uint8_t* gs_ptr = gs;
        g_gamestate_slot    = &gs_ptr;
        g_off_gs_tag_to_idx = 0x340u;
        g_off_gs_countries  = 0x310u;

        std::vector<uint8_t*> arr710_buf(kNumStates + 8, nullptr);
        for (size_t i = 0; i < item_ptrs.size(); ++i) arr710_buf[i] = item_ptrs[i];

        auto* self = new uint8_t[0x800]{};
        *reinterpret_cast<uint32_t*>(self + 0x20)  = 1u;
        *reinterpret_cast<uint8_t***>(self + 0x710) = arr710_buf.data();
        *reinterpret_cast<int32_t*>(self + 0x718)   = kNumStates + 8;
        *reinterpret_cast<int32_t*>(self + 0x71C)   = static_cast<int32_t>(item_ptrs.size());

        const uint64_t sts_before = g_e3_sts_fast_hits.load(std::memory_order_relaxed);
        DetourStateTradeSync(self);
        const bool sts_ok = (s_ctor_calls_e36 == 1) &&
                            (*reinterpret_cast<int32_t*>(self + 0x71C) == kNumStates) &&
                            (g_e3_sts_fast_hits.load(std::memory_order_relaxed) == sts_before + static_cast<uint64_t>(kNumStates - 1));

        for (uint8_t* p : s_created_items_e36) std::free(p);
        s_created_items_e36.clear();
        delete[] self;
        delete[] ctry;
        g_gamestate_slot    = saved_gs;
        g_off_gs_tag_to_idx = saved_tag;
        g_off_gs_countries  = saved_ctry;
        g_hoi4_op_new       = saved_new;
        g_trade_item_ctor   = saved_ctor;
        g_e3_state_trade_opt = saved_opt;
        if (!sts_ok) {
            printf("[FAIL] DetourStateTradeSync TLS state_id set mismatch ctors=%d\n", s_ctor_calls_e36);
            return false;
        }
    }

    printf("[PASS] SimAccel path/trade unit tests (FindStatePath land-comp/CanPassStateOwner memo, FindNavalPath sea-comp/goal/1-hop, StateTradeSync TLS state_id set + exists-before-eligible)\n");

    {
        Tree48 empty_tree{ nullptr, 0u };
        const uint64_t t48_before = g_e4_t48_empty_hits.load(std::memory_order_relaxed);
        DetourTree48Clear(&empty_tree);
        if (empty_tree.size != 0u ||
            g_e4_t48_empty_hits.load(std::memory_order_relaxed) < t48_before) {
            printf("[FAIL] DetourTree48Clear empty fast-return failed\n");
            return false;
        }

        const int32_t test_d2s[] = {
            0, 1, 2, 3, 100, 9999, 65536, 262143,
            262144, 500000, 1048576, 2097151,
            2097152, 4000000, 12124160, 16777215, 20000000
        };
        for (int32_t d2 : test_d2s) {
            const int64_t expected_d2 = (d2 <= 0) ? 0LL :
                (((static_cast<uint32_t>(d2) & 0xFFE00000u) != 0u)
                    ? (FixedSqrtWrapperCore(static_cast<int64_t>(static_cast<uint32_t>(d2) >> 10u) * 100000LL) << 5)
                    : FixedSqrtWrapperCore(static_cast<int64_t>(d2) * 100000LL));
            const int64_t v1 = LookupMapDistD2Exact(d2);
            const int64_t v2 = LookupMapDistD2Exact(d2);
            if (v1 != expected_d2 || v2 != expected_d2) {
                printf("[FAIL] MapGetDistance d2 LUT mismatch d2=%d ref=%lld v1=%lld v2=%lld\n",
                       d2, static_cast<long long>(expected_d2), static_cast<long long>(v1), static_cast<long long>(v2));
                return false;
            }
        }

        const auto saved_gs    = g_gamestate_slot;
        const auto saved_sea   = g_dijk_sea_dist_ptr;
        const auto saved_port  = g_naval_has_port;
        const auto saved_canal = g_naval_canal_ok;
        const auto saved_rec   = g_naval_reconstruct;
        const auto saved_e3    = g_e3_naval_path_opt;
        const auto saved_e4    = g_e4_naval_opt;
        g_e3_naval_path_opt    = true;
        g_e4_naval_opt         = true;

        alignas(16) uint8_t provs[4][0xE0]{};
        alignas(16) uint8_t geos[4][0xE0]{};
        alignas(16) uint8_t edges[4][2 * 0x30]{};
        alignas(16) uint8_t regs[3][0x80]{};
        for (int r = 0; r < 3; ++r) *reinterpret_cast<int32_t*>(regs[r] + 0x58) = r;
        const int prov_reg[4] = { 0, 1, 1, 2 };
        const uint8_t* prov_ptrs[4]{ provs[0], provs[1], provs[2], provs[3] };
        const uint8_t* const* prov_hdr = prov_ptrs;
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<int32_t*>(provs[i] + 0xA4)  = i;
            *reinterpret_cast<uint8_t**>(provs[i] + 0xB8) = geos[i];
            *reinterpret_cast<uint8_t**>(provs[i] + 0xC8) = regs[prov_reg[i]];
            *reinterpret_cast<int32_t*>(geos[i] + 0xB8)   = i * 10;
            *reinterpret_cast<int32_t*>(geos[i] + 0xBC)   = 10;
            *reinterpret_cast<uint8_t**>(geos[i] + 0x70)  = edges[i];
        }
        auto set_e4 = [&](int u, int k, int v) {
            uint8_t* e = edges[u] + k * 0x30;
            *reinterpret_cast<const void**>(e + 0x00) = nullptr;
            *reinterpret_cast<int32_t*>(e + 0x08)     = v;
            *reinterpret_cast<int64_t*>(e + 0x18)     = 100000LL;
        };
        set_e4(0, 0, 1); *reinterpret_cast<int32_t*>(geos[0] + 0x7C) = 1;
        set_e4(1, 0, 0); set_e4(1, 1, 2); *reinterpret_cast<int32_t*>(geos[1] + 0x7C) = 2;
        set_e4(2, 0, 1); set_e4(2, 1, 3); *reinterpret_cast<int32_t*>(geos[2] + 0x7C) = 2;
        set_e4(3, 0, 2); *reinterpret_cast<int32_t*>(geos[3] + 0x7C) = 1;

        alignas(16) uint8_t port_buckets[4 * 0x18]{};
        alignas(16) uint8_t port_mgr[0x40]{};
        *reinterpret_cast<uint8_t**>(port_mgr + 0x28) = port_buckets;
        *reinterpret_cast<int32_t*>(port_mgr + 0x30)  = 0;
        *reinterpret_cast<int32_t*>(port_mgr + 0x34)  = 1;
        port_mgr[0x38] = 1u;

        static const uint8_t* const** s_hdr_e47 = nullptr;
        s_hdr_e47 = &prov_hdr;
        using FnGetProvArr47 = const uint8_t* const**(__fastcall*)(const void*);
        static FnGetProvArr47 s_gs_vtbl_e47[4]{ nullptr, nullptr, +[](const void*) noexcept { return s_hdr_e47; }, nullptr };
        auto* gs = new uint8_t[0x700]{};
        *reinterpret_cast<FnGetProvArr47**>(gs + 0x08) = s_gs_vtbl_e47;
        *reinterpret_cast<uint8_t**>(gs + 0x698)       = port_mgr;
        const uint8_t* gs_ptr = gs;
        alignas(16) uint8_t sea[0x60]{};
        *reinterpret_cast<int32_t*>(sea + 0x40) = 1000;
        const uint8_t* sea_ptr = sea;

        uint8_t acc_tbl[8]{ 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        alignas(16) uint8_t nav_mgr[0xC0]{};
        *reinterpret_cast<uint8_t**>(nav_mgr + 0xB0) = acc_tbl;
        alignas(16) uint8_t nav_ctx[0x40]{};
        *reinterpret_cast<uint8_t**>(nav_ctx + 0x00) = nav_mgr;
        nav_ctx[0x18] = 1u;

        static int32_t s_e47_len = 0;
        s_e47_len = 0;
        g_gamestate_slot    = &gs_ptr;
        g_dijk_sea_dist_ptr = &sea_ptr;
        g_naval_has_port    = +[](const uint8_t*) noexcept -> void* { return nullptr; };
        g_naval_canal_ok    = +[](const void*, const void*) noexcept -> uint8_t { return 1u; };
        g_naval_reconstruct = +[](NavalNode24* n, void*, int32_t) noexcept {
            int32_t cnt = 0;
            while (n) { ++cnt; n = n->parent; }
            s_e47_len = cnt;
        };
        t_naval_graph.provs_key = nullptr;

        DetourFindNavalPath(provs[0], provs[3], nullptr, 4, nav_ctx);
        const bool p1_ok = (s_e47_len == 4);
        const uint64_t memo_before = g_e4_nav_memo_hits.load(std::memory_order_relaxed);
        s_e47_len = 0;
        DetourFindNavalPath(provs[0], provs[3], nullptr, 4, nav_ctx);
        const bool memo_ok = (s_e47_len == 4) &&
                             (g_e4_nav_memo_hits.load(std::memory_order_relaxed) == memo_before + 1u);

        t_naval_graph.graph_symmetric = false;
        acc_tbl[1] = 2u;
        s_e47_len = 0;
        const uint64_t reg_before = g_e4_nav_reg_rejects.load(std::memory_order_relaxed);
        DetourFindNavalPath(provs[0], provs[3], nullptr, 4, nav_ctx);
        const bool reg_bfs_ok = (s_e47_len == 0) &&
                                (g_e4_nav_reg_rejects.load(std::memory_order_relaxed) == reg_before + 1u);

        bool e4p_land_ok = false;
        bool e4p_memo304_ok = false;
        {
            alignas(16) uint8_t lr_regs[5][0x60]{};
            const int32_t rids[5]{ 300, 301, 302, 303, 304 };
            for (int i = 0; i < 5; ++i) *reinterpret_cast<int32_t*>(lr_regs[i] + 0x58) = rids[i];

            alignas(16) uint8_t lp[6][0xE0]{};
            alignas(16) uint8_t lg[6][0xE0]{};
            alignas(16) uint8_t le[6][2 * 0x30]{};
            const uint8_t* lptrs[6]{ lp[0], lp[1], lp[2], lp[3], lp[4], lp[5] };
            const uint8_t* const* lhdr = lptrs;
            s_hdr_e47 = &lhdr;

            const int32_t p_reg[6]{ 0, 1, 2, 4, 3, 3 };
            for (int i = 0; i < 6; ++i) {
                *reinterpret_cast<int32_t*>(lp[i] + 0xA4) = i;
                *reinterpret_cast<uint8_t**>(lp[i] + 0xB8) = lg[i];
                *reinterpret_cast<uint8_t**>(lp[i] + 0xC8) = lr_regs[p_reg[i]];
                *reinterpret_cast<uint8_t**>(lg[i] + 0x70) = le[i];
                *reinterpret_cast<int32_t*>(lg[i] + 0xB8)  = i * 10;
                lg[i][0xD2] = (i >= 4) ? 1u : 0u;
            }
            *reinterpret_cast<int32_t*>(lg[4] + 0xC8) = 0;
            *reinterpret_cast<int32_t*>(lg[5] + 0xC8) = 3;
            auto set_le = [&](int u, int k, int v) {
                uint8_t* e = le[u] + k * 0x30;
                *reinterpret_cast<int32_t*>(e + 8) = v;
                *reinterpret_cast<int64_t*>(e + 0x18) = 100000LL;
            };
            set_le(0, 0, 1); set_le(0, 1, 4); *reinterpret_cast<int32_t*>(lg[0] + 0x7C) = 2;
            set_le(1, 0, 0); set_le(1, 1, 2); *reinterpret_cast<int32_t*>(lg[1] + 0x7C) = 2;
            set_le(2, 0, 1); set_le(2, 1, 3); *reinterpret_cast<int32_t*>(lg[2] + 0x7C) = 2;
            set_le(3, 0, 2); set_le(3, 1, 5); *reinterpret_cast<int32_t*>(lg[3] + 0x7C) = 2;
            set_le(4, 0, 0); *reinterpret_cast<int32_t*>(lg[4] + 0x7C) = 1;
            set_le(5, 0, 3); *reinterpret_cast<int32_t*>(lg[5] + 0x7C) = 1;

            std::vector<uint8_t> acc305(306u, 0u);
            *reinterpret_cast<uint8_t**>(nav_mgr + 0xB0) = acc305.data();
            t_naval_graph.provs_key = nullptr;

            s_e47_len = 0;
            DetourFindNavalPath(lptrs[0], lptrs[3], nullptr, 6, nav_ctx);
            const bool open304 = (s_e47_len == 4);
            const uint64_t m304_0 = g_e4_nav_memo_hits.load(std::memory_order_relaxed);
            s_e47_len = 0;
            DetourFindNavalPath(lptrs[0], lptrs[3], nullptr, 6, nav_ctx);
            e4p_memo304_ok = open304 && (s_e47_len == 4) &&
                             (g_e4_nav_memo_hits.load(std::memory_order_relaxed) == m304_0 + 1u);

            acc305[301] = 2u;
            t_naval_graph.graph_symmetric = false;
            const uint64_t r304_0 = g_e4_nav_reg_rejects.load(std::memory_order_relaxed);
            s_e47_len = 0;
            DetourFindNavalPath(lptrs[0], lptrs[3], nullptr, 6, nav_ctx);
            e4p_land_ok = (s_e47_len == 0) &&
                          (g_e4_nav_reg_rejects.load(std::memory_order_relaxed) == r304_0 + 1u);
        }

        delete[] gs;
        t_naval_graph.provs_key = nullptr;
        g_gamestate_slot    = saved_gs;
        g_dijk_sea_dist_ptr = saved_sea;
        g_naval_has_port    = saved_port;
        g_naval_canal_ok    = saved_canal;
        g_naval_reconstruct = saved_rec;
        g_e3_naval_path_opt = saved_e3;
        g_e4_naval_opt      = saved_e4;
        if (!p1_ok || !memo_ok || !reg_bfs_ok || !e4p_memo304_ok || !e4p_land_ok) {
            printf("[FAIL] FindNavalPath opt mismatch p1=%d memo=%d reg_bfs=%d memo304=%d land=%d\n",
                   p1_ok, memo_ok, reg_bfs_ok, e4p_memo304_ok, e4p_land_ok);
            return false;
        }
    }

    printf("[PASS] SimAccel memo/LUT unit tests (Tree48 empty fast-return, Naval 8B A* + region BFS + exact memo, MapGetDistance lock-free d2 LUT 0-LSB parity)\n");
    return true;
}

bool RunIntraHourNavalPortParityTest() {
    static const uint8_t* const* const* s_hdr_rt = nullptr;
    static int32_t s_rt_len = 0;
    struct RtVtbl {
        void* v0; void* v1;
        const uint8_t* const* const*(__fastcall* get_provs)(const void*);
    };
    static const RtVtbl s_rt_vtbl = {
        nullptr, nullptr,
        [](const void*) -> const uint8_t* const* const* { return s_hdr_rt; }
    };

    const auto saved_gs    = g_gamestate_slot;
    const auto saved_sea   = g_dijk_sea_dist_ptr;
    const auto saved_port  = g_naval_has_port;
    const auto saved_canal = g_naval_canal_ok;
    const auto saved_rec   = g_naval_reconstruct;
    const auto saved_e3    = g_e3_naval_path_opt;
    const auto saved_e4    = g_e4_naval_opt;

    alignas(16) uint8_t p[3][0xE0]{};
    alignas(16) uint8_t g[3][0xE0]{};
    alignas(16) uint8_t e[3][2 * 0x30]{};
    alignas(16) uint8_t reg[0x60]{};
    *reinterpret_cast<int32_t*>(reg + 0x58) = 0;
    const uint8_t* provs[3]{ p[0], p[1], p[2] };
    const uint8_t* const* hdr = provs;
    s_hdr_rt = &hdr;

    for (int i = 0; i < 3; ++i) {
        *reinterpret_cast<int32_t*>(p[i] + 0xA4) = i;
        *reinterpret_cast<uint8_t**>(p[i] + 0xB8) = g[i];
        *reinterpret_cast<uint8_t**>(p[i] + 0xC8) = reg;
        *reinterpret_cast<uint8_t**>(g[i] + 0x70) = e[i];
        *reinterpret_cast<int32_t*>(g[i] + 0xB8)  = i * 10;
        g[i][0xD2] = (i == 2) ? 1u : 0u;
    }
    *reinterpret_cast<int32_t*>(g[2] + 0xC8) = 1;

    auto set_edge = [&](int u, int k, int v) {
        uint8_t* ed = e[u] + k * 0x30;
        *reinterpret_cast<int32_t*>(ed + 8) = v;
        *reinterpret_cast<int64_t*>(ed + 0x18) = 100000LL;
    };
    set_edge(0, 0, 1); *reinterpret_cast<int32_t*>(g[0] + 0x7C) = 1;
    set_edge(1, 0, 0); set_edge(1, 1, 2); *reinterpret_cast<int32_t*>(g[1] + 0x7C) = 2;
    set_edge(2, 0, 1); *reinterpret_cast<int32_t*>(g[2] + 0x7C) = 1;

    alignas(16) uint8_t port_buckets[10 * 0x18]{};
    uint32_t h2 = 2u;
    h2 = (h2 ^ (h2 >> 16)) * 0x45D9F3Bu;
    h2 = (h2 ^ (h2 >> 16)) * 0x45D9F3Bu;
    h2 = h2 ^ (h2 >> 16);
    const int64_t bidx = 7LL & static_cast<int64_t>(static_cast<int32_t>(h2));
    uint8_t* const b2 = port_buckets + bidx * 0x18;
    b2[4] = 1u;
    *reinterpret_cast<int32_t*>(b2 + 8) = 2;
    *reinterpret_cast<uint64_t*>(b2 + 0x10) = 0x1234ULL;

    alignas(16) uint8_t port_mgr[0x40]{};
    *reinterpret_cast<uint8_t**>(port_mgr + 0x28) = port_buckets;
    *reinterpret_cast<int32_t*>(port_mgr + 0x30)  = 1;
    *reinterpret_cast<int32_t*>(port_mgr + 0x34)  = 7;
    port_mgr[0x38] = 1u;

    auto* gs = new uint8_t[0x700]{};
    *reinterpret_cast<const RtVtbl**>(gs + 8) = &s_rt_vtbl;
    *reinterpret_cast<uint8_t**>(gs + 0x698)  = port_mgr;
    const uint8_t* gs_ptr = gs;

    alignas(16) uint8_t sea_obj[0x50]{};
    *reinterpret_cast<int32_t*>(sea_obj + 0x40) = 1000;
    const uint8_t* sea_ptr = sea_obj;

    alignas(16) uint8_t nav_mgr[0xC0]{};
    alignas(16) uint8_t acc[4]{ 0u, 0u, 0u, 0u };
    *reinterpret_cast<uint8_t**>(nav_mgr + 0xB0) = acc;
    alignas(16) uint8_t nav_ctx[0x40]{};
    *reinterpret_cast<uint8_t**>(nav_ctx + 0x00) = nav_mgr;
    nav_ctx[0x18] = 1u;

    g_gamestate_slot    = &gs_ptr;
    g_dijk_sea_dist_ptr = &sea_ptr;
    g_naval_has_port    = +[](const uint8_t*) noexcept -> void* { return nullptr; };
    g_naval_canal_ok    = +[](const void*, const void*) noexcept -> uint8_t { return 1u; };
    g_naval_reconstruct = +[](NavalNode24* node, void*, int32_t) noexcept {
        int32_t n = 0;
        const NavalNode24* cur = node;
        while (cur) { ++n; cur = cur->parent; }
        s_rt_len = n;
    };
    g_e3_naval_path_opt = true;
    g_e4_naval_opt      = true;
    t_naval_graph.provs_key = nullptr;

    s_rt_len = 0;
    DetourFindNavalPath(provs[0], provs[2], nullptr, 3, nav_ctx);
    const bool step1_ok = (s_rt_len == 3);

    *reinterpret_cast<uint64_t*>(b2 + 0x10) = 0ULL;
    s_rt_len = 0;
    DetourFindNavalPath(provs[0], provs[2], nullptr, 3, nav_ctx);
    const bool step2_ok = (s_rt_len == 0);

    NotifyHourlyTickSimCaches();
    s_rt_len = 0;
    DetourFindNavalPath(provs[0], provs[2], nullptr, 3, nav_ctx);
    const bool step3_ok = (s_rt_len == 0);

    *reinterpret_cast<uint64_t*>(b2 + 0x10) = 0x5678ULL;
    s_rt_len = 0;
    DetourFindNavalPath(provs[0], provs[2], nullptr, 3, nav_ctx);
    const bool step4_ok = (s_rt_len == 3);

    delete[] gs;
    t_naval_graph.provs_key = nullptr;
    g_gamestate_slot    = saved_gs;
    g_dijk_sea_dist_ptr = saved_sea;
    g_naval_has_port    = saved_port;
    g_naval_canal_ok    = saved_canal;
    g_naval_reconstruct = saved_rec;
    g_e3_naval_path_opt = saved_e3;
    g_e4_naval_opt      = saved_e4;

    return step1_ok && step2_ok && step3_ok && step4_ok;
}

bool RunSameAddressReloadLifecycleTest() {
    const auto saved_oc = g_off_gs_countries;
    const auto saved_ot = g_off_gs_tag_to_idx;
    g_off_gs_countries  = 0x310u;
    g_off_gs_tag_to_idx = 0x340u;

    g_session_bus.Reset();
    g_last_gs_countries_ptr.store(0u, std::memory_order_relaxed);
    g_last_gs_tag_idx_ptr.store(0u, std::memory_order_relaxed);
    g_session_bus.RegisterReadOnlyCache(&OnSessionReadOnlyReset);
    g_lifecycle_world_resets.store(0u, std::memory_order_relaxed);

    auto* gs_reused = new uint8_t[0x400]{};
    *reinterpret_cast<uintptr_t*>(gs_reused + g_off_gs_countries)  = 0x11110000ULL;
    *reinterpret_cast<uintptr_t*>(gs_reused + g_off_gs_tag_to_idx) = 0x22220000ULL;

    const uint64_t gen_sum_0 = hoi4_accel::GetSparseSetGenSumForTest();
    PollGameWorldLifecycle(gs_reused);
    PollGameWorldLifecycle(gs_reused);
    const uint64_t r0 = g_lifecycle_world_resets.load(std::memory_order_relaxed);

    *reinterpret_cast<uintptr_t*>(gs_reused + g_off_gs_countries) = 0x33330000ULL;
    PollGameWorldLifecycle(gs_reused);
    const uint64_t r1 = g_lifecycle_world_resets.load(std::memory_order_relaxed);
    const uint64_t gen_sum_1 = hoi4_accel::GetSparseSetGenSumForTest();

    *reinterpret_cast<uintptr_t*>(gs_reused + g_off_gs_tag_to_idx) = 0x44440000ULL;
    PollGameWorldLifecycle(gs_reused);
    const uint64_t r2 = g_lifecycle_world_resets.load(std::memory_order_relaxed);

    delete[] gs_reused;
    g_off_gs_countries  = saved_oc;
    g_off_gs_tag_to_idx = saved_ot;

    return (r0 == 0u) && (r1 == 1u) && (r2 == 2u) &&
           (gen_sum_1 >= gen_sum_0 + 1024ULL) &&
           (hoi4_accel::GetSparseRetainActiveCountForTest() == 0);
}

}
