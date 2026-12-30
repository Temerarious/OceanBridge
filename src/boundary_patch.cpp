#include "boundary_patch.hpp"

#include <windows.h>

#include <cmath>
#include <cstring>

namespace obridge {
namespace {

// Verified GTA VI 1.0.2.1 (game_scarlett_master.exe) anchor & playable XY clamp constants
// Source: VISE docs/re-deep/scarlett-1.0.2.1-assets.md (Section 3.2)
constexpr uintptr_t kAnchorRva = 0x496AAF;
constexpr uint8_t kAnchorBytes[] = {
    0x80, 0x3D, 0, 0, 0, 0, 0x01, 0x75, 0x27, 0x48, 0x8D,
    0x0D, 0,    0, 0, 0, 0xBA, 0x90, 0xBD, 0x91, 0x17
};
constexpr char kAnchorMask[] = "xx????xxxxxx????xxxxx";

constexpr uintptr_t kPlayableMinRva = 0x06164600; // float[2]: {-10156.0f, -8574.0f}
constexpr uintptr_t kPlayableMaxRva = 0x06164610; // float[2]: { +4712.0f, +10742.0f}
constexpr float kStockMinX = -10156.0f;
constexpr float kStockMinY = -8574.0f;
constexpr float kStockMaxX = 4712.0f;
constexpr float kStockMaxY = 10742.0f;

// Verified GTA VI 1.0.2.1 out-of-bounds state write (via ViceUnbound MIT):
// At RVA 0x05BB0566: `mov edi, ecx` (89 CF) -> `xor edi, edi` (31 FF) forces OOB state = 0
// out to +/-32 km in all 4 directions (stops OOB Wasted death, aircraft takeover, & ocean kill).
constexpr uintptr_t kOobStateRva = 0x05BB0566;
constexpr uint8_t kOobContextBytes[14] = {
    0x48, 0x85, 0xF6, 0x74, 0x2E, 0x48, 0x83, 0xC6, 0x08, 0x89, 0xCF, 0x48, 0x89, 0xF1
};
constexpr uint16_t kOobOrigMov = 0xCF89; // mov edi, ecx
constexpr uint16_t kOobZeroXor = 0xFF31; // xor edi, edi

uint8_t* g_base = nullptr;
bool g_patched = false;
bool g_oob_patched = false;
float g_orig_min[2] = {};
float g_orig_max[2] = {};

bool rd(uintptr_t a, void* out, size_t n) {
    if (a < 0x10000) return false;
    __try { std::memcpy(out, reinterpret_cast<const void*>(a), n); return true; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool match_anchor(const uint8_t* p) {
    for (size_t i = 0; i < sizeof(kAnchorBytes); ++i) {
        if (i == 7 && (p[i] == 0x75 || p[i] == 0xEB)) continue;
        if (kAnchorMask[i] == 'x' && p[i] != kAnchorBytes[i]) return false;
    }
    return true;
}

uint8_t* scan_region(const uint8_t* base, size_t size) {
    __try {
        if (size < sizeof(kAnchorBytes)) return nullptr;
        const size_t last = size - sizeof(kAnchorBytes);
        for (size_t i = 0; i <= last; ++i) {
            if (base[i] == kAnchorBytes[0] && match_anchor(base + i))
                return const_cast<uint8_t*>(base) + i;
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return nullptr;
}

bool write_rdata(void* dst, const void* src, size_t n) {
    DWORD old_prot = 0;
    if (!VirtualProtect(dst, n, PAGE_EXECUTE_READWRITE, &old_prot)) return false;
    std::memcpy(dst, src, n);
    DWORD ignored = 0;
    VirtualProtect(dst, n, old_prot, &ignored);
    FlushInstructionCache(GetCurrentProcess(), dst, n);
    return true;
}

bool approx(float a, float b) {
    return std::fabs(a - b) < 0.5f;
}

} // namespace

uint8_t* find_game_base() {
    if (g_base) return g_base;
    static ULONGLONG next_try = 0;
    static int misses = 0;
    const ULONGLONG now = GetTickCount64();
    if (now < next_try) return nullptr;

    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&find_game_base), &self);
    const uint8_t* self_lo = reinterpret_cast<const uint8_t*>(self);
    const uint8_t* self_hi = self_lo;
    if (self) {
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(self);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(self_lo + dos->e_lfanew);
        self_hi = self_lo + nt->OptionalHeader.SizeOfImage;
    }

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uint8_t* addr = static_cast<const uint8_t*>(si.lpMinimumApplicationAddress);
    const uint8_t* end = static_cast<const uint8_t*>(si.lpMaximumApplicationAddress);
    MEMORY_BASIC_INFORMATION mbi{};
    while (addr < end && VirtualQuery(addr, &mbi, sizeof(mbi)) == sizeof(mbi)) {
        const uint8_t* b = static_cast<const uint8_t*>(mbi.BaseAddress);
        const size_t sz = mbi.RegionSize;
        const DWORD prot = mbi.Protect & 0xFF;
        const bool exec = prot == PAGE_EXECUTE_READ || prot == PAGE_EXECUTE_READWRITE || prot == PAGE_EXECUTE_WRITECOPY;
        const bool is_self = b < self_hi && b + sz > self_lo;
        if (mbi.State == MEM_COMMIT && exec && !(mbi.Protect & PAGE_GUARD) && !is_self) {
            if (uint8_t* hit = scan_region(b, sz)) {
                g_base = hit - kAnchorRva;
                return g_base;
            }
        }
        if (b + sz <= addr) break;
        addr = b + sz;
    }
    next_try = now + (++misses < 3 ? 5000 : 60000);
    return nullptr;
}

bool boundary_patch_apply(LogFn log, const BoundaryConfig& cfg) {
    if (g_patched) return true;
    uint8_t* base = find_game_base();
    if (!base) return false;

    float cur_min[2] = {};
    float cur_max[2] = {};
    if (!rd(reinterpret_cast<uintptr_t>(base + kPlayableMinRva), cur_min, sizeof(cur_min)) ||
        !rd(reinterpret_cast<uintptr_t>(base + kPlayableMaxRva), cur_max, sizeof(cur_max))) {
        return false;
    }

    if (!approx(cur_min[0], kStockMinX) || !approx(cur_min[1], kStockMinY) ||
        !approx(cur_max[0], kStockMaxX) || !approx(cur_max[1], kStockMaxY)) {
        if (log) {
            log("boundary: unexpected stock XY clamp ([%.1f, %.1f]..[%.1f, %.1f]); skipping patch",
                cur_min[0], cur_min[1], cur_max[0], cur_max[1]);
        }
        return false;
    }

    std::memcpy(g_orig_min, cur_min, sizeof(g_orig_min));
    std::memcpy(g_orig_max, cur_max, sizeof(g_orig_max));

    const float new_min[2] = {cfg.min_x, cfg.min_y};
    const float new_max[2] = {cfg.max_x, cfg.max_y};
    if (!write_rdata(base + kPlayableMinRva, new_min, sizeof(new_min)) ||
        !write_rdata(base + kPlayableMaxRva, new_max, sizeof(new_max))) {
        if (log) log("boundary: VirtualProtect failed when patching playable XY clamp");
        return false;
    }

    // Also patch GTA VI 1.0.2.1 out-of-bounds state setter (RVA 0x05BB0566: mov edi,ecx -> xor edi,edi)
    uint8_t oob_ctx[14] = {};
    if (rd(reinterpret_cast<uintptr_t>(base + kOobStateRva - 9), oob_ctx, sizeof(oob_ctx))) {
        uint8_t cmp_ctx[14];
        std::memcpy(cmp_ctx, oob_ctx, sizeof(cmp_ctx));
        if (std::memcmp(cmp_ctx + 9, &kOobZeroXor, 2) == 0) {
            std::memcpy(cmp_ctx + 9, &kOobOrigMov, 2);
        }
        if (std::memcmp(cmp_ctx, kOobContextBytes, sizeof(kOobContextBytes)) == 0) {
            if (write_rdata(base + kOobStateRva, &kOobZeroXor, sizeof(kOobZeroXor))) {
                g_oob_patched = true;
                if (log) log("boundary: patched OOB state setter at RVA 0x%X (no OOB Wasted / ocean kill out to +/-32km)",
                             static_cast<unsigned>(kOobStateRva));
            }
        }
    }

    g_patched = true;
    if (log) {
        log("boundary: expanded playable XY clamp from [%.0f..%.0f, %.0f..%.0f] to [%.0f..%.0f, %.0f..%.0f]",
            g_orig_min[0], g_orig_max[0], g_orig_min[1], g_orig_max[1],
            new_min[0], new_max[0], new_min[1], new_max[1]);
    }
    return true;
}

void boundary_patch_restore(LogFn log) {
    if (!g_patched || !g_base) return;
    write_rdata(g_base + kPlayableMinRva, g_orig_min, sizeof(g_orig_min));
    write_rdata(g_base + kPlayableMaxRva, g_orig_max, sizeof(g_orig_max));
    if (g_oob_patched) {
        write_rdata(g_base + kOobStateRva, &kOobOrigMov, sizeof(kOobOrigMov));
        g_oob_patched = false;
    }
    g_patched = false;
    if (log) log("boundary: restored stock Leonida playable XY clamp & OOB state setter");
}

bool boundary_patch_active() {
    return g_patched;
}

namespace {
// Verified GTA VI 1.0.2.1 scrThread table layout (VISE docs/re-deep/script-engine-and-mission-starts-1.0.2.1.md Sec 6):
//   table at image+0x9DF7858 (atArray<scrThread*>: ptr at +0x00, count u16 at +0x08, capacity u16 at +0x0A)
//   per thread: program ptr +0x270, script hash u32 +0x2B8, state byte +0x344 (2=live, 7=finished), thread id u32 +0x348
constexpr uintptr_t kScriptThreadTableRva = 0x09DF7858;
} // namespace

std::vector<LiveScriptThreadInfo> boundary_enumerate_live_threads() {
    std::vector<LiveScriptThreadInfo> out;
    uint8_t* base = find_game_base();
    if (!base) return out;

    uintptr_t array_ptr = 0;
    uint16_t count = 0;
    if (!rd(reinterpret_cast<uintptr_t>(base + kScriptThreadTableRva), &array_ptr, sizeof(array_ptr)) ||
        !rd(reinterpret_cast<uintptr_t>(base + kScriptThreadTableRva + 8), &count, sizeof(count))) {
        return out;
    }
    if (array_ptr < 0x10000 || count == 0 || count > 2048) return out;

    for (uint16_t i = 0; i < count; ++i) {
        uintptr_t thread_ptr = 0;
        if (!rd(array_ptr + static_cast<uintptr_t>(i) * 8, &thread_ptr, sizeof(thread_ptr))) continue;
        if (thread_ptr < 0x10000) continue;
        uint8_t state = 0;
        uint32_t tid = 0;
        uint32_t shash = 0;
        if (!rd(thread_ptr + 0x344, &state, 1)) continue;
        if (state != 2) continue; // 2 = live running thread
        rd(thread_ptr + 0x348, &tid, 4);
        rd(thread_ptr + 0x2B8, &shash, 4);
        out.push_back({static_cast<uint32_t>(i), tid, shash, state});
    }
    return out;
}

bool boundary_dump_path_region(LogFn log) {
    if (!log) return false;
    uint8_t* base = find_game_base();
    if (!base) return false;
    constexpr uintptr_t kPathFindRva = 0x0A9E88C0;
    uintptr_t pf = 0;
    if (!rd(reinterpret_cast<uintptr_t>(base + kPathFindRva), &pf, sizeof(pf)) || pf < 0x10000) return false;

    for (uint32_t idx = 0; idx < 4800; ++idx) {
        uintptr_t reg = 0;
        if (!rd(pf + 0xC30 + static_cast<uintptr_t>(idx) * 8, &reg, sizeof(reg)) || reg < 0x10000) continue;
        uint16_t n_nodes = 0, n_aux = 0;
        if (!rd(reg + 0x08, &n_nodes, 2) || !rd(reg + 0x48, &n_aux, 2)) continue;
        if (n_nodes < 2) continue;
        uint32_t slot_val = 0;
        rd(pf + 0x12B548 + static_cast<uintptr_t>(idx) * 4, &slot_val, 4);
        uint8_t hdr[0x70] = {};
        rd(reg, hdr, sizeof(hdr));
        log("path-probe: regionIdx=%u ptr=0x%llX nodes=%u aux=%u slot=0x%08X",
            idx, static_cast<unsigned long long>(reg), n_nodes, n_aux, slot_val);
        for (int off = 0; off < 0x70; off += 16) {
            log("path-probe: reg+%02X: %02X %02X %02X %02X %02X %02X %02X %02X | %02X %02X %02X %02X %02X %02X %02X %02X",
                off, hdr[off], hdr[off+1], hdr[off+2], hdr[off+3], hdr[off+4], hdr[off+5], hdr[off+6], hdr[off+7],
                hdr[off+8], hdr[off+9], hdr[off+10], hdr[off+11], hdr[off+12], hdr[off+13], hdr[off+14], hdr[off+15]);
        }
        uintptr_t nodes_ptr = 0, links_ptr = 0;
        rd(reg + 0x00, &nodes_ptr, 8);
        rd(reg + 0x10, &links_ptr, 8);
        for (int i = 0; i < 2 && nodes_ptr >= 0x10000; ++i) {
            uint8_t nb[0x34] = {};
            if (rd(nodes_ptr + static_cast<uintptr_t>(i) * 0x34, nb, sizeof(nb))) {
                float px, py, pz;
                std::memcpy(&px, nb, 4); std::memcpy(&py, nb + 4, 4); std::memcpy(&pz, nb + 8, 4);
                log("path-probe: node[%d] pos=(%.1f,%.1f,%.1f) +0C=%08X +14=%04X +20=%08X +24=%04X +26=%04X +2B=%02X%02X%02X%02X +30=%08X",
                    i, px, py, pz,
                    *reinterpret_cast<uint32_t*>(nb + 0x0C), *reinterpret_cast<uint16_t*>(nb + 0x14),
                    *reinterpret_cast<uint32_t*>(nb + 0x20), *reinterpret_cast<uint16_t*>(nb + 0x24),
                    *reinterpret_cast<uint16_t*>(nb + 0x26), nb[0x2B], nb[0x2C], nb[0x2D], nb[0x2E],
                    *reinterpret_cast<uint32_t*>(nb + 0x30));
            }
        }
        for (int i = 0; i < 2 && links_ptr >= 0x10000; ++i) {
            uint8_t lb[0x20] = {};
            if (rd(links_ptr + static_cast<uintptr_t>(i) * 0x20, lb, sizeof(lb))) {
                log("path-probe: link[%d] %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X | %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X",
                    i, lb[0], lb[1], lb[2], lb[3], lb[4], lb[5], lb[6], lb[7],
                    lb[8], lb[9], lb[10], lb[11], lb[12], lb[13], lb[14], lb[15],
                    lb[16], lb[17], lb[18], lb[19], lb[20], lb[21], lb[22], lb[23],
                    lb[24], lb[25], lb[26], lb[27], lb[28], lb[29], lb[30], lb[31]);
            }
        }
        return true;
    }
    return false;
}

} // namespace obridge
