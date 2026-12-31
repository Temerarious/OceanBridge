#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace obridge {

using LogFn = void (*)(const char* fmt, ...);

// The game loads its own file over a region whenever the player comes near, so only a region
// without a file is safe. Such a region has all of the lower 22 bits of its file number set.
constexpr bool path_region_has_file(uint32_t slot) { return (slot & 0x3FFFFFu) != 0x3FFFFFu; }

constexpr uint16_t kNoRegion = 0xFFFF;

// Gives every wanted region a number the game leaves alone: its own where that is free, else a
// free one that nobody wants. Result: old number -> new number (kNoRegion for all others);
// empty if there are not enough free ones. Links must be rewritten with the same table.
inline std::vector<uint16_t> path_region_numbers(const std::vector<uint16_t>& wanted, const std::vector<uint8_t>& free_slots) {
    std::vector<uint16_t> number(free_slots.size(), kNoRegion);
    std::vector<uint8_t> taken(free_slots.size(), 0);
    for (const uint16_t w : wanted) {
        if (w >= free_slots.size()) return {};
        taken[w] = 1;
    }
    size_t next = 0;
    for (const uint16_t w : wanted) {
        if (free_slots[w]) { number[w] = w; continue; }
        while (next < free_slots.size() && (taken[next] || !free_slots[next])) ++next;
        if (next == free_slots.size()) return {};
        number[w] = static_cast<uint16_t>(next++);
    }
    return number;
}

// Loads OBPR v1 binary road-node regions (ls_paths.bin) and injects them into empty
// slots of the base title's 60x80 CPathFind region table (g_pathFind + 0xC30), never
// overwriting any existing base-map region. Enables native GPS routing, street queries,
// and road-snapped navigation across the add-on island and connecting bridge.
bool path_injector_apply(LogFn log, const std::wstring& bin_path);

// Restores injected CPathFind region pointers to nullptr on unload and frees buffers.
void path_injector_restore(LogFn log);

// Logs every injected region that the game has replaced or removed since the last call.
void path_injector_watch(LogFn log);

bool path_injector_active();

} // namespace obridge
