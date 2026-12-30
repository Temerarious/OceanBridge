#pragma once

#include <cstdint>
#include <vector>

namespace obridge {

using LogFn = void (*)(const char* fmt, ...);

struct BoundaryConfig {
    // Stock Leonida playable XY clamp is [-10156..+4712, -8574..+10742].
    // Default expansion opens +X to +24000 so a long ocean bridge + a full second island
    // can coexist past Leonida's eastern ocean edge without encroaching on its waters.
    float min_x = -10156.0f;
    float min_y = -8574.0f;
    float max_x = 24000.0f;
    float max_y = 10742.0f;
};

struct LiveScriptThreadInfo {
    uint32_t slot = 0;
    uint32_t thread_id = 0;
    uint32_t script_hash = 0;
    uint8_t state = 0;
};

// Scans for game_scarlett_master.exe anchor (RVA 0x496AAF) and caches module base.
uint8_t* find_game_base();

// Applies runtime playable XY clamp expansion in .rdata (0x06164600 / 0x06164610).
// Safe to call repeatedly; idempotent once applied.
bool boundary_patch_apply(LogFn log, const BoundaryConfig& cfg);

// Restores original stock Leonida XY clamp on mod unload.
void boundary_patch_restore(LogFn log);

bool boundary_patch_active();

// Reads live scrThread table at image+0x9DF7858 safely (SEH-guarded).
std::vector<LiveScriptThreadInfo> boundary_enumerate_live_threads();

// Read-only diagnostic: logs one loaded base-map CPathRegion header, nodes, and links.
bool boundary_dump_path_region(LogFn log);

} // namespace obridge
