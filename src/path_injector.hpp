#pragma once

#include <cstdint>
#include <string>

namespace obridge {

using LogFn = void (*)(const char* fmt, ...);

// Loads OBPR v1 binary road-node regions (ls_paths.bin) and injects them into empty
// slots of the base title's 60x80 CPathFind region table (g_pathFind + 0xC30), never
// overwriting any existing base-map region. Enables native GPS routing, street queries,
// and road-snapped navigation across the add-on island and connecting bridge.
bool path_injector_apply(LogFn log, const std::wstring& bin_path);

// Restores injected CPathFind region pointers to nullptr on unload and frees buffers.
void path_injector_restore(LogFn log);

bool path_injector_active();

} // namespace obridge
