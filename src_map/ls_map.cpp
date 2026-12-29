// Los Santos on the pause map and the minimap: asks the game for more rows of map squares than its own 13 north (map_grid.hpp).
// Beside it lies ls_map.ini with one line, rows_north=17. Without that line it does nothing.
#include "vise.hpp"
#include "map_grid.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cwchar>

static const vise_host_api_v1* g_host = nullptr;
static HMODULE g_self = nullptr;

static void say(const char* fmt, ...) {
    char t[512];
    va_list a;
    va_start(a, fmt);
    std::vsnprintf(t, sizeof t, fmt, a);
    va_end(a);
    if (g_host && g_host->log) g_host->log(g_host->ctx, VISE_LOG_INFO, {t, std::strlen(t)});
}

VISE_PLUGIN_ENTRY(const vise_host_api_v1* host, vise_plugin_info_v1* info) {
    if (!host || !info) return VISE_ERR_INVALID_ARG;
    if (host->abi_major != VISE_ABI_MAJOR || host->abi_minor < 6) return VISE_ERR_ABI_MISMATCH;
    const vise_status_t st = vise::fill_info(info, "ls-map", "0.1.0", "Los Santos map squares");
    if (st != VISE_OK) return st;
    if (info->abi_minor > host->abi_minor) info->abi_minor = host->abi_minor;
    g_host = host;
    wchar_t p[600]{};
    GetModuleFileNameW(g_self, p, 590);
    if (wchar_t* dot = std::wcsrchr(p, L'.')) std::wcscpy(dot, L".ini");
    char line[128];
    if (FILE* f = _wfopen(p, L"r")) {
        while (std::fgets(line, sizeof line, f))
            if (!std::strncmp(line, "rows_north=", 11)) obridge::g_map_rows_north = std::atoi(line + 11);
            else if (!std::strncmp(line, "cols_west=", 10)) obridge::g_map_cols_west = std::atoi(line + 10);
        std::fclose(f);
    }
    obridge::g_map_grid_log = say;
    static vise_handle_t hook{};
    if (obridge::g_map_rows_north > 0 || obridge::g_map_cols_west > 0) {
        const bool in = obridge::map_grid_hook(host, &hook);
        say("ls-map: %d rows north, %d columns west asked for, hook %s", obridge::g_map_rows_north, obridge::g_map_cols_west, in ? "in place" : "NOT IN PLACE");
    }
    return VISE_OK;
}

BOOL APIENTRY DllMain(HMODULE m, DWORD why, LPVOID) {
    if (why == DLL_PROCESS_ATTACH) g_self = m;
    return TRUE;
}
