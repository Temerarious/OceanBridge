#pragma once
// The pause map and the minimap are made of squares of 1,024 m that the game lists as rows and columns. Its own list ends at row 13 north;
// this moves the list, so that squares of ours farther north or west are asked for too. 16 rows north still leave 8 in the south, where Leonida ends at -7,950. Nothing on the disk changes. Game 1.0.2.1 only.
#include <windows.h>

#include <cstdint>
#include <cstring>

#include "vise.h"

namespace obridge {

struct MapGrid {                 // one set of squares, as the game reads it from its settings
    uint32_t name;
    uint32_t a[3];
    uint16_t rows, cols;         // +0x10
    uint32_t total;              // +0x14
    uint32_t b[3];
    uint32_t kind;               // +0x24: 1 and 2 are named by their squares (n08w04)
    uint16_t rows_north, cols_west;  // +0x28: row 0 is the northernmost, column 0 the westernmost
    uint32_t c[5];
};
static_assert(sizeof(MapGrid) == 0x40);

using MapGridMake = void (*)(void* set, MapGrid* grid);
inline MapGridMake g_map_grid_make = nullptr;
inline int g_map_rows_north = 0; // wanted rows north of zero; 0: as the game has it
inline int g_map_cols_west = 0;  // wanted columns west of zero; 0: as the game has it
inline void (*g_map_grid_log)(const char* fmt, ...) = nullptr;

inline void on_map_grid(void* set, MapGrid* g) {
    if (g) {
        const bool stock = (g->kind == 1 || g->kind == 2) && g->rows == 24 && g->rows_north == 13 && g->cols == 21 && g->cols_west == 14 && g->total == 504;
        const int up = stock && g_map_rows_north > 13 && g_map_rows_north <= 16 ? g_map_rows_north - 13 : 0;
        const int left = stock && g_map_cols_west > 14 && g_map_cols_west <= 18 ? g_map_cols_west - 14 : 0;
        // The game keeps room for 504 squares (a longer list loses its last rows), so the window slides instead of growing: as many squares fall away in the south and the east.
        g->rows_north = static_cast<uint16_t>(g->rows_north + up);
        g->cols_west = static_cast<uint16_t>(g->cols_west + left);
        if (g_map_grid_log)
            g_map_grid_log("map-grid: %08X kind %u, now %u rows (%u north) x %u columns (%u west)%s", g->name, g->kind, g->rows, g->rows_north, g->cols, g->cols_west, up || left ? ", moved" : "");
    }
    g_map_grid_make(set, g);
}

// The part of the game that picks the squares in view counts them from the north-west corner of the map, which stands in a setting of its own.
using MapView = void* (*)(uint8_t* view, void* b, void* c, void* d);
inline MapView g_map_view = nullptr;
inline int g_map_corner_said = 0;

inline void move_corner(const uint8_t* view) {
    __try {
        const uint8_t* const a = *reinterpret_cast<const uint8_t* const*>(view + 0x758);
        const uint8_t* const b = *reinterpret_cast<const uint8_t* const*>(a + 0x199C0);
        float* const corner = reinterpret_cast<float*>(*reinterpret_cast<uint8_t* const*>(b + 0x20) + 0x40);
        const float x = corner[0], y = corner[1];
        if (x == -14336.0f && y == 13312.0f) {
            if (g_map_cols_west > 14 && g_map_cols_west <= 18) corner[0] = -1024.0f * g_map_cols_west;
            if (g_map_rows_north > 13 && g_map_rows_north <= 16) corner[1] = 1024.0f * g_map_rows_north;
        }
        if (g_map_grid_log && g_map_corner_said < 3) {
            ++g_map_corner_said;
            g_map_grid_log("map-grid: north-west corner was (%.0f, %.0f), is (%.0f, %.0f)", x, y, corner[0], corner[1]);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
}

inline void* on_map_view(uint8_t* view, void* b, void* c, void* d) {
    move_corner(view);
    return g_map_view(view, b, c, d);
}

inline bool map_grid_hook(const vise_host_api_v1* host, vise_handle_t* handle) {
    static const uint8_t start[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xF8};
    if ((g_map_rows_north <= 0 && g_map_cols_west <= 0) || host->abi_minor < 6 || !host->register_hook) return false;
    vise_hook_desc_v1 d{};
    d.size = sizeof d;
    d.target_rva = 0x0168BD30;
    d.detour = reinterpret_cast<void*>(&on_map_grid);
    d.original = reinterpret_cast<void**>(&g_map_grid_make);
    d.expected = start;
    d.expected_len = sizeof start;
    static const uint8_t view_start[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x88, 0x02};
    vise_hook_desc_v1 v = d;
    v.target_rva = 0x05421E40;
    v.detour = reinterpret_cast<void*>(&on_map_view);
    v.original = reinterpret_cast<void**>(&g_map_view);
    v.expected = view_start;
    v.expected_len = sizeof view_start;
    static vise_handle_t view_handle{};
    const auto put = [host](const vise_hook_desc_v1& h, vise_handle_t* to) {
        vise_status_t s = VISE_ERR_UNAVAILABLE;
        for (int i = 0; i < 20 && s == VISE_ERR_UNAVAILABLE; ++i) {
            if (i) Sleep(10);
            s = host->register_hook(host->ctx, &h, to);
        }
        return s == VISE_OK;
    };
    return put(v, &view_handle) && put(d, handle);   // the rows only move if the corner can move too
}

} // namespace obridge
