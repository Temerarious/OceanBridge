// plugin.cpp -- GTA VI Map Boundary Expander, HD Ocean Bridge & Dynamic Map Builder
//
// Dual-compatible with VISE (ABI 1.1+) and ViceHook (.asi script fiber).
// Features:
//  1. Runtime Leonida playable XY clamp expansion past X = +4712.0 + live OOB script diagnostics
//  2. Pivot-compensated Dual-Layer HD Visual + Solid Fragment Collision Ocean Highway Bridge
//  3. In-game Dynamic Map Builder (Keyboard Numpad + Controller + cmd.txt) with non-destructive JSON add-on saving

#include "boundary_patch.hpp"
#include "path_injector.hpp"
#include "bridge_math.hpp"
#include "bridge_streamer.hpp"
#include "island_hub.hpp"
#include "loader_bridge.hpp"
#include "map_builder.hpp"
#include "population_shifter.hpp"
#include "property_system.hpp"

#include <vise_game.hpp>
#include <windows.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>

namespace {

using namespace obridge;

constexpr const char* kModName    = "gta6-ocean-bridge";
constexpr const char* kModVersion = "0.3.0";
constexpr const char* kModAuthor  = "Ocean Bridge, Island 2 & Property System";

std::mutex g_log_mx;
FILE* g_log_file = nullptr;
std::wstring g_data_dir;
std::wstring g_addon_path;
HMODULE g_self_module = nullptr;
vise_handle_t g_vise_tick_handle{};
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_stopping{false};
std::atomic<bool> g_vise_active{false};
std::atomic<int> g_pending_warp{0};

BoundaryConfig g_bound_cfg{};
StreamerConfig g_stream_cfg{};
BridgeStreamer g_streamer;
MapBuilder g_builder;
PopulationShifter g_pop_shifter;
PropertySystem g_properties;
IslandHubStreamer g_island_hub;
std::atomic<unsigned long long> g_hold_from{0}, g_hold_until{0};
bool g_enable_hotkeys = true;
Vec3f g_route[3]{};   // places on the new bridge for the test warps
struct Hidden { uint64_t model; Vec3f pos; float radius; int calls; unsigned long long last; };
std::vector<Hidden> g_hidden;   // the game's own lamp posts that stand where our ramps join (ini: hide=model x y z [radius]; the game keeps one hide per model)
bool g_prev_key[256] = {};

void on_vicehook_key(DWORD vk, BOOL is_up) {
    if (is_up || g_builder.editor_active()) return;
    if (vk == VK_NUMPAD7) g_pending_warp.store(1, std::memory_order_release);
    else if (vk == VK_NUMPAD8) g_pending_warp.store(2, std::memory_order_release);
    else if (vk == VK_NUMPAD9) g_pending_warp.store(3, std::memory_order_release);
}

void logf(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    std::lock_guard<std::mutex> lk(g_log_mx);
    if (g_log_file) {
        SYSTEMTIME t{};
        GetLocalTime(&t);
        std::fprintf(g_log_file, "[%02d:%02d:%02d] %s\n", t.wHour, t.wMinute, t.wSecond, buf);
        std::fflush(g_log_file);
    }
    loader_log(buf);
}

std::wstring module_dir(HMODULE mod) {
    wchar_t buf[4096]{};
    const DWORD n = GetModuleFileNameW(mod, buf, static_cast<DWORD>(std::size(buf)));
    if (!n) return L".";
    std::wstring p(buf, n);
    const auto sep = p.find_last_of(L"\\/");
    return sep == std::wstring::npos ? L"." : p.substr(0, sep);
}

uint64_t parse_u64(const std::string& s) {
    if (s.empty()) return 0;
    return std::strtoull(s.c_str(), nullptr, 0);
}

Vec3f parse_vec(const std::string& s) {
    Vec3f v{};
    std::istringstream is(s);
    is >> v.x >> v.y >> v.z;
    return v;
}

int g_view_number = 0;
bool g_view_on = false;
Vec3f g_view_at{};
unsigned long long g_view_from = 0;   // when the last view or reload was asked for, 0: already reported

void warp_to(const Vec3f& at) {   // the player hangs still until the ground below exists
    g_streamer.warp_player_to_xyz(at);
    const EntityHandle ped = native_player_ped_id();
    const EntityHandle veh = native_get_vehicle_ped_is_using(ped);
    native_freeze_entity_position(veh.valid() ? veh : ped, true);
    g_hold_from.store(GetTickCount64());
    g_hold_until.store(GetTickCount64() + 20000);
}

void load_ini(const std::wstring& path) {
    std::ifstream in(path);
    if (!in) return;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == ';' || line[0] == '#' || line[0] == '[') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        while (!k.empty() && k.back() == ' ') k.pop_back();
        while (!v.empty() && (v.back() == '\r' || v.back() == ' ')) v.pop_back();

        if (k == "expand_min_x") g_bound_cfg.min_x = std::strtof(v.c_str(), nullptr);
        else if (k == "expand_min_y") g_bound_cfg.min_y = std::strtof(v.c_str(), nullptr);
        else if (k == "expand_max_x") g_bound_cfg.max_x = std::strtof(v.c_str(), nullptr);
        else if (k == "expand_max_y") g_bound_cfg.max_y = std::strtof(v.c_str(), nullptr);
        else if (k == "start_x") g_stream_cfg.spec.start_x = std::strtod(v.c_str(), nullptr);
        else if (k == "start_y") g_stream_cfg.spec.start_y = std::strtod(v.c_str(), nullptr);
        else if (k == "start_z") g_stream_cfg.spec.start_z = std::strtod(v.c_str(), nullptr);
        else if (k == "end_x") g_stream_cfg.spec.end_x = std::strtod(v.c_str(), nullptr);
        else if (k == "end_y") g_stream_cfg.spec.end_y = std::strtod(v.c_str(), nullptr);
        else if (k == "end_z") g_stream_cfg.spec.end_z = std::strtod(v.c_str(), nullptr);
        else if (k == "clearance_z") g_stream_cfg.spec.clearance_z = std::strtod(v.c_str(), nullptr);
        else if (k == "ramp_length") g_stream_cfg.spec.ramp_length = std::strtod(v.c_str(), nullptr);
        else if (k == "segment_length") g_stream_cfg.spec.segment_length = std::strtod(v.c_str(), nullptr);
        else if (k == "pylon_spacing") g_stream_cfg.spec.pylon_spacing = std::strtod(v.c_str(), nullptr);
        else if (k == "stream_radius") g_stream_cfg.stream_radius = std::strtod(v.c_str(), nullptr);
        else if (k == "despawn_radius") g_stream_cfg.despawn_radius = std::strtod(v.c_str(), nullptr);
        else if (k == "deck_visual_hash64") g_stream_cfg.deck_visual_hash64 = parse_u64(v);
        else if (k == "deck_collision_hash64") g_stream_cfg.deck_collision_hash64 = parse_u64(v);
        else if (k == "pylon_visual_hash64") g_stream_cfg.pylon_visual_hash64 = parse_u64(v);
        else if (k == "pylon_collision_hash64") g_stream_cfg.pylon_collision_hash64 = parse_u64(v);
        else if (k == "deck_length_axis_x") g_stream_cfg.deck_length_axis_x = std::atoi(v.c_str()) != 0;
        else if (k == "lod_distance") g_stream_cfg.lod_distance = std::atoi(v.c_str());
        else if (k == "guard_oob_vehicles") g_stream_cfg.guard_oob_vehicles = std::atoi(v.c_str()) != 0;
        else if (k == "stock_bridge") g_stream_cfg.stock_bridge = std::atoi(v.c_str()) != 0;
        else if (k == "warp_start") g_route[0] = parse_vec(v);
        else if (k == "hide") {
            const auto sp = v.find(' ');
            if (sp != std::string::npos) {
                float x = 0, y = 0, z = 0, radius = 4.0f;
                if (std::sscanf(v.c_str() + sp, "%f %f %f %f", &x, &y, &z, &radius) >= 3) g_hidden.push_back({parse_u64(v.substr(0, sp)), Vec3f{x, y, z}, radius, 0, 0});
            }
        }
        else if (k == "warp_middle") g_route[1] = parse_vec(v);
        else if (k == "warp_end") g_route[2] = parse_vec(v);
        else if (k == "god_mode_testing") g_stream_cfg.god_mode_testing = std::atoi(v.c_str()) != 0;
        else if (k == "enable_test_hotkeys") g_enable_hotkeys = std::atoi(v.c_str()) != 0;
    }
}

bool key_just_pressed(int vk) {
    if (vk <= 0 || vk >= 256) return false;
    const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
    const bool fired = down && !g_prev_key[vk];
    g_prev_key[vk] = down;
    return fired;
}

void dump_live_threads(const char* tag) {
    const auto threads = boundary_enumerate_live_threads();
    logf("threads[%s]: %zu live threads", tag, threads.size());
    for (const auto& t : threads) {
        logf("  slot=%u tid=%u hash=0x%08X state=%u", t.slot, t.thread_id, t.script_hash, t.state);
    }
}

void handle_command(const std::string& line) {
    std::istringstream is(line);
    std::string cmd;
    is >> cmd;
    if (cmd.empty()) return;

    if (cmd == "warp_start") g_pending_warp.store(1, std::memory_order_release);
    else if (cmd == "warp_peak") g_pending_warp.store(2, std::memory_order_release);
    else if (cmd == "warp_end") g_pending_warp.store(3, std::memory_order_release);
    else if (cmd == "warp_ramp") g_pending_warp.store(4, std::memory_order_release);
    else if (cmd == "warp_xyz") {
        float x = 0, y = 0, z = 0;
        if (is >> x >> y >> z) {
            warp_to({x, y, z});
        }
    } else if (cmd == "grid") {   // heights of a field of points, written to grid.txt: x0 y0 x1 y1 step_x step_y [from height]
        float x0 = 0, y0 = 0, x1 = 0, y1 = 0, dx = 0, dy = 0, top = 300.0f;
        if (is >> x0 >> y0 >> x1 >> y1 >> dx >> dy && dx > 0 && dy > 0) {
            is >> top;
            std::ofstream out(g_data_dir + L"\\grid.txt", std::ios::app);
            int n = 0, hits = 0;
            for (float x = x0; x <= x1; x += dx) {
                for (float y = y0; y <= y1 && n < 40000; y += dy, ++n) {
                    float z = 0;
                    if (native_get_ground_z({x, y, top}, z)) { out << x << ' ' << y << ' ' << z << '\n'; ++hits; }
                }
            }
            logf("bridge: grid of %d points, %d with ground", n, hits);
        }
    } else if (cmd == "view") {   // look from one exact point: x y z yaw pitch fov [number written to view.txt once the map stands]
        Vec3f at{};
        float yaw = 0, pitch = 0, fov = 60;
        if (is >> at.x >> at.y >> at.z >> yaw >> pitch >> fov) {
            g_view_number = 0;
            is >> g_view_number;
            // The player is what the map is loaded around, so they come along, unseen and held still.
            const EntityHandle ped = native_player_ped_id();
            native_set_player_invincible(0, true);
            native_freeze_entity_position(ped, true);
            native_set_entity_collision(ped, false, false);
            native_set_entity_visible(ped, false);
            native_set_entity_coords(ped, at);
            const bool made = native_fixed_camera(at, yaw, pitch, fov);
            g_view_at = at;
            g_view_from = GetTickCount64();
            g_view_on = true;
            logf("view: %d at (%.1f, %.1f, %.1f) yaw %.0f pitch %.0f: %s", g_view_number, at.x, at.y, at.z, yaw, pitch, made ? "camera set" : "NO camera");
        }
    } else if (cmd == "view_off") {
        native_fixed_camera_off();
        const EntityHandle ped = native_player_ped_id();
        native_set_entity_visible(ped, true);
        native_set_entity_collision(ped, true, true);
        native_freeze_entity_position(ped, false);
        native_set_player_invincible(0, false);
        g_view_on = false;
        g_view_from = 0;
    } else if (cmd == "clock") {
        int hour = 12, minute = 0;
        if (is >> hour >> minute) native_set_clock(hour, minute);
    } else if (cmd == "reload") {   // names of pieces whose files have changed
        std::vector<std::string> names;
        for (std::string n; is >> n;) names.push_back(n);
        g_builder.reload(names, 20000);
        if (g_view_on) g_view_from = GetTickCount64();
    } else if (cmd == "probeall") {
        g_builder.report_ground();
    } else if (cmd == "probe") {
        float x = 0, y = 0, z = 0;
        while (is >> x >> y) {
            const bool hit = native_get_ground_z({x, y, 300.0f}, z);
            logf("bridge: probe (%.1f, %.1f): %s %.2f", x, y, hit ? "ground at" : "nothing", z);
        }
    } else if (cmd == "ground") {
        const EntityHandle ped = native_player_ped_id();
        const Vec3f at = native_get_entity_coords(ped);
        float z = 0;
        const bool hit = native_get_ground_z({at.x, at.y, at.z + 2.0f}, z);
        logf("bridge: ground check at (%.2f, %.2f, %.2f): %s %.2f, %zu pieces stand", at.x, at.y, at.z, hit ? "ground at" : "nothing", z, g_builder.spawned_count());
    } else if (cmd == "set_god") {
        int v = 0;
        if (is >> v) g_streamer.set_god_mode(v != 0);
    } else if (cmd == "dump_threads") {
        dump_live_threads("cmd");
    } else if (cmd == "pause_thread") {
        uint32_t tid = 0;
        if (is >> tid) {
            native_setup_script_thread_paused(tid, true);
            logf("threads: paused tid=%u", tid);
        }
    } else if (cmd == "resume_thread") {
        uint32_t tid = 0;
        if (is >> tid) {
            native_setup_script_thread_paused(tid, false);
            logf("threads: resumed tid=%u", tid);
        }
    } else if (cmd == "probe_coast_se") {
        // Survey southern tip of Vice Beach & Vice City South shoreline to find exact road corner south of eastern island
        const EntityHandle ped = native_player_ped_id();
        const Vec3f orig = native_get_entity_coords(ped);
        logf("coast-se: starting streamed survey from orig=(%.1f, %.1f, %.1f)", orig.x, orig.y, orig.z);
        const Vec3f probes[] = {
            { 1150.0f, -1850.0f, 15.0f},
            {  900.0f, -2050.0f, 15.0f},
            {  400.0f, -2050.0f, 15.0f},
            { -200.0f, -2050.0f, 15.0f},
            { -900.0f, -2100.0f, 15.0f},
            {-1500.0f, -2200.0f, 15.0f},
            {-1700.0f, -1900.0f, 15.0f},
            {-1000.0f, -5700.0f, 15.0f},
        };
        for (const auto& q : probes) {
            native_freeze_entity_position(ped, true);
            native_set_entity_coords(ped, q);
            loader_vicehook_wait(700);
            Vec3f node{};
            float hdg = 0.0f;
            float gz = -999.0f;
            native_get_ground_z({q.x, q.y, 100.0f}, gz);
            if (native_get_closest_vehicle_node(q, node, hdg)) {
                logf("coast-se: q=(%.0f,%.0f) gz=%.1f -> road=(%.1f, %.1f, %.2f) hdg=%.2f rad",
                     q.x, q.y, gz, node.x, node.y, node.z, hdg);
            } else {
                logf("coast-se: q=(%.0f,%.0f) gz=%.1f -> NO_ROAD", q.x, q.y, gz);
            }
        }
        native_set_entity_coords(ped, orig);
        native_freeze_entity_position(ped, false);
    } else if (cmd == "editor_toggle") {
        g_builder.toggle_editor();
    } else if (cmd == "spawn_prop") {
        int idx = -1;
        is >> idx;
        g_builder.spawn_preset_ahead(idx);
    } else if (cmd == "nudge") {
        float dx = 0, dy = 0, dz = 0;
        if (is >> dx >> dy >> dz) g_builder.nudge_selected({dx, dy, dz});
    } else if (cmd == "rotate") {
        float rx = 0, ry = 0, rz = 0;
        if (is >> rx >> ry >> rz) g_builder.rotate_selected({rx, ry, rz});
    } else if (cmd == "delete_selected") {
        g_builder.delete_selected();
    } else if (cmd == "set_bridge_start") {
        double x = 0, y = 0, z = 0;
        if (is >> x >> y >> z) {
            g_stream_cfg.spec.start_x = x;
            g_stream_cfg.spec.start_y = y;
            g_stream_cfg.spec.start_z = z;
            g_streamer.reconfigure(g_stream_cfg.spec);
        }
    } else if (cmd == "set_bridge_end") {
        double x = 0, y = 0, z = 0;
        if (is >> x >> y >> z) {
            g_stream_cfg.spec.end_x = x;
            g_stream_cfg.spec.end_y = y;
            g_stream_cfg.spec.end_z = z;
            g_streamer.reconfigure(g_stream_cfg.spec);
        }
    } else if (cmd == "save_map") {
        g_builder.save_addon(g_addon_path, g_stream_cfg.spec);
    } else if (cmd == "reload_map") {
        if (g_builder.load_all_addons(g_stream_cfg.spec) > 0) {
            g_streamer.reconfigure(g_stream_cfg.spec);
        }
    } else if (cmd == "buy_property") {
        const EntityHandle ped = native_player_ped_id();
        const Vec3f pos = native_get_entity_coords(ped);
        g_properties.buy_nearest(pos);
    } else if (cmd == "warp_hub") {
        g_streamer.warp_player_to_xyz({static_cast<float>(g_stream_cfg.spec.end_x + 45.0),
                                       static_cast<float>(g_stream_cfg.spec.end_y),
                                       static_cast<float>(g_stream_cfg.spec.end_z + 2.0)});
    } else if (cmd == "status") {
        const EntityHandle ped = native_player_ped_id();
        const Vec3f pos = native_get_entity_coords(ped);
        const int hp = native_get_entity_health(ped);
        const bool edead = native_is_entity_dead(ped);
        const bool pdead = native_is_player_dead(0);
        const auto& ps = g_pop_shifter.state();
        logf("bridge: status pos=(%.1f, %.1f, %.1f) hp=%d edead=%d pdead=%d god=%d zone=%s(leo=%.2f,isl2=%.2f) decks=%zu piers=%zu hub=%zu props=%zu",
             pos.x, pos.y, pos.z, hp, edead ? 1 : 0, pdead ? 1 : 0,
             g_streamer.god_mode() ? 1 : 0,
             PopulationShifter::zone_name(ps.zone), ps.leonida_density, ps.island2_density,
             g_streamer.active_deck_count(), g_streamer.active_pylon_count(),
             g_island_hub.active_object_count(), g_builder.prop_count());
    }
}

void startup_mod(HMODULE mod) {
    if (g_initialized.exchange(true)) return;
    g_stopping.store(false, std::memory_order_release);

    const std::wstring dir = module_dir(mod) + L"\\gta6-ocean-bridge";
    g_data_dir = dir;
    CreateDirectoryW(dir.c_str(), nullptr);
    const std::wstring addons_dir = dir + L"\\addons";
    CreateDirectoryW(addons_dir.c_str(), nullptr);
    g_addon_path = addons_dir + L"\\ocean_bridge_addon.json";

    load_ini(dir + L"\\ocean_bridge.ini");

    {
        std::lock_guard<std::mutex> lk(g_log_mx);
        g_log_file = _wfopen((dir + L"\\ocean_bridge.log").c_str(), L"a");
    }

    logf("ocean-bridge: v%s started (loader=%s)", kModVersion, loader_name());
    boundary_patch_apply(logf, g_bound_cfg);
    g_builder.init(logf, addons_dir);
    g_builder.load_all_addons(g_stream_cfg.spec);
    g_streamer.init(logf, g_stream_cfg);
    g_pop_shifter.init(logf);
    g_properties.init(logf, addons_dir + L"\\properties.json");
    g_island_hub.init(logf, {static_cast<float>(g_stream_cfg.spec.end_x),
                             static_cast<float>(g_stream_cfg.spec.end_y),
                             static_cast<float>(g_stream_cfg.spec.end_z)});
}

void shutdown_mod() {
    if (!g_initialized.exchange(false)) return;
    g_stopping.store(true, std::memory_order_release);
    g_island_hub.shutdown();
    g_properties.shutdown();
    g_builder.shutdown();
    g_streamer.shutdown();
    path_injector_restore(logf);
    boundary_patch_restore(logf);
    std::lock_guard<std::mutex> lk(g_log_mx);
    if (g_log_file) {
        std::fclose(g_log_file);
        g_log_file = nullptr;
    }
}

void tick_mod() {
    if (g_stopping.load(std::memory_order_acquire)) return;
    if (!boundary_patch_active()) boundary_patch_apply(logf, g_bound_cfg);
    if (!path_injector_active() && !g_data_dir.empty()) {
        path_injector_apply(logf, g_data_dir + L"\\ls_paths.bin");
    }
    path_injector_watch(logf);

    g_streamer.tick();

    const EntityHandle ped = native_player_ped_id();
    const Vec3f pos = native_get_entity_coords(ped);

    // Track health/death transitions automatically for OOB diagnostics
    static int last_hp = -999;
    static bool last_dead = false;
    if (ped.valid()) {
        const int hp = native_get_entity_health(ped);
        const bool dead = native_is_entity_dead(ped) || native_is_player_dead(0);
        if (last_hp != -999 && (hp < last_hp || (dead && !last_dead))) {
            logf("oob-watch: DAMAGE/DEATH pos=(%.1f, %.1f, %.1f) hp=%d->%d dead=%d->%d",
                 pos.x, pos.y, pos.z, last_hp, hp, last_dead ? 1 : 0, dead ? 1 : 0);
            if (dead && !last_dead) dump_live_threads("on_death");
        }
        last_hp = hp;
        last_dead = dead;
    }

    for (auto& h : g_hidden) {
        const bool near_it = std::hypot(h.pos.x - pos.x, h.pos.y - pos.y) < 600.0;
        if (!near_it) h.calls = 0;
        // asked a few times: the map part with the post may come in after us
        if (near_it && h.calls < 5 && GetTickCount64() - h.last > 6000) {
            native_hide_model(h.pos, h.radius, h.model);
            ++h.calls;
            h.last = GetTickCount64();
            logf("bridge: hid 0x%016llX at (%.1f, %.1f, %.1f)", static_cast<unsigned long long>(h.model), h.pos.x, h.pos.y, h.pos.z);
        }
    }

    // Tell the one who asked for a view that every piece round it stands within 150 m (or that 20 s were not enough).
    if (g_view_on && g_view_from && GetTickCount64() > g_view_from + 1500) {
        const bool ready = !g_builder.reloading() && g_builder.ground_ready(g_view_at, 150.0);
        if (ready || GetTickCount64() > g_view_from + 20000) {
            std::ofstream(g_data_dir + L"\\view.txt") << g_view_number << (ready ? " ready" : " late") << '\n';
            logf("view: %d %s after %llu ms, %zu pieces stand", g_view_number, ready ? "ready" : "LATE",
                 static_cast<unsigned long long>(GetTickCount64() - g_view_from), g_builder.spawned_count());
            g_view_from = 0;
        }
    }

    bool bridge_dirty = false;
    g_builder.tick(pos, g_stream_cfg.spec, bridge_dirty);
    if (bridge_dirty) g_streamer.reconfigure(g_stream_cfg.spec);
    g_pop_shifter.tick(pos);
    g_properties.tick(pos);
    if (!g_builder.replaces_hub()) g_island_hub.tick(pos);

    // After a warp the player hangs still until the ground below exists (20 s at most).
    if (g_hold_until.load()) {
        const bool ready = GetTickCount64() > g_hold_from.load() + 1000 && g_builder.ground_ready(pos, 300.0);
        if (ready || GetTickCount64() > g_hold_until.load()) {
            const EntityHandle veh = native_get_vehicle_ped_is_using(ped);
            native_freeze_entity_position(veh.valid() ? veh : ped, false);
            logf("bridge: ground %s after %llu ms, %zu pieces stand, player at (%.1f, %.1f, %.1f)", ready ? "ready" : "NOT ready",
                 static_cast<unsigned long long>(GetTickCount64() - g_hold_from.load()), g_builder.spawned_count(), pos.x, pos.y, pos.z);
            g_hold_until.store(0);
        }
    }

    // Poll deterministic file command trigger (plugins\gta6-ocean-bridge\cmd.txt)
    static ULONGLONG last_cmd_poll = 0;
    const ULONGLONG now = GetTickCount64();
    if (now - last_cmd_poll >= 350 && !g_data_dir.empty()) {
        last_cmd_poll = now;
        const std::wstring cmd_path = g_data_dir + L"\\cmd.txt";
        if (GetFileAttributesW(cmd_path.c_str()) != INVALID_FILE_ATTRIBUTES) {
            std::vector<std::string> lines;
            {
                std::ifstream in(cmd_path);
                std::string l;
                while (std::getline(in, l)) {
                    while (!l.empty() && (l.back() == '\r' || l.back() == '\n' || l.back() == ' ')) l.pop_back();
                    if (!l.empty()) lines.push_back(l);
                }
            }
            DeleteFileW(cmd_path.c_str());
            for (const auto& l : lines) handle_command(l);
        }
    }

    if (g_enable_hotkeys && !g_builder.editor_active()) {
        if (key_just_pressed(VK_NUMPAD7)) g_pending_warp.store(1, std::memory_order_release);
        if (key_just_pressed(VK_NUMPAD8)) g_pending_warp.store(2, std::memory_order_release);
        if (key_just_pressed(VK_NUMPAD9)) g_pending_warp.store(3, std::memory_order_release);
    }

    const int warp = g_pending_warp.exchange(0, std::memory_order_acq_rel);
    if (warp != 0 && !g_stream_cfg.stock_bridge) {
        warp_to(g_route[warp == 1 ? 0 : warp == 3 ? 2 : 1]);
    } else if (warp != 0) {
        const double L = bridge_total_length(g_stream_cfg.spec);
        if (warp == 1) g_streamer.warp_player_to_distance(20.0);
        else if (warp == 2) g_streamer.warp_player_to_distance(L * 0.5);
        else if (warp == 3) g_streamer.warp_player_to_distance(L - 20.0);
        else if (warp == 4) g_streamer.warp_player_to_distance(450.0);
    }
}

void VISE_CALL vise_tick_cb(void*, double) { tick_mod(); }

void vicehook_fiber_main() {
    startup_mod(g_self_module);
    while (!g_stopping.load(std::memory_order_acquire)) {
        tick_mod();
        loader_vicehook_wait(0);
    }
}

void vicehook_unload_cb() { shutdown_mod(); }

} // namespace

extern "C" {

VISE_PLUGIN_EXPORT vise_status_t VISE_CALL vise_plugin_entry(const vise_host_api_v1* host,
                                                             vise_plugin_info_v1* info) {
    constexpr uint32_t kAbi11TableSize = 88;
    if (!host || !info) return VISE_ERR_INVALID_ARG;
    if (host->abi_major != VISE_ABI_MAJOR || host->abi_minor < 1 || host->size < kAbi11TableSize) {
        return VISE_ERR_ABI_MISMATCH;
    }
    const vise_status_t st = vise::fill_info(info, kModName, kModVersion, kModAuthor);
    if (st != VISE_OK) return st;
    if (info->abi_minor > host->abi_minor) info->abi_minor = host->abi_minor;

    g_vise_active.store(true, std::memory_order_release);
    loader_attach_vise(host);
    startup_mod(g_self_module);

    if (host->register_tick) {
        host->register_tick(host->ctx, &vise_tick_cb, nullptr, &g_vise_tick_handle);
    }
    return VISE_OK;
}

VISE_PLUGIN_EXPORT void VISE_CALL vise_plugin_shutdown(const vise_host_api_v1* host) {
    if (host && host->unregister_tick && g_vise_tick_handle.id != 0) {
        host->unregister_tick(host->ctx, g_vise_tick_handle);
        g_vise_tick_handle = {};
    }
    shutdown_mod();
    loader_detach_vise();
}

} // extern "C"

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
        g_self_module = module;
        if (!g_vise_active.load(std::memory_order_acquire)) {
            loader_attach_vicehook(module, &vicehook_fiber_main, &vicehook_unload_cb, &on_vicehook_key);
        }
    } else if (reason == DLL_PROCESS_DETACH) {
        shutdown_mod();
        loader_detach_vicehook(module);
    }
    return TRUE;
}
