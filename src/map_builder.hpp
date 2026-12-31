#pragma once

#include "bridge_math.hpp"
#include "boundary_patch.hpp"
#include "loader_bridge.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace obridge {

struct PropPreset {
    const char* name;
    uint64_t visual_hash64;
    uint64_t collision_hash64; // 0 if visual itself is fragment or no separate collision
};

struct PlacedProp {
    std::string name;
    uint64_t visual_hash64 = 0;
    uint64_t collision_hash64 = 0;
    Vec3f pos{};
    Vec3f rot_deg{};
    double stream_radius = 0.0;  // 0 = the builder's own distance
    double low = 0.0;            // its lowest point: the game makes it with that point at the height asked for
    bool solid = true;           // false: seen, never touched (distant land)
    bool plant = false;          // a tree, bush or grass: never the ground a warped player waits for
    // Runtime handles (not persisted)
    EntityHandle vis_handle{};
    EntityHandle col_handle{};
    bool spawned = false;
    bool hidden = false;           // a far version, unseen while its near one stands
    bool held = false;             // its model was requested and not yet given back to the game
    unsigned long long asked = 0;  // when the game was asked to make it, 0: not on its way
};

struct AddonManifest {
    bool has_bridge = false;
    BridgeSpec bridge{};
    bool replaces_hub = false;   // real land lies where the arrival plaza would be
    std::vector<PlacedProp> props;
};

// Pure JSON serialization/deserialization (unit-tested offline without game)
std::string serialize_addon_json(const AddonManifest& manifest);
bool parse_addon_json(const std::string& json, AddonManifest& out);

// Spatial tile streaming (254m grid): parses tile filenames such as
// "20_ls_plants_36_49.json" or "tile_-36_49.json" without loading their JSON at startup.
constexpr double kTileCellSize = 254.0;
bool parse_lazy_tile_name(const std::wstring& filename, int& out_cx, int& out_cy);

// How far a piece counts as being. The map is also measured from a point ahead on the way, so it is
// there in time. Asking for a piece, removing it and making room must all use this same distance:
// otherwise a piece asked for because of the point ahead is removed at once and asked for again.
inline double counted_distance(const PlacedProp& p, double from_player, double from_ahead) {
    return p.plant ? from_player : std::min(from_player, from_ahead);
}
inline bool out_of_reach(double counted, double reach, double slack) {
    return counted > reach + std::min(slack, reach * 0.12);
}

// Each pass asks for a few pieces only. Plants stand so close together that they could take every
// turn and keep the road and the buildings ahead waiting, so they get a small share while any
// solid piece waits, and all of the rest otherwise.
constexpr size_t kTurnsPerPass = 24;
constexpr size_t kPlantTurnsWhileMapWaits = 6;
using WantedPiece = std::pair<double, PlacedProp*>;  // how urgent (lower first), and which
// `wanted` comes in sorted; leaves at most `turns` pieces, the map before the plants.
void share_turns(std::vector<WantedPiece>& wanted, size_t turns);

// Near and far versions of the same buildings lie in the same place: drawn together they flicker through each other.
// "lsd_42_05_0" is the far version of the cell that "lsc_42_05_00", "lsc_42_05_01", ... build close by.
// Gives the cell they share and which of the two a piece is; false for a piece that has no other version.
bool near_or_far(const std::string& name, std::string& cell, bool& far_version);
// Which far pieces must not be seen now: those of cells whose near pieces all stand. One entry per piece of the list.
std::vector<bool> covered_far(const std::vector<PlacedProp>& props);

struct LazyTile {
    std::wstring path;
    int cx = 0;
    int cy = 0;
    double center_x = 0.0;
    double center_y = 0.0;
    bool loaded = false;
    std::vector<PlacedProp> props;
};

class MapBuilder {
public:
    void init(LogFn log, const std::wstring& addon_dir);
    void shutdown();

    bool load_addon(const std::wstring& path, BridgeSpec& io_bridge_spec);
    int load_all_addons(BridgeSpec& io_bridge_spec);
    bool save_addon(const std::wstring& path, const BridgeSpec& bridge_spec) const;

    void toggle_editor();
    bool editor_active() const { return editor_active_; }

    // Programmatic & interactive actions
    int spawn_preset_ahead(int preset_idx = -1);
    int spawn_prop_at(const std::string& name, uint64_t vis_hash, uint64_t col_hash, Vec3f pos, Vec3f rot_deg);
    void nudge_selected(Vec3f delta);
    void rotate_selected(Vec3f delta_deg);
    void delete_selected();
    void cycle_preset(int dir);
    void cycle_selection(int dir);

    void tick(const Vec3f& player_pos, BridgeSpec& io_bridge_spec, bool& out_bridge_dirty);

    // Takes every standing piece of these models away and keeps it away until the game has dropped the
    // model from its memory (at most `wait_ms`), so that it is read from its file again. Returns how many stood.
    int reload(const std::vector<std::string>& names, unsigned long long wait_ms);
    size_t reloading() const { return away_.size(); }

    size_t prop_count() const { return props_.size(); }
    size_t lazy_tile_count() const { return tiles_.size(); }
    size_t loaded_tile_count() const;
    size_t spawned_count() const;
    void report_ground() const;  // logs what the game says about the ground at the middle of every solid piece that stands
    bool replaces_hub() const { return replaces_hub_; }
    // True once every solid piece whose middle is within `radius` of `pos` stands.
    bool ground_ready(const Vec3f& pos, double radius) const;
    int selected_index() const { return selected_idx_; }
    const PropPreset& current_preset() const;
    static const std::vector<PropPreset>& presets();

private:
    void apply_transform(PlacedProp& p);
    void despawn_prop(PlacedProp& p);
    void scan_tile_dir(const std::wstring& dir, bool lazy_only);
    void update_lazy_tiles(const Vec3f& player_pos);
    void update_streaming(const Vec3f& player_pos);
    void take_arrivals();
    void hide_covered_far();
    unsigned long long next_cover_ = 0;
    void handle_input(BridgeSpec& io_bridge_spec, bool& out_bridge_dirty);

    void watch_reloads();

    struct Away {
        uint64_t model = 0;
        std::string name;
        unsigned long long since = 0;
        unsigned long long until = 0;
    };
    std::vector<Away> away_;
    LogFn log_ = nullptr;
    std::wstring addon_dir_;
    std::vector<PlacedProp> props_;
    std::vector<LazyTile> tiles_;
    bool replaces_hub_ = false;
    int selected_idx_ = -1;
    int preset_idx_ = 0;
    bool editor_active_ = false;
    bool prev_vk_[256] = {};
    unsigned long long next_report_ = 0;
    double stream_radius_ = 700.0;
    double despawn_radius_ = 950.0;
    double tile_load_radius_ = 450.0;
    double tile_unload_radius_ = 650.0;
};

} // namespace obridge
