#pragma once

#include "bridge_math.hpp"
#include "boundary_patch.hpp"
#include "loader_bridge.hpp"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace obridge {

struct StreamerConfig {
    BridgeSpec spec{};

    // Dual-layer deck: HD visual drawable + invisible solid fragment collision (exact same bounds & pivot!)
    uint64_t deck_visual_hash64    = 0xEB68F3EB2E5EE87FULL; // prefab_am_bridge_02_hd (36.9x28.3x6.2)
    uint64_t deck_collision_hash64 = 0x1E01A4C835893B0EULL; // prefab_am_bridge_02_slod (ASSET_TYPE_FRAGMENT)

    // Dual-layer grounded pier: HD concrete column + invisible solid fragment collision
    uint64_t pylon_visual_hash64    = 0xB7864DAAF396ACE4ULL; // prefab_am_bridge_13_hd (20.1x17.8x34.4, z_top=+30.1)
    uint64_t pylon_collision_hash64 = 0xDF735BD8481F76C7ULL; // prefab_am_bridge_13_slod (ASSET_TYPE_FRAGMENT)

    PivotCompensation deck_pivot{-10.81, 2.40};
    double pylon_local_x_center = -4.25;  // (-14.3 + 5.8) / 2
    double pylon_local_z_top    = 30.10;  // bbMax.z of prefab_am_bridge_13_hd
    double deck_underside_drop  = 5.00;   // underside of deck girders below road asphalt surface

    double stream_radius  = 650.0;
    double despawn_radius = 900.0;
    bool deck_length_axis_x = true;
    int lod_distance = 1200;
    bool guard_oob_vehicles = true;
    bool stock_bridge = true;     // the first, straight bridge of stock pieces; 0 when the add-on lists bring their own
    bool god_mode_testing = false; // Default OFF so normal gameplay & OOB fix are genuinely tested
};

struct DeckPair {
    EntityHandle visual{};
    EntityHandle collision{};
};

class BridgeStreamer {
public:
    void init(LogFn log, const StreamerConfig& cfg);
    void reconfigure(const BridgeSpec& new_spec);
    void set_god_mode(bool enabled);
    bool god_mode() const { return cfg_.god_mode_testing; }
    const StreamerConfig& config() const { return cfg_; }
    void tick();
    void despawn_all();
    void shutdown();

    void warp_player_to_distance(double s);
    void warp_player_to_xyz(Vec3f pos);

    size_t active_deck_count() const { return active_decks_.size(); }
    size_t active_pylon_count() const { return active_pylons_.size(); }

private:
    void update_window(const Vec3f& player_pos);

    LogFn log_ = nullptr;
    StreamerConfig cfg_{};
    std::vector<BridgeSample> decks_;
    std::vector<BridgeSample> pylons_;
    std::unordered_map<size_t, DeckPair> active_decks_;
    std::unordered_map<size_t, std::vector<EntityHandle>> active_pylons_;
    bool model_requested_ = false;
};

} // namespace obridge
