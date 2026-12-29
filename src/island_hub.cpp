#include "island_hub.hpp"

#include <cmath>

namespace obridge {

namespace {
// Verified HD visual + solid fragment pairs from am_bridges.xml
constexpr uint64_t kDeckVis   = 0xEB68F3EB2E5EE87FULL; // prefab_am_bridge_02_hd (36.9 x 28.3 x 6.2)
constexpr uint64_t kDeckCol   = 0x1E01A4C835893B0EULL; // prefab_am_bridge_02_slod (FRAGMENT)
constexpr uint64_t kPierVis   = 0xB7864DAAF396ACE4ULL; // prefab_am_bridge_13_hd (20.1 x 17.8 x 34.4)
constexpr uint64_t kPierCol   = 0xDF735BD8481F76C7ULL; // prefab_am_bridge_13_slod (FRAGMENT)
constexpr uint64_t kArchVis   = 0xC65F91DF833CA878ULL; // prefab_am_bridge_17_hd (122.8 x 13.9 x 45.0 landmark arch)
} // namespace

void IslandHubStreamer::init(LogFn log, Vec3f anchor) {
    log_ = log;
    anchor_ = anchor;
    models_requested_ = false;
    spawned_ = false;
}

void IslandHubStreamer::spawn_hub() {
    if (spawned_) return;

    auto place_pair = [this](uint64_t vis_h, uint64_t col_h, Vec3f pos, Vec3f rot_rad) {
        if (col_h) {
            EntityHandle c = native_create_object_no_offset(col_h, pos);
            if (c.valid()) {
                native_set_entity_rotation_rad(c, rot_rad);
                native_freeze_entity_position(c, true);
                native_set_entity_collision(c, true, true);
                native_set_entity_visible(c, false);
                native_set_entity_lod_dist(c, 1200);
                handles_.push_back(c);
            }
        }
        if (vis_h) {
            EntityHandle v = native_create_object_no_offset(vis_h, pos);
            if (v.valid()) {
                native_set_entity_rotation_rad(v, rot_rad);
                native_freeze_entity_position(v, true);
                native_set_entity_collision(v, false, false);
                native_set_entity_lod_dist(v, 1200);
                handles_.push_back(v);
            }
        }
    };

    // 4x3 solid HD Arrival Plaza (120 m x 84 m) extending east from bridge terminus (X = 9015..9135)
    // Compensated for prefab_am_bridge_02 local pivot (-10.81, 0, +3.20)
    for (int ix = 0; ix < 4; ++ix) {
        for (int iy = -1; iy <= 1; ++iy) {
            const Vec3f pos{
                anchor_.x + 25.0f + ix * 30.0f + 10.81f,
                anchor_.y + iy * 27.5f,
                anchor_.z - 3.20f
            };
            place_pair(kDeckVis, kDeckCol, pos, {0.0f, 0.0f, 0.0f});
        }
    }

    // 4 grounded ocean foundation piers beneath the arrival plaza corners
    const float pier_offsets[4][2] = {
        { 40.0f, -27.5f},
        { 40.0f,  27.5f},
        {115.0f, -27.5f},
        {115.0f,  27.5f},
    };
    for (const auto& po : pier_offsets) {
        for (float z = anchor_.z - 35.1f; z > -40.0f; z -= 30.0f) {
            place_pair(kPierVis, kPierCol, {anchor_.x + po[0] + 4.25f, anchor_.y + po[1], z}, {0.0f, 0.0f, 0.0f});
        }
    }

    // Iconic 122m welcome arch framing the Second Island Arrival Gateway
    if (native_has_model_loaded(kArchVis)) {
        place_pair(kArchVis, 0, {anchor_.x + 65.0f, anchor_.y, anchor_.z - 1.5f}, {0.0f, 0.0f, 0.0f});
    }

    spawned_ = !handles_.empty();
    if (log_ && spawned_) {
        log_("island-hub: spawned Second Island Arrival Plaza (%zu objs) at (%.1f, %.1f, %.1f)",
             handles_.size(), anchor_.x, anchor_.y, anchor_.z);
    }
}

void IslandHubStreamer::despawn_hub() {
    for (auto& h : handles_) native_delete_object(h);
    handles_.clear();
    spawned_ = false;
}

void IslandHubStreamer::tick(const Vec3f& player_pos) {
    const double d = std::hypot(player_pos.x - anchor_.x, player_pos.y - anchor_.y);
    if (d > 1000.0) {
        if (spawned_) despawn_hub();
        return;
    }
    if (!models_requested_) {
        native_request_model(kDeckVis);
        native_request_model(kDeckCol);
        native_request_model(kPierVis);
        native_request_model(kPierCol);
        native_request_model(kArchVis);
        models_requested_ = true;
    }
    if (!spawned_ && d <= 700.0 &&
        native_has_model_loaded(kDeckVis) && native_has_model_loaded(kDeckCol) &&
        native_has_model_loaded(kPierVis)) {
        spawn_hub();
    }
}

void IslandHubStreamer::shutdown() {
    despawn_hub();
}

} // namespace obridge
