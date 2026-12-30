#include "bridge_streamer.hpp"
#include "population_shifter.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace obridge {

namespace {
// GTA VI 1.0.2.1 ENTITY::SET_ENTITY_ROTATION takes RADIANS (proven visually in test_v2_ramp.png
// and test_v4_ramp.png: +pitch_rad tilts local +X UP (+Z) cleanly matching compute_pivot_compensated_origin()).
Vec3f segment_rotation_rad(const BridgeSample& seg, bool length_axis_x) {
    if (length_axis_x) {
        return {0.0f,
                static_cast<float>(seg.pitch_rad),
                static_cast<float>(seg.yaw_rad + kPi * 0.5)};
    }
    return {static_cast<float>(seg.pitch_rad),
            0.0f,
            static_cast<float>(seg.yaw_rad)};
}
} // namespace

void BridgeStreamer::init(LogFn log, const StreamerConfig& cfg) {
    log_ = log;
    cfg_ = cfg;
    decks_ = build_deck_segments(cfg_.spec);
    pylons_ = build_pylon_positions(cfg_.spec);
    model_requested_ = false;
    if (log_) {
        log_("bridge: initialized HD dual-layer spline %.0f m (%zu decks @ %.1fm, %zu piers @ %.0fm, Z=%.1f m, god=%d)",
             bridge_total_length(cfg_.spec), decks_.size(), cfg_.spec.segment_length,
             pylons_.size(), cfg_.spec.pylon_spacing, cfg_.spec.clearance_z,
             cfg_.god_mode_testing ? 1 : 0);
    }
}

void BridgeStreamer::reconfigure(const BridgeSpec& new_spec) {
    despawn_all();
    cfg_.spec = new_spec;
    decks_ = build_deck_segments(cfg_.spec);
    pylons_ = build_pylon_positions(cfg_.spec);
    if (log_) {
        log_("bridge: reconfigured start=(%.1f,%.1f,%.1f) end=(%.1f,%.1f,%.1f) Z=%.1f m (%zu decks, %zu piers)",
             new_spec.start_x, new_spec.start_y, new_spec.start_z,
             new_spec.end_x, new_spec.end_y, new_spec.end_z, new_spec.clearance_z,
             decks_.size(), pylons_.size());
    }
}

void BridgeStreamer::set_god_mode(bool enabled) {
    cfg_.god_mode_testing = enabled;
    const EntityHandle ped = native_player_ped_id();
    native_set_player_invincible(0, enabled);
    if (ped.valid()) {
        native_set_entity_invincible(ped, enabled);
        const EntityHandle veh = native_get_vehicle_ped_is_using(ped);
        if (veh.valid()) native_set_entity_invincible(veh, enabled);
    }
    if (log_) log_("bridge: god_mode_testing=%d", enabled ? 1 : 0);
}

void BridgeStreamer::tick() {
    const EntityHandle ped = native_player_ped_id();
    if (!ped.valid()) return;

    if (cfg_.god_mode_testing) {
        native_set_player_invincible(0, true);
        native_set_entity_invincible(ped, true);
        native_set_entity_health(ped, 200);
    }

    const EntityHandle veh = native_get_vehicle_ped_is_using(ped);
    if (cfg_.god_mode_testing && veh.valid()) {
        native_set_entity_invincible(veh, true);
    }

    const Vec3f pos = native_get_entity_coords(veh.valid() ? veh : ped);

    if (cfg_.guard_oob_vehicles && veh.valid() && (pos.x > cfg_.spec.leonida_east_edge_x - 200.0 || island_distance(pos.x, pos.y) < 900.0)) {
        native_keep_vehicle_alive(veh);
    }

    // Calm water simulation on connected add-on islands (including the tropical island addition
    // for the online mode of this game's predecessor) so pools, coves, harbors, rivers, lakes,
    // and sheltered coastlines do not undulate like open ocean swells.
    static bool island_water_calmed = false;
    const auto zone_st = compute_population_shift(pos.x, pos.y);
    const bool on_tropical_island = (pos.x >= 400.0f && pos.x <= 4200.0f &&
                                     pos.y >= -8500.0f && pos.y <= -5000.0f);
    if (zone_st.zone == MapZone::SecondIsland || on_tropical_island) {
        // Strict min/max wave-motion clamp:
        // Inland lakes, rivers, pools, canals, and the tropical harbor get 0.0f (flat, zero swell over land);
        // outer coastlines get gentle non-overflowing ripples (0.05f wave scaler, 0.15f Beaufort).
        const bool tropical_harbor = on_tropical_island &&
            (pos.x >= 2000.0f && pos.x <= 2900.0f && pos.y >= -7200.0f && pos.y <= -6250.0f);
        const bool inland = on_tropical_island
            ? (pos.z > 1.8f || tropical_harbor || (pos.x > 1400.0f && pos.x < 3000.0f && pos.y > -7600.0f && pos.y < -6000.0f))
            : (pos.z > 2.2f || (pos.x > -12600.0f && pos.x < -7800.0f && pos.y > 7600.0f && pos.y < 14600.0f));
        native_set_calmed_wave_height_scaler(inland ? 0.0f : 0.05f);
        native_override_ocean_beaufort_scale(inland ? 0.0f : 0.15f);
        island_water_calmed = true;
    } else if (island_water_calmed) {
        native_set_calmed_wave_height_scaler(1.0f);
        native_override_ocean_beaufort_scale(-1.0f);
        island_water_calmed = false;
    }

    if (!cfg_.stock_bridge) return;

    if (!model_requested_) {
        if (cfg_.deck_visual_hash64)    native_request_model(cfg_.deck_visual_hash64);
        if (cfg_.deck_collision_hash64) native_request_model(cfg_.deck_collision_hash64);
        if (cfg_.pylon_visual_hash64)   native_request_model(cfg_.pylon_visual_hash64);
        if (cfg_.pylon_collision_hash64) native_request_model(cfg_.pylon_collision_hash64);
        model_requested_ = true;
    }

    update_window(pos);
}

void BridgeStreamer::update_window(const Vec3f& player_pos) {
    double s_proj = 0.0, d_perp = 0.0;
    project_onto_bridge(cfg_.spec, player_pos.x, player_pos.y, s_proj, d_perp);

    const bool deck_vis_ready = cfg_.deck_visual_hash64 && native_has_model_loaded(cfg_.deck_visual_hash64);
    const bool deck_col_ready = cfg_.deck_collision_hash64 && native_has_model_loaded(cfg_.deck_collision_hash64);
    const bool pylon_vis_ready = cfg_.pylon_visual_hash64 && native_has_model_loaded(cfg_.pylon_visual_hash64);
    const bool pylon_col_ready = cfg_.pylon_collision_hash64 && native_has_model_loaded(cfg_.pylon_collision_hash64);

    static bool logged_ready = false;
    if ((deck_vis_ready || deck_col_ready) && !logged_ready) {
        logged_ready = true;
        if (log_) {
            log_("bridge: models ready (deck_hd=%d, deck_col=%d, pier_hd=%d, pier_col=%d)",
                 deck_vis_ready ? 1 : 0, deck_col_ready ? 1 : 0,
                 pylon_vis_ready ? 1 : 0, pylon_col_ready ? 1 : 0);
        }
    }

    // 1. Despawn segments outside despawn_radius
    for (auto it = active_decks_.begin(); it != active_decks_.end(); ) {
        const auto& seg = decks_[it->first];
        if (std::hypot(seg.x - player_pos.x, seg.y - player_pos.y) > cfg_.despawn_radius) {
            native_delete_object(it->second.visual);
            native_delete_object(it->second.collision);
            it = active_decks_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = active_pylons_.begin(); it != active_pylons_.end(); ) {
        const auto& py = pylons_[it->first];
        if (std::hypot(py.x - player_pos.x, py.y - player_pos.y) > cfg_.despawn_radius) {
            for (auto& h : it->second) native_delete_object(h);
            it = active_pylons_.erase(it);
        } else {
            ++it;
        }
    }

    if (d_perp > cfg_.stream_radius + 200.0) return;

    // 2. Spawn CLOSEST missing dual-layer deck segment (HD visual + hidden solid fragment collision)
    if (deck_vis_ready && deck_col_ready) {
        size_t best_idx = SIZE_MAX;
        double best_dist = cfg_.stream_radius + 1.0;
        for (size_t i = 0; i < decks_.size(); ++i) {
            if (active_decks_.count(i)) continue;
            const double d = std::hypot(decks_[i].x - player_pos.x, decks_[i].y - player_pos.y);
            if (d <= cfg_.stream_radius && d < best_dist) {
                best_dist = d;
                best_idx = i;
            }
        }
        if (best_idx != SIZE_MAX) {
            const auto& seg = decks_[best_idx];
            const Vec3f origin = compute_pivot_compensated_origin(cfg_.spec, seg, cfg_.deck_pivot);
            const Vec3f rot_rad = segment_rotation_rad(seg, cfg_.deck_length_axis_x);

            DeckPair pair{};
            // Solid hidden collision fragment
            pair.collision = native_create_object_no_offset(cfg_.deck_collision_hash64, origin);
            if (pair.collision.valid()) {
                native_set_entity_rotation_rad(pair.collision, rot_rad);
                native_freeze_entity_position(pair.collision, true);
                native_set_entity_collision(pair.collision, true, true);
                native_set_entity_visible(pair.collision, false);
                native_set_entity_lod_dist(pair.collision, cfg_.lod_distance);
            }
            // High-res HD visual shell (no duplicate physics needed)
            pair.visual = native_create_object_no_offset(cfg_.deck_visual_hash64, origin);
            if (pair.visual.valid()) {
                native_set_entity_rotation_rad(pair.visual, rot_rad);
                native_freeze_entity_position(pair.visual, true);
                native_set_entity_collision(pair.visual, false, false);
                native_set_entity_lod_dist(pair.visual, cfg_.lod_distance);
            }
            if (pair.collision.valid() || pair.visual.valid()) {
                active_decks_[best_idx] = pair;
                if (log_ && (active_decks_.size() == 1 || active_decks_.size() % 8 == 0)) {
                    log_("bridge: spawned HD+col deck #%zu at (%.1f, %.1f, %.1f) pitch=%.4f rad (%.2f deg) [decks=%zu piers=%zu]",
                         best_idx, seg.x, seg.y, seg.z, rot_rad.y, seg.pitch_rad * (180.0 / kPi),
                         active_decks_.size(), active_pylons_.size());
                }
            }
        }
    }

    // 3. Spawn CLOSEST missing ocean-grounded HD concrete pier (flush under deck -> below seabed)
    if (pylon_vis_ready) {
        size_t best_idx = SIZE_MAX;
        double best_dist = cfg_.stream_radius + 1.0;
        for (size_t i = 0; i < pylons_.size(); ++i) {
            if (active_pylons_.count(i)) continue;
            const double d = std::hypot(pylons_[i].x - player_pos.x, pylons_[i].y - player_pos.y);
            if (d <= cfg_.stream_radius && d < best_dist) {
                best_dist = d;
                best_idx = i;
            }
        }
        if (best_idx != SIZE_MAX) {
            const auto& py = pylons_[best_idx];
            const double L = std::max(1.0, bridge_total_length(cfg_.spec));
            const double ux = (cfg_.spec.end_x - cfg_.spec.start_x) / L;
            const double uy = (cfg_.spec.end_y - cfg_.spec.start_y) / L;
            // Center pier directly beneath deck centerline
            const float px = static_cast<float>(py.x - ux * cfg_.pylon_local_x_center);
            const float py_y = static_cast<float>(py.y - uy * cfg_.pylon_local_x_center);
            const float yaw_rad = static_cast<float>(py.yaw_rad + kPi * 0.5);

            std::vector<EntityHandle> column;
            const float top_origin_z = static_cast<float>(py.z - cfg_.deck_underside_drop - cfg_.pylon_local_z_top);
            constexpr float kTierStep = 30.0f; // 34.4m tall pier -> 4.4m solid overlap per tier
            for (float z = top_origin_z; z > -40.0f; z -= kTierStep) {
                const Vec3f p{px, py_y, z};
                EntityHandle vis = native_create_object_no_offset(cfg_.pylon_visual_hash64, p);
                if (vis.valid()) {
                    native_set_entity_rotation_rad(vis, {0.0f, 0.0f, yaw_rad});
                    native_freeze_entity_position(vis, true);
                    native_set_entity_collision(vis, false, false);
                    native_set_entity_lod_dist(vis, cfg_.lod_distance);
                    column.push_back(vis);
                }
                if (pylon_col_ready) {
                    EntityHandle col = native_create_object_no_offset(cfg_.pylon_collision_hash64, p);
                    if (col.valid()) {
                        native_set_entity_rotation_rad(col, {0.0f, 0.0f, yaw_rad});
                        native_freeze_entity_position(col, true);
                        native_set_entity_collision(col, true, true);
                        native_set_entity_visible(col, false);
                        native_set_entity_lod_dist(col, cfg_.lod_distance);
                        column.push_back(col);
                    }
                }
            }
            if (!column.empty()) {
                active_pylons_[best_idx] = std::move(column);
                if (log_ && (active_pylons_.size() == 1 || active_pylons_.size() % 3 == 0)) {
                    log_("bridge: spawned grounded HD pier #%zu (%zu objs) at (%.1f, %.1f, deckZ=%.1f)",
                         best_idx, active_pylons_[best_idx].size(), py.x, py.y, py.z);
                }
            }
        }
    }
}

void BridgeStreamer::warp_player_to_distance(double s) {
    const EntityHandle ped = native_player_ped_id();
    if (!ped.valid()) return;
    const EntityHandle veh = native_get_vehicle_ped_is_using(ped);
    const EntityHandle target = veh.valid() ? veh : ped;
    const BridgeSample sample = sample_bridge(cfg_.spec, s);

    native_freeze_entity_position(target, true);
    native_set_entity_coords(target, {static_cast<float>(sample.x), static_cast<float>(sample.y),
                                      static_cast<float>(sample.z + 1.8)});

    const Vec3f target_pos{static_cast<float>(sample.x), static_cast<float>(sample.y), static_cast<float>(sample.z)};
    for (int k = 0; k < 6; ++k) {
        update_window(target_pos);
    }
    loader_vicehook_wait(300);
    native_freeze_entity_position(target, false);

    if (log_) {
        log_("bridge: warped to s=%.0f m (%.1f, %.1f, %.1f) with pre-spawned HD road deck",
             sample.s, sample.x, sample.y, sample.z);
    }
}

void BridgeStreamer::warp_player_to_xyz(Vec3f pos) {
    const EntityHandle ped = native_player_ped_id();
    if (!ped.valid()) return;
    const EntityHandle veh = native_get_vehicle_ped_is_using(ped);
    const EntityHandle target = veh.valid() ? veh : ped;
    native_set_entity_coords(target, pos);
    if (log_) log_("bridge: warped to xyz=(%.1f, %.1f, %.1f)", pos.x, pos.y, pos.z);
}

void BridgeStreamer::despawn_all() {
    for (auto& kv : active_decks_) {
        native_delete_object(kv.second.visual);
        native_delete_object(kv.second.collision);
    }
    for (auto& kv : active_pylons_) {
        for (auto& h : kv.second) native_delete_object(h);
    }
    active_decks_.clear();
    active_pylons_.clear();
    if (model_requested_) {
        if (cfg_.deck_visual_hash64)     native_set_model_no_longer_needed(cfg_.deck_visual_hash64);
        if (cfg_.deck_collision_hash64)  native_set_model_no_longer_needed(cfg_.deck_collision_hash64);
        if (cfg_.pylon_visual_hash64)    native_set_model_no_longer_needed(cfg_.pylon_visual_hash64);
        if (cfg_.pylon_collision_hash64) native_set_model_no_longer_needed(cfg_.pylon_collision_hash64);
        model_requested_ = false;
    }
}

void BridgeStreamer::shutdown() {
    despawn_all();
}

} // namespace obridge
