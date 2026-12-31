#pragma once

#include "bridge_math.hpp"

#include <vise.h>
#include <windows.h>

#include <cstdint>

namespace obridge {

enum class LoaderKind {
    None = 0,
    Vise,
    ViceHook,
};

struct EntityHandle {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool valid() const noexcept { return lo != 0 || hi != 0; }
    bool operator==(const EntityHandle& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const EntityHandle& o) const noexcept { return !(*this == o); }
};

using KeyCallback = void (*)(DWORD vk, BOOL is_up);

bool loader_attach_vise(const vise_host_api_v1* host);
bool loader_attach_vicehook(HMODULE self, void (*fiber_main)(), void (*unload_cb)(), KeyCallback key_cb = nullptr);
void loader_detach_vicehook(HMODULE self);
void loader_detach_vise();

LoaderKind loader_kind();
const char* loader_name();
void loader_log(const char* msg);
void loader_toast(const char* title, const char* body, float seconds = 3.0f);
void loader_vicehook_wait(DWORD ms);

// Verified GTA VI 1.0.2.1 natives (16B EntityHandle, packed 16B Vec3, degrees rotation, 64-bit MM3-64 models)
EntityHandle native_player_ped_id();
EntityHandle native_get_vehicle_ped_is_using(EntityHandle ped);
Vec3f native_get_entity_coords(EntityHandle entity);
Vec3f native_get_entity_rotation_deg(EntityHandle entity);
void native_set_entity_coords(EntityHandle entity, Vec3f pos);
void native_set_entity_rotation_deg(EntityHandle entity, Vec3f rot_deg);
// Alias preserved for backwards compatibility
inline void native_set_entity_rotation_rad(EntityHandle entity, Vec3f rot_deg) {
    native_set_entity_rotation_deg(entity, rot_deg);
}
void native_freeze_entity_position(EntityHandle entity, bool frozen);
void native_set_entity_collision(EntityHandle entity, bool enabled, bool keep_physics);
void native_set_entity_visible(EntityHandle entity, bool visible);
void native_set_entity_alpha(EntityHandle entity, int alpha, bool skin = false);
void native_reset_entity_alpha(EntityHandle entity);
void native_set_entity_invincible(EntityHandle entity, bool invincible);
void native_set_player_invincible(int player_idx, bool invincible);
void native_set_entity_health(EntityHandle entity, int health);
int native_get_entity_health(EntityHandle entity);
bool native_is_entity_dead(EntityHandle entity);
bool native_is_player_dead(int player_idx);
bool native_does_entity_exist(EntityHandle entity);
void native_set_entity_lod_dist(EntityHandle entity, int dist);
// Hides the game's own objects of one model round a point (nothing on disk changes).
void native_hide_model(Vec3f pos, float radius, uint64_t model);
bool native_get_closest_vehicle_node(Vec3f query, Vec3f& out_pos, float& out_heading_rad);
bool native_get_ground_z(Vec3f query, float& out_z);

Vec3f native_get_gameplay_cam_coord();
Vec3f native_get_gameplay_cam_rot_deg();

// A camera that stands still at one point, for checking the map. Angles in degrees: yaw 0 looks along
// +x and grows to the left, pitch below 0 looks down. False when the game made no camera.
bool native_fixed_camera(Vec3f pos, float yaw_deg, float pitch_deg, float fov_deg);
void native_fixed_camera_off();
void native_set_clock(int hour, int minute);  // and stops the clock there

bool native_is_control_pressed(uint32_t action_hash);
bool native_is_control_just_pressed(uint32_t action_hash);
void native_disable_control_action(uint32_t action_hash);

void native_setup_script_thread_paused(uint32_t thread_id, bool paused);

void native_request_model(uint64_t model_hash64);
bool native_has_model_loaded(uint64_t model_hash64);
void native_set_model_no_longer_needed(uint64_t model_hash64);

EntityHandle native_create_object_no_offset(uint64_t model_hash64, Vec3f pos);
void native_delete_object(EntityHandle& obj);
// Static scenery: asked for without waiting, found some frames later, then set down on its exact spot.
// (create_object_no_offset makes a movable object, waits up to 30 frames and misses pieces whose middle is over 8 m away.)
bool native_ask_static_object(uint64_t model_hash64, Vec3f pos);
uint32_t native_script_object_places();  // 400 in the plain game, 0 = unknown
EntityHandle native_find_object(uint64_t model_hash64, Vec3f pos, float reach);
void native_place_entity(EntityHandle entity, Vec3f pos);

void native_keep_vehicle_alive(EntityHandle veh);
void native_set_calmed_wave_height_scaler(float scaler);
void native_override_ocean_beaufort_scale(float scale);

// Dynamic population shifting natives (verified GTA VI 1.0.2.1)
void native_set_ped_density_multiplier(float mult);
void native_set_scenario_ped_density_multiplier(float mult);
void native_set_vehicle_density_multiplier(float mult);
void native_set_parked_vehicle_density_multiplier(float mult);
void native_clear_ambient_vehicle_population();
void native_clear_all_ped_population();

// Coordinate map blips (verified GTA VI 1.0.2.1)
int32_t native_blip_add_for_coords(uint32_t style_hash, Vec3f pos);
void native_remove_blip(int32_t& blip_handle);

} // namespace obridge
