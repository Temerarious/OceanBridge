#include "loader_bridge.hpp"

#include <initializer_list>
#include <vise_game.hpp>

#include <atomic>
#include <cstring>

namespace obridge {
namespace {

// Verified GTA VI 1.0.2.1 native IDs (from VISE vise_natives.hpp & natives-verified-1.0.2.1.md)
constexpr uint64_t kPlayerPedId              = 0x6471F11FF69D8A77ULL;
constexpr uint64_t kGetVehiclePedIsUsing     = 0xE5D157829F6B52FEULL;
constexpr uint64_t kGetEntityCoords          = 0x6C660BB25792A0F9ULL;
constexpr uint64_t kGetEntityRotation        = 0x3CD34B701F635079ULL;
constexpr uint64_t kSetEntityCoords          = 0xF9F5FD94F97BC258ULL;
constexpr uint64_t kSetEntityRotation        = 0x0121BBE16337CEB2ULL;
constexpr uint64_t kFreezeEntityPosition     = 0x294E68AB82610485ULL;
constexpr uint64_t kSetEntityCollision       = 0xF6BAC47309907DF6ULL;
constexpr uint64_t kSetEntityVisible         = 0x37B27ED0E86B4B03ULL;
constexpr uint64_t kSetEntityAlpha           = 0xE2618458F20896D4ULL;
constexpr uint64_t kResetEntityAlpha         = 0xB88626548BB4610BULL;
constexpr uint64_t kSetEntityInvincible      = 0x3BD903475A3C78C9ULL;
constexpr uint64_t kSetPlayerInvincible      = 0x7FB384F8DD8F14DFULL;
constexpr uint64_t kSetEntityHealth          = 0x742054EA53D89812ULL;
constexpr uint64_t kGetEntityHealth          = 0x158C3F087DC97878ULL;
constexpr uint64_t kIsEntityDead             = 0x18AFB44582A4E077ULL;
constexpr uint64_t kIsPlayerDead             = 0x98670C68D163C034ULL;
constexpr uint64_t kDoesEntityExist          = 0xD1F0E9882BD42914ULL;
constexpr uint64_t kGetClosestVehicleNode    = 0x34DBCCABDC3002B3ULL;
constexpr uint64_t kGetGroundZAndNormal      = 0x9CE61954D5D63565ULL;
constexpr uint64_t kSetEntityLodDist         = 0x58378840A04BF80FULL;
constexpr uint64_t kGetGameplayCamCoord      = 0xF467A691A6ACDFDFULL;
constexpr uint64_t kGetGameplayCamRot        = 0xA7D6A859FDAD2D4AULL;
constexpr uint64_t kIsControlPressed         = 0x6A8DA5B50C5DE432ULL;
constexpr uint64_t kIsControlJustPressed     = 0xE224B6D0A7FBE8EFULL;
constexpr uint64_t kSetCalmedWaveHeightScaler = 0x72311B09CC69CACFULL;
constexpr uint64_t kOverrideOceanBeaufort     = 0x077EC09603F21411ULL;
constexpr uint64_t kDisableControlAction     = 0xF863094301664992ULL;
constexpr uint64_t kSetupScriptThreadPaused  = 0x16D61BD21189FA24ULL;
constexpr uint64_t kRequestModel             = 0x9DB903CF05D701C5ULL;
constexpr uint64_t kHasModelLoaded           = 0x622A2E49ED7C4747ULL;
constexpr uint64_t kSetModelNoLongerNeeded   = 0xD742B065B5269106ULL;
constexpr uint64_t kCreateObjectNoOffset     = 0xB5D931480F975EE7ULL;
constexpr uint64_t kViseCreateObject         = 0x5649534543524F31ULL;  // VISE::_CREATE_OBJECT
constexpr uint64_t kGetClosestObjectOfType   = 0xB6C9BC961EBC05DDULL;
constexpr uint64_t kSetEntityCoordsNoOffset  = 0x53E25C7ADC65CCAEULL;
constexpr uint64_t kDeleteObject             = 0x78DD3D9C6CE6EBD9ULL;
constexpr uint64_t kSetVehicleEngineHealth   = 0x74B9AB107423A466ULL;
constexpr uint64_t kSetVehicleEngineOn       = 0x3465D18749B305EBULL;
constexpr uint64_t kSetPedDensityMult        = 0x20E10293D13ADD21ULL;
constexpr uint64_t kSetScenarioPedDensity    = 0x5E3FC76785AA9EBCULL;
constexpr uint64_t kSetVehicleDensityMult    = 0x03D84ECC9F9C8B14ULL;
constexpr uint64_t kSetParkedVehDensityMult  = 0xC729E2B501205689ULL;
constexpr uint64_t kClearAmbientVehPop       = 0xDDC1721536129101ULL;
constexpr uint64_t kClearAllPedPop           = 0x61911F28A157AEF7ULL;
constexpr uint64_t kBlipAddForCoords         = 0x09692FFDAAB262ACULL;
constexpr uint64_t kRemoveBlip               = 0xB8555AB50D3C3625ULL;

struct VhVec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};
static_assert(sizeof(VhVec3) == 16);
static_assert(sizeof(EntityHandle) == 16);

typedef void (*VhKeyboardHandler)(DWORD key, WORD repeats, BYTE scanCode, BOOL isExtended,
                                  BOOL isWithAlt, BOOL wasDownBefore, BOOL isUpNow);

struct ViceHookApi {
    void (*scriptRegister)(HMODULE, void (*)()) = nullptr;
    void (*scriptUnregister)(HMODULE) = nullptr;
    void (*scriptWait)(DWORD) = nullptr;
    void (*nativeInit)(uint64_t) = nullptr;
    void (*nativePush64)(uint64_t) = nullptr;
    uint64_t* (*nativeCall)() = nullptr;
    BOOL (*spawnObject)(uint64_t modelKey, VhVec3 pos, EntityHandle* out) = nullptr;
    void (*keyboardHandlerRegister)(VhKeyboardHandler) = nullptr;
    void (*keyboardHandlerUnregister)(VhKeyboardHandler) = nullptr;
    void (*logLine)(const char*) = nullptr;
    void (*unloadHandlerRegister)(HMODULE, void (*)()) = nullptr;
};

KeyCallback g_key_cb = nullptr;

void vh_key_thunk(DWORD key, WORD, BYTE, BOOL, BOOL, BOOL wasDownBefore, BOOL isUpNow) {
    if (g_key_cb && !isUpNow && !wasDownBefore) {
        g_key_cb(key, isUpNow);
    }
}

std::atomic<int> g_kind{static_cast<int>(LoaderKind::None)};
const vise_host_api_v1* g_vise = nullptr;
ViceHookApi g_vh{};

uint64_t pack_f32_pair(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return static_cast<uint64_t>(ua) | (static_cast<uint64_t>(ub) << 32);
}

uint64_t f32_cell(float a) {
    uint32_t ua = 0;
    std::memcpy(&ua, &a, 4);
    return static_cast<uint64_t>(ua);
}

Vec3f unpack_vec3(const uint64_t* cells) {
    Vec3f v{};
    if (!cells) return v;
    const uint32_t ux = static_cast<uint32_t>(cells[0] & 0xFFFFFFFFULL);
    const uint32_t uy = static_cast<uint32_t>(cells[0] >> 32);
    const uint32_t uz = static_cast<uint32_t>(cells[1] & 0xFFFFFFFFULL);
    std::memcpy(&v.x, &ux, 4);
    std::memcpy(&v.y, &uy, 4);
    std::memcpy(&v.z, &uz, 4);
    return v;
}

void vh_push_vec3(Vec3f v) {
    g_vh.nativePush64(pack_f32_pair(v.x, v.y));
    g_vh.nativePush64(pack_f32_pair(v.z, 0.0f));
}

bool resolve_vicehook(ViceHookApi& out) {
    HMODULE mod = GetModuleHandleW(L"ViceHook.dll");
    if (!mod) return false;
    auto load = [mod](const char* name) { return GetProcAddress(mod, name); };
    out.scriptRegister        = reinterpret_cast<decltype(out.scriptRegister)>(load("scriptRegister"));
    out.scriptUnregister      = reinterpret_cast<decltype(out.scriptUnregister)>(load("scriptUnregister"));
    out.scriptWait            = reinterpret_cast<decltype(out.scriptWait)>(load("scriptWait"));
    out.nativeInit            = reinterpret_cast<decltype(out.nativeInit)>(load("nativeInit"));
    out.nativePush64          = reinterpret_cast<decltype(out.nativePush64)>(load("nativePush64"));
    out.nativeCall            = reinterpret_cast<decltype(out.nativeCall)>(load("nativeCall"));
    out.spawnObject           = reinterpret_cast<decltype(out.spawnObject)>(load("spawnObject"));
    out.keyboardHandlerRegister   = reinterpret_cast<decltype(out.keyboardHandlerRegister)>(load("keyboardHandlerRegister"));
    out.keyboardHandlerUnregister = reinterpret_cast<decltype(out.keyboardHandlerUnregister)>(load("keyboardHandlerUnregister"));
    out.logLine               = reinterpret_cast<decltype(out.logLine)>(load("logLine"));
    out.unloadHandlerRegister = reinterpret_cast<decltype(out.unloadHandlerRegister)>(load("unloadHandlerRegister"));
    return out.scriptRegister && out.scriptUnregister && out.scriptWait &&
           out.nativeInit && out.nativePush64 && out.nativeCall;
}

} // namespace

bool loader_attach_vise(const vise_host_api_v1* host) {
    if (!host) return false;
    g_vise = host;
    g_kind.store(static_cast<int>(LoaderKind::Vise), std::memory_order_release);
    return true;
}

bool loader_attach_vicehook(HMODULE self, void (*fiber_main)(), void (*unload_cb)(), KeyCallback key_cb) {
    if (loader_kind() == LoaderKind::Vise) return false;
    ViceHookApi api{};
    if (!resolve_vicehook(api)) return false;
    g_vh = api;
    g_key_cb = key_cb;
    g_kind.store(static_cast<int>(LoaderKind::ViceHook), std::memory_order_release);
    if (g_vh.unloadHandlerRegister && unload_cb) g_vh.unloadHandlerRegister(self, unload_cb);
    if (g_vh.keyboardHandlerRegister && key_cb) g_vh.keyboardHandlerRegister(&vh_key_thunk);
    g_vh.scriptRegister(self, fiber_main);
    return true;
}

void loader_detach_vicehook(HMODULE self) {
    if (loader_kind() == LoaderKind::ViceHook) {
        if (g_vh.keyboardHandlerUnregister && g_key_cb) g_vh.keyboardHandlerUnregister(&vh_key_thunk);
        if (g_vh.scriptUnregister) g_vh.scriptUnregister(self);
    }
    g_key_cb = nullptr;
    g_vh = {};
    g_kind.store(static_cast<int>(LoaderKind::None), std::memory_order_release);
}

void loader_detach_vise() {
    g_vise = nullptr;
    g_kind.store(static_cast<int>(LoaderKind::None), std::memory_order_release);
}

LoaderKind loader_kind() { return static_cast<LoaderKind>(g_kind.load(std::memory_order_acquire)); }

const char* loader_name() {
    switch (loader_kind()) {
        case LoaderKind::Vise:     return "VISE";
        case LoaderKind::ViceHook: return "ViceHook";
        default:                   return "Standalone";
    }
}

void loader_log(const char* msg) {
    if (!msg) return;
    if (loader_kind() == LoaderKind::Vise && g_vise && g_vise->log) {
        vise_str_view_t view{msg, std::strlen(msg)};
        g_vise->log(g_vise->ctx, VISE_LOG_INFO, view);
    } else if (loader_kind() == LoaderKind::ViceHook && g_vh.logLine) {
        g_vh.logLine(msg);
    }
}

void loader_toast(const char* title, const char* body, float /*seconds*/) {
    // Log always so both VISE and ViceHook sessions record HUD state transitions cleanly
    if (title && body) {
        char buf[384];
        std::snprintf(buf, sizeof(buf), "[HUD] %s: %s", title, body);
        loader_log(buf);
    }
}

void loader_vicehook_wait(DWORD ms) {
    if (loader_kind() == LoaderKind::ViceHook && g_vh.scriptWait) g_vh.scriptWait(ms);
}

EntityHandle native_player_ped_id() {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        if (h.invoke_native(kPlayerPedId, call) == VISE_OK) {
            const auto nh = call.return_handle(0);
            return {nh.lo, nh.hi};
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kPlayerPedId);
        uint64_t* r = g_vh.nativeCall();
        if (r) return {r[0], r[1]};
    }
    return {};
}

EntityHandle native_get_vehicle_ped_is_using(EntityHandle ped) {
    if (!ped.valid()) return {};
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({ped.lo, ped.hi});
        if (h.invoke_native(kGetVehiclePedIsUsing, call) == VISE_OK) {
            const auto nh = call.return_handle(0);
            return {nh.lo, nh.hi};
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetVehiclePedIsUsing);
        g_vh.nativePush64(ped.lo);
        g_vh.nativePush64(ped.hi);
        uint64_t* r = g_vh.nativeCall();
        if (r) return {r[0], r[1]};
    }
    return {};
}

Vec3f native_get_entity_coords(EntityHandle entity) {
    if (!entity.valid()) return {};
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_bool(true);
        if (h.invoke_native(kGetEntityCoords, call) == VISE_OK) {
            return unpack_vec3(call.ctx.returns);
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetEntityCoords);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(1);
        return unpack_vec3(g_vh.nativeCall());
    }
    return {};
}

Vec3f native_get_entity_rotation_deg(EntityHandle entity) {
    if (!entity.valid()) return {};
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_i32(2);
        if (h.invoke_native(kGetEntityRotation, call) == VISE_OK) {
            return unpack_vec3(call.ctx.returns);
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetEntityRotation);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(2);
        return unpack_vec3(g_vh.nativeCall());
    }
    return {};
}

void native_set_entity_coords(EntityHandle entity, Vec3f pos) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_vec3({pos.x, pos.y, pos.z});
        call.push_bool(false);
        call.push_bool(false);
        call.push_bool(false);
        call.push_f32(0.0f);
        (void)h.invoke_native(kSetEntityCoords, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityCoords);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        vh_push_vec3(pos);
        g_vh.nativePush64(0);
        g_vh.nativePush64(0);
        g_vh.nativePush64(0);
        g_vh.nativePush64(0);
        (void)g_vh.nativeCall();
    }
}

void native_set_entity_rotation_deg(EntityHandle entity, Vec3f rot_deg) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_vec3({rot_deg.x, rot_deg.y, rot_deg.z});
        call.push_i32(2);
        call.push_bool(true);
        (void)h.invoke_native(kSetEntityRotation, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityRotation);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        vh_push_vec3(rot_deg);
        g_vh.nativePush64(2);
        g_vh.nativePush64(1);
        (void)g_vh.nativeCall();
    }
}

void native_freeze_entity_position(EntityHandle entity, bool frozen) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_bool(frozen);
        (void)h.invoke_native(kFreezeEntityPosition, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kFreezeEntityPosition);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(frozen ? 1ULL : 0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_set_entity_collision(EntityHandle entity, bool enabled, bool keep_physics) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_bool(enabled);
        call.push_bool(keep_physics);
        call.push_bool(false);
        (void)h.invoke_native(kSetEntityCollision, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityCollision);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(enabled ? 1ULL : 0ULL);
        g_vh.nativePush64(keep_physics ? 1ULL : 0ULL);
        g_vh.nativePush64(0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_set_entity_visible(EntityHandle entity, bool visible) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_bool(visible);
        (void)h.invoke_native(kSetEntityVisible, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityVisible);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(visible ? 1ULL : 0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_set_entity_alpha(EntityHandle entity, int alpha, bool skin) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_i32(alpha);
        call.push_bool(skin);
        (void)h.invoke_native(kSetEntityAlpha, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityAlpha);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(static_cast<uint64_t>(alpha));
        g_vh.nativePush64(skin ? 1ULL : 0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_reset_entity_alpha(EntityHandle entity) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        (void)h.invoke_native(kResetEntityAlpha, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kResetEntityAlpha);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        (void)g_vh.nativeCall();
    }
}

void native_set_entity_invincible(EntityHandle entity, bool invincible) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_bool(invincible);
        (void)h.invoke_native(kSetEntityInvincible, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityInvincible);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(invincible ? 1ULL : 0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_set_player_invincible(int player_idx, bool invincible) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_i32(player_idx);
        call.push_bool(invincible);
        (void)h.invoke_native(kSetPlayerInvincible, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetPlayerInvincible);
        g_vh.nativePush64(static_cast<uint64_t>(player_idx));
        g_vh.nativePush64(invincible ? 1ULL : 0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_set_entity_health(EntityHandle entity, int health) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_i32(health);
        call.push_handle({0, 0});
        call.push_bool(false);
        call.push_bool(false);
        (void)h.invoke_native(kSetEntityHealth, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityHealth);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(static_cast<uint64_t>(health));
        g_vh.nativePush64(0);
        g_vh.nativePush64(0);
        g_vh.nativePush64(0);
        g_vh.nativePush64(0);
        (void)g_vh.nativeCall();
    }
}

int native_get_entity_health(EntityHandle entity) {
    if (!entity.valid()) return 0;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        if (h.invoke_native(kGetEntityHealth, call) == VISE_OK) {
            return static_cast<int>(call.ctx.returns[0] & 0xFFFFFFFFULL);
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetEntityHealth);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        uint64_t* r = g_vh.nativeCall();
        if (r) return static_cast<int>(r[0] & 0xFFFFFFFFULL);
    }
    return 0;
}

bool native_is_entity_dead(EntityHandle entity) {
    if (!entity.valid()) return false;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_bool(false);
        if (h.invoke_native(kIsEntityDead, call) == VISE_OK) {
            return (call.ctx.returns[0] & 0xFF) != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kIsEntityDead);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(0);
        uint64_t* r = g_vh.nativeCall();
        return r && (r[0] & 0xFF) != 0;
    }
    return false;
}

bool native_is_player_dead(int player_idx) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_i32(player_idx);
        if (h.invoke_native(kIsPlayerDead, call) == VISE_OK) {
            return (call.ctx.returns[0] & 0xFF) != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kIsPlayerDead);
        g_vh.nativePush64(static_cast<uint64_t>(player_idx));
        uint64_t* r = g_vh.nativeCall();
        return r && (r[0] & 0xFF) != 0;
    }
    return false;
}

bool native_does_entity_exist(EntityHandle entity) {
    if (!entity.valid()) return false;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        if (h.invoke_native(kDoesEntityExist, call) == VISE_OK) {
            return (call.ctx.returns[0] & 0xFF) != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kDoesEntityExist);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        uint64_t* r = g_vh.nativeCall();
        return r && (r[0] & 0xFF) != 0;
    }
    return false;
}

bool native_get_closest_vehicle_node(Vec3f query, Vec3f& out_pos, float& out_heading_rad) {
    alignas(16) float pos_buf[4] = {};
    float hdg = 0.0f;
    bool ok = false;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_vec3({query.x, query.y, query.z});
        call.push_u64(reinterpret_cast<uintptr_t>(pos_buf));
        call.push_u64(reinterpret_cast<uintptr_t>(&hdg));
        call.push_i32(1);
        if (h.invoke_native(kGetClosestVehicleNode, call) == VISE_OK) {
            ok = call.ctx.returns[0] != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetClosestVehicleNode);
        vh_push_vec3(query);
        g_vh.nativePush64(reinterpret_cast<uintptr_t>(pos_buf));
        g_vh.nativePush64(reinterpret_cast<uintptr_t>(&hdg));
        g_vh.nativePush64(1);
        uint64_t* r = g_vh.nativeCall();
        ok = r && r[0] != 0;
    }
    if (ok) {
        out_pos = {pos_buf[0], pos_buf[1], pos_buf[2]};
        out_heading_rad = hdg;
    }
    return ok;
}

bool native_get_ground_z(Vec3f query, float& out_z) {
    float gz = 0.0f;
    alignas(16) float norm[4] = {};
    bool ok = false;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_vec3({query.x, query.y, query.z});
        call.push_u64(reinterpret_cast<uintptr_t>(&gz));
        call.push_u64(reinterpret_cast<uintptr_t>(norm));
        if (h.invoke_native(kGetGroundZAndNormal, call) == VISE_OK) {
            ok = (call.ctx.returns[0] & 0xFF) != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetGroundZAndNormal);
        vh_push_vec3(query);
        g_vh.nativePush64(reinterpret_cast<uintptr_t>(&gz));
        g_vh.nativePush64(reinterpret_cast<uintptr_t>(norm));
        uint64_t* r = g_vh.nativeCall();
        ok = r && (r[0] & 0xFF) != 0;
    }
    if (ok) out_z = gz;
    return ok;
}

void native_hide_model(Vec3f pos, float radius, uint64_t model) {
    constexpr uint64_t kCreateModelHide = 0x04C3BBD9F967B74CULL;
    if (loader_kind() != LoaderKind::Vise || !g_vise) return;
    vise::Host h(g_vise);
    vise::NativeCall call;
    call.push_vec3({pos.x, pos.y, pos.z});
    call.push_f32(radius);
    call.push_u64(model);
    call.push_bool(true);
    call.push_bool(true);
    (void)h.invoke_native(kCreateModelHide, call);
}

void native_set_entity_lod_dist(EntityHandle entity, int dist) {
    if (!entity.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_handle({entity.lo, entity.hi});
        call.push_i32(dist);
        (void)h.invoke_native(kSetEntityLodDist, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetEntityLodDist);
        g_vh.nativePush64(entity.lo);
        g_vh.nativePush64(entity.hi);
        g_vh.nativePush64(static_cast<uint64_t>(dist));
        (void)g_vh.nativeCall();
    }
}

namespace {

int32_t g_fixed_cam = 0;

// The game's 32-bit name hash, for a name in lower case.
constexpr uint32_t joaat_lower(const char* s) {
    uint32_t h = 0;
    for (; *s; ++s) { h += static_cast<uint8_t>(*s); h += h << 10; h ^= h >> 6; }
    h += h << 3; h ^= h >> 11;
    return h + (h << 15);
}
static_assert(joaat_lower("a") == 0xCA2E9442u);

// Calls a native with ready made 8-byte cells, in either loader. Returns the first cell of the answer.
uint64_t call_cells(uint64_t hash, std::initializer_list<uint64_t> cells) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        for (const uint64_t c : cells) call.push_u64(c);
        return h.invoke_native(hash, call) == VISE_OK ? call.ctx.returns[0] : 0;
    }
    if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(hash);
        for (const uint64_t c : cells) g_vh.nativePush64(c);
        const uint64_t* r = g_vh.nativeCall();
        return r ? r[0] : 0;
    }
    return 0;
}

} // namespace

bool native_fixed_camera(Vec3f pos, float yaw_deg, float pitch_deg, float fov_deg) {
    constexpr uint64_t kCreateCameraWithParams = 0xD81D29F467466460ULL;
    constexpr uint64_t kSetCamParams = 0x47C2B2F55B844000ULL;
    constexpr uint64_t kRenderScriptCams = 0x1B6BD1B0CCD7EE98ULL;
    constexpr uint32_t kDefaultScriptedCamera = joaat_lower("default_scripted_camera");
    constexpr float kRad = 3.14159265f / 180.0f;
    const uint64_t at0 = pack_f32_pair(pos.x, pos.y), at1 = pack_f32_pair(pos.z, 0.0f);
    const uint64_t turn0 = pack_f32_pair(pitch_deg * kRad, 0.0f), turn1 = pack_f32_pair((yaw_deg - 90.0f) * kRad, 0.0f);
    if (!g_fixed_cam) {
        g_fixed_cam = static_cast<int32_t>(call_cells(kCreateCameraWithParams,
            {kDefaultScriptedCamera, at0, at1, turn0, turn1, f32_cell(fov_deg), 1, 2}));
        if (g_fixed_cam <= 0) { g_fixed_cam = 0; return false; }
    }
    call_cells(kSetCamParams, {static_cast<uint32_t>(g_fixed_cam), at0, at1, turn0, turn1, f32_cell(fov_deg), 0, 1, 1, 2, 1, 0});
    call_cells(kRenderScriptCams, {1, 0, 0, 1, 0, 0});
    return true;
}

void native_fixed_camera_off() {
    constexpr uint64_t kDestroyCam = 0x2802AEBAB1981F49ULL;
    constexpr uint64_t kRenderScriptCams = 0x1B6BD1B0CCD7EE98ULL;
    call_cells(kRenderScriptCams, {0, 0, 0, 1, 0, 0});
    if (g_fixed_cam) call_cells(kDestroyCam, {static_cast<uint32_t>(g_fixed_cam), 0});
    g_fixed_cam = 0;
}

void native_set_clock(int hour, int minute) {
    constexpr uint64_t kSetClockTime = 0x04D21127C5AD3A60ULL;
    constexpr uint64_t kPauseClock = 0x6D40C881B2E5A6F3ULL;
    call_cells(kSetClockTime, {static_cast<uint32_t>(hour), static_cast<uint32_t>(minute), 0, 1});
    call_cells(kPauseClock, {1});
}

Vec3f native_get_gameplay_cam_coord() {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        if (h.invoke_native(kGetGameplayCamCoord, call) == VISE_OK) {
            return unpack_vec3(call.ctx.returns);
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetGameplayCamCoord);
        return unpack_vec3(g_vh.nativeCall());
    }
    return {};
}

Vec3f native_get_gameplay_cam_rot_deg() {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_i32(2);
        if (h.invoke_native(kGetGameplayCamRot, call) == VISE_OK) {
            return unpack_vec3(call.ctx.returns);
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kGetGameplayCamRot);
        g_vh.nativePush64(2);
        return unpack_vec3(g_vh.nativeCall());
    }
    return {};
}

bool native_is_control_pressed(uint32_t action_hash) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_i32(0);
        call.push_u32(action_hash);
        if (h.invoke_native(kIsControlPressed, call) == VISE_OK) {
            return (call.ctx.returns[0] & 0xFF) != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kIsControlPressed);
        g_vh.nativePush64(0);
        g_vh.nativePush64(action_hash);
        uint64_t* r = g_vh.nativeCall();
        return r && (r[0] & 0xFF) != 0;
    }
    return false;
}

bool native_is_control_just_pressed(uint32_t action_hash) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_i32(0);
        call.push_u32(action_hash);
        if (h.invoke_native(kIsControlJustPressed, call) == VISE_OK) {
            return (call.ctx.returns[0] & 0xFF) != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kIsControlJustPressed);
        g_vh.nativePush64(0);
        g_vh.nativePush64(action_hash);
        uint64_t* r = g_vh.nativeCall();
        return r && (r[0] & 0xFF) != 0;
    }
    return false;
}

void native_disable_control_action(uint32_t action_hash) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_i32(0);
        call.push_u32(action_hash);
        call.push_bool(false);
        (void)h.invoke_native(kDisableControlAction, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kDisableControlAction);
        g_vh.nativePush64(0);
        g_vh.nativePush64(action_hash);
        g_vh.nativePush64(0);
        (void)g_vh.nativeCall();
    }
}

void native_setup_script_thread_paused(uint32_t thread_id, bool paused) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u32(thread_id);
        call.push_bool(paused);
        (void)h.invoke_native(kSetupScriptThreadPaused, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetupScriptThreadPaused);
        g_vh.nativePush64(thread_id);
        g_vh.nativePush64(paused ? 1ULL : 0ULL);
        (void)g_vh.nativeCall();
    }
}

void native_request_model(uint64_t model_hash64) {
    if (!model_hash64) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u64(model_hash64);
        (void)h.invoke_native(kRequestModel, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kRequestModel);
        g_vh.nativePush64(model_hash64);
        (void)g_vh.nativeCall();
    }
}

bool native_has_model_loaded(uint64_t model_hash64) {
    if (!model_hash64) return false;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u64(model_hash64);
        if (h.invoke_native(kHasModelLoaded, call) == VISE_OK) {
            return call.ctx.returns[0] != 0;
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kHasModelLoaded);
        g_vh.nativePush64(model_hash64);
        uint64_t* r = g_vh.nativeCall();
        return r && r[0] != 0;
    }
    return false;
}

void native_set_model_no_longer_needed(uint64_t model_hash64) {
    if (!model_hash64) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u64(model_hash64);
        (void)h.invoke_native(kSetModelNoLongerNeeded, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetModelNoLongerNeeded);
        g_vh.nativePush64(model_hash64);
        (void)g_vh.nativeCall();
    }
}

EntityHandle native_create_object_no_offset(uint64_t model_hash64, Vec3f pos) {
    if (!model_hash64) return {};
    if (loader_kind() == LoaderKind::ViceHook && g_vh.spawnObject) {
        EntityHandle out{};
        VhVec3 v{pos.x, pos.y, pos.z, 0.0f};
        if (g_vh.spawnObject(model_hash64, v, &out) && out.valid()) {
            return out;
        }
        return {};
    }
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u64(model_hash64);
        call.push_vec3({pos.x, pos.y, pos.z});
        call.push_bool(false);
        call.push_bool(false);
        call.push_u64(0);
        call.push_bool(false);
        call.push_bool(true);
        call.push_u32(0);
        call.push_u64(0);
        call.push_i32(0);
        if (h.invoke_native(kCreateObjectNoOffset, call) == VISE_OK) {
            const auto nh = call.return_handle(0);
            if (nh.hi != 0) return {nh.lo, nh.hi};
        }
    }
    return {};
}

namespace {
// One call through whichever loader is there; r: the first two cells that come back.
bool call_cells(uint64_t native, std::initializer_list<uint64_t> cells, uint64_t (&r)[2]) {
    r[0] = r[1] = 0;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        for (uint64_t c : cells) call.push_u64(c);
        if (h.invoke_native(native, call) != VISE_OK) return false;
        r[0] = call.ctx.returns[0];
        r[1] = call.ctx.returns[1];
        return true;
    }
    if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(native);
        for (uint64_t c : cells) g_vh.nativePush64(c);
        const uint64_t* out = g_vh.nativeCall();
        if (!out) return false;
        r[0] = out[0];
        r[1] = out[1];
        return true;
    }
    return false;
}
} // namespace

bool native_ask_static_object(uint64_t model_hash64, Vec3f pos) {
    uint64_t r[2];
    return model_hash64 && call_cells(kViseCreateObject, {model_hash64, pack_f32_pair(pos.x, pos.y), pack_f32_pair(pos.z, 0.0f), 0}, r) &&
           static_cast<int32_t>(static_cast<uint32_t>(r[0])) > 0;
}

uint32_t native_script_object_places() {
    constexpr uint32_t kBuild = 0x6AF783D4, kCards = 0x07BC4FD8;  // game build 1.0.2.1; its store of script objects (AtlasVI, room.inl)
    __try {
        const auto* base = reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
        if (nt->FileHeader.TimeDateStamp != kBuild) return 0;
        const auto* store = *reinterpret_cast<const uint8_t* const*>(base + kCards);
        return store ? *reinterpret_cast<const uint32_t*>(store + 12) : 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0;
    }
}

EntityHandle native_find_object(uint64_t model_hash64, Vec3f pos, float reach) {
    for (uint64_t mission : {1ull, 0ull}) {
        uint64_t r[2];
        if (call_cells(kGetClosestObjectOfType, {pack_f32_pair(pos.x, pos.y), pack_f32_pair(pos.z, 0.0f), f32_cell(reach), model_hash64, 0, mission}, r) && (r[0] | r[1]))
            return {r[0], r[1]};
    }
    return {};
}

void native_place_entity(EntityHandle entity, Vec3f pos) {
    if (!entity.valid()) return;
    uint64_t r[2];
    (void)call_cells(kSetEntityCoordsNoOffset, {entity.lo, entity.hi, pack_f32_pair(pos.x, pos.y), pack_f32_pair(pos.z, 0.0f), 0, 0, 0, 0}, r);
}

void native_delete_object(EntityHandle& obj) {
    if (!obj.valid()) return;
    alignas(16) uint64_t handle[2] = {obj.lo, obj.hi};
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u64(reinterpret_cast<uintptr_t>(handle));
        (void)h.invoke_native(kDeleteObject, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kDeleteObject);
        g_vh.nativePush64(reinterpret_cast<uintptr_t>(handle));
        (void)g_vh.nativeCall();
    }
    obj = {};
}

void native_keep_vehicle_alive(EntityHandle veh) {
    if (!veh.valid()) return;
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall c1;
        c1.push_handle({veh.lo, veh.hi});
        c1.push_f32(1.0f);
        (void)h.invoke_native(kSetVehicleEngineHealth, c1);

        vise::NativeCall c2;
        c2.push_handle({veh.lo, veh.hi});
        c2.push_bool(true);
        c2.push_bool(true);
        c2.push_bool(false);
        (void)h.invoke_native(kSetVehicleEngineOn, c2);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kSetVehicleEngineHealth);
        g_vh.nativePush64(veh.lo);
        g_vh.nativePush64(veh.hi);
        g_vh.nativePush64(f32_cell(1.0f));
        (void)g_vh.nativeCall();

        g_vh.nativeInit(kSetVehicleEngineOn);
        g_vh.nativePush64(veh.lo);
        g_vh.nativePush64(veh.hi);
        g_vh.nativePush64(1);
        g_vh.nativePush64(1);
        g_vh.nativePush64(0);
        (void)g_vh.nativeCall();
    }
}

namespace {
void invoke_f32_native(uint64_t hash, float val) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_f32(val);
        (void)h.invoke_native(hash, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(hash);
        g_vh.nativePush64(f32_cell(val));
        (void)g_vh.nativeCall();
    }
}
} // namespace

void native_set_ped_density_multiplier(float mult) {
    invoke_f32_native(kSetPedDensityMult, mult);
}

void native_set_scenario_ped_density_multiplier(float mult) {
    invoke_f32_native(kSetScenarioPedDensity, mult);
}

void native_set_vehicle_density_multiplier(float mult) {
    invoke_f32_native(kSetVehicleDensityMult, mult);
}

void native_set_parked_vehicle_density_multiplier(float mult) {
    invoke_f32_native(kSetParkedVehDensityMult, mult);
}

void native_clear_ambient_vehicle_population() {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        (void)h.invoke_native(kClearAmbientVehPop, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kClearAmbientVehPop);
        (void)g_vh.nativeCall();
    }
}

void native_clear_all_ped_population() {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_bool(true);
        call.push_bool(true);
        call.push_bool(true);
        (void)h.invoke_native(kClearAllPedPop, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kClearAllPedPop);
        g_vh.nativePush64(1);
        g_vh.nativePush64(1);
        g_vh.nativePush64(1);
        (void)g_vh.nativeCall();
    }
}

int32_t native_blip_add_for_coords(uint32_t style_hash, Vec3f pos) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u32(style_hash);
        call.push_vec3({pos.x, pos.y, pos.z});
        if (h.invoke_native(kBlipAddForCoords, call) == VISE_OK) {
            return static_cast<int32_t>(call.ctx.returns[0] & 0xFFFFFFFFULL);
        }
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kBlipAddForCoords);
        g_vh.nativePush64(style_hash);
        vh_push_vec3(pos);
        uint64_t* r = g_vh.nativeCall();
        if (r) return static_cast<int32_t>(r[0] & 0xFFFFFFFFULL);
    }
    return 0;
}

void native_remove_blip(int32_t& blip_handle) {
    if (blip_handle == 0) return;
    uint64_t cell = static_cast<uint32_t>(blip_handle);
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_u64(reinterpret_cast<uintptr_t>(&cell));
        (void)h.invoke_native(kRemoveBlip, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        g_vh.nativeInit(kRemoveBlip);
        g_vh.nativePush64(reinterpret_cast<uintptr_t>(&cell));
        (void)g_vh.nativeCall();
    }
    blip_handle = 0;
}

void native_set_calmed_wave_height_scaler(float scaler) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_f32(scaler);
        (void)h.invoke_native(kSetCalmedWaveHeightScaler, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        uint32_t bits = 0;
        std::memcpy(&bits, &scaler, sizeof(bits));
        g_vh.nativeInit(kSetCalmedWaveHeightScaler);
        g_vh.nativePush64(bits);
        (void)g_vh.nativeCall();
    }
}

void native_override_ocean_beaufort_scale(float scale) {
    if (loader_kind() == LoaderKind::Vise && g_vise) {
        vise::Host h(g_vise);
        vise::NativeCall call;
        call.push_f32(scale);
        (void)h.invoke_native(kOverrideOceanBeaufort, call);
    } else if (loader_kind() == LoaderKind::ViceHook) {
        uint32_t bits = 0;
        std::memcpy(&bits, &scale, sizeof(bits));
        g_vh.nativeInit(kOverrideOceanBeaufort);
        g_vh.nativePush64(bits);
        (void)g_vh.nativeCall();
    }
}

} // namespace obridge
