#pragma once

#include "bridge_math.hpp"
#include "boundary_patch.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace obridge {

struct PropertyDef {
    std::string id;
    std::string name;
    std::string region; // "Leonida" or "Island2"
    int price = 0;
    bool owned = false;
    Vec3f anchor{};
    float radius = 35.0f;
    int32_t blip_handle = 0;
};

std::string serialize_properties_json(const std::vector<PropertyDef>& props);
bool parse_properties_json(const std::string& json, std::vector<PropertyDef>& out);

class PropertySystem {
public:
    void init(LogFn log, const std::wstring& save_path);
    void shutdown();

    bool load();
    bool save() const;

    void tick(const Vec3f& player_pos);

    // Programmatic & interactive actions
    int find_nearest_in_range(const Vec3f& pos) const;
    bool buy_property(int idx);
    bool buy_nearest(const Vec3f& pos);
    const std::vector<PropertyDef>& properties() const { return props_; }

private:
    void seed_defaults();
    void ensure_blips();

    LogFn log_ = nullptr;
    std::wstring save_path_;
    std::vector<PropertyDef> props_;
    bool blips_created_ = false;
    bool prev_buy_key_ = false;
    int last_nearby_idx_ = -1;
};

} // namespace obridge
