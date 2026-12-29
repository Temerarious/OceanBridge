#include "property_system.hpp"

#include "loader_bridge.hpp"

#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace obridge {

namespace {
constexpr uint32_t kBlipStyleObjective = 0x1857A152u;
constexpr uint32_t kPadExtraY          = 0xD596CFB0u;

std::string esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

bool get_str(const std::string& blk, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\"";
    auto p = blk.find(pat);
    if (p == std::string::npos) return false;
    p = blk.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = blk.find('"', p + 1);
    if (p == std::string::npos) return false;
    auto e = blk.find('"', p + 1);
    if (e == std::string::npos) return false;
    out = blk.substr(p + 1, e - p - 1);
    return true;
}

bool get_num(const std::string& blk, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\"";
    auto p = blk.find(pat);
    if (p == std::string::npos) return false;
    p = blk.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < blk.size() && (blk[p] == ' ' || blk[p] == '\t')) ++p;
    char* end = nullptr;
    const double v = std::strtod(blk.c_str() + p, &end);
    if (end == blk.c_str() + p) return false;
    out = v;
    return true;
}

bool get_bool(const std::string& blk, const char* key, bool& out) {
    const std::string pat = std::string("\"") + key + "\"";
    auto p = blk.find(pat);
    if (p == std::string::npos) return false;
    p = blk.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < blk.size() && (blk[p] == ' ' || blk[p] == '\t')) ++p;
    if (blk.compare(p, 4, "true") == 0) { out = true; return true; }
    if (blk.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}
} // namespace

std::string serialize_properties_json(const std::vector<PropertyDef>& props) {
    std::ostringstream os;
    os << "{\n  \"format\": \"gta6-properties-v1\",\n  \"properties\": [\n";
    for (size_t i = 0; i < props.size(); ++i) {
        const auto& p = props[i];
        os << "    {\n"
           << "      \"id\": \"" << esc(p.id) << "\",\n"
           << "      \"name\": \"" << esc(p.name) << "\",\n"
           << "      \"region\": \"" << esc(p.region) << "\",\n"
           << "      \"price\": " << p.price << ",\n"
           << "      \"owned\": " << (p.owned ? "true" : "false") << ",\n"
           << "      \"x\": " << p.anchor.x << ", \"y\": " << p.anchor.y << ", \"z\": " << p.anchor.z << ",\n"
           << "      \"radius\": " << p.radius << "\n"
           << "    }" << (i + 1 < props.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
}

bool parse_properties_json(const std::string& json, std::vector<PropertyDef>& out) {
    out.clear();
    if (json.find("gta6-properties-v1") == std::string::npos) return false;
    auto arr_s = json.find('[');
    auto arr_e = json.rfind(']');
    if (arr_s == std::string::npos || arr_e == std::string::npos || arr_e <= arr_s) return false;

    size_t cur = arr_s + 1;
    while (cur < arr_e) {
        auto os = json.find('{', cur);
        if (os == std::string::npos || os >= arr_e) break;
        auto oe = json.find('}', os);
        if (oe == std::string::npos || oe >= arr_e) break;
        const std::string blk = json.substr(os, oe - os + 1);
        PropertyDef p{};
        double price = 0, x = 0, y = 0, z = 0, rad = 35.0;
        get_str(blk, "id", p.id);
        get_str(blk, "name", p.name);
        get_str(blk, "region", p.region);
        get_num(blk, "price", price);
        get_bool(blk, "owned", p.owned);
        get_num(blk, "x", x);
        get_num(blk, "y", y);
        get_num(blk, "z", z);
        get_num(blk, "radius", rad);
        p.price = static_cast<int>(price);
        p.anchor = {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
        p.radius = static_cast<float>(rad);
        if (!p.id.empty()) out.push_back(std::move(p));
        cur = oe + 1;
    }
    return !out.empty();
}

void PropertySystem::seed_defaults() {
    props_.clear();
    props_.push_back({"leo_south_pier", "Vice Beach South Pierhouse", "Leonida", 125000, false,
                      {401.5f, -2042.7f, 4.33f}, 45.0f, 0});
    props_.push_back({"sa_del_perro_terminal", "Del Perro West Arrival Terminal & Marina", "SanAndreas", 250000, false,
                      {-12325.0f, 8110.0f, 6.5f}, 60.0f, 0});
    props_.push_back({"sa_vespucci_safehouse", "Vespucci West Oceanview Safehouse Pad", "SanAndreas", 180000, false,
                      {-12250.0f, 8135.0f, 6.5f}, 50.0f, 0});
}

void PropertySystem::init(LogFn log, const std::wstring& save_path) {
    log_ = log;
    save_path_ = save_path;
    blips_created_ = false;
    last_nearby_idx_ = -1;
    if (!load()) {
        seed_defaults();
        save();
    }
    if (log_) {
        int owned_cnt = 0;
        for (const auto& p : props_) if (p.owned) ++owned_cnt;
        log_("properties: initialized %zu properties across Leonida & Island2 (%d owned)", props_.size(), owned_cnt);
    }
}

void PropertySystem::shutdown() {
    for (auto& p : props_) {
        if (p.blip_handle != 0) native_remove_blip(p.blip_handle);
    }
    blips_created_ = false;
}

bool PropertySystem::load() {
    std::ifstream in(save_path_);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_properties_json(ss.str(), props_);
}

bool PropertySystem::save() const {
    std::ofstream out(save_path_, std::ios::trunc);
    if (!out) return false;
    out << serialize_properties_json(props_);
    out.flush();
    return true;
}

void PropertySystem::ensure_blips() {
    if (blips_created_) return;
    blips_created_ = true;
    for (auto& p : props_) {
        p.blip_handle = native_blip_add_for_coords(kBlipStyleObjective, p.anchor);
    }
    if (log_) log_("properties: registered %zu map blips", props_.size());
}

int PropertySystem::find_nearest_in_range(const Vec3f& pos) const {
    int best = -1;
    double best_d = 1e9;
    for (size_t i = 0; i < props_.size(); ++i) {
        const double d = std::hypot(props_[i].anchor.x - pos.x, props_[i].anchor.y - pos.y);
        if (d <= props_[i].radius && d < best_d) {
            best_d = d;
            best = static_cast<int>(i);
        }
    }
    return best;
}

bool PropertySystem::buy_property(int idx) {
    if (idx < 0 || idx >= static_cast<int>(props_.size())) return false;
    auto& p = props_[idx];
    if (p.owned) {
        if (log_) log_("properties: '%s' (%s) is already owned", p.name.c_str(), p.region.c_str());
        return true;
    }
    p.owned = true;
    save();
    if (log_) {
        log_("properties: PURCHASED '%s' [%s] for $%d — press Numpad 0 / LB+RB to customize!",
             p.name.c_str(), p.region.c_str(), p.price);
    }
    loader_toast("Property Purchased", p.name.c_str());
    return true;
}

bool PropertySystem::buy_nearest(const Vec3f& pos) {
    const int idx = find_nearest_in_range(pos);
    if (idx < 0) {
        if (log_) log_("properties: no property within interaction range at (%.1f, %.1f)", pos.x, pos.y);
        return false;
    }
    return buy_property(idx);
}

void PropertySystem::tick(const Vec3f& player_pos) {
    if (player_pos.x == 0.0f && player_pos.y == 0.0f) return;
    ensure_blips();

    const int nearby = find_nearest_in_range(player_pos);
    if (nearby != last_nearby_idx_) {
        last_nearby_idx_ = nearby;
        if (nearby >= 0 && log_) {
            const auto& p = props_[nearby];
            log_("properties: entered '%s' [%s] (%s, $%d)",
                 p.name.c_str(), p.region.c_str(), p.owned ? "OWNED - Numpad 0 to customize" : "FOR SALE - Press E to buy",
                 p.price);
        }
    }

    if (nearby >= 0 && !props_[nearby].owned) {
        const bool down = (GetAsyncKeyState('E') & 0x8000) != 0 || native_is_control_just_pressed(kPadExtraY);
        const bool fired = down && !prev_buy_key_;
        prev_buy_key_ = down;
        if (fired) buy_property(nearby);
    } else {
        prev_buy_key_ = false;
    }
}

} // namespace obridge
