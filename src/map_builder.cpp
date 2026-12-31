#include "map_builder.hpp"

#include <windows.h>

#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace obridge {

namespace {
// Verified GTA VI 1.0.2.1 PAD action hashes (from VISE ui_kit_game.luau)
constexpr uint32_t kPadUp       = 0x911CB09Eu;
constexpr uint32_t kPadDown     = 0x4403F97Fu;
constexpr uint32_t kPadLeft     = 0xAD7FCC5Bu;
constexpr uint32_t kPadRight    = 0x65F9EC5Bu;
constexpr uint32_t kPadAccept   = 0x43DBF61Fu; // A
constexpr uint32_t kPadBack     = 0x308588E6u; // B
constexpr uint32_t kPadAlt      = 0xFBD7B3E6u; // X
constexpr uint32_t kPadExtra    = 0xD596CFB0u; // Y
constexpr uint32_t kPadTabLeft  = 0xCBD5B26Eu; // LB
constexpr uint32_t kPadTabRight = 0x110AD1D2u; // RB

constexpr uint32_t kBlockControls[] = {
    0x4CF871D0u, // phone
    0xD9D0E1C0u, // jump
    0x8FFC75D6u, // sprint
    0x07CE1E61u, // attack
    0xF84FA74Fu, // aim
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

bool extract_double(const std::string& block, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\"";
    auto p = block.find(pat);
    if (p == std::string::npos) return false;
    p = block.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < block.size() && (block[p] == ' ' || block[p] == '\t' || block[p] == '"')) ++p;
    char* end = nullptr;
    const double v = std::strtod(block.c_str() + p, &end);
    if (end == block.c_str() + p) return false;
    out = v;
    return true;
}

bool extract_u64(const std::string& block, const char* key, uint64_t& out) {
    const std::string pat = std::string("\"") + key + "\"";
    auto p = block.find(pat);
    if (p == std::string::npos) return false;
    p = block.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < block.size() && (block[p] == ' ' || block[p] == '\t' || block[p] == '"')) ++p;
    char* end = nullptr;
    const uint64_t v = std::strtoull(block.c_str() + p, &end, 0);
    if (end == block.c_str() + p) return false;
    out = v;
    return true;
}

bool extract_string(const std::string& block, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\"";
    auto p = block.find(pat);
    if (p == std::string::npos) return false;
    p = block.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = block.find('"', p + 1);
    if (p == std::string::npos) return false;
    auto e = block.find('"', p + 1);
    if (e == std::string::npos) return false;
    out = block.substr(p + 1, e - p - 1);
    return true;
}
} // namespace

const std::vector<PropPreset>& MapBuilder::presets() {
    static const std::vector<PropPreset> kPresets = {
        {"bridge_02_highway_4lane", 0xEB68F3EB2E5EE87FULL, 0x1E01A4C835893B0EULL},
        {"bridge_13_concrete_pier", 0xB7864DAAF396ACE4ULL, 0xDF735BD8481F76C7ULL},
        {"bridge_17_arch_span_122m", 0xC65F91DF833CA878ULL, 0ULL},
        {"bridge_09_truss_span_44m", 0x7CC9DADB7E94CE4CULL, 0xB43D80BD7E3ACB0CULL},
        {"bridge_11_wide_deck_33m", 0x906A19797E39AB47ULL, 0x6F0CA73ABA26EE8EULL},
        {"bridge_12_ramp_40m",      0x283FC05054902F68ULL, 0xCB6939ABE7B8095DULL},
        {"bridge_04_deck_36m",      0xD9E8B7A86B62B670ULL, 0x0A8A59BE97A2F1B5ULL},
    };
    return kPresets;
}

std::string serialize_addon_json(const AddonManifest& manifest) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"format\": \"gta6-ocean-bridge-addon-v1\",\n";
    if (manifest.has_bridge) {
        const auto& b = manifest.bridge;
        os << "  \"bridge\": {\n"
           << "    \"start_x\": " << b.start_x << ",\n"
           << "    \"start_y\": " << b.start_y << ",\n"
           << "    \"start_z\": " << b.start_z << ",\n"
           << "    \"end_x\": " << b.end_x << ",\n"
           << "    \"end_y\": " << b.end_y << ",\n"
           << "    \"end_z\": " << b.end_z << ",\n"
           << "    \"clearance_z\": " << b.clearance_z << ",\n"
           << "    \"ramp_length\": " << b.ramp_length << ",\n"
           << "    \"segment_length\": " << b.segment_length << ",\n"
           << "    \"pylon_spacing\": " << b.pylon_spacing << "\n"
           << "  },\n";
    }
    if (manifest.replaces_hub) os << "  \"replaces_hub\": 1,\n";
    os << "  \"props\": [\n";
    for (size_t i = 0; i < manifest.props.size(); ++i) {
        const auto& p = manifest.props[i];
        char vbuf[32], cbuf[32];
        std::snprintf(vbuf, sizeof(vbuf), "0x%016llX", static_cast<unsigned long long>(p.visual_hash64));
        std::snprintf(cbuf, sizeof(cbuf), "0x%016llX", static_cast<unsigned long long>(p.collision_hash64));
        os << "    {\n"
           << "      \"name\": \"" << json_escape(p.name) << "\",\n"
           << "      \"visual_hash64\": \"" << vbuf << "\",\n"
           << "      \"collision_hash64\": \"" << cbuf << "\",\n"
           << "      \"x\": " << p.pos.x << ", \"y\": " << p.pos.y << ", \"z\": " << p.pos.z << ",\n"
           << "      \"stream\": " << p.stream_radius << ", \"solid\": " << (p.solid ? 1 : 0) << ", \"low\": " << p.low << (p.plant ? ", \"plant\": 1" : "") << ",\n"
           << "      \"rx\": " << p.rot_deg.x << ", \"ry\": " << p.rot_deg.y << ", \"rz\": " << p.rot_deg.z << "\n"
           << "    }" << (i + 1 < manifest.props.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return os.str();
}

bool parse_addon_json(const std::string& json, AddonManifest& out) {
    out = AddonManifest{};
    if (json.find("gta6-ocean-bridge-addon-v1") == std::string::npos &&
        json.find("ocean-bridge-addon-v1") == std::string::npos) return false;

    const auto bpos = json.find("\"bridge\"");
    if (bpos != std::string::npos) {
        const auto bo = json.find('{', bpos);
        const auto bc = json.find('}', bo);
        if (bo != std::string::npos && bc != std::string::npos && bc > bo) {
            const std::string blk = json.substr(bo, bc - bo + 1);
            out.has_bridge = true;
            extract_double(blk, "start_x", out.bridge.start_x);
            extract_double(blk, "start_y", out.bridge.start_y);
            extract_double(blk, "start_z", out.bridge.start_z);
            extract_double(blk, "end_x", out.bridge.end_x);
            extract_double(blk, "end_y", out.bridge.end_y);
            extract_double(blk, "end_z", out.bridge.end_z);
            extract_double(blk, "clearance_z", out.bridge.clearance_z);
            extract_double(blk, "ramp_length", out.bridge.ramp_length);
            extract_double(blk, "segment_length", out.bridge.segment_length);
            extract_double(blk, "pylon_spacing", out.bridge.pylon_spacing);
        }
    }

    const auto ppos = json.find("\"props\"");
    double hub = 0;
    extract_double(json.substr(0, ppos), "replaces_hub", hub);
    out.replaces_hub = hub != 0;
    if (ppos != std::string::npos) {
        auto arr_s = json.find('[', ppos);
        auto arr_e = json.find(']', arr_s);
        if (arr_s != std::string::npos && arr_e != std::string::npos && arr_e > arr_s) {
            size_t cur = arr_s + 1;
            while (cur < arr_e) {
                auto obj_s = json.find('{', cur);
                if (obj_s == std::string::npos || obj_s >= arr_e) break;
                auto obj_e = json.find('}', obj_s);
                if (obj_e == std::string::npos || obj_e >= arr_e) break;
                const std::string blk = json.substr(obj_s, obj_e - obj_s + 1);
                PlacedProp p{};
                double x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0;
                extract_string(blk, "name", p.name);
                extract_u64(blk, "visual_hash64", p.visual_hash64);
                extract_u64(blk, "collision_hash64", p.collision_hash64);
                extract_double(blk, "x", x);
                extract_double(blk, "y", y);
                extract_double(blk, "z", z);
                extract_double(blk, "rx", rx);
                extract_double(blk, "ry", ry);
                extract_double(blk, "rz", rz);
                double solid = 1;
                extract_double(blk, "stream", p.stream_radius);
                extract_double(blk, "solid", solid);
                extract_double(blk, "low", p.low);
                p.solid = solid != 0;
                double plant = 0;
                extract_double(blk, "plant", plant);
                p.plant = plant != 0;
                p.pos = {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
                p.rot_deg = {static_cast<float>(rx), static_cast<float>(ry), static_cast<float>(rz)};
                if (p.visual_hash64 != 0 || p.collision_hash64 != 0) {
                    out.props.push_back(std::move(p));
                }
                cur = obj_e + 1;
            }
        }
    }
    return true;
}

bool parse_lazy_tile_name(const std::wstring& filename, int& out_cx, int& out_cy) {
    if (filename.size() < 8) return false;
    std::wstring lower = filename;
    for (auto& ch : lower) {
        if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
    }
    if (lower.rfind(L".json") != lower.size() - 5) return false;
    const bool is_plants = lower.find(L"_plants_") != std::wstring::npos;
    const bool is_tile = lower.rfind(L"tile_", 0) == 0;
    if (!is_plants && !is_tile) return false;

    const std::wstring stem = lower.substr(0, lower.size() - 5);
    const size_t u2 = stem.rfind(L'_');
    if (u2 == std::wstring::npos || u2 == 0) return false;
    const size_t u1 = stem.rfind(L'_', u2 - 1);
    if (u1 == std::wstring::npos) return false;

    const std::wstring sx = stem.substr(u1 + 1, u2 - u1 - 1);
    const std::wstring sy = stem.substr(u2 + 1);
    if (sx.empty() || sy.empty()) return false;

    wchar_t* ex = nullptr;
    wchar_t* ey = nullptr;
    const long vx = std::wcstol(sx.c_str(), &ex, 10);
    const long vy = std::wcstol(sy.c_str(), &ey, 10);
    if (ex != sx.c_str() + sx.size() || ey != sy.c_str() + sy.size()) return false;

    int cx = static_cast<int>(vx);
    if (is_plants && cx > 0 && sx[0] != L'-') cx = -cx;
    out_cx = cx;
    out_cy = static_cast<int>(vy);
    return true;
}

void MapBuilder::init(LogFn log, const std::wstring& addon_dir) {
    log_ = log;
    addon_dir_ = addon_dir;
    CreateDirectoryW(addon_dir_.c_str(), nullptr);
    if (log_) log_("map-builder: initialized (%zu HD presets ready)", presets().size());
}

void MapBuilder::shutdown() {
    for (auto& p : props_) despawn_prop(p);
    props_.clear();
    for (auto& t : tiles_) {
        for (auto& p : t.props) despawn_prop(p);
        t.props.clear();
        t.loaded = false;
    }
    tiles_.clear();
    selected_idx_ = -1;
}

bool MapBuilder::load_addon(const std::wstring& path, BridgeSpec& io_bridge_spec) {
    std::ifstream in(path);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    AddonManifest m{};
    if (!parse_addon_json(ss.str(), m)) {
        if (log_) log_("map-builder: failed to parse addon JSON");
        return false;
    }
    for (auto& p : props_) despawn_prop(p);
    props_ = std::move(m.props);
    replaces_hub_ = m.replaces_hub;
    selected_idx_ = props_.empty() ? -1 : 0;
    if (m.has_bridge) io_bridge_spec = m.bridge;
    if (log_) {
        log_("map-builder: loaded addon (%zu custom props, has_bridge=%d)",
             props_.size(), m.has_bridge ? 1 : 0);
    }
    return true;
}

void MapBuilder::scan_tile_dir(const std::wstring& dir, bool lazy_only) {
    WIN32_FIND_DATAW fd{};
    const std::wstring pattern = dir + L"\\*.json";
    HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        const std::wstring fname(fd.cFileName);
        int cx = 0, cy = 0;
        if (!parse_lazy_tile_name(fname, cx, cy)) {
            if (lazy_only) continue;
            continue;
        }
        LazyTile t{};
        t.path = dir + L"\\" + fname;
        t.cx = cx;
        t.cy = cy;
        t.center_x = (static_cast<double>(cx) + 0.5) * kTileCellSize;
        t.center_y = (static_cast<double>(cy) + 0.5) * kTileCellSize;
        tiles_.push_back(std::move(t));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}

int MapBuilder::load_all_addons(BridgeSpec& io_bridge_spec) {
    for (auto& p : props_) despawn_prop(p);
    props_.clear();
    for (auto& t : tiles_) {
        for (auto& p : t.props) despawn_prop(p);
        t.props.clear();
        t.loaded = false;
    }
    tiles_.clear();
    selected_idx_ = -1;
    replaces_hub_ = false;

    int files_loaded = 0;
    WIN32_FIND_DATAW fd{};
    const std::wstring pattern = addon_dir_ + L"\\*.json";
    HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            const std::wstring fname(fd.cFileName);
            if (fname == L"properties.json") continue;
            int cx = 0, cy = 0;
            if (parse_lazy_tile_name(fname, cx, cy)) {
                LazyTile t{};
                t.path = addon_dir_ + L"\\" + fname;
                t.cx = cx;
                t.cy = cy;
                t.center_x = (static_cast<double>(cx) + 0.5) * kTileCellSize;
                t.center_y = (static_cast<double>(cy) + 0.5) * kTileCellSize;
                tiles_.push_back(std::move(t));
                continue;
            }
            std::ifstream in(addon_dir_ + L"\\" + fname);
            if (!in) continue;
            std::ostringstream ss;
            ss << in.rdbuf();
            AddonManifest m{};
            if (!parse_addon_json(ss.str(), m)) {
                if (log_) log_("map-builder: '%ls' could not be read and is left out", fname.c_str());
                continue;
            }
            if (m.has_bridge) io_bridge_spec = m.bridge;
            replaces_hub_ = replaces_hub_ || m.replaces_hub;
            for (auto& p : m.props) props_.push_back(std::move(p));
            ++files_loaded;
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }

    scan_tile_dir(addon_dir_ + L"\\plants", true);
    scan_tile_dir(addon_dir_ + L"\\plants_street", true);
    scan_tile_dir(addon_dir_ + L"\\plants_grass", true);
    scan_tile_dir(addon_dir_ + L"\\plants_cayo", true);

    selected_idx_ = props_.empty() ? -1 : 0;
    if (log_) {
        log_("map-builder: loaded %d addon manifest(s) (%zu props) + indexed %zu distance-streamed tile(s)",
             files_loaded, props_.size(), tiles_.size());
    }
    return files_loaded;
}

bool MapBuilder::save_addon(const std::wstring& path, const BridgeSpec& bridge_spec) const {
    AddonManifest m{};
    m.has_bridge = true;
    m.bridge = bridge_spec;
    m.props = props_;
    const std::string data = serialize_addon_json(m);
    std::ofstream out(path, std::ios::trunc);
    if (!out) return false;
    out << data;
    out.flush();
    if (log_) {
        log_("map-builder: saved addon JSON (%zu custom props + bridge spline)", props_.size());
    }
    loader_toast("Map Builder", "Saved addon JSON cleanly!");
    return true;
}

void MapBuilder::toggle_editor() {
    editor_active_ = !editor_active_;
    if (log_) log_("map-builder: editor_mode=%s (props=%zu, preset=%s)",
                   editor_active_ ? "ON" : "OFF", props_.size(), current_preset().name);
    loader_toast("Map Builder", editor_active_ ? "Editor ON (Numpad/D-Pad to place & move)" : "Editor OFF");
}

const PropPreset& MapBuilder::current_preset() const {
    const auto& list = presets();
    return list[static_cast<size_t>(preset_idx_) % list.size()];
}

void MapBuilder::cycle_preset(int dir) {
    const int n = static_cast<int>(presets().size());
    preset_idx_ = (preset_idx_ + dir + n) % n;
    if (log_) log_("map-builder: preset -> [%d] %s", preset_idx_, current_preset().name);
    loader_toast("Map Builder Preset", current_preset().name);
}

void MapBuilder::cycle_selection(int dir) {
    if (props_.empty()) return;
    const int n = static_cast<int>(props_.size());
    if (selected_idx_ >= 0 && selected_idx_ < n && props_[selected_idx_].vis_handle.valid()) {
        native_reset_entity_alpha(props_[selected_idx_].vis_handle);
    }
    selected_idx_ = (selected_idx_ + dir + n) % n;
    if (props_[selected_idx_].vis_handle.valid()) {
        native_set_entity_alpha(props_[selected_idx_].vis_handle, 200, false);
    }
    if (log_) {
        const auto& p = props_[selected_idx_];
        log_("map-builder: selected #%d %s at (%.1f, %.1f, %.1f)",
             selected_idx_, p.name.c_str(), p.pos.x, p.pos.y, p.pos.z);
    }
}

int MapBuilder::spawn_prop_at(const std::string& name, uint64_t vis_hash, uint64_t col_hash,
                              Vec3f pos, Vec3f rot_deg) {
    if (vis_hash) native_request_model(vis_hash);
    if (col_hash) native_request_model(col_hash);
    PlacedProp p{};
    p.name = name;
    p.visual_hash64 = vis_hash;
    p.collision_hash64 = col_hash;
    p.pos = pos;
    p.rot_deg = rot_deg;
    props_.push_back(p);
    selected_idx_ = static_cast<int>(props_.size()) - 1;
    if (log_) {
        log_("map-builder: queued prop #%d '%s' at (%.1f, %.1f, %.1f) rot=(%.1f, %.1f, %.1f)",
             selected_idx_, name.c_str(), pos.x, pos.y, pos.z, rot_deg.x, rot_deg.y, rot_deg.z);
    }
    return selected_idx_;
}

int MapBuilder::spawn_preset_ahead(int preset_idx) {
    const auto& list = presets();
    const PropPreset& pr = (preset_idx >= 0 && preset_idx < static_cast<int>(list.size()))
                               ? list[preset_idx]
                               : current_preset();
    const Vec3f cam_pos = native_get_gameplay_cam_coord();
    const Vec3f cam_rot = native_get_gameplay_cam_rot_deg();
    const double yaw_rad = cam_rot.z * (kPi / 180.0);
    const float fx = static_cast<float>(-std::sin(yaw_rad));
    const float fy = static_cast<float>(std::cos(yaw_rad));
    Vec3f pos{cam_pos.x + fx * 25.0f, cam_pos.y + fy * 25.0f, cam_pos.z};
    if (cam_pos.x == 0.0f && cam_pos.y == 0.0f) {
        pos = native_get_entity_coords(native_player_ped_id());
        pos.x += 20.0f;
    }
    return spawn_prop_at(pr.name, pr.visual_hash64, pr.collision_hash64, pos, {0.0f, 0.0f, cam_rot.z});
}

void MapBuilder::apply_transform(PlacedProp& p) {
    constexpr float kD2R = static_cast<float>(kPi / 180.0);
    const Vec3f rot_rad{p.rot_deg.x * kD2R, p.rot_deg.y * kD2R, p.rot_deg.z * kD2R};
    if (p.vis_handle.valid()) {
        native_set_entity_coords(p.vis_handle, p.pos);
        native_set_entity_rotation_rad(p.vis_handle, rot_rad);
    }
    if (p.col_handle.valid()) {
        native_set_entity_coords(p.col_handle, p.pos);
        native_set_entity_rotation_rad(p.col_handle, rot_rad);
    }
}

// The game keeps a requested model until it is told otherwise; a standing object keeps its own model by itself.
static void give_back(PlacedProp& p) {
    if (!p.held) return;
    if (p.visual_hash64) native_set_model_no_longer_needed(p.visual_hash64);
    if (p.collision_hash64) native_set_model_no_longer_needed(p.collision_hash64);
    p.held = false;
}

void MapBuilder::despawn_prop(PlacedProp& p) {
    give_back(p);
    native_delete_object(p.vis_handle);
    native_delete_object(p.col_handle);
    p.spawned = false;
}

void MapBuilder::nudge_selected(Vec3f delta) {
    if (selected_idx_ < 0 || selected_idx_ >= static_cast<int>(props_.size())) return;
    auto& p = props_[selected_idx_];
    p.pos.x += delta.x;
    p.pos.y += delta.y;
    p.pos.z += delta.z;
    apply_transform(p);
    if (log_) log_("map-builder: moved #%d -> (%.2f, %.2f, %.2f)", selected_idx_, p.pos.x, p.pos.y, p.pos.z);
}

void MapBuilder::rotate_selected(Vec3f delta_deg) {
    if (selected_idx_ < 0 || selected_idx_ >= static_cast<int>(props_.size())) return;
    auto& p = props_[selected_idx_];
    p.rot_deg.x += delta_deg.x;
    p.rot_deg.y += delta_deg.y;
    p.rot_deg.z += delta_deg.z;
    apply_transform(p);
    if (log_) log_("map-builder: rotated #%d -> (%.2f, %.2f, %.2f)", selected_idx_, p.rot_deg.x, p.rot_deg.y, p.rot_deg.z);
}

void MapBuilder::delete_selected() {
    if (selected_idx_ < 0 || selected_idx_ >= static_cast<int>(props_.size())) return;
    despawn_prop(props_[selected_idx_]);
    props_.erase(props_.begin() + selected_idx_);
    if (selected_idx_ >= static_cast<int>(props_.size())) selected_idx_ = static_cast<int>(props_.size()) - 1;
    if (log_) log_("map-builder: deleted prop (remaining=%zu)", props_.size());
}

size_t MapBuilder::loaded_tile_count() const {
    size_t n = 0;
    for (const auto& t : tiles_) n += t.loaded ? 1 : 0;
    return n;
}

size_t MapBuilder::spawned_count() const {
    size_t n = 0;
    for (const auto& p : props_) n += p.spawned;
    for (const auto& t : tiles_) {
        if (!t.loaded) continue;
        for (const auto& p : t.props) n += p.spawned;
    }
    return n;
}

void MapBuilder::update_lazy_tiles(const Vec3f& player_pos) {
    if (tiles_.empty()) return;
    int loaded_now = 0;
    for (auto& t : tiles_) {
        const double d = std::hypot(t.center_x - player_pos.x, t.center_y - player_pos.y);
        if (!t.loaded && d <= tile_load_radius_) {
            if (loaded_now >= 2) continue;  // load at most 2 tile files per tick to prevent hitches
            std::ifstream in(t.path);
            if (in) {
                std::ostringstream ss;
                ss << in.rdbuf();
                AddonManifest m{};
                if (parse_addon_json(ss.str(), m)) {
                    t.props = std::move(m.props);
                }
            }
            t.loaded = true;
            ++loaded_now;
        } else if (t.loaded && d > tile_unload_radius_) {
            for (auto& p : t.props) despawn_prop(p);
            t.props.clear();
            t.props.shrink_to_fit();
            t.loaded = false;
        }
    }
}

void MapBuilder::report_ground() const {
    for (const auto& p : props_) {
        if (!p.spawned || !p.solid || !log_) continue;
        float z = 0;
        const bool hit = native_get_ground_z({p.pos.x + 1.0f, p.pos.y + 1.0f, 200.0f}, z);
        log_("map-builder: ground of %s at (%.0f, %.0f): %s %.2f", p.name.c_str(), p.pos.x + 1.0f, p.pos.y + 1.0f, hit ? "hit" : "nothing", z);
    }
}

bool MapBuilder::ground_ready(const Vec3f& pos, double radius) const {
    for (const auto& p : props_) {
        if (!p.solid || p.plant || p.spawned) continue;
        // A piece farther off than its own distance is not going to be made, so it is not waited for.
        const double reach = p.stream_radius > 0 ? p.stream_radius : stream_radius_;
        if (std::hypot(p.pos.x - pos.x, p.pos.y - pos.y) <= std::min(radius, reach)) return false;
    }
    return true;
}

// Pieces that were asked for: is it there by now? Then it goes to its exact spot and stays there.
void MapBuilder::take_arrivals() {
    constexpr float kD2R = static_cast<float>(kPi / 180.0);
    auto handle_list = [&](std::vector<PlacedProp>& list) {
        for (auto& p : list) {
            if (!p.asked) continue;
            const EntityHandle h = native_find_object(p.visual_hash64, p.pos, 400.0f);
            bool taken = false;
            if (h.valid()) {
                for (const auto& q : props_) taken = taken || (q.vis_handle.lo == h.lo && q.vis_handle.hi == h.hi);
                if (!taken) {
                    for (const auto& t : tiles_) {
                        if (!t.loaded) continue;
                        for (const auto& q : t.props) {
                            if (q.vis_handle.lo == h.lo && q.vis_handle.hi == h.hi) {
                                taken = true;
                                break;
                            }
                        }
                        if (taken) break;
                    }
                }
            }
            if (h.valid() && !taken) {
                const Vec3f was = native_get_entity_coords(h);
                native_freeze_entity_position(h, true);
                // Moving a piece whose body the game has not made yet can crash it; one that came right is left alone.
                const bool turned = p.rot_deg.x != 0.0f || p.rot_deg.y != 0.0f || p.rot_deg.z != 0.0f;
                const bool moved = std::fabs(was.x - p.pos.x) + std::fabs(was.y - p.pos.y) + std::fabs(was.z - p.pos.z) > 0.004f;
                if (turned) native_set_entity_rotation_rad(h, {p.rot_deg.x * kD2R, p.rot_deg.y * kD2R, p.rot_deg.z * kD2R});
                if (moved || turned) native_place_entity(h, p.pos);
                native_set_entity_collision(h, p.solid, p.solid);
                native_set_entity_lod_dist(h, static_cast<int>(p.stream_radius > 1000.0 ? p.stream_radius * 1.2 : 1200.0));
                const Vec3f is = native_get_entity_coords(h);
                p.vis_handle = h;
                p.spawned = true;
                give_back(p);
                if (log_ && !p.plant)
                    log_("map-builder: '%s' stands after %llu ms, came at z %.3f%s, set to (%.2f, %.2f, %.2f), wanted (%.2f, %.2f, %.2f)", p.name.c_str(),
                         static_cast<unsigned long long>(GetTickCount64() - p.asked), was.z, moved ? " (moved)" : "", is.x, is.y, is.z, p.pos.x, p.pos.y, p.pos.z);
                p.asked = 0;
            } else if (GetTickCount64() - p.asked > 60000) {
                if (log_ && !p.plant) log_("map-builder: '%s' did not come in 60 s, asked again", p.name.c_str());
                p.asked = 0;
            }
        }
    };
    handle_list(props_);
    for (auto& t : tiles_) {
        if (t.loaded) handle_list(t.props);
    }
}

void share_turns(std::vector<WantedPiece>& wanted, size_t turns) {
    std::vector<WantedPiece> map, plants;
    for (const auto& w : wanted) (w.second->plant ? plants : map).push_back(w);
    size_t for_plants = std::min(plants.size(), turns);
    if (!map.empty()) for_plants = std::min({for_plants, kPlantTurnsWhileMapWaits, turns / 4});
    const size_t for_map = std::min(map.size(), turns - for_plants);
    for_plants = std::min(plants.size(), turns - for_map);  // turns the map leaves over
    wanted.assign(map.begin(), map.begin() + for_map);
    wanted.insert(wanted.end(), plants.begin(), plants.begin() + for_plants);
}

bool near_or_far(const std::string& name, std::string& cell, bool& far_version) {
    static const char* const kPairs[][2] = {{"lsc_", "lsd_"}, {"lse_", "lsh_"}, {"lsx_", "lsy_"}};
    for (const auto& pair : kPairs) {
        for (int i = 0; i < 2; ++i) {
            if (name.compare(0, 4, pair[i]) != 0) continue;
            const size_t x = name.find('_', 4);
            const size_t y = x == std::string::npos ? x : name.find('_', x + 1);
            if (y == std::string::npos) return false;
            cell = pair[0] + name.substr(4, y - 4);
            far_version = i == 1;
            return true;
        }
    }
    return false;
}

std::vector<bool> covered_far(const std::vector<PlacedProp>& props) {
    std::unordered_map<std::string, bool> all_stand;   // by cell; no entry: it has no near pieces
    std::string cell;
    bool far_version = false;
    for (const auto& p : props) {
        if (!near_or_far(p.name, cell, far_version) || far_version) continue;
        const auto it = all_stand.emplace(cell, true).first;
        it->second = it->second && p.spawned;
    }
    std::vector<bool> out(props.size(), false);
    for (size_t i = 0; i < props.size(); ++i) {
        if (!near_or_far(props[i].name, cell, far_version) || !far_version) continue;
        const auto it = all_stand.find(cell);
        out[i] = it != all_stand.end() && it->second;
    }
    return out;
}

void MapBuilder::hide_covered_far() {
    if (GetTickCount64() < next_cover_) return;
    next_cover_ = GetTickCount64() + 250;
    const std::vector<bool> covered = covered_far(props_);
    for (size_t i = 0; i < props_.size(); ++i) {
        auto& p = props_[i];
        if (!p.spawned) p.hidden = false;              // made anew it is seen again
        else if (p.hidden != covered[i]) native_set_entity_visible(p.vis_handle, !(p.hidden = covered[i]));
    }
}

void MapBuilder::update_streaming(const Vec3f& player_pos) {
    update_lazy_tiles(player_pos);
    take_arrivals();
    hide_covered_far();
    watch_reloads();

    // Estimate smoothed forward velocity so non-plant roads/buildings/terrain pre-stream
    // 350 m ahead of travel direction and arrive with full-resolution textures before approach.
    static bool has_prev = false;
    static Vec3f prev_pos{};
    static double smooth_vx = 0.0, smooth_vy = 0.0;
    double look_x = player_pos.x, look_y = player_pos.y;
    if (has_prev) {
        const double dx = player_pos.x - prev_pos.x;
        const double dy = player_pos.y - prev_pos.y;
        const double step = std::hypot(dx, dy);
        if (step > 0.15 && step < 150.0) {
            smooth_vx = smooth_vx * 0.75 + (dx / step) * 0.25;
            smooth_vy = smooth_vy * 0.75 + (dy / step) * 0.25;
        }
        const double vlen = std::hypot(smooth_vx, smooth_vy);
        if (vlen > 0.1) {
            look_x = player_pos.x + (smooth_vx / vlen) * 120.0;
            look_y = player_pos.y + (smooth_vy / vlen) * 120.0;
        }
    }
    prev_pos = player_pos;
    has_prev = true;

    int spawned_this_tick = 0;
    int on_their_way = 0;
    int plants_on_their_way = 0;
    for (const auto& p : props_) {
        on_their_way += p.asked != 0;
        plants_on_their_way += p.asked != 0 && p.plant;
    }
    for (const auto& t : tiles_) {
        if (!t.loaded) continue;
        for (const auto& p : t.props) {
            on_their_way += p.asked != 0;
            plants_on_their_way += p.asked != 0 && p.plant;
        }
    }
    // Nearest first, shifted 120 m ahead along travel direction for non-plant roads/terrain/buildings
    // without expanding the total held-model radius (preserves Loop 1/2 zero-crash pool headroom).
    std::vector<std::pair<double, PlacedProp*>> wanted;
    auto scan_list = [&](std::vector<PlacedProp>& list) {
        for (auto& p : list) {
            if (!away_.empty() && std::any_of(away_.begin(), away_.end(), [&](const Away& a) { return a.model == p.visual_hash64; })) continue;
            const double reach = p.stream_radius > 0 ? p.stream_radius : stream_radius_;
            const double d = std::hypot(p.pos.x - player_pos.x, p.pos.y - player_pos.y);
            const double eff_d = counted_distance(p, d, std::hypot(p.pos.x - look_x, p.pos.y - look_y));
            if (p.spawned && out_of_reach(eff_d, reach, despawn_radius_ - stream_radius_)) despawn_prop(p);
            else if (!p.spawned && !p.asked && eff_d > reach) give_back(p);
            else if (!p.spawned && !p.asked) {
                const double prio = p.plant
                    ? (d < 22.0 ? (d / reach) * 0.5 + 0.18 : (d / reach) + 0.40)
                    : (eff_d / reach);
                wanted.emplace_back(prio, &p);
            }
        }
    };
    scan_list(props_);
    for (auto& t : tiles_) {
        if (t.loaded) scan_list(t.props);
    }
    std::sort(wanted.begin(), wanted.end());
    // The game holds about 380 objects of ours at once, the bridge among them.
    // With AtlasVI Loader's bigger stores (4,000 places instead of 400) many more fit.
    static size_t most_objects = 0;
    if (!most_objects) {
        const uint32_t places = native_script_object_places();
        // Keep safe headroom below both the 4000-slot script object pool and the engine's
        // internal spatial node pool (RVA 0x98CC210, which asserts at 0x03e42d40 above ~1050
        // simultaneous dense downtown buildings + plants).
        most_objects = places >= 4000 ? 900 : 330;
        if (log_) log_("map-builder: the game has %u places for script objects, using at most %zu", places, most_objects);
    }
    const size_t held = spawned_count() + static_cast<size_t>(on_their_way);
    const size_t room = held < most_objects ? most_objects - held : 0;
    if (log_ && wanted.size() > room && GetTickCount64() > next_report_)
        log_("map-builder: %zu pieces wanted, but only room for %zu more", wanted.size(), room);
    if (log_ && !wanted.empty() && GetTickCount64() > next_report_) {
        next_report_ = GetTickCount64() + 5000;
        std::string text;
        for (size_t i = 0; i < wanted.size() && i < 6; ++i) {
            const auto& p = *wanted[i].second;
            text += " " + p.name + (native_has_model_loaded(p.visual_hash64) ? "(loaded, not made)" : "(not loaded)");
        }
        log_("map-builder: %zu pieces stand (%zu/%zu tiles), %zu are waited for:%s",
             spawned_count(), loaded_tile_count(), tiles_.size(), wanted.size(), text.c_str());
    }
    if (room == 0 && !wanted.empty()) {  // full: evict farthest pieces (distant plants first) to make room
        for (int n = 0; n < 16; ++n) {
            PlacedProp* last = nullptr;
            double most = wanted.front().first + 0.10;
            auto consider = [&](std::vector<PlacedProp>& list) {
                for (auto& p : list) {
                    if (!p.spawned) continue;
                    const double share = counted_distance(p, std::hypot(p.pos.x - player_pos.x, p.pos.y - player_pos.y),
                                                          std::hypot(p.pos.x - look_x, p.pos.y - look_y)) / (p.stream_radius > 0 ? p.stream_radius : stream_radius_) + (p.plant ? 0.35 : 0.0);
                    if (share > most) most = share, last = &p;
                }
            };
            consider(props_);
            for (auto& t : tiles_) {
                if (t.loaded) consider(t.props);
            }
            if (!last) break;
            despawn_prop(*last);
        }
    }
    share_turns(wanted, std::min(room, kTurnsPerPass));
    const bool map_waits = !wanted.empty() && !wanted.front().second->plant;
    constexpr int kOnTheirWay = static_cast<int>(kTurnsPerPass);
    constexpr int kPlantsOnTheirWay = static_cast<int>(kPlantTurnsWhileMapWaits);
    for (const auto& w : wanted) {
        auto& p = *w.second;
        const int lod = static_cast<int>(p.stream_radius > 1000.0 ? p.stream_radius * 1.2 : 1200.0);
        {
            p.held = true;
            if (p.visual_hash64) native_request_model(p.visual_hash64);
            if (p.collision_hash64) native_request_model(p.collision_hash64);
            const bool vis_ok = !p.visual_hash64 || native_has_model_loaded(p.visual_hash64);
            const bool col_ok = !p.collision_hash64 || native_has_model_loaded(p.collision_hash64);
            if (vis_ok && !p.collision_hash64) {
                if (on_their_way >= kOnTheirWay) break;
                if (p.plant && map_waits && plants_on_their_way >= kPlantsOnTheirWay) continue;
                if (native_ask_static_object(p.visual_hash64, {p.pos.x, p.pos.y, p.pos.z + static_cast<float>(p.low)})) {
                    p.asked = GetTickCount64();
                    ++on_their_way;
                    plants_on_their_way += p.plant;
                }
            } else if (vis_ok && col_ok) {
                constexpr float kD2R = static_cast<float>(kPi / 180.0);
                const Vec3f rot_rad{p.rot_deg.x * kD2R, p.rot_deg.y * kD2R, p.rot_deg.z * kD2R};
                if (p.collision_hash64) {
                    p.col_handle = native_create_object_no_offset(p.collision_hash64, p.pos);
                    if (p.col_handle.valid()) {
                        native_set_entity_rotation_rad(p.col_handle, rot_rad);
                        native_freeze_entity_position(p.col_handle, true);
                        native_set_entity_collision(p.col_handle, true, true);
                        native_set_entity_visible(p.col_handle, false);
                        native_set_entity_lod_dist(p.col_handle, lod);
                    }
                }
                if (p.visual_hash64) {
                    p.vis_handle = native_create_object_no_offset(p.visual_hash64, p.pos);
                    if (p.vis_handle.valid()) {
                        native_set_entity_rotation_rad(p.vis_handle, rot_rad);
                        native_freeze_entity_position(p.vis_handle, true);
                        {
                            const bool touch = p.solid && p.collision_hash64 == 0;
                            native_set_entity_collision(p.vis_handle, touch, touch);
                        }
                        native_set_entity_lod_dist(p.vis_handle, lod);
                    }
                }
                p.spawned = p.vis_handle.valid() || p.col_handle.valid();
                if (p.spawned) give_back(p);
                if (p.spawned && log_) {
                    log_("map-builder: spawned addon prop '%s' (0x%016llX) at (%.1f, %.1f, %.1f)",
                         p.name.c_str(), static_cast<unsigned long long>(p.visual_hash64),
                         p.pos.x, p.pos.y, p.pos.z);
                }
                if (++spawned_this_tick >= 4) break;
            }
        }
    }
}

void MapBuilder::handle_input(BridgeSpec& io_bridge_spec, bool& out_bridge_dirty) {
    auto key_edge = [this](int vk) {
        const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
        const bool fired = down && !prev_vk_[vk];
        prev_vk_[vk] = down;
        return fired;
    };

    // Toggle editor: Numpad 0 OR Controller LB+RB
    if (key_edge(VK_NUMPAD0) ||
        (native_is_control_pressed(kPadTabLeft) && native_is_control_just_pressed(kPadTabRight))) {
        toggle_editor();
        return;
    }
    if (!editor_active_) return;

    for (uint32_t h : kBlockControls) native_disable_control_action(h);

    const bool fine = (GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0;
    const float step = fine ? 0.25f : 2.0f;
    const float rot_step = fine ? 0.5f : 5.0f;

    if (key_edge(VK_DIVIDE)) cycle_preset(-1);
    if (key_edge(VK_MULTIPLY)) cycle_preset(+1);
    if (key_edge(VK_NUMPAD5) || native_is_control_just_pressed(kPadAccept)) spawn_preset_ahead();
    if (key_edge(VK_DELETE) || key_edge(VK_BACK) || native_is_control_just_pressed(kPadBack)) delete_selected();

    if (key_edge(VK_NUMPAD8) || native_is_control_just_pressed(kPadUp))    nudge_selected({0.0f, step, 0.0f});
    if (key_edge(VK_NUMPAD2) || native_is_control_just_pressed(kPadDown))  nudge_selected({0.0f, -step, 0.0f});
    if (key_edge(VK_NUMPAD6) || native_is_control_just_pressed(kPadRight)) nudge_selected({step, 0.0f, 0.0f});
    if (key_edge(VK_NUMPAD4) || native_is_control_just_pressed(kPadLeft))  nudge_selected({-step, 0.0f, 0.0f});
    if (key_edge(VK_ADD) || native_is_control_just_pressed(kPadTabRight))  nudge_selected({0.0f, 0.0f, step});
    if (key_edge(VK_SUBTRACT) || native_is_control_just_pressed(kPadTabLeft)) nudge_selected({0.0f, 0.0f, -step});

    if (key_edge(VK_NUMPAD1) || native_is_control_just_pressed(kPadAlt))   rotate_selected({0.0f, 0.0f, -rot_step});
    if (key_edge(VK_NUMPAD3) || native_is_control_just_pressed(kPadExtra)) rotate_selected({0.0f, 0.0f, rot_step});
    if (key_edge(VK_NUMPAD7)) rotate_selected({0.0f, -rot_step * 0.2f, 0.0f});
    if (key_edge(VK_NUMPAD9)) rotate_selected({0.0f, rot_step * 0.2f, 0.0f});

    if (key_edge(VK_DECIMAL)) {
        save_addon(addon_dir_ + L"\\ocean_bridge_addon.json", io_bridge_spec);
    }
    (void)out_bridge_dirty;
}

int MapBuilder::reload(const std::vector<std::string>& names, unsigned long long wait_ms) {
    int stood = 0;
    const unsigned long long now = GetTickCount64();
    auto take = [&](std::vector<PlacedProp>& list) {
        for (auto& p : list) {
            if (std::find(names.begin(), names.end(), p.name) == names.end()) continue;
            stood += p.spawned;
            // one that is just being made would arrive after we looked: find it now
            if (p.asked && !p.spawned) p.vis_handle = native_find_object(p.visual_hash64, p.pos, 400.0f);
            p.asked = 0;
            despawn_prop(p);
            const bool known = std::any_of(away_.begin(), away_.end(), [&](const Away& a) { return a.model == p.visual_hash64; });
            if (!known) away_.push_back({p.visual_hash64, p.name, now, now + wait_ms});
        }
    };
    take(props_);
    for (auto& t : tiles_) {
        if (t.loaded) take(t.props);
    }
    if (log_) log_("map-builder: reload of %zu names, %d pieces stood", names.size(), stood);
    return stood;
}

void MapBuilder::watch_reloads() {
    const unsigned long long now = GetTickCount64();
    for (size_t i = 0; i < away_.size();) {
        const Away& a = away_[i];
        const bool held = native_has_model_loaded(a.model);
        if (now - a.since > 500 && (!held || now > a.until)) {
            if (log_) log_("map-builder: '%s' %s after %llu ms", a.name.c_str(), held ? "NEVER left the game's memory" : "left the game's memory", now - a.since);
            away_.erase(away_.begin() + static_cast<std::ptrdiff_t>(i));
        } else ++i;
    }
}

void MapBuilder::tick(const Vec3f& player_pos, BridgeSpec& io_bridge_spec, bool& out_bridge_dirty) {
    update_streaming(player_pos);
    handle_input(io_bridge_spec, out_bridge_dirty);
}

} // namespace obridge
