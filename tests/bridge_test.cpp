#include "bridge_math.hpp"
#include "map_builder.hpp"
#include "path_injector.hpp"
#include "population_shifter.hpp"

#include <windows.h>

#include <cmath>
#include <cstdio>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__);   \
            return 1;                                                              \
        }                                                                          \
    } while (0)

int main(int argc, char** argv) {
    obridge::BridgeSpec spec{};
    const double L = obridge::bridge_total_length(spec);
    CHECK(L > 8000.0 && L < 10000.0, "Bridge should span ~8.85 km from Leonida shore to X=9000");

    // Verify Leonida eastern ocean boundary (X = +4712) sits under the full 78m high-clearance main span
    double s_edge = 0.0, perp = 0.0;
    obridge::project_onto_bridge(spec, spec.leonida_east_edge_x, spec.start_y, s_edge, perp);
    const auto at_edge = obridge::sample_bridge(spec, s_edge);
    CHECK(at_edge.z >= 75.0, "Deck height at Leonida ocean edge must be >= 75m for largest ship clearance");
    CHECK(std::fabs(at_edge.grade) < 0.001, "Main shipping channel span over boundary should be level");

    // Verify max road grade across entire bridge is drivable (< 5%)
    double max_grade = 0.0;
    const auto decks = obridge::build_deck_segments(spec);
    CHECK(!decks.empty(), "Bridge must generate deck segments");
    for (const auto& seg : decks) {
        max_grade = std::max(max_grade, std::fabs(seg.grade));
        CHECK(std::fabs(seg.x) < 32768.0 && std::fabs(seg.y) < 32768.0, "All segments must stay inside 32768 spawn limit");
    }
    CHECK(max_grade <= 0.05, "Max bridge grade must be <= 5% for heavy vehicles");

    // Verify pylon spacing >= 250m for wide vessels
    const auto pylons = obridge::build_pylon_positions(spec);
    CHECK(pylons.size() >= 10, "Bridge must have support pylons");
    for (size_t i = 1; i < pylons.size(); ++i) {
        const double gap = pylons[i].s - pylons[i - 1].s;
        CHECK(gap >= 250.0, "Pylon spacing must be >= 250m for large vessels");
    }

    // Verify pivot compensation keeps sloped road center flush on spline curve
    {
        obridge::PivotCompensation piv{-10.81, 2.40};
        const auto ramp_seg = obridge::sample_bridge(spec, 1200.0);
        const auto orig = obridge::compute_pivot_compensated_origin(spec, ramp_seg, piv);
        const double cos_p = std::cos(ramp_seg.pitch_rad);
        const double sin_p = std::sin(ramp_seg.pitch_rad);
        const double landed_z = orig.z + piv.local_x_center * sin_p + piv.local_z_surface * cos_p;
        CHECK(std::fabs(landed_z - ramp_seg.z) < 0.01, "Pivot compensation must place road center flush on spline Z");
    }

    // Verify dynamic population shift budget across Leonida -> OceanCorridor -> SecondIsland
    {
        const auto s_leo = obridge::compute_population_shift(1000.0, 0.0);
        const auto s_mid = obridge::compute_population_shift(-8700.0, 6800.0);
        const auto s_isl = obridge::compute_population_shift(-10800.0, 8180.0);
        CHECK(obridge::compute_population_shift(-6900.0, 5400.0).leonida_density > 0.99f, "The Draper Island exit keeps Leonida's traffic");
        CHECK(obridge::compute_population_shift(-9500.0, 4000.0).leonida_density > 0.99f, "Leonida's western islets keep their life");
        CHECK(s_leo.zone == obridge::MapZone::Leonida && s_leo.leonida_density > 0.99f, "Leonida zone must have full base density");
        CHECK(s_mid.zone == obridge::MapZone::OceanCorridor && std::fabs(s_mid.leonida_density - 0.5f) < 0.01f, "Mid-bridge must blend population 50/50");
        CHECK(s_isl.zone == obridge::MapZone::SecondIsland && s_isl.leonida_density < 0.01f && s_isl.island2_density > 0.99f, "Second island must shift 100% population budget");
    }

    // Verify built .asi exports VISE ABI without hard-linking ViceHook.dll
    if (argc > 1) {
        HMODULE asi = LoadLibraryExA(argv[1], nullptr, DONT_RESOLVE_DLL_REFERENCES);
        CHECK(asi != nullptr, "Built .asi must load as a valid PE image");
        CHECK(GetProcAddress(asi, "vise_plugin_entry") != nullptr, "Must export vise_plugin_entry");
        CHECK(GetProcAddress(asi, "vise_plugin_shutdown") != nullptr, "Must export vise_plugin_shutdown");
        FreeLibrary(asi);
    }

    {
        obridge::AddonManifest m{}, back{};
        m.replaces_hub = true;
        obridge::PlacedProp far_land{}, house{};
        far_land.name = "far"; far_land.visual_hash64 = 0xF234567890ABCDEFULL; far_land.stream_radius = 5000.0; far_land.solid = false;
        house.name = "house"; house.visual_hash64 = 2;
        m.props = {far_land, house};
        CHECK(obridge::parse_addon_json(obridge::serialize_addon_json(m), back) && back.props.size() == 2 && back.replaces_hub, "Addon manifest must survive a round trip");
        CHECK(back.props[0].stream_radius == 5000.0 && !back.props[0].solid && back.props[0].visual_hash64 == far_land.visual_hash64, "Distant land must keep its distance and stay untouchable");
        CHECK(back.props[1].stream_radius == 0.0 && back.props[1].solid, "Other props must stay solid at the usual distance");
        CHECK(obridge::parse_addon_json("{\"format\": \"gta6-ocean-bridge-addon-v1\", \"props\": [{\"name\": \"a\", \"visual_hash64\": \"0x5\"}]}", back) && !back.replaces_hub && back.props[0].solid, "Older manifests must keep working");
    }

    // Verify distance-streamed tile coordinate parsing
    {
        int cx = 0, cy = 0;
        CHECK(obridge::parse_lazy_tile_name(L"20_ls_plants_36_49.json", cx, cy) && cx == -36 && cy == 49, "Unsigned plant tile X must map to western negative cell");
        CHECK(obridge::parse_lazy_tile_name(L"20_ls_plants_-56_49.json", cx, cy) && cx == -56 && cy == 49, "Signed plant tile must preserve cell coordinates");
        CHECK(obridge::parse_lazy_tile_name(L"tile_-27_52.json", cx, cy) && cx == -27 && cy == 52, "Generic tile_ filename must parse cleanly");
        CHECK(!obridge::parse_lazy_tile_name(L"00_ls_land.json", cx, cy), "Standard addon manifests must not be treated as lazy tiles");
        CHECK(!obridge::parse_lazy_tile_name(L"properties.json", cx, cy), "properties.json must not be treated as a lazy tile");
    }
    // Verify that a piece asked for because of the point ahead is not removed again at once
    {
        obridge::PlacedProp house{}, bush{};
        bush.plant = true;
        const double reach = 700.0, slack = 250.0;
        for (double from_player = 0.0; from_player < 1000.0; from_player += 1.0) {
            const double from_ahead = std::fabs(from_player - 120.0);
            for (const auto* p : {&house, &bush}) {
                const double counted = obridge::counted_distance(*p, from_player, from_ahead);
                CHECK(counted > reach || !obridge::out_of_reach(counted, reach, slack), "A piece near enough to be asked for must be allowed to stay");
            }
        }
        CHECK(obridge::counted_distance(house, 800.0, 680.0) == 680.0 && obridge::counted_distance(bush, 800.0, 680.0) == 800.0, "Only the map is measured from ahead");
        {
            std::string cell;
            bool far_version = false;
            CHECK(obridge::near_or_far("lsd_42_05_0", cell, far_version) && cell == "lsc_42_05" && far_version, "The far version must name its near cell");
            CHECK(obridge::near_or_far("lse_m38_m26_11", cell, far_version) && cell == "lse_m38_m26" && !far_version, "A near piece must name its own cell");
            CHECK(!obridge::near_or_far("lsland_n41_13", cell, far_version) && !obridge::near_or_far("lsb_49_0", cell, far_version), "Land and bridge have no other version");
            std::vector<obridge::PlacedProp> cells(6);
            const char* names[] = {"lsc_1_2_00", "lsc_1_2_01", "lsd_1_2_0", "lsd_1_20_0", "lsc_1_20_00", "lsh_9_9_0"};
            for (int i = 0; i < 6; ++i) cells[i].name = names[i];
            cells[0].spawned = cells[4].spawned = true;
            CHECK(!obridge::covered_far(cells)[2] && obridge::covered_far(cells)[3], "A far piece stays until every near piece of its own cell stands");
            cells[1].spawned = true;
            CHECK(obridge::covered_far(cells)[2] && !obridge::covered_far(cells)[0] && !obridge::covered_far(cells)[5], "Only far pieces with a complete near version are hidden");
        }
        CHECK(obridge::out_of_reach(785.0, reach, slack) && !obridge::out_of_reach(783.0, reach, slack), "A piece must go once it is clearly out of reach");
    }

    // Verify that plants cannot hold up roads and buildings
    {
        obridge::PlacedProp grass{}, road{};
        grass.plant = true;
        std::vector<obridge::WantedPiece> w;
        for (int i = 0; i < 40; ++i) w.emplace_back(0.1, &grass);
        for (int i = 0; i < 30; ++i) w.emplace_back(0.5 + i * 0.01, &road);
        auto count_map = [&] { size_t n = 0; for (const auto& x : w) n += !x.second->plant; return n; };
        obridge::share_turns(w, 24);
        CHECK(w.size() == 24 && count_map() == 18 && !w.front().second->plant && w.front().first == 0.5, "The map must go first and keep most turns while grass waits");
        w.clear();
        for (int i = 0; i < 40; ++i) w.emplace_back(0.1, &grass);
        w.emplace_back(0.5, &road);
        obridge::share_turns(w, 24);
        CHECK(w.size() == 24 && count_map() == 1, "Plants must get the turns the map leaves over");
        w.assign(40, {0.1, &grass});
        obridge::share_turns(w, 24);
        CHECK(w.size() == 24, "Plants must get every turn when no map piece waits");
        w = {{0.1, &grass}, {0.5, &road}};
        obridge::share_turns(w, 1);
        CHECK(w.size() == 1 && count_map() == 1, "The last free place must go to the map");
        obridge::share_turns(w, 0);
        CHECK(w.empty(), "No room must mean no turns");
    }
    // Road regions keep out of the ones the game has a file for, and no two share a number.
    CHECK(!obridge::path_region_has_file(0x003FFFFFu) && !obridge::path_region_has_file(0xFFFFFFFFu), "marker means no file");
    CHECK(obridge::path_region_has_file(0x01C036A8u), "a file number means a file");
    {
        const std::vector<uint8_t> free_slots = {1, 0, 1, 0, 1, 1};
        const auto n = obridge::path_region_numbers({0, 1, 3, 4}, free_slots);
        CHECK(n.size() == 6 && n[0] == 0 && n[4] == 4, "free regions keep their number");
        CHECK(n[1] == 2 && n[3] == 5, "others get free numbers that nobody wants");
        CHECK(n[2] == obridge::kNoRegion && n[5] == obridge::kNoRegion, "unwanted regions get none");
        CHECK(obridge::path_region_numbers({0, 1, 2, 3, 4, 5}, free_slots).empty(), "too few free regions");
        CHECK(obridge::path_region_numbers({9}, free_slots).empty(), "region outside the table");
    }

    std::printf("ALL BRIDGE CHECKS PASSED (length=%.0fm, clearance=%.1fm, max_grade=%.2f%%, decks=%zu, pylons=%zu)\n",
                L, at_edge.z, max_grade * 100.0, decks.size(), pylons.size());
    return 0;
}
