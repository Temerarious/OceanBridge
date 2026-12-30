#include "bridge_math.hpp"
#include "map_builder.hpp"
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
    std::printf("ALL BRIDGE CHECKS PASSED (length=%.0fm, clearance=%.1fm, max_grade=%.2f%%, decks=%zu, pylons=%zu)\n",
                L, at_edge.z, max_grade * 100.0, decks.size(), pylons.size());
    return 0;
}
