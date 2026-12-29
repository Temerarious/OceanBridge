#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace obridge {

inline constexpr double kPi = 3.14159265358979323846;

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct BridgeSpec {
    // Real surveyed southeastern coastal road corner (401.5, -2042.7, 4.33),
    // running East-Southeast over 100% open ocean SOUTH of the eastern beach island.
    double start_x = 401.5;
    double start_y = -2042.7;
    double start_z = 4.33;

    // Western water edge of the future second island (well past Leonida's X = +4712 boundary
    // so neither island's coastal water space encroaches on the other)
    double end_x = 8800.0;
    double end_y = -2225.0;
    double end_z = 4.65;

    // Deck height above sea level (Z = 0.0) across the main shipping channel.
    // 78 m deck height leaves >= 75 m underside clearance for the tallest cruise/cargo ships & superyachts.
    double clearance_z = 78.0;

    // Length of the smooth ascent/descent approach ramps on each side (2100 m -> max grade ~5.3% peak / ~3.4% avg)
    double ramp_length = 2400.0;

    // Modular deck segment length and main-channel pylon spacing
    // prefab_am_bridge_02 is 36.86 m long -> 30.0 m step overlaps cleanly past end-aprons (zero gaps/lips)
    double segment_length = 30.0;
    double pylon_spacing = 280.0;

    // Leonida's verified eastern ocean boundary (for validation & corridor guards)
    double leonida_east_edge_x = 4712.0;
};

struct PivotCompensation {
    double local_x_center = -10.81; // (-29.24 + 7.62) / 2 for prefab_am_bridge_02
    double local_z_surface = 3.20;  // road asphalt surface height in model-local coordinates
};

struct BridgeSample {
    double s = 0.0;       // Distance along bridge from start (meters)
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double pitch_rad = 0.0; // Pitch angle in radians (positive = climbing)
    double yaw_rad = 0.0;   // Heading angle in radians (GTA convention: 0 = +Y, -pi/2 = +X)
    double grade = 0.0;     // dz / ds (tangent of pitch)
};

inline double bridge_total_length(const BridgeSpec& spec) {
    const double dx = spec.end_x - spec.start_x;
    const double dy = spec.end_y - spec.start_y;
    return std::hypot(dx, dy);
}

// Cosine ease-in-out in [0, 1]: 0.5 * (1 - cos(pi * t)), derivative: 0.5 * pi * sin(pi * t)
// Max slope is (pi / 2) * (dz / ramp_length). For dz = 72 m and ramp = 2400 m, max grade = 4.71% (drivable by any truck).
inline void cosine_ramp(double t, double& val, double& dval_dt) {
    t = std::clamp(t, 0.0, 1.0);
    val = 0.5 * (1.0 - std::cos(kPi * t));
    dval_dt = 0.5 * kPi * std::sin(kPi * t);
}

inline BridgeSample sample_bridge(const BridgeSpec& spec, double s) {
    const double L = std::max(1.0, bridge_total_length(spec));
    s = std::clamp(s, 0.0, L);

    const double dx = spec.end_x - spec.start_x;
    const double dy = spec.end_y - spec.start_y;
    const double ux = dx / L;
    const double uy = dy / L;

    const double ramp = std::min(spec.ramp_length, L * 0.45);
    double z = spec.clearance_z;
    double dz_ds = 0.0;

    if (s < ramp) {
        double v = 0.0, dv = 0.0;
        cosine_ramp(s / ramp, v, dv);
        const double dz = spec.clearance_z - spec.start_z;
        z = spec.start_z + dz * v;
        dz_ds = (dz / ramp) * dv;
    } else if (s > L - ramp) {
        double v = 0.0, dv = 0.0;
        cosine_ramp((L - s) / ramp, v, dv);
        const double dz = spec.clearance_z - spec.end_z;
        z = spec.end_z + dz * v;
        dz_ds = -(dz / ramp) * dv;
    }

    BridgeSample out{};
    out.s = s;
    out.x = spec.start_x + ux * s;
    out.y = spec.start_y + uy * s;
    out.z = z;
    out.grade = dz_ds;
    out.pitch_rad = std::atan(dz_ds);
    // GTA heading: 0 rad faces +Y (north), -pi/2 faces +X (east)
    out.yaw_rad = std::atan2(-ux, uy);
    return out;
}

// Projects a world point onto the bridge axis, returning distance along bridge s and lateral distance d_perp.
inline void project_onto_bridge(const BridgeSpec& spec, double x, double y, double& out_s, double& out_perp) {
    const double L = std::max(1.0, bridge_total_length(spec));
    const double ux = (spec.end_x - spec.start_x) / L;
    const double uy = (spec.end_y - spec.start_y) / L;
    const double rx = x - spec.start_x;
    const double ry = y - spec.start_y;
    out_s = rx * ux + ry * uy;
    out_perp = std::abs(-uy * rx + ux * ry);
}

// Computes all deck segment center distances along the bridge.
inline std::vector<BridgeSample> build_deck_segments(const BridgeSpec& spec) {
    const double L = bridge_total_length(spec);
    const double step = std::max(5.0, spec.segment_length);
    const int count = std::max(1, static_cast<int>(std::ceil(L / step)));
    std::vector<BridgeSample> segs;
    segs.reserve(count);
    for (int i = 0; i < count; ++i) {
        const double s = std::min(L, (static_cast<double>(i) + 0.5) * step);
        segs.push_back(sample_bridge(spec, s));
    }
    return segs;
}

// Computes pylon anchor positions along the bridge, ensuring wide spacing over the shipping channel.
inline std::vector<BridgeSample> build_pylon_positions(const BridgeSpec& spec) {
    const double L = bridge_total_length(spec);
    const double step = std::max(100.0, spec.pylon_spacing);
    std::vector<BridgeSample> pylons;
    for (double s = step; s < L - step * 0.5; s += step) {
        pylons.push_back(sample_bridge(spec, s));
    }
    return pylons;
}

// Computes the world spawn origin so that model-local point (local_x_center, 0, local_z_surface)
// lands exactly on (seg.x, seg.y, seg.z) after pitch rotation around local +Y and yaw alignment.
inline Vec3f compute_pivot_compensated_origin(const BridgeSpec& spec, const BridgeSample& seg,
                                              const PivotCompensation& piv) {
    const double L = std::max(1.0, bridge_total_length(spec));
    const double ux = (spec.end_x - spec.start_x) / L;
    const double uy = (spec.end_y - spec.start_y) / L;
    const double cos_p = std::cos(seg.pitch_rad);
    const double sin_p = std::sin(seg.pitch_rad);
    const double shift_s = -(piv.local_x_center * cos_p - piv.local_z_surface * sin_p);
    const double shift_z = -(piv.local_x_center * sin_p + piv.local_z_surface * cos_p);
    return {
        static_cast<float>(seg.x + ux * shift_s),
        static_cast<float>(seg.y + uy * shift_s),
        static_cast<float>(seg.z + shift_z),
    };
}

} // namespace obridge
