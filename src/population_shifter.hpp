#pragma once

#include "bridge_math.hpp"
#include "boundary_patch.hpp"

#include <algorithm>

namespace obridge {

enum class MapZone {
    Leonida = 0,
    OceanCorridor,
    SecondIsland,
};

struct PopulationShiftState {
    MapZone zone = MapZone::Leonida;
    float leonida_density = 1.0f; // [0..1] base-map ambient ped/vehicle multiplier
    float island2_density = 0.0f; // [0..1] second-island population budget share
};

// Metres from a point to GTA V's land, taken as two boxes: the city, and everything north of it. 0 inside.
inline double island_distance(double x, double y) {
    constexpr double box[2][4] = {{-14272.0, 5480.0, -9200.0, 9500.0}, {-14300.0, 8900.0, -6700.0, 16312.0}};
    double best = 1e9;
    for (const auto& b : box) {
        const double dx = std::max({b[0] - x, 0.0, x - b[2]});
        const double dy = std::max({b[1] - y, 0.0, y - b[3]});
        best = std::min(best, std::hypot(dx, dy));
    }
    return best;
}

// Pure computation (unit-tested offline): shifts the population budget from Leonida to the
// island over the open water between them, so both maps share one resource budget.
inline PopulationShiftState compute_population_shift(double x, double y, double far_m = 900.0, double near_m = 100.0) {
    PopulationShiftState st{};
    const double t = std::clamp((far_m - island_distance(x, y)) / (far_m - near_m), 0.0, 1.0);
    st.zone = t <= 0.0 ? MapZone::Leonida : t >= 1.0 ? MapZone::SecondIsland : MapZone::OceanCorridor;
    st.leonida_density = static_cast<float>(1.0 - t);
    st.island2_density = static_cast<float>(t);
    return st;
}

class PopulationShifter {
public:
    void init(LogFn log);
    void tick(const Vec3f& player_pos);
    const PopulationShiftState& state() const { return state_; }
    static const char* zone_name(MapZone z);

private:
    LogFn log_ = nullptr;
    PopulationShiftState state_{};
    MapZone last_logged_zone_ = MapZone::Leonida;
    bool cleared_on_island2_ = false;
};

} // namespace obridge
