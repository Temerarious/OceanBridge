#include "population_shifter.hpp"

#include "loader_bridge.hpp"

namespace obridge {

void PopulationShifter::init(LogFn log) {
    log_ = log;
    state_ = {};
    last_logged_zone_ = MapZone::Leonida;
    cleared_on_island2_ = false;
}

const char* PopulationShifter::zone_name(MapZone z) {
    switch (z) {
        case MapZone::Leonida:       return "Leonida";
        case MapZone::OceanCorridor: return "OceanCorridor";
        case MapZone::SecondIsland:  return "SecondIsland";
        default:                     return "Unknown";
    }
}

void PopulationShifter::tick(const Vec3f& player_pos) {
    state_ = compute_population_shift(player_pos.x, player_pos.y);

    // Only throttle base-map ambient spawns once the player leaves the Leonida coast
    if (state_.zone != MapZone::Leonida) {
        native_set_ped_density_multiplier(state_.leonida_density);
        native_set_scenario_ped_density_multiplier(state_.leonida_density);
        native_set_vehicle_density_multiplier(state_.leonida_density);
        native_set_parked_vehicle_density_multiplier(state_.leonida_density);
    }

    if (state_.zone == MapZone::SecondIsland && !cleared_on_island2_) {
        // Free residual Leonida ambient pool slots once player arrives on Island 2
        native_clear_ambient_vehicle_population();
        native_clear_all_ped_population();
        cleared_on_island2_ = true;
    } else if (state_.zone == MapZone::Leonida) {
        cleared_on_island2_ = false;
    }

    if (state_.zone != last_logged_zone_) {
        if (log_) {
            log_("pop-shift: zone %s -> %s (x=%.1f, leonida_density=%.2f, island2_budget=%.2f)",
                 zone_name(last_logged_zone_), zone_name(state_.zone),
                 player_pos.x, state_.leonida_density, state_.island2_density);
        }
        last_logged_zone_ = state_.zone;
    }
}

} // namespace obridge
