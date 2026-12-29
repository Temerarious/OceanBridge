#pragma once

#include "bridge_math.hpp"
#include "boundary_patch.hpp"
#include "loader_bridge.hpp"

#include <vector>

namespace obridge {

// Streams a solid, architecturally grounded Second Island Arrival Plaza & Marina Hub
// at the eastern terminus of the ocean bridge (X >= 9000, well past Leonida's +4712 water border)
// so players arrive onto a walkable/drivable island platform ready for custom RAGE map extensions.
class IslandHubStreamer {
public:
    void init(LogFn log, Vec3f anchor);
    void tick(const Vec3f& player_pos);
    void shutdown();

    size_t active_object_count() const { return handles_.size(); }

private:
    void spawn_hub();
    void despawn_hub();

    LogFn log_ = nullptr;
    Vec3f anchor_{9000.0f, -2300.0f, 6.0f};
    std::vector<EntityHandle> handles_;
    bool models_requested_ = false;
    bool spawned_ = false;
};

} // namespace obridge
