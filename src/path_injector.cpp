#include "path_injector.hpp"
#include "boundary_patch.hpp"

#include <windows.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace obridge {
namespace {

constexpr uintptr_t kPathFindRva = 0x0A9E88C0;
constexpr uintptr_t kRegionsOffset = 0x000C30;
constexpr uintptr_t kRegionSlotOffset = 0x12B548;
constexpr uint32_t kMaxRegions = 4800;

#pragma pack(push, 1)
struct EnginePathNode {
    float x, y, z;          // +0x00
    uint32_t flags;         // +0x0C (0x00001000)
    uint32_t pad10;         // +0x10
    uint16_t region_idx;    // +0x14
    uint8_t pad16[10];      // +0x16..+0x1F
    uint32_t street_hash;   // +0x20
    uint16_t speed_fp16;    // +0x24 (0x4478)
    uint16_t first_link;    // +0x26
    uint8_t pad28[3];       // +0x28..+0x2A
    uint8_t node_type;      // +0x2B (5=highway, 10=street)
    uint8_t link_count;     // +0x2C
    uint8_t density;        // +0x2D
    uint8_t special;        // +0x2E (0xFF)
    uint8_t pad2F;          // +0x2F
    uint32_t road_flags;    // +0x30
};
static_assert(sizeof(EnginePathNode) == 0x34, "EnginePathNode must be 0x34 bytes");

struct EnginePathLink {
    uint32_t src_node_id;   // +0x00 (regionIdx | (nodeIdx << 16))
    uint32_t dst_node_id;   // +0x04
    float cost_or_len;      // +0x08 (< 3.0f for GPS allowed)
    uint32_t pad0C;         // +0x0C
    uint32_t pad10;         // +0x10
    uint32_t link_flags;    // +0x14 (0x00000448)
    uint16_t pad18;         // +0x18
    uint8_t lanes_bwd;      // +0x1A
    uint8_t lanes_fwd;      // +0x1B
    uint32_t tail_flags;    // +0x1C (0x0D430007)
};
static_assert(sizeof(EnginePathLink) == 0x20, "EnginePathLink must be 0x20 bytes");

struct EnginePathRegion {
    EnginePathNode* nodes;      // +0x00
    uint16_t node_count;        // +0x08
    uint16_t node_cap;          // +0x0A
    uint32_t pad0C;             // +0x0C
    EnginePathLink* links;      // +0x10
    uint16_t link_count;        // +0x18
    uint16_t link_cap;          // +0x1A
    uint32_t pad1C;             // +0x1C
    void* junctions;            // +0x20
    uint16_t junc_count;        // +0x28
    uint16_t junc_cap;          // +0x2A
    uint32_t pad2C;             // +0x2C
    void* junc_refs;            // +0x30
    uint16_t jref_count;        // +0x38
    uint16_t jref_cap;          // +0x3A
    uint32_t pad3C;             // +0x3C
    void* aux_nodes;            // +0x40
    uint16_t aux_count;         // +0x48
    uint16_t aux_cap;           // +0x4A
    uint32_t pad4C;             // +0x4C
    void* extra;                // +0x50
    uint16_t extra_count;       // +0x58
    uint16_t extra_cap;         // +0x5A
    uint32_t pad5C;             // +0x5C
    uint8_t flags60[16];        // +0x60..+0x6F
};
static_assert(sizeof(EnginePathRegion) == 0x70, "EnginePathRegion must be 0x70 bytes");

struct DiskNode {
    float x, y, z;
    uint32_t street_hash;
    uint16_t first_link;
    uint8_t link_count;
    uint8_t node_type;
};
static_assert(sizeof(DiskNode) == 20, "DiskNode size mismatch");

struct DiskLink {
    uint16_t dst_region;
    uint16_t dst_node;
    float length;
    uint8_t lanes_fwd;
    uint8_t lanes_bwd;
    uint16_t pad;
};
static_assert(sizeof(DiskLink) == 12, "DiskLink size mismatch");
#pragma pack(pop)

struct OwnedRegion {
    uint16_t region_idx = 0;
    uint32_t orig_slot = 0;
    uintptr_t seen = 0;
    EnginePathRegion header{};
    std::vector<EnginePathNode> nodes;
    std::vector<EnginePathLink> links;
};

std::vector<OwnedRegion*> g_owned;
uintptr_t g_pf_ptr = 0;
bool g_active = false;

bool seh_read(uintptr_t addr, void* out, size_t n) {
    if (addr < 0x10000) return false;
    __try { std::memcpy(out, reinterpret_cast<const void*>(addr), n); return true; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool seh_write(uintptr_t addr, const void* src, size_t n) {
    if (addr < 0x10000) return false;
    __try { std::memcpy(reinterpret_cast<void*>(addr), src, n); return true; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

// How many regions stand now, and for how many the game has a file.
void log_slots(LogFn log, uintptr_t pf) {
    uint32_t kinds[2] = {};
    uint32_t stand = 0;
    for (uint32_t i = 0; i < kMaxRegions; ++i) {
        uintptr_t p = 0;
        uint32_t slot = 0;
        if (!seh_read(pf + kRegionsOffset + static_cast<uintptr_t>(i) * 8, &p, 8) ||
            !seh_read(pf + kRegionSlotOffset + static_cast<uintptr_t>(i) * 4, &slot, 4)) return;
        if (p) ++stand;
        ++kinds[path_region_has_file(slot) ? 1 : 0];
    }
    log("path-injector: %u of %u regions stand, the game has files for %u", stand, kMaxRegions, kinds[1]);
}

} // namespace

bool path_injector_apply(LogFn log, const std::wstring& bin_path) {
    if (g_active) return true;
    uint8_t* base = find_game_base();
    if (!base) return false;

    uintptr_t pf = 0;
    if (!seh_read(reinterpret_cast<uintptr_t>(base + kPathFindRva), &pf, sizeof(pf)) || pf < 0x10000) {
        return false;
    }

    // Ensure base-map path regions have initialized before we inject into empty add-on slots
    bool any_stock = false;
    for (uint32_t i = 0; i < kMaxRegions; ++i) {
        uintptr_t p = 0;
        if (seh_read(pf + kRegionsOffset + static_cast<uintptr_t>(i) * 8, &p, 8) && p >= 0x10000) {
            any_stock = true;
            break;
        }
    }
    if (!any_stock) return false;

    std::ifstream in(bin_path, std::ios::binary);
    if (!in) {
        if (log) log("path-injector: no path region file found (skipping)");
        g_active = true;
        return true;
    }

    char magic[4] = {};
    uint32_t version = 0, region_count = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&region_count), 4);
    if (!in || std::memcmp(magic, "OBPR", 4) != 0 || version != 1 || region_count > kMaxRegions) {
        if (log) log("path-injector: invalid OBPR header");
        g_active = true;
        return false;
    }

    g_pf_ptr = pf;
    if (log) log_slots(log, pf);
    uint32_t installed = 0;
    size_t total_nodes = 0, total_links = 0;

    struct DiskRegion {
        uint16_t ridx = 0;
        std::vector<DiskNode> nodes;
        std::vector<DiskLink> links;
    };
    std::vector<DiskRegion> disk(region_count);
    std::vector<uint16_t> wanted;
    for (auto& d : disk) {
        uint16_t n_nodes = 0;
        uint32_t n_links = 0;
        in.read(reinterpret_cast<char*>(&d.ridx), 2);
        in.read(reinterpret_cast<char*>(&n_nodes), 2);
        in.read(reinterpret_cast<char*>(&n_links), 4);
        if (!in || d.ridx >= kMaxRegions || n_links > 65535) {
            if (log) log("path-injector: damaged path region file, nothing installed");
            g_active = true;
            return false;
        }
        d.nodes.resize(n_nodes);
        d.links.resize(n_links);
        if (n_nodes) in.read(reinterpret_cast<char*>(d.nodes.data()), n_nodes * sizeof(DiskNode));
        if (n_links) in.read(reinterpret_cast<char*>(d.links.data()), n_links * sizeof(DiskLink));
        wanted.push_back(d.ridx);
    }

    std::vector<uint8_t> free_slots(kMaxRegions, 0);
    for (uint32_t i = 0; i < kMaxRegions; ++i) {
        uintptr_t p = 0;
        uint32_t slot = 0;
        free_slots[i] = seh_read(pf + kRegionsOffset + static_cast<uintptr_t>(i) * 8, &p, 8) &&
                        seh_read(pf + kRegionSlotOffset + static_cast<uintptr_t>(i) * 4, &slot, 4) &&
                        !p && !path_region_has_file(slot);
    }
    const std::vector<uint16_t> number = path_region_numbers(wanted, free_slots);
    if (!in || number.empty()) {
        if (log) log("path-injector: path region file cut short or no free regions, nothing installed");
        g_active = true;
        return false;
    }
    uint32_t moved = 0;

    for (const auto& d : disk) {
        const uint16_t ridx = number[d.ridx];
        const uint16_t n_nodes = static_cast<uint16_t>(d.nodes.size());
        const uint32_t n_links = static_cast<uint32_t>(d.links.size());
        const auto& dnodes = d.nodes;
        const auto& dlinks = d.links;
        if (ridx != d.ridx) ++moved;

        auto* own = new OwnedRegion();
        own->region_idx = ridx;
        seh_read(pf + kRegionSlotOffset + static_cast<uintptr_t>(ridx) * 4, &own->orig_slot, 4);
        own->nodes.resize(n_nodes);
        own->links.resize(n_links);

        for (uint16_t i = 0; i < n_nodes; ++i) {
            auto& en = own->nodes[i];
            std::memset(&en, 0, sizeof(en));
            en.x = dnodes[i].x;
            en.y = dnodes[i].y;
            en.z = dnodes[i].z;
            en.flags = 0x00001000u;
            en.region_idx = ridx;
            en.street_hash = dnodes[i].street_hash;
            en.speed_fp16 = 0x4478u;
            en.first_link = dnodes[i].first_link;
            en.node_type = dnodes[i].node_type;
            en.link_count = dnodes[i].link_count;
            en.density = 0;
            en.special = 0xFF;
            en.road_flags = 0;

            const uint32_t src_id = static_cast<uint32_t>(ridx) | (static_cast<uint32_t>(i) << 16);
            for (uint8_t k = 0; k < dnodes[i].link_count; ++k) {
                const uint32_t li = static_cast<uint32_t>(dnodes[i].first_link) + k;
                if (li >= n_links) break;
                if (dlinks[li].dst_region >= kMaxRegions || number[dlinks[li].dst_region] == kNoRegion) {
                    en.link_count = k; // the rest of this node's links stay out
                    break;
                }
                auto& el = own->links[li];
                std::memset(&el, 0, sizeof(el));
                el.src_node_id = src_id;
                el.dst_node_id = static_cast<uint32_t>(number[dlinks[li].dst_region]) |
                                 (static_cast<uint32_t>(dlinks[li].dst_node) << 16);
                el.cost_or_len = 1.5f; // < 3.0f so GPS routing is enabled on every road link
                el.link_flags = 0x00000448u;
                el.lanes_bwd = dlinks[li].lanes_bwd ? dlinks[li].lanes_bwd : 1;
                el.lanes_fwd = dlinks[li].lanes_fwd ? dlinks[li].lanes_fwd : 1;
                el.tail_flags = 0x0D430007u;
            }
        }

        std::memset(&own->header, 0, sizeof(own->header));
        own->header.nodes = own->nodes.empty() ? nullptr : own->nodes.data();
        own->header.node_count = n_nodes;
        own->header.node_cap = n_nodes;
        own->header.links = own->links.empty() ? nullptr : own->links.data();
        own->header.link_count = static_cast<uint16_t>(n_links > 65535 ? 65535 : n_links);
        own->header.link_cap = own->header.link_count;

        const uintptr_t hdr_ptr = reinterpret_cast<uintptr_t>(&own->header);
        const uint32_t valid_slot = 0x01C00000u | (ridx & 0xFFFFu);
        seh_write(pf + kRegionsOffset + static_cast<uintptr_t>(ridx) * 8, &hdr_ptr, 8);
        seh_write(pf + kRegionSlotOffset + static_cast<uintptr_t>(ridx) * 4, &valid_slot, 4);

        own->seen = hdr_ptr;
        g_owned.push_back(own);
        ++installed;
        total_nodes += n_nodes;
        total_links += n_links;
    }

    // Stitch east bridgehead add-on node to nearest loaded stock road node (if present)
    // so GPS routing can cross from the bridge onto the base map seamlessly.
    constexpr float kBridgeEastX = -6617.0f;
    constexpr float kBridgeEastY = 5334.0f;
    OwnedRegion* bridge_reg = nullptr;
    uint16_t bridge_ni = 0;
    float best_bridge_d2 = 400.0f * 400.0f;
    for (auto* own : g_owned) {
        for (uint16_t i = 0; i < own->nodes.size(); ++i) {
            const float dx = own->nodes[i].x - kBridgeEastX;
            const float dy = own->nodes[i].y - kBridgeEastY;
            const float d2 = dx * dx + dy * dy;
            if (d2 < best_bridge_d2) {
                best_bridge_d2 = d2;
                bridge_reg = own;
                bridge_ni = i;
            }
        }
    }

    if (bridge_reg) {
        const auto& bn = bridge_reg->nodes[bridge_ni];
        const int bcol = static_cast<int>(std::floor(bn.x / 512.0f + 30.0f));
        const int brow = static_cast<int>(std::floor(bn.y / 512.0f + 40.0f));
        uint16_t best_sr = 0, best_sn = 0;
        float best_sd2 = 600.0f * 600.0f;
        bool found_stock = false;
        for (int dr = -2; dr <= 2; ++dr) {
            for (int dc = -2; dc <= 2; ++dc) {
                const int r = brow + dr;
                const int c = bcol + dc;
                if (r < 0 || r >= 80 || c < 0 || c >= 60) continue;
                const uint32_t sr = static_cast<uint32_t>(r * 60 + c);
                bool is_ours = false;
                for (auto* own : g_owned) {
                    if (own->region_idx == sr) { is_ours = true; break; }
                }
                if (is_ours) continue;
                uintptr_t rp = 0;
                if (!seh_read(pf + kRegionsOffset + static_cast<uintptr_t>(sr) * 8, &rp, 8) || rp < 0x10000) continue;
                EnginePathRegion reg{};
                if (!seh_read(rp, &reg, sizeof(reg)) || !reg.nodes || reg.node_count == 0 || reg.node_count > 4096) continue;
                for (uint16_t ni = 0; ni < reg.node_count; ++ni) {
                    EnginePathNode sn{};
                    if (!seh_read(reinterpret_cast<uintptr_t>(reg.nodes) + static_cast<uintptr_t>(ni) * sizeof(EnginePathNode), &sn, sizeof(sn))) break;
                    const float dx = sn.x - bn.x;
                    const float dy = sn.y - bn.y;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best_sd2) {
                        best_sd2 = d2;
                        best_sr = static_cast<uint16_t>(sr);
                        best_sn = ni;
                        found_stock = true;
                    }
                }
            }
        }
        if (found_stock && bridge_reg->links.size() < 65500) {
            // Append contiguous link block for bridge_ni (existing links + new seam link)
            auto& en = bridge_reg->nodes[bridge_ni];
            const uint16_t new_first = static_cast<uint16_t>(bridge_reg->links.size());
            const uint8_t old_cnt = en.link_count;
            for (uint8_t k = 0; k < old_cnt; ++k) {
                bridge_reg->links.push_back(bridge_reg->links[en.first_link + k]);
            }
            EnginePathLink seam{};
            std::memset(&seam, 0, sizeof(seam));
            seam.src_node_id = static_cast<uint32_t>(bridge_reg->region_idx) | (static_cast<uint32_t>(bridge_ni) << 16);
            seam.dst_node_id = static_cast<uint32_t>(best_sr) | (static_cast<uint32_t>(best_sn) << 16);
            seam.cost_or_len = 1.5f;
            seam.link_flags = 0x00000448u;
            seam.lanes_bwd = 2;
            seam.lanes_fwd = 2;
            seam.tail_flags = 0x0D430007u;
            bridge_reg->links.push_back(seam);
            en.first_link = new_first;
            en.link_count = static_cast<uint8_t>(old_cnt + 1);
            bridge_reg->header.links = bridge_reg->links.data();
            bridge_reg->header.link_count = static_cast<uint16_t>(bridge_reg->links.size());
            bridge_reg->header.link_cap = bridge_reg->header.link_count;
            ++total_links;
            if (log) {
                log("path-injector: stitched east bridgehead (r=%u n=%u) -> base road (r=%u n=%u, dist=%.1fm)",
                    bridge_reg->region_idx, bridge_ni, best_sr, best_sn, std::sqrt(best_sd2));
            }
        }
    }

    g_active = true;
    if (log) {
        log("path-injector: installed %u add-on road regions (%zu nodes, %zu links) into CPathFind, %u of them under a free number",
            installed, total_nodes, total_links, moved);
    }
    return true;
}

void path_injector_restore(LogFn log) {
    if (!g_owned.empty() && g_pf_ptr >= 0x10000) {
        const uintptr_t zero_ptr = 0;
        for (auto* own : g_owned) {
            // A region that the game has filled itself since then is not ours to empty.
            uintptr_t p = 0;
            if (!seh_read(g_pf_ptr + kRegionsOffset + static_cast<uintptr_t>(own->region_idx) * 8, &p, 8) ||
                p != reinterpret_cast<uintptr_t>(&own->header)) continue;
            seh_write(g_pf_ptr + kRegionsOffset + static_cast<uintptr_t>(own->region_idx) * 8, &zero_ptr, 8);
            seh_write(g_pf_ptr + kRegionSlotOffset + static_cast<uintptr_t>(own->region_idx) * 4, &own->orig_slot, 4);
        }
        for (auto* own : g_owned) delete own;
        if (log) log("path-injector: restored %zu CPathFind slots cleanly", g_owned.size());
    }
    g_owned.clear();
    g_active = false;
}

void path_injector_watch(LogFn log) {
    if (!g_active || g_pf_ptr < 0x10000 || !log) return;
    for (auto* own : g_owned) {
        uintptr_t p = 0;
        if (!seh_read(g_pf_ptr + kRegionsOffset + static_cast<uintptr_t>(own->region_idx) * 8, &p, 8)) return;
        if (p == own->seen) continue;
        own->seen = p;
        EnginePathRegion reg{};
        const bool ours = p == reinterpret_cast<uintptr_t>(&own->header);
        if (p && !ours) seh_read(p, &reg, sizeof(reg));
        log("path-injector: region %u is now %s (%u nodes, ours has %zu)", own->region_idx,
            ours ? "ours" : p ? "the game's own" : "empty", ours ? own->header.node_count : reg.node_count, own->nodes.size());
    }
}

bool path_injector_active() {
    return g_active;
}

} // namespace obridge
