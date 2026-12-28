// Navmesh bake (asset/NavMeshBake.h): only in builds with MEALKIT_ASSET_IMPORT; the shipping exe links no Recast.
#include "mealkit/asset/NavMeshBake.h"

#include "mealkit/asset/Cooked.h" // MEALKIT_ASSET_IMPORT

#if MEALKIT_ASSET_IMPORT

#include <Recast.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

namespace mealkit::asset {
namespace {

template <class T, void (*Free)(T*)>
struct Owned {
    T* p = nullptr;
    explicit Owned(T* v) : p(v) {}
    ~Owned() { if (p) Free(p); }
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
};

// Recast's polygons follow the outline of the floor, not its heights: over a hill they are flat and meters off. This splits edges at their
// middle, the new corner on the floor, until every polygon is within the allowed error. An edge is split in both polygons that share it, so
// they stay linked. Whole millimeters throughout
class HeightRefiner {
public:
    HeightRefiner(const rcCompactHeightfield& field, sim::NavVert origin, i32 cellMm, i32 heightMm)
        : m_field(field), m_origin(origin), m_cell(cellMm), m_height(heightMm) {}

    struct Poly {
        std::vector<u32> corners; // same winding for all
        u32 region = 0;
    };
    std::vector<sim::NavVert> verts;
    std::vector<Poly> polys;

    void run(i32 maxError, i32 minEdge) {
        for (u32 p = 0; p < polys.size(); ++p) link(p);
        for (u32 p = 0; p < polys.size() && polys.size() < kMaxPolys; ++p) // new polygons are appended and get their turn
            while (error(polys[p]) > maxError) {
                if (!triangulate(p)) break;
                u32 longest = 0;
                i64 best = -1;
                for (u32 e = 0; e < 3; ++e) {
                    const i64 d = flat2(corner(p, e), corner(p, e + 1));
                    if (d > best) best = d, longest = e;
                }
                if (best < static_cast<i64>(minEdge) * minEdge * 4) break;
                if (!split(polys[p].corners[longest], polys[p].corners[(longest + 1) % 3], polys[p].region)) break;
            }
    }

private:
    static constexpr size_t kMaxPolys = 1u << 18;
    using Edge = std::pair<u32, u32>;

    const sim::NavVert& corner(u32 p, u32 e) const { return verts[polys[p].corners[e % polys[p].corners.size()]]; }
    static Edge edge(u32 a, u32 b) { return a < b ? Edge{a, b} : Edge{b, a}; }
    static i64 flat2(const sim::NavVert& a, const sim::NavVert& b) {
        const i64 dx = a.x - b.x, dz = a.z - b.z;
        return dx * dx + dz * dz;
    }

    void link(u32 p) {
        const std::vector<u32>& c = polys[p].corners;
        for (size_t e = 0; e < c.size(); ++e) m_users[edge(c[e], c[(e + 1) % c.size()])].push_back(p);
    }
    void unlink(u32 p) {
        const std::vector<u32>& c = polys[p].corners;
        for (size_t e = 0; e < c.size(); ++e) std::erase(m_users[edge(c[e], c[(e + 1) % c.size()])], p);
    }
    void replace(u32 p, std::vector<std::vector<u32>> parts) {
        unlink(p);
        const u32 region = polys[p].region;
        polys[p].corners = std::move(parts[0]);
        link(p);
        for (size_t i = 1; i < parts.size(); ++i) {
            polys.push_back({std::move(parts[i]), region});
            link(static_cast<u32>(polys.size()) - 1);
        }
    }
    // Cuts the polygon into triangles around the first corner that gives none without area (corners in a line). False: there is no such corner
    bool triangulate(u32 p) {
        const std::vector<u32> c = polys[p].corners;
        if (c.size() == 3) return true;
        for (size_t first = 0; first < c.size(); ++first) {
            std::vector<std::vector<u32>> parts;
            for (size_t i = 1; i + 1 < c.size(); ++i) {
                const u32 a = c[first], b = c[(first + i) % c.size()], d = c[(first + i + 1) % c.size()];
                if (sim::navCross(verts[a], verts[b], verts[d]) != 0) parts.push_back({a, b, d});
            }
            if (parts.size() + 2 != c.size()) continue;
            replace(p, std::move(parts));
            return true;
        }
        return false;
    }
    bool split(u32 a, u32 b, u32 region) {
        const std::vector<u32> around = m_users[edge(a, b)];
        for (u32 p : around)
            if (!triangulate(p)) return false;
        const std::vector<u32> users = m_users[edge(a, b)]; // the triangles that got the edge
        const sim::NavVert &va = verts[a], &vb = verts[b];
        sim::NavVert m{va.x + (vb.x - va.x) / 2, va.y + (vb.y - va.y) / 2, va.z + (vb.z - va.z) / 2};
        i32 y;
        bool found = floor(m.x, m.z, region, y);
        for (size_t i = 0; i < users.size() && !found; ++i) found = floor(m.x, m.z, polys[users[i]].region, y);
        if (found) m.y = y;
        const u32 mid = static_cast<u32>(verts.size());
        verts.push_back(m);
        for (u32 p : users) {
            const std::vector<u32>& c = polys[p].corners;
            size_t e = 0;
            while (edge(c[e], c[(e + 1) % c.size()]) != edge(a, b)) ++e;
            const u32 from = c[e], to = c[(e + 1) % 3], apex = c[(e + 2) % 3];
            replace(p, {{from, mid, apex}, {mid, to, apex}});
        }
        return true;
    }

    // Floor height of a region over the ground cell at (x, z)
    bool floor(i32 x, i32 z, u32 region, i32& y) const {
        const i32 cx = (x - m_origin.x) / m_cell, cz = (z - m_origin.z) / m_cell;
        if (x < m_origin.x || z < m_origin.z || cx >= m_field.width || cz >= m_field.height) return false;
        const rcCompactCell& cell = m_field.cells[cx + cz * m_field.width];
        for (u32 i = cell.index; i < cell.index + cell.count; ++i)
            if (m_field.spans[i].reg == region) return y = m_origin.y + static_cast<i32>(m_field.spans[i].y) * m_height, true;
        return false;
    }

    // Largest height difference between the polygon and its region's floor, over the middles of the cells inside
    i32 error(const Poly& p) const {
        const std::vector<u32>& c = p.corners;
        i32 minX = verts[c[0]].x, maxX = minX, minZ = verts[c[0]].z, maxZ = minZ, worst = 0;
        for (u32 i : c) {
            minX = std::min(minX, verts[i].x), maxX = std::max(maxX, verts[i].x);
            minZ = std::min(minZ, verts[i].z), maxZ = std::max(maxZ, verts[i].z);
        }
        const auto middle = [&](i32 v, i32 origin) { return origin + (v - origin) / m_cell * m_cell + m_cell / 2; };
        for (i32 z = middle(minZ, m_origin.z); z <= maxZ; z += m_cell)
            for (i32 x = middle(minX, m_origin.x); x <= maxX; x += m_cell) {
                i32 y, floorY;
                if (heightAt(c, x, z, y) && floor(x, z, p.region, floorY)) worst = std::max(worst, std::abs(y - floorY));
            }
        return worst;
    }
    bool heightAt(const std::vector<u32>& c, i32 x, i32 z, i32& y) const { // NavMesh::heightAt for either winding
        const sim::NavVert pt{x, 0, z};
        const sim::NavVert& a = verts[c[0]];
        for (size_t i = 1; i + 1 < c.size(); ++i) {
            const sim::NavVert &b = verts[c[i]], &d = verts[c[i + 1]];
            const i64 area = sim::navCross(a, b, d), s = area < 0 ? -1 : 1;
            const i64 wa = sim::navCross(pt, b, d), wb = sim::navCross(a, pt, d), wd = sim::navCross(a, b, pt);
            if (area == 0 || wa * s < 0 || wb * s < 0 || wd * s < 0) continue;
            y = static_cast<i32>((wa * a.y + wb * b.y + wd * d.y) / area);
            return true;
        }
        return false;
    }

    const rcCompactHeightfield& m_field;
    sim::NavVert m_origin;
    i32 m_cell, m_height;
    std::map<Edge, std::vector<u32>> m_users;
};

} // namespace

bool bakeNavMesh(const Vec3* triangles, u32 triangleCount, const NavMeshBakeSettings& s, sim::NavMesh& out) {
    out = sim::NavMesh{};
    const i32 csMm = sim::navToMm(s.cellSize), chMm = sim::navToMm(s.cellHeight);
    if (!triangles || triangleCount == 0 || triangleCount > (1u << 28) / 3 || csMm < 10 || chMm < 10 || s.agentHeight <= 0.0f ||
        s.agentRadius < 0.0f || s.stepHeight < 0.0f || s.maxSlope <= 0.0f || s.maxSlope >= 90.0f)
        return false;
    const float cs = sim::navToMeters(csMm), ch = sim::navToMeters(chMm); // the exact values the vertices are rebuilt from below

    const int vertCount = static_cast<int>(triangleCount) * 3;
    std::vector<float> verts(static_cast<size_t>(vertCount) * 3);
    std::vector<int> tris(static_cast<size_t>(vertCount));
    for (int i = 0; i < vertCount; ++i) {
        verts[static_cast<size_t>(i) * 3 + 0] = triangles[i].x;
        verts[static_cast<size_t>(i) * 3 + 1] = triangles[i].y;
        verts[static_cast<size_t>(i) * 3 + 2] = triangles[i].z;
        tris[static_cast<size_t>(i)] = i;
    }

    rcConfig cfg{};
    cfg.cs = cs;
    cfg.ch = ch;
    cfg.walkableSlopeAngle = s.maxSlope;
    cfg.walkableHeight = static_cast<int>(std::ceil(s.agentHeight / ch));
    cfg.walkableClimb = static_cast<int>(std::floor(s.stepHeight / ch));
    cfg.walkableRadius = static_cast<int>(std::ceil(s.agentRadius / cs));
    cfg.maxEdgeLen = static_cast<int>(s.maxEdgeLength / cs);
    cfg.maxSimplificationError = s.maxSimplifyError;
    cfg.minRegionArea = static_cast<int>(s.minRegionSize * s.minRegionSize);
    cfg.mergeRegionArea = static_cast<int>(s.mergeRegionSize * s.mergeRegionSize);
    cfg.maxVertsPerPoly = static_cast<int>(sim::NavMesh::kMaxPolyVerts);
    cfg.detailSampleDist = 0.0f;
    cfg.detailSampleMaxError = 0.0f;
    rcCalcBounds(verts.data(), vertCount, cfg.bmin, cfg.bmax);
    rcCalcGridSize(cfg.bmin, cfg.bmax, cfg.cs, &cfg.width, &cfg.height);
    if (cfg.width <= 0 || cfg.height <= 0 || cfg.width > 8192 || cfg.height > 8192) return false;

    rcContext ctx(false);
    Owned<rcHeightfield, rcFreeHeightField> hf(rcAllocHeightfield());
    if (!hf.p || !rcCreateHeightfield(&ctx, *hf.p, cfg.width, cfg.height, cfg.bmin, cfg.bmax, cfg.cs, cfg.ch)) return false;
    std::vector<unsigned char> areas(triangleCount, 0);
    rcMarkWalkableTriangles(&ctx, cfg.walkableSlopeAngle, verts.data(), vertCount, tris.data(), static_cast<int>(triangleCount), areas.data());
    if (!rcRasterizeTriangles(&ctx, verts.data(), vertCount, tris.data(), areas.data(), static_cast<int>(triangleCount), *hf.p, cfg.walkableClimb))
        return false;
    rcFilterLowHangingWalkableObstacles(&ctx, cfg.walkableClimb, *hf.p);
    // Not rcFilterLedgeSpans: it also drops slopes that rise more than a step over two cells (35 degrees with the default sizes), well under
    // maxSlope. A drop still ends the mesh, because floors more than a step apart aren't connected, and the agent radius keeps off it; without
    // a radius the filter is what does
    if (cfg.walkableRadius == 0) rcFilterLedgeSpans(&ctx, cfg.walkableHeight, cfg.walkableClimb, *hf.p);
    rcFilterWalkableLowHeightSpans(&ctx, cfg.walkableHeight, *hf.p);

    Owned<rcCompactHeightfield, rcFreeCompactHeightfield> chf(rcAllocCompactHeightfield());
    if (!chf.p || !rcBuildCompactHeightfield(&ctx, cfg.walkableHeight, cfg.walkableClimb, *hf.p, *chf.p)) return false;
    if (!rcErodeWalkableArea(&ctx, cfg.walkableRadius, *chf.p)) return false;
    if (!rcBuildDistanceField(&ctx, *chf.p)) return false;
    if (!rcBuildRegions(&ctx, *chf.p, 0, cfg.minRegionArea, cfg.mergeRegionArea)) return false;

    Owned<rcContourSet, rcFreeContourSet> cset(rcAllocContourSet());
    if (!cset.p || !rcBuildContours(&ctx, *chf.p, cfg.maxSimplificationError, cfg.maxEdgeLen, *cset.p)) return false;
    if (cset.p->nconts == 0) return false;
    Owned<rcPolyMesh, rcFreePolyMesh> pm(rcAllocPolyMesh());
    if (!pm.p || !rcBuildPolyMesh(&ctx, *cset.p, cfg.maxVertsPerPoly, *pm.p) || pm.p->npolys == 0) return false;

    // Cell coordinates -> whole millimeters: the origin rounded once, then exact integer multiples of the cell size
    const i32 ox = sim::navToMm(pm.p->bmin[0]), oy = sim::navToMm(pm.p->bmin[1]), oz = sim::navToMm(pm.p->bmin[2]);
    std::vector<sim::NavVert> mv(static_cast<size_t>(pm.p->nverts));
    for (int i = 0; i < pm.p->nverts; ++i) {
        const unsigned short* v = &pm.p->verts[i * 3];
        mv[static_cast<size_t>(i)] = {ox + static_cast<i32>(v[0]) * csMm, oy + static_cast<i32>(v[1]) * chMm, oz + static_cast<i32>(v[2]) * csMm};
    }
    HeightRefiner mesh(*chf.p, {ox, oy, oz}, csMm, chMm);
    mesh.verts = std::move(mv);
    const int nvp = pm.p->nvp;
    for (int p = 0; p < pm.p->npolys; ++p) {
        const unsigned short* poly = &pm.p->polys[static_cast<size_t>(p) * 2 * nvp];
        HeightRefiner::Poly corners;
        for (int j = 0; j < nvp && poly[j] != RC_MESH_NULL_IDX; ++j) corners.corners.push_back(poly[j]);
        corners.region = pm.p->regs[p];
        mesh.polys.push_back(std::move(corners));
    }
    if (s.maxHeightError > 0.0f) mesh.run(std::max(sim::navToMm(s.maxHeightError), chMm), csMm * 2);
    std::vector<u8> counts;
    std::vector<u32> idx;
    for (const HeightRefiner::Poly& p : mesh.polys) {
        counts.push_back(static_cast<u8>(p.corners.size()));
        idx.insert(idx.end(), p.corners.begin(), p.corners.end());
    }
    return out.init(std::move(mesh.verts), counts, std::move(idx));
}

} // namespace mealkit::asset

#else

namespace mealkit::asset {

bool bakeNavMesh(const Vec3*, u32, const NavMeshBakeSettings&, sim::NavMesh& out) {
    out = sim::NavMesh{};
    return false; // the shipping exe doesn't bake
}

} // namespace mealkit::asset

#endif // MEALKIT_ASSET_IMPORT
