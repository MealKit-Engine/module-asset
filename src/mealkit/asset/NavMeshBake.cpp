// Vendored copy of module-asset; change it in that repo (tools\module.ps1 update), not here.
// Navmesh bake (asset/NavMeshBake.h): only in builds with MEALKIT_ASSET_IMPORT; the shipping exe links no Recast.
#include "mealkit/asset/NavMeshBake.h"

#include "mealkit/asset/Cooked.h" // MEALKIT_ASSET_IMPORT

#if MEALKIT_ASSET_IMPORT

#include <Recast.h>

#include <algorithm>
#include <cmath>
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
    rcFilterLedgeSpans(&ctx, cfg.walkableHeight, cfg.walkableClimb, *hf.p);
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
    std::vector<u8> counts;
    std::vector<u32> idx;
    const int nvp = pm.p->nvp;
    for (int p = 0; p < pm.p->npolys; ++p) {
        const unsigned short* poly = &pm.p->polys[static_cast<size_t>(p) * 2 * nvp];
        u8 n = 0;
        for (int j = 0; j < nvp && poly[j] != RC_MESH_NULL_IDX; ++j, ++n) idx.push_back(poly[j]);
        counts.push_back(n);
    }
    return out.init(std::move(mv), counts, std::move(idx));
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
