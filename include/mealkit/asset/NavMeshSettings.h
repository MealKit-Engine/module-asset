#pragma once

#include "mealkit/core/Reflect.h"

// How a navmesh is baked. Apart from asset/NavMeshBake.h so the project settings (`navmesh.*` lines of mealkit.project, game/ProjectSettings.h)
// can hold it without the runtime mesh.
namespace mealkit::asset {

MEALKIT_STRUCT(NavMeshBakeSettings) {
    MEALKIT_FIELD(f32, cellSize, 0.3f, "Voxel size on the ground (m); rounded to whole millimeters");
    MEALKIT_FIELD(f32, cellHeight, 0.2f, "Voxel height (m); rounded to whole millimeters");
    MEALKIT_FIELD(f32, agentHeight, 1.8f, "Agent height: headroom needed (m)");
    MEALKIT_FIELD(f32, agentRadius, 0.45f, "Agent radius: distance kept from walls and edges (m)");
    MEALKIT_FIELD(f32, stepHeight, 0.4f, "Highest step an agent climbs (m)");
    MEALKIT_FIELD(f32, maxSlope, 50.0f, "Steepest walkable floor (degrees; the movers' move.maxSlope)");
    MEALKIT_FIELD(f32, minRegionSize, 8.0f, "Smallest isolated floor kept (cells per side)");
    MEALKIT_FIELD(f32, mergeRegionSize, 20.0f, "Regions smaller than this (cells per side) are merged into a neighbor");
    MEALKIT_FIELD(f32, maxEdgeLength, 12.0f, "Longest polygon edge along the border (m); 0 = unlimited");
    MEALKIT_FIELD(f32, maxSimplifyError, 1.3f, "How far the border may move from the voxels when simplified (cells)");
    MEALKIT_FIELD(f32, maxHeightError, 0.5f, "How far the mesh may be above or below the floor (m); hills get smaller polygons (0: no limit)");
};

} // namespace mealkit::asset
