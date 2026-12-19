#pragma once

#include "mealkit/core/Reflect.h"
#include "mealkit/sim/NavMesh.h"

// Navmesh bake (docs/ROADMAP.md #16): Recast turns a triangle soup of static level geometry into polygons, and the result is stored as a
// sim::NavMesh in integer millimeters. Recast runs only here, at bake time in a build with MEALKIT_ASSET_IMPORT (editor, dev builds,
// headless); the shipping exe has no Recast and reads the baked bytes (NavMesh::deserialize). The simulation never calls it.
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
};

// triangles: 3 corners per triangle in meters, front faces wound so cross(b - a, c - a) points out (the convention of
// physics::PhysicsWorld::createMesh and Model::collisionTriangles). Returns false, leaving out empty, when there is nothing walkable, the
// settings are unusable, the area is larger than the mesh's coordinate limit (sim::NavMesh::kMaxCoord) or Recast fails. Same input and
// settings give the same mesh on every run of the same build; the baked bytes are the content that ships, so other platforms never re-bake.
bool bakeNavMesh(const Vec3* triangles, u32 triangleCount, const NavMeshBakeSettings& settings, sim::NavMesh& out);

} // namespace mealkit::asset
