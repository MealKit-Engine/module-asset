#pragma once

#include "mealkit/asset/NavMeshSettings.h"
#include "mealkit/sim/NavMesh.h"

// Navmesh bake (docs/ROADMAP.md #16): Recast turns a triangle soup of static level geometry into polygons, and the result is stored as a
// sim::NavMesh in integer millimeters. Recast runs only here, at bake time in a build with MEALKIT_ASSET_IMPORT (editor, dev builds,
// headless); the shipping exe has no Recast and reads the baked bytes (NavMesh::deserialize). The simulation never calls it.
namespace mealkit::asset {

// triangles: 3 corners per triangle in meters, front faces wound so cross(b - a, c - a) points out (the convention of
// physics::PhysicsWorld::createMesh and Model::collisionTriangles). Returns false, leaving out empty, when there is nothing walkable, the
// settings are unusable, the area is larger than the mesh's coordinate limit (sim::NavMesh::kMaxCoord) or Recast fails. Same input and
// settings give the same mesh on every run of the same build; the baked bytes are the content that ships, so other platforms never re-bake.
bool bakeNavMesh(const Vec3* triangles, u32 triangleCount, const NavMeshBakeSettings& settings, sim::NavMesh& out);

} // namespace mealkit::asset
