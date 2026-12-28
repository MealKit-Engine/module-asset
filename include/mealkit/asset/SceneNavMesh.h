#pragma once

#include "mealkit/asset/NavMeshSettings.h"
#include "mealkit/sim/NavMesh.h"

#include <string>
#include <vector>

namespace mealkit::physics {
class PhysicsWorld;
}
namespace mealkit::scene {
struct Scene;
}

// A scene's navmesh as a project file (docs/CODING_MODEL.md "Pathfinding"): assets/navmesh/<scene name>.navmesh, written by the editor's
// "Bake Navigation Mesh" (`<game>_headless --bake-navmesh`) from the static collision the game's own match start puts into its PhysicsWorld, and
// read at match start:
//   if (!asset::loadSceneNavMesh(scene, physics, nav)) { ... }   // after the static bodies are made; no file: keep to a NavGrid
// The file is content: whole numbers, the same bytes on every PC, and part of the content hash (game/GameData.h) when there is one. No
// platform bakes its own.
namespace mealkit::asset {

inline constexpr const char* kNavMeshFolder = "navmesh"; // kind folder under assets, files are <scene name>.navmesh

struct NavMeshFile {
    u64 geometry = 0; // navMeshGeometry() of the triangles it was baked from
    u64 settings = 0; // navMeshSettingsHash() of the settings it was baked with
    sim::NavMesh mesh;

    // "MKNF", version, geometry, settings, then NavMesh::serialize(). Little-endian on every platform
    std::string write() const;
    // False (left empty) on a size, version or content problem
    bool read(const std::string& bytes);
};

// Path relative to assets ("navmesh/arena.navmesh"); empty for a scene without a file name
std::string navMeshFileFor(const std::string& sceneName);
// Fingerprint of a triangle list (3 corners each), corners rounded to millimeters. The order of the triangles doesn't matter
u64 navMeshGeometry(const std::vector<Vec3>& triangles);
u64 navMeshSettingsHash(const NavMeshBakeSettings& settings);

// The mesh baked for this scene. False, leaving it empty, when there is no file (nothing is logged: a game may do without) or it can't be read
// (logged). In development builds the static collision in the physics world is compared with what was baked, and a warning says to bake
// again when it differs; the mesh is used either way, so a stale file never makes two peers differ. Call it once the match's static bodies
// exist
bool loadSceneNavMesh(const scene::Scene& scene, const physics::PhysicsWorld& physics, sim::NavMesh& out);

// Hash of the scene's navmesh file for the content hash, 0 without one
u64 hashSceneNavMesh(const scene::Scene& scene);

} // namespace mealkit::asset
