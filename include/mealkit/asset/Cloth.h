#pragma once

#include "mealkit/asset/MeshData.h"
#include "mealkit/core/Math.h"

#include <vector>

// View-side cloth (docs/DECISIONS.md 2026-12-29 "Cloth"): capes, flags, banners. A material with the Blender property `mealkit_cloth` marks the
// triangles; vertex color alpha paints how free a vertex is (0 = pinned to the animated body, 1 = may leave its animated place by the property's
// meters). Particles joined by links swing in world space with short fixed steps. Nothing here enters the simulation or the content hash: two PCs
// may show a different fold. Games and the editor go through asset/Deform.h, which keeps the state and moves the vertices.
namespace mealkit::asset {

inline constexpr u32 kMaxClothParticles = 8192; // per material; more is left out of the cloth (drawn with the skin)

struct ClothParticle {
    Vec3 rest;      // bind pose
    f32 reach = 0;  // how far it may leave the skinned place (m), 0 = pinned
    SkinWeights skin;
};
struct ClothLink {
    u32 a = 0, b = 0;
    f32 length = 0; // bind pose
};
struct ClothVertex {
    u32 vertex = 0, particle = 0; // of the mesh, of the part (vertices at one place share a particle)
    Vec3 normal;                  // bind pose
    f32 side = 1.0f;              // -1: a vertex of the back side
};
struct ClothCapsule { // the body it slides over, from the skin of the other materials
    u32 joint = 0;
    Vec3 a, b; // bind pose
    f32 radius = 0;
};
struct ClothPart { // one cloth material of a model
    f32 stiffness = 0, damping = 0, wind = 0;
    std::vector<ClothParticle> particles;
    std::vector<ClothLink> stretch, bend; // nearest to the pins first
    std::vector<u32> triangles;           // particles
    std::vector<ClothVertex> vertices;
    std::vector<ClothCapsule> body;
};

// The cloth materials of a mesh (vertex.material = index into materials). A part with nothing painted as pinned is held by its top edge; what is wrong
// with the painting goes to problems (material index, English). skinned: whether the mesh has a real skeleton (body capsules)
struct ClothProblem {
    u32 material = 0;
    const char* text = "";
};
std::vector<ClothPart> buildCloth(const MeshData& mesh, const std::vector<MaterialData>& materials, bool skinned, std::vector<ClothProblem>& problems);

struct ClothState { // of one part on one character
    std::vector<Vec3> position, velocity; // world
    std::vector<Vec3> goal;           // world: the skinned places of the last update
    Vec3 origin;                      // the instance's position then
};

struct ClothInput {
    const BoneMatrix* palette = nullptr; // null: no skeleton
    u32 bones = 0;
    Vec3 position;
    Quat rotation;
    Vec3 scale{1, 1, 1};
    f32 dt = 0;             // seconds since the last update (0: only follows the state)
    f32 time = 0;           // for gusts
    Vec3 wind;              // m/s
    f32 floor = -1e30f;     // world height it can't fall below
};

// Moves the part by dt and writes the offsets of its vertices (indexed by mesh vertex). Starts at the skinned pose, and again after a jump of over 2 m
void updateCloth(const ClothPart& part, ClothState& state, const ClothInput& in, VertexOffset* offsets);

} // namespace mealkit::asset
