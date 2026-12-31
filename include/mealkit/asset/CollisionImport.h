#pragma once

#include "mealkit/core/Math.h"

#include <string>
#include <string_view>
#include <vector>

// What a model collides with, from the sidecar next to it: "<model file>.import" (models/crate.glb.import), written by MkRender or by hand.
//   @format import 1
//   collision box                   hull (default) | box | sphere | capsule | mesh | none
// or shapes placed by hand, which replace that choice (model space meters, the sizes of the whole shape, rotation in degrees, y then x then z
// like a scene object's):
//   box <x y z> <size x y z> [<rotation x y z>]
//   sphere <x y z> <radius>
//   capsule <x y z> <radius> <height> [<rotation x y z>]   upright along y, height includes the round ends
// No sidecar is the same as "collision hull": the game behaves and hashes as it did before there were sidecars.
namespace mealkit::asset {

inline constexpr const char* kImportSuffix = ".import";
inline constexpr u32 kMaxImportShapes = 64; // per model, the rest is ignored with a warning

// Shapes: placed by hand (never written in the file, it follows from the shape lines)
enum class CollisionKind : u32 { Hull, Box, Sphere, Capsule, Mesh, None, Shapes };
enum class CollisionPrimitiveType : u32 { Box, Sphere, Capsule };

// One primitive in model space. All four-byte members: cooked and hashed as bytes
struct CollisionPrimitive {
    CollisionPrimitiveType type = CollisionPrimitiveType::Box;
    Vec3 center;
    Quat rotation;
    Vec3 size; // box: half extents. sphere: radius, 0, 0. capsule: radius, half height of the cylinder part, 0
};
static_assert(sizeof(CollisionPrimitive) == 44);

// Model::collision. primitives: one made from the bounds for Box, Sphere and Capsule, the file's for Shapes, else empty
struct ModelCollision {
    CollisionKind kind = CollisionKind::Hull;
    std::vector<CollisionPrimitive> primitives;
};

// Reads a sidecar's text and fits Box/Sphere/Capsule to the bounds. Lines it can't use are left out and reported in problems
// ("path(line): message"); keys it doesn't know are only reported, later settings may live in the same file
ModelCollision readModelCollision(std::string_view text, const std::string& path, Vec3 boundsMin, Vec3 boundsMax,
                                  std::vector<std::string>& problems);

} // namespace mealkit::asset
