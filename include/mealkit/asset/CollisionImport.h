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
// The same file also says how the model is imported (all optional):
//   scale <factor>                  multiplies every length (mesh, skeleton, clips, pieces), 0.001..1000. Hand-placed shapes are in the scaled space
//   lods off                        no simpler versions for far away (default: made for models without a skeleton)
//   texturesize <pixels>            the model's textures are at most this wide and high (64..16384), by leaving out the largest mip levels
//   attach <name> <x y z> <rotation x y z> <joint>
//                                   a named place on a joint where something is held or worn: meters and degrees in the joint's own frame. The joint's
//                                   name is the rest of the line (asset/Animation.h attachPlace)
//   animations <file>               a glTF file (path under assets, the rest of the line) whose clips this model plays too: its joints have the same
//                                   names (asset/Animation.h shareClips). One line per file; the model's own clips and earlier files win a shared name
// A texture file a glTF refers to can have its own "<picture>.import" with a texturesize line.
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

// A named place on a joint (Model::attachPoints)
struct AttachPoint {
    std::string name, joint;
    Vec3 position;
    Quat rotation;
};
inline constexpr u32 kMaxAttachPoints = 64; // per model, the rest is ignored with a warning
inline constexpr u32 kMaxAnimationFiles = 64; // the same

// The import lines of a sidecar (readModelCollision reads the others)
struct ImportOptions {
    f32 scale = 1.0f;
    bool lods = true;
    u32 textureSize = 0; // 0: as in the file
    std::vector<AttachPoint> attach;
    std::vector<std::string> animations;
    bool isDefault() const { return scale == 1.0f && lods && textureSize == 0; }
};
ImportOptions readImportOptions(std::string_view text, const std::string& path, std::vector<std::string>& problems);

// Reads a sidecar's text and fits Box/Sphere/Capsule to the bounds. Lines it can't use are left out and reported in problems
// ("path(line): message"); keys it doesn't know are only reported, later settings may live in the same file
ModelCollision readModelCollision(std::string_view text, const std::string& path, Vec3 boundsMin, Vec3 boundsMax,
                                  std::vector<std::string>& problems);

} // namespace mealkit::asset
