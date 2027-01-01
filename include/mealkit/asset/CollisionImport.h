#pragma once

#include "mealkit/core/Math.h"

#include <string>
#include <string_view>
#include <utility>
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
//   animations <file>               a glTF file (path under assets, the rest of the line) whose clips this model plays too, fitted when the
//                                   skeletons differ (asset/Animation.h shareClips). One line per file; the model's own clips and earlier files win a shared name
//   bone <human bone> <joint>       which joint (the rest of the line, or none) is hips, spine, leftUpperArm ... (the names of VRM 1.0), where the names
//                                   don't say it (asset/Retarget.h). Also in the sidecar of an animation file
//   spring <stiffness> <drag> <gravity> <radius> <joint>
//                                   the joint (the rest of the line) and all below it swing: hair, tails, skirts (asset/SpringBone.h). Stiffness and
//                                   gravity in m/s (about 0.5 loose .. 4 stiff, 0 .. 1), drag 0..1, radius in meters. A later line wins a shared joint
//   springcollider <x y z> <x y z> <radius> <joint>
//                                   keeps what swings out of a capsule between two points (the same twice: a sphere), in meters in the joint's own frame
//   springs off                     leaves out the spring bones of a VRM file
//   effect <effect> <attach point> [on <event>] [off <event>] [stay]
//                                   a particle effect (assets/effects/<effect>.fx) that stays at an attach point (asset/Attached.h). on, off: animation
//                                   events (.anim "event" lines) that start and end it. Leaving the state whose event started it ends it too, unless
//                                   there is "stay". Without "on" it always plays
//   trail <attach point> <attach point> <seconds> <color> [<end color>] [add] [picture <file>] [on <event>] [off <event>] [stay]
//                                   what a blade sweeps over between two attach points, for that long. Colors are #RRGGBB or #RRGGBBAA, the end color is
//                                   the first one faded out without one. add: glows. picture: under assets, its top where the blade is now, its left
//                                   side at the first point. A model without a skeleton has its attach points on itself (any word as the joint)
//   hold <model file> <attach point> [on <event>] [off <event>] [stay]
//                                   another model in its hand: a weapon, a hat, a lantern (a path under assets, no spaces), drawn at the attach point
//                                   with its own effects and trails (asset/Attached.h). on, off, stay: as above. Drawing only, not in the content hash
//   material <file.material> <material name>
//                                   that material of the model (its name is the rest of the line) is drawn with a material instance file (path under
//                                   assets, no spaces; asset/MaterialInstance.h), the others stay as they are: a face shadow picture for the face
//                                   alone. The file's base is normally this material: "base <this model>#<material name>". A later line wins. An
//                                   object's own `material` field still replaces all. Drawing only, not in the content hash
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

// The sidecar's spring bones (asset/SpringBone.h)
struct ImportSpring {
    std::string joint;
    f32 stiffness = 1.0f, drag = 0.4f, gravity = 0.0f, radius = 0.02f;
};
struct ImportSpringCollider {
    std::string joint;
    Vec3 a, b;
    f32 radius = 0.0f;
};
inline constexpr u32 kMaxImportSprings = 256; // of each, the same

// An effect, trail or hold line (asset/Attached.h)
struct ImportEffect {
    std::string effect;     // empty: a trail, or model
    std::string model;      // a held model
    std::string point, tip; // attach points; tip: a trail's other edge
    std::string on, off;    // animation events; on empty: always
    bool stay = false;      // stays on when the state whose event started it ends
    // A trail
    f32 seconds = 0.25f;
    u32 color = 0xFFFFFFFFu, colorEnd = 0x00FFFFFFu; // RGBA8 as core Color: where the blade is, and at the trail's end
    bool add = false;
    std::string picture;
    bool trail() const { return effect.empty() && model.empty(); }
};
inline constexpr u32 kMaxImportEffects = 32; // the same

// A material line: one of the model's materials and the .material file it is drawn with
struct ImportMaterial {
    std::string name, file;
};
inline constexpr u32 kMaxImportMaterials = 256; // the same

// The import lines of a sidecar (readModelCollision reads the others)
struct ImportOptions {
    f32 scale = 1.0f;
    bool lods = true;
    u32 textureSize = 0; // 0: as in the file
    std::vector<AttachPoint> attach;
    std::vector<std::string> animations;
    std::vector<std::pair<std::string, std::string>> bones; // human bone, joint
    std::vector<ImportSpring> springs;
    std::vector<ImportSpringCollider> springColliders;
    bool fileSprings = true; // those of a VRM file
    std::vector<ImportEffect> effects;
    std::vector<ImportMaterial> materials;
    bool isDefault() const { return scale == 1.0f && lods && textureSize == 0; }
};
ImportOptions readImportOptions(std::string_view text, const std::string& path, std::vector<std::string>& problems);

// Reads a sidecar's text and fits Box/Sphere/Capsule to the bounds. Lines it can't use are left out and reported in problems
// ("path(line): message"); keys it doesn't know are only reported, later settings may live in the same file
ModelCollision readModelCollision(std::string_view text, const std::string& path, Vec3 boundsMin, Vec3 boundsMax,
                                  std::vector<std::string>& problems);

} // namespace mealkit::asset
