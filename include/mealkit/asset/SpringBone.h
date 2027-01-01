#pragma once

#include "mealkit/asset/CollisionImport.h"
#include "mealkit/asset/MeshData.h"
#include "mealkit/core/Math.h"

#include <string>
#include <vector>

// Spring bones: hair, tails, ribbons and skirts that swing after the body by joints of the skeleton, kept out of it by spheres and capsules.
// They come from a VRM avatar (secondaryAnimation of 0.x, VRMC_springBone of 1.0), from the lines spring and springcollider of <model>.import
// (asset/CollisionImport.h), or from code (fill a SpringBones, then linkSprings).
// View only: they turn the joints of a finished palette, by view time. Nothing here enters the simulation, replays or the content hash, so two PCs may
// show a strand in another place. asset/Deform.h keeps the state and runs them, so what draws through render::addModel or addDeformed has them.
// The motion is the specification's (vrm-specification, VRMC_springBone-1.0 "SpringBone Algorithm") at 60 steps a second, whatever the frame rate.
// One thing differs: files are made for avatars that stand and walk, and at the speed games run their hair would fly level. So the faster the character
// travels, the less of that they feel: at 4 m/s half of it, at 1 m/s four fifths.
namespace mealkit::asset {

struct Skeleton;

struct SpringJoint { // a joint that turns so that its tip follows
    u32 joint = 0;   // Skeleton::joints
    i32 above = -1;  // the nearest spring joint it hangs from (in SpringBones::joints, before it)
    Vec3 head, tail; // bind pose: the joint, and its tip (where the next joint of the strand is)
    f32 stiffness = 1.0f; // m/s back to the animated pose
    f32 drag = 0.4f;      // 0..1: how much of its speed it loses in 1/60 s
    f32 radius = 0.02f;   // m, of the tip against the colliders
    Vec3 gravity;         // m/s, world axes
    u32 chain = 0;
};
struct SpringChain {
    i32 center = -1; // a joint whose own movement swings nothing (-1: moving the character does)
    std::vector<u32> colliders;
};
struct SpringCollider { // a capsule, or a sphere where a = b
    u32 joint = 0;
    Vec3 a, b; // bind pose
    f32 radius = 0.0f;
};

struct SpringBones {
    std::vector<SpringJoint> joints; // parents first
    std::vector<SpringChain> chains;
    std::vector<SpringCollider> colliders;
    std::vector<i32> driver; // per joint of the skeleton: the spring joint that moves it, itself or the nearest above (-1: none)
    bool valid() const { return !joints.empty(); }
};

// Finishes springs whose points (head, tail, a, b) are still places in the skeleton's rest pose, model space: moves them to the bind pose, sorts the
// joints, leaves out what can't swing (no length, a joint twice: the first stays) and fills above and driver
void linkSprings(const Skeleton& skeleton, SpringBones& springs);
// Adds the sidecar's springs, points in the rest pose like above: each joint named and all below it. They replace those the model has for the same
// joints, and touch every collider there is. problems: names the skeleton doesn't have (English)
void addSprings(const Skeleton& skeleton, const ImportOptions& from, SpringBones& out, std::vector<std::string>& problems);
// Whether all indices are in range (cooked files)
bool checkSprings(const SpringBones& springs, size_t joints);

struct SpringState { // of one character. Places are in world axes around the instance, without its scale
    struct Turn {    // p' = rotation * p + move
        Quat rotation;
        Vec3 move;
    };
    struct Frame {
        Vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1}, at;
    };
    std::vector<Vec3> tail, speed; // per spring joint
    std::vector<Turn> turn;        // per spring joint: what the springs do to it and to what hangs from it
    std::vector<Frame> center;     // per chain, of the last step
    std::vector<BoneMatrix> before; // the palette of the last update, without springs
    Vec3 position;
    Quat rotation;
    f32 scale = 0.0f;
};

struct SpringInput {
    const std::vector<BoneMatrix>* palette = nullptr; // one per joint of the skeleton
    Vec3 position;
    Quat rotation;
    Vec3 scale{1, 1, 1};
    f32 dt = 0.0f; // seconds since the last update (0: holds still, and follows the instance)
};
// Moves the springs by dt and writes the palette with them. Starts settled, and again after a jump of over 2 m. false: the palette doesn't fit (out as it was)
bool updateSprings(const SpringBones& springs, SpringState& state, const SpringInput& in, std::vector<BoneMatrix>& out);

} // namespace mealkit::asset
