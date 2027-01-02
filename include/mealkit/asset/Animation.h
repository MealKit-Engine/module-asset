#pragma once

#include "mealkit/asset/CollisionImport.h"
#include "mealkit/core/Math.h"
#include "mealkit/asset/MeshData.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

// Skeletal animation (docs/ROADMAP.md stage 2 "Skeletal animation"). glTF skins/animations are moved here on load (asset::ModelCache).
// Clips are joint TRS pre-baked at kClipFrameRate (30 Hz), so playback is just interpolation between two frames.
// Coordinates: joint values and inverse binds stay in glTF space (right-handed); z is flipped to MealKit (left-handed) when building the view palette.
//
// Two playback paths:
//   - view samplePose(clip, seconds): real-valued time, view/ only. The result must not enter the simulation (hitboxes/checks use sim capsules)
//   - simulation samplePoseTick(clip, tick, tickRate): integer tick → integer frame + an exactly representable fraction, arithmetic-only lerp/nlerp.
//     For poses sim/ must use, like active ragdoll target poses (docs/DECISIONS.md "Active ragdoll"). Not mixed with view poses
namespace mealkit::asset {

inline constexpr u32 kClipFrameRate = 30; // frames of baked clips (Hz)
inline constexpr u32 kMaxJoints = 256;    // joints of a model, all its skins together: a vertex names its joints with 8 bits (models over this are drawn in the bind pose)

struct JointPose {
    Vec3 translation;
    Quat rotation;
    Vec3 scale{1, 1, 1};
};

// A joint that follows another one's turning (VRMC_node_constraint): twist helpers, a second arm that moves with the first. In glTF space, like the poses
enum class ConstraintKind : u32 {
    Rotation, // turns like the source does against its own rest pose
    Roll,     // the same, only around axis
    Aim,      // axis points at the source
};
struct JointConstraint {
    u32 joint = 0, source = 0; // Skeleton::joints
    ConstraintKind kind = ConstraintKind::Rotation;
    Vec3 axis;          // Roll, Aim: unit length, in the joint's own frame
    f32 weight = 1.0f;  // 0..1: 0 leaves the rest pose
};
static_assert(sizeof(JointConstraint) == 28);

struct Skeleton {
    struct Joint {
        std::string name;
        i32 parent = -1;     // index within joints (parents come first), -1 = root
        JointPose rest;      // rest pose (joints without animation use this)
        Mat4 inverseBind;    // glTF inverse bind matrix (converted to the row vector convention)
        Vec3 tip;            // where what it moves lies, in its own frame: a limb without a next joint points there. 0: moves nothing
    };
    std::vector<Joint> joints;
    std::vector<i16> human; // per bone of asset/Retarget.h its joint, -1: none. Empty: not a human
    Mat4 root = Mat4::identity(); // node transform above the root joint (glTF space, row vectors)
    std::vector<JointConstraint> constraints; // in the order they are applied (linkConstraints)
    bool valid() const { return !joints.empty(); }
};

struct AnimationClip {
    std::string name;
    u32 frames = 0;               // at least 1 (last frame = length)
    f32 duration = 0.0f;          // seconds = (frames - 1) / kClipFrameRate
    std::vector<JointPose> poses; // frames × joint count (empty: a clip of an animation file, see shared)
    std::vector<f32> morphs;      // frames × morph target count of the model, in its order (empty: the clip moves none)
    std::vector<u8> keyed;        // per joint: 1 if the file moves it in this clip (the others stand as they do at rest)
    // A clip of an animation file (shareClips): the poses are the file's, kept once however many models use them
    std::shared_ptr<const AnimationClip> shared;
    std::vector<i16> sharedJoints; // per joint of this model: the file's joint, -1 = its own rest pose
    u32 sharedCount = 0;           // joints of the file
    f32 sharedScale = 1.0f;        // the file's lengths to the model's
    bool sharedTurned = false;     // the file looks the other way (half a turn about y)
    bool fitted = false;           // made for this skeleton from a file's clip for another one (asset/Retarget.h): shared is this model's own

    bool hasPoses(u32 jointCount) const {
        return frames > 0 && (shared ? sharedJoints.size() == jointCount && shared->poses.size() >= static_cast<size_t>(frames) * sharedCount
                                     : poses.size() >= static_cast<size_t>(frames) * jointCount);
    }
    // One joint at a baked frame (needs hasPoses). rest: where the joint stands when the clip doesn't move it
    JointPose pose(u32 f, u32 joint, u32 jointCount, const JointPose& rest) const {
        if (!shared) return poses[static_cast<size_t>(f) * jointCount + joint];
        const i32 from = sharedJoints[joint];
        if (from < 0) return rest;
        JointPose p = shared->poses[static_cast<size_t>(f) * sharedCount + static_cast<size_t>(from)];
        p.translation = p.translation * sharedScale;
        return sharedTurned ? turned(p) : p;
    }
    // The same pose of a skeleton that looks the other way, axes and all
    static JointPose turned(const JointPose& p) {
        return {{-p.translation.x, p.translation.y, -p.translation.z}, {-p.rotation.x, p.rotation.y, -p.rotation.z, p.rotation.w}, p.scale};
    }
    // All joints of a frame of a clip with poses of its own (not shared)
    const JointPose* frame(u32 f, u32 jointCount) const { return &poses[static_cast<size_t>(f) * jointCount]; }
};

// What an animation file gives: clips for every model with the same skeleton or another human one (<model>.import "animations <file>")
struct AnimationFile {
    Skeleton skeleton;
    std::vector<AnimationClip> clips;
    f32 scale = 1.0f; // its own import scale, already in the lengths above
    bool turned = false; // a VRM 1.0 avatar, turned by the import
};
// Adds the file's clips to a model's. The same skeleton: joints go by name, ones the clip doesn't move or the file doesn't have stay at the model's rest
// pose. Two humans with other names, axes or proportions: fitted (asset/Retarget.h). A clip whose name is taken is left out. scale: the model's import scale. Returns how many were added; problems (English): what doesn't fit.
// turned: the model is a VRM 1.0, which the import turned half around. Its animation files look the way it did in its own file, so their clips turn with it
inline constexpr std::string_view kClipNameTaken = "is left out: the model has one of that name"; // ends such a problem: nothing to fix, so it is logged as information
u32 shareClips(const std::shared_ptr<const AnimationFile>& file, const Skeleton& skeleton, f32 scale, std::vector<AnimationClip>& clips,
               std::vector<std::string>& problems, bool turned = false);

// Pose of the clip at a time (seconds). With loop, wraps by length; otherwise stops at the end. out has one entry per joint
void samplePose(const Skeleton& skeleton, const AnimationClip& clip, f32 seconds, bool loop, std::vector<JointPose>& out);
// Deterministic (sim/ only): by tick number and tick rate. Same input gives bit-identical results on every PC
void samplePoseTick(const Skeleton& skeleton, const AnimationClip& clip, u32 tick, u32 tickRate, bool loop, std::vector<JointPose>& out);
// Blend two poses (weight 0 = a, 1 = b). Crossfade
void blendPoses(const std::vector<JointPose>& a, const std::vector<JointPose>& b, f32 weight, std::vector<JointPose>& out);
// Morph target weights of the clip at a time (count = the model's targets), like samplePose. Empty if the clip moves none
void sampleMorphs(const AnimationClip& clip, u32 count, f32 seconds, bool loop, std::vector<f32>& out);
// Rest pose
void restPose(const Skeleton& skeleton, std::vector<JointPose>& out);
// Turns the joints that have a constraint, whatever a clip says for them. jointMatrices does this by itself: poses stay as they were sampled
void constrainPose(const Skeleton& skeleton, std::vector<JointPose>& pose);
// Sorts a skeleton's constraints so that each comes after those it follows, and leaves out what can't work (no such joint, a second one for a joint, a
// circle). Returns how many were left out
u32 linkConstraints(Skeleton& skeleton);
// Joint world matrices (glTF space, row vectors, including the root node transform), constraints applied
void jointMatrices(const Skeleton& skeleton, const std::vector<JointPose>& pose, std::vector<Mat4>& out);

// Where something held at an attach point stands, for an object with that model: MealKit coordinates, like the object's own. The joint's scale is
// left out (an armature exported at 0.01 does not shrink what it holds). false: the skeleton has no such joint
bool attachPlace(const Skeleton& skeleton, const std::vector<JointPose>& pose, const AttachPoint& point, Vec3 objectPosition, Quat objectRotation,
                 Vec3 objectScale, Vec3& position, Quat& rotation);
// View palette: joint world × inverse bind, in MealKit coordinates (z flipped). Passed directly to the renderer's drawSkinned
void skinPalette(const Skeleton& skeleton, const std::vector<JointPose>& pose, std::vector<BoneMatrix>& out);

Mat4 composeTrs(const JointPose& pose); // row vector convention (v * M = scale → rotate → translate)
const AnimationClip* findClip(const std::vector<AnimationClip>& clips, const std::string& name); // nullptr if not found

} // namespace mealkit::asset
