#pragma once

#include "mealkit/asset/Animation.h"

#include <string>
#include <string_view>
#include <vector>

// What a VRM avatar (.vrm, a .glb with more in it) says besides its meshes: VRM 0.x (extension VRM) and 1.0 (VRMC_vrm), in the names of 1.0.
// Import: src/mealkit/asset/VrmImport.cpp. View only.
//   - It faces +z like every model here. A 1.0 file looks the other way and is turned on import
//   - Each expression is a morph target of its own name next to the model's shape keys (setMorph "happy"; setMouth finds aa ih ou ee oh)
// Spec: https://github.com/vrm-c/vrm-specification
namespace mealkit::asset {

struct Model;
struct MorphTarget;

// What an expression does to those that blink, look and speak by themselves while it is on
enum class VrmOverride : u8 { None, Block, Blend };
enum class VrmKind : u8 { Face, Blink, Look, Mouth };

struct VrmExpression {
    std::string name; // happy angry sad relaxed surprised, aa ih ou ee oh, blink blinkLeft blinkRight, lookUp lookDown lookLeft lookRight, or the author's own
    u32 morph = 0;    // Model::morphs
    VrmKind kind = VrmKind::Face;
    bool binary = false;                // on or off, nothing between
    VrmOverride blink = VrmOverride::None, look = VrmOverride::None, mouth = VrmOverride::None;
};

// How far the eyes go for a line of sight: up to `input` degrees give up to `output` degrees (eye bones) or weight (expressions)
struct VrmRange {
    f32 input = 90.0f, output = 10.0f;
};
struct VrmLookAt {
    bool present = false;
    bool expressions = false; // lookUp, lookDown, lookLeft and lookRight move the eyes, not the bones leftEye and rightEye
    Vec3 offset;              // from the head joint to between the eyes, in the head's space
    VrmRange inner, outer, down, up;
};

struct HumanBone {
    std::string name; // hips, spine, leftUpperArm ...
    i32 joint = -1;   // Skeleton::joints
};

struct VrmData {
    u32 version = 0; // 0: not a VRM, 1: 0.x, 2: 1.0
    std::vector<HumanBone> bones; // those the skeleton has
    std::vector<VrmExpression> expressions; // the ones that move vertices
    VrmLookAt lookAt;
    bool valid() const { return version != 0; }
};

i32 humanJoint(const VrmData& vrm, std::string_view bone); // -1 if missing

// Applies the expressions' rules to weights (one per morph target): 0..1, on or off, and what one expression does to blinking, looking and speaking.
// deform() does it for what it draws
void applyExpressionRules(const VrmData& vrm, std::vector<f32>& weights);

// Turns the eyes of a pose to a place (skeleton space like asset/AnimIk.h), by bones or by expressions in weights (one per morph target).
// The head stays. false: the model has no eyes to turn
bool lookAt(const Model& model, Vec3 target, std::vector<JointPose>& pose, std::vector<f32>& weights);

} // namespace mealkit::asset
