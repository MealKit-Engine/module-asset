#pragma once

#include "mealkit/asset/Animation.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Clips of one character on another whose skeleton has other names, axes, proportions or joints. Both are humans: Skeleton::human says which joint is
// which bone, from the file's VRM part, else by guessing from the names, with the `bone` lines of <model>.import on top (mapHumanBones, on import).
// shareClips (asset/Animation.h) asks sameRig and does this by itself. Deterministic like the clips it reads: arithmetic and square roots only.
//   - Turning: how far a bone has turned from its rest pose, in the model's space, is done to the other's bone. Arms, legs and fingers are first
//     brought to point the way the clip's skeleton has them at rest, so a clip made with hanging arms fits an avatar that stands in a T pose
//   - Travel: only of the hips, by the height of the legs. Other bones keep their own lengths
//   - Joints that are no human bone but have the same name in both (root, a weapon's) come along; the rest stands as it does at rest
// The same code is in MkRender (tool/Retarget.cpp): keep them alike.
namespace mealkit::asset {

inline constexpr u32 kHumanBones = 55;
const char* humanBoneName(u32 bone);                 // the names of VRM 1.0: hips, spine, leftUpperArm ...
i32 humanBoneNamed(std::string_view name);           // -1: none
i32 humanBoneParent(u32 bone);                       // -1: hips
u32 humanBoneMirror(u32 bone);                       // leftHand: rightHand. Itself without sides

// Fills skeleton.human. known: what the file says itself (bone, joint; empty: guessed). chosen: the sidecar's lines (bone, joint name; "none": no joint).
// Leaves it empty when the skeleton isn't human. problems (English): lines that can't be used
void mapHumanBones(Skeleton& skeleton, const std::vector<std::pair<std::string, i32>>& known, const std::vector<std::pair<std::string, std::string>>& chosen,
                   std::vector<std::string>& problems);
// The joint that is the bone another skeleton's joint name means ("arm.L", "mixamorig:LeftArm", "leftUpperArm"). -1: none
i32 humanJointLike(const Skeleton& skeleton, std::string_view name);

struct BonePair {
    u32 bone = 0;            // as `to` calls it
    i32 from = -1, to = -1;  // joints
};
// Which joint moves which. Empty: one of them isn't human
std::vector<BonePair> pairBones(const Skeleton& from, const Skeleton& to);
// The same joints in the same places of their parents: clips fit as they are. scale: lengths of `from` to those of `to`
bool sameRig(const Skeleton& from, const Skeleton& to, const std::vector<BonePair>& pairs, f32 scale);

// The clip for `to`: out has its frames and only the joints in `joints` (of `to`), in that order, the others stand at rest. out.keyed: per joint of `to`
void retargetClip(const Skeleton& from, const AnimationClip& clip, const Skeleton& to, const std::vector<BonePair>& pairs, AnimationClip& out,
                  std::vector<i16>& joints);

} // namespace mealkit::asset
