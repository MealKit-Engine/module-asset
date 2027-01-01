#include "mealkit/asset/Vrm.h"

#include "mealkit/asset/AnimIk.h"
#include "mealkit/asset/Deform.h"
#include "mealkit/asset/ModelCache.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mealkit::asset {
namespace {

constexpr f32 kDegree = 3.14159265f / 180.0f;

Quat conjugate(Quat q) { return {-q.x, -q.y, -q.z, q.w}; }

Quat rotationOf(const Skeleton& skeleton, const std::vector<JointPose>* pose, i32 joint) { // in skeleton space
    Quat q;
    for (i32 j = joint; j >= 0; j = skeleton.joints[static_cast<size_t>(j)].parent)
        q = (pose ? (*pose)[static_cast<size_t>(j)] : skeleton.joints[static_cast<size_t>(j)].rest).rotation * q;
    return q;
}

f32 reach(const VrmRange& range, f32 degrees) { return std::min(std::fabs(degrees) / std::max(range.input, 1e-3f), 1.0f) * range.output; }

} // namespace

i32 humanJoint(const VrmData& vrm, std::string_view bone) {
    for (const HumanBone& b : vrm.bones)
        if (b.name == bone) return b.joint;
    return -1;
}

void applyExpressionRules(const VrmData& vrm, std::vector<f32>& weights) {
    f32 taken[4] = {}; // per VrmKind: how much of it other expressions take away
    for (const VrmExpression& e : vrm.expressions) {
        if (e.morph >= weights.size()) continue;
        f32& w = weights[e.morph];
        w = e.binary ? (w > 0.5f ? 1.0f : 0.0f) : std::clamp(w, 0.0f, 1.0f);
        if (w <= 0.0f) continue;
        for (const auto& [kind, rule] : {std::pair{VrmKind::Blink, e.blink}, std::pair{VrmKind::Look, e.look}, std::pair{VrmKind::Mouth, e.mouth}})
            if (kind != e.kind && rule != VrmOverride::None) taken[static_cast<size_t>(kind)] += rule == VrmOverride::Block ? 1.0f : w;
    }
    for (const VrmExpression& e : vrm.expressions) {
        const f32 by = std::min(taken[static_cast<size_t>(e.kind)], 1.0f);
        if (e.morph < weights.size() && by > 0.0f) weights[e.morph] *= e.binary ? 0.0f : 1.0f - by;
    }
}

bool lookAt(const Model& model, Vec3 target, std::vector<JointPose>& pose, std::vector<f32>& weights) {
    const VrmLookAt& look = model.vrm.lookAt;
    const Skeleton& skeleton = model.skeleton;
    const i32 head = humanJoint(model.vrm, "head");
    if (!look.present || head < 0) return false;
    if (pose.size() != skeleton.joints.size()) restPose(skeleton, pose);
    // The line of sight from between the eyes, as the head had not turned. The model looks along -z here (glTF space), its left is -x
    const Quat headNow = rotationOf(skeleton, &pose, head);
    const Vec3 eyes = jointPosition(skeleton, pose, head) + rotate(headNow, look.offset);
    const Vec3 to = rotate(rotationOf(skeleton, nullptr, head) * conjugate(headNow), target - eyes);
    if (lengthSq(to) < 1e-8f) return false;
    const f32 left = std::atan2(-to.x, -to.z) / kDegree, down = std::atan2(-to.y, std::sqrt(to.x * to.x + to.z * to.z)) / kDegree;
    const f32 pitch = down > 0.0f ? reach(look.down, down) : -reach(look.up, down);
    if (look.expressions) {
        const f32 side = reach(look.outer, left);
        bool any = false;
        for (const auto& [name, weight] : {std::pair{"lookLeft", left > 0.0f ? side : 0.0f}, std::pair{"lookRight", left < 0.0f ? side : 0.0f},
                                           std::pair{"lookDown", std::max(pitch, 0.0f)}, std::pair{"lookUp", std::max(-pitch, 0.0f)}})
            any = setMorph(model.morphs, weights, name, weight) || any;
        return any;
    }
    bool any = false;
    for (const bool leftEye : {true, false}) {
        const i32 eye = humanJoint(model.vrm, leftEye ? "leftEye" : "rightEye");
        if (eye < 0) continue;
        const f32 yaw = (left > 0.0f ? 1.0f : -1.0f) * reach((left > 0.0f) == leftEye ? look.outer : look.inner, left);
        const Quat turn = quatFromAxisAngle({0, 1, 0}, yaw * kDegree) * quatFromAxisAngle({1, 0, 0}, -pitch * kDegree);
        const Skeleton::Joint& j = skeleton.joints[static_cast<size_t>(eye)];
        const Quat above = rotationOf(skeleton, nullptr, j.parent);
        pose[static_cast<size_t>(eye)].rotation = conjugate(above) * turn * above * j.rest.rotation;
        any = true;
    }
    return any;
}

} // namespace mealkit::asset
