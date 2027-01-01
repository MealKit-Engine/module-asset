#include "mealkit/asset/RootMotion.h"

#include "mealkit/asset/AnimIk.h" // findJoint
#include "mealkit/asset/ModelCache.h"
#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/data/Tables.h"

#include <algorithm>
#include <cmath>

namespace mealkit::asset {
namespace {

i32 toMm(f32 meters) { return static_cast<i32>(std::floor(meters * 1000.0f + 0.5f)); }

} // namespace

Vec3 RootMotion::velocity(u32 tick, Vec3 forward) const {
    if (tick >= ticks()) return {};
    const RootStep &a = at[tick], &b = at[tick + 1];
    const f32 perSecond = static_cast<f32>(tickRate) / 1000.0f;
    const f32 right = static_cast<f32>(b.x - a.x) * perSecond, ahead = static_cast<f32>(b.z - a.z) * perSecond;
    return {forward.z * right + forward.x * ahead, vertical ? static_cast<f32>(b.y - a.y) * perSecond : 0.0f, forward.z * ahead - forward.x * right};
}

RootMotion bakeRootMotion(const Skeleton& skeleton, const AnimationClip& clip, i32 joint, f32 speed, f32 scale, bool vertical, u32 tickRate) {
    RootMotion out;
    out.vertical = vertical;
    out.tickRate = std::max(1u, tickRate);
    const u32 count = static_cast<u32>(skeleton.joints.size());
    if (joint < 0 || static_cast<u32>(joint) >= count || !clip.hasPoses(count)) return out;
    out.at.push_back({});

    // The joint's own translation, turned and scaled by what is above it at rest (an armature exported in centimeters, for example): the same
    // part of the pose AnimStates takes out
    std::vector<JointPose> rest;
    std::vector<Mat4> world;
    restPose(skeleton, rest);
    jointMatrices(skeleton, rest, world);
    const i32 parent = skeleton.joints[static_cast<size_t>(joint)].parent;
    const Mat4& m = parent >= 0 ? world[static_cast<size_t>(parent)] : skeleton.root;
    const JointPose& still = skeleton.joints[static_cast<size_t>(joint)].rest;
    const auto place = [&](u64 frame) { return clip.pose(static_cast<u32>(frame), static_cast<u32>(joint), count, still).translation; };
    const Vec3 start = place(0);

    // frame = tick × 30 × speed / tick rate, in integers (speed in thousandths)
    const u64 perMille = static_cast<u64>(std::clamp(toMm(speed), 1, 100000));
    const u64 den = static_cast<u64>(out.tickRate) * 1000, last = clip.frames - 1, step = kClipFrameRate * perMille;
    for (u64 tick = 1; (tick - 1) * step < last * den; ++tick) { // the tick that reaches the last frame is the final one
        const u64 scaled = std::min(tick * step, last * den);
        const u64 f0 = scaled / den, f1 = std::min(f0 + 1, last);
        const f32 t = static_cast<f32>(scaled % den) / static_cast<f32>(den);
        const Vec3 a = place(f0), b = place(f1);
        const Vec3 d = a + (b - a) * t - start;
        const Vec3 v{d.x * m.m[0][0] + d.y * m.m[1][0] + d.z * m.m[2][0], d.x * m.m[0][1] + d.y * m.m[1][1] + d.z * m.m[2][1],
                     d.x * m.m[0][2] + d.y * m.m[1][2] + d.z * m.m[2][2]};
        out.at.push_back({toMm(v.x * scale), toMm(v.y * scale), toMm(-v.z * scale)}); // glTF → MealKit: z flipped
    }
    return out;
}

void RootMotions::build(const sim::Table<RootMotionRow>& table, ModelCache& models) {
    m_motions.clear();
    for (u32 i = 0; i < table.size(); ++i) {
        const RootMotionRow& row = table[i];
        const char* id = table.id(i).c_str();
        RootMotion motion;
        const Model* model = row.model.empty() ? nullptr : models.get(row.model);
        if (!model) {
            MEALKIT_ERROR("Motion %s: model %s not found", id, row.model.c_str());
        } else if (const AnimationClip* clip = findClip(model->clips, row.clip); !clip) {
            MEALKIT_ERROR("Motion %s: %s has no clip %s", id, row.model.c_str(), row.clip.c_str());
        } else if (const i32 joint = findJoint(model->skeleton, row.joint); joint < 0) {
            MEALKIT_ERROR("Motion %s: %s has no joint %s", id, row.model.c_str(), row.joint.c_str());
        } else {
            motion = bakeRootMotion(model->skeleton, *clip, joint, row.speed, row.scale, row.vertical, reflect::tickRate());
        }
        motion.id = table.id(i);
        m_motions.push_back(std::move(motion));
    }
}

bool RootMotions::load(ModelCache& models, const char* path) {
    m_motions.clear();
    sim::Table<RootMotionRow> table;
    if (!data::loadTable(table, path)) return false;
    build(table, models);
    return true;
}

const RootMotion* RootMotions::find(std::string_view id) const {
    for (const RootMotion& m : m_motions)
        if (m.id == id) return &m;
    return nullptr;
}

void RootMotions::hash(Hasher& hasher) const {
    for (const RootMotion& m : m_motions) {
        hasher.add(static_cast<u32>(m.at.size()));
        hasher.add(static_cast<u32>(m.vertical));
        for (const RootStep& s : m.at) {
            hasher.add(s.x);
            hasher.add(s.y);
            hasher.add(s.z);
        }
    }
}

} // namespace mealkit::asset
