#include "mealkit/asset/Animation.h"

#include "mealkit/asset/Retarget.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace mealkit::asset {
namespace {

JointPose lerpPose(const JointPose& a, const JointPose& b, f32 t) {
    return {lerp(a.translation, b.translation, t), nlerp(a.rotation, b.rotation, t), lerp(a.scale, b.scale, t)};
}

void framesBetween(const Skeleton& skeleton, const AnimationClip& clip, u32 f0, u32 f1, f32 t, std::vector<JointPose>& out) {
    const u32 count = static_cast<u32>(skeleton.joints.size());
    out.resize(count);
    if (!clip.hasPoses(count)) {
        restPose(skeleton, out);
        return;
    }
    if (count == 0) return; // a model without a skeleton whose clips only move morph targets
    if (clip.shared) {
        for (u32 j = 0; j < count; ++j) {
            const JointPose& rest = skeleton.joints[j].rest;
            out[j] = t == 0.0f ? clip.pose(f0, j, count, rest) : lerpPose(clip.pose(f0, j, count, rest), clip.pose(f1, j, count, rest), t);
        }
        return;
    }
    const JointPose* a = clip.frame(f0, count);
    const JointPose* b = clip.frame(f1, count);
    for (u32 j = 0; j < count; ++j) out[j] = t == 0.0f ? a[j] : lerpPose(a[j], b[j], t);
}


// The rotation whose columns are these unit axes
Quat quatOfAxes(Vec3 x, Vec3 y, Vec3 z) {
    const f32 trace = x.x + y.y + z.z;
    if (trace > 0.0f) {
        const f32 s = std::sqrt(trace + 1.0f) * 2.0f;
        return {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25f * s};
    }
    if (x.x > y.y && x.x > z.z) {
        const f32 s = std::sqrt(1.0f + x.x - y.y - z.z) * 2.0f;
        return {0.25f * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s};
    }
    if (y.y > z.z) {
        const f32 s = std::sqrt(1.0f + y.y - x.x - z.z) * 2.0f;
        return {(y.x + x.y) / s, 0.25f * s, (z.y + y.z) / s, (z.x - x.z) / s};
    }
    const f32 s = std::sqrt(1.0f + z.z - x.x - y.y) * 2.0f;
    return {(z.x + x.z) / s, (z.y + y.z) / s, 0.25f * s, (x.y - y.x) / s};
}

Quat conjugate(Quat q) { return {-q.x, -q.y, -q.z, q.w}; }

// Shortest rotation from unit vector a to unit vector b
Quat arc(Vec3 a, Vec3 b) {
    const f32 d = dot(a, b);
    if (d < -0.99999f) {
        const Vec3 axis = normalize(std::fabs(a.x) < 0.9f ? cross(Vec3{1, 0, 0}, a) : cross(Vec3{0, 1, 0}, a));
        return {axis.x, axis.y, axis.z, 0.0f};
    }
    const Vec3 c = cross(a, b);
    return normalize(Quat{c.x, c.y, c.z, 1.0f + d});
}

// A joint below Skeleton::root
JointPose placeOf(const Skeleton& skeleton, const std::vector<JointPose>& pose, i32 joint) {
    JointPose p;
    for (i32 j = joint; j >= 0; j = skeleton.joints[static_cast<size_t>(j)].parent) {
        const JointPose& up = pose[static_cast<size_t>(j)];
        const Vec3 v{p.translation.x * up.scale.x, p.translation.y * up.scale.y, p.translation.z * up.scale.z};
        p.translation = rotate(up.rotation, v) + up.translation;
        p.rotation = up.rotation * p.rotation;
    }
    return p;
}

} // namespace

Mat4 composeTrs(const JointPose& p) {
    const Quat q = p.rotation;
    const f32 xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const f32 wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    Mat4 m; // rows = rotated axes × scale (row vector convention: v * M)
    m.m[0][0] = (1 - 2 * (yy + zz)) * p.scale.x;
    m.m[0][1] = (2 * (xy + wz)) * p.scale.x;
    m.m[0][2] = (2 * (xz - wy)) * p.scale.x;
    m.m[1][0] = (2 * (xy - wz)) * p.scale.y;
    m.m[1][1] = (1 - 2 * (xx + zz)) * p.scale.y;
    m.m[1][2] = (2 * (yz + wx)) * p.scale.y;
    m.m[2][0] = (2 * (xz + wy)) * p.scale.z;
    m.m[2][1] = (2 * (yz - wx)) * p.scale.z;
    m.m[2][2] = (1 - 2 * (xx + yy)) * p.scale.z;
    m.m[3][0] = p.translation.x;
    m.m[3][1] = p.translation.y;
    m.m[3][2] = p.translation.z;
    m.m[3][3] = 1.0f;
    return m;
}

void restPose(const Skeleton& skeleton, std::vector<JointPose>& out) {
    out.resize(skeleton.joints.size());
    for (size_t j = 0; j < out.size(); ++j) out[j] = skeleton.joints[j].rest;
}

void samplePose(const Skeleton& skeleton, const AnimationClip& clip, f32 seconds, bool loop, std::vector<JointPose>& out) {
    if (clip.frames <= 1 || !std::isfinite(seconds)) {
        framesBetween(skeleton, clip, 0, 0, 0.0f, out);
        return;
    }
    if (loop) seconds = std::fmod(std::fmod(seconds, clip.duration) + clip.duration, clip.duration);
    const f32 frame = std::clamp(seconds * static_cast<f32>(kClipFrameRate), 0.0f, static_cast<f32>(clip.frames - 1));
    const u32 f0 = static_cast<u32>(frame);
    const u32 f1 = std::min(f0 + 1, clip.frames - 1);
    framesBetween(skeleton, clip, f0, f1, frame - static_cast<f32>(f0), out);
}

void sampleMorphs(const AnimationClip& clip, u32 count, f32 seconds, bool loop, std::vector<f32>& out) {
    out.clear();
    if (count == 0 || clip.frames == 0 || clip.morphs.size() < static_cast<size_t>(clip.frames) * count) return;
    f32 frame = 0.0f;
    if (clip.frames > 1 && std::isfinite(seconds)) {
        if (loop) seconds = std::fmod(std::fmod(seconds, clip.duration) + clip.duration, clip.duration);
        frame = std::clamp(seconds * static_cast<f32>(kClipFrameRate), 0.0f, static_cast<f32>(clip.frames - 1));
    }
    const u32 f0 = static_cast<u32>(frame), f1 = std::min(f0 + 1, clip.frames - 1);
    const f32 t = frame - static_cast<f32>(f0);
    const f32* a = &clip.morphs[static_cast<size_t>(f0) * count];
    const f32* b = &clip.morphs[static_cast<size_t>(f1) * count];
    out.resize(count);
    for (u32 i = 0; i < count; ++i) out[i] = lerp(a[i], b[i], t);
}

void samplePoseTick(const Skeleton& skeleton, const AnimationClip& clip, u32 tick, u32 tickRate, bool loop, std::vector<JointPose>& out) {
    if (clip.frames <= 1 || tickRate == 0) {
        framesBetween(skeleton, clip, 0, 0, 0.0f, out);
        return;
    }
    // frame = tick × 30 / tick rate (integer division + remainder/tick rate: at 30/60 Hz only 0 and 0.5, so exact in float)
    const u64 scaled = static_cast<u64>(tick) * kClipFrameRate;
    const u64 last = clip.frames - 1;
    u64 f0 = scaled / tickRate;
    const u32 remainder = static_cast<u32>(scaled % tickRate);
    if (loop) {
        f0 %= last; // last frame = first frame (looping clip)
    } else if (f0 >= last) {
        framesBetween(skeleton, clip, static_cast<u32>(last), static_cast<u32>(last), 0.0f, out);
        return;
    }
    const f32 t = static_cast<f32>(remainder) / static_cast<f32>(tickRate);
    framesBetween(skeleton, clip, static_cast<u32>(f0), static_cast<u32>(f0 + 1), t, out);
}

void blendPoses(const std::vector<JointPose>& a, const std::vector<JointPose>& b, f32 weight, std::vector<JointPose>& out) {
    const size_t count = std::min(a.size(), b.size());
    out.resize(count);
    weight = std::clamp(weight, 0.0f, 1.0f);
    for (size_t j = 0; j < count; ++j) out[j] = lerpPose(a[j], b[j], weight);
}

void constrainPose(const Skeleton& skeleton, std::vector<JointPose>& pose) { // as the specification's "Implementation notes"
    if (pose.size() < skeleton.joints.size()) return;
    for (const JointConstraint& c : skeleton.constraints) {
        const Skeleton::Joint& joint = skeleton.joints[c.joint];
        const Quat rest = joint.rest.rotation;
        Quat to;
        if (c.kind == ConstraintKind::Aim) {
            const Quat above = placeOf(skeleton, pose, joint.parent).rotation, now = above * rest;
            const Vec3 d = placeOf(skeleton, pose, static_cast<i32>(c.source)).translation - placeOf(skeleton, pose, static_cast<i32>(c.joint)).translation;
            if (!(lengthSq(d) > 1e-12f)) continue;
            to = conjugate(above) * arc(rotate(now, c.axis), normalize(d)) * now;
        } else {
            const Quat from = skeleton.joints[c.source].rest.rotation, turn = conjugate(from) * pose[c.source].rotation; // in the source's own frame
            to = rest * turn;
            if (c.kind == ConstraintKind::Roll) {
                const Quat here = conjugate(rest) * from * turn * conjugate(from) * rest;
                to = rest * conjugate(arc(c.axis, normalize(rotate(here, c.axis)))) * here;
            }
        }
        pose[c.joint].rotation = c.weight >= 1.0f ? normalize(to) : nlerp(rest, to, c.weight);
    }
}

u32 linkConstraints(Skeleton& skeleton) {
    const size_t count = skeleton.joints.size();
    std::vector<JointConstraint> open, done;
    std::vector<u8> waits(count, 0); // has one that isn't in done yet
    for (JointConstraint c : skeleton.constraints) {
        if (c.joint >= count || c.source >= count || c.joint == c.source || waits[c.joint] || !(c.weight > 0.0f)) continue;
        if (c.kind != ConstraintKind::Rotation && !(std::fabs(lengthSq(c.axis) - 1.0f) < 1e-3f)) continue;
        c.weight = std::min(c.weight, 1.0f);
        waits[c.joint] = 1;
        open.push_back(c);
    }
    for (bool any = true; any && !open.empty();) {
        any = false;
        for (size_t i = 0; i < open.size();) {
            const JointConstraint c = open[i];
            bool ready = true, below = false;
            if (c.kind == ConstraintKind::Aim) { // where both are counts
                for (i32 j = static_cast<i32>(c.source); j >= 0; j = skeleton.joints[static_cast<size_t>(j)].parent) {
                    below = below || static_cast<u32>(j) == c.joint;
                    ready = ready && !waits[static_cast<size_t>(j)];
                }
                for (i32 j = skeleton.joints[c.joint].parent; j >= 0; j = skeleton.joints[static_cast<size_t>(j)].parent) ready = ready && !waits[static_cast<size_t>(j)];
            } else {
                ready = !waits[c.source];
            }
            if (!ready || below) {
                ++i;
                continue;
            }
            waits[c.joint] = 0;
            done.push_back(c);
            open.erase(open.begin() + static_cast<std::ptrdiff_t>(i));
            any = true;
        }
    }
    const u32 left = static_cast<u32>(skeleton.constraints.size() - done.size());
    skeleton.constraints = std::move(done);
    return left;
}

void jointMatrices(const Skeleton& skeleton, const std::vector<JointPose>& pose, std::vector<Mat4>& out) {
    const size_t count = skeleton.joints.size();
    thread_local std::vector<JointPose> turned;
    const bool follow = !skeleton.constraints.empty() && pose.size() >= count;
    if (follow) turned = pose, constrainPose(skeleton, turned);
    const std::vector<JointPose>& from = follow ? turned : pose;
    out.resize(count);
    for (size_t j = 0; j < count; ++j) {
        const Mat4 local = composeTrs(j < from.size() ? from[j] : skeleton.joints[j].rest);
        const i32 parent = skeleton.joints[j].parent;
        out[j] = local * (parent >= 0 ? out[static_cast<size_t>(parent)] : skeleton.root); // parents come first
    }
}

void skinPalette(const Skeleton& skeleton, const std::vector<JointPose>& pose, std::vector<BoneMatrix>& out) {
    thread_local std::vector<Mat4> world; // called for every character every frame
    jointMatrices(skeleton, pose, world);
    out.resize(world.size());
    for (size_t j = 0; j < world.size(); ++j) {
        const Mat4 skin = skeleton.joints[j].inverseBind * world[j]; // vertex: bind → joint → world (row vectors)
        // MealKit has z flipped: S·M·S (S = diag(1, 1, -1)). Shaders multiply with column vectors, so the three rows = columns of the row-vector matrix
        for (int r = 0; r < 3; ++r) {
            const f32 sr = r == 2 ? -1.0f : 1.0f;
            for (int c = 0; c < 4; ++c) {
                const f32 sc = c == 2 ? -1.0f : 1.0f;
                out[j].rows[r][c] = skin.m[c][r] * sr * sc; // c = 3 is translation (row 3)
            }
        }
    }
}

bool attachPlace(const Skeleton& skeleton, const std::vector<JointPose>& pose, const AttachPoint& point, Vec3 objectPosition, Quat objectRotation,
                 Vec3 objectScale, Vec3& position, Quat& rotation) {
    size_t joint = 0;
    while (joint < skeleton.joints.size() && skeleton.joints[joint].name != point.joint) ++joint;
    if (joint == skeleton.joints.size()) return false;
    thread_local std::vector<Mat4> world;
    jointMatrices(skeleton, pose, world);
    const auto& m = world[joint].m;
    // glTF to MealKit (z flipped on both sides), the axes made orthonormal again
    const Vec3 x = normalize(Vec3{m[0][0], m[0][1], -m[0][2]});
    Vec3 y{m[1][0], m[1][1], -m[1][2]};
    y = normalize(y - x * dot(x, y));
    const Quat turn = quatOfAxes(x, y, cross(x, y));
    const Vec3 local = Vec3{m[3][0], m[3][1], -m[3][2]} + rotate(turn, point.position);
    position = objectPosition + rotate(objectRotation, {local.x * objectScale.x, local.y * objectScale.y, local.z * objectScale.z});
    rotation = normalize(objectRotation * turn * point.rotation);
    return true;
}

const AnimationClip* findClip(const std::vector<AnimationClip>& clips, const std::string& name) {
    for (const AnimationClip& c : clips)
        if (c.name == name) return &c;
    return nullptr;
}

u32 shareClips(const std::shared_ptr<const AnimationFile>& file, const Skeleton& skeleton, f32 scale, std::vector<AnimationClip>& clips,
               std::vector<std::string>& problems, bool turned) {
    if (!file) return 0;
    const auto& theirs = file->skeleton.joints;
    const auto& ours = skeleton.joints;
    const f32 factor = scale == file->scale ? 1.0f : scale / file->scale;
    u32 added = 0;
    if (const std::vector<BonePair> pairs = pairBones(file->skeleton, skeleton); !pairs.empty() && !sameRig(file->skeleton, skeleton, pairs, factor)) {
        for (const AnimationClip& c : file->clips) {
            if (c.poses.empty()) continue;
            if (findClip(clips, c.name)) {
                problems.push_back("clip '" + c.name + "' " + std::string(kClipNameTaken));
                continue;
            }
            auto made = std::make_shared<AnimationClip>();
            std::vector<i16> moved;
            retargetClip(file->skeleton, c, skeleton, pairs, *made, moved);
            if (std::find(made->keyed.begin(), made->keyed.end(), u8{1}) == made->keyed.end()) continue;
            AnimationClip clip;
            clip.name = c.name;
            clip.frames = c.frames;
            clip.duration = c.duration;
            clip.keyed = std::move(made->keyed);
            clip.sharedJoints.assign(ours.size(), -1);
            for (size_t k = 0; k < moved.size(); ++k) clip.sharedJoints[static_cast<size_t>(moved[k])] = static_cast<i16>(k);
            clip.sharedCount = static_cast<u32>(moved.size());
            clip.fitted = true;
            clip.shared = std::move(made);
            clips.push_back(std::move(clip));
            ++added;
        }
        return added;
    }
    std::unordered_map<std::string, i32> byName; // the first of each name
    for (size_t j = 0; j < theirs.size(); ++j) byName.emplace(theirs[j].name, static_cast<i32>(j));
    std::vector<i16> joints(ours.size(), -1);
    size_t matched = 0, elsewhere = 0;
    for (size_t j = 0; j < ours.size(); ++j) {
        const auto found = byName.find(ours[j].name);
        if (found == byName.end() || found->second < 0) continue;
        joints[j] = static_cast<i16>(std::exchange(found->second, -1)); // once: a later joint of the same name isn't it
        ++matched;
        const i32 parent = ours[j].parent, from = theirs[static_cast<size_t>(joints[j])].parent;
        if (parent >= 0 && joints[static_cast<size_t>(parent)] >= 0 && from != joints[static_cast<size_t>(parent)]) ++elsewhere;
    }
    if (matched == 0) {
        problems.push_back("no joint has a name of this model's skeleton, and not both are known as humans (name the bones in the .import file)");
        return 0;
    }
    if (elsewhere) problems.push_back(std::to_string(elsewhere) + " joint(s) hang from another parent than in this model: they may turn wrongly");
    for (size_t j = 0; j < ours.size(); ++j) {
        if (ours[j].parent >= 0 || joints[j] < 0 || theirs[static_cast<size_t>(joints[j])].parent >= 0) continue;
        f32 most = 0.0f, apart = 0.0f;
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) {
                const f32 a = skeleton.root.m[r][k], b = file->skeleton.root.m[r][k] * (turned && !file->turned && (r + k) % 2 ? -1.0f : 1.0f);
                most = std::max({most, std::fabs(a), std::fabs(b)});
                apart = std::max(apart, std::fabs(a - b));
            }
        if (apart > 0.01f * most) problems.push_back("what its skeleton hangs from is turned or scaled another way than this model's (export both the same way)");
        break;
    }
    size_t compared = 0, longer = 0;
    for (const AnimationClip& c : file->clips) {
        if (c.poses.empty()) continue;
        if (findClip(clips, c.name)) {
            problems.push_back("clip '" + c.name + "' " + std::string(kClipNameTaken));
            continue;
        }
        AnimationClip clip;
        clip.name = c.name;
        clip.frames = c.frames;
        clip.duration = c.duration;
        clip.keyed.assign(ours.size(), 0);
        clip.sharedJoints.assign(ours.size(), -1);
        clip.sharedCount = static_cast<u32>(theirs.size());
        clip.sharedScale = factor;
        clip.sharedTurned = turned && !file->turned;
        bool moves = false;
        for (size_t j = 0; j < ours.size(); ++j) {
            const i32 from = joints[j];
            if (from < 0 || static_cast<size_t>(from) >= c.keyed.size() || !c.keyed[static_cast<size_t>(from)]) continue;
            clip.sharedJoints[j] = static_cast<i16>(from);
            clip.keyed[j] = 1;
            moves = true;
            if (ours[j].parent < 0 || ours[static_cast<size_t>(ours[j].parent)].parent < 0) continue; // root and hips travel
            const f32 want = length(ours[j].rest.translation), has = length(c.poses[static_cast<size_t>(from)].translation * factor);
            ++compared;
            if (std::fabs(want - has) > 0.1f * std::max(want, has)) ++longer;
        }
        if (!moves) continue;
        clip.shared = std::shared_ptr<const AnimationClip>(file, &c);
        clips.push_back(std::move(clip));
        ++added;
    }
    if (longer * 2 > compared) problems.push_back("its bones have other lengths than this model's: the clips stretch the model to them");
    return added;
}

} // namespace mealkit::asset
