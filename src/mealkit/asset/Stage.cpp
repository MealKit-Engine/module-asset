#include "mealkit/asset/Stage.h"

#include "mealkit/asset/Animation.h"
#include "mealkit/asset/ModelCache.h"
#include "mealkit/asset/Vrm.h"

#include <algorithm>
#include <cmath>

namespace mealkit::asset {
namespace {

// The last entry that has begun, or nullptr
template <class T>
const T* current(const std::vector<T>& list, f32 seconds) {
    const T* found = nullptr;
    for (const T& entry : list) {
        if (entry.at > seconds) break;
        found = &entry;
    }
    return found;
}

u32 seedOf(std::string_view name) {
    u32 h = 2166136261u;
    for (const char c : name) h = (h ^ static_cast<unsigned char>(c)) * 16777619u;
    return h % 1000u;
}

const AnimationClip* clipOf(const StageClip& c, const Model& model) { return findClip(model.clips, c.clip); }
f32 clipTime(const StageClip& c, const AnimationClip& clip, f32 seconds) { return c.once ? std::min(seconds - c.at, clip.duration) : seconds - c.at; }

} // namespace

Quat quatFromDegrees(Vec3 degrees) {
    constexpr f32 kDegToRad = 0.0174532925f; // unit conversion
    return normalize(quatFromAxisAngle({0, 1, 0}, degrees.y * kDegToRad) * quatFromAxisAngle({1, 0, 0}, degrees.x * kDegToRad) *
                     quatFromAxisAngle({0, 0, 1}, degrees.z * kDegToRad));
}

bool StageObject::visible(f32 seconds) const {
    if (shown.empty()) return true;
    bool on = !shown.front().second;
    for (const auto& [at, show] : shown)
        if (at <= seconds) on = show;
    return on;
}

bool StageObject::place(f32 seconds, StageKey& out) const {
    if (keys.empty()) return false;
    size_t b = 0;
    while (b < keys.size() && keys[b].at <= seconds) ++b;
    out = keys[b == 0 ? 0 : b - 1];
    if (b > 0 && b < keys.size()) {
        const StageKey &from = keys[b - 1], &to = keys[b];
        const f32 span = to.at - from.at, u = span > 0.0f ? (seconds - from.at) / span : 1.0f;
        out.position = lerp(from.position, to.position, u);
        out.rotation = nlerp(from.rotation, to.rotation, u);
        out.scale = lerp(from.scale, to.scale, u);
        const auto still = [](const StageKey& x, const StageKey& y) { return lengthSq(x.position - y.position) < 1e-10f; };
        if (smooth && !still(from, to)) {
            // Cubic through the keys (Catmull-Rom for uneven times). It starts, ends and leaves a hold from rest, like a camera keyed in MkRender
            const auto tangent = [&](size_t i) {
                if (i == 0 || i + 1 == keys.size() || still(keys[i], keys[i - 1]) || still(keys[i], keys[i + 1])) return Vec3{};
                return (keys[i + 1].position - keys[i - 1].position) * (1.0f / (keys[i + 1].at - keys[i - 1].at));
            };
            const f32 u2 = u * u, u3 = u2 * u;
            out.position = from.position * (2.0f * u3 - 3.0f * u2 + 1.0f) + tangent(b - 1) * ((u3 - 2.0f * u2 + u) * span) +
                           to.position * (-2.0f * u3 + 3.0f * u2) + tangent(b) * ((u3 - u2) * span);
        }
    }
    out.at = seconds;
    return true;
}

const StageObject* Stage::find(std::string_view name) const {
    for (const StageObject& o : objects)
        if (o.name == name) return &o;
    return nullptr;
}

f32 Stage::length() const {
    f32 end = 0.0f;
    for (const StageObject& o : objects) {
        if (!o.keys.empty()) end = std::max(end, o.keys.back().at);
        if (!o.clips.empty()) end = std::max(end, o.clips.back().at);
        if (!o.faces.empty()) end = std::max(end, o.faces.back().at);
        if (!o.shown.empty()) end = std::max(end, o.shown.back().first);
    }
    for (const StageCue& c : cues) end = std::max(end, c.at + c.seconds);
    return end;
}

bool stagePose(const StageObject& object, const Model& model, f32 seconds, std::vector<JointPose>& pose) {
    thread_local std::vector<JointPose> next;
    restPose(model.skeleton, pose);
    bool any = false;
    for (const StageClip& c : object.clips) { // each fades in over what the ones before it made
        if (c.at > seconds) break;
        const AnimationClip* clip = clipOf(c, model);
        if (!clip) continue;
        const f32 weight = any && c.blend > 0.0f ? std::min(1.0f, (seconds - c.at) / c.blend) : 1.0f;
        samplePose(model.skeleton, *clip, clipTime(c, *clip, seconds), !c.once, next);
        if (weight >= 1.0f) pose = next;
        else blendPoses(pose, next, weight, pose);
        any = true;
    }
    return any;
}

void stageFace(const Stage& stage, const StageObject& object, const Model& model, f32 seconds, std::vector<f32>& weights) {
    weights.clear();
    if (model.morphs.empty()) return;
    if (const StageClip* c = current(object.clips, seconds))
        if (const AnimationClip* clip = clipOf(*c, model)) sampleMorphs(*clip, static_cast<u32>(model.morphs.size()), clipTime(*c, *clip, seconds), !c->once, weights);
    if (weights.empty()) restMorphs(model.morphs, weights);
    for (size_t i = 0; i < object.faces.size(); ++i) { // in order: a later line of the same shape goes on from where the earlier one got
        const StageFace& f = object.faces[i];
        if (f.at > seconds) break;
        const i32 target = findMorph(model.morphs, f.shape);
        if (target < 0) continue;
        f32& w = weights[static_cast<size_t>(target)];
        w = lerp(w, f.weight, std::min(1.0f, (seconds - f.at) / kStageFaceSeconds));
    }
    if (object.actor()) {
        const u32 seed = seedOf(object.name);
        const auto raise = [&](const char* name, f32 weight) {
            if (const i32 i = findMorph(model.morphs, name); i >= 0) weights[static_cast<size_t>(i)] = std::max(weights[static_cast<size_t>(i)], weight);
        };
        raise("blink", blinkWeight(seconds, seed));
        for (const StageCue& c : stage.cues)
            if (c.kind == StageCue::Kind::Subtitle && c.object == object.name && seconds >= c.at && seconds < c.at + c.seconds)
                setMouth(model.morphs, weights, talkShape(seconds, seed));
    }
    if (model.vrm.valid()) applyExpressionRules(model.vrm, weights);
}

} // namespace mealkit::asset
