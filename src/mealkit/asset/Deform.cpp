#include "mealkit/asset/Deform.h"

#include "mealkit/asset/ModelCache.h"

#include <algorithm>
#include <cmath>

namespace mealkit::asset {
namespace {

// 0..1, the same for the same pair (which blink this is, whose)
f32 random01(u32 n, u32 seed) {
    u32 h = (n * 0x9E3779B1u) ^ (seed * 0x85EBCA77u + 0x5BD1E995u);
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return static_cast<f32>((h ^ (h >> 15)) & 0xFFFFFFu) / 16777216.0f;
}

} // namespace

i32 findMorph(const std::vector<MorphTarget>& targets, std::string_view name) {
    for (size_t i = 0; i < targets.size(); ++i)
        if (targets[i].name == name) return static_cast<i32>(i);
    return -1;
}

void restMorphs(const std::vector<MorphTarget>& targets, std::vector<f32>& weights) {
    weights.resize(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) weights[i] = targets[i].rest;
}

bool setMorph(const std::vector<MorphTarget>& targets, std::vector<f32>& weights, std::string_view name, f32 weight) {
    const i32 i = findMorph(targets, name);
    if (i < 0) return false;
    if (weights.size() != targets.size()) restMorphs(targets, weights);
    weights[static_cast<size_t>(i)] = weight;
    return true;
}

f32 blinkWeight(f64 seconds, u32 seed) {
    constexpr f64 kEvery = 4.0; // one blink in each span, 0.2 s long, at a place of its own
    const f64 t = std::max(seconds, 0.0) + random01(0u, seed) * kEvery;
    const u32 span = static_cast<u32>(t / kEvery);
    const f32 at = 0.1f + random01(span + 1u, seed) * 3.6f;
    const f32 in = (static_cast<f32>(t - span * kEvery) - at) / 0.2f;
    return in <= 0.0f || in >= 1.0f ? 0.0f : std::sin(in * 3.14159265f);
}

f32 talkWeight(f64 seconds, u32 seed) {
    // About five syllables a second, each with its own width, and short pauses
    const f64 t = std::max(seconds, 0.0) * 5.0 + random01(7u, seed) * 64.0;
    const u32 n = static_cast<u32>(t);
    const f32 in = static_cast<f32>(t - n);
    const f32 wide = random01(n, seed);
    return wide < 0.15f ? 0.0f : (0.35f + 0.65f * wide) * std::sin(in * 3.14159265f);
}

bool deform(const Model& model, DeformState& state, const DeformInput& in) {
    const u32 count = model.movedVertices;
    if (count == 0) {
        state.active = false;
        return false;
    }
    if (state.offsets.size() != count || state.cloth.size() != model.cloth.size()) { // first time, or the model file changed
        state = {};
        state.offsets.assign(count, VertexOffset{});
        state.cloth.resize(model.cloth.size());
    }
    const bool fresh = state.seconds < 0.0 || in.seconds < state.seconds;
    const f32 dt = fresh ? 0.0f : static_cast<f32>(in.seconds - state.seconds);
    if (fresh) // time went back (a replay): start again
        for (ClothState& c : state.cloth) c = {};
    if (fresh || dt > 0.0f) {
        std::swap(state.previous, state.offsets);
        state.hadPrevious = !fresh;
        state.offsets.resize(count);
        state.previous.resize(count);
    }
    state.seconds = in.seconds;

    std::fill(state.offsets.begin(), state.offsets.end(), VertexOffset{});
    bool moved = !model.cloth.empty();
    for (size_t i = 0; i < model.morphs.size(); ++i) {
        const MorphTarget& t = model.morphs[i];
        const f32 w = in.weights ? (i < in.weights->size() ? (*in.weights)[i] : 0.0f) : t.rest;
        if (std::fabs(w) < 1e-4f) continue;
        moved = true;
        for (const MorphDelta& d : t.deltas) {
            VertexOffset& o = state.offsets[d.vertex];
            o.position += d.position * w;
            o.normal += d.normal * w;
        }
    }
    ClothInput cloth;
    cloth.palette = in.palette && !in.palette->empty() ? in.palette->data() : nullptr;
    cloth.bones = in.palette ? static_cast<u32>(in.palette->size()) : 0u;
    cloth.position = in.position;
    cloth.rotation = in.rotation;
    cloth.scale = in.scale;
    cloth.dt = dt;
    cloth.time = static_cast<f32>(std::fmod(in.seconds, 4096.0));
    cloth.wind = in.wind;
    cloth.floor = in.floor;
    for (size_t i = 0; i < model.cloth.size(); ++i) updateCloth(model.cloth[i], state.cloth[i], cloth, state.offsets.data());
    const bool draw = moved || (state.active && state.hadPrevious); // one frame more after the last weight went to 0: its velocity
    state.active = moved;
    return draw;
}

} // namespace mealkit::asset
