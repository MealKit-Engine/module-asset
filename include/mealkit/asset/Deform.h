#pragma once

#include "mealkit/asset/Cloth.h"
#include "mealkit/asset/MeshData.h"

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Vertices that move on their own on top of the skeleton: morph targets (Blender shape keys: faces, lip sync) and cloth (asset/Cloth.h).
// View only, blended on the CPU, the renderer adds the result before the skin (docs/DECISIONS.md 2026-12-29).
//   std::vector<f32> weights;
//   asset::restMorphs(model.morphs, weights);                 // or animMorphs / sampleMorphs: what the clips say
//   asset::setMorph(model.morphs, weights, "smile", 0.7f);    // game code on top
//   render::addDeformed(out, model, instance, palette, &weights, deforms.at(entity), ...)
namespace mealkit::asset {

struct Model;

inline constexpr u32 kMaxMorphTargets = 256;
inline constexpr u32 kDeformedVertexBudget = 16384; // per model: above it, loading warns (12 to 24 bytes and some CPU time per vertex and frame)

struct MorphDelta {
    u32 vertex = 0;
    Vec3 position, normal;
};
struct MorphTarget {
    std::string name;  // the shape key's
    f32 rest = 0.0f;   // weight without a clip (glTF mesh weights)
    std::vector<MorphDelta> deltas; // only the vertices it moves
};

i32 findMorph(const std::vector<MorphTarget>& targets, std::string_view name); // -1 if missing
void restMorphs(const std::vector<MorphTarget>& targets, std::vector<f32>& weights);
// false if the model has no such target (a model without a face just doesn't move)
bool setMorph(const std::vector<MorphTarget>& targets, std::vector<f32>& weights, std::string_view name, f32 weight);

// Weights for a face without clips, from view time: a blink every 2 to 6 seconds, and a mouth that opens and closes like speech (0..1) while a line is
// spoken or shown. seed: any number per character, so that two don't blink together
f32 blinkWeight(f64 seconds, u32 seed);
f32 talkWeight(f64 seconds, u32 seed);

// One drawn model's moving vertices, kept between frames
struct DeformState {
    std::vector<VertexOffset> offsets, previous; // the model's first movedVertices; previous: one frame before (motion blur, TAA)
    std::vector<ClothState> cloth;
    f64 seconds = -1.0; // of the last update
    bool active = false, hadPrevious = false;
};

struct DeformInput {
    const std::vector<BoneMatrix>* palette = nullptr; // null or empty: no skeleton
    const std::vector<f32>* weights = nullptr;        // per morph target, null: rest weights
    Vec3 position;
    Quat rotation;
    Vec3 scale{1, 1, 1};
    f64 seconds = 0.0; // view time. The same time again (a second view of one frame, a paused game) moves nothing
    Vec3 wind;         // m/s
    f32 floor = -1e30f;
};
// Updates state.offsets. False if nothing is moved (no cloth, every weight 0): draw without offsets
bool deform(const Model& model, DeformState& state, const DeformInput& in);

// The states of everything drawn, by a key of the caller's (an entity id). One per scene view, begin() once per frame: states not used for a second go
class DeformStates {
public:
    void begin(f64 seconds, Vec3 wind) { // wind in m/s: windVelocity
        m_seconds = seconds;
        m_wind = wind;
        for (auto it = m_states.begin(); it != m_states.end();)
            it = it->second.seconds >= 0.0 && (seconds > it->second.seconds + 1.0 || seconds < it->second.seconds) ? m_states.erase(it) : std::next(it);
    }
    DeformState& at(u64 key) { return m_states[key]; }
    f64 seconds() const { return m_seconds; }
    Vec3 wind() const { return m_wind; }
    void clear() { m_states.clear(); }

private:
    std::unordered_map<u64, DeformState> m_states;
    f64 m_seconds = 0.0;
    Vec3 m_wind;
};
// The scene's wind (direction, strength 1 = a fresh breeze) as the speed cloth feels
inline Vec3 windVelocity(Vec3 direction, f32 strength) { return normalize(Vec3{direction.x, 0.0f, direction.z}) * (strength * 4.0f); }

} // namespace mealkit::asset
