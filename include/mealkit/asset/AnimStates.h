#pragma once

#include "mealkit/asset/Animation.h"
#include "mealkit/asset/Deform.h"
#include "mealkit/core/Types.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Animation states (docs/ROADMAP.md stage 4 "Animation state table + animation events"): idle/run/jump/attack switching as data.
// View-side only (like samplePose): the result never enters the simulation. No graph editor; the files are text (asset browser opens them).
//
// assets/animation/<set>.anim ("@format anim 1"), one file per character kind (set = file name), source modules' animation/ folders too.
// The first state is the entry state.
//   state idle
//     clip idle
//     -> move if speed > 0.5        ← transitions, checked in order, the first match wins
//     -> wave on push
//   state move
//     blend speed                   ← 1D blend over a parameter: one "clip value" line per clip, indented under it
//       idle 0
//       run 3
//     rootMotion hips               ← root motion (visual offset): this joint's horizontal travel is taken out of the pose, see animRootDelta
//                                     `rootMotion hips sim` = the simulation moves the character by this clip (asset/RootMotion.h): the travel
//                                     is only taken out of the pose; `rootMotion hips sim y` takes out the vertical part too (row.vertical)
//     event 0.5 Footstep            ← at this cycle fraction (0..1), play this feedback reaction
//     -> idle if speed < 0.3 and grounded
//   state strafe
//     blend speed turn              ← 2D blend space: "clip x y" lines, inverse-distance weights over (speed, turn)
//       idle 0 0
//       walk 0 1
//   state wave
//     clip wave
//     loop false                    ← also speed <n>, blendIn <seconds>
//     -> idle if end
// Layers play on top of those states, each with states of its own (the first is its entry state), in the file's order:
//   layer upper
//     mask spine                    ← the joint and everything under it; "mask <joint> <0..1>" for a part, the nearest named joint above counts
//     weight aiming                 ← parameter (or number) 0..1, 1 without the line
//   state none
//     empty                         ← shows what is under the layer; going to and from it fades the layer
//     -> shoot on fire
//   state shoot
//     clip shoot
//     loop false
//     -> none if end
//   layer breath
//     additive                      ← adds how far each clip has moved from its own first frame; "additive <clip>": from that clip's first frame
//   state breathe
//     clip breathe
// Without a mask line a layer moves the whole body. Transitions stay inside a layer, and every layer sees the same parameters and triggers,
// so the game code is the same with layers as without. rootMotion is only for the states before the first layer.
// Conditions: param > < >= <= == != number, "param" (> 0.5), "!param" (< 0.5), "end" (non-looping clip finished), joined by "and".
// Parameters (speed, grounded, ...) and triggers are set by game view code every frame (AnimParams).
namespace mealkit::asset {

inline constexpr const char* kAnimationFolder = "animation"; // kind folder under assets, files are <set>.anim

// Values game view code gives the state table each frame. Triggers are consumed by the next updateAnim
struct AnimParams {
    std::vector<std::pair<std::string, f32>> values;
    std::vector<std::string> triggers;

    void set(std::string_view name, f32 value);
    void set(std::string_view name, bool value) { set(name, value ? 1.0f : 0.0f); }
    void trigger(std::string_view name) { triggers.emplace_back(name); }
    f32 get(std::string_view name) const; // 0 if never set
    bool fired(std::string_view name) const;
};

// Parsed table: sets of states with resolved transition targets
class AnimStates {
public:
    struct Cond {
        enum Op : u8 { Greater, Less, GreaterEq, LessEq, Equal, NotEqual, End };
        Op op = Greater;
        std::string param;
        f32 value = 0.0f;
    };
    struct Transition {
        u32 target = 0;
        std::string trigger; // "on <trigger>" (conds empty)
        std::vector<Cond> conds;
    };
    struct Point {
        std::string clip;
        f32 at = 0.0f;
        f32 at2 = 0.0f; // y of a 2D blend space
    };
    struct State {
        std::string name;
        std::vector<Point> points; // 1 = single clip, more = 1D blend (sorted by at)
        std::string blendParam, blendParam2; // blendParam2 set = 2D blend space (points are not sorted)
        std::string rootMotion;
        bool rootSim = false, rootSimY = false; // the simulation applies the travel (`sim`), vertical too (`sim y`)
        bool empty = false; // layers only: shows what is under the layer
        bool loop = true;
        f32 speed = 1.0f;
        f32 blendIn = 0.15f;
        std::vector<Transition> transitions;
        std::vector<std::pair<f32, std::string>> events; // cycle fraction, feedback reaction
    };
    struct Layer {
        std::string name;
        std::vector<std::pair<std::string, f32>> mask; // joint, weight of it and what is under it. Empty = the whole body
        bool additive = false;
        std::string additiveFrom; // clip whose first frame the difference is taken from ("" = each clip's own)
        std::string weightParam;  // "" = the number
        f32 weight = 1.0f;
        std::vector<State> states;
    };
    struct Set {
        std::string name;
        std::vector<State> states;
        std::vector<Layer> layers; // on top of the states, in this order
    };

    // Parses one .anim file's text as set `setName` (replaces a set of that name). Problems go to errors as "path(line): message";
    // a state or transition with a problem is left out. Returns false if there were problems
    bool parse(std::string_view source, const std::string& path, const std::string& setName, std::vector<std::string>& errors);
    void clear() { m_sets.clear(); }
    // Reads every assets/animation/*.anim (and source modules' ones; returns false if there are none: no sets)
    bool load();
    // Rereads the files when one changed, appeared or went away (checked every 0.25 s of dt). True if reloaded
    bool poll(f64 dt);

    i32 findSet(std::string_view name) const; // -1 if missing
    const Set& set(u32 index) const { return m_sets[index]; }
    u32 setCount() const { return static_cast<u32>(m_sets.size()); }

private:
    std::vector<Set> m_sets;
    unsigned long long m_signature = 0; // file names and times of the last load
    f64 m_check = 0.0;
};

// One character's playback state (view side, kept between frames). set = -1 means not started
struct AnimInstance {
    i32 set = -1;
    u32 state = 0, from = 0;
    f32 phase = 0.0f, fromPhase = 0.0f; // cycles played (looping: wraps by 1)
    f32 blend = 0.0f, fromBlend = 0.0f; // blend parameter value at the last update
    f32 blend2 = 0.0f, fromBlend2 = 0.0f;
    f32 prevPhase = 0.0f;               // phase before the last update (for root motion)
    bool wrapped = false;               // the last update wrapped a looping phase past 1
    f32 fade = 1.0f;                    // 0..1 progress from `from` to `state`
    f32 fadeSeconds = 0.0f;
    std::vector<AnimInstance> layers;   // the playback of each of the set's layers (their own `layers` stay empty)
    f32 weight = 1.0f;                  // a layer's weight at the last update
    // When each event fired last, for what it switches on and off (asset/Attached.h). Kept also when the caller takes no events
    struct Fired {
        std::string event;
        u32 order = 0; // counted up through all layers
    };
    std::vector<Fired> fired;
    u32 order = 0;   // the last one given out (a layer's stays 0)
    u32 entered = 0; // given out when the current state was entered
};

// Advances one character: transitions, playback, events (feedback row names fired this update are appended to events).
// set changes restart at the entry state. Consumes params.triggers. A layer of weight 0 plays on but fires no events.
// The same states, clips, parameters and dt give the same result
void updateAnim(const AnimStates& states, i32 set, const std::vector<AnimationClip>& clips, AnimInstance& anim,
                AnimParams& params, f32 dt, std::vector<std::string>* events = nullptr);
// Current pose, layers included (rest pose if not started)
void animPose(const AnimStates& states, const Skeleton& skeleton, const std::vector<AnimationClip>& clips,
              const AnimInstance& anim, std::vector<JointPose>& out);
// Morph target weights of the same moment (faces: asset/Deform.h). Clips that move no targets count with the rest weights,
// in a layer they leave the face as it is. A layer's mask is about joints: its shape keys count whole
void animMorphs(const AnimStates& states, const std::vector<MorphTarget>& targets, const std::vector<AnimationClip>& clips,
                const AnimInstance& anim, std::vector<f32>& out);

// Root motion of the last updateAnim, as a visual offset (docs/DECISIONS.md 2026-11-25): the horizontal travel of the current state's
// rootMotion joint over that update, in skeleton space, summed over the blended clips. The pose from animPose has this travel taken out
// (animPose strips the joint), so the character stays on the simulation position; add the delta to an asset::RootOffset (optionally through
// a MotionWarp) and draw the model displaced by it. Zero for states without rootMotion and for `rootMotion <joint> sim`, where the simulation
// moves the character. A fading-out state contributes nothing
Vec3 animRootDelta(const AnimStates& states, const Skeleton& skeleton, const std::vector<AnimationClip>& clips, const AnimInstance& anim);

} // namespace mealkit::asset
