#include "mealkit/asset/AnimStates.h"

#include "mealkit/asset/AnimIk.h"

#include "mealkit/core/Log.h"
#include "mealkit/core/TextFormat.h"
#include "mealkit/platform/Paths.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace mealkit::asset {
namespace {

constexpr f64 kTableCheckSeconds = 0.25;

bool number(std::string_view s, f32& out) {
    // strtof: Apple's libc++ has no float std::from_chars
    const std::string text(s);
    char* end = nullptr;
    out = std::strtof(text.c_str(), &end);
    return !text.empty() && end == text.c_str() + text.size();
}

// "speed > 0.5", "grounded", "!grounded", "end"
bool parseCond(const std::vector<std::string_view>& w, AnimStates::Cond& out) {
    using Cond = AnimStates::Cond;
    if (w.size() == 1) {
        if (w[0] == "end") return out.op = Cond::End, true;
        const bool negate = w[0][0] == '!';
        out.param = std::string(w[0].substr(negate ? 1 : 0));
        out.op = negate ? Cond::Less : Cond::Greater;
        out.value = 0.5f;
        return !out.param.empty();
    }
    if (w.size() != 3 || !number(w[2], out.value)) return false;
    static constexpr std::pair<std::string_view, Cond::Op> kOps[] = {{">", Cond::Greater},   {"<", Cond::Less},
                                                                     {">=", Cond::GreaterEq}, {"<=", Cond::LessEq},
                                                                     {"==", Cond::Equal},     {"!=", Cond::NotEqual}};
    for (const auto& [text, op] : kOps)
        if (w[1] == text) {
            out.op = op;
            out.param = std::string(w[0]);
            return true;
        }
    return false;
}

const AnimationClip* clipOf(const std::vector<AnimationClip>& clips, const AnimStates::Point& p) { return findClip(clips, p.clip); }

struct Weight {
    u32 point;
    f32 weight;
};

// Blend weights of a state's points for the parameter values: 1D = the two bracketing points, 2D = inverse squared distance
void weightsOf(const AnimStates::State& s, f32 x, f32 y, std::vector<Weight>& out) {
    out.clear();
    const u32 n = static_cast<u32>(s.points.size());
    if (n == 0) return;
    if (n == 1) {
        out.push_back({0, 1.0f});
        return;
    }
    if (!s.blendParam2.empty()) {
        f32 total = 0.0f;
        for (u32 i = 0; i < n; ++i) {
            const f32 dx = x - s.points[i].at, dy = y - s.points[i].at2;
            const f32 d2 = dx * dx + dy * dy;
            if (d2 < 1e-8f) { // on a point: exactly that clip
                out.assign(1, {i, 1.0f});
                return;
            }
            out.push_back({i, 1.0f / d2});
            total += out.back().weight;
        }
        for (Weight& w : out) w.weight /= total;
        return;
    }
    if (x <= s.points[0].at) {
        out.push_back({0, 1.0f});
        return;
    }
    if (x >= s.points[n - 1].at) {
        out.push_back({n - 1, 1.0f});
        return;
    }
    for (u32 i = 1; i < n; ++i)
        if (x <= s.points[i].at) {
            const f32 span = s.points[i].at - s.points[i - 1].at;
            const f32 w = span > 0.0f ? (x - s.points[i - 1].at) / span : 0.0f;
            out.push_back({i - 1, 1.0f - w});
            if (w > 0.0f) out.push_back({i, w});
            return;
        }
}

// Seconds of one cycle (blend: weighted mean of the active clips' lengths)
f32 cycleSeconds(const AnimStates::State& s, const std::vector<AnimationClip>& clips, f32 x, f32 y) {
    thread_local std::vector<Weight> weights;
    weightsOf(s, x, y, weights);
    f32 seconds = 0.0f;
    for (const Weight& w : weights) {
        const AnimationClip* c = clipOf(clips, s.points[w.point]);
        seconds += (c ? c->duration : 0.0f) * w.weight;
    }
    return seconds;
}

bool finished(const AnimStates::State& s, f32 phase) { return !s.loop && phase >= 1.0f; }

bool passes(const AnimStates::Transition& t, const AnimStates::State& s, f32 phase, const AnimParams& params) {
    using Cond = AnimStates::Cond;
    if (!t.trigger.empty()) return params.fired(t.trigger);
    for (const Cond& c : t.conds) {
        const f32 v = c.op == Cond::End ? 0.0f : params.get(c.param);
        bool ok = false;
        switch (c.op) {
        case Cond::Greater: ok = v > c.value; break;
        case Cond::Less: ok = v < c.value; break;
        case Cond::GreaterEq: ok = v >= c.value; break;
        case Cond::LessEq: ok = v <= c.value; break;
        case Cond::Equal: ok = v == c.value; break;
        case Cond::NotEqual: ok = v != c.value; break;
        case Cond::End: ok = finished(s, phase); break;
        }
        if (!ok) return false;
    }
    return !t.conds.empty();
}

// Advances phase by dt; fires events crossed in (old, new]
void advance(const AnimStates::State& s, const std::vector<AnimationClip>& clips, f32 blend, f32 blend2, f32 dt, f32& phase,
             std::vector<std::string>* events, bool* wrapped = nullptr) {
    const f32 seconds = cycleSeconds(s, clips, blend, blend2);
    const f32 before = phase;
    phase += seconds > 0.0f ? dt * s.speed / seconds : 0.0f;
    if (!s.loop) phase = std::min(phase, 1.0f);
    if (events && phase > before)
        for (const auto& [at, name] : s.events)
            for (f32 k = std::floor(before - at) + 1.0f; k + at <= phase; k += 1.0f)
                if (k + at > before) events->push_back(name);
    if (s.loop && phase >= 1.0f) {
        phase -= std::floor(phase);
        if (wrapped) *wrapped = true;
    }
}

void statePose(const AnimStates::State& s, const Skeleton& skeleton, const std::vector<AnimationClip>& clips, f32 phase,
               f32 blend, f32 blend2, std::vector<JointPose>& out) {
    thread_local std::vector<JointPose> next;
    thread_local std::vector<Weight> weights;
    if (s.points.empty()) return restPose(skeleton, out);
    weightsOf(s, blend, blend2, weights);
    f32 sum = 0.0f;
    for (const Weight& w : weights) {
        if (w.weight <= 0.0f) continue;
        std::vector<JointPose>& dst = sum == 0.0f ? out : next;
        const AnimationClip* clip = clipOf(clips, s.points[w.point]);
        if (clip) samplePose(skeleton, *clip, phase * clip->duration, s.loop, dst);
        else restPose(skeleton, dst);
        if (sum > 0.0f) blendPoses(out, next, w.weight / (sum + w.weight), out); // per joint, so out may alias a
        sum += w.weight;
    }
    if (sum == 0.0f) restPose(skeleton, out);
    if (s.rootMotion.empty()) return;
    const i32 joint = findJoint(skeleton, s.rootMotion);
    stripRootMotion(skeleton, joint, out);
    if (s.rootSimY && joint >= 0) out[static_cast<size_t>(joint)].translation.y = skeleton.joints[static_cast<size_t>(joint)].rest.translation.y;
}

// How far a pose is from another, as a pose to put on top of any: rotations in the parent's space, scale as a factor
JointPose difference(const JointPose& from, const JointPose& to) {
    const auto ratio = [](f32 a, f32 b) { return std::fabs(a) > 1e-6f ? b / a : 1.0f; };
    const Quat back{-from.rotation.x, -from.rotation.y, -from.rotation.z, from.rotation.w};
    return {to.translation - from.translation,
            to.rotation * back,
            {ratio(from.scale.x, to.scale.x), ratio(from.scale.y, to.scale.y), ratio(from.scale.z, to.scale.z)}};
}

JointPose mix(const JointPose& a, const JointPose& b, f32 t) {
    return {lerp(a.translation, b.translation, t), nlerp(a.rotation, b.rotation, t), lerp(a.scale, b.scale, t)};
}

// An additive layer's state: the differences of its clips, blended. Nothing for an empty state or a missing clip
void stateDifference(const AnimStates::Layer& layer, const AnimStates::State& s, const Skeleton& skeleton, const std::vector<AnimationClip>& clips,
                     f32 phase, f32 blend, f32 blend2, std::vector<JointPose>& out) {
    thread_local std::vector<JointPose> first, pose;
    thread_local std::vector<Weight> weights;
    out.assign(skeleton.joints.size(), JointPose{});
    weightsOf(s, blend, blend2, weights);
    f32 sum = 0.0f;
    for (const Weight& w : weights) {
        if (w.weight <= 0.0f) continue;
        sum += w.weight;
        const AnimationClip* clip = clipOf(clips, s.points[w.point]);
        const AnimationClip* from = layer.additiveFrom.empty() ? clip : findClip(clips, layer.additiveFrom);
        if (clip && from) {
            samplePose(skeleton, *from, 0.0f, false, first);
            samplePose(skeleton, *clip, phase * clip->duration, s.loop, pose);
        }
        for (size_t j = 0; j < out.size(); ++j) out[j] = mix(out[j], clip && from ? difference(first[j], pose[j]) : JointPose{}, w.weight / sum);
    }
}

// The layer's weight on each joint: what the nearest named joint at or above it says, 0 when none does
void maskWeights(const AnimStates::Layer& layer, const Skeleton& skeleton, std::vector<f32>& out) {
    out.assign(skeleton.joints.size(), layer.mask.empty() ? 1.0f : -1.0f);
    for (const auto& [name, weight] : layer.mask)
        if (const i32 joint = findJoint(skeleton, name); joint >= 0) out[static_cast<size_t>(joint)] = weight;
    for (size_t j = 0; j < out.size(); ++j) {
        const i32 parent = skeleton.joints[j].parent; // parents come first
        if (out[j] < 0.0f) out[j] = parent >= 0 ? out[static_cast<size_t>(parent)] : 0.0f;
    }
}

// What a layer plays: its state and, while it fades in, the one before
struct LayerPlay {
    const AnimStates::State* state = nullptr;
    const AnimStates::State* from = nullptr; // null = not fading
    f32 fade = 1.0f;
};
bool layerPlay(const AnimStates::Layer& layer, const AnimInstance& anim, LayerPlay& out) {
    if (anim.set < 0 || anim.weight <= 0.0f || anim.state >= layer.states.size()) return false;
    out.state = &layer.states[anim.state];
    if (anim.fade < 1.0f && anim.from < layer.states.size()) out.from = &layer.states[anim.from], out.fade = anim.fade;
    return !out.state->empty || (out.from && !out.from->empty);
}

void addLayerPose(const AnimStates::Layer& layer, const Skeleton& skeleton, const std::vector<AnimationClip>& clips, const AnimInstance& anim,
                  std::vector<JointPose>& out) {
    LayerPlay play;
    if (!layerPlay(layer, anim, play)) return;
    thread_local std::vector<JointPose> pose, before;
    thread_local std::vector<f32> mask;
    maskWeights(layer, skeleton, mask);
    const size_t count = std::min(out.size(), skeleton.joints.size());
    if (layer.additive) {
        stateDifference(layer, *play.state, skeleton, clips, anim.phase, anim.blend, anim.blend2, pose);
        if (play.from) {
            stateDifference(layer, *play.from, skeleton, clips, anim.fromPhase, anim.fromBlend, anim.fromBlend2, before);
            blendPoses(before, pose, play.fade, pose);
        }
        for (size_t j = 0; j < count; ++j) {
            const f32 w = mask[j] * anim.weight;
            if (w <= 0.0f) continue;
            const JointPose d = mix(JointPose{}, pose[j], w);
            out[j].translation += d.translation;
            out[j].rotation = d.rotation * out[j].rotation;
            out[j].scale = {out[j].scale.x * d.scale.x, out[j].scale.y * d.scale.y, out[j].scale.z * d.scale.z};
        }
        return;
    }
    // An empty state has no pose of its own: the other one covers as much as it is faded in
    f32 cover = 1.0f;
    if (!play.state->empty) statePose(*play.state, skeleton, clips, anim.phase, anim.blend, anim.blend2, pose);
    if (play.from && !play.from->empty) {
        statePose(*play.from, skeleton, clips, anim.fromPhase, anim.fromBlend, anim.fromBlend2, play.state->empty ? pose : before);
        if (play.state->empty) cover = 1.0f - play.fade;
        else blendPoses(before, pose, play.fade, pose);
    } else if (play.from) {
        cover = play.fade;
    }
    for (size_t j = 0; j < count; ++j) {
        const f32 w = mask[j] * anim.weight * cover;
        if (w >= 1.0f) out[j] = pose[j];
        else if (w > 0.0f) out[j] = mix(out[j], pose[j], w);
    }
}

void stateMorphs(const AnimStates::State& s, const std::vector<MorphTarget>& targets, const std::vector<AnimationClip>& clips, f32 phase,
                 f32 blend, f32 blend2, std::vector<f32>& out) {
    thread_local std::vector<Weight> weights;
    thread_local std::vector<f32> sample;
    out.assign(targets.size(), 0.0f);
    weightsOf(s, blend, blend2, weights); // their sum is 1
    f32 rest = 1.0f;
    for (const Weight& w : weights) {
        const AnimationClip* clip = clipOf(clips, s.points[w.point]);
        if (!clip) continue;
        sampleMorphs(*clip, static_cast<u32>(targets.size()), phase * clip->duration, s.loop, sample);
        if (sample.empty()) continue;
        for (size_t i = 0; i < out.size(); ++i) out[i] += sample[i] * w.weight;
        rest -= w.weight;
    }
    if (rest > 1e-4f)
        for (size_t i = 0; i < out.size(); ++i) out[i] += targets[i].rest * rest;
}

// Shape keys of a layer's clips that move any: in their place, or for an additive layer the difference on top
void addLayerMorphs(const AnimStates::Layer& layer, const std::vector<MorphTarget>& targets, const std::vector<AnimationClip>& clips,
                    const AnimInstance& anim, std::vector<f32>& out) {
    LayerPlay play;
    if (!layerPlay(layer, anim, play)) return;
    thread_local std::vector<Weight> weights;
    thread_local std::vector<f32> sample, first, sum;
    const u32 count = static_cast<u32>(targets.size());
    sum.assign(count, 0.0f);
    f32 cover = 0.0f;
    const AnimationClip* reference = layer.additiveFrom.empty() ? nullptr : findClip(clips, layer.additiveFrom);
    const auto add = [&](const AnimStates::State& s, f32 phase, f32 blend, f32 blend2, f32 part) {
        weightsOf(s, blend, blend2, weights);
        for (const Weight& w : weights) {
            const AnimationClip* clip = clipOf(clips, s.points[w.point]);
            if (!clip) continue;
            sampleMorphs(*clip, count, phase * clip->duration, s.loop, sample);
            if (sample.empty()) continue;
            if (layer.additive) {
                const AnimationClip* from = layer.additiveFrom.empty() ? clip : reference;
                if (!from) continue;
                sampleMorphs(*from, count, 0.0f, false, first);
                for (u32 i = 0; i < count; ++i) sample[i] -= first.empty() ? targets[i].rest : first[i];
            }
            for (u32 i = 0; i < count; ++i) sum[i] += sample[i] * w.weight * part;
            cover += w.weight * part;
        }
    };
    add(*play.state, anim.phase, anim.blend, anim.blend2, play.fade);
    if (play.from) add(*play.from, anim.fromPhase, anim.fromBlend, anim.fromBlend2, 1.0f - play.fade);
    const f32 kept = layer.additive ? 1.0f : std::max(0.0f, 1.0f - cover * anim.weight);
    for (u32 i = 0; i < count; ++i) out[i] = out[i] * kept + sum[i] * anim.weight;
}

// One update of the states before the first layer, or of one layer
void updateStates(const std::vector<AnimStates::State>& states, const std::vector<AnimationClip>& clips, AnimInstance& anim, const AnimParams& params,
                  f32 dt, std::vector<std::string>* events, u32& order) {
    const AnimStates::State* current = &states[anim.state];
    for (const AnimStates::Transition& t : current->transitions) {
        if (t.target == anim.state || !passes(t, *current, anim.phase, params)) continue;
        // Back to the state still fading out, with an empty one of the two: the layer goes on from as much as it covers now (a fire button tapped)
        const bool back = anim.fade < 1.0f && t.target == anim.from && (current->empty || states[t.target].empty);
        const f32 reached = back ? 1.0f - anim.fade : 0.0f;
        anim.from = anim.state;
        anim.fromPhase = anim.phase;
        anim.fromBlend = anim.blend;
        anim.fromBlend2 = anim.blend2;
        anim.state = t.target;
        anim.phase = 0.0f;
        current = &states[anim.state];
        anim.fadeSeconds = current->blendIn;
        anim.fade = anim.fadeSeconds > 0.0f ? reached : 1.0f;
        anim.entered = ++order;
        break;
    }
    anim.blend = current->blendParam.empty() ? 0.0f : params.get(current->blendParam);
    anim.blend2 = current->blendParam2.empty() ? 0.0f : params.get(current->blendParam2);
    anim.prevPhase = anim.phase;
    anim.wrapped = false;
    thread_local std::vector<std::string> fired;
    fired.clear();
    advance(*current, clips, anim.blend, anim.blend2, dt, anim.phase, &fired, &anim.wrapped);
    if (anim.weight <= 0.0f) fired.clear(); // a layer that isn't seen
    for (std::string& event : fired) {
        const auto known = std::find_if(anim.fired.begin(), anim.fired.end(), [&](const AnimInstance::Fired& f) { return f.event == event; });
        if (known != anim.fired.end()) known->order = ++order;
        else anim.fired.push_back({event, ++order});
        if (events) events->push_back(std::move(event));
    }
    if (anim.fade < 1.0f) {
        advance(states[anim.from], clips, anim.fromBlend, anim.fromBlend2, dt, anim.fromPhase, nullptr); // fading-out state fires no events
        anim.fade = std::min(1.0f, anim.fade + dt / anim.fadeSeconds);
    }
}

} // namespace

void AnimParams::set(std::string_view name, f32 value) {
    for (auto& [n, v] : values)
        if (n == name) {
            v = value;
            return;
        }
    values.emplace_back(name, value);
}

f32 AnimParams::get(std::string_view name) const {
    for (const auto& [n, v] : values)
        if (n == name) return v;
    return 0.0f;
}

bool AnimParams::fired(std::string_view name) const {
    return std::find(triggers.begin(), triggers.end(), name) != triggers.end();
}

bool AnimStates::parse(std::string_view source, const std::string& path, const std::string& setName, std::vector<std::string>& errors) {
    text::LineReader r(source, text::kAnim, path);
    Set set{setName, {}, {}};
    constexpr size_t kOwn = ~size_t{0}; // the states before the first layer
    size_t layer = kOwn;                // whose states are being read
    const auto statesOf = [&](size_t of) -> std::vector<State>& { return of == kOwn ? set.states : set.layers[of].states; };
    struct Pending {
        size_t layer;
        u32 state;
        u32 line;
        std::vector<std::string_view> words; // after "->"
    };
    std::vector<Pending> pending; // transitions, resolved once every state exists
    std::vector<std::string_view> w;
    text::Line line;
    State* state = nullptr;
    u32 blendIndent = 0;  // indentation of the "blend" line while its clip lines follow (0 = none)
    bool blend2d = false;
    bool layerHead = false; // after a "layer" line, before its first state
    while (r.next(line)) {
        if (blendIndent && line.indent > blendIndent && state) { // "clip x [y]" under blend
            text::splitWords(line.text, w);
            Point p{std::string(w[0]), 0.0f, 0.0f};
            if (w.size() != (blend2d ? 3u : 2u) || !text::parseNumber(w[1], p.at) || (blend2d && !text::parseNumber(w[2], p.at2)))
                r.error(line, blend2d ? "expected \"<clip> <x> <y>\" under a 2D blend" : "expected \"<clip> <value>\" under blend");
            else state->points.push_back(std::move(p));
            continue;
        }
        if (blendIndent && state && !blend2d)
            std::stable_sort(state->points.begin(), state->points.end(), [](const Point& x, const Point& y) { return x.at < y.at; });
        blendIndent = 0;
        text::splitWords(line.text, w);
        const std::string_view key = w[0];
        if (line.indent == 0) {
            state = nullptr;
            layerHead = false;
            if ((key != "state" && key != "layer") || w.size() != 2) {
                r.error(line, "expected \"state <name>\" or \"layer <name>\"");
                continue;
            }
            if (key == "layer") {
                for (const Layer& l : set.layers)
                    if (l.name == w[1]) r.error(line, "layer '" + std::string(w[1]) + "' is defined twice");
                layer = set.layers.size();
                set.layers.push_back({});
                set.layers.back().name = std::string(w[1]);
                layerHead = true;
                continue;
            }
            std::vector<State>& states = statesOf(layer);
            for (const State& s : states)
                if (s.name == w[1]) r.error(line, "state '" + std::string(w[1]) + "' is defined twice");
            states.push_back({});
            state = &states.back();
            state->name = std::string(w[1]);
            continue;
        }
        f32 value = 0.0f;
        if (layerHead) {
            Layer& l = set.layers.back();
            if (key == "mask") {
                const bool ok = w.size() == 2 || (w.size() == 3 && text::parseNumber(w[2], value) && value >= 0.0f && value <= 1.0f);
                if (ok) l.mask.emplace_back(std::string(w[1]), w.size() == 3 ? value : 1.0f);
                else r.error(line, "expected \"mask <joint>\" or \"mask <joint> <weight 0 to 1>\"");
            } else if (key == "additive" && w.size() <= 2) {
                l.additive = true;
                l.additiveFrom = w.size() == 2 ? std::string(w[1]) : std::string();
            } else if (key == "weight" && w.size() == 2) {
                const bool fixed = text::parseNumber(w[1], value);
                if (fixed && (value < 0.0f || value > 1.0f)) r.error(line, "weight is a parameter or a number from 0 to 1");
                else if (fixed) l.weight = value, l.weightParam.clear();
                else l.weightParam = std::string(w[1]);
            } else {
                r.error(line, "unknown line \"" + std::string(line.text) + "\" of a layer (mask, additive, weight)");
            }
            continue;
        }
        if (!state) {
            r.error(line, "a line before the first state");
            continue;
        }
        auto one = [&](const char* what) {
            if (w.size() == 2) return true;
            r.error(line, std::string("expected \"") + std::string(key) + " <" + what + ">\"");
            return false;
        };
        if (key == "->") {
            pending.push_back({layer, static_cast<u32>(statesOf(layer).size() - 1), line.number, {w.begin() + 1, w.end()}});
        } else if (key == "empty" && w.size() == 1) {
            if (layer == kOwn) r.error(line, "only a state of a layer can be empty");
            else state->empty = true;
        } else if (key == "clip") {
            if (one("clip")) state->points.assign(1, {std::string(w[1]), 0.0f, 0.0f});
        } else if (key == "blend") {
            if (w.size() < 2 || w.size() > 3) {
                r.error(line, "expected \"blend <param>\" or \"blend <param x> <param y>\"");
                continue;
            }
            state->points.clear();
            state->blendParam = std::string(w[1]);
            state->blendParam2 = w.size() == 3 ? std::string(w[2]) : std::string();
            blend2d = w.size() == 3;
            blendIndent = line.indent;
        } else if (key == "event") {
            if (w.size() != 3 || !text::parseNumber(w[1], value) || value < 0.0f || value >= 1.0f)
                r.error(line, "expected \"event <cycle fraction 0 to below 1> <reaction>\"");
            else state->events.emplace_back(value, std::string(w[2]));
        } else if (key == "loop") {
            if (one("true|false")) {
                if (w[1] == "true" || w[1] == "false") state->loop = w[1] == "true";
                else r.error(line, "loop is true or false");
            }
        } else if (key == "speed" || key == "blendIn") {
            if (!one("number")) continue;
            if (!text::parseNumber(w[1], value)) r.error(line, std::string(key) + " is a number");
            else if (key == "speed") state->speed = value;
            else state->blendIn = std::max(0.0f, value);
        } else if (key == "rootMotion" && layer != kOwn) {
            r.error(line, "rootMotion is only for the states before the first layer");
        } else if (key == "rootMotion") {
            const bool sim = w.size() >= 3 && w[2] == "sim", simY = sim && w.size() == 4 && w[3] == "y";
            if (w.size() != 2 && !(sim && w.size() == 3) && !simY) {
                r.error(line, "expected \"rootMotion <joint>\", \"rootMotion <joint> sim\" or \"rootMotion <joint> sim y\"");
                continue;
            }
            state->rootMotion = std::string(w[1]);
            state->rootSim = sim;
            state->rootSimY = simY;
        } else {
            r.error(line, "unknown line \"" + std::string(line.text) + "\" (clip, blend, empty, loop, speed, blendIn, rootMotion, event, ->)");
        }
    }
    if (blendIndent && state && !blend2d)
        std::stable_sort(state->points.begin(), state->points.end(), [](const Point& x, const Point& y) { return x.at < y.at; });
    for (const State& s : set.states)
        if (s.points.empty()) r.error(0, "state '" + s.name + "' has no clip");
    if (set.states.empty() && !set.layers.empty()) r.error(0, "layers need states to play on: put some before the first layer");
    for (Layer& l : set.layers) {
        if (l.states.empty()) r.error(0, "layer '" + l.name + "' has no states");
        for (State& s : l.states) {
            if (s.points.empty() != s.empty)
                r.error(0, "state '" + s.name + "' of layer '" + l.name + (s.empty ? "' is empty and has a clip" : "' has no clip (write \"empty\" for none)"));
            s.empty = s.points.empty();
        }
    }
    for (const Pending& p : pending) {
        std::vector<State>& states = statesOf(p.layer);
        State& from = states[p.state];
        const std::vector<std::string_view>& tw = p.words;
        if (tw.empty()) {
            r.error(p.line, "expected \"-> <state> if <condition>\" or \"-> <state> on <trigger>\"");
            continue;
        }
        const auto target = std::find_if(states.begin(), states.end(), [&](const State& s) { return s.name == tw[0]; });
        if (target == states.end()) {
            r.error(p.line, "transition to unknown state '" + std::string(tw[0]) + (p.layer == kOwn ? "'" : "' of layer '" + set.layers[p.layer].name + "'"));
            continue;
        }
        Transition t;
        t.target = static_cast<u32>(target - states.begin());
        bool ok = tw.size() >= 3 && (tw[1] == "if" || tw[1] == "on");
        if (ok && tw[1] == "on") {
            ok = tw.size() == 3;
            t.trigger = std::string(tw[2]);
        } else if (ok) {
            std::vector<std::string_view> part;
            for (size_t i = 2; i <= tw.size() && ok; ++i) {
                if (i == tw.size() || tw[i] == "and") {
                    Cond c;
                    ok = parseCond(part, c);
                    t.conds.push_back(std::move(c));
                    part.clear();
                } else {
                    part.push_back(tw[i]);
                }
            }
        }
        if (ok) from.transitions.push_back(std::move(t));
        else r.error(p.line, "expected \"-> <state> if <condition>\" or \"-> <state> on <trigger>\"");
    }
    const i32 existing = findSet(setName);
    if (existing >= 0) m_sets[static_cast<u32>(existing)] = std::move(set);
    else m_sets.push_back(std::move(set));
    errors.insert(errors.end(), r.errors().begin(), r.errors().end());
    return r.errors().empty();
}

namespace {
unsigned long long filesSignature(const std::vector<AssetFile>& files) {
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&](unsigned long long v) { h = (h ^ v) * 1099511628211ull; };
    for (const AssetFile& f : files) {
        for (char c : f.asset) mix(static_cast<unsigned char>(c));
        mix(fileWriteTime(f.path));
    }
    return h;
}
} // namespace

bool AnimStates::load() {
    const std::vector<AssetFile> files = listAssetFiles(kAnimationFolder, ".anim");
    m_signature = filesSignature(files);
    m_sets.clear();
    std::vector<std::string> errors;
    for (const AssetFile& f : files) {
        std::string source;
        if (!readTextFile(f.path, source)) {
            errors.push_back(f.asset + ": can't read");
            continue;
        }
        parse(source, f.asset, fileStem(f.asset), errors);
    }
    for (const std::string& e : errors) MEALKIT_WARN("Animation: %s", e.c_str());
    return !files.empty();
}

bool AnimStates::poll(f64 dt) {
    m_check -= dt;
    if (m_check > 0.0) return false;
    m_check = kTableCheckSeconds;
    if (filesSignature(listAssetFiles(kAnimationFolder, ".anim")) == m_signature) return false;
    load();
    MEALKIT_INFO("Animation: %u set(s) from assets/%s", setCount(), kAnimationFolder);
    return true;
}

i32 AnimStates::findSet(std::string_view name) const {
    for (size_t i = 0; i < m_sets.size(); ++i)
        if (m_sets[i].name == name) return static_cast<i32>(i);
    return -1;
}

void updateAnim(const AnimStates& states, i32 set, const std::vector<AnimationClip>& clips, AnimInstance& anim,
                AnimParams& params, f32 dt, std::vector<std::string>* events) {
    if (set < 0 || static_cast<u32>(set) >= states.setCount() || states.set(static_cast<u32>(set)).states.empty()) {
        anim = {};
        params.triggers.clear();
        return;
    }
    const AnimStates::Set& s = states.set(static_cast<u32>(set));
    if (anim.set != set || anim.state >= s.states.size() || anim.from >= s.states.size()) {
        anim = {};
        anim.set = set;
    }
    u32 order = anim.order;
    updateStates(s.states, clips, anim, params, dt, events, order);
    anim.layers.resize(s.layers.size());
    for (size_t i = 0; i < s.layers.size(); ++i) {
        const AnimStates::Layer& layer = s.layers[i];
        AnimInstance& play = anim.layers[i];
        if (play.set != set || play.state >= layer.states.size() || play.from >= layer.states.size()) {
            play = {};
            play.set = set;
        }
        if (layer.states.empty()) continue; // its states had problems
        play.weight = std::clamp(layer.weightParam.empty() ? layer.weight : params.get(layer.weightParam), 0.0f, 1.0f);
        updateStates(layer.states, clips, play, params, dt, events, order);
    }
    anim.order = order;
    params.triggers.clear();
}

void animPose(const AnimStates& states, const Skeleton& skeleton, const std::vector<AnimationClip>& clips,
              const AnimInstance& anim, std::vector<JointPose>& out) {
    if (anim.set < 0 || static_cast<u32>(anim.set) >= states.setCount()) return restPose(skeleton, out);
    const AnimStates::Set& s = states.set(static_cast<u32>(anim.set));
    if (anim.state >= s.states.size()) return restPose(skeleton, out);
    statePose(s.states[anim.state], skeleton, clips, anim.phase, anim.blend, anim.blend2, out);
    if (anim.fade < 1.0f && anim.from < s.states.size()) {
        thread_local std::vector<JointPose> before;
        statePose(s.states[anim.from], skeleton, clips, anim.fromPhase, anim.fromBlend, anim.fromBlend2, before);
        blendPoses(before, out, anim.fade, out);
    }
    for (size_t i = 0; i < std::min(s.layers.size(), anim.layers.size()); ++i) addLayerPose(s.layers[i], skeleton, clips, anim.layers[i], out);
}

void animMorphs(const AnimStates& states, const std::vector<MorphTarget>& targets, const std::vector<AnimationClip>& clips,
                const AnimInstance& anim, std::vector<f32>& out) {
    restMorphs(targets, out);
    if (targets.empty() || anim.set < 0 || static_cast<u32>(anim.set) >= states.setCount()) return;
    const AnimStates::Set& s = states.set(static_cast<u32>(anim.set));
    if (anim.state >= s.states.size()) return;
    stateMorphs(s.states[anim.state], targets, clips, anim.phase, anim.blend, anim.blend2, out);
    if (anim.fade < 1.0f && anim.from < s.states.size()) {
        thread_local std::vector<f32> before;
        stateMorphs(s.states[anim.from], targets, clips, anim.fromPhase, anim.fromBlend, anim.fromBlend2, before);
        for (size_t i = 0; i < out.size(); ++i) out[i] = lerp(before[i], out[i], anim.fade);
    }
    for (size_t i = 0; i < std::min(s.layers.size(), anim.layers.size()); ++i) addLayerMorphs(s.layers[i], targets, clips, anim.layers[i], out);
}

Vec3 animRootDelta(const AnimStates& states, const Skeleton& skeleton, const std::vector<AnimationClip>& clips, const AnimInstance& anim) {
    if (anim.set < 0 || static_cast<u32>(anim.set) >= states.setCount()) return {};
    const AnimStates::Set& set = states.set(static_cast<u32>(anim.set));
    if (anim.state >= set.states.size()) return {};
    const AnimStates::State& s = set.states[anim.state];
    if (s.rootMotion.empty() || s.rootSim) return {};
    const i32 joint = findJoint(skeleton, s.rootMotion);
    if (joint < 0) return {};
    thread_local std::vector<Weight> weights;
    weightsOf(s, anim.blend, anim.blend2, weights);
    Vec3 delta{};
    for (const Weight& w : weights) {
        const AnimationClip* clip = clipOf(clips, s.points[w.point]);
        if (!clip) continue;
        const f32 to = (anim.phase + (anim.wrapped ? 1.0f : 0.0f)) * clip->duration;
        Vec3 d = clipRootDelta(skeleton, *clip, joint, anim.prevPhase * clip->duration, to, s.loop);
        d.y = 0.0f; // only horizontal travel is taken out of the pose
        delta += d * w.weight;
    }
    return delta;
}

} // namespace mealkit::asset
