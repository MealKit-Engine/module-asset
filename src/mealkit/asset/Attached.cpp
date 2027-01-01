#include "mealkit/asset/Attached.h"

#include "mealkit/asset/AnimStates.h"
#include "mealkit/asset/ModelCache.h"
#include "mealkit/core/Services.h"

#include <algorithm>
#include <cmath>

namespace mealkit::asset {
namespace {

constexpr f32 kJump = 5.0f;         // m in one update: a respawn, not a swing
constexpr f64 kPointEvery = 1.0 / 120.0; // s between a trail's points: the newest one follows the model in between

Vec3 turned(const BoneMatrix& m, Vec3 v) {
    return {m.rows[0][0] * v.x + m.rows[0][1] * v.y + m.rows[0][2] * v.z, m.rows[1][0] * v.x + m.rows[1][1] * v.y + m.rows[1][2] * v.z,
            m.rows[2][0] * v.x + m.rows[2][1] * v.y + m.rows[2][2] * v.z};
}
Vec3 placed(const BoneMatrix& m, Vec3 p) { return turned(m, p) + Vec3{m.rows[0][3], m.rows[1][3], m.rows[2][3]}; }

// v with turned(m, v) = to. false: the matrix flattens
bool unturned(const BoneMatrix& m, Vec3 to, Vec3& v) {
    const Vec3 a{m.rows[0][0], m.rows[1][0], m.rows[2][0]}, b{m.rows[0][1], m.rows[1][1], m.rows[2][1]}, c{m.rows[0][2], m.rows[1][2], m.rows[2][2]};
    const f32 det = dot(a, cross(b, c));
    if (!(std::fabs(det) > 1e-20f)) return false;
    v = Vec3{dot(to, cross(b, c)), dot(a, cross(to, c)), dot(a, cross(b, to))} / det;
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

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

u32 firedAt(const AnimInstance& anim, const std::string& event) {
    for (const AnimInstance::Fired& f : anim.fired)
        if (f.event == event) return f.order;
    return 0;
}

u64 nextId() { // main thread, like the services
    static u64 last = 0;
    return last += 1ull << 40; // room for a line and an order below it
}

} // namespace

std::vector<AttachedEffect> linkEffects(const std::vector<ImportEffect>& lines, const std::vector<AttachPoint>& points, const Skeleton& skeleton,
                                        std::vector<std::string>& problems) {
    std::vector<AttachedEffect> out;
    if (lines.empty()) return out;
    std::vector<JointPose> rest;
    std::vector<BoneMatrix> palette;
    if (skeleton.valid()) restPose(skeleton, rest), skinPalette(skeleton, rest, palette);
    const auto find = [&](const std::string& name, AttachedPlace& place) {
        const auto point = std::find_if(points.begin(), points.end(), [&](const AttachPoint& p) { return p.name == name; });
        if (point == points.end()) return problems.push_back("there is no attach point '" + name + "'"), false;
        Vec3 at = point->position;
        Quat turn = point->rotation;
        place = {};
        if (skeleton.valid()) {
            if (!attachPlace(skeleton, rest, *point, {}, {}, {1, 1, 1}, at, turn))
                return problems.push_back("attach point '" + name + "': the skeleton has no joint '" + point->joint + "'"), false;
            for (size_t j = 0; j < skeleton.joints.size() && place.joint < 0; ++j)
                if (skeleton.joints[j].name == point->joint) place.joint = static_cast<i32>(j);
            const BoneMatrix& m = palette[static_cast<size_t>(place.joint)];
            if (!unturned(m, at - Vec3{m.rows[0][3], m.rows[1][3], m.rows[2][3]}, place.at) || !unturned(m, rotate(turn, Vec3{1, 0, 0}), place.x) ||
                !unturned(m, rotate(turn, Vec3{0, 1, 0}), place.y))
                return problems.push_back("attach point '" + name + "': its joint has no size"), false;
        } else {
            place.at = at, place.x = rotate(turn, Vec3{1, 0, 0}), place.y = rotate(turn, Vec3{0, 1, 0});
        }
        return true;
    };
    for (const ImportEffect& line : lines) {
        AttachedEffect e;
        e.line = line;
        if (find(line.point, e.place) && (!line.trail() || find(line.tip, e.tip))) out.push_back(std::move(e));
    }
    return out;
}

void attachedPlace(const AttachedPlace& place, const AttachedInput& in, Vec3& position, Quat& rotation) {
    Vec3 at = place.at, x = place.x, y = place.y;
    if (place.joint >= 0 && in.palette && static_cast<size_t>(place.joint) < in.palette->size()) {
        const BoneMatrix& m = (*in.palette)[static_cast<size_t>(place.joint)];
        at = placed(m, at), x = turned(m, x), y = turned(m, y);
    }
    x = normalize(x);
    y = normalize(y - x * dot(x, y));
    position = in.position + rotate(in.rotation, {at.x * in.scale.x, at.y * in.scale.y, at.z * in.scale.z});
    rotation = normalize(in.rotation * quatOfAxes(x, y, cross(x, y)));
}

bool effectOn(const ImportEffect& line, const AnimInstance* anim, u32& order) {
    order = 0;
    if (line.on.empty()) return true;
    if (!anim) return false;
    const u32 off = line.off.empty() ? 0 : std::max(firedAt(*anim, line.off), [&] {
        u32 last = 0;
        for (const AnimInstance& layer : anim->layers) last = std::max(last, firedAt(layer, line.off));
        return last;
    }());
    const auto check = [&](const AnimInstance& a) {
        const u32 on = a.weight > 0.0f ? firedAt(a, line.on) : 0;
        if (on > off && (line.stay || on > a.entered)) order = std::max(order, on); // leaving the state that fired it ends it too
    };
    check(*anim);
    for (const AnimInstance& layer : anim->layers) check(layer);
    return order > 0;
}

void updateAttached(const std::vector<AttachedEffect>& effects, AttachedState& state, const AttachedInput& in) {
    if (effects.empty()) return;
    if (state.lines.size() != effects.size() || state.id == 0) { // first time, or the model file changed
        state.lines.assign(effects.size(), {});
        state.id = nextId();
    }
    EffectSink* sink = services::find<EffectSink>();
    for (size_t i = 0; i < effects.size(); ++i) {
        const ImportEffect& line = effects[i].line;
        AttachedState::Line& s = state.lines[i];
        u32 order = 0;
        const bool on = effectOn(line, in.anim, order), starts = on && !s.on;
        // Between "on" and "off" it goes on, also when "on" comes again; without an "off" every "on" is a play of its own
        if (starts || line.off.empty()) s.order = order;
        s.on = on;
        s.held = nullptr;
        if (!line.model.empty()) {
            const Model* held = effects[i].models ? effects[i].models->view(line.model) : nullptr; // also while it is off: loaded by the time it is drawn
            if (on) s.held = held;
            if (s.held) attachedPlace(effects[i].place, in, s.position, s.rotation);
            else s.deform.reset(); // nothing of it swings on from where it was put away
            continue;
        }
        if (!line.trail()) {
            if (!on || !sink) continue;
            Vec3 position;
            Quat rotation;
            attachedPlace(effects[i].place, in, position, rotation);
            sink->hold(state.id + (static_cast<u64>(i) << 32) + s.order, line.effect, position, rotation);
            continue;
        }
        if (on && (in.moved || starts || s.points.empty())) {
            TrailPoint p;
            Quat unused;
            attachedPlace(effects[i].place, in, p.base, unused);
            attachedPlace(effects[i].tip, in, p.tip, unused);
            p.at = in.seconds;
            if (!s.points.empty() && in.seconds < s.points.back().at) s.points.clear(); // time went back (a replay)
            p.first = starts || s.points.empty() || !(length(p.tip - s.points.back().tip) <= kJump);
            const size_t n = s.points.size();
            if (!p.first && n >= 2 && !s.points[n - 1].first && p.at - s.points[n - 2].at < kPointEvery) s.points.back() = p; // the newest one follows
            else s.points.push_back(p);
        }
        size_t gone = 0; // one older than the trail's time stays: its end is between the two
        while (gone + 1 < s.points.size() && in.seconds - s.points[gone + 1].at > static_cast<f64>(line.seconds)) ++gone;
        if (s.points.size() - gone > kMaxTrailPoints) gone = s.points.size() - kMaxTrailPoints;
        if (gone + 1 == s.points.size() && !on && in.seconds - s.points[gone].at > static_cast<f64>(line.seconds)) ++gone;
        s.points.erase(s.points.begin(), s.points.begin() + static_cast<std::ptrdiff_t>(gone));
        s.picture = !line.picture.empty() && !s.points.empty() && sink ? sink->picture(line.picture) : ~0u;
    }
}

} // namespace mealkit::asset
