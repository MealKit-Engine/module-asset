#include "mealkit/asset/SpringBone.h"

#include "mealkit/asset/Animation.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace mealkit::asset {
namespace {

constexpr f32 kRate = 60.0f;       // the steps a second that files are made for
constexpr f32 kMaxDt = 0.1f;       // a longer frame swings slower instead of costing more
constexpr f32 kTeleport = 2.0f;    // m in one update: a respawn, not a movement (as for cloth)
constexpr f32 kHalfSpeed = 4.0f;   // m/s: a character this fast swings its strands as if it were half as fast, and however fast, never as if over this
constexpr u32 kSettleSteps = 30;   // at the start
constexpr f32 kShortest = 1e-4f;   // m, of a joint that can swing
constexpr f32 kTipLength = 0.07f;  // m, of the last joint of a strand (VRM 0.x)

Vec3 turned(const BoneMatrix& m, Vec3 v) {
    return {m.rows[0][0] * v.x + m.rows[0][1] * v.y + m.rows[0][2] * v.z, m.rows[1][0] * v.x + m.rows[1][1] * v.y + m.rows[1][2] * v.z,
            m.rows[2][0] * v.x + m.rows[2][1] * v.y + m.rows[2][2] * v.z};
}
Vec3 placed(const BoneMatrix& m, Vec3 p) { return turned(m, p) + Vec3{m.rows[0][3], m.rows[1][3], m.rows[2][3]}; }

// q with placed(m, q) = p. false: the matrix flattens
bool unplaced(const BoneMatrix& m, Vec3 p, Vec3& q) {
    const auto column = [&](int c) { return Vec3{m.rows[0][c], m.rows[1][c], m.rows[2][c]}; };
    const Vec3 a = column(0), b = column(1), c = column(2), v = p - column(3);
    const f32 det = dot(a, cross(b, c));
    if (!(std::fabs(det) > 1e-20f)) return false;
    q = Vec3{dot(v, cross(b, c)), dot(a, cross(v, c)), dot(a, cross(b, v))} / det;
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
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

Vec3 apply(const SpringState::Turn& t, Vec3 p) { return rotate(t.rotation, p) + t.move; }

// Everything one step needs: the palette and the instance part of the way from the last update to this one
struct Anchor {
    const SpringBones& springs;
    const SpringState& state;
    const SpringInput& in;
    Quat rotation;
    Vec3 offset; // the instance, from where it ends this frame
    f32 part;    // 1: this frame's

    Vec3 place(u32 joint, Vec3 p) const {
        const Vec3 now = placed((*in.palette)[joint], p);
        return rotate(rotation, part >= 1.0f ? now : lerp(placed(state.before[joint], p), now, part)) + offset;
    }
    SpringState::Frame frame(u32 joint) const {
        const Vec3 o = place(joint, {});
        SpringState::Frame f;
        f.at = o;
        f.x = normalize(place(joint, {1, 0, 0}) - o);
        const Vec3 y = place(joint, {0, 1, 0}) - o;
        f.y = normalize(y - f.x * dot(f.x, y));
        f.z = cross(f.x, f.y);
        return f;
    }
};

struct Shape {
    Vec3 a, along;
    f32 alongSq, radius;
};

void step(const Anchor& at, SpringState& s, f32 dt, std::vector<Shape>& shapes) {
    const SpringBones& springs = at.springs;
    shapes.resize(springs.colliders.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
        const SpringCollider& c = springs.colliders[i];
        Vec3 a = at.place(c.joint, c.a), b = at.place(c.joint, c.b);
        if (const i32 d = springs.driver[c.joint]; d >= 0) { // on a strand itself: where that was a step ago
            const SpringState::Turn& t = s.turn[static_cast<size_t>(d)];
            a = apply(t, a), b = apply(t, b);
        }
        shapes[i] = {a, b - a, lengthSq(b - a), c.radius};
    }
    // What a chain hangs on for its center moves along with that
    for (size_t c = 0; c < springs.chains.size(); ++c) {
        if (springs.chains[c].center < 0) continue;
        const SpringState::Frame now = at.frame(static_cast<u32>(springs.chains[c].center)), old = std::exchange(s.center[c], now);
        const auto carry = [&](Vec3 v) { return now.x * dot(v, old.x) + now.y * dot(v, old.y) + now.z * dot(v, old.z); };
        for (size_t i = 0; i < springs.joints.size(); ++i) {
            if (springs.joints[i].chain != c) continue;
            s.tail[i] = carry(s.tail[i] - old.at) + now.at;
            s.speed[i] = carry(s.speed[i]);
        }
    }
    const f32 steps = dt * kRate; // of the files' 1/60 s: 1 or less
    for (size_t i = 0; i < springs.joints.size(); ++i) {
        const SpringJoint& j = springs.joints[i];
        const SpringState::Turn above = j.above >= 0 ? s.turn[static_cast<size_t>(j.above)] : SpringState::Turn{};
        const Vec3 head = apply(above, at.place(j.joint, j.head)), goal = apply(above, at.place(j.joint, j.tail));
        const f32 size = length(goal - head);
        if (!(size > 1e-6f)) { // scaled to nothing by the animation
            s.turn[i] = above, s.tail[i] = goal, s.speed[i] = {};
            continue;
        }
        const Vec3 rest = (goal - head) / size;
        const auto reach = [&](Vec3 p) { // the tip keeps its distance
            const Vec3 d = p - head;
            const f32 l = length(d);
            return l > 1e-6f ? head + d * (size / l) : goal;
        };
        Vec3 tail = s.tail[i];
        if (dt > 0.0f) {
            // `steps` of: speed = speed * (1 - drag) + stiffness + gravity
            const f32 keep = std::pow(1.0f - j.drag, steps), pushed = j.drag > 1e-4f ? (1.0f - keep) / j.drag : steps;
            tail += (s.speed[i] * keep + (rest * j.stiffness + j.gravity) * pushed) * dt;
        }
        tail = reach(tail);
        for (const u32 c : springs.chains[j.chain].colliders) {
            const Shape& shape = shapes[c];
            Vec3 d = tail - shape.a;
            if (const f32 t = dot(d, shape.along); t > 0.0f) d -= shape.along * (t >= shape.alongSq ? 1.0f : t / shape.alongSq);
            const f32 l = length(d), need = shape.radius + j.radius;
            if (l < need && l > 1e-6f) tail = reach(tail + d * ((need - l) / l));
        }
        if (!(lengthSq(tail - head) < 1e12f)) tail = goal; // not a number
        if (dt > 0.0f) s.speed[i] = (tail - s.tail[i]) / dt;
        s.tail[i] = tail;
        const Quat swing = arc(rest, (tail - head) / size);
        s.turn[i] = {normalize(swing * above.rotation), rotate(swing, above.move - head) + head};
    }
}

} // namespace

void linkSprings(const Skeleton& skeleton, SpringBones& springs) {
    const size_t count = skeleton.joints.size();
    std::vector<JointPose> rest;
    std::vector<BoneMatrix> palette;
    restPose(skeleton, rest);
    skinPalette(skeleton, rest, palette);

    std::vector<u32> kept(springs.colliders.size(), ~0u);
    std::vector<SpringCollider> colliders;
    for (size_t i = 0; i < springs.colliders.size(); ++i) {
        SpringCollider c = springs.colliders[i];
        if (c.joint >= count || !(c.radius >= 0.0f) || !unplaced(palette[c.joint], c.a, c.a) || !unplaced(palette[c.joint], c.b, c.b)) continue;
        kept[i] = static_cast<u32>(colliders.size());
        colliders.push_back(c);
    }
    springs.colliders = std::move(colliders);
    for (SpringChain& chain : springs.chains) {
        std::vector<u32> list;
        for (const u32 c : chain.colliders)
            if (c < kept.size() && kept[c] != ~0u && std::find(list.begin(), list.end(), kept[c]) == list.end()) list.push_back(kept[c]);
        chain.colliders = std::move(list);
        if (chain.center >= static_cast<i32>(count)) chain.center = -1;
    }

    std::stable_sort(springs.joints.begin(), springs.joints.end(), [](const SpringJoint& a, const SpringJoint& b) { return a.joint < b.joint; });
    std::vector<SpringJoint> joints;
    std::vector<i32> own(count, -1);
    for (SpringJoint j : springs.joints) {
        if (j.joint >= count || j.chain >= springs.chains.size() || own[j.joint] >= 0 || !(length(j.tail - j.head) > kShortest)) continue;
        if (!unplaced(palette[j.joint], j.head, j.head) || !unplaced(palette[j.joint], j.tail, j.tail)) continue;
        j.drag = std::clamp(j.drag, 0.0f, 1.0f);
        j.stiffness = std::max(j.stiffness, 0.0f);
        j.radius = std::max(j.radius, 0.0f);
        own[j.joint] = static_cast<i32>(joints.size());
        joints.push_back(j);
    }
    springs.joints = std::move(joints);
    springs.driver.assign(springs.joints.empty() ? 0 : count, -1);
    for (size_t k = 0; k < springs.driver.size(); ++k) { // parents come first
        const i32 parent = skeleton.joints[k].parent, above = parent >= 0 ? springs.driver[static_cast<size_t>(parent)] : -1;
        if (own[k] >= 0) springs.joints[static_cast<size_t>(own[k])].above = above;
        springs.driver[k] = own[k] >= 0 ? own[k] : above;
    }
    if (!springs.valid()) springs = {};
}

void addSprings(const Skeleton& skeleton, const ImportOptions& from, SpringBones& out, std::vector<std::string>& problems) {
    if (from.springs.empty() && from.springColliders.empty()) return;
    std::vector<JointPose> rest;
    std::vector<Mat4> world;
    restPose(skeleton, rest);
    jointMatrices(skeleton, rest, world);
    const size_t count = skeleton.joints.size();
    const auto find = [&](const std::string& name) {
        size_t j = 0;
        while (j < count && skeleton.joints[j].name != name) ++j;
        if (j == count) problems.push_back("springs: the skeleton has no joint '" + name + "'");
        return j;
    };
    const auto at = [&](size_t j) { return Vec3{world[j].m[3][0], world[j].m[3][1], -world[j].m[3][2]}; };
    for (const ImportSpringCollider& c : from.springColliders) {
        const size_t j = find(c.joint);
        if (j == count) continue;
        // The joint's own axes, without scale (as asset/Animation.h attachPlace)
        const auto& m = world[j].m;
        const Vec3 x = normalize(Vec3{m[0][0], m[0][1], -m[0][2]});
        Vec3 y{m[1][0], m[1][1], -m[1][2]};
        y = normalize(y - x * dot(x, y));
        const Vec3 z = cross(x, y);
        const auto place = [&](Vec3 p) { return at(j) + x * p.x + y * p.y + z * p.z; };
        out.colliders.push_back({static_cast<u32>(j), place(c.a), place(c.b), c.radius});
    }
    std::vector<u32> all(out.colliders.size());
    std::iota(all.begin(), all.end(), 0u);
    std::vector<SpringJoint> joints;
    std::vector<u8> taken(count, 0);
    for (size_t line = from.springs.size(); line-- > 0;) { // a later line wins
        const ImportSpring& s = from.springs[line];
        const size_t root = find(s.joint);
        if (root == count) continue;
        const u32 chain = static_cast<u32>(out.chains.size());
        out.chains.push_back({-1, all});
        std::vector<u8> in(count, 0);
        for (size_t j = root; j < count; ++j) { // parents come first
            const i32 parent = skeleton.joints[j].parent;
            in[j] = j == root || (parent >= 0 && in[static_cast<size_t>(parent)]);
            if (!in[j] || taken[j]) continue;
            SpringJoint k;
            k.joint = static_cast<u32>(j);
            k.head = k.tail = at(j);
            for (size_t child = j + 1; child < count && length(k.tail - k.head) <= kShortest; ++child)
                if (skeleton.joints[child].parent == static_cast<i32>(j)) k.tail = at(child);
            if (length(k.tail - k.head) <= kShortest && parent >= 0) { // the last one: on as it came
                const Vec3 d = k.head - at(static_cast<size_t>(parent));
                if (length(d) > kShortest) k.tail = k.head + normalize(d) * kTipLength;
            }
            k.stiffness = s.stiffness, k.drag = s.drag, k.radius = s.radius;
            k.gravity = {0.0f, -s.gravity, 0.0f};
            k.chain = chain;
            taken[j] = 1;
            joints.push_back(k);
        }
    }
    out.joints.insert(out.joints.begin(), joints.begin(), joints.end()); // linkSprings keeps the first of a joint
}

bool checkSprings(const SpringBones& s, size_t joints) {
    if (s.driver.size() != (s.joints.empty() ? 0 : joints)) return false;
    const auto within = [](i32 i, size_t count) { return i >= -1 && i < static_cast<i32>(count); };
    for (size_t i = 0; i < s.joints.size(); ++i)
        if (s.joints[i].joint >= joints || !within(s.joints[i].above, i) || s.joints[i].chain >= s.chains.size()) return false;
    for (const SpringCollider& c : s.colliders)
        if (c.joint >= joints) return false;
    for (const SpringChain& c : s.chains) {
        if (!within(c.center, joints)) return false;
        for (const u32 i : c.colliders)
            if (i >= s.colliders.size()) return false;
    }
    return std::all_of(s.driver.begin(), s.driver.end(), [&](i32 d) { return within(d, s.joints.size()); });
}

bool updateSprings(const SpringBones& springs, SpringState& s, const SpringInput& in, std::vector<BoneMatrix>& out) {
    if (!springs.valid() || !in.palette || in.palette->size() != springs.driver.size()) return false;
    const f32 scale = std::max((std::fabs(in.scale.x) + std::fabs(in.scale.y) + std::fabs(in.scale.z)) / 3.0f, 1e-4f);
    thread_local std::vector<Shape> shapes;
    const size_t count = springs.joints.size();
    Vec3 moved = (in.position - s.position) / scale;
    if (in.dt > 0.0f) moved *= kHalfSpeed / (kHalfSpeed + length(moved) / in.dt);
    const bool fresh = s.tail.size() != count || s.center.size() != springs.chains.size() || s.before.size() != in.palette->size() || s.scale != scale ||
                       !(length(in.position - s.position) <= kTeleport);
    if (fresh) {
        const Anchor still{springs, s, in, in.rotation, {}, 1.0f};
        s.turn.assign(count, {});
        s.speed.assign(count, {});
        s.tail.resize(count);
        for (size_t i = 0; i < count; ++i) s.tail[i] = still.place(springs.joints[i].joint, springs.joints[i].tail);
        s.center.assign(springs.chains.size(), {});
        for (size_t c = 0; c < springs.chains.size(); ++c)
            if (springs.chains[c].center >= 0) s.center[c] = still.frame(static_cast<u32>(springs.chains[c].center));
        for (u32 i = 0; i < kSettleSteps; ++i) step(still, s, 1.0f / kRate, shapes);
        s.speed.assign(count, {});
    } else if (in.dt > 0.0f) {
        for (Vec3& t : s.tail) t -= moved; // places are around where the instance is now
        for (SpringState::Frame& f : s.center) f.at -= moved;
        for (SpringState::Turn& t : s.turn) t.move = t.move + rotate(t.rotation, moved) - moved;
        const f32 dt = std::min(in.dt, kMaxDt);
        const u32 steps = std::max(1u, static_cast<u32>(std::ceil(dt * kRate - 0.05f)));
        for (u32 i = 1; i <= steps; ++i) {
            const f32 part = i == steps ? 1.0f : static_cast<f32>(i) / static_cast<f32>(steps);
            step({springs, s, in, part >= 1.0f ? in.rotation : nlerp(s.rotation, in.rotation, part), moved * (part - 1.0f), part}, s, dt / static_cast<f32>(steps), shapes);
        }
    } else { // no time passed: all of it goes along
        const Quat along = in.rotation * conjugate(s.rotation);
        for (Vec3& t : s.tail) t = rotate(along, t);
        for (Vec3& v : s.speed) v = rotate(along, v);
        for (SpringState::Frame& f : s.center) f = {rotate(along, f.x), rotate(along, f.y), rotate(along, f.z), rotate(along, f.at)};
        for (SpringState::Turn& t : s.turn) t = {along * t.rotation * conjugate(along), rotate(along, t.move)};
        step({springs, s, in, in.rotation, {}, 1.0f}, s, 0.0f, shapes);
    }
    s.before = *in.palette;
    s.position = in.position;
    s.rotation = in.rotation;
    s.scale = scale;

    out.resize(in.palette->size());
    const Quat back = conjugate(in.rotation);
    for (size_t k = 0; k < out.size(); ++k) {
        const BoneMatrix& from = (*in.palette)[k];
        if (springs.driver[k] < 0) {
            out[k] = from;
            continue;
        }
        const SpringState::Turn& t = s.turn[static_cast<size_t>(springs.driver[k])];
        const Quat turn = back * t.rotation * in.rotation; // in model space
        const Vec3 move = rotate(back, t.move);
        for (int c = 0; c < 4; ++c) {
            Vec3 v = rotate(turn, Vec3{from.rows[0][c], from.rows[1][c], from.rows[2][c]});
            if (c == 3) v += move;
            out[k].rows[0][c] = v.x, out[k].rows[1][c] = v.y, out[k].rows[2][c] = v.z;
        }
    }
    return true;
}

} // namespace mealkit::asset
