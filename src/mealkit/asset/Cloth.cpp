#include "mealkit/asset/Cloth.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <utility>

namespace mealkit::asset {
namespace {

constexpr f32 kStep = 1.0f / 240.0f;   // short steps with one pass over the links each: stiff enough without iterating (small-step XPBD)
constexpr f32 kMaxDt = 0.05f;          // a longer frame swings slower instead of costing more
constexpr f32 kTeleport = 2.0f;        // m in one update: a respawn, not a movement
constexpr f32 kSkin = 0.01f;           // m kept from the body and the floor
constexpr f32 kGravity = 9.81f;
constexpr f32 kDrag = 3.0f;            // 1/s, head-on air
constexpr f32 kMaxSpeed = 30.0f;       // m/s relative to nothing: a guard, falling cloth stays far below
constexpr u32 kMinCapsuleVertices = 8;

struct Matrix3x4 { // column vectors: p' = m * p + t
    f32 m[3][3];
    Vec3 t;
    Vec3 dir(Vec3 v) const {
        return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z, m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
    }
    Vec3 point(Vec3 p) const { return dir(p) + t; }
};

Matrix3x4 blend(const ClothInput& in, SkinWeights s) {
    Matrix3x4 r{};
    if (!in.palette || in.bones == 0) {
        r.m[0][0] = r.m[1][1] = r.m[2][2] = 1.0f;
        return r;
    }
    f32 t[3] = {};
    for (u32 k = 0; k < 4; ++k) {
        const f32 w = static_cast<f32>((s.weights >> (8 * k)) & 0xFFu) / 255.0f;
        const u32 joint = (s.joints >> (8 * k)) & 0xFFu;
        if (w <= 0.0f || joint >= in.bones) continue;
        const BoneMatrix& b = in.palette[joint];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) r.m[i][j] += b.rows[i][j] * w;
            t[i] += b.rows[i][3] * w;
        }
    }
    r.t = {t[0], t[1], t[2]};
    return r;
}

// Inverse of the linear part (transpose of the cofactors over the determinant); the identity if it is flat
Matrix3x4 inverseLinear(const Matrix3x4& a) {
    Matrix3x4 r{};
    const auto& m = a.m;
    const f32 c0 = m[1][1] * m[2][2] - m[1][2] * m[2][1], c1 = m[1][2] * m[2][0] - m[1][0] * m[2][2], c2 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const f32 det = m[0][0] * c0 + m[0][1] * c1 + m[0][2] * c2;
    if (std::fabs(det) < 1e-9f) {
        r.m[0][0] = r.m[1][1] = r.m[2][2] = 1.0f;
        return r;
    }
    const f32 k = 1.0f / det;
    r.m[0][0] = c0 * k, r.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * k, r.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * k;
    r.m[1][0] = c1 * k, r.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * k, r.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * k;
    r.m[2][0] = c2 * k, r.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * k, r.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * k;
    return r;
}

Quat conjugate(Quat q) { return {-q.x, -q.y, -q.z, q.w}; }

Vec3 closestOnSegment(Vec3 p, Vec3 a, Vec3 b) {
    const Vec3 d = b - a;
    const f32 l = lengthSq(d);
    return l > 1e-12f ? a + d * std::clamp(dot(p - a, d) / l, 0.0f, 1.0f) : a;
}

// Body capsules: per joint, along the longest direction of the vertices it moves
void buildBody(const MeshData& mesh, const std::vector<MaterialData>& materials, std::vector<ClothCapsule>& out) {
    std::map<u32, std::vector<Vec3>> joints;
    for (size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Vertex& v = mesh.vertices[i];
        if (v.material < materials.size() && (materials[v.material].features & kMaterialCloth)) continue;
        for (u32 k = 0; k < 4; ++k)
            if (((mesh.skin[i].weights >> (8 * k)) & 0xFFu) > 127u) joints[(mesh.skin[i].joints >> (8 * k)) & 0xFFu].push_back(v.position);
    }
    for (const auto& [joint, points] : joints) {
        if (points.size() < kMinCapsuleVertices) continue;
        Vec3 center;
        for (Vec3 p : points) center += p;
        center = center / static_cast<f32>(points.size());
        f32 c[3][3] = {};
        for (Vec3 p : points) {
            const f32 d[3] = {p.x - center.x, p.y - center.y, p.z - center.z};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) c[i][j] += d[i] * d[j];
        }
        Vec3 axis{0.31f, 0.9f, 0.3f}; // power iteration: the longest direction
        for (int k = 0; k < 32; ++k)
            axis = normalize(Vec3{c[0][0] * axis.x + c[0][1] * axis.y + c[0][2] * axis.z, c[1][0] * axis.x + c[1][1] * axis.y + c[1][2] * axis.z,
                                  c[2][0] * axis.x + c[2][1] * axis.y + c[2][2] * axis.z});
        if (lengthSq(axis) < 0.5f) continue;
        f32 low = 1e30f, high = -1e30f;
        std::vector<f32> away;
        away.reserve(points.size());
        for (Vec3 p : points) {
            const f32 t = dot(p - center, axis);
            low = std::min(low, t), high = std::max(high, t);
            away.push_back(length(p - center - axis * t));
        }
        std::nth_element(away.begin(), away.begin() + static_cast<std::ptrdiff_t>(away.size() / 2), away.end());
        ClothCapsule cap;
        cap.joint = joint;
        cap.radius = std::min(away[away.size() / 2], (high - low) * 0.5f);
        cap.a = center + axis * std::min(low + cap.radius, 0.0f);
        cap.b = center + axis * std::max(high - cap.radius, 0.0f);
        out.push_back(cap);
    }
}

} // namespace

std::vector<ClothPart> buildCloth(const MeshData& mesh, const std::vector<MaterialData>& materials, bool skinned, std::vector<ClothProblem>& problems) {
    std::vector<ClothPart> parts;
    std::vector<ClothCapsule> body;
    bool haveBody = false;
    for (u32 material = 0; material < materials.size(); ++material) {
        const MaterialData& md = materials[material];
        if (!(md.features & kMaterialCloth) || md.clothReach <= 0.0f) continue;
        ClothPart part;
        part.stiffness = std::clamp(md.clothStiffness, 0.0f, 1.0f);
        part.damping = md.clothDamping;
        part.wind = md.clothWind;
        struct Key {
            i64 x, y, z;
            bool operator<(const Key& o) const { return x != o.x ? x < o.x : y != o.y ? y < o.y : z < o.z; }
        };
        std::map<Key, u32> at; // 0.1 mm grid: vertices split by UV seams or hard edges are one particle
        std::vector<u32> particleOf(mesh.vertices.size(), ~0u);
        bool full = false;
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            const Vertex& v = mesh.vertices[i];
            if (v.material != material) continue;
            const Key key{std::llround(v.position.x * 1e4), std::llround(v.position.y * 1e4), std::llround(v.position.z * 1e4)};
            const auto found = at.find(key);
            const f32 reach = static_cast<f32>(v.color >> 24) / 255.0f * md.clothReach;
            if (found != at.end()) {
                particleOf[i] = found->second;
                part.particles[found->second].reach = std::min(part.particles[found->second].reach, reach);
                continue;
            }
            if (part.particles.size() >= kMaxClothParticles) {
                full = true;
                continue;
            }
            particleOf[i] = static_cast<u32>(part.particles.size());
            at.emplace(key, particleOf[i]);
            part.particles.push_back({v.position, reach, mesh.skin.empty() ? SkinWeights{} : mesh.skin[i]});
        }
        if (full) problems.push_back({material, "too many cloth vertices (the rest doesn't swing)"});
        if (part.particles.empty()) continue;
        if (std::none_of(part.particles.begin(), part.particles.end(), [](const ClothParticle& p) { return p.reach < 0.005f; })) {
            problems.push_back({material, "no cloth vertex is pinned (paint vertex alpha 0 where it is held): held by its top edge"});
            f32 top = -1e30f, bottom = 1e30f;
            for (const ClothParticle& p : part.particles) top = std::max(top, p.rest.y), bottom = std::min(bottom, p.rest.y);
            for (ClothParticle& p : part.particles)
                if (p.rest.y >= top - (top - bottom) * 0.02f) p.reach = 0.0f;
        }
        for (ClothParticle& p : part.particles)
            if (p.reach < 0.005f) p.reach = 0.0f;

        std::map<std::pair<u32, u32>, std::pair<u32, u32>> edges; // edge → the corners opposite to it (~0u: a border)
        std::map<std::array<u32, 3>, bool> seen;                  // a sheet modeled with both sides has every triangle twice
        std::vector<Vec3> normals(part.particles.size());
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            const u32 t[3] = {particleOf[mesh.indices[i]], particleOf[mesh.indices[i + 1]], particleOf[mesh.indices[i + 2]]};
            if (t[0] == ~0u || t[1] == ~0u || t[2] == ~0u || t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) continue;
            std::array<u32, 3> sorted{t[0], t[1], t[2]};
            std::sort(sorted.begin(), sorted.end());
            if (!seen.emplace(sorted, true).second) continue;
            part.triangles.insert(part.triangles.end(), t, t + 3);
            const Vec3 n = cross(part.particles[t[1]].rest - part.particles[t[0]].rest, part.particles[t[2]].rest - part.particles[t[0]].rest);
            for (int k = 0; k < 3; ++k) {
                normals[t[k]] += n;
                const u32 a = t[k], b = t[(k + 1) % 3], opposite = t[(k + 2) % 3];
                auto [e, fresh] = edges.try_emplace({std::min(a, b), std::max(a, b)}, opposite, ~0u);
                if (!fresh && e->second.second == ~0u) e->second.second = opposite;
            }
        }
        if (part.triangles.empty()) continue;
        const auto link = [&](u32 a, u32 b) { return ClothLink{a, b, length(part.particles[a].rest - part.particles[b].rest)}; };
        for (const auto& [e, opposite] : edges) {
            part.stretch.push_back(link(e.first, e.second));
            if (opposite.second != ~0u && opposite.second != opposite.first) part.bend.push_back(link(opposite.first, opposite.second));
        }
        // Links from the pins outward: one pass then carries a pull all the way down
        std::vector<u32> depth(part.particles.size(), ~0u), queue;
        for (u32 i = 0; i < depth.size(); ++i)
            if (part.particles[i].reach == 0.0f) depth[i] = 0, queue.push_back(i);
        std::vector<std::vector<u32>> next(part.particles.size());
        for (const ClothLink& l : part.stretch) next[l.a].push_back(l.b), next[l.b].push_back(l.a);
        for (size_t q = 0; q < queue.size(); ++q)
            for (u32 n : next[queue[q]])
                if (depth[n] == ~0u) depth[n] = depth[queue[q]] + 1, queue.push_back(n);
        for (std::vector<ClothLink>* list : {&part.stretch, &part.bend})
            std::stable_sort(list->begin(), list->end(), [&](const ClothLink& x, const ClothLink& y) {
                return std::min(depth[x.a], depth[x.b]) < std::min(depth[y.a], depth[y.b]);
            });
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            if (particleOf[i] == ~0u) continue;
            const Vec3 n = mesh.vertices[i].normal;
            part.vertices.push_back({static_cast<u32>(i), particleOf[i], n, dot(n, normals[particleOf[i]]) < 0.0f ? -1.0f : 1.0f});
        }
        if (skinned && !mesh.skin.empty()) {
            if (!haveBody) buildBody(mesh, materials, body);
            haveBody = true;
            for (ClothCapsule c : body) { // thinner where the modeled cloth lies closer, so that the rest pose touches nothing
                for (const ClothParticle& p : part.particles)
                    if (p.reach > 0.02f) c.radius = std::min(c.radius, length(p.rest - closestOnSegment(p.rest, c.a, c.b)) - kSkin);
                if (c.radius > 0.02f) part.body.push_back(c);
            }
        }
        parts.push_back(std::move(part));
    }
    return parts;
}

void updateCloth(const ClothPart& part, ClothState& state, const ClothInput& in, VertexOffset* offsets) {
    const size_t count = part.particles.size();
    const f32 scale = std::max({std::fabs(in.scale.x), std::fabs(in.scale.y), std::fabs(in.scale.z), 1e-6f});
    const auto toWorld = [&](Vec3 p) { return in.position + rotate(in.rotation, Vec3{p.x * in.scale.x, p.y * in.scale.y, p.z * in.scale.z}); };
    thread_local std::vector<Matrix3x4> skin;
    thread_local std::vector<Vec3> goal, before, normal;
    skin.resize(count);
    goal.resize(count);
    for (size_t i = 0; i < count; ++i) {
        skin[i] = blend(in, part.particles[i].skin);
        goal[i] = toWorld(skin[i].point(part.particles[i].rest));
    }
    if (state.position.size() != count || lengthSq(in.position - state.origin) > kTeleport * kTeleport) {
        state.position = state.goal = goal;
        state.velocity.assign(count, Vec3{});
        state.origin = in.position;
    }
    const f32 dt = std::clamp(in.dt, 0.0f, kMaxDt);
    if (dt > 0.0f) {
        thread_local std::vector<ClothCapsule> body; // world
        body.clear();
        for (const ClothCapsule& c : part.body) {
            const Matrix3x4 m = blend(in, {c.joint, 0xFFu});
            body.push_back({c.joint, toWorld(m.point(c.a)), toWorld(m.point(c.b)), c.radius * scale + kSkin});
        }
        const u32 steps = std::max(1u, static_cast<u32>(std::ceil(dt / kStep - 1e-3f)));
        const f32 h = dt / static_cast<f32>(steps);
        const f32 keep = std::exp(-part.damping * h);
        // Links as springs (XPBD compliance over h²): stretching almost rigid, bending by the material
        const f32 stretchSoft = 1e-7f / (h * h);
        const f32 bendSoft = std::pow(10.0f, -2.0f - 4.0f * part.stiffness) / (h * h);
        // Gusts: slow swells of the strength, a little swing of the direction
        const f32 swell = 0.75f + 0.25f * std::sin(in.time * 1.9f) + 0.15f * std::sin(in.time * 5.3f + 1.0f);
        const f32 turn = 0.35f * std::sin(in.time * 1.3f) + 0.2f * std::sin(in.time * 3.7f + 2.0f);
        const Vec3 wind = Vec3{in.wind.x - in.wind.z * turn, in.wind.y, in.wind.z + in.wind.x * turn} * swell;
        before.resize(count);
        for (u32 s = 1; s <= steps; ++s) {
            const f32 along = static_cast<f32>(s) / static_cast<f32>(steps);
            // Air: pushes each triangle along its normal by the wind it meets
            if (part.wind > 0.0f && s == 1) {
                normal.assign(count, Vec3{});
                for (size_t t = 0; t + 2 < part.triangles.size(); t += 3) {
                    const u32 a = part.triangles[t], b = part.triangles[t + 1], c = part.triangles[t + 2];
                    const Vec3 n = cross(state.position[b] - state.position[a], state.position[c] - state.position[a]);
                    normal[a] += n, normal[b] += n, normal[c] += n;
                }
                for (Vec3& n : normal) n = normalize(n);
            }
            for (size_t i = 0; i < count; ++i) {
                const Vec3 at = state.position[i];
                before[i] = at;
                if (part.particles[i].reach == 0.0f) {
                    state.position[i] = lerp(state.goal[i], goal[i], along);
                    continue;
                }
                Vec3 v = state.velocity[i];
                if (part.wind > 0.0f) {
                    const f32 flutter = std::sin(in.time * 7.0f + at.x * 3.1f + at.y * 2.3f + at.z * 2.7f);
                    const f32 meets = dot(wind * (1.0f + 0.35f * flutter) - v, normal[i]);
                    v += normal[i] * std::clamp(meets * kDrag * part.wind * h, -std::fabs(meets), std::fabs(meets));
                }
                v = v * keep;
                v.y -= kGravity * h;
                const f32 speed = length(v);
                if (speed > kMaxSpeed) v = v * (kMaxSpeed / speed);
                state.position[i] = at + v * h;
            }
            const auto solve = [&](const std::vector<ClothLink>& links, f32 soft) {
                for (const ClothLink& l : links) {
                    const f32 wa = part.particles[l.a].reach > 0.0f ? 1.0f : 0.0f, wb = part.particles[l.b].reach > 0.0f ? 1.0f : 0.0f;
                    const Vec3 d = state.position[l.b] - state.position[l.a];
                    const f32 now = length(d);
                    if (wa + wb == 0.0f || now < 1e-9f) continue;
                    const Vec3 move = d * ((now - l.length * scale) / (now * (wa + wb + soft)));
                    state.position[l.a] += move * wa;
                    state.position[l.b] -= move * wb;
                }
            };
            solve(part.bend, bendSoft);
            solve(part.stretch, stretchSoft);
            for (size_t i = 0; i < count; ++i) {
                const f32 reach = part.particles[i].reach * scale;
                if (reach == 0.0f) continue;
                Vec3& p = state.position[i];
                for (const ClothCapsule& c : body) {
                    const Vec3 near = closestOnSegment(p, c.a, c.b), d = p - near;
                    const f32 l2 = lengthSq(d);
                    if (l2 < c.radius * c.radius && l2 > 1e-12f) p = near + d * (c.radius / std::sqrt(l2));
                }
                const Vec3 target = lerp(state.goal[i], goal[i], along), d = p - target;
                const f32 l2 = lengthSq(d);
                if (l2 > reach * reach) p = target + d * (reach / std::sqrt(l2));
                p.y = std::max(p.y, in.floor + kSkin);
            }
            for (size_t i = 0; i < count; ++i) state.velocity[i] = (state.position[i] - before[i]) / h;
        }
    }
    state.goal = goal;
    state.origin = in.position;

    normal.assign(count, Vec3{});
    for (size_t t = 0; t + 2 < part.triangles.size(); t += 3) {
        const u32 a = part.triangles[t], b = part.triangles[t + 1], c = part.triangles[t + 2];
        const Vec3 n = cross(state.position[b] - state.position[a], state.position[c] - state.position[a]);
        normal[a] += n, normal[b] += n, normal[c] += n;
    }
    // World → bind pose, through what the vertex shader does afterwards (skin, scale, rotation) the other way round
    const Quat back = conjugate(in.rotation);
    const auto safe = [](f32 s) { return std::fabs(s) > 1e-6f ? s : 1e-6f; };
    thread_local std::vector<VertexOffset> moved;
    moved.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const Matrix3x4 inverse = inverseLinear(skin[i]);
        const Vec3 p = rotate(back, state.position[i] - in.position), n = rotate(back, normal[i]);
        moved[i].position = inverse.dir(Vec3{p.x / safe(in.scale.x), p.y / safe(in.scale.y), p.z / safe(in.scale.z)} - skin[i].t) - part.particles[i].rest;
        moved[i].normal = normalize(inverse.dir(Vec3{n.x * in.scale.x, n.y * in.scale.y, n.z * in.scale.z}));
    }
    for (const ClothVertex& v : part.vertices) {
        const VertexOffset& m = moved[v.particle];
        const bool flat = lengthSq(m.normal) < 0.5f;
        offsets[v.vertex] = {m.position, flat ? Vec3{} : m.normal * v.side - v.normal};
    }
}

} // namespace mealkit::asset
