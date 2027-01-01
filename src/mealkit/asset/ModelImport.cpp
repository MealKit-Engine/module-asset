// glTF import (asset/Cooked.h importModel): only in builds with MEALKIT_ASSET_IMPORT (dev builds, editor, headless). The shipping exe reads
// cooked models only, so cgltf and meshoptimizer aren't linked into it.
#include "mealkit/asset/Cooked.h"
#include "mealkit/asset/Deform.h"
#include "mealkit/asset/ModelCache.h"
#include "mealkit/asset/Retarget.h"
#include "VrmImport.h"

#if MEALKIT_ASSET_IMPORT

#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/core/Profile.h"
#include "mealkit/platform/Paths.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#pragma warning(push, 0)
#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#pragma warning(pop)
#include <meshoptimizer.h>

namespace mealkit::asset {
namespace {


constexpr u32 kMaxHullPoints = 1024;

// Makes cgltf's file reading work with UTF-8 paths (Korean folder names) too.
cgltf_result readFile(const cgltf_memory_options*, const cgltf_file_options*, const char* path, cgltf_size* size,
                      void** data) {
    FILE* f = openFile(path, "rb");
    if (!f) return cgltf_result_file_not_found;
    fseek(f, 0, SEEK_END);
    const long length = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buffer = std::malloc(static_cast<size_t>(length));
    const size_t read = buffer ? fread(buffer, 1, static_cast<size_t>(length), f) : 0;
    fclose(f);
    if (read != static_cast<size_t>(length)) {
        std::free(buffer);
        return cgltf_result_io_error;
    }
    *size = static_cast<cgltf_size>(length);
    *data = buffer;
    return cgltf_result_success;
}

void releaseFile(const cgltf_memory_options*, const cgltf_file_options*, void* data) { std::free(data); }

u32 encodeColor(const f32 linear[4]) {
    auto channel = [](f32 v) {
        const f32 srgb = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
        return static_cast<u32>(std::lround(srgb * 255.0f));
    };
    return channel(linear[0]) | (channel(linear[1]) << 8) | (channel(linear[2]) << 16) | (channel(linear[3]) << 24);
}

// Where a texture reads the vertices' coordinates: which set, and its place on them (KHR_texture_transform: scaled, turned, moved)
struct TexturePlace {
    cgltf_int set = 0;
    f32 x[3] = {1, 0, 0}, y[3] = {0, 1, 0};
    explicit TexturePlace(const cgltf_texture_view* view) {
        if (!view) return;
        set = view->texcoord;
        if (!view->has_transform) return;
        const cgltf_texture_transform& t = view->transform;
        if (t.has_texcoord) set = t.texcoord;
        const f32 c = std::cos(t.rotation), s = std::sin(t.rotation);
        x[0] = c * t.scale[0], x[1] = -s * t.scale[1], x[2] = t.offset[0];
        y[0] = s * t.scale[0], y[1] = c * t.scale[1], y[2] = t.offset[1];
    }
    bool same(const TexturePlace& o) const {
        for (int i = 0; i < 3; ++i)
            if (std::fabs(x[i] - o.x[i]) > 1e-5f || std::fabs(y[i] - o.y[i]) > 1e-5f) return false;
        return set == o.set;
    }
};

// A vertex has one pair of texture coordinates: those of the base color, or of the first texture there is without one
const cgltf_texture_view* leadingTexture(const cgltf_material* m) {
    if (!m) return nullptr;
    for (const cgltf_texture_view* v : {&m->pbr_metallic_roughness.base_color_texture, &m->normal_texture, &m->emissive_texture,
                                        &m->pbr_metallic_roughness.metallic_roughness_texture, &m->occlusion_texture})
        if (v->texture) return v;
    return nullptr;
}

// Material list within the model (vertex material is an index into this list while loading, changed to the renderer index after upload)
struct Materials {
    std::vector<const cgltf_material*> list; // nullptr = primitive without material (default)
    std::vector<std::vector<std::string>> meshes; // per material: names of the glTF meshes using it (file order, each once)
    const cgltf_data* data = nullptr;
    const VrmSource* vrm = nullptr;
    const VrmSource::Material* mtoon(const cgltf_material* m) const {
        if (!m || !vrm) return nullptr;
        const VrmSource::Material& out = vrm->materials[static_cast<size_t>(m - data->materials)];
        return out.mtoon.used ? &out : nullptr;
    }
    u16 index(const cgltf_material* m) {
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i] == m) return static_cast<u16>(i);
        list.push_back(m);
        meshes.emplace_back();
        return static_cast<u16>(list.size() - 1);
    }
    void use(u16 material, const char* meshName) {
        std::vector<std::string>& names = meshes[material];
        const std::string name = meshName && *meshName ? meshName : "?";
        if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
    }
};

// Skin reading state: how the joints of each of the file's skins map to the one Skeleton they share
struct SkinState {
    struct Bind {
        const cgltf_skin* skin = nullptr;
        std::vector<u16> remap;       // skin.joints index → Skeleton index
        Mat4 mesh = Mat4::identity(); // moves its vertices to the bind space of the skins before it
    };
    std::vector<Bind> skins;
    std::vector<const cgltf_node*> nodes; // Skeleton index → node (nullptr: a joint's second bind matrix)
    const Bind* of(const cgltf_node& node) const {
        for (const Bind& b : skins)
            if (node.skin && b.skin == node.skin) return &b;
        return nullptr;
    }
    i32 jointOf(const cgltf_node* n) const { // the closest joint among the node or its ancestors (0 if none: root)
        for (; n; n = n->parent)
            for (size_t i = 0; i < nodes.size(); ++i)
                if (nodes[i] == n) return static_cast<i32>(i);
        return 0;
    }
};

u32 packWeights(const f32 w[4]) {
    f32 sum = w[0] + w[1] + w[2] + w[3];
    if (sum <= 0.0f) return 0xFFu;
    u32 q[4], total = 0;
    for (int i = 0; i < 4; ++i) total += q[i] = static_cast<u32>(std::lround(std::clamp(w[i] / sum, 0.0f, 1.0f) * 255.0f));
    // Make the sum 255 (adjusting the largest weight)
    int big = 0;
    for (int i = 1; i < 4; ++i) if (q[i] > q[big]) big = i;
    q[big] = static_cast<u32>(static_cast<i32>(q[big]) + 255 - static_cast<i32>(total));
    return q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
}

// Morph targets of the whole file, one per name: a mouth, teeth and a beard that share a shape key move together
struct Morphs {
    std::vector<MorphTarget> list; // deltas by the vertex numbers of the mesh being built
    // A VRM's expressions come first, each what its shape keys do together. A shape key with the name of one is left out
    struct Bind {
        const cgltf_mesh* mesh;
        const cgltf_node* node; // nullptr: every node with the mesh
        u32 target;
        f32 weight;
    };
    std::vector<std::vector<Bind>> expressions;
    // Leaves out of vrm the expressions that move nothing
    void addExpressions(const cgltf_data& data, VrmSource& vrm) {
        std::vector<VrmExpression> kept;
        for (size_t e = 0; e < vrm.binds.size() && list.size() < kMaxMorphTargets; ++e) {
            std::vector<Bind> binds;
            for (const VrmSource::Bind& b : vrm.binds[e]) {
                const cgltf_node* node = b.node >= 0 && static_cast<cgltf_size>(b.node) < data.nodes_count ? &data.nodes[b.node] : nullptr;
                const cgltf_mesh* mesh = node ? node->mesh : b.mesh >= 0 && static_cast<cgltf_size>(b.mesh) < data.meshes_count ? &data.meshes[b.mesh] : nullptr;
                if (mesh && b.weight > 0.0f && std::any_of(mesh->primitives, mesh->primitives + mesh->primitives_count, [&](const cgltf_primitive& p) { return b.target < p.targets_count && moves(p.targets[b.target]); }))
                    binds.push_back({mesh, node, b.target, b.weight});
            }
            if (binds.empty()) continue;
            VrmExpression& from = vrm.data.expressions[e];
            from.morph = static_cast<u32>(list.size());
            list.push_back({from.name, 0.0f, {}});
            expressions.push_back(std::move(binds));
            kept.push_back(std::move(from));
        }
        vrm.data.expressions = std::move(kept);
    }
    static std::string name(const cgltf_mesh& mesh, cgltf_size target) {
        if (target < mesh.target_names_count && mesh.target_names[target] && *mesh.target_names[target]) return mesh.target_names[target];
        return "morph" + std::to_string(target);
    }
    // Fills list with the targets that move anything. false: some were left out (kMaxMorphTargets)
    bool collect(const cgltf_data& data) {
        bool all = true;
        for (cgltf_size m = 0; m < data.meshes_count; ++m) {
            const cgltf_mesh& mesh = data.meshes[m];
            for (cgltf_size p = 0; p < mesh.primitives_count; ++p)
                for (cgltf_size t = 0; t < mesh.primitives[p].targets_count; ++t) {
                    const std::string n = name(mesh, t);
                    if (findMorph(list, n) >= 0 || !moves(mesh.primitives[p].targets[t])) continue;
                    if (list.size() >= kMaxMorphTargets) all = false;
                    else list.push_back({n, t < mesh.weights_count ? mesh.weights[t] : 0.0f, {}});
                }
        }
        return all;
    }
    static std::vector<f32> values(const cgltf_morph_target& target, cgltf_attribute_type type) { // three per vertex (Blender writes them sparse)
        std::vector<f32> v;
        for (cgltf_size a = 0; a < target.attributes_count; ++a)
            if (target.attributes[a].type == type && target.attributes[a].data->type == cgltf_type_vec3) {
                v.resize(target.attributes[a].data->count * 3);
                if (cgltf_accessor_unpack_floats(target.attributes[a].data, v.data(), v.size()) != v.size()) v.clear();
            }
        return v;
    }
    static bool moves(const cgltf_morph_target& target) {
        const std::vector<f32> v = values(target, cgltf_attribute_type_position);
        return std::any_of(v.begin(), v.end(), [](f32 f) { return std::fabs(f) > 1e-6f; });
    }
};

void appendPrimitive(const cgltf_primitive& prim, const cgltf_node& node, const f32 world[16], MeshData& out, bool& hadNormals,
                     Materials& materials, bool skinned, const SkinState::Bind* bind, i32 rigidJoint, Morphs& morphs) {
    const cgltf_mesh& owner = *node.mesh;
    const char* meshName = owner.name;
    if (prim.type != cgltf_primitive_type_triangles) return;
    const cgltf_accessor* positions = nullptr;
    const cgltf_accessor* normals = nullptr;
    const cgltf_accessor* colors = nullptr;
    const cgltf_accessor* texcoords = nullptr;
    const cgltf_accessor* jointsAttr = nullptr;
    const cgltf_accessor* weightsAttr = nullptr;
    const TexturePlace place(leadingTexture(prim.material));
    for (cgltf_size i = 0; i < prim.attributes_count; ++i) {
        const cgltf_attribute& a = prim.attributes[i];
        if (a.type == cgltf_attribute_type_position) positions = a.data;
        else if (a.type == cgltf_attribute_type_normal) normals = a.data;
        else if (a.type == cgltf_attribute_type_color && a.index == 0) colors = a.data;
        else if (a.type == cgltf_attribute_type_texcoord && a.index == place.set) texcoords = a.data;
        else if (a.type == cgltf_attribute_type_joints && a.index == 0) jointsAttr = a.data;
        else if (a.type == cgltf_attribute_type_weights && a.index == 0) weightsAttr = a.data;
    }
    if (!positions) return;
    if (materials.mtoon(prim.material)) colors = nullptr; // MToon doesn't read them
    hadNormals = hadNormals && normals != nullptr;
    const u16 material = materials.index(prim.material); // base color is in the material table (vertex color is COLOR_0 only)
    materials.use(material, meshName);

    // Column-major matrix. If the determinant is negative it's a mirror transform, so the winding order is flipped once more.
    const f32* m = world;
    const f32 det =
        m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);

    const u32 base0 = static_cast<u32>(out.vertices.size());
    for (cgltf_size i = 0; i < positions->count; ++i) {
        f32 p[3] = {}, n[3] = {0, 1, 0}, c[4] = {1, 1, 1, 1}, t[2] = {};
        cgltf_accessor_read_float(positions, i, p, 3);
        if (normals) cgltf_accessor_read_float(normals, i, n, 3);
        if (colors) cgltf_accessor_read_float(colors, i, c, cgltf_num_components(colors->type));
        if (texcoords) cgltf_accessor_read_float(texcoords, i, t, 2);
        const Vec3 wp{m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
                      m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]};
        const Vec3 wn = normalize(Vec3{m[0] * n[0] + m[4] * n[1] + m[8] * n[2], m[1] * n[0] + m[5] * n[1] + m[9] * n[2],
                                       m[2] * n[0] + m[6] * n[1] + m[10] * n[2]});
        // glTF is right-handed: flip z to convert to MealKit (left-handed). Texture coordinates stay as glTF (v down, same as DX12)
        out.vertices.push_back({{wp.x, wp.y, -wp.z}, {wn.x, wn.y, -wn.z}, encodeColor(c),
                                packHalf2(place.x[0] * t[0] + place.x[1] * t[1] + place.x[2], place.y[0] * t[0] + place.y[1] * t[1] + place.y[2]), material});
        if (skinned) { // skinned model: primitives without joints attach to the closest ancestor joint (rigidJoint)
            SkinWeights sw;
            sw.joints = static_cast<u32>(rigidJoint);
            if (bind && jointsAttr && weightsAttr) {
                cgltf_uint j[4] = {};
                f32 w[4] = {};
                cgltf_accessor_read_uint(jointsAttr, i, j, 4);
                cgltf_accessor_read_float(weightsAttr, i, w, 4);
                sw.joints = 0;
                for (int k = 0; k < 4; ++k)
                    sw.joints |= static_cast<u32>(j[k] < bind->remap.size() ? bind->remap[j[k]] : 0) << (8 * k);
                sw.weights = packWeights(w);
            }
            out.skin.push_back(sw);
        }
    }
    const auto linear = [&](const f32* v) { // the node's rotation and scale, then z flipped like the vertices
        return Vec3{m[0] * v[0] + m[4] * v[1] + m[8] * v[2], m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
                    -(m[2] * v[0] + m[6] * v[1] + m[10] * v[2])};
    };
    std::vector<MorphDelta> sum(prim.targets_count ? positions->count : 0);
    const auto add = [&](cgltf_size t, f32 weight) {
        const std::vector<f32> dp = Morphs::values(prim.targets[t], cgltf_attribute_type_position);
        const std::vector<f32> dn = Morphs::values(prim.targets[t], cgltf_attribute_type_normal);
        for (cgltf_size i = 0; i < positions->count && i * 3 + 2 < dp.size(); ++i) {
            sum[i].position += linear(&dp[i * 3]) * weight;
            if (i * 3 + 2 < dn.size() && normals) {
                f32 n[3] = {};
                cgltf_accessor_read_float(normals, i, n, 3);
                const f32 size = length(linear(n));
                if (size > 1e-6f) sum[i].normal += linear(&dn[i * 3]) * (1.0f / size * weight);
            }
        }
    };
    const auto keep = [&](MorphTarget& to) {
        for (size_t i = 0; i < sum.size(); ++i) {
            sum[i].vertex = base0 + static_cast<u32>(i);
            if (lengthSq(sum[i].position) > 1e-12f || lengthSq(sum[i].normal) > 1e-8f) to.deltas.push_back(sum[i]);
            sum[i] = {};
        }
    };
    for (size_t e = 0; e < morphs.expressions.size(); ++e) {
        bool any = false;
        for (const Morphs::Bind& b : morphs.expressions[e])
            if (b.mesh == &owner && (!b.node || b.node == &node) && b.target < prim.targets_count) add(b.target, b.weight), any = true;
        if (any) keep(morphs.list[e]);
    }
    for (cgltf_size t = 0; t < prim.targets_count; ++t) {
        const i32 index = findMorph(morphs.list, Morphs::name(owner, t));
        if (index < static_cast<i32>(morphs.expressions.size())) continue;
        add(t, 1.0f);
        keep(morphs.list[static_cast<size_t>(index)]);
    }
    const cgltf_size indexCount = prim.indices ? prim.indices->count : positions->count;
    const bool flip = det >= 0.0f; // flipped once by the z inversion, and again for a mirror transform
    for (cgltf_size i = 0; i + 2 < indexCount; i += 3) {
        u32 tri[3];
        for (int k = 0; k < 3; ++k)
            tri[k] = static_cast<u32>(prim.indices ? cgltf_accessor_read_index(prim.indices, i + k) : i + k);
        out.indices.push_back(base0 + tri[0]);
        out.indices.push_back(base0 + (flip ? tri[2] : tri[1]));
        out.indices.push_back(base0 + (flip ? tri[1] : tri[2]));
    }
}

// Blender's object property "mealkit_piece" (any number but 0) in the node's extras: this object and those under it are one piece of a model
// that breaks (Model::pieces), not part of the whole one
bool isPiece(const cgltf_node& node) {
    const char* at = node.extras.data ? std::strstr(node.extras.data, "\"mealkit_piece\"") : nullptr;
    if (!at) return false;
    at += std::strlen("\"mealkit_piece\"");
    while (*at == ' ' || *at == ':' || *at == '\t' || *at == '\n' || *at == '\r') ++at;
    return std::strncmp(at, "true", 4) == 0 || std::strtof(at, nullptr) != 0.0f;
}

// pieces: where to list the nodes that are pieces instead of reading them (nullptr: reads all, for a piece itself)
void visitNode(const cgltf_node* node, MeshData& out, bool& hadNormals, Materials& materials, const SkinState* skin, Morphs& morphs,
               std::vector<const cgltf_node*>* pieces) {
    if (pieces && isPiece(*node)) {
        pieces->push_back(node);
        return;
    }
    if (node->mesh) {
        f32 world[16];
        cgltf_node_transform_world(node, world);
        const SkinState::Bind* bind = skin ? skin->of(*node) : nullptr;
        if (bind) std::memcpy(world, &bind->mesh.m[0][0], sizeof(world)); // glTF: the node transform of a skinned mesh isn't used (vertices are in bind space)
        const i32 rigid = skin ? skin->jointOf(node) : 0;
        for (cgltf_size i = 0; i < node->mesh->primitives_count; ++i)
            appendPrimitive(node->mesh->primitives[i], *node, world, out, hadNormals, materials, skin != nullptr, bind, rigid, morphs);
    }
    for (cgltf_size i = 0; i < node->children_count; ++i) visitNode(node->children[i], out, hadNormals, materials, skin, morphs, pieces);
}

// glTF column-major matrix → row vector convention Mat4 (memory as is: column i becomes row i)
Mat4 fromGltf(const f32 m[16]) {
    Mat4 r;
    std::memcpy(&r.m[0][0], m, sizeof(f32) * 16);
    return r;
}

// false: the matrix flattens (left as it is)
bool inverseAffine(const Mat4& in, Mat4& out) {
    const auto& m = in.m;
    f64 c[3][3]; // cofactors, transposed
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) {
            const int a = (i + 1) % 3, b = (i + 2) % 3, d = (k + 1) % 3, e = (k + 2) % 3;
            c[k][i] = static_cast<f64>(m[a][d]) * m[b][e] - static_cast<f64>(m[a][e]) * m[b][d];
        }
    const f64 det = m[0][0] * c[0][0] + m[0][1] * c[1][0] + m[0][2] * c[2][0];
    if (!(std::fabs(det) > 1e-30)) return false;
    Mat4 r = Mat4::identity();
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) r.m[i][k] = static_cast<f32>(c[i][k] / det);
    for (int k = 0; k < 3; ++k) r.m[3][k] = static_cast<f32>(-(m[3][0] * c[0][k] + m[3][1] * c[1][k] + m[3][2] * c[2][k]) / det);
    out = r;
    return true;
}

// The same bind matrix but for rounding (an exporter computes it per skin)
bool sameBind(const Mat4& a, const Mat4& b) {
    f32 turn = 0.0f, move = 0.0f, turned = 0.0f, moved = 0.0f;
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 3; ++k) {
            f32& most = i < 3 ? turn : move;
            f32& apart = i < 3 ? turned : moved;
            most = std::max({most, std::fabs(a.m[i][k]), std::fabs(b.m[i][k])});
            apart = std::max(apart, std::fabs(a.m[i][k] - b.m[i][k]));
        }
    return turned <= 1e-4f * turn && moved <= 1e-4f * (turn + move);
}

// The nodes as a Skeleton, parents first. Nodes between two of them come along, and so do those down from where all of them meet: what moves or
// turns there counts. Inverse binds stay identity
void buildSkeleton(const std::vector<const cgltf_node*>& wanted, std::vector<const cgltf_node*>& nodes, Skeleton& out) {
    std::unordered_set<const cgltf_node*> in;
    std::vector<const cgltf_node*> list, tops;
    for (const cgltf_node* n : wanted)
        if (in.insert(n).second) list.push_back(n);
    for (size_t i = 0, count = list.size(); i < count; ++i) {
        const cgltf_node* above = list[i]->parent;
        while (above && !in.count(above)) above = above->parent;
        if (!above) {
            tops.push_back(list[i]);
            continue;
        }
        for (const cgltf_node* n = list[i]->parent; n != above && in.insert(n).second; n = n->parent) list.push_back(n);
    }
    const cgltf_node* meet = tops.empty() ? nullptr : tops[0]->parent; // the nearest node above all tops (Blender: the armature object)
    for (const cgltf_node* top : tops)
        for (;; meet = meet->parent) {
            const cgltf_node* n = top->parent;
            while (n && n != meet) n = n->parent;
            if (n == meet) break;
        }
    for (const cgltf_node* top : tops)
        for (const cgltf_node* n = top->parent; n != meet && in.insert(n).second; n = n->parent) list.push_back(n);

    std::vector<std::pair<u32, const cgltf_node*>> order;
    for (const cgltf_node* n : list) {
        u32 depth = 0;
        for (const cgltf_node* p = n->parent; p; p = p->parent) depth += in.count(p) ? 1 : 0;
        order.emplace_back(depth, n);
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::unordered_map<const cgltf_node*, i32> index;
    nodes.clear();
    out = {};
    for (size_t k = 0; k < order.size(); ++k) {
        const cgltf_node* n = order[k].second;
        index.emplace(n, static_cast<i32>(k));
        nodes.push_back(n);
        Skeleton::Joint j;
        j.name = n->name ? n->name : "joint" + std::to_string(k);
        if (const auto parent = index.find(n->parent); parent != index.end()) j.parent = parent->second;
        if (n->has_translation) j.rest.translation = {n->translation[0], n->translation[1], n->translation[2]};
        if (n->has_rotation) j.rest.rotation = {n->rotation[0], n->rotation[1], n->rotation[2], n->rotation[3]};
        if (n->has_scale) j.rest.scale = {n->scale[0], n->scale[1], n->scale[2]};
        j.inverseBind = Mat4::identity();
        out.joints.push_back(std::move(j));
    }
    if (meet) {
        f32 m[16];
        cgltf_node_transform_world(meet, m);
        out.root = fromGltf(m);
    }
}

// Nodes something is drawn with: joints with a weight, what a mesh without a skin hangs from, and all above them
std::unordered_set<const cgltf_node*> drawnNodes(const cgltf_data& data) {
    std::unordered_set<const cgltf_node*> out;
    const auto mark = [&](const cgltf_node* n) {
        while (n && out.insert(n).second) n = n->parent;
    };
    for (cgltf_size i = 0; i < data.nodes_count; ++i) {
        const cgltf_node& node = data.nodes[i];
        if (!node.mesh) continue;
        if (!node.skin) {
            mark(&node);
            continue;
        }
        for (cgltf_size p = 0; p < node.mesh->primitives_count; ++p) {
            const cgltf_accessor *joints = nullptr, *weights = nullptr;
            const cgltf_primitive& prim = node.mesh->primitives[p];
            for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
                if (prim.attributes[a].index != 0) continue;
                if (prim.attributes[a].type == cgltf_attribute_type_joints) joints = prim.attributes[a].data;
                if (prim.attributes[a].type == cgltf_attribute_type_weights) weights = prim.attributes[a].data;
            }
            for (cgltf_size v = 0; joints && weights && v < joints->count; ++v) {
                cgltf_uint j[4] = {};
                f32 w[4] = {};
                cgltf_accessor_read_uint(joints, v, j, 4);
                cgltf_accessor_read_float(weights, v, w, 4);
                for (int k = 0; k < 4; ++k)
                    if (w[k] > 0.0f && j[k] < node.skin->joints_count) mark(node.skin->joints[j[k]]);
            }
        }
    }
    return out;
}

// Nodes that constraints follow come along with the joints (or nodes above them) that follow them
void addFollowed(const cgltf_data& data, const std::vector<JointConstraint>& constraints, std::vector<const cgltf_node*>& wanted) {
    if (constraints.empty() || wanted.empty()) return;
    std::unordered_set<const cgltf_node*> in;
    const auto add = [&](const cgltf_node* n) {
        while (n && in.insert(n).second) n = n->parent;
    };
    for (const cgltf_node* n : wanted) add(n);
    for (bool any = true; any;) {
        any = false;
        for (const JointConstraint& c : constraints) {
            if (c.source >= data.nodes_count || !in.count(&data.nodes[c.joint]) || in.count(&data.nodes[c.source])) continue;
            wanted.push_back(&data.nodes[c.source]);
            add(wanted.back());
            any = true;
        }
    }
}

// The file's constraints, nodes to joints
void addConstraints(const cgltf_data& data, const SkinState& state, const std::vector<JointConstraint>& from, Skeleton& skeleton) {
    const auto jointAt = [&](u32 node) { return node < data.nodes_count ? static_cast<u32>(std::find(state.nodes.begin(), state.nodes.end(), &data.nodes[node]) - state.nodes.begin()) : ~0u; };
    for (JointConstraint c : from) {
        c.joint = jointAt(c.joint);
        if (c.joint >= state.nodes.size()) continue; // moves nothing that is drawn
        c.source = jointAt(c.source);
        skeleton.constraints.push_back(c);
    }
}

// All skins of the file → one Skeleton. Skins that bind a joint another way than the one before them: a mesh bound elsewhere as a whole is moved
// there (Bind::mesh), anything else gets a joint of its own that follows the real one. false if there are too many joints
bool readSkins(const std::string& path, const cgltf_data& data, const std::vector<JointConstraint>& constraints, SkinState& state, Skeleton& out, std::string& why) {
    std::vector<const cgltf_node*> wanted;
    for (cgltf_size s = 0; s < data.skins_count; ++s) wanted.insert(wanted.end(), data.skins[s].joints, data.skins[s].joints + data.skins[s].joints_count);
    if (wanted.empty()) return false;
    addFollowed(data, constraints, wanted);
    buildSkeleton(wanted, state.nodes, out);
    if (const size_t all = out.joints.size(); all > kMaxJoints) { // leave out what moves no vertex (hair tips, twist helpers of an exporter)
        const std::unordered_set<const cgltf_node*> drawn = drawnNodes(data);
        std::erase_if(wanted, [&](const cgltf_node* n) { return !drawn.count(n); });
        addFollowed(data, constraints, wanted);
        buildSkeleton(wanted, state.nodes, out);
        if (wanted.empty() || out.joints.size() > kMaxJoints) {
            why = std::to_string(all) + " joints, " + std::to_string(out.joints.size()) + " of them move vertices (max " + std::to_string(kMaxJoints) + ")";
            out = {};
            return false;
        }
        MEALKIT_WARN("Model %s: %zu joints (max %u), %zu that move no vertex are left out", path.c_str(), all, kMaxJoints, all - out.joints.size());
    }
    const size_t joints = out.joints.size();
    std::unordered_map<const cgltf_node*, u16> index;
    for (size_t k = 0; k < joints; ++k) index.emplace(state.nodes[k], static_cast<u16>(k));
    std::vector<u8> bound(joints, 0);
    std::vector<std::pair<u16, u16>> again; // joint → the one with its next bind matrix
    for (cgltf_size s = 0; s < data.skins_count; ++s) {
        const cgltf_skin& skin = data.skins[s];
        SkinState::Bind bind;
        bind.skin = &skin;
        bind.remap.assign(skin.joints_count, 0);
        std::vector<Mat4> binds(skin.joints_count, Mat4::identity());
        bool first = true, whole = true;
        for (size_t i = 0; i < skin.joints_count; ++i) {
            f32 ib[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            if (skin.inverse_bind_matrices) cgltf_accessor_read_float(skin.inverse_bind_matrices, i, ib, 16);
            binds[i] = fromGltf(ib);
            const auto at = index.find(skin.joints[i]);
            if (at == index.end()) { // left out: no vertex asks for it
                bind.remap[i] = 0xFFFF;
                continue;
            }
            bind.remap[i] = at->second;
            if (!bound[at->second]) continue;
            const Mat4& before = out.joints[at->second].inverseBind;
            Mat4 back;
            if (std::exchange(first, false) && !sameBind(binds[i], before) && inverseAffine(before, back)) bind.mesh = binds[i] * back;
            whole = whole && sameBind(binds[i], bind.mesh * before);
        }
        Mat4 toMesh;
        if (!whole || !inverseAffine(bind.mesh, toMesh)) bind.mesh = toMesh = Mat4::identity();
        for (size_t i = 0; i < skin.joints_count; ++i) {
            u16& to = bind.remap[i];
            if (to == 0xFFFF) {
                to = 0;
                continue;
            }
            if (!std::exchange(bound[to], u8{1})) {
                out.joints[to].inverseBind = whole ? toMesh * binds[i] : binds[i];
                continue;
            }
            if (whole || sameBind(binds[i], out.joints[to].inverseBind)) continue;
            u16 have = to;
            for (const auto& [from, next] : again)
                if (from == to && sameBind(binds[i], out.joints[next].inverseBind)) have = next;
            if (have == to) {
                have = static_cast<u16>(out.joints.size());
                again.emplace_back(to, have);
                Skeleton::Joint j;
                j.name = out.joints[to].name + " (bind " + std::to_string(s + 1) + ")";
                j.parent = to;
                j.inverseBind = binds[i];
                out.joints.push_back(std::move(j));
                state.nodes.push_back(nullptr);
            }
            to = have;
        }
        state.skins.push_back(std::move(bind));
    }
    if (out.joints.size() > kMaxJoints) {
        why = std::to_string(out.joints.size()) + " joints with the ones its skins bind differently (max " + std::to_string(kMaxJoints) + ")";
        out = {};
        state = {};
        return false;
    }
    std::vector<Mat4> world;
    std::vector<JointPose> rest;
    restPose(out, rest);
    jointMatrices(out, rest, world);
    for (size_t k = 0; k < joints; ++k) // on no skin: only meshes that hang from it use it, where it stands
        if (!bound[k]) inverseAffine(world[k], out.joints[k].inverseBind);
    return true;
}

// Values of a channel at each baked frame: fn(frame, a, b, u) with the two keys around it
template <class Fn>
void bakeChannel(const cgltf_animation_sampler& s, size_t comps, u32 frames, Fn fn) {
    const size_t keys = s.input->count;
    if (keys == 0) return;
    const bool cubic = s.interpolation == cgltf_interpolation_type_cubic_spline;
    std::vector<f32> times(keys), values(keys * comps);
    const cgltf_size width = cgltf_num_components(s.output->type); // weights are single numbers, comps of them per key
    for (size_t k = 0; k < keys; ++k) {
        cgltf_accessor_read_float(s.input, k, &times[k], 1);
        const size_t key = cubic ? k * 3 + 1 : k;
        for (size_t c = 0; c < comps; c += width) cgltf_accessor_read_float(s.output, key * (comps / width) + c / width, &values[k * comps + c], width);
    }
    for (u32 f = 0; f < frames; ++f) {
        const f32 t = static_cast<f32>(f) / static_cast<f32>(kClipFrameRate);
        size_t k = 0;
        while (k + 1 < keys && times[k + 1] <= t) ++k;
        const size_t k1 = std::min(k + 1, keys - 1);
        f32 u = 0.0f;
        if (k1 != k && t > times[k] && s.interpolation != cgltf_interpolation_type_step)
            u = std::clamp((t - times[k]) / std::max(times[k1] - times[k], 1e-6f), 0.0f, 1.0f);
        fn(f, &values[k * comps], &values[k1 * comps], u);
    }
}

// glTF animation → clip baked at 30 Hz. Channels that move non-joint nodes are dropped.
// Interpolation: linear (rotations nlerp), step, and cubic spline as linear between key values (tangents unused)
AnimationClip bakeClip(const cgltf_animation& anim, const SkinState& state, const Skeleton& skeleton, const std::vector<MorphTarget>& morphs, size_t index) {
    AnimationClip clip;
    clip.name = anim.name && *anim.name ? anim.name : "clip" + std::to_string(index);
    f32 duration = 0.0f;
    for (cgltf_size c = 0; c < anim.channels_count; ++c) {
        const cgltf_accessor* input = anim.channels[c].sampler->input;
        if (input->count) {
            f32 last = 0.0f;
            cgltf_accessor_read_float(input, input->count - 1, &last, 1);
            duration = std::max(duration, last);
        }
    }
    const u32 joints = static_cast<u32>(skeleton.joints.size());
    clip.frames = static_cast<u32>(std::ceil(duration * static_cast<f32>(kClipFrameRate) - 1e-3f)) + 1;
    clip.duration = static_cast<f32>(clip.frames - 1) / static_cast<f32>(kClipFrameRate);
    clip.poses.resize(static_cast<size_t>(clip.frames) * joints);
    for (u32 f = 0; f < clip.frames; ++f)
        for (u32 j = 0; j < joints; ++j) clip.poses[static_cast<size_t>(f) * joints + j] = skeleton.joints[j].rest;
    clip.keyed.assign(joints, 0);
    for (cgltf_size c = 0; c < anim.channels_count; ++c) { // shape keys
        const cgltf_animation_channel& ch = anim.channels[c];
        const cgltf_mesh* mesh = ch.target_node ? ch.target_node->mesh : nullptr;
        if (ch.target_path != cgltf_animation_path_type_weights || !mesh || mesh->primitives_count == 0) continue;
        const size_t count = morphs.size(), targets = mesh->primitives[0].targets_count;
        if (count == 0 || targets == 0 || cgltf_num_components(ch.sampler->output->type) != 1) continue;
        if (clip.morphs.empty()) {
            clip.morphs.resize(static_cast<size_t>(clip.frames) * count);
            for (size_t i = 0; i < clip.morphs.size(); ++i) clip.morphs[i] = morphs[i % count].rest;
        }
        std::vector<i32> to(targets);
        for (size_t t = 0; t < targets; ++t) to[t] = findMorph(morphs, Morphs::name(*mesh, t));
        bakeChannel(*ch.sampler, targets, clip.frames, [&](u32 f, const f32* a, const f32* b, f32 u) {
            for (size_t t = 0; t < targets; ++t)
                if (to[t] >= 0) clip.morphs[f * count + static_cast<size_t>(to[t])] = lerp(a[t], b[t], u);
        });
    }
    for (cgltf_size c = 0; c < anim.channels_count; ++c) {
        const cgltf_animation_channel& ch = anim.channels[c];
        i32 joint = -1;
        for (size_t k = 0; k < state.nodes.size(); ++k)
            if (state.nodes[k] == ch.target_node) joint = static_cast<i32>(k);
        const cgltf_animation_path_type path = ch.target_path;
        if (joint < 0 || path == cgltf_animation_path_type_weights || path == cgltf_animation_path_type_invalid) continue;
        clip.keyed[static_cast<size_t>(joint)] = 1;
        bakeChannel(*ch.sampler, path == cgltf_animation_path_type_rotation ? 4 : 3, clip.frames, [&](u32 f, const f32* a, const f32* b, f32 u) {
            JointPose& pose = clip.poses[static_cast<size_t>(f) * joints + static_cast<size_t>(joint)];
            if (path == cgltf_animation_path_type_rotation)
                pose.rotation = nlerp({a[0], a[1], a[2], a[3]}, {b[0], b[1], b[2], b[3]}, u);
            else {
                const Vec3 v = lerp(Vec3{a[0], a[1], a[2]}, Vec3{b[0], b[1], b[2]}, u);
                if (path == cgltf_animation_path_type_translation) pose.translation = v;
                else pose.scale = v;
            }
        });
    }
    return clip;
}

// Skeleton::Joint::tip: from the vertices a joint moves most, seen from the joint: where their middle is, or the way a long shape (an arm) goes
void findTips(const cgltf_data& data, const std::vector<const cgltf_node*>& nodes, Skeleton& skeleton) {
    std::unordered_map<const cgltf_node*, size_t> index;
    for (size_t j = 0; j < nodes.size(); ++j)
        if (nodes[j]) index.emplace(nodes[j], j);
    struct Cloud {
        f64 count = 0.0, at[3] = {}, by[3][3] = {}; // sums of places and of their products
    };
    std::vector<Cloud> clouds(nodes.size());
    for (cgltf_size n = 0; n < data.nodes_count; ++n) {
        const cgltf_node& node = data.nodes[n];
        if (!node.mesh || !node.skin) continue;
        std::vector<Mat4> binds(node.skin->joints_count, Mat4::identity());
        for (size_t i = 0; i < binds.size() && node.skin->inverse_bind_matrices; ++i) {
            f32 m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            cgltf_accessor_read_float(node.skin->inverse_bind_matrices, i, m, 16);
            binds[i] = fromGltf(m);
        }
        for (cgltf_size p = 0; p < node.mesh->primitives_count; ++p) {
            const cgltf_primitive& prim = node.mesh->primitives[p];
            const cgltf_accessor *places = nullptr, *joints = nullptr, *weights = nullptr;
            for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
                if (prim.attributes[a].index != 0) continue;
                if (prim.attributes[a].type == cgltf_attribute_type_position) places = prim.attributes[a].data;
                if (prim.attributes[a].type == cgltf_attribute_type_joints) joints = prim.attributes[a].data;
                if (prim.attributes[a].type == cgltf_attribute_type_weights) weights = prim.attributes[a].data;
            }
            for (cgltf_size v = 0; places && joints && weights && v < places->count; ++v) {
                cgltf_uint j[4] = {};
                f32 w[4] = {}, at[3] = {};
                cgltf_accessor_read_uint(joints, v, j, 4);
                cgltf_accessor_read_float(weights, v, w, 4);
                const size_t k = static_cast<size_t>(std::max_element(w, w + 4) - w);
                if (w[k] < 0.5f || j[k] >= binds.size()) continue;
                const auto found = index.find(node.skin->joints[j[k]]);
                if (found == index.end()) continue;
                cgltf_accessor_read_float(places, v, at, 3);
                const auto& m = binds[j[k]].m;
                Cloud& c = clouds[found->second];
                f64 local[3];
                for (int k2 = 0; k2 < 3; ++k2) local[k2] = at[0] * m[0][k2] + at[1] * m[1][k2] + at[2] * m[2][k2] + m[3][k2];
                c.count += 1.0;
                for (int r = 0; r < 3; ++r) {
                    c.at[r] += local[r];
                    for (int k2 = 0; k2 < 3; ++k2) c.by[r][k2] += local[r] * local[k2];
                }
            }
        }
    }
    for (size_t j = 0; j < clouds.size(); ++j) {
        const Cloud& c = clouds[j];
        if (c.count < 1.0) continue;
        f64 spread[3][3], all = 0.0;
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) spread[r][k] = c.by[r][k] / c.count - c.at[r] * c.at[k] / (c.count * c.count);
        for (int r = 0; r < 3; ++r) all += spread[r][r];
        const Vec3 middle{static_cast<f32>(c.at[0] / c.count), static_cast<f32>(c.at[1] / c.count), static_cast<f32>(c.at[2] / c.count)};
        Vec3 way = normalize(middle);
        f32 along = 0.0f;
        for (int i = 0; i < 32; ++i) { // the longest axis
            const auto row = [&](int r) { return static_cast<f32>((spread[r][0] * way.x + spread[r][1] * way.y + spread[r][2] * way.z) / std::max(all, 1e-30)); };
            const Vec3 next{row(0), row(1), row(2)};
            along = length(next);
            if (along > 1e-6f) way = normalize(next);
        }
        skeleton.joints[j].tip = along > 0.75f && dot(way, middle) > 0.0f ? way * length(middle) : middle;
    }
}

// Skeleton::human: from the file's VRM part, the joints' names and the sidecar
void findHuman(const std::string& path, const std::vector<std::pair<std::string, u32>>& bones, const cgltf_data& data, const ImportOptions& importing,
               const std::vector<const cgltf_node*>& nodes, Skeleton& skeleton) {
    std::vector<std::pair<std::string, i32>> known;
    for (const auto& [bone, node] : bones)
        if (const auto at = std::find(nodes.begin(), nodes.end(), &data.nodes[node]); at != nodes.end()) known.emplace_back(bone, static_cast<i32>(at - nodes.begin()));
    std::vector<std::string> problems;
    mapHumanBones(skeleton, known, importing.bones, problems);
    for (const std::string& p : problems) MEALKIT_WARN("%s%s: %s", path.c_str(), kImportSuffix, p.c_str());
}

// A file without meshes: the clips of its animated nodes, for other models (<model>.import "animations <file>"). Cameras are asset/Cutscene.h's.
// false: nothing moves. An import scale isn't for these files: the model that uses them has one
bool importClips(const std::string& path, const cgltf_data& data, const ImportOptions& importing, CookedModel& model) {
    std::vector<const cgltf_node*> wanted;
    for (cgltf_size s = 0; s < data.skins_count; ++s) wanted.insert(wanted.end(), data.skins[s].joints, data.skins[s].joints + data.skins[s].joints_count);
    const auto camera = [](const cgltf_node& n) {
        return n.camera || std::any_of(n.children, n.children + n.children_count, [](const cgltf_node* c) { return c->camera != nullptr; });
    };
    bool moves = false;
    for (cgltf_size a = 0; a < data.animations_count; ++a)
        for (cgltf_size c = 0; c < data.animations[a].channels_count; ++c) {
            const cgltf_animation_channel& ch = data.animations[a].channels[c];
            if (!ch.target_node || ch.target_path == cgltf_animation_path_type_weights || ch.target_path == cgltf_animation_path_type_invalid || camera(*ch.target_node)) continue;
            wanted.push_back(ch.target_node);
            moves = true;
        }
    model = {};
    if (!moves) return false;
    SkinState state;
    // Without a skin only the moving nodes are known. Which bones of a human they are, and how it stands, takes the others too: all below the armature,
    // or below the first node where there is none
    const std::vector<const cgltf_node*> moving = wanted;
    for (const bool first : {false, true}) {
        if (data.skins_count) break;
        std::unordered_set<const cgltf_node*> in;
        const auto add = [&](const auto& self, const cgltf_node* n) -> void {
            if (n->mesh || n->camera || n->light || !in.insert(n).second) return;
            wanted.push_back(n);
            for (cgltf_size c = 0; c < n->children_count; ++c) self(self, n->children[c]);
        };
        wanted = moving;
        for (const cgltf_node* n : moving) {
            while (n->parent && (first || n->parent->parent)) n = n->parent;
            add(add, n);
        }
        buildSkeleton(wanted, state.nodes, model.skeleton);
        findHuman(path, humanBones(data), data, importing, state.nodes, model.skeleton);
        if (!model.skeleton.human.empty()) break;
        wanted = moving;
    }
    if (model.skeleton.human.empty()) {
        buildSkeleton(wanted, state.nodes, model.skeleton);
        if (data.skins_count) findHuman(path, humanBones(data), data, importing, state.nodes, model.skeleton);
    }
    if (state.nodes.size() > 0x7FFF) return false; // AnimationClip::sharedJoints
    model.bones = static_cast<u32>(state.nodes.size());
    for (cgltf_size a = 0; a < data.animations_count; ++a) {
        AnimationClip clip = bakeClip(data.animations[a], state, model.skeleton, {}, a);
        if (std::find(clip.keyed.begin(), clip.keyed.end(), u8{1}) != clip.keyed.end()) model.clips.push_back(std::move(clip));
    }
    return !model.clips.empty();
}

// Material features outside the supported range (warned and ignored on load, docs/CODING_MODEL.md "Models, materials, textures")
void warnUnsupported(const std::string& path, const cgltf_material& m, std::vector<std::string>& ignored) {
    const char* name = m.name ? m.name : "?";
    const auto warn = [&](const char* what) {
        MEALKIT_WARN("Model %s, material '%s': %s is not supported (ignored)", path.c_str(), name, what);
        ignored.push_back(std::string(what) + " is not supported (ignored)");
    };
    if (m.has_pbr_specular_glossiness) warn("specular-glossiness");
    if (m.has_transmission || m.has_diffuse_transmission || m.has_volume) warn("transmission");
    if (m.has_sheen) warn("sheen");
    if (m.has_iridescence) warn("iridescence");
    if (m.has_anisotropy) warn("anisotropy");
    if (m.has_specular || m.has_ior) warn("specular / IOR");
}

// Encoded bytes of a glTF image (buffer view inside the glb, or a file next to the .gltf)
bool imageBytes(const cgltf_image& image, const std::string& gltfPath, std::string& out, const u8** data, size_t* size) {
    if (image.buffer_view && image.buffer_view->buffer->data) {
        *data = static_cast<const u8*>(image.buffer_view->buffer->data) + image.buffer_view->offset;
        *size = image.buffer_view->size;
        return true;
    }
    if (image.uri && std::strncmp(image.uri, "data:", 5) != 0) {
        char decoded[1024];
        std::snprintf(decoded, sizeof(decoded), "%s", image.uri);
        cgltf_decode_uri(decoded);
        if (!readTextFile(parentDirectory(gltfPath) + "/" + decoded, out)) return false;
        *data = reinterpret_cast<const u8*>(out.data());
        *size = out.size();
        return true;
    }
    return false; // data URIs aren't read (Blender embeds in the glb)
}

void computeNormals(MeshData& mesh) {
    for (Vertex& v : mesh.vertices) v.normal = {};
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        Vertex& a = mesh.vertices[mesh.indices[i]];
        Vertex& b = mesh.vertices[mesh.indices[i + 1]];
        Vertex& c = mesh.vertices[mesh.indices[i + 2]];
        const Vec3 n = cross(b.position - a.position, c.position - a.position);
        a.normal += n;
        b.normal += n;
        c.normal += n;
    }
    for (Vertex& v : mesh.vertices) v.normal = normalize(v.normal);
}

// Cleans up vertex format V (first field is position)
template <class V>
void optimizeVertices(std::vector<V>& in, std::vector<u32>& indices) {
    const size_t indexCount = indices.size();
    std::vector<u32> remap(in.size());
    const size_t unique = meshopt_generateVertexRemap(remap.data(), indices.data(), indexCount, in.data(), in.size(), sizeof(V));
    std::vector<V> vertices(unique);
    meshopt_remapVertexBuffer(vertices.data(), in.data(), in.size(), sizeof(V), remap.data());
    meshopt_remapIndexBuffer(indices.data(), indices.data(), indexCount, remap.data());
    meshopt_optimizeVertexCache(indices.data(), indices.data(), indexCount, unique);
    meshopt_optimizeOverdraw(indices.data(), indices.data(), indexCount, reinterpret_cast<const f32*>(vertices.data()), unique, sizeof(V), 1.05f);
    const size_t used = meshopt_optimizeVertexFetch(vertices.data(), indices.data(), indexCount, vertices.data(), unique, sizeof(V));
    vertices.resize(used);
    in = std::move(vertices);
}

// The pieces of a model that breaks. Without other meshes the whole model is all of them together
void readPieces(const std::string& path, const std::vector<const cgltf_node*>& nodes, MeshData& whole, bool& hadNormals, Materials& materials,
                bool skinned, std::vector<CookedPiece>& out) {
    if (nodes.empty()) return;
    if (skinned) {
        MEALKIT_WARN("Model %s: pieces are for models without a skeleton (ignored)", path.c_str());
        return;
    }
    if (nodes.size() > kMaxPieces) MEALKIT_WARN("Model %s: %zu pieces, only the first %u are used", path.c_str(), nodes.size(), kMaxPieces);
    const bool alone = whole.indices.empty();
    for (const cgltf_node* node : nodes) {
        if (out.size() >= kMaxPieces) break;
        CookedPiece p;
        p.name = node->name ? node->name : "piece" + std::to_string(out.size());
        bool normals = true;
        Morphs none;
        visitNode(node, p.mesh, normals, materials, nullptr, none, nullptr);
        if (p.mesh.indices.empty()) continue;
        if (!normals) computeNormals(p.mesh);
        if (alone) {
            const u32 base = static_cast<u32>(whole.vertices.size());
            whole.vertices.insert(whole.vertices.end(), p.mesh.vertices.begin(), p.mesh.vertices.end());
            for (u32 i : p.mesh.indices) whole.indices.push_back(base + i);
        }
        Vec3 lo = p.mesh.vertices[0].position, hi = lo;
        for (const Vertex& v : p.mesh.vertices) {
            lo = {std::min(lo.x, v.position.x), std::min(lo.y, v.position.y), std::min(lo.z, v.position.z)};
            hi = {std::max(hi.x, v.position.x), std::max(hi.y, v.position.y), std::max(hi.z, v.position.z)};
        }
        p.center = (lo + hi) * 0.5f;
        for (Vertex& v : p.mesh.vertices) v.position = v.position - p.center;
        // Before optimization, like the whole model's hull: the same numbers on every PC
        f32 six = 0.0f;
        for (size_t i = 0; i + 2 < p.mesh.indices.size(); i += 3)
            six += dot(p.mesh.vertices[p.mesh.indices[i]].position,
                       cross(p.mesh.vertices[p.mesh.indices[i + 1]].position, p.mesh.vertices[p.mesh.indices[i + 2]].position));
        p.volume = std::fabs(six) / 6.0f;
        for (const Vertex& v : p.mesh.vertices) { // corners once each: a cut face shares its corners with its neighbors
            if (p.hullPoints.size() >= kMaxHullPoints) break;
            if (std::none_of(p.hullPoints.begin(), p.hullPoints.end(), [&](const Vec3& h) { return lengthSq(h - v.position) < 1e-10f; })) p.hullPoints.push_back(v.position);
        }
        optimizeVertices(p.mesh.vertices, p.mesh.indices);
        out.push_back(std::move(p));
    }
    if (alone) hadNormals = true; // each piece has its own already
}

struct SkinnedVertex {
    Vertex v;
    SkinWeights s;
};

void optimize(MeshData& mesh) {
    if (mesh.skin.empty()) {
        optimizeVertices(mesh.vertices, mesh.indices);
        return;
    }
    std::vector<SkinnedVertex> both(mesh.vertices.size());
    for (size_t i = 0; i < both.size(); ++i) both[i] = {mesh.vertices[i], mesh.skin[i]};
    optimizeVertices(both, mesh.indices);
    mesh.vertices.resize(both.size());
    mesh.skin.resize(both.size());
    for (size_t i = 0; i < both.size(); ++i) {
        mesh.vertices[i] = both[i].v;
        mesh.skin[i] = both[i].s;
    }
}

// optimize() for a mesh with vertices that move on their own: they come first (Model::movedVertices, returned), deltas follow their vertices,
// and vertices that differ only in how they move stay apart (closed lips)
u32 optimizeMoved(MeshData& mesh, const std::vector<MaterialData>& materials, std::vector<MorphTarget>& morphs) {
    struct Key {
        Vertex v;
        SkinWeights s;
        u32 moves; // hash of its deltas, 0 = none
    };
    const size_t count = mesh.vertices.size(), indexCount = mesh.indices.size();
    std::vector<Hasher> hash(count);
    std::vector<u8> moved(count, 0);
    for (u32 t = 0; t < morphs.size(); ++t)
        for (const MorphDelta& d : morphs[t].deltas) {
            hash[d.vertex].bytes(&t, sizeof(t));
            hash[d.vertex].bytes(&d.position, sizeof(Vec3) * 2);
            moved[d.vertex] = 1;
        }
    std::vector<Key> keys(count);
    for (size_t i = 0; i < count; ++i) {
        keys[i] = {mesh.vertices[i], mesh.skin[i], moved[i] ? static_cast<u32>(hash[i].value ^ (hash[i].value >> 32)) | 1u : 0u};
        const u16 material = mesh.vertices[i].material;
        if (material < materials.size() && (materials[material].features & kMaterialCloth)) moved[i] = 1;
    }
    std::vector<u32> remap(count), fetch(count, ~0u);
    const size_t unique = meshopt_generateVertexRemap(remap.data(), mesh.indices.data(), indexCount, keys.data(), count, sizeof(Key));
    std::vector<Key> merged(unique);
    std::vector<u8> mergedMoves(unique, 0);
    meshopt_remapVertexBuffer(merged.data(), keys.data(), count, sizeof(Key), remap.data());
    for (size_t i = 0; i < count; ++i)
        if (remap[i] != ~0u) mergedMoves[remap[i]] = static_cast<u8>(mergedMoves[remap[i]] | moved[i]);
    meshopt_remapIndexBuffer(mesh.indices.data(), mesh.indices.data(), indexCount, remap.data());
    meshopt_optimizeVertexCache(mesh.indices.data(), mesh.indices.data(), indexCount, unique);
    meshopt_optimizeOverdraw(mesh.indices.data(), mesh.indices.data(), indexCount, &merged[0].v.position.x, unique, sizeof(Key), 1.05f);
    const size_t used = meshopt_optimizeVertexFetchRemap(fetch.data(), mesh.indices.data(), indexCount, unique);
    std::vector<u32> order(used), place(used); // moving ones first, each group in fetch order
    std::vector<u8> movesAt(used, 0);
    for (size_t i = 0; i < unique; ++i)
        if (fetch[i] < used) order[fetch[i]] = static_cast<u32>(i), movesAt[fetch[i]] = mergedMoves[i];
    u32 next = 0;
    for (size_t i = 0; i < used; ++i)
        if (movesAt[i]) place[i] = next++;
    const u32 movedCount = next;
    for (size_t i = 0; i < used; ++i)
        if (!movesAt[i]) place[i] = next++;
    mesh.vertices.assign(used, Vertex{});
    mesh.skin.assign(used, SkinWeights{});
    for (size_t i = 0; i < used; ++i) {
        mesh.vertices[place[i]] = merged[order[i]].v;
        mesh.skin[place[i]] = merged[order[i]].s;
    }
    for (u32& i : mesh.indices) i = place[fetch[i]];
    for (MorphTarget& t : morphs) {
        std::vector<MorphDelta> deltas;
        std::vector<u8> have(movedCount, 0);
        for (MorphDelta d : t.deltas) {
            const u32 m = remap[d.vertex];
            if (m == ~0u || fetch[m] >= used) continue; // a vertex no triangle uses
            d.vertex = place[fetch[m]];
            if (std::exchange(have[d.vertex], u8{1})) continue; // merged with an equal one
            deltas.push_back(d);
        }
        std::sort(deltas.begin(), deltas.end(), [](const MorphDelta& a, const MorphDelta& b) { return a.vertex < b.vertex; });
        t.deltas = std::move(deltas);
    }
    return movedCount;
}

// Every length of the model times s (a uniform scale about its origin: rotations and scales stay)
void scaleLengths(f32 s, MeshData& mesh, std::vector<CookedPiece>& pieces, std::vector<MorphTarget>& morphs, Skeleton& skeleton,
                  std::vector<AnimationClip>& clips, SpringBones& springs) {
    for (Vertex& v : mesh.vertices) v.position = v.position * s;
    for (CookedPiece& p : pieces) {
        p.center = p.center * s;
        p.volume *= s * s * s;
        for (Vec3& h : p.hullPoints) h = h * s;
        for (Vertex& v : p.mesh.vertices) v.position = v.position * s;
    }
    for (MorphTarget& t : morphs)
        for (MorphDelta& d : t.deltas) d.position = d.position * s;
    for (Skeleton::Joint& j : skeleton.joints) {
        j.rest.translation = j.rest.translation * s;
        for (int i = 0; i < 3; ++i) j.inverseBind.m[3][i] *= s; // row vectors: the translation row
    }
    for (int i = 0; i < 3; ++i) skeleton.root.m[3][i] *= s;
    for (AnimationClip& c : clips)
        for (JointPose& pose : c.poses) pose.translation = pose.translation * s;
    for (SpringJoint& j : springs.joints) j.head *= s, j.tail *= s, j.stiffness *= s, j.radius *= s, j.gravity *= s; // it swings the same
    for (SpringCollider& c : springs.colliders) c.a *= s, c.b *= s, c.radius *= s;
}

// Half a turn about y for a VRM 1.0, which looks the other way than every model here. Each joint's own axes turn with it, so a joint without a
// rotation stays one, and clips too
void turnAround(MeshData& mesh, std::vector<MorphTarget>& morphs, Skeleton& skeleton, std::vector<AnimationClip>& clips, VrmData& vrm,
                SpringBones& springs) {
    const auto turn = [](Vec3& v) { v = {-v.x, v.y, -v.z}; };
    const auto turnMatrix = [](Mat4& m) {
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k)
                if ((i + k) % 2) m.m[i][k] = -m.m[i][k];
    };
    for (Vertex& v : mesh.vertices) turn(v.position), turn(v.normal);
    for (MorphTarget& t : morphs)
        for (MorphDelta& d : t.deltas) turn(d.position), turn(d.normal);
    for (Skeleton::Joint& j : skeleton.joints) j.rest = AnimationClip::turned(j.rest), turnMatrix(j.inverseBind), turn(j.tip);
    turnMatrix(skeleton.root);
    for (JointConstraint& c : skeleton.constraints) turn(c.axis);
    for (AnimationClip& c : clips)
        for (JointPose& p : c.poses) p = AnimationClip::turned(p);
    turn(vrm.lookAt.offset);
    for (SpringJoint& j : springs.joints) turn(j.head), turn(j.tail), turn(j.gravity);
    for (SpringCollider& c : springs.colliders) turn(c.a), turn(c.b);
}

// Leaves out the largest mip levels until the texture fits. A block-compressed top level stays a multiple of 4
void limitTextureSize(CompressedTexture& t, u32 limit) {
    while (limit && std::max(t.width, t.height) > limit && t.mipLevels > 1) {
        const u32 width = std::max(t.width / 2, 1u), height = std::max(t.height / 2, 1u);
        const size_t top = static_cast<size_t>((t.width + 3) / 4) * ((t.height + 3) / 4) * 16;
        if (width % 4 || height % 4 || top > t.data.size()) break;
        t.data.erase(t.data.begin(), t.data.begin() + static_cast<std::ptrdiff_t>(top));
        t.width = width;
        t.height = height;
        --t.mipLevels;
    }
}

// The import lines of "<file>.import" (none: the defaults)
ImportOptions importOptions(const std::string& file) {
    const std::string sidecar = file + kImportSuffix;
    std::string text;
    if (!fileExists(sidecar) || !readTextFile(sidecar, text)) return {};
    std::vector<std::string> problems;
    const ImportOptions out = readImportOptions(text, sidecar, problems);
    for (const std::string& p : problems) MEALKIT_WARN("%s", p.c_str());
    return out;
}

// LOD: a mesh with reduced triangles. Not created if it doesn't reduce enough.
bool makeLod(const MeshData& source, f32 ratio, f32 maxError, MeshData& out) {
    const size_t target = static_cast<size_t>(static_cast<f32>(source.indices.size()) * ratio) / 3 * 3;
    std::vector<u32> indices(source.indices.size());
    f32 error = 0.0f;
    const size_t count =
        meshopt_simplify(indices.data(), source.indices.data(), source.indices.size(), &source.vertices[0].position.x,
                         source.vertices.size(), sizeof(Vertex), target, maxError, 0, &error);
    if (count < 3 || count > source.indices.size() * 8 / 10) return false;
    indices.resize(count);
    meshopt_optimizeVertexCache(indices.data(), indices.data(), count, source.vertices.size());
    std::vector<Vertex> vertices(source.vertices.size());
    const size_t used = meshopt_optimizeVertexFetch(vertices.data(), indices.data(), count, source.vertices.data(),
                                                    source.vertices.size(), sizeof(Vertex));
    vertices.resize(used);
    out.vertices = std::move(vertices);
    out.indices = std::move(indices);
    return true;
}

} // namespace

bool importModel(const std::string& path, CookedModel& model, TextureCompressor compress, std::string& error) {
    MEALKIT_ZONE("Load glTF");
    cgltf_options options{};
    options.file.read = readFile;
    options.file.release = releaseFile;
    cgltf_data* data = nullptr;
    cgltf_result r = cgltf_parse_file(&options, path.c_str(), &data);
    if (r == cgltf_result_success) r = cgltf_load_buffers(&options, data, path.c_str());
    if (r == cgltf_result_success) r = cgltf_validate(data);
    if (r != cgltf_result_success) {
        error = "invalid or unreadable glTF (cgltf error " + std::to_string(static_cast<int>(r)) + ")";
        if (data) cgltf_free(data);
        return false;
    }

    Hasher fileHash;
    if (data->bin) fileHash.bytes(data->bin, data->bin_size);
    for (cgltf_size i = 0; i < data->buffers_count; ++i)
        if (data->buffers[i].data) fileHash.bytes(data->buffers[i].data, data->buffers[i].size);
    fileHash.bytes(data->json, data->json_size);
    const ImportOptions importing = importOptions(path);
    if (!importing.isDefault()) { // what is drawn from the file differs: the hash says so
        fileHash.add(importing.scale);
        fileHash.add(importing.textureSize);
        fileHash.add(static_cast<u32>(importing.lods));
    }

    if (data->meshes_count == 0) {
        const bool clips = importClips(path, *data, importing, model);
        cgltf_free(data);
        model.fileHash = fileHash.value;
        if (!clips) error = "no triangle meshes";
        return clips;
    }

    MeshData mesh;
    bool hadNormals = true;
    Materials materials;
    VrmSource vrm;
    readVrm(*data, vrm);
    materials.data = data;
    materials.vrm = &vrm;
    // Every skin of the file, as one skeleton
    SkinState skinState;
    model = {};
    model.fileHash = fileHash.value;
    Morphs morphs;
    morphs.addExpressions(*data, vrm);
    for (const std::string& p : vrm.problems) MEALKIT_WARN("Model %s: %s", path.c_str(), p.c_str());
    if (!morphs.collect(*data)) MEALKIT_WARN("Model %s: more than %u morph targets, the rest is ignored", path.c_str(), kMaxMorphTargets);
    if (data->skins_count) {
        std::string why;
        if (readSkins(path, *data, vrm.constraints, skinState, model.skeleton, why)) {
            model.bones = static_cast<u32>(model.skeleton.joints.size());
            findTips(*data, skinState.nodes, model.skeleton);
            findHuman(path, vrm.bones, *data, importing, skinState.nodes, model.skeleton);
            addConstraints(*data, skinState, vrm.constraints, model.skeleton);
            if (const u32 left = linkConstraints(model.skeleton)) MEALKIT_WARN("Model %s: %u joint constraint(s) can't work (left out)", path.c_str(), left);
            for (cgltf_size a = 0; a < data->animations_count; ++a)
                model.clips.push_back(bakeClip(data->animations[a], skinState, model.skeleton, morphs.list, a));
        } else if (!why.empty()) {
            MEALKIT_WARN("Model %s: skin ignored: %s (drawn in the bind pose)", path.c_str(), why.c_str());
            for (cgltf_size s = 0; s < data->skins_count; ++s) model.bones = std::max(model.bones, static_cast<u32>(data->skins[s].joints_count));
        }
    }
    if (!model.skeleton.valid() && !morphs.list.empty()) // no skeleton: the clips that move shape keys
        for (cgltf_size a = 0; a < data->animations_count; ++a) {
            AnimationClip clip = bakeClip(data->animations[a], {}, {}, morphs.list, a);
            if (!clip.morphs.empty()) model.clips.push_back(std::move(clip));
        }
    const SkinState* skin = model.skeleton.valid() ? &skinState : nullptr;
    for (const auto& [bone, node] : vrm.bones) {
        const auto at = std::find(skinState.nodes.begin(), skinState.nodes.end(), &data->nodes[node]);
        if (skin && at != skinState.nodes.end()) vrm.data.bones.push_back({bone, static_cast<i32>(at - skinState.nodes.begin())});
    }
    if (skin && importing.fileSprings) { // nodes to joints. A collider goes with the nearest joint above; what moves no joint is left out
        model.springs = std::move(vrm.springs);
        const auto jointAt = [&](u32 node) { return std::find(skinState.nodes.begin(), skinState.nodes.end(), &data->nodes[node]) - skinState.nodes.begin(); };
        std::erase_if(model.springs.joints, [&](SpringJoint& j) { return static_cast<size_t>(j.joint = static_cast<u32>(jointAt(j.joint))) >= skinState.nodes.size(); });
        for (SpringCollider& c : model.springs.colliders)
            if (c.joint < data->nodes_count) c.joint = static_cast<u32>(skinState.jointOf(&data->nodes[c.joint]));
        for (SpringChain& c : model.springs.chains)
            if (c.center >= 0) c.center = skinState.jointOf(&data->nodes[c.center]);
    }
    std::vector<const cgltf_node*> pieceNodes;
    const cgltf_scene* sceneNode = data->scene ? data->scene : (data->scenes_count ? &data->scenes[0] : nullptr);
    if (sceneNode) {
        for (cgltf_size i = 0; i < sceneNode->nodes_count; ++i) visitNode(sceneNode->nodes[i], mesh, hadNormals, materials, skin, morphs, &pieceNodes);
    } else {
        for (cgltf_size i = 0; i < data->nodes_count; ++i)
            if (!data->nodes[i].parent) visitNode(&data->nodes[i], mesh, hadNormals, materials, skin, morphs, &pieceNodes);
    }
    readPieces(path, pieceNodes, mesh, hadNormals, materials, skin != nullptr, model.pieces);

    // Materials and their textures (compressed here, uploaded by ModelCache). Vertex material stays the index into model.materials
    model.notes.resize(materials.list.size());
    for (size_t i = 0; i < materials.list.size(); ++i) {
        const cgltf_material* m = materials.list[i];
        model.notes[i].name = m && m->name ? m->name : "";
        model.notes[i].meshes = materials.meshes[i];
        if (m) warnUnsupported(path, *m, model.notes[i].ignored);
    }
    {
        std::vector<std::pair<const cgltf_image*, TextureUsage>> keys;
        std::vector<u32> loaded;
        const auto texture = [&](const cgltf_texture_view& view, TextureUsage usage) {
            const cgltf_image* image = view.texture ? view.texture->image : nullptr;
            if (!image || !compress) return kNoTexture;
            for (size_t i = 0; i < keys.size(); ++i)
                if (keys[i].first == image && keys[i].second == usage) return loaded[i];
            std::string storage, why;
            const u8* bytes = nullptr;
            size_t size = 0;
            u32 index = kNoTexture;
            CompressedTexture t;
            if (!imageBytes(*image, path, storage, &bytes, &size)) why = "image data not found (data URIs are not read)";
            else if (compress(bytes, size, usage, t, why)) {
                u32 limit = importing.textureSize;
                if (image->uri && std::strncmp(image->uri, "data:", 5) != 0) { // a file of its own can have its own settings
                    std::string uri = image->uri;
                    cgltf_decode_uri(uri.data());
                    uri.resize(std::strlen(uri.c_str()));
                    const size_t slash = path.find_last_of("/\\");
                    const u32 own = importOptions((slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + uri).textureSize;
                    if (own && (!limit || own < limit)) limit = own;
                }
                limitTextureSize(t, limit);
                index = static_cast<u32>(model.textures.size());
                model.textures.push_back(std::move(t));
            }
            if (index == kNoTexture) MEALKIT_WARN("Model %s: texture %s: %s", path.c_str(), image->name ? image->name : "?", why.c_str());
            keys.emplace_back(image, usage);
            loaded.push_back(index);
            return index;
        };
        for (size_t materialIndex = 0; materialIndex < materials.list.size(); ++materialIndex) {
            const cgltf_material* m = materials.list[materialIndex];
            MaterialData md;
            if (m) {
                std::vector<std::string>& ignored = model.notes[materialIndex].ignored;
                const TexturePlace place(leadingTexture(m));
                const auto placed = [&](const cgltf_texture_view& view, TextureUsage usage, const char* what) {
                    if (!view.texture || TexturePlace(&view).same(place)) return texture(view, usage);
                    ignored.push_back(std::string("the ") + what + " texture has a place or texture coordinates of its own, other than the material's first one (left out)");
                    MEALKIT_WARN("Model %s, material '%s': %s", path.c_str(), m->name ? m->name : "?", ignored.back().c_str());
                    return kNoTexture;
                };
                const cgltf_pbr_metallic_roughness& pbr = m->pbr_metallic_roughness;
                if (m->has_pbr_metallic_roughness) {
                    std::memcpy(md.baseColor, pbr.base_color_factor, sizeof(md.baseColor));
                    md.metallic = pbr.metallic_factor;
                    md.roughness = pbr.roughness_factor;
                    md.baseColorTexture = placed(pbr.base_color_texture, TextureUsage::Color, "base color");
                    md.metallicRoughnessTexture = placed(pbr.metallic_roughness_texture, TextureUsage::Linear, "metallic-roughness");
                }
                std::memcpy(md.emissive, m->emissive_factor, sizeof(md.emissive));
                if (m->has_emissive_strength)
                    for (f32& e : md.emissive) e *= m->emissive_strength.emissive_strength;
                md.emissiveTexture = placed(m->emissive_texture, TextureUsage::Color, "emissive");
                md.normalTexture = placed(m->normal_texture, TextureUsage::Normal, "normal");
                md.normalScale = m->normal_texture.scale;
                md.occlusionTexture = placed(m->occlusion_texture, TextureUsage::Linear, "occlusion");
                if (m->occlusion_texture.texture) md.occlusionStrength = m->occlusion_texture.scale;
                if (m->has_clearcoat) {
                    md.clearcoat = m->clearcoat.clearcoat_factor;
                    md.clearcoatRoughness = m->clearcoat.clearcoat_roughness_factor;
                }
                if (m->alpha_mode == cgltf_alpha_mode_mask) md.alphaCutoff = std::max(m->alpha_cutoff, 1e-3f);
                if (m->alpha_mode == cgltf_alpha_mode_blend) md.features |= kMaterialBlend;
                if (m->double_sided) md.features |= kMaterialDoubleSided;
                if (const VrmSource::Material* toon = materials.mtoon(m)) {
                    const auto picture = [&](i32 index, TextureUsage usage) {
                        cgltf_texture_view view{};
                        if (index >= 0) view.texture = &data->textures[index];
                        return texture(view, usage);
                    };
                    model.notes[materialIndex].mtoon = toon->mtoon;
                    applyMtoon(toon->mtoon, md);
                    md.shadeMultiplyTexture = model.notes[materialIndex].mtoon.shadeTexture = picture(toon->shade, TextureUsage::Color);
                    md.shadingShiftTexture = picture(toon->shift, TextureUsage::Linear);
                    md.shadingShiftTextureScale = toon->shiftScale;
                    md.matcapTexture = picture(toon->matcap, TextureUsage::Color);
                    md.rimMultiplyTexture = picture(toon->rim, TextureUsage::Color);
                    if (md.features & kMaterialOutline) md.outlineWidthMultiplyTexture = picture(toon->outlineWidth, TextureUsage::Linear);
                    ignored.insert(ignored.end(), toon->ignored.begin(), toon->ignored.end());
                } else if (m->unlit) {
                    md.features |= kMaterialUnlit;
                }
                std::vector<std::string> problems; // style preset material features (Blender custom properties → extras)
                applyMaterialExtras(m->extras.data, md, problems, &model.notes[materialIndex].surface,
                                    &model.notes[materialIndex].surfaceValues);
                for (const std::string& p : problems) {
                    MEALKIT_WARN("Model %s, material '%s': %s", path.c_str(), m->name ? m->name : "?", p.c_str());
                    model.notes[materialIndex].ignored.push_back(p);
                }
            }
            model.materials.push_back(md);
        }
    }
    cgltf_free(data);
    if (mesh.indices.empty()) {
        error = "no triangle meshes";
        return false;
    }
    if (!hadNormals) computeNormals(mesh);
    if (vrm.data.version == 2) turnAround(mesh, morphs.list, model.skeleton, model.clips, vrm.data, model.springs);
    vrm.data.lookAt.offset = vrm.data.lookAt.offset * importing.scale;
    model.vrm = std::move(vrm.data);

    if (importing.scale != 1.0f) scaleLengths(importing.scale, mesh, model.pieces, morphs.list, model.skeleton, model.clips, model.springs);
    if (model.skeleton.valid()) {
        std::vector<std::string> problems;
        addSprings(model.skeleton, importing, model.springs, problems);
        for (const std::string& p : problems) MEALKIT_WARN("Model %s: %s", path.c_str(), p.c_str());
        linkSprings(model.skeleton, model.springs);
    }

    // Physics hull points and bounds: extracted deterministically from the original vertices before optimization (not dependent on meshoptimizer output)
    model.boundsMin = {1e30f, 1e30f, 1e30f};
    model.boundsMax = {-1e30f, -1e30f, -1e30f};
    for (const Vertex& v : mesh.vertices) {
        model.boundsMin = {std::min(model.boundsMin.x, v.position.x), std::min(model.boundsMin.y, v.position.y),
                           std::min(model.boundsMin.z, v.position.z)};
        model.boundsMax = {std::max(model.boundsMax.x, v.position.x), std::max(model.boundsMax.y, v.position.y),
                           std::max(model.boundsMax.z, v.position.z)};
    }
    const size_t stride = std::max<size_t>(1, mesh.vertices.size() / kMaxHullPoints);
    for (size_t i = 0; i < mesh.vertices.size(); i += stride) model.hullPoints.push_back(mesh.vertices[i].position);

    const bool skeleton = !mesh.skin.empty();
    const bool cloth = std::any_of(model.materials.begin(), model.materials.end(), [](const MaterialData& m) { return (m.features & kMaterialCloth) != 0; });
    if (cloth || std::any_of(morphs.list.begin(), morphs.list.end(), [](const MorphTarget& t) { return !t.deltas.empty(); })) {
        if (!skeleton) mesh.skin.assign(mesh.vertices.size(), SkinWeights{}); // the vertex format with offsets
        model.movedVertices = optimizeMoved(mesh, model.materials, morphs.list);
        model.morphs = std::move(morphs.list);
        std::vector<ClothProblem> problems;
        model.cloth = buildCloth(mesh, model.materials, skeleton, problems);
        for (const ClothProblem& p : problems) {
            MEALKIT_WARN("Model %s, material '%s': %s", path.c_str(), model.notes[p.material].name.c_str(), p.text);
            model.notes[p.material].ignored.push_back(p.text);
        }
        for (Vertex& v : mesh.vertices) { // the painted freedom isn't opacity
            const u32 features = model.materials[v.material].features;
            if ((features & kMaterialCloth) && !(features & kMaterialWind)) v.color |= 0xFF000000u;
        }
        if (model.movedVertices > kDeformedVertexBudget)
            MEALKIT_WARN("Model %s: %u vertices move with shape keys and cloth (budget %u): use fewer, they are moved on the CPU every frame",
                         path.c_str(), model.movedVertices, kDeformedVertexBudget);
    } else {
        optimize(mesh);
    }
    const bool skinned = !mesh.skin.empty();
    std::vector<MeshData>& lods = model.lods;
    lods.push_back(std::move(mesh));
    MeshData lod;
    if (importing.lods && !skinned && makeLod(lods[0], 0.5f, 0.02f, lod)) { // skinned meshes get no LODs (only a few characters)
        lods.push_back(std::move(lod));
        MeshData lod2;
        if (makeLod(lods[1], 0.4f, 0.05f, lod2)) lods.push_back(std::move(lod2));
    }
    model.attachPoints = importing.attach;
    model.effects = importing.effects;
    model.instances = importing.materials;
    model.animations = importing.animations;
    model.scale = importing.scale;
    // The sidecar's collision choice, resolved against the bounds (no file: the convex hull)
    const std::string sidecar = path + kImportSuffix;
    std::string settings;
    if (fileExists(sidecar) && readTextFile(sidecar, settings)) {
        std::vector<std::string> problems;
        model.collision = readModelCollision(settings, sidecar, model.boundsMin, model.boundsMax, problems);
        for (const std::string& p : problems) MEALKIT_WARN("%s", p.c_str());
    }
    return true;
}

} // namespace mealkit::asset

#endif // MEALKIT_ASSET_IMPORT
