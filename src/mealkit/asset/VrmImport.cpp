// The VRM part of a glTF file, after the specification (https://github.com/vrm-c/vrm-specification). VRM 0.x values go to what 1.0 means
// by them as in UniVRM's own migration (Packages/VRM10/Runtime/Migration), which the specification leaves open
#include "VrmImport.h"

#if MEALKIT_ASSET_IMPORT

#include <cgltf.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <tuple>
#include <utility>

namespace mealkit::asset {
namespace {

struct Json {
    enum class Kind : u8 { Null, Number, Text, List, Object } kind = Kind::Null; // true and false are the numbers 1 and 0
    f64 number = 0.0;
    std::string text;
    std::vector<std::string> keys; // objects: one per item
    std::vector<Json> items;

    const Json& operator[](std::string_view key) const {
        static const Json none;
        for (size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == key) return items[i];
        return none;
    }
    bool isNumber() const { return kind == Kind::Number && std::isfinite(number); }
    f32 real(f32 otherwise) const { return isNumber() ? static_cast<f32>(std::clamp(number, -1e6, 1e6)) : otherwise; }
    i32 index() const { return isNumber() && number >= 0.0 && number < 1e9 ? static_cast<i32>(number) : -1; }
    bool on() const { return isNumber() && number != 0.0; }
};

struct JsonReader {
    const char* p;

    void blank() { while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p; }
    bool hex(u32& out) {
        out = 0;
        for (int i = 0; i < 4; ++i, ++p) {
            const char c = *p;
            const int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (v < 0) return false;
            out = out * 16 + static_cast<u32>(v);
        }
        return true;
    }
    bool string(std::string& out) {
        if (*p != '"') return false;
        for (++p; *p && *p != '"';) {
            if (*p != '\\') {
                out += *p++;
                continue;
            }
            const char c = *++p;
            if (!c) return false;
            ++p;
            if (c != 'u') {
                out += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
                continue;
            }
            u32 code = 0, low = 0;
            if (!hex(code)) return false;
            if (code >= 0xD800 && code < 0xDC00 && p[0] == '\\' && p[1] == 'u') {
                p += 2;
                if (!hex(low)) return false;
                code = 0x10000 + ((code - 0xD800) << 10) + ((low - 0xDC00) & 0x3FF);
            }
            if (code < 0x80) out += static_cast<char>(code);
            else if (code < 0x800) out += static_cast<char>(0xC0 | code >> 6), out += static_cast<char>(0x80 | (code & 63));
            else if (code < 0x10000) out += static_cast<char>(0xE0 | code >> 12), out += static_cast<char>(0x80 | (code >> 6 & 63)), out += static_cast<char>(0x80 | (code & 63));
            else out += static_cast<char>(0xF0 | code >> 18), out += static_cast<char>(0x80 | (code >> 12 & 63)), out += static_cast<char>(0x80 | (code >> 6 & 63)), out += static_cast<char>(0x80 | (code & 63));
        }
        if (*p != '"') return false;
        ++p;
        return true;
    }
    bool value(Json& out, int depth) {
        if (depth > 32) return false;
        blank();
        if (*p == '"') {
            out.kind = Json::Kind::Text;
            return string(out.text);
        }
        if (*p == '{' || *p == '[') {
            const bool object = *p == '{';
            const char close = object ? '}' : ']';
            out.kind = object ? Json::Kind::Object : Json::Kind::List;
            ++p;
            for (blank(); *p != close; blank()) {
                if (!out.items.empty()) {
                    if (*p != ',') return false;
                    ++p;
                    blank();
                }
                if (object) {
                    std::string key;
                    if (!string(key)) return false;
                    blank();
                    if (*p++ != ':') return false;
                    out.keys.push_back(std::move(key));
                }
                out.items.emplace_back();
                if (!value(out.items.back(), depth + 1)) return false;
            }
            ++p;
            return true;
        }
        for (const auto& [word, kind, number] : {std::tuple{"true", Json::Kind::Number, 1.0}, std::tuple{"false", Json::Kind::Number, 0.0}, std::tuple{"null", Json::Kind::Null, 0.0}})
            if (std::strncmp(p, word, std::strlen(word)) == 0) {
                p += std::strlen(word);
                out.kind = kind;
                out.number = number;
                return true;
            }
        char* end = nullptr;
        out.kind = Json::Kind::Number;
        out.number = std::strtod(p, &end);
        if (end == p) return false;
        p = end;
        return true;
    }
};

const char* extension(const cgltf_extension* list, cgltf_size count, const char* name) {
    for (cgltf_size i = 0; i < count; ++i)
        if (list[i].name && list[i].data && std::strcmp(list[i].name, name) == 0) return list[i].data;
    return nullptr;
}

bool parse(const char* text, Json& out) {
    JsonReader reader{text};
    return reader.value(out, 0) && out.kind == Json::Kind::Object;
}

void color(const Json& from, f32 (&to)[3], bool srgb = false) {
    for (size_t i = 0; i < 3 && i < from.items.size(); ++i) {
        const f32 c = std::max(from.items[i].real(to[i]), 0.0f);
        to[i] = !srgb ? c : c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
}

VrmKind kindOf(const std::string& name) {
    for (const char* n : {"blink", "blinkLeft", "blinkRight"}) if (name == n) return VrmKind::Blink;
    for (const char* n : {"lookUp", "lookDown", "lookLeft", "lookRight"}) if (name == n) return VrmKind::Look;
    for (const char* n : {"aa", "ih", "ou", "ee", "oh"}) if (name == n) return VrmKind::Mouth;
    return VrmKind::Face;
}

std::string lowered(std::string s) {
    for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
    return s;
}

void addExpression(VrmSource& out, VrmExpression e, std::vector<VrmSource::Bind> binds, bool paints) {
    if (paints) out.problems.push_back("expression '" + e.name + "' also changes materials (only its shape keys are used)");
    if (e.name.empty() || binds.empty()) return;
    for (const VrmExpression& other : out.data.expressions)
        if (other.name == e.name) return;
    e.kind = kindOf(e.name);
    out.data.expressions.push_back(std::move(e));
    out.binds.push_back(std::move(binds));
}

void addBone(VrmSource& out, const cgltf_data& data, std::string name, i32 node) {
    if (node < 0 || static_cast<cgltf_size>(node) >= data.nodes_count) return;
    for (const auto& [bone, at] : out.bones)
        if (bone == name) return;
    out.bones.emplace_back(std::move(name), static_cast<u32>(node));
}

// Pictures of MToon that nothing draws
void unused(VrmSource::Material& m, const Json& textures, std::initializer_list<std::pair<const char*, const char*>> names) {
    for (const auto& [key, what] : names)
        if (const Json& t = textures[key]; t.index() >= 0 || t["index"].index() >= 0) m.ignored.push_back(std::string("the MToon ") + what + " picture is not supported (ignored)");
}

void readMtoon(const Json& j, VrmSource::Material& out) {
    MtoonData& m = out.mtoon;
    m.used = 1;
    color(j["shadeColorFactor"], m.shadeColor);
    out.shade = j["shadeMultiplyTexture"]["index"].index();
    out.shift = j["shadingShiftTexture"]["index"].index();
    out.shiftScale = j["shadingShiftTexture"]["scale"].real(1.0f);
    out.outlineWidth = j["outlineWidthMultiplyTexture"]["index"].index();
    m.shadingShift = j["shadingShiftFactor"].real(m.shadingShift);
    m.shadingToony = j["shadingToonyFactor"].real(m.shadingToony);
    m.giEqualization = j["giEqualizationFactor"].real(m.giEqualization);
    color(j["matcapFactor"], m.matcapColor);
    color(j["parametricRimColorFactor"], m.rimColor);
    m.rimPower = j["parametricRimFresnelPowerFactor"].real(m.rimPower);
    m.rimLift = j["parametricRimLiftFactor"].real(m.rimLift);
    m.rimLightingMix = j["rimLightingMixFactor"].real(m.rimLightingMix);
    const std::string& mode = j["outlineWidthMode"].text;
    m.outline = mode == "worldCoordinates" ? MtoonOutline::World : mode == "screenCoordinates" ? MtoonOutline::Screen : MtoonOutline::None;
    m.outlineWidth = m.outline == MtoonOutline::None ? 0.0f : j["outlineWidthFactor"].real(0.0f);
    color(j["outlineColorFactor"], m.outlineColor);
    m.outlineLightingMix = j["outlineLightingMixFactor"].real(m.outlineLightingMix);
    m.transparentWithZWrite = j["transparentWithZWrite"].on() ? 1u : 0u;
    m.renderQueueOffset = static_cast<i32>(j["renderQueueOffsetNumber"].real(0.0f));
    m.uvScroll[0] = j["uvAnimationScrollXSpeedFactor"].real(0.0f);
    m.uvScroll[1] = j["uvAnimationScrollYSpeedFactor"].real(0.0f);
    m.uvRotation = j["uvAnimationRotationSpeedFactor"].real(0.0f);
    out.matcap = j["matcapTexture"]["index"].index();
    out.rim = j["rimMultiplyTexture"]["index"].index();
    unused(out, j, {{"uvAnimationMaskTexture", "uv animation mask"}});
}

// A shader of 0.x by its name, with Unity's property names
void readMaterial0(const Json& j, cgltf_material& gltf, VrmSource::Material& out) {
    const std::string& shader = j["shader"].text;
    const Json &number = j["floatProperties"], &vector = j["vectorProperties"], &picture = j["textureProperties"];
    const bool mtoon = shader == "VRM/MToon";
    if (shader.rfind("VRM/Unlit", 0) == 0 || shader.rfind("Unlit/", 0) == 0) gltf.unlit = 1;
    else if (!mtoon) return; // VRM_USE_GLTFSHADER: all of it is in the glTF material
    // One place for all pictures (Unity counts v from the bottom). Newer files have it in the glTF material too
    if (const Json& st = vector["_MainTex"]; st.items.size() == 4) {
        const f32 x = st.items[0].real(0.0f), y = st.items[1].real(0.0f), sx = st.items[2].real(1.0f), sy = st.items[3].real(1.0f);
        for (cgltf_texture_view* v : {&gltf.pbr_metallic_roughness.base_color_texture, &gltf.normal_texture, &gltf.emissive_texture})
            if (v->texture && !v->has_transform) {
                v->has_transform = 1;
                v->transform = {};
                v->transform.offset[0] = x, v->transform.offset[1] = 1.0f - y - sy;
                v->transform.scale[0] = sx, v->transform.scale[1] = sy;
            }
    }
    if (!mtoon) return;
    MtoonData& m = out.mtoon;
    m.used = 1;
    color(vector["_ShadeColor"], m.shadeColor, true);
    out.shade = picture["_ShadeTexture"].index();
    if (out.shade < 0) out.shade = picture["_MainTex"].index();
    out.outlineWidth = picture["_OutlineWidthTexture"].index(); // 0.x reads its red channel, 1.0 green: these pictures are gray
    // 0.x: lit from `shift` up to a place between 1 and `shift`. 1.0: the middle of that and how narrow it is
    const f32 shift = number["_ShadeShift"].real(0.0f), toony = number["_ShadeToony"].real(0.9f), lit = 1.0f + (shift - 1.0f) * toony;
    m.shadingShift = std::clamp(-(lit + shift) * 0.5f, -1.0f, 1.0f);
    m.shadingToony = std::clamp((2.0f - (lit - shift)) * 0.5f, 0.0f, 1.0f);
    m.giEqualization = std::clamp(1.0f - number["_IndirectLightIntensity"].real(0.1f), 0.0f, 1.0f);
    m.receiveShadow = std::clamp(number["_ReceiveShadowRate"].real(1.0f), 0.0f, 1.0f);
    out.matcap = picture["_SphereAdd"].index();
    out.rim = picture["_RimTexture"].index(); // 1.0 also multiplies the matcap with it
    for (f32& c : m.matcapColor) c = out.matcap >= 0 ? 1.0f : 0.0f;
    color(vector["_RimColor"], m.rimColor, true);
    m.rimPower = number["_RimFresnelPower"].real(1.0f);
    m.rimLift = number["_RimLift"].real(0.0f);
    m.rimLightingMix = number["_RimLightingMix"].real(0.0f);
    const i32 mode = number["_OutlineWidthMode"].index();
    m.outline = mode == 1 ? MtoonOutline::World : mode == 2 ? MtoonOutline::Screen : MtoonOutline::None;
    m.outlineWidth = m.outline == MtoonOutline::None ? 0.0f : number["_OutlineWidth"].real(0.0f) * (mode == 1 ? 0.01f : 0.005f); // centimeters, or percent of half the screen's height
    color(vector["_OutlineColor"], m.outlineColor, true);
    m.outlineLightingMix = number["_OutlineColorMode"].index() == 1 ? number["_OutlineLightingMix"].real(1.0f) : 0.0f;
    m.transparentWithZWrite = number["_BlendMode"].index() == 3 ? 1u : 0u;
    m.uvScroll[0] = number["_UvAnimScrollX"].real(0.0f);
    m.uvScroll[1] = -number["_UvAnimScrollY"].real(0.0f);
    m.uvRotation = number["_UvAnimRotation"].real(0.0f) * 6.2831853f;
    unused(out, picture, {{"_ReceiveShadowTexture", "shadow receiving"}, {"_ShadingGradeTexture", "shading grade"}, {"_UvAnimMaskTexture", "uv animation mask"}});
}

Vec3 vec3(const Json& list, Vec3 otherwise = {}) {
    return list.items.size() == 3 ? Vec3{list.items[0].real(0.0f), list.items[1].real(0.0f), list.items[2].real(0.0f)} : otherwise;
}

// A node in the rest pose: places in model space (z flipped like the vertices)
struct NodePlace {
    f32 m[16];
    explicit NodePlace(const cgltf_node& node) { cgltf_node_transform_world(&node, m); }
    Vec3 point(Vec3 p) const {
        return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13], -(m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14])};
    }
    f32 scale() const {
        f32 most = 0.0f;
        for (int c = 0; c < 3; ++c) most = std::max(most, m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
        return std::sqrt(most);
    }
};

const cgltf_node* nodeAt(const cgltf_data& data, i32 index) { return index >= 0 && static_cast<cgltf_size>(index) < data.nodes_count ? &data.nodes[index] : nullptr; }

void addCollider(SpringBones& out, const cgltf_data& data, i32 node, Vec3 a, Vec3 b, f32 radius) { // a place in the list even when it is no use
    const cgltf_node* n = nodeAt(data, node);
    if (!n) {
        out.colliders.push_back({~0u, {}, {}, 0.0f});
        return;
    }
    const NodePlace place(*n);
    out.colliders.push_back({static_cast<u32>(node), place.point(a), place.point(b), radius * place.scale()});
}

// secondaryAnimation: whole branches swing, each joint towards its first child and the last one 7 cm on (the specification's "For vrm0")
void readSprings0(const Json& j, const cgltf_data& data, SpringBones& out) {
    std::vector<std::vector<u32>> groups;
    for (const Json& g : j["colliderGroups"].items) {
        std::vector<u32>& group = groups.emplace_back();
        for (const Json& c : g["colliders"].items) {
            const Json& o = c["offset"]; // Unity's axes: z is the other way
            const Vec3 at{o["x"].real(0.0f), o["y"].real(0.0f), -o["z"].real(0.0f)};
            group.push_back(static_cast<u32>(out.colliders.size()));
            addCollider(out, data, g["node"].index(), at, at, c["radius"].real(0.0f));
        }
    }
    std::vector<u8> taken(data.nodes_count, 0);
    for (const Json& g : j["boneGroups"].items) {
        SpringChain chain;
        chain.center = nodeAt(data, g["center"].index()) ? g["center"].index() : -1;
        for (const Json& c : g["colliderGroups"].items)
            if (const i32 i = c.index(); i >= 0 && static_cast<size_t>(i) < groups.size()) chain.colliders.insert(chain.colliders.end(), groups[static_cast<size_t>(i)].begin(), groups[static_cast<size_t>(i)].end());
        SpringJoint s;
        s.stiffness = g["stiffiness"].real(1.0f); // the format's own spelling
        s.drag = g["dragForce"].real(0.4f);
        s.radius = g["hitRadius"].real(0.02f);
        const Json& down = g["gravityDir"]; // Unity's world axes are this engine's
        s.gravity = Vec3{down["x"].real(0.0f), down["y"].real(-1.0f), down["z"].real(0.0f)} * g["gravityPower"].real(0.0f);
        s.chain = static_cast<u32>(out.chains.size());
        out.chains.push_back(std::move(chain));
        std::vector<const cgltf_node*> open;
        for (const Json& b : g["bones"].items)
            if (const cgltf_node* n = nodeAt(data, b.index())) open.push_back(n);
        while (!open.empty()) {
            const cgltf_node* n = open.back();
            open.pop_back();
            if (std::exchange(taken[static_cast<size_t>(n - data.nodes)], u8{1})) continue;
            open.insert(open.end(), n->children, n->children + n->children_count);
            s.joint = static_cast<u32>(n - data.nodes);
            s.head = s.tail = NodePlace(*n).point({});
            if (n->children_count) s.tail = NodePlace(*n->children[0]).point({});
            else if (n->parent)
                if (const Vec3 on = s.head - NodePlace(*n->parent).point({}); length(on) > 1e-6f) s.tail = s.head + normalize(on) * 0.07f;
            out.joints.push_back(s);
        }
    }
}

// VRMC_springBone. VRMC_springBone_extended_collider and VRMC_springBone_limit are not read: the plain shapes beside them are
void readSprings1(const Json& j, const cgltf_data& data, VrmSource& source) {
    SpringBones& out = source.springs;
    for (const Json& c : j["colliders"].items) {
        const Json &capsule = c["shape"]["capsule"], &shape = capsule.kind == Json::Kind::Object ? capsule : c["shape"]["sphere"];
        const Vec3 a = vec3(shape["offset"]);
        addCollider(out, data, c["node"].index(), a, &shape == &capsule ? vec3(shape["tail"]) : a, shape["radius"].real(0.0f));
    }
    const Json& groups = j["colliderGroups"];
    u32 wrong = 0;
    for (const Json& s : j["springs"].items) {
        SpringChain chain;
        chain.center = nodeAt(data, s["center"].index()) ? s["center"].index() : -1;
        for (const Json& g : s["colliderGroups"].items)
            if (const i32 i = g.index(); i >= 0 && static_cast<size_t>(i) < groups.items.size())
                for (const Json& c : groups.items[static_cast<size_t>(i)]["colliders"].items)
                    if (c.index() >= 0) chain.colliders.push_back(static_cast<u32>(c.index()));
        const Json& joints = s["joints"];
        for (size_t i = 0; i + 1 < joints.items.size(); ++i) { // the last one is only where the one before it points
            const Json& from = joints.items[i];
            const cgltf_node *head = nodeAt(data, from["node"].index()), *tail = nodeAt(data, joints.items[i + 1]["node"].index());
            const cgltf_node* up = tail ? tail->parent : nullptr;
            while (up && up != head) up = up->parent;
            if (!head || !up) {
                ++wrong;
                continue;
            }
            SpringJoint k;
            k.joint = static_cast<u32>(head - data.nodes);
            k.head = NodePlace(*head).point({});
            k.tail = NodePlace(*tail).point({});
            k.stiffness = from["stiffness"].real(1.0f);
            k.drag = from["dragForce"].real(0.5f);
            k.radius = from["hitRadius"].real(0.0f);
            const Vec3 down = vec3(from["gravityDir"], {0.0f, -1.0f, 0.0f});
            k.gravity = Vec3{down.x, down.y, -down.z} * from["gravityPower"].real(0.0f);
            k.chain = static_cast<u32>(out.chains.size());
            out.joints.push_back(k);
        }
        out.chains.push_back(std::move(chain));
    }
    if (wrong) source.problems.push_back(std::to_string(wrong) + " spring bone joint(s) are not above the next one (left out)");
}

// The human bones of a file's VRM part. 1.0 counts the thumb from the wrist: those of 0.x are renamed
void readBones0(const Json& vrm, const cgltf_data& data, VrmSource& out) {
    for (const Json& b : vrm["humanoid"]["humanBones"].items) {
        std::string name = b["bone"].text; // 1.0 counts the thumb from the wrist
        for (const char* side : {"left", "right"}) {
            if (name == std::string(side) + "ThumbProximal") name = std::string(side) + "ThumbMetacarpal";
            else if (name == std::string(side) + "ThumbIntermediate") name = std::string(side) + "ThumbProximal";
        }
        if (!name.empty()) addBone(out, data, name, b["node"].index());
    }
}

void readBones1(const Json& vrm, const cgltf_data& data, VrmSource& out) {
    const Json& bones = vrm["humanoid"]["humanBones"];
    for (size_t i = 0; i < bones.keys.size(); ++i) addBone(out, data, bones.keys[i], bones.items[i]["node"].index());
}

void readVrm0(const Json& vrm, cgltf_data& data, VrmSource& out) {
    out.data.version = 1;
    readBones0(vrm, data, out);
    static constexpr const char* kPresets[][2] = {
        {"neutral", "neutral"}, {"a", "aa"}, {"i", "ih"}, {"u", "ou"}, {"e", "ee"}, {"o", "oh"}, {"blink", "blink"}, {"blink_l", "blinkLeft"}, {"blink_r", "blinkRight"},
        {"joy", "happy"}, {"angry", "angry"}, {"sorrow", "sad"}, {"fun", "relaxed"}, {"surprised", "surprised"},
        {"lookup", "lookUp"}, {"lookdown", "lookDown"}, {"lookleft", "lookLeft"}, {"lookright", "lookRight"}};
    for (const Json& g : vrm["blendShapeMaster"]["blendShapeGroups"].items) {
        VrmExpression e;
        e.name = g["name"].text;
        std::string preset = lowered(g["presetName"].text);
        if (preset.empty() || preset == "unknown") preset = lowered(e.name); // some files only name it
        for (const auto& [from, to] : kPresets)
            if (preset == from) e.name = to;
        e.binary = g["isBinary"].on();
        std::vector<VrmSource::Bind> binds;
        for (const Json& b : g["binds"].items)
            if (b["mesh"].index() >= 0 && b["index"].index() >= 0)
                binds.push_back({b["mesh"].index(), -1, static_cast<u32>(b["index"].index()), std::clamp(b["weight"].real(100.0f) * 0.01f, 0.0f, 1.0f)});
        addExpression(out, std::move(e), std::move(binds), !g["materialValues"].items.empty());
    }
    if (const Json& f = vrm["firstPerson"]; f.kind == Json::Kind::Object) {
        VrmLookAt& l = out.data.lookAt;
        l.present = true;
        l.expressions = lowered(f["lookAtTypeName"].text) == "blendshape";
        const Json& o = f["firstPersonBoneOffset"]; // Unity's axes: z is the other way
        l.offset = {o["x"].real(0.0f), o["y"].real(0.0f), -o["z"].real(0.0f)};
        for (const auto& [key, to] : {std::pair{"lookAtHorizontalInner", &l.inner}, std::pair{"lookAtHorizontalOuter", &l.outer}, std::pair{"lookAtVerticalDown", &l.down}, std::pair{"lookAtVerticalUp", &l.up}})
            *to = {f[key]["xRange"].real(90.0f), f[key]["yRange"].real(l.expressions ? 1.0f : 10.0f)};
    }
    readSprings0(vrm["secondaryAnimation"], data, out.springs);
    const Json& materials = vrm["materialProperties"]; // in the order of the glTF materials
    for (size_t i = 0; i < materials.items.size() && i < data.materials_count; ++i) readMaterial0(materials.items[i], data.materials[i], out.materials[i]);
}

void readVrm1(const Json& vrm, const cgltf_data& data, VrmSource& out) {
    out.data.version = 2;
    readBones1(vrm, data, out);
    const auto rule = [](const Json& j) { return j.text == "block" ? VrmOverride::Block : j.text == "blend" ? VrmOverride::Blend : VrmOverride::None; };
    for (const char* group : {"preset", "custom"}) {
        const Json& list = vrm["expressions"][group];
        for (size_t i = 0; i < list.keys.size(); ++i) {
            const Json& from = list.items[i];
            VrmExpression e;
            e.name = list.keys[i];
            e.binary = from["isBinary"].on();
            e.blink = rule(from["overrideBlink"]);
            e.look = rule(from["overrideLookAt"]);
            e.mouth = rule(from["overrideMouth"]);
            std::vector<VrmSource::Bind> binds;
            for (const Json& b : from["morphTargetBinds"].items)
                if (b["node"].index() >= 0 && b["index"].index() >= 0) binds.push_back({-1, b["node"].index(), static_cast<u32>(b["index"].index()), std::clamp(b["weight"].real(1.0f), 0.0f, 1.0f)});
            addExpression(out, std::move(e), std::move(binds), !from["materialColorBinds"].items.empty() || !from["textureTransformBinds"].items.empty());
        }
    }
    if (const Json& f = vrm["lookAt"]; f.kind == Json::Kind::Object) {
        VrmLookAt& l = out.data.lookAt;
        l.present = true;
        l.expressions = f["type"].text == "expression";
        if (const Json& o = f["offsetFromHeadBone"]; o.items.size() == 3) l.offset = {o.items[0].real(0.0f), o.items[1].real(0.0f), o.items[2].real(0.0f)};
        for (const auto& [key, to] : {std::pair{"rangeMapHorizontalInner", &l.inner}, std::pair{"rangeMapHorizontalOuter", &l.outer}, std::pair{"rangeMapVerticalDown", &l.down}, std::pair{"rangeMapVerticalUp", &l.up}})
            *to = {f[key]["inputMaxValue"].real(90.0f), f[key]["outputScale"].real(l.expressions ? 1.0f : 10.0f)};
    }
}

// VRMC_node_constraint: on the node that follows, also in a model that is no avatar
void readConstraint(const Json& j, u32 node, VrmSource& out) {
    const Json& list = j["constraint"];
    for (const auto& [key, kind] : {std::pair{"rotation", ConstraintKind::Rotation}, std::pair{"roll", ConstraintKind::Roll}, std::pair{"aim", ConstraintKind::Aim}}) {
        const Json& from = list[key];
        if (from.kind != Json::Kind::Object) continue;
        JointConstraint c;
        c.joint = node;
        c.source = static_cast<u32>(from["source"].index()); // none: out of range, left out with the others
        c.kind = kind;
        c.weight = std::clamp(from["weight"].real(1.0f), 0.0f, 1.0f);
        const std::string& axis = from[kind == ConstraintKind::Aim ? "aimAxis" : "rollAxis"].text; // "PositiveX", "NegativeZ", "Y"
        const f32 way = axis.rfind("Negative", 0) == 0 ? -1.0f : 1.0f;
        const char last = axis.empty() ? 'X' : axis.back();
        c.axis = {last == 'X' ? way : 0.0f, last == 'Y' ? way : 0.0f, last == 'Z' ? way : 0.0f};
        out.constraints.push_back(c);
        return;
    }
    out.problems.push_back("a node constraint is of an unknown kind (left out)");
}

} // namespace

std::vector<std::pair<std::string, u32>> humanBones(const cgltf_data& data) {
    VrmSource out;
    for (const char* key : {"VRMC_vrm", "VRMC_vrm_animation", "VRM"}) {
        const char* text = extension(data.data_extensions, data.data_extensions_count, key);
        if (Json vrm; text && parse(text, vrm)) {
            if (std::string_view(key) == "VRM") readBones0(vrm, data, out);
            else readBones1(vrm, data, out);
            break;
        }
    }
    return std::move(out.bones);
}

void readVrm(cgltf_data& data, VrmSource& out) {
    out = {};
    out.materials.resize(data.materials_count);
    for (cgltf_size i = 0; i < data.materials_count; ++i) {
        const char* text = extension(data.materials[i].extensions, data.materials[i].extensions_count, "VRMC_materials_mtoon");
        if (Json mtoon; text && parse(text, mtoon)) readMtoon(mtoon, out.materials[i]);
    }
    Json vrm;
    const char* one = extension(data.data_extensions, data.data_extensions_count, "VRMC_vrm");
    const char* zero = extension(data.data_extensions, data.data_extensions_count, "VRM");
    if (!one && !zero) {} // MToon in a plain model
    else if (!parse(one ? one : zero, vrm)) out.problems.push_back("its VRM part is damaged (read as a plain model)");
    else if (one) readVrm1(vrm, data, out);
    else readVrm0(vrm, data, out);
    Json springs;
    if (const char* text = extension(data.data_extensions, data.data_extensions_count, "VRMC_springBone")) { // also in a model that is no avatar
        if (!parse(text, springs)) out.problems.push_back("its spring bones are damaged (left out)");
        else readSprings1(springs, data, out);
    }
    for (cgltf_size i = 0; i < data.nodes_count; ++i)
        if (const char* text = extension(data.nodes[i].extensions, data.nodes[i].extensions_count, "VRMC_node_constraint")) {
            if (Json j; parse(text, j)) readConstraint(j, static_cast<u32>(i), out);
            else out.problems.push_back("a node constraint is damaged (left out)");
        }
    for (VrmSource::Material& m : out.materials)
        for (i32* t : {&m.shade, &m.shift, &m.outlineWidth, &m.matcap, &m.rim})
            if (*t >= 0 && static_cast<cgltf_size>(*t) >= data.textures_count) *t = -1;
    for (cgltf_size i = 0; i < data.materials_count; ++i) {
        cgltf_material& m = data.materials[i];
        if (out.materials[i].mtoon.used) m.unlit = 0; // what the file names for programs without MToon
        if (!m.unlit && !out.materials[i].mtoon.used) continue;
        m.pbr_metallic_roughness.metallic_factor = 0.0f; // neither has them, and files say anything there
        m.pbr_metallic_roughness.roughness_factor = 1.0f;
        m.pbr_metallic_roughness.metallic_roughness_texture = {};
        m.occlusion_texture = {};
        if (!m.unlit) continue;
        m.normal_texture = m.emissive_texture = {}; // the base color is all there is
        for (f32& c : m.emissive_factor) c = 0.0f;
        m.has_clearcoat = 0;
    }
}

void applyMtoon(const MtoonData& m, MaterialData& out) {
    out.features |= kMaterialToon;
    std::copy(std::begin(m.shadeColor), std::end(m.shadeColor), out.shadeColor);
    out.shadingShift = m.shadingShift;
    out.shadingToony = m.shadingToony;
    out.giEqualization = m.giEqualization;
    out.receiveShadow = m.receiveShadow;
    std::copy(std::begin(m.matcapColor), std::end(m.matcapColor), out.matcapColor);
    std::copy(std::begin(m.rimColor), std::end(m.rimColor), out.parametricRimColor);
    out.parametricRimFresnelPower = m.rimPower;
    out.parametricRimLift = m.rimLift;
    out.rimLightingMix = m.rimLightingMix;
    if (m.outline == MtoonOutline::None || m.outlineWidth <= 0.0f) return;
    out.features |= kMaterialOutline;
    out.outlineWidthMode = m.outline == MtoonOutline::Screen ? kOutlineScreen : kOutlineWorld;
    out.outlineWidth = m.outlineWidth;
    std::copy(std::begin(m.outlineColor), std::end(m.outlineColor), out.outlineColor);
    out.outlineLightingMix = m.outlineLightingMix;
    out.outlineSmoothNormals = 1;
}

} // namespace mealkit::asset

#endif // MEALKIT_ASSET_IMPORT
