#include "mealkit/asset/Cooked.h"
#include "mealkit/asset/Retarget.h"

#include <cstring>
#include <type_traits>

namespace mealkit::asset {
namespace {

constexpr u32 kModelMagic = 0x444D4B4Du;  // "MKMD"
constexpr u32 kCameraMagic = 0x434D4B4Du; // "MKMC"
// Bumped when a layout below or a written struct changes (sizes are checked too, so a struct change without a bump still fails safely)
constexpr u32 kModelVersion = 14; // 14: human bones; 13: joint constraints; 12: matcap, rim light, hair highlight and face shadow map; 11: spring bones; 10: VRM and toon materials; 9: every skin, up to 256 joints, animation files; 2: material notes, 3: surface shader name, 4: its parameter values, 5: texture paths, 6: morph targets and cloth, 7: pieces, 8: collision
constexpr u32 kCameraVersion = 1;

struct Writer {
    std::string out;
    template <class T>
    void pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        out.append(reinterpret_cast<const char*>(&v), sizeof(T));
    }
    template <class T>
    void array(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        pod(static_cast<u32>(v.size()));
        if (!v.empty()) out.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
    }
    void text(const std::string& s) {
        pod(static_cast<u32>(s.size()));
        out += s;
    }
};

struct Reader {
    std::string_view in;
    size_t at = 0;
    bool ok = true;
    template <class T>
    void pod(T& v) {
        if (!ok || at + sizeof(T) > in.size()) {
            ok = false;
            return;
        }
        std::memcpy(&v, in.data() + at, sizeof(T));
        at += sizeof(T);
    }
    template <class T>
    void array(std::vector<T>& v) {
        u32 n = 0;
        pod(n);
        if (!ok || at + static_cast<size_t>(n) * sizeof(T) > in.size()) {
            ok = false;
            return;
        }
        v.resize(n);
        if (n) std::memcpy(v.data(), in.data() + at, static_cast<size_t>(n) * sizeof(T));
        at += static_cast<size_t>(n) * sizeof(T);
    }
    void text(std::string& s) {
        u32 n = 0;
        pod(n);
        if (!ok || at + n > in.size()) {
            ok = false;
            return;
        }
        s.assign(in.data() + at, n);
        at += n;
    }
};

// Sizes of the structs written as is: a layout change reads as "cook again"
constexpr u32 kLayout = static_cast<u32>(sizeof(Vertex) | sizeof(MaterialData) << 8 | sizeof(JointPose) << 16) ^
                        static_cast<u32>(sizeof(Mat4) << 24);

bool header(Reader& r, u32 magic, u32 version, std::string& error) {
    u32 m = 0, v = 0, layout = 0;
    r.pod(m);
    r.pod(v);
    r.pod(layout);
    if (!r.ok || m != magic) return error = "not a cooked file", false;
    if (v != version || layout != kLayout) return error = "cooked by another engine version (cook the game again)", false;
    return true;
}

} // namespace

std::string writeCookedModel(const CookedModel& m) {
    Writer w;
    w.pod(kModelMagic);
    w.pod(kModelVersion);
    w.pod(kLayout);
    w.pod(m.fileHash);
    w.pod(m.boundsMin);
    w.pod(m.boundsMax);
    w.array(m.hullPoints);
    w.pod(m.bones);
    w.pod(static_cast<u32>(m.skeleton.joints.size()));
    for (const Skeleton::Joint& j : m.skeleton.joints) {
        w.text(j.name);
        w.pod(j.parent);
        w.pod(j.rest);
        w.pod(j.inverseBind);
        w.pod(j.tip);
    }
    w.array(m.skeleton.human);
    w.pod(m.skeleton.root);
    w.array(m.skeleton.constraints);
    w.pod(static_cast<u32>(m.clips.size()));
    for (const AnimationClip& c : m.clips) {
        w.text(c.name);
        w.pod(c.frames);
        w.pod(c.duration);
        w.array(c.poses);
        w.array(c.morphs);
        w.array(c.keyed);
    }
    w.pod(m.scale);
    w.pod(static_cast<u32>(m.animations.size()));
    for (const std::string& file : m.animations) w.text(file);
    w.array(m.materials);
    w.pod(static_cast<u32>(m.notes.size()));
    for (const MaterialNotes& note : m.notes) {
        w.text(note.name);
        w.text(note.surface);
        w.pod(static_cast<u32>(note.surfaceValues.size()));
        for (const SurfaceValue& v : note.surfaceValues) {
            w.text(v.name);
            w.pod(v.count);
            w.pod(v.value);
            w.text(v.path);
        }
        w.pod(note.mtoon);
        for (const std::vector<std::string>* list : {&note.meshes, &note.ignored}) {
            w.pod(static_cast<u32>(list->size()));
            for (const std::string& s : *list) w.text(s);
        }
    }
    w.pod(static_cast<u32>(m.textures.size()));
    for (const CompressedTexture& t : m.textures) {
        w.pod(t.width);
        w.pod(t.height);
        w.pod(t.mipLevels);
        w.pod(t.format);
        w.array(t.data);
    }
    w.pod(static_cast<u32>(m.lods.size()));
    for (const MeshData& mesh : m.lods) {
        w.array(mesh.vertices);
        w.array(mesh.indices);
        w.array(mesh.skin);
    }
    w.pod(m.movedVertices);
    w.pod(static_cast<u32>(m.morphs.size()));
    for (const MorphTarget& t : m.morphs) {
        w.text(t.name);
        w.pod(t.rest);
        w.array(t.deltas);
    }
    w.pod(static_cast<u32>(m.cloth.size()));
    for (const ClothPart& c : m.cloth) {
        w.pod(c.stiffness);
        w.pod(c.damping);
        w.pod(c.wind);
        w.array(c.particles);
        w.array(c.stretch);
        w.array(c.bend);
        w.array(c.triangles);
        w.array(c.vertices);
        w.array(c.body);
    }
    w.pod(static_cast<u32>(m.pieces.size()));
    for (const CookedPiece& p : m.pieces) {
        w.text(p.name);
        w.pod(p.center);
        w.pod(p.volume);
        w.array(p.hullPoints);
        w.array(p.mesh.vertices);
        w.array(p.mesh.indices);
    }
    w.pod(m.vrm.version);
    if (m.vrm.valid()) {
        w.pod(static_cast<u32>(m.vrm.bones.size()));
        for (const HumanBone& b : m.vrm.bones) {
            w.text(b.name);
            w.pod(b.joint);
        }
        w.pod(static_cast<u32>(m.vrm.expressions.size()));
        for (const VrmExpression& e : m.vrm.expressions) {
            w.text(e.name);
            w.pod(e.morph);
            for (const u8 v : {static_cast<u8>(e.kind), static_cast<u8>(e.binary), static_cast<u8>(e.blink), static_cast<u8>(e.look), static_cast<u8>(e.mouth)}) w.pod(v);
        }
        const VrmLookAt& l = m.vrm.lookAt;
        w.pod(static_cast<u8>(l.present));
        w.pod(static_cast<u8>(l.expressions));
        w.pod(l.offset);
        for (const VrmRange& range : {l.inner, l.outer, l.down, l.up}) w.pod(range);
    }
    w.array(m.springs.joints);
    w.pod(static_cast<u32>(m.springs.chains.size()));
    for (const SpringChain& c : m.springs.chains) {
        w.pod(c.center);
        w.array(c.colliders);
    }
    w.array(m.springs.colliders);
    w.array(m.springs.driver);
    w.pod(m.collision.kind);
    w.array(m.collision.primitives);
    const bool instances = !m.instances.empty();
    if (!m.attachPoints.empty() || instances) { // at the end and only when there are any: files without are as before
        w.pod(static_cast<u32>(m.attachPoints.size()));
        for (const AttachPoint& p : m.attachPoints) {
            w.text(p.name);
            w.text(p.joint);
            w.pod(p.position);
            w.pod(p.rotation);
        }
        if (!m.effects.empty() || instances) { // the same
            w.pod(static_cast<u32>(m.effects.size()));
            for (const ImportEffect& e : m.effects) {
                for (const std::string* s : {e.model.empty() ? &e.effect : &e.model, &e.point, &e.tip, &e.on, &e.off, &e.picture}) w.text(*s);
                w.pod(e.seconds);
                w.pod(e.color);
                w.pod(e.colorEnd);
                w.pod(static_cast<u8>(e.stay));
                w.pod(static_cast<u8>(e.model.empty() ? e.add : 2)); // 2: the first text is a held model
            }
        }
        if (instances) { // the same
            w.pod(static_cast<u32>(m.instances.size()));
            for (const ImportMaterial& i : m.instances) w.text(i.name), w.text(i.file);
        }
    }
    return std::move(w.out);
}

bool readCookedModel(std::string_view bytes, CookedModel& m, std::string& error) {
    Reader r{bytes};
    if (!header(r, kModelMagic, kModelVersion, error)) return false;
    m = {};
    r.pod(m.fileHash);
    r.pod(m.boundsMin);
    r.pod(m.boundsMax);
    r.array(m.hullPoints);
    r.pod(m.bones);
    u32 n = 0;
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        Skeleton::Joint j;
        r.text(j.name);
        r.pod(j.parent);
        r.pod(j.rest);
        r.pod(j.inverseBind);
        r.pod(j.tip);
        m.skeleton.joints.push_back(std::move(j));
    }
    r.array(m.skeleton.human);
    if (!m.skeleton.human.empty() && m.skeleton.human.size() != kHumanBones) r.ok = false;
    for (const i16 j : m.skeleton.human)
        if (j < -1 || j >= static_cast<i32>(m.skeleton.joints.size())) r.ok = false;
    r.pod(m.skeleton.root);
    r.array(m.skeleton.constraints);
    for (const JointConstraint& c : m.skeleton.constraints)
        if (c.joint >= m.skeleton.joints.size() || c.source >= m.skeleton.joints.size()) r.ok = false;
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        AnimationClip c;
        r.text(c.name);
        r.pod(c.frames);
        r.pod(c.duration);
        r.array(c.poses);
        r.array(c.morphs);
        r.array(c.keyed);
        m.clips.push_back(std::move(c));
    }
    r.pod(m.scale);
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) r.text(m.animations.emplace_back());
    r.array(m.materials);
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        MaterialNotes note;
        r.text(note.name);
        r.text(note.surface);
        u32 values = 0;
        r.pod(values);
        for (u32 k = 0; k < values && r.ok; ++k) {
            SurfaceValue v;
            r.text(v.name);
            r.pod(v.count);
            r.pod(v.value);
            r.text(v.path);
            note.surfaceValues.push_back(std::move(v));
        }
        r.pod(note.mtoon);
        for (std::vector<std::string>* list : {&note.meshes, &note.ignored}) {
            u32 count = 0;
            r.pod(count);
            for (u32 k = 0; k < count && r.ok; ++k) {
                std::string s;
                r.text(s);
                list->push_back(std::move(s));
            }
        }
        m.notes.push_back(std::move(note));
    }
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        CompressedTexture t;
        r.pod(t.width);
        r.pod(t.height);
        r.pod(t.mipLevels);
        r.pod(t.format);
        r.array(t.data);
        m.textures.push_back(std::move(t));
    }
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        MeshData mesh;
        r.array(mesh.vertices);
        r.array(mesh.indices);
        r.array(mesh.skin);
        m.lods.push_back(std::move(mesh));
    }
    r.pod(m.movedVertices);
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        MorphTarget t;
        r.text(t.name);
        r.pod(t.rest);
        r.array(t.deltas);
        m.morphs.push_back(std::move(t));
    }
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        ClothPart c;
        r.pod(c.stiffness);
        r.pod(c.damping);
        r.pod(c.wind);
        r.array(c.particles);
        r.array(c.stretch);
        r.array(c.bend);
        r.array(c.triangles);
        r.array(c.vertices);
        r.array(c.body);
        m.cloth.push_back(std::move(c));
    }
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        CookedPiece p;
        r.text(p.name);
        r.pod(p.center);
        r.pod(p.volume);
        r.array(p.hullPoints);
        r.array(p.mesh.vertices);
        r.array(p.mesh.indices);
        m.pieces.push_back(std::move(p));
    }
    r.pod(m.vrm.version);
    if (m.vrm.valid()) {
        r.pod(n);
        for (u32 i = 0; i < n && r.ok; ++i) {
            HumanBone b;
            r.text(b.name);
            r.pod(b.joint);
            if (b.joint < 0 || static_cast<size_t>(b.joint) >= m.skeleton.joints.size()) r.ok = false;
            m.vrm.bones.push_back(std::move(b));
        }
        r.pod(n);
        for (u32 i = 0; i < n && r.ok; ++i) {
            VrmExpression e;
            u8 v[5] = {};
            r.text(e.name);
            r.pod(e.morph);
            r.pod(v);
            if (v[0] > 3 || v[2] > 2 || v[3] > 2 || v[4] > 2) r.ok = false;
            e.kind = static_cast<VrmKind>(v[0]);
            e.binary = v[1] != 0;
            e.blink = static_cast<VrmOverride>(v[2]), e.look = static_cast<VrmOverride>(v[3]), e.mouth = static_cast<VrmOverride>(v[4]);
            m.vrm.expressions.push_back(std::move(e));
        }
        VrmLookAt& l = m.vrm.lookAt;
        u8 flags[2] = {};
        r.pod(flags);
        l.present = flags[0] != 0, l.expressions = flags[1] != 0;
        r.pod(l.offset);
        for (VrmRange* range : {&l.inner, &l.outer, &l.down, &l.up}) r.pod(*range);
    }
    r.array(m.springs.joints);
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        SpringChain c;
        r.pod(c.center);
        r.array(c.colliders);
        m.springs.chains.push_back(std::move(c));
    }
    r.array(m.springs.colliders);
    r.array(m.springs.driver);
    if (!checkSprings(m.springs, m.skeleton.joints.size())) r.ok = false;
    r.pod(m.collision.kind);
    r.array(m.collision.primitives);
    if (m.collision.kind > CollisionKind::Shapes) r.ok = false;
    if (r.ok && r.at < bytes.size()) {
        u32 count = 0;
        r.pod(count);
        for (u32 i = 0; i < count && r.ok; ++i) {
            AttachPoint p;
            r.text(p.name);
            r.text(p.joint);
            r.pod(p.position);
            r.pod(p.rotation);
            m.attachPoints.push_back(std::move(p));
        }
        if (r.ok && r.at < bytes.size()) r.pod(count);
        else count = 0;
        for (u32 i = 0; i < count && r.ok; ++i) {
            ImportEffect e;
            for (std::string* s : {&e.effect, &e.point, &e.tip, &e.on, &e.off, &e.picture}) r.text(*s);
            u8 flags[2] = {};
            r.pod(e.seconds);
            r.pod(e.color);
            r.pod(e.colorEnd);
            r.pod(flags);
            e.stay = flags[0] != 0, e.add = flags[1] == 1;
            if (flags[1] == 2) e.model.swap(e.effect);
            if (!(e.seconds > 0.0f && e.seconds <= 10.0f)) r.ok = false;
            m.effects.push_back(std::move(e));
        }
        if (r.ok && r.at < bytes.size()) r.pod(count);
        else count = 0;
        for (u32 i = 0; i < count && r.ok; ++i) {
            ImportMaterial& line = m.instances.emplace_back();
            r.text(line.name);
            r.text(line.file);
        }
    }
    if (!r.ok || r.at != bytes.size() || (m.lods.empty() && m.clips.empty())) return error = "damaged cooked model", false;
    return true;
}

std::string writeCameraClips(const std::vector<CameraClip>& clips) {
    Writer w;
    w.pod(kCameraMagic);
    w.pod(kCameraVersion);
    w.pod(kLayout);
    w.pod(static_cast<u32>(clips.size()));
    for (const CameraClip& c : clips) {
        w.text(c.name);
        w.pod(c.duration);
        w.array(c.keys);
    }
    return std::move(w.out);
}

bool readCameraClips(std::string_view bytes, std::vector<CameraClip>& out, std::string& error) {
    Reader r{bytes};
    if (!header(r, kCameraMagic, kCameraVersion, error)) return false;
    out.clear();
    u32 n = 0;
    r.pod(n);
    for (u32 i = 0; i < n && r.ok; ++i) {
        CameraClip c;
        r.text(c.name);
        r.pod(c.duration);
        r.array(c.keys);
        out.push_back(std::move(c));
    }
    if (!r.ok || r.at != bytes.size() || out.empty()) return error = "damaged cooked camera", false;
    return true;
}

} // namespace mealkit::asset
