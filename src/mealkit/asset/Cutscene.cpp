#include "mealkit/asset/Cutscene.h"

#include "mealkit/asset/Animation.h"
#include "mealkit/asset/Cooked.h"
#include "mealkit/core/Log.h"
#include "mealkit/core/TextFormat.h"
#include "mealkit/platform/Paths.h"

#if MEALKIT_ASSET_IMPORT
#include <cgltf.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace mealkit::asset {
namespace {

constexpr f64 kTableCheckSeconds = 0.25;
constexpr f32 kRadToDeg = 57.2957795f; // unit conversion


#if MEALKIT_ASSET_IMPORT
// Rotation part of a column-major glTF matrix (scale removed) → quaternion
Quat quatFromColumns(const f32 m[16]) {
    Vec3 c0 = normalize(Vec3{m[0], m[1], m[2]}), c1 = normalize(Vec3{m[4], m[5], m[6]}), c2 = normalize(Vec3{m[8], m[9], m[10]});
    const f32 trace = c0.x + c1.y + c2.z;
    Quat q;
    if (trace > 0.0f) {
        const f32 s = std::sqrt(trace + 1.0f) * 2.0f;
        q = {(c1.z - c2.y) / s, (c2.x - c0.z) / s, (c0.y - c1.x) / s, 0.25f * s};
    } else if (c0.x > c1.y && c0.x > c2.z) {
        const f32 s = std::sqrt(1.0f + c0.x - c1.y - c2.z) * 2.0f;
        q = {0.25f * s, (c1.x + c0.y) / s, (c2.x + c0.z) / s, (c1.z - c2.y) / s};
    } else if (c1.y > c2.z) {
        const f32 s = std::sqrt(1.0f + c1.y - c0.x - c2.z) * 2.0f;
        q = {(c1.x + c0.y) / s, 0.25f * s, (c2.y + c1.z) / s, (c2.x - c0.z) / s};
    } else {
        const f32 s = std::sqrt(1.0f + c2.z - c0.x - c1.y) * 2.0f;
        q = {(c2.x + c0.z) / s, (c2.y + c1.z) / s, 0.25f * s, (c0.y - c1.x) / s};
    }
    return normalize(q);
}

// World transform of the camera node at its current TRS → MealKit coordinates (z flipped)
CameraKey keyOf(const cgltf_node& node, f32 fovDegrees) {
    f32 m[16];
    cgltf_node_transform_world(&node, m);
    const Quat q = quatFromColumns(m);
    CameraKey k;
    k.position = {m[12], m[13], -m[14]};
    k.rotation = {-q.x, -q.y, q.z, q.w}; // glTF cameras look along -z; after the flip that is +z
    k.fovDegrees = fovDegrees;
    return k;
}

// Values of one channel at time t (linear, step, cubic spline as linear between key values)
void sampleChannel(const cgltf_animation_sampler& s, int comps, f32 t, f32* out) {
    const size_t keys = s.input->count;
    const bool cubic = s.interpolation == cgltf_interpolation_type_cubic_spline;
    size_t k = 0;
    f32 time = 0.0f, next = 0.0f;
    for (; k + 1 < keys; ++k) {
        cgltf_accessor_read_float(s.input, k + 1, &next, 1);
        if (next > t) break;
    }
    const size_t k1 = std::min(k + 1, keys - 1);
    cgltf_accessor_read_float(s.input, k, &time, 1);
    cgltf_accessor_read_float(s.input, k1, &next, 1);
    f32 a[4] = {}, b[4] = {};
    cgltf_accessor_read_float(s.output, cubic ? k * 3 + 1 : k, a, static_cast<cgltf_size>(comps));
    cgltf_accessor_read_float(s.output, cubic ? k1 * 3 + 1 : k1, b, static_cast<cgltf_size>(comps));
    f32 u = 0.0f;
    if (k1 != k && t > time && s.interpolation != cgltf_interpolation_type_step)
        u = std::clamp((t - time) / std::max(next - time, 1e-6f), 0.0f, 1.0f);
    if (comps == 4) {
        const Quat q = nlerp({a[0], a[1], a[2], a[3]}, {b[0], b[1], b[2], b[3]}, u);
        out[0] = q.x, out[1] = q.y, out[2] = q.z, out[3] = q.w;
    } else
        for (int i = 0; i < comps; ++i) out[i] = a[i] + (b[i] - a[i]) * u;
}

bool readBytes(const std::string& path, std::vector<char>& out) {
    FILE* f = openFile(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    const long length = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(length > 0 ? static_cast<size_t>(length) : 0);
    const size_t read = out.empty() ? 0 : fread(out.data(), 1, out.size(), f);
    fclose(f);
    return read == out.size();
}
#endif // MEALKIT_ASSET_IMPORT

} // namespace

bool loadCameraClips(const std::string& file, std::vector<CameraClip>& out, std::string& error) {
    out.clear();
    const std::string_view cooked = kCookedCameraSuffix; // cooked by the cook step (pack files)
    if (file.size() > cooked.size() && file.compare(file.size() - cooked.size(), cooked.size(), cooked) == 0) {
        std::string bytes;
        if (!readTextFile(file, bytes)) return error = "can't read the file", false;
        return readCameraClips(bytes, out, error);
    }
#if !MEALKIT_ASSET_IMPORT
    return error = "source glTF files are not read by shipping builds (cook the game again)", false;
#else
    std::vector<char> bytes;
    if (!readBytes(file, bytes)) {
        error = "can't read the file";
        return false;
    }
    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result r = cgltf_parse(&options, bytes.data(), bytes.size(), &data);
    if (r == cgltf_result_success) r = cgltf_load_buffers(&options, data, file.c_str()); // .glb: the embedded buffer
    if (r != cgltf_result_success) {
        error = "invalid glTF (cgltf error " + std::to_string(static_cast<int>(r)) + ")";
        if (data) cgltf_free(data);
        return false;
    }
    cgltf_node* node = nullptr;
    for (cgltf_size i = 0; i < data->nodes_count && !node; ++i)
        if (data->nodes[i].camera) node = &data->nodes[i];
    if (!node) {
        error = "no camera node";
        cgltf_free(data);
        return false;
    }
    const cgltf_camera& camera = *node->camera;
    const f32 fov = camera.type == cgltf_camera_type_perspective ? camera.data.perspective.yfov * kRadToDeg : 60.0f;
    const f32 rest[10] = {node->translation[0], node->translation[1], node->translation[2], node->rotation[0], node->rotation[1],
                          node->rotation[2],    node->rotation[3],    node->scale[0],       node->scale[1],    node->scale[2]};
    for (cgltf_size a = 0; a < data->animations_count; ++a) {
        const cgltf_animation& anim = data->animations[a];
        CameraClip clip;
        clip.name = anim.name && *anim.name ? anim.name : "clip" + std::to_string(a);
        f32 duration = 0.0f;
        bool moves = false;
        for (cgltf_size c = 0; c < anim.channels_count; ++c) {
            if (anim.channels[c].target_node != node) continue;
            moves = true;
            const cgltf_accessor* input = anim.channels[c].sampler->input;
            f32 last = 0.0f;
            if (input->count) cgltf_accessor_read_float(input, input->count - 1, &last, 1);
            duration = std::max(duration, last);
        }
        if (!moves) continue;
        const u32 frames = static_cast<u32>(std::ceil(duration * static_cast<f32>(kClipFrameRate) - 1e-3f)) + 1;
        clip.duration = static_cast<f32>(frames - 1) / static_cast<f32>(kClipFrameRate);
        for (u32 f = 0; f < frames; ++f) {
            const f32 t = static_cast<f32>(f) / static_cast<f32>(kClipFrameRate);
            for (cgltf_size c = 0; c < anim.channels_count; ++c) {
                const cgltf_animation_channel& ch = anim.channels[c];
                if (ch.target_node != node || !ch.sampler->input->count) continue;
                if (ch.target_path == cgltf_animation_path_type_translation) sampleChannel(*ch.sampler, 3, t, node->translation);
                if (ch.target_path == cgltf_animation_path_type_rotation) sampleChannel(*ch.sampler, 4, t, node->rotation);
                if (ch.target_path == cgltf_animation_path_type_scale) sampleChannel(*ch.sampler, 3, t, node->scale);
            }
            node->has_translation = node->has_rotation = node->has_scale = 1;
            clip.keys.push_back(keyOf(*node, fov));
        }
        std::copy(rest, rest + 3, node->translation);
        std::copy(rest + 3, rest + 7, node->rotation);
        std::copy(rest + 7, rest + 10, node->scale);
        out.push_back(std::move(clip));
    }
    if (out.empty()) { // still camera
        CameraClip clip;
        clip.name = "still";
        clip.keys.push_back(keyOf(*node, fov));
        out.push_back(std::move(clip));
    }
    cgltf_free(data);
    return true;
#endif
}

CameraKey sampleCamera(const CameraClip& clip, f32 seconds) {
    if (clip.keys.empty()) return {};
    const f32 frame = std::clamp(seconds * static_cast<f32>(kClipFrameRate), 0.0f, static_cast<f32>(clip.keys.size() - 1));
    const u32 a = static_cast<u32>(frame);
    const u32 b = std::min(a + 1, static_cast<u32>(clip.keys.size() - 1));
    const f32 u = frame - static_cast<f32>(a);
    const CameraKey& ka = clip.keys[a];
    const CameraKey& kb = clip.keys[b];
    return {lerp(ka.position, kb.position, u), nlerp(ka.rotation, kb.rotation, u), lerp(ka.fovDegrees, kb.fovDegrees, u)};
}

namespace {

// "turn 0 90 0 scale 2" after a key's position: false if it is something else
bool readKey(std::string_view rest, StageKey& key) {
    std::vector<std::string_view> w;
    text::splitWords(rest, w);
    const auto vec = [&](size_t at, Vec3& v) { return w.size() >= at + 3 && text::parseNumber(w[at], v.x) && text::parseNumber(w[at + 1], v.y) && text::parseNumber(w[at + 2], v.z); };
    if (w.empty() || !text::parseNumber(w[0], key.at) || !vec(1, key.position)) return false;
    for (size_t i = 4; i < w.size();) {
        Vec3 turn;
        if (w[i] == "turn" && vec(i + 1, turn)) key.rotation = quatFromDegrees(turn), i += 4;
        else if (w[i] == "scale" && i + 1 < w.size() && text::parseNumber(w[i + 1], key.scale)) i += 2;
        else return false;
    }
    return true;
}

bool readClip(std::string_view rest, StageClip& clip) {
    std::vector<std::string_view> w;
    text::splitWords(rest, w);
    if (w.size() < 2 || !text::parseNumber(w[0], clip.at)) return false;
    clip.clip = w[1];
    for (size_t i = 2; i < w.size(); ++i) {
        if (w[i] == "once") clip.once = true;
        else if (w[i] == "blend" && i + 1 < w.size() && text::parseNumber(w[i + 1], clip.blend)) ++i;
        else return false;
    }
    return true;
}

// "0.5 door_open for 2 at Big Gate": what follows "at" is a name, spaces and all
bool readCue(std::string_view rest, StageCue& cue) {
    std::string_view after;
    if (!text::parseNumber(text::firstWord(rest, after), cue.at)) return false;
    cue.name = text::firstWord(after, rest);
    while (!rest.empty()) {
        const std::string_view word = text::firstWord(rest, after);
        if (word == "at" && !after.empty()) return cue.object = after, !cue.name.empty();
        if (word != "for" || !text::parseNumber(text::firstWord(after, rest), cue.seconds)) return false;
    }
    return !cue.name.empty();
}

// "3 2.5 Mina: cut.hello": who speaks is one word with a colon right after it, and something behind it
bool readSubtitle(std::string_view rest, StageCue& cue) {
    std::string_view after, words;
    if (!text::parseNumber(text::firstWord(rest, after), cue.at) || !text::parseNumber(text::firstWord(after, words), cue.seconds) || words.empty()) return false;
    const std::string_view who = text::firstWord(words, after);
    if (who.size() > 1 && who.back() == ':' && !after.empty()) cue.object = who.substr(0, who.size() - 1), words = after;
    cue.name = words;
    return true;
}

bool inTime(f32 at) { return at >= 0.0f && at <= 3600.0f; } // also not for "nan"

} // namespace

bool Cutscenes::parse(std::string_view source, const std::string& path, const std::string& name, std::vector<std::string>& errors) {
    text::LineReader r(source, text::kCutscene, path);
    Cutscene c;
    c.name = name;
    reflect::TextFields fields;
    std::vector<u32> fieldLines;
    Stage stage;
    bool inObject = false;
    text::Line line;
    while (r.next(line)) {
        std::string_view rest;
        const std::string_view key = text::firstWord(line.text, rest);
        if (line.indent != 0) { // what the actor or object above does
            if (!inObject) {
                r.error(line, "unexpected indentation");
                continue;
            }
            if (stage.objects.empty()) continue; // its own line was wrong
            StageObject& o = stage.objects.back();
            if (StageKey k; key == "key") {
                if (readKey(rest, k) && inTime(k.at)) o.keys.push_back(k);
                else r.error(line, "expected \"key <seconds> <x> <y> <z> [turn <x> <y> <z>] [scale <times>]\"");
            } else if (StageClip a; key == "anim") {
                if (readClip(rest, a) && inTime(a.at)) o.clips.push_back(std::move(a));
                else r.error(line, "expected \"anim <seconds> <animation> [once] [blend <seconds>]\"");
            } else if (StageFace f; key == "face") {
                std::string_view name, weight;
                const bool at = text::parseNumber(text::firstWord(rest, name), f.at);
                f.shape = text::firstWord(name, weight);
                if (at && inTime(f.at) && !f.shape.empty() && text::parseNumber(weight, f.weight)) o.faces.push_back(std::move(f));
                else r.error(line, "expected \"face <seconds> <shape key> <weight>\"");
            } else if (f32 t = 0.0f; key == "show" || key == "hide") {
                if (text::parseNumber(rest, t) && inTime(t)) o.shown.emplace_back(t, key == "show");
                else r.error(line, "expected \"" + std::string(key) + " <seconds>\"");
            } else if (key == "straight" && rest.empty()) o.smooth = false;
            else r.error(line, "unknown line \"" + std::string(key) + "\" (key, straight, anim, face, show, hide)");
            continue;
        }
        inObject = key == "actor" || key == "object";
        if (inObject) {
            StageObject o;
            std::string_view model;
            o.name = key == "actor" ? text::firstWord(rest, model) : rest;
            o.model = model;
            if (o.name.empty() || (key == "actor" && model.empty())) r.error(line, key == "actor" ? "expected \"actor <name> <model file>\"" : "expected \"object <name>\""), stage.objects.emplace_back();
            else {
                if (stage.find(o.name)) r.error(line, "'" + o.name + "' is here twice");
                stage.objects.push_back(std::move(o));
            }
            continue;
        }
        if (key == "sound" || key == "voice" || key == "effect" || key == "subtitle") {
            StageCue cue;
            cue.kind = key == "sound" ? StageCue::Kind::Sound : key == "voice" ? StageCue::Kind::Voice : key == "effect" ? StageCue::Kind::Effect : StageCue::Kind::Subtitle;
            const bool subtitle = cue.kind == StageCue::Kind::Subtitle;
            if ((subtitle ? readSubtitle(rest, cue) : readCue(rest, cue)) && inTime(cue.at) && inTime(cue.seconds)) stage.cues.push_back(std::move(cue));
            else r.error(line, subtitle ? "expected \"subtitle <seconds> <how long> [<who>:] <text>\"" : "expected \"" + std::string(key) + " <seconds> <name> [for <seconds>] [at <object>]\"");
            continue;
        }
        if (key == "event") {
            std::string_view reaction;
            const std::string_view at = text::firstWord(rest, reaction);
            f32 seconds = 0.0f;
            if (!text::parseNumber(at, seconds) || seconds < 0.0f || reaction.empty() || reaction.find(' ') != std::string_view::npos)
                r.error(line, "expected \"event <seconds> <reaction>\"");
            else c.events.emplace_back(seconds, std::string(reaction));
            continue;
        }
        fields.emplace_back(std::string(key), std::string(rest));
        fieldLines.push_back(line.number);
    }
    for (size_t i = 0; i < fields.size(); ++i)
        if (!reflect::setFromText(reflect::typeOf<CutsceneSettings>(), &c.settings, fields[i].first, fields[i].second))
            r.error(fieldLines[i], "unknown line or bad value \"" + fields[i].first + " " + fields[i].second +
                                       "\" (file, clip, blockInput, blendIn, blendOut, length, hidePlayers, event, actor, object, sound, voice, effect, subtitle)");
    std::stable_sort(c.events.begin(), c.events.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    const CutsceneSettings& s = c.settings;
    std::erase_if(stage.objects, [](const StageObject& o) { return o.name.empty(); });
    for (StageObject& o : stage.objects) {
        const auto sooner = [](const auto& a, const auto& b) { return a.at < b.at; };
        std::stable_sort(o.keys.begin(), o.keys.end(), sooner);
        std::stable_sort(o.clips.begin(), o.clips.end(), sooner);
        std::stable_sort(o.faces.begin(), o.faces.end(), sooner);
        std::stable_sort(o.shown.begin(), o.shown.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    std::stable_sort(stage.cues.begin(), stage.cues.end(), [](const StageCue& a, const StageCue& b) { return a.at < b.at; });
    stage.hidePlayers = s.hidePlayers;
    if (s.file.empty() && stage.empty()) r.error(0, "no \"file <glTF with a camera>\" line, and nothing else that happens");
    std::string file = s.file.empty() ? std::string() : findAssetFile(s.file);
    if (file.empty() && !s.file.empty()) file = findAssetFile(s.file + kCookedCameraSuffix);
    std::vector<CameraClip> clips;
    std::string error;
    if (!s.file.empty()) {
        if (file.empty()) r.error(0, "file '" + s.file + "' not found");
        else if (!loadCameraClips(file, clips, error)) r.error(0, s.file + ": " + error);
        else {
            const CameraClip* pick = &clips[0];
            if (!s.clip.empty()) {
                pick = nullptr;
                for (const CameraClip& clip : clips)
                    if (clip.name == s.clip) pick = &clip;
                if (!pick) r.error(0, "no animation '" + s.clip + "' in " + s.file);
            }
            if (pick) c.clip = std::make_shared<const CameraClip>(*pick);
        }
    }
    // A plain camera move ends with the camera, whatever events come after it. With more on the timeline it ends when all of it is over
    c.length = c.clip ? c.clip->duration : 0.0f;
    if (!stage.empty()) {
        c.length = std::max(c.length, stage.length());
        if (!c.events.empty()) c.length = std::max(c.length, c.events.back().first);
        c.stage = std::make_shared<const Stage>(std::move(stage));
    }
    if (s.length > 0.0f) c.length = s.length;
    bool replaced = false;
    for (Cutscene& old : m_cutscenes)
        if (old.name == name) {
            old = std::move(c);
            replaced = true;
            break;
        }
    if (!replaced) m_cutscenes.push_back(std::move(c));
    errors.insert(errors.end(), r.errors().begin(), r.errors().end());
    return r.errors().empty();
}

namespace {
unsigned long long filesSignature(const std::vector<AssetFile>& files) {
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&](unsigned long long v) { h = (h ^ v) * 1099511628211ull; };
    for (const AssetFile& f : files) {
        for (char ch : f.asset) mix(static_cast<unsigned char>(ch));
        mix(fileWriteTime(f.path));
    }
    return h;
}
} // namespace

bool Cutscenes::load() {
    const std::vector<AssetFile> files = listAssetFiles(kCutsceneFolder, ".cutscene");
    m_signature = filesSignature(files);
    m_cutscenes.clear();
    std::vector<std::string> errors;
    for (const AssetFile& f : files) {
        std::string source;
        if (!readTextFile(f.path, source)) {
            errors.push_back(f.asset + ": can't read");
            continue;
        }
        parse(source, f.asset, fileStem(f.asset), errors);
    }
    for (const std::string& e : errors) MEALKIT_WARN("Cutscenes: %s", e.c_str());
    return !files.empty();
}

bool Cutscenes::poll(f64 dt) {
    m_check -= dt;
    if (m_check > 0.0) return false;
    m_check = kTableCheckSeconds;
    if (filesSignature(listAssetFiles(kCutsceneFolder, ".cutscene")) == m_signature) return false;
    load();
    MEALKIT_INFO("Cutscenes: %u from assets/%s", count(), kCutsceneFolder);
    return true;
}

const Cutscenes::Cutscene* Cutscenes::find(std::string_view name) const {
    for (const Cutscene& c : m_cutscenes)
        if (c.name == name) return &c;
    return nullptr;
}

} // namespace mealkit::asset
