#include "mealkit/asset/ModelCache.h"

#include "mealkit/asset/Cooked.h"
#include "mealkit/asset/MaterialInstance.h"
#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/core/Profile.h"
#include "mealkit/jobs/Jobs.h"
#include "mealkit/platform/Paths.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>

namespace mealkit::asset {

std::string ModelCache::assetsRoot() {
    const std::string found = findAsset("assets");
    if (!found.empty()) return found;
    return (projectRoot().empty() ? executableDirectory() : projectRoot()) + "/assets";
}

std::string ModelCache::resolve(const std::string& path) {
    if (path.empty()) return {};
    if (fileExists(path)) return path;
    return findAssetFile(path);
}

namespace {
// Physics mesh triangles from a mesh (Model::collisionTriangles): kMaterialNoCollide and degenerate ones dropped, kMaterialDoubleSided
// ones added both ways round, each rotated to start at its smallest corner
// (winding kept), then sorted
// A source model's change stamp: its write time, mixed with its import settings' when it has them
unsigned long long fileStamp(const std::string& file) {
    if (file.empty()) return 0;
    const unsigned long long time = fileWriteTime(file), settings = fileWriteTime(file + kImportSuffix);
    return settings == 0 ? time : time ^ (settings * 0x9E3779B97F4A7C15ull | 1ull);
}

bool lessPoint(const Vec3& a, const Vec3& b) { return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z; }

void collisionTriangles(const MeshData& mesh, const std::vector<MaterialData>& materials, std::vector<Vec3>& out) {
    struct Tri {
        Vec3 p[3];
    };
    std::vector<Tri> tris;
    tris.reserve(mesh.indices.size() / 3);
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        Tri t{{mesh.vertices[mesh.indices[i]].position, mesh.vertices[mesh.indices[i + 1]].position,
               mesh.vertices[mesh.indices[i + 2]].position}};
        const u16 material = mesh.vertices[mesh.indices[i]].material;
        if (material < materials.size() && (materials[material].features & kMaterialNoCollide)) continue;
        if (lengthSq(cross(t.p[1] - t.p[0], t.p[2] - t.p[0])) <= 1e-12f) continue; // no area
        const auto add = [&](const Tri& u) {
            const int first = lessPoint(u.p[1], u.p[0]) ? (lessPoint(u.p[2], u.p[1]) ? 2 : 1) : (lessPoint(u.p[2], u.p[0]) ? 2 : 0);
            tris.push_back({{u.p[first], u.p[(first + 1) % 3], u.p[(first + 2) % 3]}});
        };
        add(t);
        // Physics triangles are one-sided: a double-sided card (glass pane, plank) stops bodies from both sides
        if (material < materials.size() && (materials[material].features & kMaterialDoubleSided)) add({{t.p[0], t.p[2], t.p[1]}});
    }
    std::sort(tris.begin(), tris.end(), [](const Tri& a, const Tri& b) {
        for (int k = 0; k < 3; ++k)
            if (lessPoint(a.p[k], b.p[k]) || lessPoint(b.p[k], a.p[k])) return lessPoint(a.p[k], b.p[k]);
        return false;
    });
    out.clear();
    out.reserve(tris.size() * 3);
    for (const Tri& t : tris) out.insert(out.end(), std::begin(t.p), std::end(t.p));
}

// Schema model kinds: the folders under assets/models/ (the add-on reports the kind of the export path)
std::string kindsJson() {
    std::string s;
    for (u32 k = 0; k < kModelKindCount; ++k) {
        if (k) s += ",";
        s += "\n      {\"folder\": \"" + std::string(modelKindFolder(static_cast<ModelKind>(k))) + "\"}";
    }
    return s + "\n    ";
}

// extras keys of style preset material features (Blender custom property "mealkit_<key>"). Main keys (non-color) turn the feature on
struct FeatureKey {
    const char* key;
    const char* label; // Blender panel (English)
    u32 feature;       // kMaterial*
    bool color;        // three linear color values (otherwise a single number)
    size_t offset;     // value within MaterialData
    bool main = true;  // a non-color key that turns the feature on (glowSpeed and glowFlicker only set values)
    enum { Factor, Signed, Whole } number = Factor; // from 0 up, any number, a u32 that is 0 or 1
};
const FeatureKey kFeatureKeys[] = {
    {"outline", "Outline width (m)", kMaterialOutline, false, offsetof(MaterialData, outlineWidth)},
    {"outlineColor", "Outline color", kMaterialOutline, true, offsetof(MaterialData, outlineColor)},
    {"outlineWidthMode", "Outline width: 0 = meters, 1 = share of the picture's height", kMaterialOutline, false, offsetof(MaterialData, outlineWidthMode), false, FeatureKey::Whole},
    {"outlineSmoothNormals", "Outline closes hard edges (0 or 1)", kMaterialOutline, false, offsetof(MaterialData, outlineSmoothNormals), false, FeatureKey::Whole},
    {"outlineLightingMix", "Outline takes the surface's light (0..1, toon)", kMaterialOutline, false, offsetof(MaterialData, outlineLightingMix), false},
    {"toon", "Toon shade edge (0 soft .. 1 hard)", kMaterialToon, false, offsetof(MaterialData, shadingToony)},
    {"shadeColor", "Toon shade color", kMaterialToon, true, offsetof(MaterialData, shadeColor)},
    {"shadingShift", "Toon shade shift (-1..1, above 0 = more lit)", kMaterialToon, false, offsetof(MaterialData, shadingShift), false, FeatureKey::Signed},
    {"receiveShadow", "Toon shadows received (0..1)", kMaterialToon, false, offsetof(MaterialData, receiveShadow), false},
    {"giEqualization", "Toon even ambient light (0..1)", kMaterialToon, false, offsetof(MaterialData, giEqualization), false},
    {"parametricRimColor", "Toon rim light color", kMaterialToon, true, offsetof(MaterialData, parametricRimColor)},
    {"parametricRimFresnelPower", "Toon rim light narrowness", kMaterialToon, false, offsetof(MaterialData, parametricRimFresnelPower), false},
    {"parametricRimLift", "Toon rim light reach (-1..1)", kMaterialToon, false, offsetof(MaterialData, parametricRimLift), false, FeatureKey::Signed},
    {"rimLightingMix", "Toon rim and matcap take the light (0..1)", kMaterialToon, false, offsetof(MaterialData, rimLightingMix), false},
    {"hairHighlightColor", "Toon hair highlight color", kMaterialToon, true, offsetof(MaterialData, hairHighlightColor)},
    {"hairHighlightPosition", "Toon hair highlight height (-1..1)", kMaterialToon, false, offsetof(MaterialData, hairHighlightPosition), false, FeatureKey::Signed},
    {"hairHighlightWidth", "Toon hair highlight width", kMaterialToon, false, offsetof(MaterialData, hairHighlightWidth), false},
    {"hairHighlightSoftness", "Toon hair highlight soft edge (0..1)", kMaterialToon, false, offsetof(MaterialData, hairHighlightSoftness), false},
    {"wind", "Wind sway (m, vertex alpha)", kMaterialWind, false, offsetof(MaterialData, windStrength)},
    {"rim", "Rim light strength", kMaterialRim, false, offsetof(MaterialData, rimStrength)},
    {"rimColor", "Rim light color", kMaterialRim, true, offsetof(MaterialData, rimColor)},
    {"dissolve", "Dissolve edge width", kMaterialDissolve, false, offsetof(MaterialData, dissolveEdge)},
    {"dissolveColor", "Dissolve edge glow", kMaterialDissolve, true, offsetof(MaterialData, dissolveColor)},
    {"glow", "Emissive pulse depth (0..1)", kMaterialGlow, false, offsetof(MaterialData, glowDepth)},
    {"glowSpeed", "Emissive pulse speed (Hz)", kMaterialGlow, false, offsetof(MaterialData, glowSpeed), false},
    {"glowFlicker", "Emissive flicker (0..1)", kMaterialGlow, false, offsetof(MaterialData, glowFlicker), false},
    {"subsurface", "Subsurface wrap (0..1)", kMaterialSubsurface, false, offsetof(MaterialData, subsurfaceWrap)},
    {"subsurfaceTint", "Subsurface tint color", kMaterialSubsurface, true, offsetof(MaterialData, subsurfaceTint)},
    {"water", "Water wave height (m)", kMaterialWater, false, offsetof(MaterialData, waterWave[0])},
    {"waterWaveLength", "Water wavelength (m)", kMaterialWater, false, offsetof(MaterialData, waterWave[1]), false},
    {"waterWaveSpeed", "Water wave speed (1 = deep water)", kMaterialWater, false, offsetof(MaterialData, waterWave[2]), false},
    {"waterFoamWidth", "Water shoreline foam width (m)", kMaterialWater, false, offsetof(MaterialData, waterWave[3]), false},
    {"waterDeepColor", "Water deep color", kMaterialWater, true, offsetof(MaterialData, waterDeepColor)},
    {"waterDepth", "Water depth for the deep color (m)", kMaterialWater, false, offsetof(MaterialData, waterDepth), false},
    {"waterNormalTiling", "Water detail normal tiling (m)", kMaterialWater, false, offsetof(MaterialData, waterSurface[0]), false},
    {"waterFlow", "Water detail scroll (repeats per second)", kMaterialWater, false, offsetof(MaterialData, waterSurface[1]), false},
    {"waterReflection", "Water reflection strength", kMaterialWater, false, offsetof(MaterialData, waterSurface[2]), false},
    {"waterFoam", "Water foam strength (0..1)", kMaterialWater, false, offsetof(MaterialData, waterSurface[3]), false},
    {"cloth", "Cloth reach (m, vertex alpha)", kMaterialCloth, false, offsetof(MaterialData, clothReach)},
    {"clothStiffness", "Cloth stiffness (0 silk .. 1 leather)", kMaterialCloth, false, offsetof(MaterialData, clothStiffness), false},
    {"clothDamping", "Cloth damping (per second)", kMaterialCloth, false, offsetof(MaterialData, clothDamping), false},
    {"clothWind", "Cloth wind (1 = normal)", kMaterialCloth, false, offsetof(MaterialData, clothWind), false},
};

const char* featureName(u32 feature) {
    return feature == kMaterialOutline ? "outline"
           : feature == kMaterialWind  ? "wind"
           : feature == kMaterialRim   ? "rim"
           : feature == kMaterialGlow  ? "glow"
           : feature == kMaterialSubsurface ? "subsurface"
           : feature == kMaterialWater ? "water"
           : feature == kMaterialCloth ? "cloth"
           : feature == kMaterialToon  ? "toon"
                                               : "dissolve";
}

std::string jsonNumber(f32 v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(v));
    return buf;
}

// Schema materialFeatures: the add-on panel makes an "Add" button per key. feature is the feature (main key) the key belongs to, default is the engine default
std::string featuresJson() {
    const MaterialData defaults;
    std::string s;
    for (const FeatureKey& k : kFeatureKeys) {
        const u8* at = reinterpret_cast<const u8*>(&defaults) + k.offset;
        f32 value[3] = {};
        if (u32 whole = 0; k.number == FeatureKey::Whole) std::memcpy(&whole, at, sizeof(whole)), value[0] = static_cast<f32>(whole);
        else std::memcpy(value, at, k.color ? sizeof(value) : sizeof(f32));
        const std::string def = k.color ? "[" + jsonNumber(value[0]) + ", " + jsonNumber(value[1]) + ", " + jsonNumber(value[2]) + "]"
                                        : jsonNumber(value[0]);
        s += std::string(&k == kFeatureKeys ? "" : ",") + "\n    {\"key\": \"" + k.key + "\", \"label\": \"" + k.label +
             "\", \"feature\": \"" + featureName(k.feature) + "\", \"color\": " + (k.color ? "true" : "false") +
             ", \"default\": " + def + "}";
    }
    return s + "\n  ";
}

// Top-level keys and values of an extras JSON object. Only numbers/number arrays are read as values (numbers); other values (strings/objects/booleans) get empty numbers.
// Stops where the format breaks (it's JSON written by the Blender exporter, so no strict validation)
struct ExtraValue {
    std::string key;
    std::vector<f32> numbers;
    std::string text; // a string value (mealkit_surface)
};

std::vector<ExtraValue> parseExtras(const char* json) {
    std::vector<ExtraValue> out;
    const char* p = json;
    const auto ws = [&] { while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p; };
    const auto skipString = [&](std::string* text) { // p is the opening quote
        ++p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) ++p;
            if (text) text->push_back(*p);
            ++p;
        }
        if (*p == '"') ++p;
    };
    const auto number = [&](f32& v) {
        char* end = nullptr;
        v = std::strtof(p, &end);
        if (end == p) return false;
        p = end;
        return true;
    };
    std::function<void()> skipValue = [&] {
        ws();
        if (*p == '"') return skipString(nullptr);
        if (*p == '{' || *p == '[') {
            const char close = *p == '{' ? '}' : ']';
            ++p;
            for (ws(); *p && *p != close; ws()) {
                if (*p == ',' || *p == ':') ++p;
                else skipValue();
            }
            if (*p) ++p;
            return;
        }
        while (*p && *p != ',' && *p != '}' && *p != ']') ++p; // numbers, true, false, null
    };
    ws();
    if (*p != '{') return out;
    ++p;
    for (;;) {
        ws();
        if (*p != '"') break;
        ExtraValue v;
        skipString(&v.key);
        ws();
        if (*p != ':') break;
        ++p;
        ws();
        f32 n = 0.0f;
        if (*p == '[') {
            const char* start = p++;
            bool numeric = true;
            for (ws(); *p && *p != ']'; ws()) {
                if (*p == ',') { ++p; continue; }
                if (!number(n)) { numeric = false; break; }
                v.numbers.push_back(n);
            }
            if (!numeric) {
                v.numbers.clear();
                p = start;
                skipValue();
            } else if (*p) {
                ++p;
            }
        } else if (*p == '"') {
            skipString(&v.text);
        } else if (!(*p == '-' || (*p >= '0' && *p <= '9')) || !number(n)) {
            skipValue();
        } else {
            v.numbers.push_back(n);
        }
        out.push_back(std::move(v));
        ws();
        if (*p != ',') break;
        ++p;
    }
    return out;
}
} // namespace

std::string modelSchemaJson() {
    // Same as what loading (loadGltf) reads: triangles, POSITION/NORMAL/COLOR_0/TEXCOORD_0, glTF PBR (base color/normal/metal-roughness/emissive
    // textures and factors, alpha mask). Bakes node transforms and merges into one mesh
    std::string s = R"({
  "schemaVersion": 1,
  "blender": "5.2",
  "model": {
    "format": "glb",
    "folder": "models",
    "attributes": ["POSITION", "NORMAL", "COLOR_0", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"],
    "mergesMeshes": true,
    "maxLods": )" + std::to_string(kMaxLods) + R"(,
    "material": {"baseColorFactor": true, "vertexColor": true, "textures": true,
                 "textureInputs": ["Base Color", "Normal", "Metallic", "Roughness", "Emission Color"], "alphaClip": true},
    "skinning": true,
    "maxJoints": )" + std::to_string(kMaxJoints) + R"(,
    "animation": true,
    "morphTargets": true,
    "maxMorphTargets": )" + std::to_string(kMaxMorphTargets) + R"(,
    "maxMovedVertices": )" + std::to_string(kDeformedVertexBudget) + R"(,
    "maxPieces": )" + std::to_string(kMaxPieces) + R"(
  },
  "materialFeatures": [)" + featuresJson() + R"(],
  "modelKinds": {
    "kinds": [)" + kindsJson() + R"(],
    "otherFolders": "props"
  }
}
)";
    return s;
}

void applyMaterialExtras(const char* json, MaterialData& material, std::vector<std::string>& problems, std::string* surface,
                         std::vector<SurfaceValue>* surfaceValues) {
    if (!json) return;
    for (const ExtraValue& v : parseExtras(json)) {
        if (v.key.rfind("mealkit_", 0) != 0) continue;
        const std::string name = v.key.substr(8);
        if (name == "noCollide") { // a flag, not a drawn feature
            if (v.numbers.size() != 1) problems.push_back("'" + v.key + "' needs a number (ignored)");
            else if (v.numbers[0] != 0.0f) material.features |= kMaterialNoCollide;
            continue;
        }
        if (name == "surface") { // a project surface shader by name: it becomes a file name, so no path characters
            const bool valid = !v.text.empty() && std::all_of(v.text.begin(), v.text.end(), [](char c) {
                return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
            });
            if (!valid) problems.push_back("'" + v.key + "' needs a shader name (letters, digits, _ or -) (ignored)");
            else if (surface) *surface = v.text;
            continue;
        }
        if (name.rfind("param_", 0) == 0) { // a surface shader parameter; which names exist is the shader's business
            SurfaceValue value;
            value.name = name.substr(6);
            if (v.numbers.empty()) {
                if (v.text.empty()) continue; // a texture left unset
                if (!isAssetRelativePath(v.text)) {
                    problems.push_back("'" + v.key + "' needs a path under assets (ignored)");
                    continue;
                }
                value.path = v.text;
            } else if (v.numbers.size() > 4) {
                problems.push_back("'" + v.key + "' needs 1 to 4 numbers (ignored)");
                continue;
            } else {
                value.count = static_cast<u32>(v.numbers.size());
                std::copy(v.numbers.begin(), v.numbers.end(), value.value);
            }
            if (surfaceValues) surfaceValues->push_back(std::move(value));
            continue;
        }
        const FeatureKey* key = nullptr;
        for (const FeatureKey& k : kFeatureKeys)
            if (name == k.key) key = &k;
        if (!key) {
            problems.push_back("unknown engine feature '" + v.key + "' (ignored)");
            continue;
        }
        const size_t want = key->color ? 3 : 1;
        if (v.numbers.size() != want) {
            problems.push_back("'" + v.key + "' needs " + (key->color ? "a color (3 numbers)" : "a number") + " (ignored)");
            continue;
        }
        u8* target = reinterpret_cast<u8*>(&material) + key->offset;
        if (key->number == FeatureKey::Whole) {
            const u32 whole = v.numbers[0] >= 0.5f ? 1u : 0u;
            std::memcpy(target, &whole, sizeof(whole));
        } else {
            for (size_t i = 0; i < want; ++i) {
                const f32 number = key->number == FeatureKey::Signed ? v.numbers[i] : std::max(v.numbers[i], 0.0f);
                std::memcpy(target + i * sizeof(f32), &number, sizeof(number));
            }
        }
        if (!key->color && key->main) material.features |= key->feature; // only main keys turn features on (color or speed alone leaves it off)
    }
}

u32 ModelCache::environment(const std::string& hdriPath) {
    if (hdriPath.empty() || !m_gpu) return 0;
    auto it = m_environments.find(hdriPath);
    if (it != m_environments.end()) return it->second.id;
    EnvironmentEntry entry;
    std::string file = resolve(hdriPath);
    if (file.empty()) file = resolve(hdriPath + kCookedEnvironmentSuffix); // baked by the cook step (pack files)
    std::string error = "file not found under assets/";
    entry.time = file.empty() ? 0 : fileWriteTime(file);
    if (!file.empty()) entry.id = m_gpu->createEnvironment(file, error);
    if (!entry.id) MEALKIT_WARN("Sky HDRI %s: %s (using the sky colors)", hdriPath.c_str(), error.c_str());
    m_environments.emplace(hdriPath, entry);
    return entry.id;
}

u32 ModelCache::probe(const std::string& probePath) {
    if (probePath.empty() || !m_gpu) return 0;
    auto it = m_probes.find(probePath);
    if (it != m_probes.end()) return it->second.id;
    EnvironmentEntry entry;
    const std::string file = resolve(probePath);
    std::string error = "file not found under assets/ (bake the probe in the editor)";
    entry.time = file.empty() ? 0 : fileWriteTime(file);
    if (!file.empty()) entry.id = m_gpu->createProbe(file, error);
    if (!entry.id) MEALKIT_WARN("Reflection probe %s: %s (using the sky reflection)", probePath.c_str(), error.c_str());
    m_probes.emplace(probePath, entry);
    return entry.id;
}

// Material instance files (asset/MaterialInstance.h)
namespace {

// Exactly `count` finite numbers
bool numbers(const std::string& text, f32* out, int count) {
    const char* p = text.c_str();
    for (int i = 0; i < count; ++i) {
        char* end = nullptr;
        out[i] = std::strtof(p, &end); // strtof: Apple's libc++ has no float std::from_chars
        if (end == p || !std::isfinite(out[i])) return false;
        p = end;
    }
    while (*p == ' ' || *p == '\t') ++p;
    return *p == 0;
}

// The lines with one value of each type
template <class T> struct InstanceLine {
    const char* key;
    std::optional<T> MaterialInstance::*value;
    T MaterialData::*target = nullptr;
};
using M = MaterialInstance;
using D = MaterialData;
constexpr InstanceLine<f32> kInstanceNumbers[] = {
    {"metallic", &M::metallic, &D::metallic}, {"roughness", &M::roughness, &D::roughness}, {"shadingShift", &M::shadingShift, &D::shadingShift},
    {"shadingToony", &M::shadingToony, &D::shadingToony}, {"shadingShiftTextureScale", &M::shadingShiftTextureScale, &D::shadingShiftTextureScale},
    {"giEqualization", &M::giEqualization, &D::giEqualization}, {"receiveShadow", &M::receiveShadow, &D::receiveShadow},
    {"outlineWidth", &M::outlineWidth, &D::outlineWidth}, {"outlineLightingMix", &M::outlineLightingMix, &D::outlineLightingMix},
    {"parametricRimFresnelPower", &M::parametricRimFresnelPower, &D::parametricRimFresnelPower}, {"parametricRimLift", &M::parametricRimLift, &D::parametricRimLift},
    {"rimLightingMix", &M::rimLightingMix, &D::rimLightingMix}, {"hairHighlightPosition", &M::hairHighlightPosition, &D::hairHighlightPosition},
    {"hairHighlightWidth", &M::hairHighlightWidth, &D::hairHighlightWidth}, {"hairHighlightSoftness", &M::hairHighlightSoftness, &D::hairHighlightSoftness},
    {"hairHighlightShiftTextureScale", &M::hairHighlightShiftTextureScale, &D::hairHighlightShiftTextureScale},
    {"faceShadowCenter", &M::faceShadowCenter, &D::faceShadowCenter}};
constexpr struct {
    const char* key;
    std::optional<M::Color> M::*value;
    int count;
} kInstanceColors[] = {{"baseColor", &M::baseColor, 4}, {"emissive", &M::emissive, 3}, {"shadeColor", &M::shadeColor, 3}, {"outlineColor", &M::outlineColor, 3},
                       {"matcapColor", &M::matcapColor, 3}, {"parametricRimColor", &M::parametricRimColor, 3}, {"hairHighlightColor", &M::hairHighlightColor, 3}};
constexpr struct {
    const char* key;
    std::optional<bool> M::*value;
} kInstanceSwitches[] = {{"toon", &M::toon}, {"outlineSmoothNormals", &M::outlineSmoothNormals}};
constexpr const char* kOutlineModes[] = {"none", "worldCoordinates", "screenCoordinates"}; // MaterialInstance::Outline

} // namespace

bool parseMaterialInstance(std::string_view text, MaterialInstance& out, std::string& error) {
    out = {};
    bool format = false;
    int line = 0;
    if (text.substr(0, 3) == "\xEF\xBB\xBF") text.remove_prefix(3);
    while (!text.empty()) {
        const size_t end = std::min(text.find('\n'), text.size());
        std::string_view row = text.substr(0, end);
        text.remove_prefix(std::min(end + 1, text.size()));
        ++line;
        const size_t first = row.find_first_not_of(" \t\r");
        if (first == std::string_view::npos || row[first] == '#') continue;
        row = row.substr(first, row.find_last_not_of(" \t\r") + 1 - first);
        if (!format) {
            if (row != "@format material 1") return error = "the first line is not '@format material 1'", false;
            format = true;
            continue;
        }
        const size_t space = std::min(row.find_first_of(" \t"), row.size());
        const std::string_view key = row.substr(0, space);
        const size_t at = row.find_first_not_of(" \t", space);
        const std::string value(at == std::string_view::npos ? std::string_view() : row.substr(at));
        bool ok = false;
        if (key == "base") {
            out.base = value; // the rest of the line: material names may have spaces
            ok = !value.empty();
        } else if (key == "outlineWidthMode") {
            for (int i = 0; i < 3; ++i)
                if (value == kOutlineModes[i]) out.outlineWidthMode = static_cast<M::Outline>(i), ok = true;
        } else {
            for (const auto& l : kInstanceColors)
                if (M::Color c{}; key == l.key && (ok = numbers(value, c.value, l.count))) out.*l.value = c;
            for (const auto& l : kInstanceNumbers)
                if (f32 v = 0.0f; key == l.key && (ok = numbers(value, &v, 1))) out.*l.value = v;
            for (const auto& l : kInstanceSwitches)
                if (key == l.key && (ok = value == "0" || value == "1")) out.*l.value = value == "1";
            for (const MaterialPicture& l : kMaterialPictures)
                if (key == l.key && (ok = value == "none" || isAssetRelativePath(value))) out.*l.path = value == "none" ? std::string() : value;
        }
        if (!ok) return error = "line " + std::to_string(line) + " is not understood: " + std::string(row), false;
    }
    if (!format) return error = "the file is empty", false;
    if (out.base.empty()) return error = "no 'base <model file>.glb#<material name>' line", false;
    return true;
}

void applyMaterialInstance(const MaterialInstance& instance, MaterialData& material) {
    if (instance.baseColor) std::copy_n(instance.baseColor->value, 4, material.baseColor);
    if (instance.emissive) std::copy_n(instance.emissive->value, 3, material.emissive);
    if (instance.shadeColor) std::copy_n(instance.shadeColor->value, 3, material.shadeColor);
    if (instance.outlineColor) std::copy_n(instance.outlineColor->value, 3, material.outlineColor);
    if (instance.matcapColor) std::copy_n(instance.matcapColor->value, 3, material.matcapColor);
    if (instance.parametricRimColor) std::copy_n(instance.parametricRimColor->value, 3, material.parametricRimColor);
    if (instance.hairHighlightColor) std::copy_n(instance.hairHighlightColor->value, 3, material.hairHighlightColor);
    for (const auto& l : kInstanceNumbers)
        if (instance.*l.value) material.*l.target = *(instance.*l.value);
    const auto feature = [&](bool on, u32 bit) { material.features = on ? material.features | bit : material.features & ~bit; };
    if (instance.toon) feature(*instance.toon, kMaterialToon);
    if (instance.outlineWidthMode) {
        feature(*instance.outlineWidthMode != M::Outline::None, kMaterialOutline);
        material.outlineWidthMode = *instance.outlineWidthMode == M::Outline::Screen ? kOutlineScreen : kOutlineWorld;
    }
    if (instance.outlineSmoothNormals) material.outlineSmoothNormals = *instance.outlineSmoothNormals ? 1u : 0u;
}

u32 ModelCache::lut(const std::string& lutPath) {
    if (lutPath.empty() || !m_gpu) return 0;
    auto it = m_luts.find(lutPath);
    if (it != m_luts.end()) return it->second.id;
    EnvironmentEntry entry;
    const std::string file = resolve(lutPath);
    std::string error = "file not found under assets/";
    entry.time = file.empty() ? 0 : fileWriteTime(file);
    if (!file.empty()) entry.id = m_gpu->createLut(file, error);
    if (!entry.id) MEALKIT_WARN("Color LUT %s: %s (no color grading)", lutPath.c_str(), error.c_str());
    m_luts.emplace(lutPath, entry);
    return entry.id;
}

const Model* ModelCache::get(const std::string& path) {
    if (path.empty()) return nullptr;
    auto it = m_models.find(path);
    if (it != m_models.end()) return it->second->valid ? it->second.get() : nullptr;

    auto model = std::make_unique<Model>();
    load(path, *model);
    const Model* result = model->valid ? model.get() : nullptr;
    m_models.emplace(path, std::move(model));
    return result;
}

namespace {
// "<model file>.glb#<material name>" (or .gltf, .vrm): the file ("" when the text isn't of that form), name the rest
std::string materialFile(const std::string& material, std::string& name) {
    for (const char* mark : {".glb#", ".gltf#", ".vrm#"}) {
        const size_t at = material.find(mark);
        if (at == std::string::npos) continue;
        const size_t hash = at + std::strlen(mark) - 1;
        name = material.substr(hash + 1);
        return material.substr(0, hash);
    }
    return {};
}

// "materials/red.material", not a model file's material that happens to end so
bool isInstanceFile(const std::string& material) {
    std::string name;
    return material.ends_with(kMaterialInstanceSuffix) && materialFile(material, name).empty();
}
} // namespace

const Model* ModelCache::withMaterial(const std::string& path, const std::string& material) {
    const Model* base = get(path);
    if (!base || material.empty() || !m_gpu) return base;
    auto& byPath = m_variants[material];
    auto it = byPath.find(path);
    if (it == byPath.end()) {
        it = byPath.emplace(path, MaterialVariant{std::make_unique<Model>(), false}).first;
        buildVariant(path, material, it->second);
    }
    return it->second.model->valid ? it->second.model.get() : base;
}

struct ModelCache::Prepared {
    CookedModel cooked;
    std::vector<Vec3> collision; // Model::collisionTriangles, made with the rest of the CPU work
    std::string error = "file not found under assets/";
    unsigned long long time = 0;
    bool ok = false;
    bool imported = false; // a source model: only the main thread imports (it needs the renderer's texture compressor)
};

struct ModelCache::Pending {
    std::string path;
    Prepared data;
    jobs::Task task; // invalid without workers: pump() prepares it inline
};

// Animation files by path. Cooked ones are read on the streaming workers, so the main thread rarely waits
struct ModelCache::AnimationFiles {
    struct Entry {
        std::shared_ptr<const AnimationFile> file; // nullptr: not there or nothing in it (warned)
        unsigned long long time = 0;
    };
    std::mutex mutex;
    std::unordered_map<std::string, Entry> entries;

    static unsigned long long stamp(const std::string& path, std::string& file, bool& cooked) {
        file = resolve(path);
        cooked = file.empty();
        if (cooked) file = resolve(path + kCookedModelSuffix);
        return file.empty() ? 0 : cooked ? fileWriteTime(file) : fileStamp(file);
    }
    // sources: also read glTF files (main thread)
    std::shared_ptr<const AnimationFile> get(const std::string& path, bool sources) {
        const std::lock_guard lock(mutex);
        if (const auto it = entries.find(path); it != entries.end()) return it->second.file;
        Entry entry;
        std::string file, bytes, error = "file not found under assets/";
        bool cooked = false, ok = false;
        entry.time = stamp(path, file, cooked);
        CookedModel model;
        if (!file.empty() && cooked) ok = readTextFile(file, bytes) && readCookedModel(bytes, model, error);
        else if (!file.empty()) {
            if (!sources) return nullptr; // finish() reads it
#if MEALKIT_ASSET_IMPORT
            ok = importModel(file, model, nullptr, error);
#else
            error = "source files are not read by shipping builds (cook the game again)";
#endif
        }
        if (ok && model.clips.empty()) ok = false, error = "no animations";
        if (ok) entry.file = std::make_shared<const AnimationFile>(AnimationFile{std::move(model.skeleton), std::move(model.clips), model.scale, model.vrm.version == 2});
        else MEALKIT_WARN("Animation file %s: %s", path.c_str(), error.c_str());
        return entries.emplace(path, std::move(entry)).first->second.file;
    }
};

ModelCache::ModelCache() : m_animations(std::make_unique<AnimationFiles>()) {}

void ModelCache::takeAnimations(Model& model) {
    std::erase_if(model.clips, [](const AnimationClip& c) { return c.shared != nullptr; });
    if (!model.skinned()) {
        if (!model.animations.empty()) MEALKIT_WARN("Model %s: animation files are for models with a skeleton (ignored)", model.path.c_str());
        return;
    }
    for (const std::string& path : model.animations) {
        std::vector<std::string> problems;
        const u32 added = shareClips(m_animations->get(path, true), model.skeleton, model.importScale, model.clips, problems, model.vrm.version == 2);
        for (const std::string& p : problems) {
            if (p.ends_with(kClipNameTaken)) MEALKIT_INFO("Model %s, animation file %s: %s", model.path.c_str(), path.c_str(), p.c_str());
            else MEALKIT_WARN("Model %s, animation file %s: %s", model.path.c_str(), path.c_str(), p.c_str());
        }
        const bool fitted = added && model.clips.back().fitted;
        MEALKIT_INFO("Model %s: %u clip(s) from %s%s", model.path.c_str(), added, path.c_str(), fitted ? ", fitted to its skeleton" : "");
    }
}

ModelCache::~ModelCache() {
    m_pending.clear(); // a Pending's Task waits for its job
}

const Model* ModelCache::view(const std::string& path) {
    if (!m_streaming) return get(path);
    if (path.empty()) return nullptr;
    auto it = m_models.find(path);
    if (it != m_models.end()) return it->second->valid ? it->second.get() : nullptr;
    for (const auto& p : m_pending)
        if (p->path == path) return nullptr;
    auto pending = std::make_unique<Pending>();
    pending->path = path;
    Pending* raw = pending.get();
    if (jobs::workerCount() > 0) {
        pending->task = jobs::run([raw, files = m_animations.get()] { prepare(raw->path, raw->data, files); }); // raw stays valid: ~Pending's Task waits, and nothing else touches data until it is ready
    }
    m_pending.push_back(std::move(pending));
    return nullptr;
}

u32 ModelCache::pump(f64 budgetMs) {
    const auto start = std::chrono::steady_clock::now();
    u32 published = 0;
    for (size_t i = 0; i < m_pending.size();) {
        Pending& p = *m_pending[i];
        if (p.task.valid()) {
            if (!p.task.isReady()) { // still on a worker: look at the next one
                ++i;
                continue;
            }
            p.task.wait();
        } else {
            prepare(p.path, p.data, m_animations.get()); // no workers: the read and parse happen here, and the budget below stops after this one
        }
        if (m_models.find(p.path) == m_models.end()) { // get() may have loaded it in the meantime: then this result is dropped
            auto done = std::make_unique<Model>();
            finish(p.path, p.data, *done);
            m_models.emplace(p.path, std::move(done));
            ++published;
        }
        m_pending.erase(m_pending.begin() + static_cast<std::ptrdiff_t>(i));
        const f64 spent = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (spent >= budgetMs) break;
    }
    return published;
}

namespace {
unsigned long long pictureTime(const std::string& path) {
    const std::string file = ModelCache::resolve(path);
    return file.empty() ? 0 : fileWriteTime(file);
}
} // namespace

// The renderer material of an instance file, made or updated. false (warns) when the file, its base file or material isn't there:
// a material made before stays as it was
bool ModelCache::readInstance(const std::string& path, Instance& out) {
    const std::string file = resolve(path);
    out.time = file.empty() ? 0 : fileWriteTime(file);
    std::string text, error = "file not found under assets/";
    MaterialInstance instance;
    if (file.empty() || !readTextFile(file, text) || !parseMaterialInstance(text, instance, error)) {
        MEALKIT_WARN("Material %s: %s", path.c_str(), error.c_str());
        return false;
    }
    out.base = instance.base;
    out.pictures.clear();
    for (const MaterialPicture& p : kMaterialPictures)
        if (const auto& own = instance.*p.path; own && !own->empty()) out.pictures.emplace_back(*own, pictureTime(*own));
    std::string name;
    const std::string from = materialFile(instance.base, name);
    const auto loading = std::find_if(m_loading.begin(), m_loading.end(), [&](const Model* m) { return m->path == from; });
    const Model* source = from.empty() ? nullptr : loading != m_loading.end() ? *loading : get(from);
    if (source)
        for (const MaterialInfo& m : source->materialInfo)
            if (m.name == name) {
                MaterialData md = m.data;
                md.baseColorTexture = m.gpuTextures[0];
                md.normalTexture = m.gpuTextures[1];
                md.metallicRoughnessTexture = m.gpuTextures[2];
                md.emissiveTexture = m.gpuTextures[3];
                md.occlusionTexture = m.gpuOcclusionTexture;
                size_t slot = 0;
                for (const MaterialPicture& p : kMaterialPictures) {
                    const auto& own = instance.*p.path;
                    md.*p.texture = !own ? m.gpuToonTextures[slot] : own->empty() ? kNoTexture : m_gpu->pictureTexture(*own, p.usage);
                    ++slot;
                }
                applyMaterialInstance(instance, md);
                out.smoothHull = (md.features & kMaterialOutline) && md.outlineSmoothNormals;
                if (out.made) m_gpu->updateMaterial(out.gpuIndex, md);
                else out.gpuIndex = m_gpu->createMaterial(md);
                out.made = true;
                if (!m.surface.empty() || out.surface) m_gpu->setMaterialSurface(out.gpuIndex, m.surface, m.surfaceValues);
                out.surface = !m.surface.empty();
                return true;
            }
    MEALKIT_WARN("Material %s: base material '%s' not found (expected <model file>.glb#<material name>)", path.c_str(), instance.base.c_str());
    return false;
}

// Before the meshes are made: their vertices go on gpuIndex. The model's own values stay in materialInfo, .material files start from them
void ModelCache::takeMaterials(Model& model, const std::vector<ImportMaterial>& lines) {
    m_loading.push_back(&model);
    for (const ImportMaterial& line : lines) {
        const auto info = std::find_if(model.materialInfo.begin(), model.materialInfo.end(), [&](const MaterialInfo& m) { return m.name == line.name; });
        if (info == model.materialInfo.end()) {
            MEALKIT_WARN("Model %s: it has no material named '%s' (for %s, <model>.import)", model.path.c_str(), line.name.c_str(), line.file.c_str());
            continue;
        }
        info->instance = line.file;
        if (!m_gpu) continue;
        const auto [it, added] = m_instances.try_emplace(line.file);
        Instance& instance = it->second; // loading another model may add more: the iterator wouldn't last
        std::string name;
        if (added || materialFile(instance.base, name) == model.path) readInstance(line.file, instance); // again: this model was read again
        if (!instance.made) continue;
        info->gpuIndex = instance.gpuIndex;
        info->smoothHull = instance.smoothHull;
    }
    m_loading.pop_back();
}

void ModelCache::buildVariant(const std::string& path, const std::string& material, MaterialVariant& made) {
    Model& out = *made.model;
    out.valid = false;
    made.smoothHull = false;
    u16 index = 0;
    if (isInstanceFile(material)) {
        const auto [it, added] = m_instances.try_emplace(material);
        Instance& instance = it->second; // reading it may load a model that adds more: the iterator wouldn't last
        if (added) readInstance(material, instance);
        if (!instance.made) return;
        index = static_cast<u16>(instance.gpuIndex);
        made.smoothHull = instance.smoothHull;
    } else {
        std::string name;
        const std::string file = materialFile(material, name);
        const Model* source = file.empty() ? nullptr : get(file);
        const MaterialInfo* info = nullptr;
        if (source)
            for (const MaterialInfo& m : source->materialInfo)
                if (m.name == name) {
                    info = &m;
                    break;
                }
        if (!info) {
            MEALKIT_WARN("Model %s: material '%s' not found (expected <model file>.glb#<material name> or a .material file)", path.c_str(), material.c_str());
            return;
        }
        index = static_cast<u16>(info->gpuIndex);
    }
    const Model* base = get(path);
    if (!base) return;
    Prepared in;
    prepare(path, in, nullptr);
#if MEALKIT_ASSET_IMPORT
    if (in.imported) in.ok = importModel(resolve(path), in.cooked, nullptr, in.error); // meshes only: no textures needed
#endif
    if (!in.ok || in.cooked.lods.size() < base->lodCount) {
        MEALKIT_WARN("Model %s: %s", path.c_str(), in.ok ? "changed on disk" : in.error.c_str());
        return;
    }
    Model variant = *base;
    variant.collisionTriangles.clear(); // physics reads the model itself
    const auto upload = [&](MeshData& mesh) {
        for (Vertex& v : mesh.vertices) v.material = index;
        return m_gpu->createMesh(mesh);
    };
    for (u32 i = 0; i < variant.lodCount; ++i) variant.lods[i] = upload(in.cooked.lods[i]);
    for (size_t i = 0; i < variant.pieces.size() && i < in.cooked.pieces.size(); ++i) variant.pieces[i].mesh = upload(in.cooked.pieces[i].mesh);
    out = std::move(variant);
}

// The CPU half of a load: resolve, read and parse the cooked file, and make the physics triangles. Cooked files only here (a source model is
// imported in finish(), which runs on the main thread). Static and touches no cache state but the locked animation files, so a worker can run it
void ModelCache::prepare(const std::string& path, Prepared& out, AnimationFiles* animations) {
    const std::string file = resolve(path);
    const std::string cookedFile = file.empty() ? resolve(path + kCookedModelSuffix) : std::string();
    out.time = !file.empty() && cookedFile.empty() ? fileStamp(file) : cookedFile.empty() ? 0 : fileWriteTime(cookedFile);
    out.imported = cookedFile.empty() && !file.empty();
    if (!cookedFile.empty()) {
        std::string bytes;
        out.ok = readTextFile(cookedFile, bytes) && readCookedModel(bytes, out.cooked, out.error);
        if (out.ok && !out.cooked.skeleton.valid() && !out.cooked.lods.empty())
            collisionTriangles(out.cooked.lods[0], out.cooked.materials, out.collision);
        if (out.ok && animations)
            for (const std::string& file : out.cooked.animations) animations->get(file, false);
    } else if (!file.empty()) {
#if MEALKIT_ASSET_IMPORT
        out.ok = false; // imported by finish()
        out.error.clear();
#else
        out.error = "source models are not read by shipping builds (cook the game again)";
#endif
    }
}

bool ModelCache::load(const std::string& path, Model& out) {
    Prepared prepared;
    prepare(path, prepared, m_animations.get());
    return finish(path, prepared, out);
}

// The renderer half: GPU textures, materials and meshes (main thread). Imports a source model first
bool ModelCache::finish(const std::string& path, Prepared& in, Model& out) {
    Model model;
    model.path = path;
    m_fileTimes[path] = in.time;
    CookedModel& cooked = in.cooked;
    std::string error = in.error;
    bool ok = in.ok;
#if MEALKIT_ASSET_IMPORT
    if (in.imported) {
        ok = importModel(resolve(path), cooked, m_gpu ? m_gpu->textureCompressor() : nullptr, error);
        if (ok && !cooked.skeleton.valid() && !cooked.lods.empty()) collisionTriangles(cooked.lods[0], cooked.materials, in.collision);
    }
#endif
    if (ok && cooked.lods.empty()) ok = false, error = "an animation file, nothing to draw: give it to a model (<model>.import, 'animations " + path + "')";
    if (!ok) {
        MEALKIT_WARN("Model %s: %s", path.c_str(), error.c_str());
        if (!out.valid) out = std::move(model); // first time, keep the failed model (on reload, keep the previous one)
        return false;
    }
    model.fileHash = cooked.fileHash;
    model.boundsMin = cooked.boundsMin;
    model.boundsMax = cooked.boundsMax;
    model.hullPoints = std::move(cooked.hullPoints);
    model.collision = std::move(cooked.collision);
    model.attachPoints = std::move(cooked.attachPoints);
    model.collisionTriangles = std::move(in.collision);
    model.bones = cooked.bones;
    model.skeleton = std::move(cooked.skeleton);
    model.clips = std::move(cooked.clips);
    model.animations = std::move(cooked.animations);
    model.importScale = cooked.scale;
    model.vrm = std::move(cooked.vrm); // takeAnimations asks which way it looked
    takeAnimations(model);
    model.materials = static_cast<u32>(cooked.materials.size());
    model.morphs = std::move(cooked.morphs);
    model.cloth = std::move(cooked.cloth);
    model.movedVertices = cooked.movedVertices;
    model.springs = std::move(cooked.springs);
    {
        std::vector<std::string> problems;
        model.effects = linkEffects(cooked.effects, model.attachPoints, model.skeleton, problems);
        for (AttachedEffect& e : model.effects) e.models = this;
        for (const std::string& p : problems) MEALKIT_WARN("Model %s, effects: %s", path.c_str(), p.c_str());
    }

    // Textures → materials → vertex material indices into the renderer tables
    std::vector<u32> textureIds(cooked.textures.size(), kNoTexture);
    for (size_t i = 0; i < cooked.textures.size(); ++i) {
        const CompressedTexture& t = cooked.textures[i];
        model.textureSize = std::max({model.textureSize, t.width, t.height});
        if (m_gpu) textureIds[i] = m_gpu->createTexture(t);
        if (!m_gpu || textureIds[i] != kNoTexture) ++model.textures;
    }
    std::vector<u16> remap(cooked.materials.size(), 0);
    if (m_gpu)
        for (size_t i = 0; i < cooked.materials.size(); ++i) {
            MaterialData md = cooked.materials[i];
            const auto uploaded = [&](u32& t) { t = t < textureIds.size() ? textureIds[t] : kNoTexture; };
            for (u32* t : {&md.baseColorTexture, &md.normalTexture, &md.metallicRoughnessTexture, &md.emissiveTexture, &md.occlusionTexture}) uploaded(*t);
            for (const MaterialPicture& p : kMaterialPictures) uploaded(md.*p.texture);
            remap[i] = static_cast<u16>(m_gpu->createMaterial(md));
            if (i < cooked.notes.size() && !cooked.notes[i].surface.empty()) m_gpu->setMaterialSurface(remap[i], cooked.notes[i].surface, cooked.notes[i].surfaceValues);
        }
    for (size_t i = 0; i < cooked.materials.size(); ++i) {
        MaterialInfo info;
        info.data = cooked.materials[i];
        if (i < cooked.notes.size()) {
            info.name = std::move(cooked.notes[i].name);
            info.meshes = std::move(cooked.notes[i].meshes);
            info.ignored = std::move(cooked.notes[i].ignored);
        }
        const u32 slots[4] = {info.data.baseColorTexture, info.data.normalTexture, info.data.metallicRoughnessTexture, info.data.emissiveTexture};
        for (int s = 0; s < 4; ++s)
            if (slots[s] < cooked.textures.size())
                info.textures[s] = {true, cooked.textures[slots[s]].width, cooked.textures[slots[s]].height, cooked.textures[slots[s]].format};
        info.gpuIndex = remap[i];
        for (int s = 0; s < 4; ++s) info.gpuTextures[s] = slots[s] < textureIds.size() ? textureIds[slots[s]] : kNoTexture;
        info.gpuOcclusionTexture = info.data.occlusionTexture < textureIds.size() ? textureIds[info.data.occlusionTexture] : kNoTexture;
        static_assert(std::size(kMaterialPictures) == std::size(MaterialInfo{}.gpuToonTextures));
        for (size_t t = 0; t < std::size(kMaterialPictures); ++t)
            if (const u32 texture = info.data.*kMaterialPictures[t].texture; texture < textureIds.size()) info.gpuToonTextures[t] = textureIds[texture];
        if (i < cooked.notes.size()) {
            info.surface = std::move(cooked.notes[i].surface);
            info.surfaceValues = std::move(cooked.notes[i].surfaceValues);
            info.mtoon = cooked.notes[i].mtoon;
            info.mtoon.shadeTexture = info.mtoon.shadeTexture < textureIds.size() ? textureIds[info.mtoon.shadeTexture] : kNoTexture;
        }
        model.materialInfo.push_back(std::move(info));
    }
    takeMaterials(model, cooked.instances);
    for (size_t i = 0; i < remap.size(); ++i) remap[i] = static_cast<u16>(model.materialInfo[i].gpuIndex);
    std::vector<MeshData>& lods = cooked.lods;
    for (MeshData& lod : lods)
        for (Vertex& v : lod.vertices) v.material = v.material < remap.size() ? remap[v.material] : 0;
    lods.resize(std::min<size_t>(lods.size(), kMaxLods));
    model.lodCount = static_cast<u32>(lods.size());
    for (u32 i = 0; i < model.lodCount; ++i) {
        model.triangles[i] = static_cast<u32>(lods[i].indices.size() / 3);
        if (m_gpu) model.lods[i] = m_gpu->createMesh(lods[i]);
    }
    for (CookedPiece& p : cooked.pieces) {
        ModelPiece piece{std::move(p.name), p.center, p.volume, std::move(p.hullPoints), kNoMesh, static_cast<u32>(p.mesh.indices.size() / 3)};
        for (Vertex& v : p.mesh.vertices) v.material = v.material < remap.size() ? remap[v.material] : 0;
        if (m_gpu) piece.mesh = m_gpu->createMesh(p.mesh);
        model.pieces.push_back(std::move(piece));
    }
    model.valid = true;
    model.kind = modelKind(path);
    if (model.skinned())
        MEALKIT_INFO("Model %s: %u triangles, skinned (%u joints, %zu clips)", path.c_str(), model.triangles[0], model.bones, model.clips.size());
    else if (!model.movedVertices && !model.springs.valid())
        MEALKIT_INFO("Model %s: %u triangles, %u LOD(s)%s", path.c_str(), model.triangles[0], model.lodCount,
                     model.lodCount > 1 ? "" : " (too simple to reduce)");
    if (model.vrm.valid())
        MEALKIT_INFO("Model %s: VRM %s, %zu human bones, %zu expressions", path.c_str(), model.vrm.version == 1 ? "0.x" : "1.0", model.vrm.bones.size(), model.vrm.expressions.size());
    if (!model.pieces.empty()) MEALKIT_INFO("Model %s: breaks into %zu pieces", path.c_str(), model.pieces.size());
    if (model.springs.valid())
        MEALKIT_INFO("Model %s: %zu spring bones, %zu collider(s)", path.c_str(), model.springs.joints.size(), model.springs.colliders.size());
    if (model.movedVertices)
        MEALKIT_INFO("Model %s: %zu morph target(s), %zu cloth(s), %u moving vertices", path.c_str(), model.morphs.size(), model.cloth.size(), model.movedVertices);
    out = std::move(model);
    return true;
}

void ModelCache::setKindSettings(const ModelKindSettings (&settings)[kModelKindCount]) {
    std::copy(std::begin(settings), std::end(settings), std::begin(m_kinds));
}

std::vector<std::string> ModelCache::reloadChanged() {
    // Sky HDRI: erasing changed files makes the next environment() request rebake
    for (auto it = m_environments.begin(); it != m_environments.end();) {
        std::string file = resolve(it->first);
        if (file.empty()) file = resolve(it->first + kCookedEnvironmentSuffix);
        if ((file.empty() ? 0 : fileWriteTime(file)) != it->second.time) it = m_environments.erase(it);
        else ++it;
    }
    for (auto it = m_luts.begin(); it != m_luts.end();) { // re-exported LUTs
        const std::string file = resolve(it->first);
        if ((file.empty() ? 0 : fileWriteTime(file)) != it->second.time) it = m_luts.erase(it);
        else ++it;
    }
    for (auto it = m_probes.begin(); it != m_probes.end();) { // rebaked reflection probes
        const std::string file = resolve(it->first);
        if ((file.empty() ? 0 : fileWriteTime(file)) != it->second.time) it = m_probes.erase(it);
        else ++it;
    }
    for (auto it = m_terrains.begin(); it != m_terrains.end();) { // re-exported heightmaps (edited ones are kept)
        const std::string file = resolve(it->first);
        const unsigned long long time = file.empty() ? 0 : fileWriteTime(file);
        const bool same = it->second ? time == it->second->fileTime : time == 0;
        if (same) ++it;
        else it = m_terrains.erase(it); // reloaded on the next request (old GPU meshes remain, like models)
    }
    std::vector<std::string> changed, animations; // animations: changed animation files
    {
        const std::lock_guard lock(m_animations->mutex);
        for (auto it = m_animations->entries.begin(); it != m_animations->entries.end();) {
            std::string file;
            bool cooked = false;
            if (AnimationFiles::stamp(it->first, file, cooked) == it->second.time) {
                ++it;
                continue;
            }
            animations.push_back(it->first);
            it = m_animations->entries.erase(it);
        }
    }
    std::vector<std::string> loaded; // reading one again may load another (the base of a .material file)
    for (const auto& entry : m_models) loaded.push_back(entry.first);
    for (const std::string& path : loaded) {
        Model* model = m_models[path].get();
        std::string file = resolve(path);
        unsigned long long time = fileStamp(file);
        if (file.empty()) {
            file = resolve(path + kCookedModelSuffix);
            time = file.empty() ? 0 : fileWriteTime(file);
        }
        if (time == m_fileTimes[path]) {
            if (!model->valid || std::none_of(animations.begin(), animations.end(), [&](const std::string& a) {
                    return std::find(model->animations.begin(), model->animations.end(), a) != model->animations.end();
                }))
                continue;
            takeAnimations(*model); // the mesh stays
            changed.push_back(path);
            continue;
        }
        if (load(path, *model)) changed.push_back(path);
    }
    const auto reread = [&](const std::string& path) { return std::find(changed.begin(), changed.end(), path) != changed.end(); };
    // Material instances: a changed file, or a reread base model, updates the renderer material in place
    std::vector<std::string> instances, files;
    for (const auto& entry : m_instances) files.push_back(entry.first);
    for (const std::string& material : files) {
        Instance& instance = m_instances[material];
        const std::string file = resolve(material);
        std::string name;
        const bool pictures = std::any_of(instance.pictures.begin(), instance.pictures.end(), [](const auto& p) { return pictureTime(p.first) != p.second; });
        if ((file.empty() ? 0 : fileWriteTime(file)) == instance.time && !pictures && !reread(materialFile(instance.base, name))) continue;
        if (readInstance(material, instance)) instances.push_back(material);
    }
    // Models drawn with them through their .import: the meshes too when a file couldn't be read before, or its outline wants the smoothed normals now
    for (const std::string& path : loaded) {
        Model& model = *m_models[path];
        const bool remake = std::any_of(model.materialInfo.begin(), model.materialInfo.end(), [&](const MaterialInfo& m) {
            if (m.instance.empty() || !m_gpu) return false;
            const Instance& now = m_instances[m.instance];
            return now.made && (m.gpuIndex != now.gpuIndex || (now.smoothHull && !m.smoothHull));
        });
        if (remake && load(path, model) && !reread(path)) changed.push_back(path);
    }
    // Material variants of a reread model, or with a material from one (old GPU meshes remain, like models). An instance's meshes are
    // only made anew when they couldn't be before, or when its outline wants the smoothed normals the renderer makes with a mesh
    for (auto& [material, byPath] : m_variants) {
        std::string name;
        const bool instance = isInstanceFile(material);
        const bool source = !instance && reread(materialFile(material, name));
        const bool appeared = instance && std::find(instances.begin(), instances.end(), material) != instances.end();
        for (auto& [path, variant] : byPath)
            if (source || reread(path) || (appeared && (!variant.model->valid || (m_instances[material].smoothHull && !variant.smoothHull)))) buildVariant(path, material, variant);
    }
    changed.insert(changed.end(), instances.begin(), instances.end());
    return changed;
}

MeshId ModelCache::boxMesh() {
    if (m_box == kNoMesh && m_gpu) m_box = m_gpu->createMesh(makeBox());
    return m_box;
}

MeshId ModelCache::pickLod(const Model& model, Vec3 cameraPos, Vec3 position, Vec3 scale) const {
    const f32 maxScale = std::max({std::fabs(scale.x), std::fabs(scale.y), std::fabs(scale.z)});
    const f32 radius = length(model.boundsMax - model.boundsMin) * 0.5f * maxScale;
    const f32 distance = std::max(length(position - cameraPos), 0.001f);
    const f32 size = radius / distance; // rough fraction of the screen covered
    if (size < m_kinds[static_cast<u32>(model.kind)].cullSize) return kNoMesh;
    u32 lod = size > 0.08f ? 0 : size > 0.03f ? 1 : 2;
    lod = std::min(lod, model.lodCount - 1);
    return model.lods[lod];
}

Terrain* ModelCache::terrain(const std::string& path) {
    if (path.empty()) return nullptr;
    auto it = m_terrains.find(path);
    if (it != m_terrains.end()) return it->second.get();
    std::unique_ptr<Terrain> t = std::make_unique<Terrain>();
    const std::string file = resolve(path);
    std::string error;
    if (file.empty() || !loadHeightmap(file, t->map, error)) {
        MEALKIT_WARN("Terrain %s: %s", path.c_str(), file.empty() ? "file not found" : error.c_str());
        m_terrains[path] = nullptr;
        return nullptr;
    }
    t->path = path;
    t->fileTime = fileWriteTime(file);
    Terrain* out = t.get();
    m_terrains[path] = std::move(t);
    return out;
}

bool ModelCache::buildTerrainMeshes(Terrain& t, Vec3 size) {
    if (!m_gpu || !t.map.valid()) return false;
    const u32 chunks = terrainChunks(t.map);
    if (t.chunks != chunks || t.meshSize.x != size.x || t.meshSize.y != size.y || t.meshSize.z != size.z) {
        t.chunks = chunks; // first draw or new size: rebuild all
        t.meshSize = size;
        t.meshes.resize(static_cast<size_t>(chunks) * chunks * kTerrainLods, kNoMesh);
        t.stale.assign(static_cast<size_t>(chunks) * chunks, 1);
    }
    thread_local MeshData mesh;
    for (u32 cz = 0; cz < chunks; ++cz)
        for (u32 cx = 0; cx < chunks; ++cx) {
            const u32 chunk = cz * chunks + cx;
            if (!t.stale[chunk]) continue;
            for (u32 lod = 0; lod < kTerrainLods; ++lod) {
                buildTerrainChunk(t.map, size, cx, cz, lod, mesh, t.material ? &t.splat : nullptr, static_cast<u16>(t.material));
                MeshId& id = t.meshes[chunk * kTerrainLods + lod];
                if (id == kNoMesh) id = m_gpu->createMesh(mesh);
                else m_gpu->replaceMesh(id, mesh);
            }
            t.stale[chunk] = 0;
        }
    return true;
}

void ModelCache::applyTerrainLook(Terrain& t, const scene::TerrainFields& f) {
    Hasher h;
    h.bytes(f.layers.data(), f.layers.size() + 1);
    h.bytes(f.splatmap.data(), f.splatmap.size() + 1);
    for (f32 v : {f.tiling0, f.tiling1, f.tiling2, f.tiling3, f.rockSlope, f.wetHeight, f.wetBand, f.bump}) h.add(v);
    h.bytes(f.splatmap2.data(), f.splatmap2.size() + 1);
    for (f32 v : {f.tiling4, f.tiling5, f.tiling6, f.tiling7}) h.add(v);
    const std::string splat2File = f.splatmap2.empty() ? std::string() : resolve(f.splatmap2);
    h.add(static_cast<u64>(splat2File.empty() ? 0 : fileWriteTime(splat2File)));
    const std::string splatFile = f.splatmap.empty() ? std::string() : resolve(f.splatmap);
    const unsigned long long splatTime = splatFile.empty() ? 0 : fileWriteTime(splatFile);
    h.add(static_cast<u64>(splatTime));
    const Model* layers = f.layers.empty() ? nullptr : get(f.layers);
    h.add(static_cast<u64>(layers && layers->valid ? layers->fileHash : 0));
    if (h.value == t.lookHash) return;
    t.lookHash = h.value;
    if (!m_gpu) return;

    t.splat = {};
    if (!splatFile.empty()) {
        std::string error;
        if (!loadSplatmap(splatFile, t.splat, error)) MEALKIT_WARN("Terrain %s splat map %s: %s", t.path.c_str(), f.splatmap.c_str(), error.c_str());
    }
    t.splatTime = splatTime;
    if (!t.splat.valid()) { // no weights painted: all layer 0 (the rules still add the slope and wet layers)
        t.splat.size = 2;
        t.splat.texels.assign(4, 0x000000FFu);
    }
    MaterialData md;
    md.features = kMaterialTerrain;
    md.roughness = 0.9f;
    if (!splat2File.empty()) {
        Splatmap second;
        std::string error;
        if (!loadSplatmap(splat2File, second, error)) {
            MEALKIT_WARN("Terrain %s splat map %s: %s", t.path.c_str(), f.splatmap2.c_str(), error.c_str());
        } else {
            CompressedTexture texture;
            texture.width = texture.height = second.size;
            texture.mipLevels = 1;
            texture.format = TextureFormat::Rgba8Unorm;
            texture.data.resize(second.texels.size() * sizeof(u32)); // rows from the -z edge, as the shader reads them
            std::memcpy(texture.data.data(), second.texels.data(), texture.data.size());
            Hasher texels;
            texels.bytes(texture.data.data(), texture.data.size());
            // The renderer has no texture deletion here: a new one only when the weights changed (an edited file while running)
            if (t.splat2Texture == kNoTexture || t.splat2Hash != texels.value || t.splat2Size != second.size) {
                t.splat2Texture = m_gpu->createTexture(texture);
                t.splat2Hash = texels.value;
                t.splat2Size = second.size;
            }
            md.terrainSplat2 = t.splat2Texture;
            md.terrainSplat2Size = t.splat2Size;
        }
    }
    if (layers && layers->valid) {
        u32* slots[4] = {&md.baseColorTexture, &md.normalTexture, &md.metallicRoughnessTexture, &md.emissiveTexture};
        for (size_t i = 0; i < 4 && i < layers->materialInfo.size(); ++i) {
            *slots[i] = layers->materialInfo[i].gpuTextures[0];
            md.terrainRoughness[i] = layers->materialInfo[i].data.roughness;
        }
        for (size_t i = 4; i < 8 && i < layers->materialInfo.size(); ++i) { // used with splatmap2 only
            md.terrainTextures2[i - 4] = layers->materialInfo[i].gpuTextures[0];
            md.terrainRoughness2[i - 4] = layers->materialInfo[i].data.roughness;
        }
    } else if (!f.layers.empty()) {
        MEALKIT_WARN("Terrain %s: layer material %s not loaded", t.path.c_str(), f.layers.c_str());
    }
    const f32 tiling[4] = {f.tiling0, f.tiling1, f.tiling2, f.tiling3};
    for (int i = 0; i < 4; ++i) md.terrainTiling[i] = std::max(tiling[i], 0.05f);
    const f32 tiling2[4] = {f.tiling4, f.tiling5, f.tiling6, f.tiling7};
    for (int i = 0; i < 4; ++i) md.terrainTiling2[i] = std::max(tiling2[i], 0.05f);
    md.terrainRules[0] = f.rockSlope;
    md.terrainRules[1] = f.wetHeight;
    md.terrainRules[2] = f.wetBand;
    md.terrainRules[3] = f.bump;
    const bool layered = layers && layers->valid;
    const u32 before = t.material;
    if (!layered) t.material = 0;
    else if (t.material) m_gpu->updateMaterial(t.material, md);
    else t.material = m_gpu->createMaterial(md);
    if (before != t.material || layered) std::fill(t.stale.begin(), t.stale.end(), 1); // new weights or material index in the vertices
}

ModelCache::ScatterEntry& ModelCache::scatter(const std::string& path) {
    std::unique_ptr<ScatterEntry>& slot = m_scatters[path];
    if (slot) return *slot;
    slot = std::make_unique<ScatterEntry>();
    const std::string file = path.empty() ? std::string() : resolve(path);
    std::string error;
    if (!file.empty() && !loadScatter(file, slot->scatter, error)) MEALKIT_WARN("Scatter %s: %s", path.c_str(), error.c_str());
    return *slot;
}

u64 ModelCache::hashModels(const scene::Scene& scene) {
    Hasher h;
    for (const scene::Entity& e : scene.entities) {
        if (e.is(scene::kTypeTerrain)) { // heightmap samples are collision data
            const Terrain* t = terrain(scene::terrainFile(e));
            h.add(t ? t->map.hash() : 0ull);
            continue;
        }
        if (e.model.empty() || e.is(scene::kTypeDecoration) || e.is(scene::kTypeProbe)) continue;
        // Only what the simulation reads (physics hull points and mesh triangles): same on every platform, and retexturing doesn't split
        // matches
        const Model* model = get(e.model);
        h.add(model ? static_cast<u64>(model->hullPoints.size()) : ~0ull);
        if (model) h.bytes(model->hullPoints.data(), model->hullPoints.size() * sizeof(Vec3));
        h.add(model ? static_cast<u64>(model->collisionTriangles.size()) : ~0ull);
        if (model) h.bytes(model->collisionTriangles.data(), model->collisionTriangles.size() * sizeof(Vec3));
        if (!model) continue;
        if (model->collision.kind != CollisionKind::Hull) { // nothing without import settings: their hash is what it was
            h.add(static_cast<u64>(model->collision.kind));
            h.add(static_cast<u64>(model->collision.primitives.size()));
            h.bytes(model->collision.primitives.data(), model->collision.primitives.size() * sizeof(CollisionPrimitive));
        }
        for (const AttachPoint& p : model->attachPoints) { // game code can place things the simulation reads by them
            h.bytes(p.name.data(), p.name.size() + 1);
            h.bytes(p.joint.data(), p.joint.size() + 1);
            h.add(p.position);
            h.add(p.rotation);
        }
        for (const ModelPiece& p : model->pieces) { // nothing for models without: their hash is what it was
            h.add(p.center);
            h.add(p.volume);
            h.add(static_cast<u64>(p.hullPoints.size()));
            h.bytes(p.hullPoints.data(), p.hullPoints.size() * sizeof(Vec3));
        }
    }
    return h.value;
}

} // namespace mealkit::asset
