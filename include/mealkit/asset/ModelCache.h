#pragma once

#include "mealkit/asset/Animation.h"
#include "mealkit/asset/Attached.h"
#include "mealkit/asset/Budget.h"
#include "mealkit/asset/CollisionImport.h"
#include "mealkit/asset/Deform.h"
#include "mealkit/asset/MeshData.h"
#include "mealkit/asset/ModelGpu.h"
#include "mealkit/asset/Scatter.h"
#include "mealkit/asset/SpringBone.h"
#include "mealkit/asset/Terrain.h"
#include "mealkit/asset/Vrm.h"
#include "mealkit/core/Math.h"
#include "mealkit/scene/Scene.h"

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// glTF (.glb/.gltf) model loading and cache. Shipping builds read cooked models (asset/Cooked.h) from the pack instead.
// On import, meshoptimizer dedups vertices, optimizes for cache/overdraw/fetch, and makes up to 2 extra LOD levels.
// Convex hull points for physics (hullPoints) are taken straight from the file's vertices, so they're the same on every PC.
// Drawing is the render module's (render/ModelDraw.h: addModel, addTerrain, addScatter, postParams, probes); GPU uploads go through ModelGpu.
namespace mealkit::asset {

inline constexpr u32 kMaxLods = 3;

// One texture slot of a material, as loaded (size and format after compression)
struct MaterialTextureInfo {
    bool present = false;
    u32 width = 0, height = 0;
    TextureFormat format = TextureFormat::Bc7Srgb;
};

// Read-only description of a loaded model's material (the [Materials] page of [Look Dev]; nothing here is written back, values stay in Blender)
struct MaterialInfo {
    std::string name;
    MaterialData data;                 // factors and features as in the model's file; texture fields are not used (see textures)
    MaterialTextureInfo textures[4];   // base color, normal, metallic-roughness, emissive
    std::vector<std::string> meshes;   // glTF mesh names using it
    std::vector<std::string> ignored;  // what loading ignored (English)
    u32 gpuIndex = 0;                  // the renderer's material table index (vertex material of the lods; 0 without a renderer)
    std::string instance;              // the .material file it is drawn with (<model>.import "material"), "" = none. gpuIndex is that file's material then
    bool smoothHull = false;           // meshes were made while that file wanted outlineSmoothNormals
    u32 gpuTextures[4] = {kNoTexture, kNoTexture, kNoTexture, kNoTexture}; // renderer texture indices of the four slots (terrain layers)
    u32 gpuOcclusionTexture = kNoTexture;    // the same for data.occlusionTexture
    u32 gpuToonTextures[9] = {kNoTexture, kNoTexture, kNoTexture, kNoTexture, kNoTexture, kNoTexture, kNoTexture, kNoTexture, kNoTexture}; // the same, in the order of kMaterialPictures (asset/MaterialInstance.h)
    std::string surface;                     // its surface shader ("" = none) and the values it gives it (material instances)
    std::vector<SurfaceValue> surfaceValues;
    MtoonData mtoon; // shadeTexture: the renderer's index
};

// One piece of a model that breaks (Blender objects with the custom property "mealkit_piece", which the Blender add-on's Cut into Pieces makes).
// Drawn and simulated apart: vertices and hull points are around `center`, where the piece sits in the whole model (asset/Fracture.h, sim/Fracture.h)
inline constexpr u32 kMaxPieces = 64; // per model, the rest is ignored with a warning
struct ModelPiece {
    std::string name;
    Vec3 center;                  // model space
    f32 volume = 0.0f;            // m³ of the closed mesh, for its mass
    std::vector<Vec3> hullPoints; // for the physics convex hull
    MeshId mesh = kNoMesh;
    u32 triangles = 0;
};

struct Model {
    bool valid = false;
    std::string path; // path as written in the scene (relative to assets)
    MeshId lods[kMaxLods] = {};
    u32 lodCount = 0;
    u32 triangles[kMaxLods] = {};
    Vec3 boundsMin, boundsMax;    // model space (MealKit coordinates: left-handed, y up)
    std::vector<Vec3> hullPoints; // for the physics convex hull
    ModelCollision collision;     // what objects with this model collide with (<model>.import; asset/ModelCollision.h makes the body)
    std::vector<AttachPoint> attachPoints; // named places on its joints (<model>.import; asset/Animation.h attachPlace)
    const AttachPoint* attachPoint(std::string_view name) const {
        for (const AttachPoint& p : attachPoints)
            if (p.name == name) return &p;
        return nullptr;
    }
    // Full-detail triangles for physics mesh collision (physics::PhysicsWorld::createMesh): 3 corners each, model space, outward winding
    // (cross(b - a, c - a) points out). Canonical order (each triangle starts at its smallest corner, triangles sorted), so the same file
    // gives the same list whatever order the cooker's optimizer left them in. Leaves out kMaterialNoCollide materials, has kMaterialDoubleSided
    // ones both ways round. Empty for skinned models
    std::vector<Vec3> collisionTriangles;
    u64 fileHash = 0;             // hash of the original file content (for multiplayer checks)
    // Model kind (asset/Budget.h) from the path's folder; counts below are shown in the editor's asset inspector
    ModelKind kind = ModelKind::Prop;
    u32 materials = 0;
    std::vector<MaterialInfo> materialInfo; // one per glTF material, in file order
    u32 bones = 0;       // joint count of its skins together (over kMaxJoints they are dropped and it becomes a static model)
    // Skeletal animation (asset/Animation.h): with a skin, lods[0] alone is the skinned mesh (no LODs), clips are the glTF animations, then
    // those of its animation files (AnimationClip::shared: their poses are in memory once for all models that use them)
    Skeleton skeleton;
    std::vector<AnimationClip> clips;
    std::vector<std::string> animations; // those files, relative to assets (<model>.import "animations")
    f32 importScale = 1.0f;              // <model>.import "scale"
    bool skinned() const { return skeleton.valid(); }
    // Vertices that move on their own (asset/Deform.h): the first movedVertices of lods[0], which has no LODs then. render::addModel draws them
    std::vector<MorphTarget> morphs;
    std::vector<ClothPart> cloth;
    u32 movedVertices = 0;
    VrmData vrm; // a VRM avatar's bones, expressions and eyes (asset/Vrm.h)
    std::vector<AttachedEffect> effects; // particle effects, trails and held models at its attach points (<model>.import; asset/Attached.h)
    SpringBones springs; // hair, tails and skirts that swing (asset/SpringBone.h)
    bool deforms() const { return movedVertices > 0 || springs.valid() || !effects.empty(); } // draw with a DeformState
    // What it breaks into, in file order. The model itself is drawn whole: its other meshes, or all pieces together when there are none
    std::vector<ModelPiece> pieces;
    u32 textureSize = 0; // longest side of the largest texture (when there is a renderer)
    u32 textures = 0;
};

// Heightmap of a terrain object (asset/Terrain.h) + its view chunk meshes (kTerrainLods per chunk, built on first draw and after edits)
struct Terrain {
    std::string path; // relative to assets
    Heightmap map;
    unsigned long long fileTime = 0;
    // View
    Vec3 meshSize;                      // box size the meshes were built for (rebuilt when it changes)
    u32 chunks = 0;                     // per side
    std::vector<MeshId> meshes; // (cz * chunks + cx) * kTerrainLods + lod, kNoMesh until built
    std::vector<u8> stale;              // per chunk: rebuild before drawing
    // Look (scene::TerrainFields layers/splatmap/..., ModelCache::applyTerrainLook): layer weights and the kMaterialTerrain material
    Splatmap splat;
    unsigned long long splatTime = 0;
    // Layers 4..7 (TerrainFields::splatmap2): their weights as a texture. Kept while the texels stay the same
    u32 splat2Texture = kNoTexture;
    u32 splat2Size = 0;
    u64 splat2Hash = 0;
    u32 material = 0;  // renderer material (0 = none: one color)
    u64 lookHash = 0;  // fields + files the look was built from
};


// Schema (JSON) telling external tools the supported model range. Read by the Blender add-on (tools/blender-addon/mealkit/schema.json),
// and the asset_schema unit test checks that file matches this (so the engine and add-on don't drift). Update together when loading changes
std::string modelSchemaJson();

// "mealkit_<key>" in glTF material extras (JSON object) → style preset material features (schema materialFeatures, written by the Blender add-on
// as custom properties). Main feature keys (outline, wind, rim, dissolve) turn the feature on; color keys only change that feature's values.
// Unknown mealkit_ keys and bad values go to problems in English (loading warns with the file name). Keys not starting with mealkit_ are ignored
// surface gets "mealkit_surface" (the name of assets/shaders/<name>.surface.hlsl)
void applyMaterialExtras(const char* json, MaterialData& material, std::vector<std::string>& problems, std::string* surface = nullptr,
                         std::vector<SurfaceValue>* surfaceValues = nullptr);

class ModelCache {
public:
    // Without one (headless), only CPU data (bounds, hull, hash) is made. render::ModelUploader is the renderer's
    void setGpu(ModelGpu* gpu) { m_gpu = gpu; }
    bool hasGpu() const { return m_gpu != nullptr; }

    // Loaded on first request and served from the cache after that. nullptr on failure (the same path isn't retried).
    // Always synchronous: the simulation reads hullPoints and collisionTriangles of the models it uses through this at match start
    const Model* get(const std::string& path);

    // The model at path drawn with one material of a model file (scene::kMaterialField, "<model file>.glb#<material name>"): its meshes (lods and
    // pieces) with every vertex on that material. For drawing only. Made on first request by reading the model's file again (mesh data isn't kept
    // after upload), then cached; the address stays and reloadChanged rebuilds it. get(path) itself when material is empty, without a renderer, or
    // when the file or material isn't there (warns once). material may also be a material instance file ("materials/red.material",
    // asset/MaterialInstance.h): its base material with its own factors over it, on a renderer material of its own that reloadChanged updates
    const Model* withMaterial(const std::string& path, const std::string& material);

    // Streaming (docs/DECISIONS.md 2026-12-16 "Async asset streaming"), for drawing only. With setStreaming(true), view() returns a model that is
    // ready and otherwise nullptr after queueing it: the file is read and parsed on a worker (inline in pump() without workers, one model per call),
    // and pump() does the GPU uploads. Without streaming (the default, and the editor), view() is get(). A path get() already loaded is ready at once
    void setStreaming(bool on) { m_streaming = on; }
    bool streaming() const { return m_streaming; }
    const Model* view(const std::string& path);
    // Once per frame on the main thread: uploads finished models while the time spent is under budgetMs (at least one if any is ready;
    // one model's upload isn't split). Returns how many were published
    u32 pump(f64 budgetMs);
    u32 pending() const { return static_cast<u32>(m_pending.size()); }
    MeshId boxMesh(); // default box with side 1
    // Sky HDRI (scene environment hdri, path relative to assets) → renderer environment index (FrameParams::environment). On first request, reads from the cache or
    // bakes (dev build), afterwards only returns the index. 0 if empty, no renderer, or failure (gradient; warns once per path).
    // When reloadChanged sees the file changed, it rebakes on the next request (old GPU textures remain)
    u32 environment(const std::string& hdriPath);
    // Reflection probe file (.mkprobe relative to assets) → renderer probe index. Like environment, uploaded on first request and re-uploaded when changed
    u32 probe(const std::string& probePath);
    // Color grading LUT (scene environment post.lut, .cube relative to assets) → renderer LUT index (PostParams::lut). Like environment, uploaded on first request,
    // and re-uploaded when changed. 0 if empty or failed (no grading)
    u32 lut(const std::string& lutPath);
    // Probes per scene (project setting probeMaxCount; render::probes also clamps to the renderer's limit)
    void setProbeLimit(u32 count) { m_probeLimit = std::max<u32>(count, 1); }
    u32 probeLimit() const { return m_probeLimit; }

    // Asset hot reload (editor edit mode): rereads model files that were ever requested and have changed (including files that newly appeared).
    // Model addresses stay; only contents change. Returns the list of reloaded paths. On failure, keeps the previous contents.
    // Old GPU meshes aren't deleted (the renderer has no mesh deletion; they only pile up during development)
    std::vector<std::string> reloadChanged();

    // Per-kind draw settings (mealkit.project, game::modelKindSettings)
    void setKindSettings(const ModelKindSettings (&settings)[kModelKindCount]);
    const ModelKindSettings& kindSettings(ModelKind kind) const { return m_kinds[static_cast<u32>(kind)]; }

    // Picks the LOD by on-screen size. kNoMesh below the kind's cullSize (DrawList::add skips it)
    MeshId pickLod(const Model& model, Vec3 cameraPos, Vec3 position, Vec3 scale) const;

    // Terrain heightmap (path relative to assets): loaded on first request, nullptr if missing/unreadable (warns once).
    // Painting is MkRender's; a changed file is reread by reloadChanged
    Terrain* terrain(const std::string& path);
    // Builds the terrain's stale chunk meshes for this box size (first use, edits, a new size). false without a GPU or heightmap.
    // render::addTerrain calls it outside a frame and then draws terrain.meshes
    bool buildTerrainMeshes(Terrain& terrain, Vec3 size);
    // Applies a terrain object's look fields (layers model, splat map, tiling, rules): makes or updates its kMaterialTerrain material and
    // marks the chunks stale when the weights or the material change. Cheap when nothing changed (render::addTerrain calls it every draw)
    void applyTerrainLook(Terrain& terrain, const scene::TerrainFields& look);

    // Scatter layer instances (.scatter relative to assets): loaded on first request; a missing file is an empty layer (painted in MkRender)
    struct ScatterEntry {
        Scatter scatter;
    };
    ScatterEntry& scatter(const std::string& path);
    // Hash of the simulation data of the models the scene references: physics hull points, collision import settings and terrain heightmaps
    // (combined with scene.contentHash() for connection checks; visual meshes, textures and materials aren't included, so platform cooking doesn't change it).
    u64 hashModels(const scene::Scene& scene);

    static std::string resolve(const std::string& path); // path relative to assets → real file path
    static std::string assetsRoot();                     // assets folder near the repo/executable

    ~ModelCache();
    ModelCache(); // out of line with the destructor: Pending is incomplete here
    ModelCache(const ModelCache&) = delete;
    ModelCache& operator=(const ModelCache&) = delete;

private:
    struct Prepared; // the CPU half of a load (read, parse, physics triangles): no renderer calls, safe on a worker
    struct Pending;
    struct AnimationFiles; // read once per file, by whichever thread needs it first
    static void prepare(const std::string& path, Prepared& out, AnimationFiles* animations);
    void takeAnimations(Model& model); // adds the clips of model.animations
    bool finish(const std::string& path, Prepared& in, Model& out);
    bool load(const std::string& path, Model& out);
    void takeMaterials(Model& model, const std::vector<ImportMaterial>& lines); // puts its materials on the .material files of its sidecar
    struct MaterialVariant {
        std::unique_ptr<Model> model; // invalid: the model is drawn as it is
        bool smoothHull = false;      // made for an instance whose outline wants smoothed normals
    };
    void buildVariant(const std::string& path, const std::string& material, MaterialVariant& out);
    // A material instance file and the renderer material made from it (kept and updated in place when the file or its base changes)
    struct Instance {
        std::string base;   // its "base" line ("" when the file couldn't be read)
        u32 gpuIndex = 0;
        bool made = false;  // there is a renderer material
        bool surface = false;
        bool smoothHull = false; // MaterialData::outlineSmoothNormals: meshes made before that are made again
        unsigned long long time = 0;
        std::vector<std::pair<std::string, unsigned long long>> pictures; // its own and when they were written
    };
    bool readInstance(const std::string& path, Instance& out);
    bool m_streaming = false;
    std::unique_ptr<AnimationFiles> m_animations;
    std::vector<std::unique_ptr<Pending>> m_pending; // in request order
    std::unordered_map<std::string, std::unique_ptr<ScatterEntry>> m_scatters;
    std::unordered_map<std::string, std::unique_ptr<Terrain>> m_terrains; // nullptr = failed (retried when the file changes)
    ModelGpu* m_gpu = nullptr;
    struct EnvironmentEntry {
        u32 id = 0; // 0 = failed (not retried)
        unsigned long long time = 0;
    };
    std::unordered_map<std::string, EnvironmentEntry> m_environments;
    std::unordered_map<std::string, EnvironmentEntry> m_probes;
    std::unordered_map<std::string, EnvironmentEntry> m_luts;
    u32 m_probeLimit = 8;
    MeshId m_box = 0xFFFFFFFFu;
    std::unordered_map<std::string, std::unique_ptr<Model>> m_models;
    std::unordered_map<std::string, std::unordered_map<std::string, MaterialVariant>> m_variants; // material → model path
    std::unordered_map<std::string, unsigned long long> m_fileTimes;
    std::unordered_map<std::string, Instance> m_instances; // by instance file
    std::vector<const Model*> m_loading; // in takeMaterials: known, with its materials, but not in m_models yet (its .material files name it as their base)
    ModelKindSettings m_kinds[kModelKindCount] = {kDefaultKindSettings[0], kDefaultKindSettings[1], kDefaultKindSettings[2]};
};

} // namespace mealkit::asset
