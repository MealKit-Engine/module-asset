// Unit tests of the asset module, built into the engine's mealkit_tests (engine repo builds only; docs/ENGINE_MODULES.md "Tests").
//   mealkit_tests --only asset
#include <set>
#include <limits>
#include <atomic>

#include "mealkit/core/SystemRegistry.h"
#include "mealkit/core/Composition.h"
#include "mealkit/core/DetMath.h"
#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/core/Memory.h"
#include "mealkit/core/Random.h"
#include "mealkit/core/Services.h"
#include "mealkit/asset/MaterialInstance.h"
#include "mealkit/asset/Animation.h"
#include "mealkit/asset/Retarget.h"
#if MEALKIT_TEST_FRONT // front end (bug reports, audio): not in the Linux/macOS headless build
#include "mealkit/platform/ProcessPool.h"
#endif
#include <chrono>
#include <thread>
#include "mealkit/core/Zip.h"
#include "mealkit/jobs/Jobs.h"
#include "mealkit/core/Clock.h"
#include "mealkit/platform/Socket.h"
#include "mealkit/core/Reflect.h"
#include "mealkit/core/TextFormat.h"
#include "mealkit/physics/PhysicsWorld.h"
#include "mealkit/platform/Input.h"
#include "mealkit/platform/Pack.h"
#include "mealkit/platform/Paths.h"
#include "mealkit/scene/Scene.h"
#include "mealkit/scene/SceneParts.h"
#include "mealkit/sim/Commands.h"
#include "mealkit/sim/Movement.h"
#include "mealkit/sim/NavGrid.h"
#include "mealkit/sim/Pool.h"
#include "mealkit/sim/TickEvents.h"
#include "mealkit/sim/TickTimer.h"
#include "mealkit/asset/AnimIk.h"
#include "mealkit/asset/AnimStates.h"
#include "mealkit/asset/Cooked.h"
#include "mealkit/asset/ModelCollision.h"
#include "mealkit/asset/Deform.h"
#include "mealkit/asset/Fracture.h"
#include "mealkit/asset/NavMeshBake.h"
#include "mealkit/asset/RootMotion.h"
#include "mealkit/asset/SceneNavMesh.h"
#include "mealkit/sim/NavMesh.h"
#include "mealkit/asset/Cutscene.h"
#include "mealkit/render/Environment.h"
#include "mealkit/render/TextureCache.h"
#include "mealkit/render/SceneLights.h"
#include "mealkit/render/Sprites.h"
#include "mealkit/render/ModelDraw.h" // asset::ModelCache + its drawing
#include "mealkit/asset/Scatter.h"
#include "mealkit/asset/Terrain.h"
#include "mealkit/render/Culling.h"
#if MEALKIT_TEST_UI
#include "mealkit/camera/Brain.h"
#endif

#include "TestRegistry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <tuple>

using namespace mealkit;

namespace {

#if MEALKIT_ASSET_IMPORT
// Shape keys: a face without a skeleton (glTF written here), its clip, the cooked file and the blended offsets
TEST_CASE(asset, morph_targets) {
    // Two triangles per lip that meet at y = 0 with the same vertices at rest; "open" moves the lower lip down (sparse accessor, like Blender writes),
    // "smile" the upper one along z (glTF +z = MealKit -z), "nothing" is a key that moves nothing. The clip opens the mouth over a second
    std::string bin;
    const auto floats = [&](std::initializer_list<f32> v) {
        const size_t at = bin.size();
        for (f32 f : v) bin.append(reinterpret_cast<const char*>(&f), 4);
        return at;
    };
    floats({-1, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 1, 0, 0}); // 0: positions (6 vertices, 72 bytes)
    floats({0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1});    // 72: normals
    floats({0, 0, 0.5f, 0, 0, 0.5f, 0, 0, 0.5f, 0, 0, 0, 0, 0, 0, 0, 0, 0}); // 144: smile
    const u16 lower[4] = {3, 4, 5, 0};
    bin.append(reinterpret_cast<const char*>(lower), 8); // 216: open's sparse indices
    floats({0, -1, 0, 0, -1, 0, 0, -1, 0});              // 224: and values
    floats({0, 1});                                      // 260: key times
    floats({0, 0, 0, 1, 0, 0});                          // 268: weights (open, smile, nothing) per key, 24 bytes
    const std::string gltf =
        R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"scale":[2,2,2]}],
"buffers":[{"uri":"face.bin","byteLength":292}],
"bufferViews":[{"buffer":0,"byteLength":292},{"buffer":0,"byteOffset":216,"byteLength":6},{"buffer":0,"byteOffset":224,"byteLength":36}],
"accessors":[{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
{"bufferView":0,"byteOffset":72,"componentType":5126,"count":6,"type":"VEC3"},
{"bufferView":0,"byteOffset":144,"componentType":5126,"count":6,"type":"VEC3"},
{"componentType":5126,"count":6,"type":"VEC3","sparse":{"count":3,"indices":{"bufferView":1,"componentType":5123},"values":{"bufferView":2}}},
{"componentType":5126,"count":6,"type":"VEC3"},
{"bufferView":0,"byteOffset":260,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
{"bufferView":0,"byteOffset":268,"componentType":5126,"count":6,"type":"SCALAR"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"targets":[{"POSITION":3},{"POSITION":2},{"POSITION":4}]}],
"weights":[0,0.25,0],"extras":{"targetNames":["open","smile","nothing"]}}],
"animations":[{"name":"talk","samplers":[{"input":5,"output":6}],"channels":[{"sampler":0,"target":{"node":0,"path":"weights"}}]}]})";
    const std::string dir = executableDirectory() + "/test_morphs";
    TEST_CHECK(createDirectories(dir) && writeTextFile(dir + "/face.gltf", gltf) && writeTextFile(dir + "/face.bin", bin));
    asset::CookedModel cooked, back;
    std::string error;
    TEST_CHECK(asset::importModel(dir + "/face.gltf", cooked, nullptr, error));
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), back, error));
    TEST_CHECK(back.morphs.size() == 2 && back.morphs[0].name == "open" && back.morphs[1].name == "smile" && back.morphs[1].rest == 0.25f);
    TEST_CHECK(back.movedVertices == 6 && back.lods.size() == 1 && back.lods[0].vertices.size() == 6); // the lips' shared corners stay apart
    TEST_CHECK(back.clips.size() == 1 && back.clips[0].frames == 31 && back.clips[0].morphs.size() == 62);
    if (back.morphs.size() != 2 || back.clips.empty()) return;
    std::vector<f32> weights;
    asset::sampleMorphs(back.clips[0], 2, 0.5f, false, weights);
    TEST_CHECK(weights.size() == 2 && std::abs(weights[0] - 0.5f) < 1e-3f && weights[1] == 0.0f);

    asset::Model model;
    model.morphs = back.morphs;
    model.movedVertices = back.movedVertices;
    asset::restMorphs(model.morphs, weights);
    TEST_CHECK(weights[0] == 0.0f && weights[1] == 0.25f);
    TEST_CHECK(asset::setMorph(model.morphs, weights, "open", 0.5f) && !asset::setMorph(model.morphs, weights, "ears", 1.0f));
    asset::DeformState state;
    asset::DeformInput in;
    in.weights = &weights;
    TEST_CHECK(asset::deform(model, state, in) && !state.hadPrevious);
    u32 upper = 0, under = 0;
    for (size_t i = 0; i < 6; ++i) { // the node's scale of 2 is in the offsets
        const Vec3 o = state.offsets[i].position;
        if (std::abs(o.z + 0.25f) < 1e-5f && o.y == 0.0f) ++upper;
        if (std::abs(o.y + 1.0f) < 1e-5f && o.z == 0.0f) ++under;
    }
    TEST_CHECK(upper == 3 && under == 3);
    weights = {0.0f, 0.0f};
    in.seconds = 0.1;
    TEST_CHECK(asset::deform(model, state, in) && state.hadPrevious); // back to rest: drawn once more for its velocity
    in.seconds = 0.2;
    TEST_CHECK(!asset::deform(model, state, in));
    f32 most = 0.0f, least = 1.0f;
    u32 blinks = 0;
    for (int i = 0; i < 6000; ++i) {
        const f32 b = asset::blinkWeight(i * 0.01, 5), t = asset::talkWeight(i * 0.01, 5);
        most = std::max({most, b, t}), least = std::min({least, b, t});
        blinks += b > 0.0f && asset::blinkWeight((i - 1) * 0.01, 5) == 0.0f ? 1 : 0;
    }
    TEST_CHECK(least >= 0.0f && most <= 1.0f && blinks >= 14 && blinks <= 16); // one in each 4 s of a minute
}

// A mouth's shape goes into the keys a face has: five vowels, a jaw with lips, or one that opens
TEST_CASE(asset, mouth_shapes) {
    const auto face = [](std::initializer_list<const char*> names) {
        std::vector<asset::MorphTarget> targets;
        for (const char* n : names) targets.push_back({n, 0.0f, {}});
        return targets;
    };
    const asset::MouthShape m{0.8f, 0.1f, 0.0f, 0.2f, 0.0f, 0.5f};
    std::vector<f32> w;
    TEST_CHECK(asset::setMouth(face({"blink", "oh", "ee", "ou", "ih", "aa"}), w, m));
    TEST_CHECK(w.size() == 6 && w[0] == 0.0f && w[1] == 0.5f && w[2] == 0.0f && w[3] == 0.2f && w[5] == 0.1f);
    w.clear();
    TEST_CHECK(asset::setMouth(face({"viseme_aa", "viseme_O"}), w, m) && w[0] == 0.1f && w[1] == 0.5f);
    w.clear();
    TEST_CHECK(asset::setMouth(face({"jawOpen", "mouthFunnel", "mouthPucker"}), w, m) && w[0] > 0.2f && w[0] < 0.6f && w[1] > w[2] && w[2] > 0.0f);
    w.clear();
    TEST_CHECK(asset::setMouth(face({"smile", "mouthOpen"}), w, m) && w[0] == 0.0f && w[1] > 0.4f && w[1] < 0.8f);
    struct Other { // audio's
        f32 open = 0.6f, a = 0.0f, i = 0.0f, u = 0.0f, e = 0.0f, o = 0.0f;
    };
    TEST_CHECK(asset::setMouth(face({"mouthOpen"}), w, Other{}) && w[0] == 0.6f); // no vowel known: how far alone
    TEST_CHECK(!asset::setMouth(face({"smile"}), w, m));
    f32 used[5] = {};
    for (int n = 0; n < 600; ++n) {
        const asset::MouthShape t = asset::talkShape(n * 0.05, 3);
        TEST_CHECK(t.open == asset::talkWeight(n * 0.05, 3) && std::abs(t.a + t.i + t.u + t.e + t.o - t.open) < 1e-6f);
        used[0] += t.a, used[1] += t.i, used[2] += t.u, used[3] += t.e, used[4] += t.o;
    }
    for (f32 u : used) TEST_CHECK(u > 1.0f);
}

// A model that breaks: two halves of a box marked as pieces, with and without the whole box beside them. The pieces stay out of the whole mesh,
// survive cooking, load with their materials, and become the shape the simulation breaks
TEST_CASE(asset, model_pieces) {
    std::string bin;
    const auto put = [&](const void* data, size_t bytes) { bin.append(static_cast<const char*>(data), bytes); };
    const f32 corners[24] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1}; // a 1 m cube at 0..1
    const u16 faces[36] = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
    put(corners, sizeof(corners));
    put(faces, sizeof(faces));
    const auto gltf = [](const char* nodes, const char* roots) {
        return std::string(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":)") + roots + R"(}],"nodes":)" + nodes + R"(,
"buffers":[{"uri":"cube.bin","byteLength":168}],
"bufferViews":[{"buffer":0,"byteLength":96},{"buffer":0,"byteOffset":96,"byteLength":72}],
"accessors":[{"bufferView":0,"componentType":5126,"count":8,"type":"VEC3","min":[0,0,0],"max":[1,1,1]},
{"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}],
"materials":[{"name":"skin"},{"name":"core","pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]}}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]},{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":1}]}]})";
    };
    const std::string dir = executableDirectory() + "/test_pieces";
    TEST_CHECK(createDirectories(dir + "/assets/models") && writeTextFile(dir + "/cube.bin", bin));
    TEST_CHECK(writeTextFile(dir + "/both.gltf", gltf(R"([{"mesh":0,"scale":[2,1,1]},{"name":"left","mesh":1,"extras":{"mealkit_piece": 1}},
{"name":"right","translation":[1,0,0],"extras":{"other":2,"mealkit_piece":true},"children":[3]},{"mesh":1},{"mesh":0,"extras":{"mealkit_piece":0},"translation":[0,5,0]}])",
                                                      "[0,1,2,4]")));
    TEST_CHECK(writeTextFile(dir + "/alone.gltf", gltf(R"([{"mesh":0,"extras":{"mealkit_piece":1}},{"mesh":1,"translation":[1,0,0],"extras":{"mealkit_piece":1}}])", "[0,1]")));
    asset::CookedModel both, alone, back;
    std::string error;
    TEST_CHECK(asset::importModel(dir + "/both.gltf", both, nullptr, error) && asset::importModel(dir + "/alone.gltf", alone, nullptr, error));
    TEST_CHECK(both.pieces.size() == 2 && alone.pieces.size() == 2);
    TEST_CHECK(both.lods[0].indices.size() == 72 && alone.lods[0].indices.size() == 72); // the box and the node that says 0; both pieces together
    const std::string bytes = asset::writeCookedModel(both);
    TEST_CHECK(asset::readCookedModel(bytes, back, error) && back.pieces.size() == 2);
    if (back.pieces.size() != 2) return;
    TEST_CHECK(back.pieces[0].name == "left" && back.pieces[1].name == "right" && back.pieces[1].mesh.indices == both.pieces[1].mesh.indices);
    TEST_CHECK(back.pieces[0].center.x == 0.5f && back.pieces[1].center.x == 1.5f && std::abs(back.pieces[1].volume - 1.0f) < 1e-5f);
    TEST_CHECK(back.pieces[1].hullPoints.size() == 8 && std::abs(back.pieces[1].hullPoints[0].x) == 0.5f);

    PackWriter w;
    w.add(std::string("assets/models/pieces.glb") + asset::kCookedModelSuffix, bytes);
    TEST_CHECK(w.write(dir + "/p.pak", error) && mountPack(dir + "/p.pak", error));
    {
        asset::ModelCache models;
        const asset::Model* m = models.get("models/pieces.glb");
        TEST_CHECK(m && m->pieces.size() == 2 && m->pieces[1].triangles == 12);
        if (m) {
            const sim::BreakShape shape = asset::breakShape(*m);
            TEST_CHECK(shape.pieces.size() == 2 && shape.hull.size() == m->hullPoints.size() && shape.pieces[1].points.size() == 8);
            TEST_CHECK(shape.pieces[0].center.x == 0.5f && shape.pieces[0].volume == m->pieces[0].volume);
        }
    }
    unmountPacks();
    removeFile(dir + "/p.pak");
}

namespace {
// Keeps the materials each uploaded mesh's vertices are on
struct RecordingGpu final : asset::ModelGpu {
    std::vector<std::set<u16>> meshes;
    std::vector<asset::MaterialData> data{{}}; // by material index
    std::vector<std::string> pictures;
    u32 materials = 0;
    asset::MeshId createMesh(const asset::MeshData& mesh) override {
        std::set<u16> used;
        for (const asset::Vertex& v : mesh.vertices) used.insert(v.material);
        meshes.push_back(used);
        return static_cast<asset::MeshId>(meshes.size() - 1);
    }
    void replaceMesh(asset::MeshId, const asset::MeshData&) override {}
    u32 createMaterial(const asset::MaterialData& m) override { return data.push_back(m), ++materials; }
    void updateMaterial(u32 index, const asset::MaterialData& m) override { data[index] = m; }
    u32 pictureTexture(const std::string& path, asset::TextureUsage) override { return pictures.push_back(path), static_cast<u32>(pictures.size()); }
    u32 createTexture(const asset::CompressedTexture&) override { return asset::kNoTexture; }
    asset::TextureCompressor textureCompressor() const override { return nullptr; }
    u32 createEnvironment(const std::string&, std::string&) override { return 0; }
    u32 createProbe(const std::string&, std::string&) override { return 0; }
    u32 createLut(const std::string&, std::string&) override { return 0; }
};
} // namespace

// A model drawn with one material of another file (the object's material field): every vertex on it, the model itself unchanged
TEST_CASE(asset, material_variant) {
    const std::string dir = executableDirectory() + "/test_material";
    const f32 corners[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    TEST_CHECK(createDirectories(dir) && writeTextFile(dir + "/tri.bin", std::string(reinterpret_cast<const char*>(corners), sizeof(corners))));
    const auto gltf = [](const char* materials, int primitives) {
        std::string prims = R"({"attributes":{"POSITION":0},"material":0})";
        if (primitives == 2) prims += R"(,{"attributes":{"POSITION":0},"material":1})";
        return std::string(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"buffers":[{"uri":"tri.bin","byteLength":36}],
"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
"materials":)") + materials + R"(,"meshes":[{"primitives":[)" + prims + "]}]}";
    };
    const std::string model = dir + "/two.gltf", paint = dir + "/paint.gltf";
    TEST_CHECK(writeTextFile(model, gltf(R"([{"name":"a"},{"name":"b"}])", 2)) && writeTextFile(paint, gltf(R"([{"name":"red #2"}])", 1)));

    asset::ModelCache headless;
    TEST_CHECK(headless.withMaterial(model, paint + "#red #2") == headless.get(model));

    RecordingGpu gpu;
    asset::ModelCache models;
    models.setGpu(&gpu);
    const asset::Model* base = models.get(model);
    TEST_CHECK(base && gpu.meshes[base->lods[0]].size() == 2);
    if (!base) return;
    TEST_CHECK(models.withMaterial(model, "") == base && models.withMaterial(model, "nonsense") == base);
    TEST_CHECK(models.withMaterial(model, paint + "#blue") == base);

    const asset::Model* red = models.withMaterial(model, paint + "#red #2");
    const asset::Model* source = models.get(paint);
    TEST_CHECK(red && source && red != base && red->lodCount == base->lodCount);
    if (!red || !source || red == base) return;
    const std::set<u16> only{static_cast<u16>(source->materialInfo[0].gpuIndex)};
    for (u32 i = 0; i < red->lodCount; ++i) TEST_CHECK(gpu.meshes[red->lods[i]] == only);
    TEST_CHECK(gpu.meshes[base->lods[0]].size() == 2 && models.withMaterial(model, paint + "#red #2") == red);

    // A reread material file: the same variant, on the new material
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    TEST_CHECK(writeTextFile(paint, gltf(R"([{"name":"red #2","doubleSided":true}])", 1)));
    TEST_CHECK(models.reloadChanged().size() == 1);
    const std::set<u16> again{static_cast<u16>(models.get(paint)->materialInfo[0].gpuIndex)};
    TEST_CHECK(again != only && models.withMaterial(model, paint + "#red #2") == red && gpu.meshes[red->lods[0]] == again);
}

// A material instance file's toon look and outline, and changes of it while it is in use
TEST_CASE(asset, material_instance_toon) {
    const std::string dir = executableDirectory() + "/test_instance";
    const f32 corners[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const std::string model = dir + "/tri.gltf", red = dir + "/red.material", picture = dir + "/shade.png";
    TEST_CHECK(createDirectories(dir) && writeTextFile(dir + "/tri.bin", std::string(reinterpret_cast<const char*>(corners), sizeof(corners))));
    TEST_CHECK(writeTextFile(model, R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"buffers":[{"uri":"tri.bin","byteLength":36}],
"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
"materials":[{"name":"a","extras":{"mealkit_toon":0.25}}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}]})"));
    const std::string head = "@format material 1\nbase " + model + "#a\n";
    TEST_CHECK(writeTextFile(red, head + "shadeColor 0.5 0 0\nshadeMultiplyTexture textures/shade.png\n"));
    RecordingGpu gpu;
    asset::ModelCache models;
    models.setGpu(&gpu);
    const asset::Model* base = models.get(model);
    const asset::Model* out = models.withMaterial(model, red);
    TEST_CHECK(base && out && out != base);
    if (!base || !out || out == base) return;
    const u32 index = *gpu.meshes[out->lods[0]].begin();
    TEST_CHECK((gpu.data[index].features & asset::kMaterialToon) && gpu.data[index].shadingToony == 0.25f && gpu.data[index].shadeColor[0] == 0.5f);
    TEST_CHECK(gpu.pictures == std::vector<std::string>{"textures/shade.png"} && gpu.data[index].shadeMultiplyTexture == 1);
    // A color changes the material in place; an outline with smoothed normals needs the meshes made again, once
    const auto rewrite = [&](const std::string& lines) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return writeTextFile(red, head + lines) && models.reloadChanged().size() == 1;
    };
    asset::MeshId mesh = out->lods[0];
    TEST_CHECK(rewrite("shadeColor 0 1 0\nshadeMultiplyTexture none\n") && out->lods[0] == mesh && gpu.data[index].shadeColor[1] == 1.0f && gpu.data[index].shadeMultiplyTexture == asset::kNoTexture);
    TEST_CHECK(rewrite("outlineWidthMode screenCoordinates\noutlineWidth 0.002\noutlineSmoothNormals 1\n") && out->lods[0] != mesh && out == models.withMaterial(model, red));
    TEST_CHECK((gpu.data[index].features & asset::kMaterialOutline) && gpu.data[index].outlineWidthMode == asset::kOutlineScreen && gpu.data[index].outlineWidth == 0.002f);
    mesh = out->lods[0];
    TEST_CHECK(rewrite("outlineWidthMode worldCoordinates\noutlineSmoothNormals 1\n") && out->lods[0] == mesh && gpu.data[index].outlineWidthMode == asset::kOutlineWorld);
    // Only the picture changes
    TEST_CHECK(writeTextFile(picture, "a") && rewrite("shadeMultiplyTexture " + std::string("textures/shade.png") + "\n"));
    TEST_CHECK(models.reloadChanged().empty());
}

// "material" lines of a model's .import file: one of its materials on a .material file, the others its own
TEST_CASE(asset, material_for_one) {
    std::vector<std::string> problems;
    const auto lines = asset::readImportOptions("@format import 1\nmaterial materials/face.material N00_Face  00 (x)\nmaterial face.glb a\nmaterial ../face.material a\nmaterial materials/a.material\n", "x", problems).materials;
    TEST_CHECK(lines.size() == 1 && lines[0].file == "materials/face.material" && lines[0].name == "N00_Face  00 (x)" && problems.size() == 3);

    const std::string dir = executableDirectory() + "/test_material_one", assets = dir + "/assets/";
    const f32 corners[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    TEST_CHECK(createDirectories(assets + "models") && createDirectories(assets + "materials") && writeTextFile(assets + "models/tri.bin", std::string(reinterpret_cast<const char*>(corners), sizeof(corners))));
    const auto gltf = [&](const std::string& name, const std::string& first) {
        return writeTextFile(assets + "models/" + name, R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"buffers":[{"uri":"tri.bin","byteLength":36}],
"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
"materials":[)" + first + R"(,{"name":"hair"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0},{"attributes":{"POSITION":0},"material":1}]}]})");
    };
    const std::string face = assets + "materials/face.material", other = assets + "materials/other.material";
    const auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); };
    TEST_CHECK(gltf("one.gltf", R"({"name":"face","extras":{"mealkit_toon":0.25}})") && gltf("two.gltf", R"({"name":"face"})"));
    // Each of the two models is the base of the other's file
    TEST_CHECK(writeTextFile(assets + "models/one.gltf.import", "@format import 1\nmaterial materials/face.material face\nmaterial materials/gone.material hair\nmaterial materials/other.material nobody\n"));
    TEST_CHECK(writeTextFile(assets + "models/two.gltf.import", "@format import 1\nmaterial materials/face.material face\nmaterial materials/other.material hair\n"));
    TEST_CHECK(writeTextFile(face, "@format material 1\nbase models/one.gltf#face\nfaceShadowTexture textures/face.png\n") && writeTextFile(other, "@format material 1\nbase models/two.gltf#hair\nroughness 0.25\n"));
    removeFile(assets + "materials/gone.material");
    const std::string project = projectRoot();
    setProjectRoot(dir);
    {
        asset::ModelCache headless;
        const asset::Model* m = headless.get("models/one.gltf");
        TEST_CHECK(m && m->materialInfo[0].instance == "materials/face.material" && m->materialInfo[1].gpuIndex == 0);
        RecordingGpu gpu;
        asset::ModelCache models;
        models.setGpu(&gpu);
        const asset::Model* two = models.get("models/two.gltf"); // loads one.gltf on the way
        const asset::Model* one = models.get("models/one.gltf");
        TEST_CHECK(one && two);
        if (!one || !two) return setProjectRoot(project);
        const u32 drawn = one->materialInfo[0].gpuIndex, hair = one->materialInfo[1].gpuIndex;
        TEST_CHECK(gpu.meshes[one->lods[0]] == (std::set<u16>{static_cast<u16>(drawn), static_cast<u16>(hair)}));
        TEST_CHECK(gpu.data[drawn].faceShadowTexture != asset::kNoTexture && gpu.data[drawn].shadingToony == 0.25f && gpu.data[hair].faceShadowTexture == asset::kNoTexture && one->materialInfo[0].data.faceShadowTexture == asset::kNoTexture);
        TEST_CHECK(two->materialInfo[0].gpuIndex == drawn && gpu.data[two->materialInfo[1].gpuIndex].roughness == 0.25f);
        // All of it on one material: what the object says wins
        const asset::Model* all = models.withMaterial("models/one.gltf", "materials/other.material");
        TEST_CHECK(all && gpu.meshes[all->lods[0]] == std::set<u16>{static_cast<u16>(two->materialInfo[1].gpuIndex)});
        TEST_CHECK(models.reloadChanged().empty());

        // A changed file reaches both in place; smoothed outlines need their meshes again, a file that appears too
        const asset::MeshId before = one->lods[0];
        wait();
        TEST_CHECK(writeTextFile(face, "@format material 1\nbase models/one.gltf#face\nroughness 0.5\n") && models.reloadChanged() == std::vector<std::string>{"materials/face.material"});
        TEST_CHECK(one->lods[0] == before && gpu.data[drawn].roughness == 0.5f && gpu.data[drawn].faceShadowTexture == asset::kNoTexture);
        wait();
        TEST_CHECK(writeTextFile(face, "@format material 1\nbase models/one.gltf#face\noutlineWidthMode screenCoordinates\noutlineSmoothNormals 1\n") && models.reloadChanged().size() == 3);
        TEST_CHECK(one->lods[0] != before && one->materialInfo[0].gpuIndex == drawn && models.reloadChanged().empty());
        TEST_CHECK(writeTextFile(assets + "materials/gone.material", "@format material 1\nbase models/one.gltf#hair\nmetallic 1\n") && models.reloadChanged().size() == 2);
        TEST_CHECK(gpu.data[one->materialInfo[1].gpuIndex].metallic == 1.0f && gpu.meshes[one->lods[0]].count(static_cast<u16>(one->materialInfo[1].gpuIndex)) == 1);
        // The model itself changes: the file starts from its new values, on the same renderer material
        wait();
        TEST_CHECK(gltf("one.gltf", R"({"name":"face","extras":{"mealkit_toon":0.75}})"));
        models.reloadChanged();
        TEST_CHECK(one->materialInfo[0].gpuIndex == drawn && gpu.data[drawn].shadingToony == 0.75f && gpu.meshes[one->lods[0]].count(static_cast<u16>(drawn)) == 1);
        // Without the lines: its own again
        wait();
        removeFile(assets + "models/one.gltf.import");
        models.reloadChanged();
        TEST_CHECK(one->materialInfo[0].instance.empty() && one->materialInfo[0].gpuIndex != drawn);
    }
    setProjectRoot(project);
    // Cooked, with and without attach points before them; without lines the bytes are as they were
    asset::CookedModel cooked, back;
    std::string error;
    TEST_CHECK(asset::importModel(assets + "models/two.gltf", cooked, nullptr, error) && cooked.instances.size() == 2);
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), back, error) && back.instances.size() == 2 && back.instances[1].name == "hair" && back.instances[1].file == "materials/other.material" && back.attachPoints.empty());
    cooked.attachPoints.push_back({"hand", "-", {}, {}});
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), back, error) && back.instances.size() == 2 && back.attachPoints.size() == 1 && back.effects.empty());
    const std::string with = asset::writeCookedModel(cooked);
    TEST_CHECK(!asset::readCookedModel(std::string_view(with).substr(0, with.size() - 3), back, error));
}

TEST_CASE(asset, material_instance_text) {
    asset::MaterialInstance m;
    std::string error;
    TEST_CHECK(asset::parseMaterialInstance("@format material 1\r\nbase a.glb#red #2\nbaseColor 1 0 0 1\nroughness 0.25\n", m, error));
    TEST_CHECK(m.base == "a.glb#red #2" && m.baseColor && m.roughness && !m.metallic && !m.emissive);
    asset::MaterialData d;
    d.metallic = 0.5f;
    asset::applyMaterialInstance(m, d);
    TEST_CHECK(d.baseColor[1] == 0.0f && d.roughness == 0.25f && d.metallic == 0.5f);
    TEST_CHECK(!asset::parseMaterialInstance("base a.glb#red\n", m, error) && !asset::parseMaterialInstance("@format material 1\n", m, error));
    // Toon look and outline: every line, as MkRender writes them
    const std::string head = "@format material 1\nbase a.glb#red\n";
    TEST_CHECK(asset::parseMaterialInstance(head + "toon 1\noutlineSmoothNormals 1\noutlineWidthMode screenCoordinates\nshadeColor 0.6 0.3 0.4\noutlineColor 0.1 0 0.2\nshadingShift -0.1\n"
                                            "shadingToony 0.8\nshadingShiftTextureScale 2\ngiEqualization 0.7\nreceiveShadow 0.5\noutlineWidth 0.002\noutlineLightingMix 0.25\n"
                                            "shadeMultiplyTexture textures/shade.png\nshadingShiftTexture none\nshadingRampTexture textures/a ramp.png\noutlineWidthMultiplyTexture textures/w.png\n", m, error));
    asset::MaterialData t;
    asset::applyMaterialInstance(m, t);
    TEST_CHECK(t.features == (asset::kMaterialToon | asset::kMaterialOutline) && t.outlineWidthMode == asset::kOutlineScreen && t.outlineSmoothNormals == 1 && t.shadeColor[2] == 0.4f && t.outlineColor[2] == 0.2f);
    TEST_CHECK(t.shadingShift == -0.1f && t.shadingToony == 0.8f && t.shadingShiftTextureScale == 2.0f && t.giEqualization == 0.7f && t.receiveShadow == 0.5f && t.outlineWidth == 0.002f && t.outlineLightingMix == 0.25f);
    TEST_CHECK(m.shadeMultiplyTexture == "textures/shade.png" && m.shadingShiftTexture == "" && m.shadingRampTexture == "textures/a ramp.png" && m.outlineWidthMultiplyTexture);
    TEST_CHECK(asset::parseMaterialInstance(head + "matcapColor 0.5 1 1\nparametricRimColor 0 0.5 0\nhairHighlightColor 0.25 0.25 0.5\nparametricRimFresnelPower 3\nparametricRimLift -0.25\nrimLightingMix 0.5\n"
                                            "hairHighlightPosition 0.5\nhairHighlightWidth 0.25\nhairHighlightSoftness 0\nhairHighlightShiftTextureScale -0.5\nfaceShadowCenter 0.25\nmatcapTexture textures/ball.png\nrimMultiplyTexture none\n"
                                            "hairHighlightTexture textures/ring.png\nhairHighlightShiftTexture textures/strands.png\nfaceShadowTexture textures/face.png\n", m, error));
    asset::MaterialData shine;
    asset::applyMaterialInstance(m, shine);
    TEST_CHECK(shine.features == 0 && shine.matcapColor[0] == 0.5f && shine.parametricRimColor[1] == 0.5f && shine.parametricRimFresnelPower == 3.0f && shine.parametricRimLift == -0.25f && shine.rimLightingMix == 0.5f);
    TEST_CHECK(shine.hairHighlightColor[2] == 0.5f && shine.hairHighlightPosition == 0.5f && shine.hairHighlightWidth == 0.25f && shine.hairHighlightSoftness == 0.0f && shine.hairHighlightShiftTextureScale == -0.5f && shine.faceShadowCenter == 0.25f);
    TEST_CHECK(m.matcapTexture == "textures/ball.png" && m.rimMultiplyTexture == "" && m.hairHighlightTexture && m.hairHighlightShiftTexture && m.faceShadowTexture == "textures/face.png");
    TEST_CHECK(asset::parseMaterialInstance(head + "toon 0\noutlineWidthMode none\n", m, error));
    asset::applyMaterialInstance(m, t);
    TEST_CHECK(t.features == 0 && t.shadingToony == 0.8f);
    for (const char* bad : {"toon yes\n", "outlineWidthMode thick\n", "shadeColor 1 1\n", "shadingShift\n", "shadingRampTexture ../ramp.png\n"})
        TEST_CHECK(!asset::parseMaterialInstance(head + bad, m, error));
}

// Import settings (<model>.import): parsing, the content hash, cooking and the bodies made from them
TEST_CASE(asset, model_collision) {
    const std::string dir = executableDirectory() + "/test_collision";
    const std::string file = dir + "/assets/models/box.gltf", sidecar = file + asset::kImportSuffix;
    std::string bin;
    const auto put = [&](const void* data, size_t bytes) { bin.append(static_cast<const char*>(data), bytes); };
    const f32 corners[24] = {0, 0, 0, 2, 0, 0, 0, 1, 0, 2, 1, 0, 0, 0, 1, 2, 0, 1, 0, 1, 1, 2, 1, 1}; // glTF 2 x 1 x 1 from the origin
    const u16 faces[36] = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
    put(corners, sizeof(corners));
    put(faces, sizeof(faces));
    TEST_CHECK(createDirectories(dir + "/assets/models") && writeTextFile(dir + "/assets/models/box.bin", bin));
    TEST_CHECK(writeTextFile(file, R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
"buffers":[{"uri":"box.bin","byteLength":168}],
"bufferViews":[{"buffer":0,"byteLength":96},{"buffer":0,"byteOffset":96,"byteLength":72}],
"accessors":[{"bufferView":0,"componentType":5126,"count":8,"type":"VEC3","min":[0,0,0],"max":[2,1,1]},
{"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})"));
    removeFile(sidecar);

    // Parsing
    std::vector<std::string> problems;
    const Vec3 lo{0, 0, -1}, hi{2, 1, 0};
    const auto read = [&](const char* text) {
        problems.clear();
        return asset::readModelCollision(text, "x.import", lo, hi, problems);
    };
    TEST_CHECK(read("").kind == asset::CollisionKind::Hull && problems.empty());
    TEST_CHECK(read("@format import 1\r\ncollision mesh\r\n").kind == asset::CollisionKind::Mesh && problems.empty());
    TEST_CHECK(read("collision none\n").primitives.empty() && problems.empty());
    asset::ModelCollision c = read("@format import 1\ncollision box\n");
    TEST_CHECK(c.primitives.size() == 1 && c.primitives[0].center.x == 1.0f && c.primitives[0].center.z == -0.5f && c.primitives[0].size.x == 1.0f);
    c = read("collision sphere\n");
    TEST_CHECK(c.primitives.size() == 1 && c.primitives[0].type == asset::CollisionPrimitiveType::Sphere && c.primitives[0].size.x == 1.0f);
    c = read("collision capsule\n");
    TEST_CHECK(c.primitives.size() == 1 && c.primitives[0].size.x == 1.0f && c.primitives[0].size.y == 0.0f);
    c = read("@format import 1\ncollision none\nbox 1 2 3 2 4 6 0 90 0\nsphere 0 0 0 0.5\ncapsule 0 1 0 0.25 2\n");
    TEST_CHECK(problems.empty() && c.kind == asset::CollisionKind::Shapes && c.primitives.size() == 3);
    if (c.primitives.size() == 3)
        TEST_CHECK(c.primitives[0].size.y == 2.0f && std::abs(c.primitives[0].rotation.y - 0.70710677f) < 1e-6f &&
                   c.primitives[2].size.y == 0.75f);
    c = read("collision cube\nbox 1 2 3 0 1 1\nsphere 1 2 3\nsphere 0 0 0 nan\nlater 5\n");
    TEST_CHECK(c.kind == asset::CollisionKind::Hull && c.primitives.empty() && problems.size() == 5);

    // The hash, and what is loaded
    const std::string root = dir + "/assets/models/box.gltf";
    scene::Scene scene;
    scene::Entity e;
    e.type = scene::kTypeSolid;
    e.model = root;
    scene.entities.push_back(e);
    u64 hash = 0;
    const auto load = [&](const char* text) {
        if (text) TEST_CHECK(writeTextFile(sidecar, text));
        else removeFile(sidecar);
        asset::ModelCache models;
        hash = models.hashModels(scene);
        const asset::Model* m = models.get(root);
        TEST_CHECK(m);
        return m ? *m : asset::Model{};
    };
    const asset::Model plain = load(nullptr);
    const u64 base = hash;
    {
        Hasher h; // without settings: what was hashed before there were any
        h.add(static_cast<u64>(plain.hullPoints.size()));
        h.bytes(plain.hullPoints.data(), plain.hullPoints.size() * sizeof(Vec3));
        h.add(static_cast<u64>(plain.collisionTriangles.size()));
        h.bytes(plain.collisionTriangles.data(), plain.collisionTriangles.size() * sizeof(Vec3));
        TEST_CHECK(base == h.value && plain.collision.kind == asset::CollisionKind::Hull);
    }
    load("@format import 1\ncollision hull\n");
    TEST_CHECK(hash == base);
    std::vector<u64> seen{base};
    for (const char* text : {"collision box\n", "collision sphere\n", "collision capsule\n", "collision mesh\n", "collision none\n",
                             "box 0 0 0 1 1 1\n", "box 0 0 0 1 1 1.5\n"}) {
        load(text);
        TEST_CHECK(std::find(seen.begin(), seen.end(), hash) == seen.end());
        seen.push_back(hash);
    }

    // Cooked: the pack has no sidecar
    TEST_CHECK(writeTextFile(sidecar, "collision capsule\n"));
    asset::CookedModel cooked, back;
    std::string error;
    TEST_CHECK(asset::importModel(file, cooked, nullptr, error) && asset::readCookedModel(asset::writeCookedModel(cooked), back, error));
    TEST_CHECK(back.collision.kind == asset::CollisionKind::Capsule && back.collision.primitives.size() == 1 &&
               std::memcmp(back.collision.primitives.data(), cooked.collision.primitives.data(), sizeof(asset::CollisionPrimitive)) == 0);
    // A changed or new sidecar is read again while the editor runs
    {
        removeFile(sidecar);
        asset::ModelCache models;
        TEST_CHECK(models.get(root) && models.reloadChanged().empty());
        TEST_CHECK(writeTextFile(sidecar, "collision none\n"));
        TEST_CHECK(models.reloadChanged().size() == 1 && models.get(root)->collision.kind == asset::CollisionKind::None);
    }

    // Import lines: a scale changes every length, the bounds with it
    problems.clear();
    TEST_CHECK(asset::readImportOptions("scale 2\nlods off\ntexturesize 512\n", "x.import", problems).textureSize == 512 && problems.empty());
    problems.clear();
    TEST_CHECK(asset::readImportOptions("scale 0\nlods maybe\n", "x.import", problems).isDefault() && problems.size() == 2);
    TEST_CHECK(writeTextFile(sidecar, "scale 2\ncollision box\n"));
    TEST_CHECK(asset::importModel(file, cooked, nullptr, error) && cooked.boundsMax.x == 2.0f * plain.boundsMax.x &&
               cooked.collision.primitives.size() == 1 && cooked.collision.primitives[0].size.x == 2.0f);
    removeFile(sidecar);

    // Attach points: read, cooked, and placed on a joint
    TEST_CHECK(writeTextFile(sidecar, "attach grip 1 0 0 0 0 0 right hand\n"));
    asset::CookedModel held, loaded;
    TEST_CHECK(asset::importModel(file, held, nullptr, error) && asset::readCookedModel(asset::writeCookedModel(held), loaded, error));
    TEST_CHECK(loaded.attachPoints.size() == 1 && loaded.attachPoints[0].joint == "right hand" && loaded.attachPoints[0].position.x == 1.0f);
    {
        asset::Skeleton skeleton;
        skeleton.joints.resize(1);
        skeleton.joints[0].name = "right hand";
        skeleton.joints[0].rest.translation = {0.0f, 2.0f, 0.0f};
        Vec3 at;
        Quat turned;
        TEST_CHECK(!loaded.attachPoints.empty() &&
                   asset::attachPlace(skeleton, {}, loaded.attachPoints[0], {0, 0, 5}, {}, {1, 1, 1}, at, turned) && at.x == 1.0f && at.y == 2.0f &&
                   at.z == 5.0f);
    }
    removeFile(sidecar);

    // Bodies. The model is 2 x 1 x 1 m with its corner at the origin (z mirrored by the import)
    physics::PhysicsWorld world;
    TEST_CHECK(world.init(256, 1));
    const auto near3 = [](Vec3 a, Vec3 b) { return length(a - b) < 0.08f; };
    const auto body = [&](const char* text, Vec3 scale, Vec3 wantLo, Vec3 wantHi, physics::Motion motion = physics::Motion::Static) {
        const asset::Model m = load(text);
        physics::BodyDesc d;
        d.motion = motion;
        d.position = {10.0f, 0.0f, 0.0f};
        const physics::BodyId id = asset::createModelBody(world, &m, scale, d);
        TEST_CHECK(id != physics::kInvalidBody);
        if (id == physics::kInvalidBody) return;
        TEST_CHECK(near3(world.position(id), d.position)); // the model's origin, whatever the shape
        Vec3 min, max;
        world.bounds(id, min, max);
        TEST_CHECK(near3(min - d.position, wantLo) && near3(max - d.position, wantHi));
        world.destroy(id);
    };
    const Vec3 one{1, 1, 1}, big{2, 3, 4};
    for (const char* text : {static_cast<const char*>(nullptr), "collision box\n", "collision mesh\n"}) {
        body(text, one, {0, 0, -1}, {2, 1, 0});
        body(text, big, {0, 0, -4}, {4, 3, 0});
    }
    body("collision sphere\n", one, {0, -0.5f, -1.5f}, {2, 1.5f, 0.5f});
    body("collision capsule\n", one, {0, -0.5f, -1.5f}, {2, 1.5f, 0.5f});
    body("collision mesh\n", one, {0, 0, -1}, {2, 1, 0}, physics::Motion::Dynamic);
    body("box 0 2 0 1 1 1\n", big, {-1, 4.5f, -2}, {1, 7.5f, 2});
    body("box 0 0 0 2 1 1 0 90 0\n", one, {-0.5f, -0.5f, -1}, {0.5f, 0.5f, 1});
    body("box 0 0 0 2 1 1 0 90 0\n", big, {-1, -1.5f, -4}, {1, 1.5f, 4}); // turned under an uneven scale: corners
    body("capsule 0 0 0 0.5 3 0 0 90\n", one, {-1.5f, -0.5f, -0.5f}, {1.5f, 0.5f, 0.5f});
    body("box -3 0 0 1 1 1\nsphere 3 0 0 0.5\n", one, {-3.5f, -0.5f, -0.5f}, {3.5f, 0.5f, 0.5f}, physics::Motion::Dynamic);
    {
        const asset::Model none = load("collision none\n");
        TEST_CHECK(asset::createModelBody(world, &none, one, {}) == physics::kInvalidBody && world.bodyCount() == 0);
        physics::BodyDesc d;
        const physics::BodyId id = asset::createModelBody(world, nullptr, big, d); // no model: the object's box
        Vec3 min, max;
        world.bounds(id, min, max);
        TEST_CHECK(near3(min, big * -0.5f) && near3(max, big * 0.5f));
    }

    // Compound bodies: the same on any thread count, and through a snapshot's bytes
    const asset::Model shapes = load("box -1 0 0 1 1 1\ncapsule 1 0 0 0.3 1.5 30 0 45\nsphere 0 1 0 0.4\n");
    const auto run = [&](u32 threads) {
        physics::PhysicsWorld w;
        TEST_CHECK(w.init(256, threads));
        physics::BodyDesc ground;
        ground.motion = physics::Motion::Static;
        ground.position = {0, -5, 0};
        w.createBox({30, 1, 30}, ground);
        for (int i = 0; i < 12; ++i) {
            physics::BodyDesc d;
            d.position = {static_cast<f32>(i % 3), static_cast<f32>(i) * 1.5f, 0.1f * static_cast<f32>(i)};
            asset::createModelBody(w, &shapes, {1.0f, i % 2 ? 1.0f : 1.5f, 1.0f}, d);
        }
        std::vector<u64> hashes;
        physics::PhysicsSnapshot snapshot;
        std::vector<u8> bytes;
        for (int t = 0; t < 120; ++t) {
            if (t == 60) {
                w.save(snapshot);
                snapshot.write(bytes);
                physics::PhysicsSnapshot read;
                TEST_CHECK(read.read(bytes.data(), bytes.size()));
                w.clearBodies();
                TEST_CHECK(w.restore(read));
            }
            w.step(1.0f / 30.0f, 2);
            Hasher h;
            w.hashState(h);
            hashes.push_back(h.value);
        }
        return hashes;
    };
    TEST_CHECK(run(1) == run(4));
    removeFile(sidecar);
}

// Cloth: a sheet pinned at its top edge hangs, keeps its size, follows, stays off the body and the floor, and never blows up
TEST_CASE(asset, cloth) {
    constexpr u32 kSide = 11; // 1 m x 1 m, 10 cm cells, standing up at z = 0.3
    asset::MeshData mesh;
    for (u32 y = 0; y < kSide; ++y)
        for (u32 x = 0; x < kSide; ++x) {
            asset::Vertex v;
            v.position = {x * 0.1f - 0.5f, 2.0f - y * 0.1f, 0.3f};
            v.normal = {0, 0, 1};
            v.color = (y == 0 ? 0u : 255u) << 24 | 0xFFFFFFu;
            mesh.vertices.push_back(v);
            mesh.skin.push_back({});
        }
    for (u32 y = 0; y + 1 < kSide; ++y)
        for (u32 x = 0; x + 1 < kSide; ++x) {
            const u32 a = y * kSide + x, b = a + 1, c = a + kSide, d = c + 1;
            for (u32 i : {a, b, c, b, d, c}) mesh.indices.push_back(i);
        }
    const u32 sheet = kSide * kSide;
    for (int i = 0; i < 32; ++i) { // the body: a column of 0.2 m radius, the same bone
        asset::Vertex v;
        const f32 at = static_cast<f32>(i % 8) * 0.7853982f;
        v.position = {0.2f * std::cos(at), 0.8f + static_cast<f32>(i / 8) * 0.4f, 0.2f * std::sin(at)};
        v.normal = {std::cos(at), 0, std::sin(at)};
        v.material = 1;
        mesh.vertices.push_back(v);
        mesh.skin.push_back({});
    }
    std::vector<asset::MaterialData> materials(2);
    materials[0].features = asset::kMaterialCloth;
    materials[0].clothReach = 5.0f;
    std::vector<asset::ClothProblem> problems;
    asset::Model model;
    model.cloth = asset::buildCloth(mesh, materials, true, problems);
    TEST_CHECK(problems.empty() && model.cloth.size() == 1 && model.cloth[0].particles.size() == sheet && model.cloth[0].body.size() == 1);
    if (model.cloth.size() != 1 || model.cloth[0].body.empty()) return;
    TEST_CHECK(std::abs(model.cloth[0].body[0].radius - 0.2f) < 0.02f);
    model.movedVertices = sheet;
    std::vector<asset::BoneMatrix> palette(1, asset::BoneMatrix{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}});
    asset::DeformState state;
    asset::DeformInput in;
    in.palette = &palette;
    in.floor = 0.0f;
    const auto at = [&](u32 i) { return mesh.vertices[i].position + state.offsets[i].position; }; // identity skin and instance rotation
    const auto run = [&](f32 seconds, f32 dt, auto&& each) {
        for (f32 t = 0.0f; t < seconds; t += dt) {
            in.seconds += dt;
            each();
            asset::deform(model, state, in);
        }
    };
    TEST_CHECK(asset::deform(model, state, in) && lengthSq(state.offsets[60].position) < 1e-10f); // starts as modeled
    run(4.0f, 1.0f / 60.0f, [] {});
    TEST_CHECK(lengthSq(state.offsets[5].position) < 1e-9f);
    const f32 hangs = length(at(sheet - 6) - at(5)); // the middle of the bottom edge under the middle of the top
    TEST_CHECK(hangs > 0.98f && hangs < 1.05f && std::abs(at(sheet - 6).z - 0.3f) < 0.05f);
    // Wind from the front lifts it; a slower and a faster screen give about the same picture
    f32 depth[2] = {};
    for (int k = 0; k < 2; ++k) {
        state = {};
        in.seconds = 0.0;
        in.wind = {0, 0, 6.0f};
        asset::deform(model, state, in);
        f32 sum = 0.0f;
        u32 frames = 0;
        run(6.0f, k ? 1.0f / 144.0f : 1.0f / 30.0f, [&] {
            if (in.seconds > 2.0) sum += at(sheet - 6).z, ++frames;
        });
        depth[k] = sum / static_cast<f32>(frames);
    }
    TEST_CHECK(depth[0] > 0.6f && std::abs(depth[0] - depth[1]) < 0.12f);
    // Blown against the body: outside of it, and its links hold
    in.wind = {0, 0, -8.0f};
    run(3.0f, 1.0f / 60.0f, [] {});
    f32 nearest = 10.0f, longest = 0.0f;
    for (u32 i = 0; i < sheet; ++i) {
        const Vec3 p = at(i);
        if (p.y < 1.9f && p.y > 1.0f) nearest = std::min(nearest, std::sqrt(p.x * p.x + p.z * p.z));
        if (i % kSide) longest = std::max(longest, length(at(i) - at(i - 1)));
    }
    TEST_CHECK(nearest > 0.18f && longest < 0.13f);
    // Runs, turns, falls to the floor and is thrown 100 m away: finite and near its owner
    in.wind = {};
    run(3.0f, 1.0f / 60.0f, [&] {
        in.position.x += 8.0f / 60.0f;
        in.rotation = quatFromAxisAngle({0, 1, 0}, static_cast<f32>(in.seconds) * 6.0f);
    });
    in.position = {100.0f, -1.5f, 0.0f};
    run(2.0f, 1.0f / 60.0f, [] {});
    f32 lowest = 10.0f, farthest = 0.0f;
    for (u32 i = kSide; i < sheet; ++i) {
        const Vec3 p = in.position + rotate(in.rotation, at(i));
        lowest = std::min(lowest, p.y), farthest = std::max(farthest, length(p - in.position));
    }
    TEST_CHECK(lowest >= 0.0f && farthest < 4.0f);
    // The same time again moves nothing
    const Vec3 before = state.offsets[60].position;
    asset::deform(model, state, in);
    TEST_CHECK(lengthSq(before - state.offsets[60].position) == 0.0f);
    // Nothing painted: held at the top, and says so
    for (u32 i = 0; i < sheet; ++i) mesh.vertices[i].color = 0xFFFFFFFFu;
    model.cloth = asset::buildCloth(mesh, materials, true, problems);
    TEST_CHECK(problems.size() == 1 && model.cloth[0].particles[3].reach == 0.0f && model.cloth[0].particles[40].reach > 0.0f);
}

// Effects and trails at attach points (asset/Attached.h): the .import lines, the animation events that switch them, and where they are
TEST_CASE(asset, attached_effects) {
    std::vector<std::string> problems;
    const auto read = [&](const char* text) { problems.clear(); return asset::readImportOptions(text, "x.import", problems).effects; };
    std::vector<asset::ImportEffect> lines = read("trail base tip 0.25 #10203040 #ff0000 add picture textures/slash.png on SwordOn off SwordOff\n"
                                                  "effect torch tip\neffect fx/burst tip on SwordOn stay\ntrail base tip 1 #FFFFFF\n");
    TEST_CHECK(problems.empty() && lines.size() == 4);
    if (lines.size() != 4) return;
    TEST_CHECK(lines[0].trail() && lines[0].color == 0x40302010u && lines[0].colorEnd == 0xFF0000FFu && lines[0].add && lines[0].picture == "textures/slash.png" &&
               lines[0].on == "SwordOn" && lines[0].off == "SwordOff" && !lines[0].stay);
    TEST_CHECK(!lines[1].trail() && lines[1].effect == "torch" && lines[1].point == "tip" && lines[1].on.empty() && lines[2].stay && lines[3].colorEnd == 0x00FFFFFFu);
    TEST_CHECK(read("trail base tip 0 #FFFFFF\ntrail base tip 1 red\ntrail base 1 #FFFFFF\neffect torch\neffect torch tip add\neffect torch tip off Stop\n"
                    "effect torch tip on\ntrail base tip 1 #FFFFFF picture ../x.png\ntrail base tip 1 #GGFFFF\n").empty() && problems.size() == 9);
    // Held models: lines of their own, read back from a cooked model as such
    const std::vector<asset::ImportEffect> holds = read("hold models/sword.glb tip\nhold models/bow.glb tip on Draw off Sheathe stay\n");
    TEST_CHECK(problems.empty() && holds.size() == 2 && holds[0].model == "models/sword.glb" && holds[0].point == "tip" && holds[0].effect.empty() && !holds[0].trail() &&
               holds[1].on == "Draw" && holds[1].off == "Sheathe" && holds[1].stay);
    TEST_CHECK(read("hold models/sword.glb\nhold ../sword.glb tip\nhold models/sword.glb tip add\nhold models/sword.glb tip off Sheathe\n").empty() && problems.size() == 4);
    {
        asset::CookedModel cooked, back;
        std::string error;
        cooked.lods.resize(1), cooked.attachPoints.resize(1), cooked.effects = holds;
        cooked.effects.push_back(lines[0]);
        TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), back, error) && back.effects.size() == 3 && back.effects[0].model == "models/sword.glb" &&
                   back.effects[0].effect.empty() && back.effects[1].stay && back.effects[1].off == "Sheathe" && back.effects[2].trail() && back.effects[2].add);
    }

    // The events: on until "off", and no longer than the state lasts unless it stays
    asset::AnimStates states;
    std::vector<std::string> errors;
    TEST_CHECK(states.parse("state idle\n  clip c\n  -> slash on slash\nstate slash\n  clip c\n  loop false\n  event 0.2 SwordOn\n  event 0.6 SwordOff\n  -> idle on hit\n"
                            "layer upper\n  weight up\nstate none\n  empty\n  -> cast on cast\nstate cast\n  clip c\n  event 0.5 CastOn\n  -> none on hit\n", "x.anim", "x", errors));
    std::vector<asset::AnimationClip> clips(1);
    clips[0].name = "c", clips[0].frames = 31, clips[0].duration = 1.0f;
    asset::AnimInstance anim;
    asset::AnimParams params;
    params.set("up", 1.0f);
    const auto step = [&](f32 dt, const char* trigger = nullptr, std::vector<std::string>* events = nullptr) {
        if (trigger) params.trigger(trigger);
        asset::updateAnim(states, 0, clips, anim, params, dt, events);
    };
    u32 order = 0, first = 0;
    const asset::ImportEffect &trail = lines[0], &always = lines[1], &stays = lines[2];
    step(0.1f);
    TEST_CHECK(!asset::effectOn(trail, &anim, order) && asset::effectOn(always, &anim, order) && asset::effectOn(always, nullptr, order) && !asset::effectOn(trail, nullptr, order));
    step(0.1f, "slash");
    TEST_CHECK(!asset::effectOn(trail, &anim, order));
    std::vector<std::string> events;
    step(0.15f, nullptr, &events);
    TEST_CHECK(events == std::vector<std::string>{"SwordOn"} && asset::effectOn(trail, &anim, first) && first > 0);
    step(0.5f);
    TEST_CHECK(!asset::effectOn(trail, &anim, order) && asset::effectOn(stays, &anim, order) && order == first);
    step(0.1f, "hit");
    step(0.3f, "slash"); // again
    TEST_CHECK(asset::effectOn(trail, &anim, order) && order > first);
    step(0.01f, "hit"); // broken off before SwordOff
    TEST_CHECK(!asset::effectOn(trail, &anim, order) && asset::effectOn(stays, &anim, order));
    asset::ImportEffect cast;
    cast.effect = "cast", cast.on = "CastOn";
    step(0.6f, "cast");
    TEST_CHECK(asset::effectOn(cast, &anim, order));
    params.set("up", 0.0f); // the layer isn't seen
    step(0.01f);
    TEST_CHECK(!asset::effectOn(cast, &anim, order));

    // Places: on a joint of a scaled armature, where attachPlace puts them, and after the object's own scale and turn
    asset::Model model;
    asset::Skeleton& sk = model.skeleton;
    sk.joints.resize(2);
    sk.joints[0].name = "root", sk.joints[0].rest.scale = {0.01f, 0.01f, 0.01f};
    sk.joints[1].name = "hand", sk.joints[1].parent = 0, sk.joints[1].rest.translation = {50.0f, 100.0f, 20.0f};
    for (size_t j = 0; j < 2; ++j) { // inverse of a scale of 0.01 and a move
        Mat4& b = sk.joints[j].inverseBind;
        b = Mat4::identity();
        for (int k = 0; k < 3; ++k) b.m[k][k] = 100.0f;
        if (j) b.m[3][0] = -50.0f, b.m[3][1] = -100.0f, b.m[3][2] = -20.0f;
    }
    model.attachPoints = asset::readImportOptions("attach base 0 0.2 0 0 0 0 hand\nattach tip 0 1.2 0 0 90 0 hand\nattach lost 0 0 0 0 0 0 tail\n", "x.import", problems).attach;
    problems.clear();
    asset::ImportEffect lost = always, none = always;
    lost.point = "lost", none.point = "nowhere";
    model.effects = asset::linkEffects({trail, always, lost, none}, model.attachPoints, sk, problems);
    TEST_CHECK(model.effects.size() == 2 && problems.size() == 2 && model.deforms());
    if (model.effects.size() != 2) return;
    std::vector<asset::JointPose> pose;
    asset::restPose(sk, pose);
    pose[1].rotation = quatFromAxisAngle(normalize(Vec3{1, 0.3f, 0.2f}), 1.1f);
    std::vector<asset::BoneMatrix> palette;
    asset::skinPalette(sk, pose, palette);
    asset::DeformInput in;
    in.palette = &palette;
    in.position = {3, 1, -2}, in.rotation = quatFromAxisAngle({0, 1, 0}, 0.7f), in.scale = {2, 2, 2};
    Vec3 want, at;
    Quat wantTurn, turn;
    TEST_CHECK(asset::attachPlace(sk, pose, model.attachPoints[1], in.position, in.rotation, in.scale, want, wantTurn));
    asset::attachedPlace(model.effects[1].place, {&palette, nullptr, in.position, in.rotation, in.scale}, at, turn);
    TEST_CHECK(length(at - want) < 1e-3f && std::abs(std::abs(turn.x * wantTurn.x + turn.y * wantTurn.y + turn.z * wantTurn.z + turn.w * wantTurn.w) - 1.0f) < 1e-4f);

    // Drawn: the sink is told of the effect every frame under one id, the trail gets a point a frame while it is on and runs out after
    struct Sink final : asset::EffectSink {
        std::vector<std::pair<u64, std::string>> held;
        Vec3 last;
        void hold(u64 id, const std::string& effect, Vec3 position, Quat) override { held.emplace_back(id, effect), last = position; }
        u32 picture(const std::string& file) override { return file == "textures/slash.png" ? 7u : ~0u; }
    } sink;
    const ServiceScope<asset::EffectSink> scope{static_cast<asset::EffectSink&>(sink)};
    asset::DeformState state;
    anim = {};
    in.anim = &anim;
    step(0.01f, "slash");
    const auto frame = [&](f32 dt) {
        step(dt);
        in.seconds += static_cast<f64>(dt);
        in.position.x += dt;
        asset::deform(model, state, in);
        asset::deform(model, state, in); // a second view of the same moment
    };
    for (int i = 0; i < 20; ++i) frame(1.0f / 60.0f); // to 0.34
    const std::vector<asset::TrailPoint>& points = state.attached.lines[0].points;
    TEST_CHECK(sink.held.size() == 40 && sink.held.front() == sink.held.back() && sink.held[0].second == "torch" && length(sink.last - at) < 0.5f);
    TEST_CHECK(points.size() >= 8 && points.size() <= 9 && points.front().first && !points.back().first && state.attached.lines[0].picture == 7u);
    TEST_CHECK(!points.empty() && std::abs(length(points.back().tip - points.back().base) - 2.0f) < 1e-3f);
    for (int i = 0; i < 16; ++i) frame(1.0f / 60.0f); // 0.61
    TEST_CHECK(state.attached.lines[0].on == false && points.size() > 10 && points.size() <= 17); // no more than 0.25 s
    for (int i = 0; i < 20; ++i) frame(1.0f / 60.0f);
    TEST_CHECK(points.empty());
    // Any frame rate: no more points than the trail needs
    asset::DeformState quick;
    model.effects[0].line.on.clear(), model.effects[0].line.off.clear();
    for (int i = 0; i < 1000; ++i) in.seconds += 0.001, in.position.x += 0.001f, asset::deform(model, quick, in);
    TEST_CHECK(quick.attached.lines[0].points.size() > 20 && quick.attached.lines[0].points.size() < 40 && quick.attached.id != state.attached.id);
    in.position.x += 50.0f, in.seconds += 0.01; // a respawn cuts it
    asset::deform(model, quick, in);
    TEST_CHECK(quick.attached.lines[0].points.back().first);

    // Cooked, and a model without a skeleton; the match hash doesn't know them
    asset::CookedModel cooked, back;
    cooked.lods.resize(1);
    cooked.attachPoints = model.attachPoints;
    cooked.effects = lines;
    std::string error;
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), back, error) && back.effects.size() == 4 && back.effects[0].colorEnd == lines[0].colorEnd &&
               back.effects[0].picture == lines[0].picture && back.effects[0].off == "SwordOff" && back.effects[0].add && back.effects[2].stay && back.effects[1].effect == "torch");
    problems.clear();
    const std::vector<asset::AttachedEffect> still = asset::linkEffects({always}, model.attachPoints, {}, problems);
    TEST_CHECK(still.size() == 1 && problems.empty());
    if (still.empty()) return;
    asset::attachedPlace(still[0].place, {nullptr, nullptr, {1, 0, 0}, {}, {1, 1, 1}}, at, turn);
    TEST_CHECK(length(at - Vec3{1, 1.2f, 0}) < 1e-5f);
}

// Spring bones: a strand of four joints behind a walking body
TEST_CASE(asset, spring_bones) {
    asset::Model model;
    const auto add = [&](const char* name, i32 parent, Vec3 at, Quat turn = {}) {
        asset::Skeleton::Joint j;
        j.name = name, j.parent = parent, j.rest.translation = at, j.rest.rotation = turn;
        model.skeleton.joints.push_back(j);
    };
    add("body", -1, {0, 1, 0}, quatFromAxisAngle({0, 1, 0}, 0.4f));
    add("hair 1", 0, {0, 0.5f, 0.1f}, quatFromAxisAngle({1, 0, 0}, 0.2f));
    add("hair 2", 1, {0, -0.1f, 0});
    add("hair 3", 2, {0, -0.1f, 0});
    add("clip", 3, {0, -0.1f, 0}); // the last one: 7 cm on
    add("hand", 0, {0.3f, 0.2f, 0});
    std::vector<asset::JointPose> pose;
    std::vector<Mat4> world;
    asset::restPose(model.skeleton, pose);
    asset::jointMatrices(model.skeleton, pose, world);
    for (size_t j = 0; j < world.size(); ++j) { // the inverse of a rotation and a move
        Mat4& b = model.skeleton.joints[j].inverseBind;
        b = Mat4::identity();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) b.m[r][c] = world[j].m[c][r];
        for (int c = 0; c < 3; ++c) b.m[3][c] = -(world[j].m[3][0] * b.m[0][c] + world[j].m[3][1] * b.m[1][c] + world[j].m[3][2] * b.m[2][c]);
    }
    std::vector<std::string> problems;
    const auto rig = [&](const char* lines) {
        problems.clear();
        const asset::ImportOptions options = asset::readImportOptions(lines, "x.import", problems);
        model.springs = {};
        asset::addSprings(model.skeleton, options, model.springs, problems);
        asset::linkSprings(model.skeleton, model.springs);
    };
    rig("spring 1 0.3 0 0.02 hair 1\nspring 2 0.5 0 0.02 hair 3\nspring 1 0.3 0 0.02 tail\nspring 1 2 0 0 hair 1\n");
    TEST_CHECK(problems.size() == 2 && model.springs.joints.size() == 4 && model.deforms() && asset::checkSprings(model.springs, 6));
    if (model.springs.joints.size() != 4) return;
    TEST_CHECK(model.springs.joints[1].stiffness == 1.0f && model.springs.joints[2].stiffness == 2.0f && model.springs.joints[3].stiffness == 2.0f);
    TEST_CHECK(model.springs.driver == std::vector<i32>({-1, 0, 1, 2, 3, -1}) && model.springs.joints[3].above == 2);
    TEST_CHECK(std::abs(length(model.springs.joints[3].tail - model.springs.joints[3].head) - 0.07f) < 1e-4f);

    std::vector<asset::BoneMatrix> palette;
    asset::skinPalette(model.skeleton, pose, palette);
    const auto apart = [](const std::vector<asset::BoneMatrix>& a, const std::vector<asset::BoneMatrix>& b, size_t from = 0, size_t to = 6) {
        f32 most = a.size() == b.size() ? 0.0f : 1e9f;
        for (size_t j = from; j < std::min({to, a.size(), b.size()}); ++j)
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c) most = std::max(most, std::abs(a[j].rows[r][c] - b[j].rows[r][c]));
        return most;
    };
    const auto point = [](const asset::BoneMatrix& m, Vec3 p) {
        return Vec3{m.rows[0][0] * p.x + m.rows[0][1] * p.y + m.rows[0][2] * p.z + m.rows[0][3], m.rows[1][0] * p.x + m.rows[1][1] * p.y + m.rows[1][2] * p.z + m.rows[1][3],
                    m.rows[2][0] * p.x + m.rows[2][1] * p.y + m.rows[2][2] * p.z + m.rows[2][3]};
    };
    const auto tip = [&](const asset::DeformState& s) { return point(s.palette[4], model.springs.joints[3].tail); }; // model space
    asset::DeformInput in;
    in.palette = &palette;
    asset::DeformState state;
    // Without gravity it stands as animated
    TEST_CHECK(!asset::deform(model, state, in) && !state.hadPrevious && apart(state.palette, palette) < 1e-4f);
    // Walking: the same swing at every frame rate, strands as long as they were, the body untouched
    Vec3 dragged[3];
    for (int k = 0; k < 3; ++k) {
        const f32 rate = k == 0 ? 60.0f : k == 1 ? 30.0f : 240.0f;
        asset::DeformState s;
        in.seconds = 5.0, in.position = {1000.0f, 0, 0};
        asset::deform(model, s, in);
        for (int i = 1; i <= static_cast<int>(rate); ++i) {
            in.seconds = 5.0 + i / static_cast<f64>(rate);
            in.position.x = 1000.0f + 2.0f * static_cast<f32>(i) / rate;
            asset::deform(model, s, in);
        }
        dragged[k] = tip(s) - tip(state);
        TEST_CHECK(s.hadPrevious && s.previousPalette.size() == 6 && apart(s.palette, palette, 0, 1) == 0.0f && apart(s.palette, palette, 5, 6) == 0.0f);
        for (const asset::SpringJoint& j : model.springs.joints)
            TEST_CHECK(std::abs(length(point(s.palette[j.joint], j.tail) - point(s.palette[j.joint], j.head)) - length(j.tail - j.head)) < 1e-4f);
        for (size_t j = 2; j < 5; ++j) // joints stay on the ones above
            TEST_CHECK(length(point(s.palette[j], model.springs.joints[j - 1].head) - point(s.palette[j - 1], model.springs.joints[j - 1].head)) < 1e-3f);
        if (k == 0) {
            // The same time again moves nothing, and turning or moving it then takes the strand along
            const std::vector<asset::BoneMatrix> before = s.palette;
            asset::deform(model, s, in);
            TEST_CHECK(apart(before, s.palette) < 1e-4f);
            in.position.y += 1.0f, in.rotation = quatFromAxisAngle({0, 1, 0}, 2.0f);
            asset::deform(model, s, in);
            TEST_CHECK(apart(before, s.palette) < 1e-3f);
            // Standing still it comes back. A respawn starts settled
            for (int i = 0; i < 300; ++i) in.seconds += 1.0 / 60.0, asset::deform(model, s, in);
            TEST_CHECK(apart(s.palette, palette) < 2e-3f);
            in.position.x += 50.0f, in.seconds += 1.0 / 60.0;
            asset::deform(model, s, in);
            TEST_CHECK(apart(s.palette, palette) < 1e-3f);
            in.rotation = {};
        }
    }
    TEST_CHECK(dragged[0].x < -0.03f && length(dragged[1] - dragged[0]) < 0.25f * length(dragged[0]) && length(dragged[2] - dragged[0]) < 0.25f * length(dragged[0]));
    // Gravity pulls a raised strand down; twice the size swings the same
    rig("spring 0.1 0.4 2 0 hair 1\n");
    in.position = {}, in.seconds = 0.0;
    std::vector<asset::JointPose> raised = pose;
    raised[1].rotation = quatFromAxisAngle({1, 0, 0}, 2.5f);
    asset::skinPalette(model.skeleton, raised, palette);
    asset::DeformState small, large;
    for (int i = 0; i < 120; ++i) {
        in.seconds += 1.0 / 60.0;
        in.scale = {1, 1, 1};
        asset::deform(model, small, in);
        in.scale = {2, 2, 2};
        asset::deform(model, large, in);
    }
    in.scale = {1, 1, 1};
    const f32 top = point(palette[1], model.springs.joints[0].head).y;
    TEST_CHECK(point(palette[4], model.springs.joints[3].tail).y > top + 0.2f && tip(small).y < top - 0.3f && apart(small.palette, large.palette) < 1e-4f);
    // Nothing goes through the collider, a ball under the raised strand; it holds on to a joint that moves
    rig("spring 0.1 0.4 2 0.02 hair 1\nspringcollider 0 0.3 0.25 0 0.3 0.25 0.15 body\nspringcollider -0.5 0.25 0.3 0.5 0.25 0.3 0.1 body\n");
    TEST_CHECK(problems.empty() && model.springs.colliders.size() == 2);
    asset::DeformState held;
    for (int i = 0; i < 240; ++i) {
        in.seconds += 1.0 / 60.0;
        in.position.z = 0.1f * std::sin(static_cast<f32>(i) * 0.2f);
        asset::deform(model, held, in);
        for (const asset::SpringJoint& j : model.springs.joints) {
            const Vec3 p = point(held.palette[j.joint], j.tail);
            for (const asset::SpringCollider& c : model.springs.colliders) {
                const Vec3 a = point(palette[c.joint], c.a), along = point(palette[c.joint], c.b) - a;
                const f32 t = lengthSq(along) > 0.0f ? std::clamp(dot(p - a, along) / lengthSq(along), 0.0f, 1.0f) : 0.0f;
                TEST_CHECK(length(p - a - along * t) > c.radius + j.radius - 0.02f); // pushing out of one may press into the other a little
            }
        }
    }
    // A center: what moves it swings nothing
    rig("spring 1 0.3 0 0.02 hair 1\n");
    model.springs.chains[0].center = 0;
    asset::skinPalette(model.skeleton, pose, palette);
    asset::DeformState centered;
    in.position = {}, in.seconds = 0.0;
    for (int i = 0; i < 60; ++i) {
        in.seconds += 1.0 / 60.0, in.position.x += 0.1f;
        asset::deform(model, centered, in);
    }
    TEST_CHECK(apart(centered.palette, palette) < 2e-3f);
    // A palette of another model is drawn as it is
    palette.pop_back();
    asset::deform(model, centered, in);
    TEST_CHECK(centered.palette.empty());
}

#if MEALKIT_ASSET_IMPORT
// A glTF file written by a test: nodes, skins, meshes of one triangle per joint, and clips
struct GltfFile {
    struct Node {
        std::string name;
        i32 parent = -1;
        Vec3 translation, scale{1, 1, 1};
        Quat rotation;
        i32 mesh = -1, skin = -1;
        std::string extensions = {}; // JSON, without the braces around it
    };
    struct Skin {
        std::vector<u32> joints;
        std::vector<Mat4> inverseBind;
    };
    struct Channel {
        u32 node;
        bool rotation;
        std::vector<f32> values; // per key, one key a second
    };
    std::vector<Node> nodes;
    std::vector<Skin> skins;
    std::vector<std::vector<u32>> meshes; // per mesh the joint (index in its skin) of each triangle; empty skin: no weights
    std::vector<Vec3> corners;            // of every mesh in order, three per triangle, as in the file
    std::vector<std::pair<std::string, std::vector<Channel>>> clips;
    std::vector<std::vector<std::vector<Vec3>>> shapes; // per mesh, if any: per shape key ("key0" ...) how far each corner goes
    std::vector<i32> materials;                         // per mesh, if any. They then also have a second set of uvs: (corner / 2, 1)
    std::string more;                                   // JSON after the rest: ,"materials":[...]

    Mat4 world(u32 node, const std::vector<asset::JointPose>* pose = nullptr) const {
        Mat4 out = Mat4::identity();
        for (i32 n = static_cast<i32>(node); n >= 0; n = nodes[static_cast<size_t>(n)].parent) {
            const Node& at = nodes[static_cast<size_t>(n)];
            out = out * asset::composeTrs(pose ? (*pose)[static_cast<size_t>(n)] : asset::JointPose{at.translation, at.rotation, at.scale});
        }
        return out;
    }
    // Corner i of a mesh bound where the nodes stand now: uv.x says which one it is after the import has reordered them
    u32 addMesh(const std::vector<u32>& joints, const Skin* skin, const std::vector<Vec3>& places) {
        meshes.push_back(joints);
        for (size_t t = 0; t < (skin ? joints.size() : 1); ++t)
            for (Vec3 off : {Vec3{0, 0, 0}, Vec3{0.1f, 0, 0}, Vec3{0, 0.1f, 0}}) corners.push_back(places[t] + off);
        return static_cast<u32>(meshes.size() - 1);
    }
    bool write(const std::string& file) const {
        std::string bin, views, accessors, json;
        u32 accessorCount = 0;
        const auto accessor = [&](const void* data, size_t bytes, size_t count, const char* type, int component) {
            const std::string at = std::to_string(bin.size());
            bin.append(static_cast<const char*>(data), bytes);
            while (bin.size() % 4) bin.push_back('\0');
            views += (accessorCount ? "," : "") + std::string("{\"buffer\":0,\"byteOffset\":") + at + ",\"byteLength\":" + std::to_string(bytes) + "}";
            accessors += (accessorCount ? "," : "") + std::string("{\"bufferView\":") + std::to_string(accessorCount) + ",\"componentType\":" + std::to_string(component) +
                         ",\"count\":" + std::to_string(count) + ",\"type\":\"" + type + "\"" + (type[0] == 'V' && type[3] == '3' ? ",\"min\":[-999,-999,-999],\"max\":[999,999,999]" : "") + "}";
            return std::to_string(accessorCount++);
        };
        const auto floats = [&](const std::vector<f32>& v, size_t width, const char* type) { return accessor(v.data(), v.size() * 4, v.size() / width, type, 5126); };
        const auto list = [](const Vec3& v) { return "[" + std::to_string(v.x) + "," + std::to_string(v.y) + "," + std::to_string(v.z) + "]"; };
        json = "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[";
        bool first = true;
        for (size_t n = 0; n < nodes.size(); ++n)
            if (nodes[n].parent < 0) json += (std::exchange(first, false) ? "" : ",") + std::to_string(n);
        json += "]}],\"nodes\":[";
        for (size_t n = 0; n < nodes.size(); ++n) {
            const Node& at = nodes[n];
            char turn[128];
            std::snprintf(turn, sizeof(turn), "[%.9g,%.9g,%.9g,%.9g]", at.rotation.x, at.rotation.y, at.rotation.z, at.rotation.w);
            json += (n ? "," : "") + std::string("{\"name\":\"") + at.name + "\",\"translation\":" + list(at.translation) + ",\"scale\":" + list(at.scale) + ",\"rotation\":" + turn;
            if (at.mesh >= 0) json += ",\"mesh\":" + std::to_string(at.mesh);
            if (at.skin >= 0) json += ",\"skin\":" + std::to_string(at.skin);
            if (!at.extensions.empty()) json += ",\"extensions\":{" + at.extensions + "}";
            std::string children;
            for (size_t c = 0; c < nodes.size(); ++c)
                if (nodes[c].parent == static_cast<i32>(n)) children += (children.empty() ? "" : ",") + std::to_string(c);
            json += children.empty() ? "}" : ",\"children\":[" + children + "]}";
        }
        json += "]";
        u32 corner = 0;
        for (size_t m = 0; m < meshes.size(); ++m) {
            const bool skinned = !meshes[m].empty();
            std::vector<f32> positions, uvs, uvs2, weights;
            std::vector<u16> joints;
            for (size_t i = 0; i < std::max<size_t>(meshes[m].size(), 1) * 3; ++i, ++corner) {
                positions.insert(positions.end(), {corners[corner].x, corners[corner].y, corners[corner].z});
                uvs.insert(uvs.end(), {static_cast<f32>(corner), 0.0f});
                uvs2.insert(uvs2.end(), {static_cast<f32>(corner) * 0.5f, 1.0f});
                if (!skinned) continue;
                joints.insert(joints.end(), {static_cast<u16>(meshes[m][i / 3]), 0, 0, 0});
                weights.insert(weights.end(), {1.0f, 0.0f, 0.0f, 0.0f});
            }
            json += (m ? "," : ",\"meshes\":[") + std::string("{\"primitives\":[{\"attributes\":{\"POSITION\":") + floats(positions, 3, "VEC3") + ",\"TEXCOORD_0\":" + floats(uvs, 2, "VEC2");
            if (skinned) json += ",\"JOINTS_0\":" + accessor(joints.data(), joints.size() * 2, joints.size() / 4, "VEC4", 5123) + ",\"WEIGHTS_0\":" + floats(weights, 4, "VEC4");
            if (!materials.empty()) json += ",\"TEXCOORD_1\":" + floats(uvs2, 2, "VEC2");
            json += "}";
            if (!materials.empty()) json += ",\"material\":" + std::to_string(materials[m]);
            std::string keys, names;
            for (size_t k = 0; m < shapes.size() && k < shapes[m].size(); ++k) {
                std::vector<f32> moved;
                for (const Vec3& v : shapes[m][k]) moved.insert(moved.end(), {v.x, v.y, v.z});
                keys += (k ? "," : "") + std::string("{\"POSITION\":") + floats(moved, 3, "VEC3") + "}";
                names += (k ? "," : "") + std::string("\"key") + std::to_string(k) + "\"";
            }
            json += keys.empty() ? "}]}" : ",\"targets\":[" + keys + "]}],\"extras\":{\"targetNames\":[" + names + "]}}";
        }
        if (!meshes.empty()) json += "]";
        for (size_t s = 0; s < skins.size(); ++s) {
            std::string joints;
            for (u32 j : skins[s].joints) joints += (joints.empty() ? "" : ",") + std::to_string(j);
            std::vector<f32> binds;
            for (const Mat4& b : skins[s].inverseBind) binds.insert(binds.end(), &b.m[0][0], &b.m[0][0] + 16);
            json += (s ? "," : ",\"skins\":[") + std::string("{\"joints\":[") + joints + "],\"inverseBindMatrices\":" + floats(binds, 16, "MAT4") + "}";
        }
        if (!skins.empty()) json += "]";
        for (size_t c = 0; c < clips.size(); ++c) {
            std::string samplers, channels;
            for (size_t k = 0; k < clips[c].second.size(); ++k) {
                const Channel& ch = clips[c].second[k];
                const size_t width = ch.rotation ? 4 : 3;
                std::vector<f32> times;
                for (size_t i = 0; i < ch.values.size() / width; ++i) times.push_back(static_cast<f32>(i));
                const std::string input = floats(times, 1, "SCALAR"), output = floats(ch.values, width, ch.rotation ? "VEC4" : "VEC3");
                samplers += (k ? "," : "") + std::string("{\"input\":") + input + ",\"output\":" + output + "}";
                channels += (k ? "," : "") + std::string("{\"sampler\":") + std::to_string(k) + ",\"target\":{\"node\":" + std::to_string(ch.node) + ",\"path\":\"" + (ch.rotation ? "rotation" : "translation") + "\"}}";
            }
            json += (c ? "," : ",\"animations\":[") + std::string("{\"name\":\"") + clips[c].first + "\",\"samplers\":[" + samplers + "],\"channels\":[" + channels + "]}";
        }
        if (!clips.empty()) json += "]";
        json += more;
        if (file.ends_with(".vrm")) { // binary glTF
            json += ",\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],\"bufferViews\":[" + views + "],\"accessors\":[" + accessors + "]}";
            while (json.size() % 4) json += ' ';
            const auto number = [](size_t v) { const u32 n = static_cast<u32>(v); return std::string(reinterpret_cast<const char*>(&n), 4); };
            return writeTextFile(file, "glTF" + number(2) + number(28 + json.size() + bin.size()) + number(json.size()) + "JSON" + json + number(bin.size()) + std::string("BIN\0", 4) + bin);
        }
        const std::string leaf = file.substr(file.find_last_of('/') + 1) + ".bin";
        json += ",\"buffers\":[{\"uri\":\"" + leaf + "\",\"byteLength\":" + std::to_string(bin.size()) + "}],\"bufferViews\":[" + views + "],\"accessors\":[" + accessors + "]}";
        return writeTextFile(file, json) && writeTextFile(file + ".bin", bin);
    }
};

Mat4 inverseOfMove(const Mat4& m) { // a rotation and a translation, no scale
    Mat4 out = Mat4::identity();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out.m[r][c] = m.m[c][r];
    for (int c = 0; c < 3; ++c) out.m[3][c] = -(m.m[3][0] * out.m[0][c] + m.m[3][1] * out.m[1][c] + m.m[3][2] * out.m[2][c]);
    return out;
}

// A character like the ones VRoid Studio makes: a body of 20 joints, `hair` joints in strands from the head with a skin of their own, and boots
// whose skin has other bind matrices for the body's joints (`boots` moves the mesh in its bind space; lopsided: differently per joint)
GltfFile character(u32 hair, Vec3 boots, bool lopsided, f32 height = 1.0f) {
    GltfFile f;
    f.nodes.push_back({"Armature", -1, {0.5f, 0, 0}, {1, 1, 1}, {}, -1, -1});
    f.nodes.push_back({"hips", 0, {0, 1.0f * height, 0}, {1, 1, 1}, {}, -1, -1});
    for (u32 i = 1; i < 20; ++i) f.nodes.push_back({"body" + std::to_string(i), i < 15 ? static_cast<i32>(i) : 1, {0.02f, 0.05f * height, 0.01f}, {1, 1, 1}, quatFromAxisAngle({0, 0, 1}, 0.05f), -1, -1});
    const u32 head = 15; // body14
    f.nodes.push_back({"hairRoot", static_cast<i32>(head), {0, 0.1f, 0}, {1, 1, 1}, quatFromAxisAngle({1, 0, 0}, 0.3f), -1, -1}); // on no skin
    const u32 hairRoot = static_cast<u32>(f.nodes.size()) - 1;
    for (u32 i = 0; i < hair; ++i) f.nodes.push_back({"hair" + std::to_string(i), static_cast<i32>(i % 5 ? f.nodes.size() - 1 : hairRoot), {0.01f, -0.03f, 0.02f}, {1, 1, 1}, {}, -1, -1});
    const auto add = [&](const std::vector<u32>& joints, Vec3 moved, bool each) { // joints: nodes
        GltfFile::Skin skin;
        skin.joints = joints;
        std::vector<Vec3> places;
        std::vector<u32> triangles;
        for (u32 i = 0; i < joints.size(); ++i) {
            const Vec3 by = each && i % 2 ? moved * 2.0f : moved;
            const Mat4 w = f.world(joints[i]);
            Mat4 back = Mat4::identity(); // from the mesh's own space to where it stands
            back.m[3][0] = -by.x, back.m[3][1] = -by.y, back.m[3][2] = -by.z;
            skin.inverseBind.push_back(back * inverseOfMove(w));
            places.push_back(Vec3{w.m[3][0], w.m[3][1], w.m[3][2]} + by);
            triangles.push_back(i);
        }
        const u32 mesh = f.addMesh(triangles, &skin, places);
        f.skins.push_back(std::move(skin));
        f.nodes.push_back({"mesh" + std::to_string(mesh), -1, {3, 2, 1}, {1, 1, 1}, {}, static_cast<i32>(mesh), static_cast<i32>(f.skins.size()) - 1}); // its place doesn't count
    };
    std::vector<u32> body, strands{head};
    for (u32 i = 1; i <= 20; ++i) body.push_back(i);
    for (u32 i = 0; i < hair; ++i) strands.push_back(hairRoot + hair - i); // children first: the import sorts them
    add(body, {}, false);
    add(strands, {}, false);
    add({1, 17, 16}, boots, lopsided);
    f.nodes.push_back({"hat", static_cast<i32>(head), {0, 0.2f, 0}, {1, 1, 1}, {}, static_cast<i32>(f.addMesh({}, nullptr, {Vec3{}})), -1}); // no skin: stays on the head
    return f;
}

// Largest distance between where the imported model draws a corner and where the glTF formula puts it
f32 worstCorner(const GltfFile& f, const asset::CookedModel& m, const std::vector<asset::JointPose>& nodePose) {
    std::vector<asset::JointPose> pose;
    asset::restPose(m.skeleton, pose);
    for (size_t j = 0; j < pose.size(); ++j)
        for (size_t n = 0; n < f.nodes.size(); ++n)
            if (f.nodes[n].name == m.skeleton.joints[j].name) pose[j] = nodePose[n];
    std::vector<asset::BoneMatrix> palette;
    asset::skinPalette(m.skeleton, pose, palette);
    std::vector<Vec3> want(f.corners.size());
    u32 corner = 0;
    for (size_t k = 0; k < f.meshes.size(); ++k)
        for (size_t i = 0; i < std::max<size_t>(f.meshes[k].size(), 1) * 3; ++i, ++corner) {
            Mat4 w;
            for (size_t n = 0; n < f.nodes.size(); ++n)
                if (f.nodes[n].mesh == static_cast<i32>(k)) {
                    if (f.nodes[n].skin < 0) w = f.world(static_cast<u32>(n), &nodePose);
                    else {
                        const GltfFile::Skin& skin = f.skins[static_cast<size_t>(f.nodes[n].skin)];
                        w = skin.inverseBind[f.meshes[k][i / 3]] * f.world(skin.joints[f.meshes[k][i / 3]], &nodePose);
                    }
                }
            const Vec3 p = f.corners[corner];
            want[corner] = {p.x * w.m[0][0] + p.y * w.m[1][0] + p.z * w.m[2][0] + w.m[3][0], p.x * w.m[0][1] + p.y * w.m[1][1] + p.z * w.m[2][1] + w.m[3][1],
                            -(p.x * w.m[0][2] + p.y * w.m[1][2] + p.z * w.m[2][2] + w.m[3][2])};
        }
    f32 worst = 0.0f;
    std::vector<u8> seen(f.corners.size(), 0);
    std::vector<u32> byUv(f.corners.size());
    for (u32 i = 0; i < byUv.size(); ++i) byUv[i] = asset::packHalf2(static_cast<f32>(i), 0.0f);
    for (size_t i = 0; i < m.lods[0].vertices.size(); ++i) {
        const auto found = std::find(byUv.begin(), byUv.end(), m.lods[0].vertices[i].uv);
        if (found == byUv.end() || m.lods[0].skin.size() != m.lods[0].vertices.size()) return 1e9f;
        const size_t at = static_cast<size_t>(found - byUv.begin());
        seen[at] = 1;
        const u32 joint = m.lods[0].skin[i].joints & 0xFFu;
        if (joint >= palette.size()) return 1e9f;
        const Vec3 p = m.lods[0].vertices[i].position;
        const auto& r = palette[joint].rows;
        const auto row = [&](int k) { return r[k][0] * p.x + r[k][1] * p.y + r[k][2] * p.z + r[k][3]; };
        worst = std::max(worst, length(Vec3{row(0), row(1), row(2)} - want[at]));
    }
    return std::find(seen.begin(), seen.end(), u8{0}) == seen.end() ? worst : 1e9f;
}

// Characters load whole: every skin of the file, more than 64 joints, joints on no skin between them
TEST_CASE(asset, several_skins) {
    const std::string dir = executableDirectory() + "/test_skins";
    TEST_CHECK(createDirectories(dir));
    struct Case {
        const char* name;
        u32 hair;
        Vec3 boots;
        bool lopsided;
        size_t joints;
    };
    // 1 more for hairRoot; boots bound elsewhere as a whole take no joint of their own, boots bound differently per joint take one for the odd one out
    for (const Case& c : {Case{"small", 10, {}, false, 31}, Case{"vroid", 160, {0.3f, 0.2f, 0.1f}, false, 181}, Case{"lopsided", 100, {0.3f, 0.2f, 0.1f}, true, 124}}) {
        GltfFile f = character(c.hair, c.boots, c.lopsided);
        const std::string file = dir + "/" + c.name + ".gltf";
        TEST_CHECK(f.write(file));
        asset::CookedModel m;
        std::string error;
        TEST_CHECK(asset::importModel(file, m, nullptr, error));
        TEST_CHECK(m.skeleton.joints.size() == c.joints && m.bones == c.joints);
        for (size_t j = 0; j < m.skeleton.joints.size(); ++j) TEST_CHECK(m.skeleton.joints[j].parent < static_cast<i32>(j));
        std::vector<asset::JointPose> pose;
        for (const GltfFile::Node& n : f.nodes) pose.push_back({n.translation, n.rotation, n.scale});
        TEST_CHECK(worstCorner(f, m, pose) < 1e-4f);
        for (size_t n = 1; n < pose.size(); ++n)
            if (f.nodes[n].mesh < 0) pose[n].rotation = normalize(quatFromAxisAngle({0.3f, 1, static_cast<f32>(n % 3)}, 0.2f) * pose[n].rotation);
        TEST_CHECK(worstCorner(f, m, pose) < 1e-3f);
    }
}
// More joints than a model can have: the ones that move no vertex go; with too many that do, the model stands in its bind pose
TEST_CASE(asset, too_many_joints) {
    const std::string dir = executableDirectory() + "/test_skins";
    TEST_CHECK(createDirectories(dir));
    GltfFile f = character(160, {}, false);
    const i32 tip = static_cast<i32>(f.nodes.size());
    for (i32 i = 0; i < 100; ++i) {
        f.nodes.push_back({"unused" + std::to_string(i), i ? tip + i - 1 : 2, {0, 0.01f, 0}, {1, 1, 1}, {}, -1, -1});
        f.skins[0].joints.push_back(static_cast<u32>(tip + i));
        f.skins[0].inverseBind.push_back(Mat4::identity());
    }
    TEST_CHECK(f.write(dir + "/unused.gltf") && character(300, {}, false).write(dir + "/toomany.gltf"));
    asset::CookedModel m;
    std::string error;
    TEST_CHECK(asset::importModel(dir + "/unused.gltf", m, nullptr, error) && m.skeleton.joints.size() == 181 && m.bones == 181);
    std::vector<asset::JointPose> pose;
    for (const GltfFile::Node& n : f.nodes) pose.push_back({n.translation, n.rotation, n.scale});
    TEST_CHECK(worstCorner(f, m, pose) < 1e-4f);
    TEST_CHECK(asset::importModel(dir + "/toomany.gltf", m, nullptr, error) && !m.skeleton.valid() && m.bones == 301 && m.lods[0].skin.empty());
}

// Clips of an animation file in two characters whose hair differs: the poses are in memory once, and the sampled pose is the one the model would
// have from a clip of its own
TEST_CASE(asset, shared_animations) {
    const std::string dir = executableDirectory() + "/test_shared", assets = dir + "/assets/";
    TEST_CHECK(createDirectories(assets + "models"));
    // The moves: the same armature without a mesh. "nod" turns the head and a hair strand of whoever it was made on, "step" moves the hips
    const auto withClips = [](GltfFile f) {
        const f32 s = 0.38268343f, c = 0.92387953f;
        f.clips = {{"nod", {{15, true, {0, 0, 0, 1, s, 0, 0, c, 0, 0, 0, 1}}, {20, true, {0, 0, 0, 1, 0, s, 0, c, 0, 0, 0, 1}}}},
                   {"step", {{1, false, {0, 1, 0, 0.1f, 1.1f, 0.5f, 0, 1, 1}}}}};
        return f;
    };
    GltfFile own = withClips(character(30, {}, false)), moves = own;
    moves.meshes.clear(), moves.skins.clear(), moves.corners.clear();
    std::erase_if(moves.nodes, [](const GltfFile::Node& n) { return n.mesh >= 0; });
    const std::string movesFile = assets + "models/moves of all.gltf";
    TEST_CHECK(moves.write(movesFile) && own.write(assets + "models/own.gltf") && character(30, {}, false).write(assets + "models/a.gltf") &&
               character(90, {}, false).write(assets + "models/b.gltf"));
    TEST_CHECK(writeTextFile(assets + "models/a.gltf.import", "@format import 1\nanimations models/moves of all.gltf\n") &&
               writeTextFile(assets + "models/b.gltf.import", "@format import 1\nscale 2\nanimations models/moves of all.gltf\nanimations ../x.glb\n"));
    std::vector<std::string> problems;
    const asset::ImportOptions options = asset::readImportOptions("@format import 1\nanimations models/moves of all.gltf\nanimations ../x.glb\nanimations\n", "x", problems);
    TEST_CHECK(options.animations.size() == 1 && options.animations[0] == "models/moves of all.gltf" && problems.size() == 2);

    // Not a model of its own, but cooked like one
    asset::CookedModel cooked, back;
    std::string error;
    TEST_CHECK(asset::importModel(movesFile, cooked, nullptr, error) && cooked.lods.empty() && cooked.clips.size() == 2 && cooked.clips[0].keyed.size() == cooked.skeleton.joints.size());
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), back, error) && back.clips.size() == 2 && back.clips[1].keyed == cooked.clips[1].keyed);
    asset::CookedModel a, b, reference;
    TEST_CHECK(asset::importModel(assets + "models/a.gltf", a, nullptr, error) && asset::importModel(assets + "models/b.gltf", b, nullptr, error) &&
               asset::importModel(assets + "models/own.gltf", reference, nullptr, error));
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(b), back, error) && back.animations.size() == 1 && back.scale == 2.0f);

    const auto file = std::make_shared<const asset::AnimationFile>(asset::AnimationFile{cooked.skeleton, cooked.clips, cooked.scale});
    problems.clear();
    TEST_CHECK(asset::shareClips(file, a.skeleton, a.scale, a.clips, problems) == 2 && asset::shareClips(file, b.skeleton, b.scale, b.clips, problems) == 2 && problems.empty());
    TEST_CHECK(a.clips[0].poses.empty() && a.clips[0].shared.get() == &file->clips[0] && b.clips[0].shared == a.clips[0].shared);
    std::vector<asset::JointPose> got, want;
    bool same = reference.skeleton.joints.size() == a.skeleton.joints.size() && reference.clips.size() == 2, twice = true;
    for (u32 k = 0; same && k < 2; ++k)
        for (u32 tick = 0; tick < 130; ++tick) { // the simulation's sampling, bit for bit
            asset::samplePoseTick(a.skeleton, a.clips[k], tick, 60, false, got);
            asset::samplePoseTick(reference.skeleton, reference.clips[k], tick, 60, false, want);
            same = same && std::memcmp(got.data(), want.data(), got.size() * sizeof(asset::JointPose)) == 0;
            asset::samplePoseTick(b.skeleton, b.clips[k], tick, 60, false, want);
            for (const char* name : {"hips", "body14", "body3"}) { // b is twice as large
                const i32 i = asset::findJoint(a.skeleton, name), j = asset::findJoint(b.skeleton, name);
                twice = twice && length(got[static_cast<size_t>(i)].translation * 2.0f - want[static_cast<size_t>(j)].translation) < 1e-5f &&
                        std::memcmp(&got[static_cast<size_t>(i)].rotation, &want[static_cast<size_t>(j)].rotation, sizeof(Quat)) == 0;
            }
        }
    TEST_CHECK(same && twice);
    const i32 hips = asset::findJoint(a.skeleton, "hips");
    const asset::RootMotion moved = asset::bakeRootMotion(a.skeleton, a.clips[1], hips, 1.0f, 1.0f, true, 60);
    TEST_CHECK(moved.at == asset::bakeRootMotion(reference.skeleton, reference.clips[1], hips, 1.0f, 1.0f, true, 60).at && moved.ticks() == 120 && moved.travel().z == -1000);
    TEST_CHECK(length(asset::clipRootTravel(a.skeleton, a.clips[1], hips) - Vec3{0, 0, 1}) < 1e-5f);
    TEST_CHECK(asset::shareClips(file, a.skeleton, a.scale, a.clips, problems) == 0 && problems.size() == 2); // the names are taken

    // What doesn't fit is said
    problems.clear();
    std::vector<asset::AnimationClip> none;
    asset::Skeleton other;
    other.joints.resize(1);
    other.joints[0].name = "wheel";
    TEST_CHECK(asset::shareClips(file, other, 1.0f, none, problems) == 0 && problems.size() == 1);

    // Through the cache: both models share, a changed file reaches both without their meshes being read again, the file itself isn't a model
    const std::string project = projectRoot();
    setProjectRoot(dir);
    {
        asset::ModelCache models;
        const asset::Model *one = models.get("models/a.gltf"), *two = models.get("models/b.gltf");
        TEST_CHECK(one && two && one->clips.size() == 2 && two->clips.size() == 2 && one->clips[1].shared && one->clips[1].shared == two->clips[1].shared);
        TEST_CHECK(!models.get("models/moves of all.gltf") && models.reloadChanged().empty());
        moves.clips[1].first = "stride";
        TEST_CHECK(moves.write(movesFile) && writeTextFile(assets + "models/moves of all.gltf.import", "@format import 1\n")); // a new stamp even within one clock step
        TEST_CHECK(models.reloadChanged().size() == 2 && one->clips.size() == 2 && asset::findClip(one->clips, "stride") && !asset::findClip(one->clips, "step") &&
                   asset::findClip(one->clips, "stride")->shared == asset::findClip(two->clips, "stride")->shared);
    }
    // As packed: cooked files only, read on workers
    const std::string packed = dir + "/packed";
    TEST_CHECK(createDirectories(packed + "/assets/models"));
    for (const char* name : {"a.gltf", "b.gltf", "moves of all.gltf"}) {
        TEST_CHECK(asset::importModel(assets + "models/" + name, cooked, nullptr, error));
        TEST_CHECK(writeTextFile(packed + "/assets/models/" + name + asset::kCookedModelSuffix, asset::writeCookedModel(cooked)));
    }
    setProjectRoot(packed);
    {
        asset::ModelCache models;
        models.setStreaming(true);
        models.view("models/a.gltf"), models.view("models/b.gltf");
        while (models.pending()) models.pump(1000.0);
        const asset::Model *one = models.view("models/a.gltf"), *two = models.view("models/b.gltf");
        TEST_CHECK(one && two && one->clips.size() == 2 && two->clips.size() == 2 && one->clips[0].shared && one->clips[0].shared == two->clips[0].shared);
    }
    setProjectRoot(project);
}

// ---------------------------------------------------------------- Retargeting (asset/Retarget.h)

// Joints as "name parent": a skeleton that only has names
asset::Skeleton named(std::initializer_list<std::pair<const char*, i32>> joints) {
    asset::Skeleton s;
    for (const auto& [name, parent] : joints) {
        asset::Skeleton::Joint j;
        j.name = name;
        j.parent = parent;
        s.joints.push_back(j);
    }
    return s;
}
std::string bonesOf(const asset::Skeleton& s, std::initializer_list<const char*> bones) {
    std::string out;
    for (const char* b : bones) {
        const i32 at = s.human.empty() ? -1 : s.human[static_cast<size_t>(asset::humanBoneNamed(b))];
        out += (out.empty() ? "" : "|") + (at < 0 ? std::string("-") : s.joints[static_cast<size_t>(at)].name);
    }
    return out;
}

TEST_CASE(asset, human_bone_names) {
    std::vector<std::string> problems;
    const auto guessed = [&](asset::Skeleton s, std::initializer_list<const char*> bones) {
        asset::mapHumanBones(s, {}, {}, problems);
        return bonesOf(s, bones);
    };
    const auto trunk = {"hips", "spine", "chest", "upperChest", "neck", "head"};
    const auto left = {"leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand", "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes"};
    const asset::Skeleton mixamo = named({{"mixamorig:Hips", -1}, {"mixamorig:Spine", 0}, {"mixamorig:Spine1", 1}, {"mixamorig:Spine2", 2}, {"mixamorig:Neck", 3}, {"mixamorig:Head", 4}, {"mixamorig:HeadTop_End", 5},
        {"mixamorig:LeftShoulder", 3}, {"mixamorig:LeftArm", 7}, {"mixamorig:LeftForeArm", 8}, {"mixamorig:LeftHand", 9}, {"mixamorig:LeftHandThumb1", 10}, {"mixamorig:LeftHandThumb2", 11}, {"mixamorig:LeftHandThumb3", 12},
        {"mixamorig:LeftHandThumb4", 13}, {"mixamorig:LeftHandPinky1", 10}, {"mixamorig:RightShoulder", 3}, {"mixamorig:RightArm", 16}, {"mixamorig:LeftUpLeg", 0}, {"mixamorig:LeftLeg", 18}, {"mixamorig:LeftFoot", 19},
        {"mixamorig:LeftToeBase", 20}, {"mixamorig:RightUpLeg", 0}, {"mixamorig:RightLeg", 22}});
    TEST_CHECK(guessed(mixamo, trunk) == "mixamorig:Hips|mixamorig:Spine|mixamorig:Spine1|mixamorig:Spine2|mixamorig:Neck|mixamorig:Head");
    TEST_CHECK(guessed(mixamo, left) == "mixamorig:LeftShoulder|mixamorig:LeftArm|mixamorig:LeftForeArm|mixamorig:LeftHand|mixamorig:LeftUpLeg|mixamorig:LeftLeg|mixamorig:LeftFoot|mixamorig:LeftToeBase");
    TEST_CHECK(guessed(mixamo, {"leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal", "leftLittleProximal", "rightLowerLeg", "rightHand"}) ==
               "mixamorig:LeftHandThumb1|mixamorig:LeftHandThumb2|mixamorig:LeftHandThumb3|mixamorig:LeftHandPinky1|mixamorig:RightLeg|-");
    // Rigify's deform bones: the spine is hips, trunk, neck and head; limbs are in two halves
    const asset::Skeleton rigify = named({{"DEF-spine", -1}, {"DEF-spine.001", 0}, {"DEF-spine.002", 1}, {"DEF-spine.003", 2}, {"DEF-spine.004", 3}, {"DEF-spine.005", 4}, {"DEF-spine.006", 5}, {"DEF-pelvis.L", 0},
        {"DEF-shoulder.L", 3}, {"DEF-upper_arm.L", 8}, {"DEF-upper_arm.L.001", 9}, {"DEF-forearm.L", 10}, {"DEF-forearm.L.001", 11}, {"DEF-hand.L", 12}, {"DEF-f_index.01.L", 13}, {"DEF-thumb.01.L", 13},
        {"DEF-shoulder.R", 3}, {"DEF-upper_arm.R", 16}, {"DEF-thigh.L", 0}, {"DEF-thigh.L.001", 18}, {"DEF-shin.L", 19}, {"DEF-foot.L", 20}, {"DEF-toe.L", 21}, {"DEF-thigh.R", 0}});
    TEST_CHECK(guessed(rigify, trunk) == "DEF-spine|DEF-spine.001|DEF-spine.002|DEF-spine.003|DEF-spine.004|DEF-spine.006");
    TEST_CHECK(guessed(rigify, left) == "DEF-shoulder.L|DEF-upper_arm.L|DEF-forearm.L|DEF-hand.L|DEF-thigh.L|DEF-shin.L|DEF-foot.L|DEF-toe.L");
    TEST_CHECK(guessed(rigify, {"leftIndexProximal", "leftIndexIntermediate"}) == "DEF-f_index.01.L|-");
    const asset::Skeleton unreal = named({{"root", -1}, {"pelvis", 0}, {"spine_01", 1}, {"spine_02", 2}, {"spine_03", 3}, {"spine_04", 4}, {"spine_05", 5}, {"neck_01", 6}, {"neck_02", 7}, {"head", 8}, {"clavicle_l", 6},
        {"upperarm_l", 10}, {"upperarm_twist_01_l", 11}, {"lowerarm_l", 11}, {"hand_l", 13}, {"index_metacarpal_l", 14}, {"index_01_l", 15}, {"clavicle_r", 6}, {"upperarm_r", 17}, {"thigh_l", 1}, {"calf_l", 19},
        {"foot_l", 20}, {"ball_l", 21}, {"thigh_r", 1}, {"ik_hand_l", 0}});
    TEST_CHECK(guessed(unreal, trunk) == "pelvis|spine_01|spine_03|spine_05|neck_01|head" && guessed(unreal, left) == "clavicle_l|upperarm_l|lowerarm_l|hand_l|thigh_l|calf_l|foot_l|ball_l");
    TEST_CHECK(guessed(unreal, {"leftIndexProximal"}) == "index_01_l");
    const asset::Skeleton vroid = named({{"Root", -1}, {"J_Bip_C_Hips", 0}, {"J_Bip_C_Spine", 1}, {"J_Bip_C_Chest", 2}, {"J_Bip_C_UpperChest", 3}, {"J_Bip_C_Neck", 4}, {"J_Bip_C_Head", 5}, {"J_Sec_Hair1_01", 6},
        {"J_Bip_L_Shoulder", 4}, {"J_Bip_L_UpperArm", 8}, {"J_Bip_L_LowerArm", 9}, {"J_Bip_L_Hand", 10}, {"J_Bip_L_Little1", 11}, {"J_Bip_R_UpperArm", 4}, {"J_Bip_L_UpperLeg", 1}, {"J_Bip_L_LowerLeg", 14},
        {"J_Bip_L_Foot", 15}, {"J_Bip_L_ToeBase", 16}, {"J_Bip_R_UpperLeg", 1}});
    TEST_CHECK(guessed(vroid, trunk) == "J_Bip_C_Hips|J_Bip_C_Spine|J_Bip_C_Chest|J_Bip_C_UpperChest|J_Bip_C_Neck|J_Bip_C_Head");
    TEST_CHECK(guessed(vroid, left) == "J_Bip_L_Shoulder|J_Bip_L_UpperArm|J_Bip_L_LowerArm|J_Bip_L_Hand|J_Bip_L_UpperLeg|J_Bip_L_LowerLeg|J_Bip_L_Foot|J_Bip_L_ToeBase");
    const asset::Skeleton max = named({{"Bip001", -1}, {"Bip001 Pelvis", 0}, {"Bip001 Spine", 1}, {"Bip001 Spine1", 2}, {"Bip001 Neck", 3}, {"Bip001 Head", 4}, {"Bip001 L Clavicle", 4}, {"Bip001 L UpperArm", 6},
        {"Bip001 L Forearm", 7}, {"Bip001 L Hand", 8}, {"Bip001 L Finger0", 9}, {"Bip001 L Finger01", 10}, {"Bip001 L Finger1", 9}, {"Bip001 R UpperArm", 4}, {"Bip001 L Thigh", 1}, {"Bip001 L Calf", 14}, {"Bip001 L Foot", 15},
        {"Bip001 L Toe0", 16}, {"Bip001 R Thigh", 1}});
    TEST_CHECK(guessed(max, left) == "Bip001 L Clavicle|Bip001 L UpperArm|Bip001 L Forearm|Bip001 L Hand|Bip001 L Thigh|Bip001 L Calf|Bip001 L Foot|Bip001 L Toe0");
    TEST_CHECK(guessed(max, {"hips", "leftThumbProximal", "leftThumbDistal", "leftIndexProximal"}) == "Bip001 Pelvis|Bip001 L Finger0|Bip001 L Finger01|Bip001 L Finger1");
    const asset::Skeleton mmd = named({{"センター", -1}, {"上半身", 0}, {"上半身2", 1}, {"首", 2}, {"頭", 3}, {"左肩", 2}, {"左腕", 5}, {"左腕捩", 6}, {"左ひじ", 7}, {"左手首", 8}, {"左人指１", 9}, {"右腕", 2}, {"下半身", 0},
        {"左足", 12}, {"左ひざ", 13}, {"左足首", 14}, {"左つま先", 15}, {"右足", 12}, {"左足ＩＫ", 0}});
    TEST_CHECK(guessed(mmd, trunk) == "下半身|上半身|上半身2|-|首|頭" && guessed(mmd, left) == "左肩|左腕|左ひじ|左手首|左足|左ひざ|左足首|左つま先" && guessed(mmd, {"leftIndexProximal"}) == "左人指１");
    // The sample hero, a name in front of every joint, one joint per limb, and what is no human
    const asset::Skeleton hero = named({{"root", -1}, {"Pelvis", 0}, {"Chest", 0}, {"Head", 0}, {"UpperArmL", 0}, {"LowerArmL", 0}, {"UpperArmR", 0}, {"ThighL", 0}, {"ShinL", 0}, {"ThighR", 0}});
    TEST_CHECK(guessed(hero, {"hips", "spine", "chest", "head", "leftUpperArm", "leftLowerArm", "leftUpperLeg", "leftLowerLeg"}) == "Pelvis|-|Chest|Head|UpperArmL|LowerArmL|ThighL|ShinL");
    TEST_CHECK(guessed(named({{"Mina_Hips", -1}, {"Mina_Spine", 0}, {"Mina_Head", 1}, {"Mina_Arm_L", 1}, {"Mina_Arm_R", 1}, {"Mina_Leg_L", 0}, {"Mina_Leg_R", 0}}), {"hips", "spine", "head", "leftUpperArm", "rightUpperLeg"}) ==
               "Mina_Hips|Mina_Spine|Mina_Head|Mina_Arm_L|Mina_Leg_R");
    asset::Skeleton dog = named({{"body", -1}, {"neck", 0}, {"head", 1}, {"tail", 0}, {"wheel_L", 0}});
    asset::mapHumanBones(dog, {}, {}, problems);
    TEST_CHECK(dog.human.empty() && problems.empty());

    // Lines of the sidecar on top, and what the file says itself instead of the names
    asset::Skeleton odd = named({{"a", -1}, {"b", 0}, {"c d", 1}, {"head", 1}});
    asset::mapHumanBones(odd, {}, {{"hips", "a"}, {"leftUpperArm", "c d"}, {"tail", "b"}, {"spine", "x"}, {"head", "none"}}, problems);
    TEST_CHECK(problems.size() == 2 && bonesOf(odd, {"hips", "spine", "leftUpperArm", "head"}) == "a|-|c d|-");
    asset::mapHumanBones(odd, {{"hips", 1}, {"head", 3}, {"leftUpperLeg", 2}, {"rightUpperLeg", 0}}, {}, problems);
    TEST_CHECK(bonesOf(odd, {"hips", "head", "leftUpperLeg", "rightUpperLeg"}) == "b|head|c d|a");
    problems.clear();
    const asset::ImportOptions options = asset::readImportOptions("@format import 1\nbone hips my  hip bone\nbone tail x\nbone head\nbone leftFoot none\n", "x", problems);
    TEST_CHECK(options.bones.size() == 2 && options.bones[0].second == "my  hip bone" && options.bones[1].second == "none" && problems.size() == 2);

    // Joints by another skeleton's names, for .anim files
    asset::Skeleton s = hero, m = mixamo;
    asset::mapHumanBones(s, {}, {}, problems), asset::mapHumanBones(m, {}, {}, problems);
    TEST_CHECK(asset::findJoint(s, "hips") == 1 && asset::findJoint(s, "spine") == 2 && asset::findJoint(s, "mixamorig:LeftLeg") == 8 && asset::findJoint(s, "leg.L") == 7 && asset::findJoint(s, "hand.L") < 0 && asset::findJoint(s, "tail") < 0);
    TEST_CHECK(asset::findJoint(m, "chest") == 2 && asset::findJoint(m, "upperChest") == 3 && asset::findJoint(m, "upper_arm.R") == 17 && asset::findJoint(hero, "hips") < 0);
}

// The same person in two rigs: `plain` stands with hanging arms, its axes along the model's. `posed` stands in a T pose, twice as large, each joint
// turned its own way, looking the other way, its arms with a joint between. Names as in Blender and in VRoid
TEST_CASE(asset, retarget) {
    const std::string dir = executableDirectory() + "/test_retarget", assets = dir + "/assets/";
    TEST_CHECK(createDirectories(assets + "models"));
    struct Joint {
        const char *name, *other;
        i32 parent;
        Vec3 at;      // plain's, in the model
        Vec3 tpose;   // posed's, before it is turned and enlarged
    };
    // A file of MealKit's: looking along -z in glTF, left at -x
    static constexpr u32 kCount = 14;
    const Joint body[kCount] = {{"hips", "J_Bip_C_Hips", -1, {0, 1, 0}, {0, 1, 0}}, {"spine", "J_Bip_C_Spine", 0, {0, 1.2f, 0}, {0, 1.2f, 0}}, {"head", "J_Bip_C_Head", 1, {0, 1.6f, 0}, {0, 1.6f, 0}},
        {"upper_arm.L", "J_Bip_L_UpperArm", 1, {-0.2f, 1.5f, 0}, {-0.2f, 1.5f, 0}}, {"forearm.L", "J_Bip_L_LowerArm", 3, {-0.2f, 1.2f, 0}, {-0.5f, 1.5f, 0}}, {"hand.L", "J_Bip_L_Hand", 4, {-0.2f, 0.95f, 0}, {-0.75f, 1.5f, 0}},
        {"upper_arm.R", "J_Bip_R_UpperArm", 1, {0.2f, 1.5f, 0}, {0.2f, 1.5f, 0}}, {"forearm.R", "J_Bip_R_LowerArm", 6, {0.2f, 1.2f, 0}, {0.5f, 1.5f, 0}},
        {"thigh.L", "J_Bip_L_UpperLeg", 0, {-0.1f, 0.9f, 0}, {-0.1f, 0.9f, 0}}, {"shin.L", "J_Bip_L_LowerLeg", 8, {-0.1f, 0.5f, 0}, {-0.1f, 0.5f, 0}}, {"foot.L", "J_Bip_L_Foot", 9, {-0.1f, 0.1f, 0}, {-0.1f, 0.1f, 0}},
        {"toe.L", "J_Bip_L_ToeBase", 10, {-0.1f, 0, -0.15f}, {-0.1f, 0, -0.15f}}, {"thigh.R", "J_Bip_R_UpperLeg", 0, {0.1f, 0.9f, 0}, {0.1f, 0.9f, 0}}, {"foot.R", "J_Bip_R_Foot", 12, {0.1f, 0.1f, 0}, {0.1f, 0.1f, 0}}};
    GltfFile moves, avatar;
    moves.nodes.push_back({"rig", -1, {}, {1, 1, 1}, {}, -1, -1}), avatar.nodes = moves.nodes;
    for (u32 j = 0; j < kCount; ++j) { // node j + 1
        const Joint& b = body[j];
        moves.nodes.push_back({b.name, b.parent + 1, b.parent >= 0 ? b.at - body[b.parent].at : b.at, {1, 1, 1}, {}, -1, -1});
        const auto turned = [&](i32 k) { return quatFromAxisAngle(normalize(Vec3{1, static_cast<f32>(k % 3) - 1.0f, 0.5f}), 0.7f * static_cast<f32>(k + 1)); }; // in the model
        const auto place = [&](i32 k) { const Vec3 p = body[k].tpose * 2.0f; return Vec3{-p.x, p.y, -p.z}; };
        const Quat own = turned(static_cast<i32>(j)), up = b.parent >= 0 ? turned(b.parent) : Quat{}, toUp{-up.x, -up.y, -up.z, up.w};
        avatar.nodes.push_back({b.other, b.parent + 1, rotate(toUp, place(static_cast<i32>(j)) - (b.parent >= 0 ? place(b.parent) : Vec3{})), {1, 1, 1}, toUp * own, -1, -1});
    }
    avatar.nodes.push_back({"J_Sec_Hair", 3, {0, 0.1f, 0}, {1, 1, 1}, {}, -1, -1});
    GltfFile::Skin skin;
    std::vector<u32> triangles;
    std::vector<Vec3> places;
    for (u32 j = 0; j <= kCount; ++j) {
        const Mat4 w = avatar.world(j + 1);
        skin.joints.push_back(j + 1);
        skin.inverseBind.push_back(inverseOfMove(w));
        places.push_back({w.m[3][0], w.m[3][1], w.m[3][2]});
        triangles.push_back(j);
    }
    const u32 mesh = avatar.addMesh(triangles, &skin, places);
    avatar.skins.push_back(skin);
    avatar.nodes.push_back({"mesh", -1, {}, {1, 1, 1}, {}, static_cast<i32>(mesh), 0});
    const Quat bow = quatFromAxisAngle({1, 0, 0}, -0.5f), raise = quatFromAxisAngle({0, 0, 1}, -2.0f), bend = quatFromAxisAngle({1, 0, 0}, 1.0f), kick = quatFromAxisAngle({1, 0, 0}, 0.8f);
    const auto turn = [](u32 node, Quat q) { return GltfFile::Channel{node, true, {0, 0, 0, 1, q.x, q.y, q.z, q.w}}; };
    moves.clips = {{"act", {{1, false, {0, 1, 0, 0.1f, 0.8f, -0.5f}}, turn(2, bow), turn(4, raise), turn(5, bend), turn(9, kick)}}, {"stand", {turn(3, {})}}};
    TEST_CHECK(moves.write(assets + "models/moves.gltf") && avatar.write(assets + "models/avatar.gltf") && writeTextFile(assets + "models/avatar.gltf.import", "@format import 1\nanimations models/moves.gltf\n"));

    asset::CookedModel from, to, back;
    std::string error;
    TEST_CHECK(asset::importModel(assets + "models/moves.gltf", from, nullptr, error) && asset::importModel(assets + "models/avatar.gltf", to, nullptr, error));
    TEST_CHECK(from.skeleton.human.size() == asset::kHumanBones && to.skeleton.human.size() == asset::kHumanBones && length(to.skeleton.joints[3].tip) > 0.01f);
    TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(to), back, error) && back.skeleton.human == to.skeleton.human && back.skeleton.joints[3].tip.x == to.skeleton.joints[3].tip.x);
    const std::vector<asset::BonePair> pairs = asset::pairBones(from.skeleton, to.skeleton);
    TEST_CHECK(pairs.size() == kCount && !asset::sameRig(from.skeleton, to.skeleton, pairs, 1.0f) && asset::sameRig(from.skeleton, from.skeleton, asset::pairBones(from.skeleton, from.skeleton), 1.0f));
    const auto file = std::make_shared<const asset::AnimationFile>(asset::AnimationFile{from.skeleton, from.clips, from.scale});
    std::vector<std::string> problems;
    TEST_CHECK(asset::shareClips(file, to.skeleton, to.scale, to.clips, problems) == 2 && problems.empty() && to.clips[0].fitted && to.clips[0].hasPoses(static_cast<u32>(to.skeleton.joints.size())));
    const i32 hair = asset::findJoint(to.skeleton, "J_Sec_Hair");
    TEST_CHECK(to.clips.size() == 2 && hair >= 0 && !to.clips[0].keyed[static_cast<size_t>(hair)] && to.clips[0].sharedJoints[static_cast<size_t>(hair)] < 0);

    // Every limb points the way it does in the clip (the other way round), lengths stay, and the hips travel twice as far
    f32 astray = 0.0f, stretched = 0.0f, travel = 0.0f;
    const auto place = [](const std::vector<Mat4>& m, i32 j) { return Vec3{m[static_cast<size_t>(j)].m[3][0], m[static_cast<size_t>(j)].m[3][1], m[static_cast<size_t>(j)].m[3][2]}; };
    for (u32 tick = 0; to.clips.size() == 2 && tick <= 30; ++tick) {
        std::vector<asset::JointPose> a, b, rest;
        std::vector<Mat4> want, has, stood;
        asset::samplePoseTick(from.skeleton, from.clips[0], tick, 30, false, a);
        asset::samplePoseTick(to.skeleton, to.clips[0], tick, 30, false, b);
        asset::restPose(to.skeleton, rest);
        asset::jointMatrices(from.skeleton, a, want), asset::jointMatrices(to.skeleton, b, has), asset::jointMatrices(to.skeleton, rest, stood);
        for (u32 j = 1; j < kCount; ++j) {
            const auto joint = [&](const asset::Skeleton& s, u32 k, bool other) { return asset::findJoint(s, other ? body[k].other : body[k].name); };
            const u32 p = static_cast<u32>(body[j].parent);
            const i32 a0 = joint(from.skeleton, p, false), a1 = joint(from.skeleton, j, false), b0 = joint(to.skeleton, p, true), b1 = joint(to.skeleton, j, true);
            const Vec3 d = place(want, a1) - place(want, a0), e = place(has, b1) - place(has, b0);
            astray = std::max(astray, length(normalize(Vec3{-d.x, d.y, -d.z}) - normalize(e)));
            stretched = std::max(stretched, std::fabs(length(e) - length(place(stood, b1) - place(stood, b0))));
        }
        const Vec3 went = place(want, asset::findJoint(from.skeleton, "hips")) - Vec3{0, 1, 0}, goes = place(has, asset::findJoint(to.skeleton, "J_Bip_C_Hips")) - Vec3{0, 2, 0};
        travel = std::max(travel, length(goes - Vec3{-went.x, went.y, -went.z} * 2.0f));
    }
    TEST_CHECK(astray < 2e-3f && stretched < 1e-4f && travel < 1e-4f);
    // The parts of a ragdoll, all below one root, stay together
    asset::Skeleton loose = from.skeleton;
    std::vector<asset::JointPose> rest;
    std::vector<Mat4> at;
    asset::restPose(from.skeleton, rest), asset::jointMatrices(from.skeleton, rest, at);
    asset::Skeleton::Joint root;
    root.name = "root";
    for (size_t j = 0; j < loose.joints.size(); ++j) loose.joints[j].parent = 0, loose.joints[j].rest = {place(at, static_cast<i32>(j)), {}, {1, 1, 1}}, loose.joints[j].name = "my_" + loose.joints[j].name;
    loose.joints.insert(loose.joints.begin(), root);
    asset::mapHumanBones(loose, {}, {}, problems);
    std::vector<asset::AnimationClip> clips;
    TEST_CHECK(asset::shareClips(file, loose, 1.0f, clips, problems) == 2 && problems.empty());
    f32 apart = clips.size() == 2 ? 0.0f : 1.0f;
    for (const f32 t : {0.0f, 0.4f, 1.0f}) {
        if (clips.size() != 2) break;
        std::vector<asset::JointPose> a, b;
        std::vector<Mat4> want, has;
        asset::samplePose(from.skeleton, from.clips[0], t, false, a), asset::samplePose(loose, clips[0], t, false, b);
        asset::jointMatrices(from.skeleton, a, want), asset::jointMatrices(loose, b, has);
        for (size_t j = 0; j < want.size(); ++j) apart = std::max(apart, length(place(want, static_cast<i32>(j)) - place(has, static_cast<i32>(j) + 1)));
    }
    TEST_CHECK(apart < 1e-3f);

    // Through the cache, and a bone named by hand
    const std::string project = projectRoot();
    setProjectRoot(dir);
    {
        asset::ModelCache models;
        const asset::Model* model = models.get("models/avatar.gltf");
        TEST_CHECK(model && model->clips.size() == 2 && asset::findClip(model->clips, "act")->fitted);
        TEST_CHECK(writeTextFile(assets + "models/moves.gltf.import", "@format import 1\nbone head none\n"));
        TEST_CHECK(models.reloadChanged().size() == 1 && model->clips.size() == 1); // "stand" only moved the head
        TEST_CHECK(removeFile(assets + "models/moves.gltf.import"));
    }
    setProjectRoot(project);
}

// An avatar with a face (a corner triangle per joint, three shape keys) and a hat. VRM 1.0 files look along +z, 0.x ones along -z
GltfFile avatar(bool one) {
    const auto at = [&](f32 x, f32 y, f32 z) { return one ? Vec3{-x, y, -z} : Vec3{x, y, z}; };
    const auto turned = [&](Quat q) { return one ? Quat{-q.x, q.y, -q.z, q.w} : q; };
    GltfFile f;
    f.nodes.push_back({"pelvis", -1, at(0, 1, 0), {1, 1, 1}, {}, -1, -1});
    f.nodes.push_back({"neck end", 0, at(0, 0.5f, 0.1f), {1, 1, 1}, turned(quatFromAxisAngle({1, 0, 0}, 0.3f)), -1, -1});
    f.nodes.push_back({"eye.L", 1, at(-0.03f, 0.1f, -0.1f), {1, 1, 1}, turned(quatFromAxisAngle({0, 0, 1}, 0.2f)), -1, -1});
    f.nodes.push_back({"eye.R", 1, at(0.03f, 0.1f, -0.1f), {1, 1, 1}, {}, -1, -1});
    GltfFile::Skin skin;
    skin.joints = {0, 1, 2, 3};
    std::vector<Vec3> places;
    for (u32 j : skin.joints) {
        skin.inverseBind.push_back(inverseOfMove(f.world(j)));
        const Mat4 w = f.world(j);
        places.push_back({w.m[3][0], w.m[3][1], w.m[3][2]});
    }
    f.addMesh({0, 1, 2, 3}, &skin, places);
    f.addMesh({}, nullptr, {Vec3{}});
    for (Vec3& c : f.corners) { // the triangles stand the same way in both
        const size_t i = static_cast<size_t>(&c - f.corners.data());
        if (one && i % 3 == 1) c.x -= 0.2f;
    }
    f.skins.push_back(std::move(skin));
    f.nodes.push_back({"face", -1, {}, {1, 1, 1}, {}, 0, 0});
    f.nodes.push_back({"hat", 1, at(0, 0.2f, 0), {1, 1, 1}, {}, 1, -1});
    f.shapes.push_back({std::vector<Vec3>(12), std::vector<Vec3>(12), std::vector<Vec3>(12)});
    f.shapes[0][0][3] = at(0, -0.1f, 0);                  // mouth
    f.shapes[0][1][4] = at(0, 0, -0.2f);                  // lids
    f.shapes[0][2][3] = f.shapes[0][2][5] = at(0.1f, 0, 0); // smile
    f.materials = {0, 1};
    const f32 s = one ? -0.38268343f : 0.38268343f;
    f.clips = {{"nod", {{1, true, {0, 0, 0, 1, s, 0, 0, 0.92387953f}}, {0, false, one ? std::vector<f32>{0, 1, 0, 0, 1, 2} : std::vector<f32>{0, 1, 0, 0, 1, -2}}}}};
    const std::string picture = R"(,"images":[{"bufferView":0,"mimeType":"image/png"}],"textures":[{"source":0},{"source":0}])";
    if (one)
        f.more = picture + R"(,"materials":[{"name":"skin","pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"extensions":{"KHR_materials_unlit":{},
"VRMC_materials_mtoon":{"specVersion":"1.0","shadeColorFactor":[0.5,0.25,0.125],"shadeMultiplyTexture":{"index":1},"shadingToonyFactor":0.8,"shadingShiftTexture":{"index":1,"scale":0.5},"outlineWidthMode":"worldCoordinates","outlineWidthFactor":0.002,"outlineWidthMultiplyTexture":{"index":0},"matcapTexture":{"index":0},"rimMultiplyTexture":{"index":1},"matcapFactor":[1,0.5,1],"parametricRimColorFactor":[0,1,0],"parametricRimFresnelPowerFactor":3}}},
{"name":"cloth","emissiveFactor":[1,1,1],"normalTexture":{"index":0},"pbrMetallicRoughness":{"baseColorTexture":{"index":1,"texCoord":0,"extensions":{"KHR_texture_transform":{"texCoord":1,"offset":[0.25,0.5],"scale":[2,3]}}}},"extensions":{"KHR_materials_unlit":{}}}],
"extensions":{"VRMC_vrm":{"specVersion":"1.0","humanoid":{"humanBones":{"hips":{"node":0},"head":{"node":1},"leftEye":{"node":2},"rightEye":{"node":3},"jaw":{"node":99}}},
"expressions":{"preset":{"aa":{"morphTargetBinds":[{"node":4,"index":0,"weight":1}]},
"happy":{"isBinary":true,"overrideMouth":"block","overrideBlink":"blend","morphTargetBinds":[{"node":4,"index":2,"weight":0.5},{"node":4,"index":0,"weight":1},{"node":4,"index":77,"weight":1}]},
"blink":{"morphTargetBinds":[{"node":4,"index":1,"weight":1}]},"lookLeft":{"morphTargetBinds":[{"node":5,"index":0,"weight":1}]}}},
"lookAt":{"type":"bone","offsetFromHeadBone":[0,0.1,0.05],"rangeMapHorizontalInner":{"inputMaxValue":90,"outputScale":8},"rangeMapHorizontalOuter":{"inputMaxValue":45,"outputScale":12},
"rangeMapVerticalDown":{"inputMaxValue":90,"outputScale":10},"rangeMapVerticalUp":{"inputMaxValue":90,"outputScale":9}}}})";
    else
        f.more = picture + R"(,"materials":[{"name":"skin","pbrMetallicRoughness":{"metallicFactor":1,"baseColorTexture":{"index":0}}},{"name":"cloth","pbrMetallicRoughness":{"baseColorTexture":{"index":1}}}],
"extensions":{"VRM":{"specVersion":"0.0","humanoid":{"humanBones":[{"bone":"hips","node":0},{"bone":"head","node":1},{"bone":"leftEye","node":2},{"bone":"rightEye","node":3}]},
"blendShapeMaster":{"blendShapeGroups":[{"name":"A","presetName":"a","binds":[{"mesh":0,"index":0,"weight":100}]},
{"name":"Joy","presetName":"joy","isBinary":true,"binds":[{"mesh":0,"index":2,"weight":50},{"mesh":0,"index":0,"weight":100}]},
{"name":"BLINK","presetName":"unknown","binds":[{"mesh":0,"index":1,"weight":100}]}]},
"firstPerson":{"firstPersonBone":1,"firstPersonBoneOffset":{"x":0,"y":0.1,"z":0.05},"lookAtTypeName":"Bone","lookAtHorizontalInner":{"xRange":90,"yRange":8},"lookAtHorizontalOuter":{"xRange":45,"yRange":12},
"lookAtVerticalDown":{"xRange":90,"yRange":10},"lookAtVerticalUp":{"xRange":90,"yRange":9}},
"materialProperties":[{"name":"skin","shader":"VRM/MToon","floatProperties":{"_ShadeShift":0,"_ShadeToony":0.9,"_OutlineWidthMode":1,"_OutlineWidth":0.2,"_RimFresnelPower":3,"_RimLightingMix":1},"vectorProperties":{"_ShadeColor":[1,0.5,0,1],"_RimColor":[0,1,0,1],"_MainTex":[0,0,1,1]},"textureProperties":{"_MainTex":0,"_ShadeTexture":1,"_SphereAdd":0,"_RimTexture":1}},
{"name":"cloth","shader":"VRM/UnlitTexture","vectorProperties":{"_MainTex":[0.25,0.5,2,3]}}]}})";
    return f;
}

// Joints that follow others (VRMC_node_constraint)
TEST_CASE(asset, joint_constraints) {
    const auto near = [](Quat a, Quat b) { return std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w) > 1.0f - 1e-6f; };
    const Quat restA = quatFromAxisAngle(normalize(Vec3{1, 2, 0.5f}), 0.7f), restB = quatFromAxisAngle(normalize(Vec3{-1, 0.3f, 2}), 1.1f);
    asset::Skeleton s;
    for (const auto& [name, parent, rest] : {std::tuple{"root", -1, asset::JointPose{{0, 1, 0}, restB, {1, 1, 1}}}, std::tuple{"source", 0, asset::JointPose{{1, 0, 0}, restA, {1, 1, 1}}},
                                             std::tuple{"follower", 0, asset::JointPose{{-1, 0, 0}, restB, {1, 1, 1}}}, std::tuple{"after", 2, asset::JointPose{{0, 0.5f, 0}, restA, {1, 1, 1}}}}) {
        s.joints.emplace_back();
        s.joints.back().name = name;
        s.joints.back().parent = parent;
        s.joints.back().rest = rest;
    }
    using Kind = asset::ConstraintKind;
    const auto run = [&](std::vector<asset::JointConstraint> list, std::vector<asset::JointPose>& pose) {
        s.constraints = std::move(list);
        const u32 left = asset::linkConstraints(s);
        asset::constrainPose(s, pose);
        return left;
    };
    const Quat turn = quatFromAxisAngle(normalize(Vec3{0.2f, 1, -0.4f}), 0.9f);
    std::vector<asset::JointPose> rest, pose;
    asset::restPose(s, rest);
    // At rest nothing moves, whichever kind
    for (const Kind kind : {Kind::Rotation, Kind::Roll}) {
        pose = rest;
        TEST_CHECK(run({{2, 1, kind, {0, 1, 0}, 1.0f}}, pose) == 0 && near(pose[2].rotation, restB));
    }
    // "after" follows a joint that follows, listed first
    pose = rest, pose[1].rotation = restA * turn;
    TEST_CHECK(run({{3, 2, Kind::Rotation, {}, 1.0f}, {2, 1, Kind::Rotation, {}, 1.0f}}, pose) == 0 && near(pose[2].rotation, restB * turn) && near(pose[3].rotation, restA * turn));
    pose = rest, pose[1].rotation = restA * turn;
    TEST_CHECK(run({{2, 1, Kind::Rotation, {}, 0.5f}}, pose) == 0 && near(pose[2].rotation, nlerp(restB, restB * turn, 0.5f)));
    // The palette has them, the pose stays
    std::vector<Mat4> followed, posed;
    std::vector<asset::JointPose> before = rest;
    before[1].rotation = restA * turn;
    asset::jointMatrices(s, before, followed);
    TEST_CHECK(near(before[2].rotation, restB));
    asset::constrainPose(s, before);
    s.constraints.clear();
    asset::jointMatrices(s, before, posed);
    f32 worst = 0.0f;
    for (size_t j = 0; j < posed.size(); ++j)
        for (int i = 0; i < 16; ++i) worst = std::max(worst, std::abs(posed[j].m[i / 4][i % 4] - followed[j].m[i / 4][i % 4]));
    TEST_CHECK(worst < 1e-6f);
    // Roll: the turn around the axis comes along, bending across it doesn't
    const Quat around = quatFromAxisAngle({1, 0, 0}, 0.6f), across = quatFromAxisAngle({0, 1, 0}, 0.8f);
    s.joints[1].rest.rotation = restB; // the same axes: the amount can be told
    asset::restPose(s, rest);
    pose = rest, pose[1].rotation = restB * around;
    TEST_CHECK(run({{2, 1, Kind::Roll, {1, 0, 0}, 1.0f}}, pose) == 0 && near(pose[2].rotation, restB * around));
    pose = rest, pose[1].rotation = restB * across;
    TEST_CHECK(run({{2, 1, Kind::Roll, {1, 0, 0}, 1.0f}}, pose) == 0 && near(pose[2].rotation, restB));
    // Aim: the axis points at the source, wherever that goes
    pose = rest, pose[1].translation = {0.4f, 2, -1};
    TEST_CHECK(run({{2, 1, Kind::Aim, {0, 0, -1}, 1.0f}}, pose) == 0 && length(rotate(pose[2].rotation, {0, 0, -1}) - normalize(pose[1].translation - pose[2].translation)) < 1e-4f);
    // What can't work is left out: a circle, a joint that isn't there, one that follows itself, a second one, aiming at what it carries
    TEST_CHECK(run({{2, 1, Kind::Rotation, {}, 1.0f}, {1, 2, Kind::Rotation, {}, 1.0f}}, pose) == 2);
    TEST_CHECK(run({{2, 9, Kind::Rotation, {}, 1.0f}, {2, 2, Kind::Rotation, {}, 1.0f}, {2, 3, Kind::Aim, {1, 0, 0}, 1.0f}}, pose) == 3);
    TEST_CHECK(run({{2, 1, Kind::Rotation, {}, 1.0f}, {2, 0, Kind::Rotation, {}, 1.0f}}, pose) == 1 && s.constraints[0].source == 1);

    // From files: a plain model, and the same as a VRM 1.0, which is turned half around. The source is on no skin
    const std::string dir = executableDirectory() + "/test_constraints";
    TEST_CHECK(createDirectories(dir));
    std::string error;
    std::vector<Mat4> world[2];
    for (const bool avatar : {false, true}) {
        GltfFile f;
        f.nodes.push_back({"body", -1, {0, 1, 0}, {1, 1, 1}, restA, -1, -1, {}});
        f.nodes.push_back({"twist", 0, {0.5f, 0, 0}, {1, 1, 1}, {}, -1, -1, R"("VRMC_node_constraint":{"specVersion":"1.0","constraint":{"roll":{"source":3,"rollAxis":"X","weight":0.5}}})"});
        f.nodes.push_back({"eye", 1, {0.5f, 0, 0}, {1, 1, 1}, restB, -1, -1, R"("VRMC_node_constraint":{"specVersion":"1.0","constraint":{"aim":{"source":3,"aimAxis":"NegativeZ"}}})"});
        f.nodes.push_back({"arm", 0, {0.2f, 0.3f, 0.4f}, {1, 1, 1}, restB, -1, -1, {}});
        f.nodes.push_back({"odd", 2, {0, 0.1f, 0}, {1, 1, 1}, {}, -1, -1, R"("VRMC_node_constraint":{"specVersion":"1.0","constraint":{"rotation":{}}})"});
        GltfFile::Skin skin;
        skin.joints = {0, 1, 2, 4};
        skin.inverseBind.assign(4, Mat4::identity()); // only where the joints go is looked at
        f.skins.push_back(skin);
        const u32 mesh = f.addMesh({0, 1, 2, 3}, &skin, {{0, 1, 0}, {0.5f, 1, 0}, {1, 1, 0}, {1, 1.1f, 0}});
        f.nodes.push_back({"mesh", -1, {}, {1, 1, 1}, {}, static_cast<i32>(mesh), 0, {}});
        const Quat there = restB * turn;
        f.clips = {{"move", {{3, true, {restB.x, restB.y, restB.z, restB.w, there.x, there.y, there.z, there.w}}}}};
        if (avatar) f.more = R"(,"extensions":{"VRMC_vrm":{"specVersion":"1.0","humanoid":{"humanBones":{"hips":{"node":0}}}}})";
        const std::string file = dir + (avatar ? "/avatar.vrm" : "/plain.gltf");
        asset::CookedModel read, m;
        TEST_CHECK(f.write(file) && asset::importModel(file, read, nullptr, error) && asset::readCookedModel(asset::writeCookedModel(read), m, error));
        TEST_CHECK(m.skeleton.joints.size() == 5 && m.skeleton.constraints.size() == 2 && m.clips.size() == 1);
        if (m.clips.empty()) return;
        asset::samplePose(m.skeleton, m.clips[0], 1.0f, false, pose);
        asset::jointMatrices(m.skeleton, pose, world[avatar]);
        asset::CookedModel wrong = m;
        wrong.skeleton.constraints[0].source = 50;
        TEST_CHECK(!asset::readCookedModel(asset::writeCookedModel(wrong), read, error));
    }
    worst = 0.0f;
    for (size_t j = 0; j < world[0].size(); ++j)
        for (int i = 0; i < 16; ++i) worst = std::max(worst, std::abs(world[0][j].m[i / 4][i % 4] - world[1][j].m[i / 4][i % 4] * ((i / 4 + i % 4) % 2 ? -1.0f : 1.0f)));
    TEST_CHECK(worst < 1e-5f);
}

// VRM 0.x and 1.0: the same hair in both files swings by the same numbers
TEST_CASE(asset, vrm_springs) {
    const std::string dir = executableDirectory() + "/test_vrm_springs";
    TEST_CHECK(createDirectories(dir));
    asset::CookedModel m[2];
    std::string error;
    for (const bool one : {false, true}) {
        const auto at = [&](f32 x, f32 y, f32 z) { return one ? Vec3{-x, y, -z} : Vec3{x, y, z}; };
        GltfFile f;
        f.nodes.push_back({"hips", -1, at(0, 1, 0), {1, 1, 1}, {}, -1, -1});
        f.nodes.push_back({"head", 0, at(0, 0.5f, 0), {1, 1, 1}, one ? Quat{-0.14943813f, 0, 0, 0.98877108f} : Quat{0.14943813f, 0, 0, 0.98877108f}, -1, -1});
        f.nodes.push_back({"hair a", 1, at(0.02f, 0.1f, 0.1f), {1, 1, 1}, {}, -1, -1});
        f.nodes.push_back({"hair b", 2, at(0, -0.1f, 0.05f), {1, 1, 1}, {}, -1, -1});
        f.nodes.push_back({"hair tip", 3, at(0, -0.1f, 0), {1, 1, 1}, {}, -1, -1}); // on no skin
        GltfFile::Skin skin;
        skin.joints = {0, 1, 2, 3};
        std::vector<Vec3> places;
        for (u32 j : skin.joints) {
            const Mat4 w = f.world(j);
            skin.inverseBind.push_back(inverseOfMove(w));
            places.push_back({w.m[3][0], w.m[3][1], w.m[3][2]});
        }
        f.addMesh({0, 1, 2, 3}, &skin, places);
        f.skins.push_back(std::move(skin));
        f.nodes.push_back({"body", -1, {}, {1, 1, 1}, {}, 0, 0});
        f.more = one ? R"(,"extensions":{"VRMC_vrm":{"specVersion":"1.0","humanoid":{"humanBones":{"hips":{"node":0},"head":{"node":1}}}},
"VRMC_springBone":{"specVersion":"1.0","colliders":[{"node":1,"shape":{"sphere":{"offset":[-0.01,0.05,0.02],"radius":0.08}}},{"node":77,"shape":{"sphere":{"offset":[0,0,0],"radius":1}}},
{"node":0,"shape":{"capsule":{"offset":[0,0,0],"tail":[0,0.2,0],"radius":0.1}}}],"colliderGroups":[{"colliders":[0,1]},{"colliders":[2,9]}],
"springs":[{"center":0,"colliderGroups":[0,5],"joints":[{"node":2,"stiffness":1.5,"dragForce":0.6,"gravityPower":0.5,"gravityDir":[-0.6,-0.8,0.25],"hitRadius":0.03},{"node":3,"stiffness":1.5,"dragForce":0.6,
"gravityPower":0.5,"gravityDir":[-0.6,-0.8,0.25],"hitRadius":0.03},{"node":4}]},{"joints":[{"node":4},{"node":2},{"node":99}]}]}})"
                     : R"(,"extensions":{"VRM":{"specVersion":"0.0","humanoid":{"humanBones":[{"bone":"hips","node":0},{"bone":"head","node":1}]},
"secondaryAnimation":{"colliderGroups":[{"node":1,"colliders":[{"offset":{"x":0.01,"y":0.05,"z":0.02},"radius":0.08}]},{"node":-1,"colliders":[{"offset":{"x":0,"y":0,"z":0},"radius":1}]}],
"boneGroups":[{"comment":"hair","stiffiness":1.5,"gravityPower":0.5,"gravityDir":{"x":0.6,"y":-0.8,"z":0.25},"dragForce":0.6,"center":0,"hitRadius":0.03,"bones":[2,3,88],"colliderGroups":[0,1,9]},
{"stiffiness":9,"center":-1,"bones":[3],"colliderGroups":[]}]}}})";
        const std::string file = dir + (one ? "/one.vrm" : "/zero.vrm");
        removeFile(file + asset::kImportSuffix);
        asset::CookedModel cooked;
        TEST_CHECK(f.write(file) && asset::importModel(file, cooked, nullptr, error) && asset::readCookedModel(asset::writeCookedModel(cooked), m[one], error));
        const asset::SpringBones& s = m[one].springs;
        TEST_CHECK(s.joints.size() == 2 && s.colliders.size() == (one ? 2u : 1u) && asset::checkSprings(s, 4) && s.driver == std::vector<i32>({-1, -1, 0, 1}));
        if (s.joints.size() != 2) return;
        TEST_CHECK(s.chains[s.joints[0].chain].center == 0 && s.chains[s.joints[1].chain].colliders == std::vector<u32>({0}));
    }
    const auto near = [](Vec3 a, Vec3 b) { return length(a - b) < 1e-4f; };
    for (size_t i = 0; i < 2; ++i) {
        const asset::SpringJoint &a = m[0].springs.joints[i], &b = m[1].springs.joints[i];
        TEST_CHECK(a.joint == b.joint && a.stiffness == 1.5f && b.stiffness == 1.5f && a.drag == b.drag && a.radius == b.radius);
        TEST_CHECK(near(a.head, b.head) && near(a.tail, b.tail) && near(a.gravity, b.gravity) && near(a.gravity, Vec3{0.3f, -0.4f, 0.125f}));
    }
    const asset::SpringCollider &a = m[0].springs.colliders[0], &b = m[1].springs.colliders[0];
    TEST_CHECK(a.joint == 1 && b.joint == 1 && near(a.a, b.a) && near(a.b, b.b) && std::abs(a.radius - 0.08f) < 1e-5f);
    TEST_CHECK(near(m[0].springs.joints[1].head, Vec3{0.02f, 0, 0} + Vec3{0, m[0].springs.joints[1].head.y, m[0].springs.joints[1].head.z}));
    // The sidecar: a size of its own, springs over the file's, or none of them. The hash for connections stays: nothing of it is simulated
    asset::CookedModel other;
    const std::string file = dir + "/one.vrm", sidecar = file + asset::kImportSuffix;
    TEST_CHECK(writeTextFile(sidecar, "@format import 1\nscale 2\n") && asset::importModel(file, other, nullptr, error) && other.springs.joints.size() == 2);
    TEST_CHECK(other.springs.joints[0].stiffness == 3.0f && near(other.springs.joints[1].tail, m[1].springs.joints[1].tail * 2.0f) && std::abs(other.springs.colliders[0].radius - 0.16f) < 1e-5f);
    TEST_CHECK(writeTextFile(sidecar, "@format import 1\nspring 0.7 0.2 0.1 0.01 hair b\nspringcollider 0 0 0 0 0.1 0 0.05 hips\n") && asset::importModel(file, other, nullptr, error));
    TEST_CHECK(other.fileHash == m[1].fileHash && other.springs.joints.size() == 2 && other.springs.joints[0].stiffness == 1.5f && other.springs.joints[1].stiffness == 0.7f &&
               other.springs.chains[other.springs.joints[1].chain].colliders.size() == 3);
    TEST_CHECK(writeTextFile(sidecar, "@format import 1\nsprings off\n") && asset::importModel(file, other, nullptr, error) && !other.springs.valid() && other.springs.colliders.empty());
    removeFile(sidecar);
    asset::CookedModel wrong = m[0];
    wrong.springs.joints[0].joint = 50;
    TEST_CHECK(!asset::readCookedModel(asset::writeCookedModel(wrong), other, error) && asset::readCookedModel(asset::writeCookedModel(m[0]), other, error));
}

// VRM 0.x and 1.0: the same avatar in both loads the same, looking the way every model here does
TEST_CASE(asset, vrm) {
    const std::string dir = executableDirectory() + "/test_vrm";
    TEST_CHECK(createDirectories(dir + "/assets"));
    const auto picture = [](const void*, size_t, asset::TextureUsage, asset::CompressedTexture& out, std::string&) {
        out.width = out.height = 4;
        out.mipLevels = 1;
        out.data.resize(16);
        return true;
    };
    asset::CookedModel m[2];
    std::string error;
    for (const bool one : {false, true}) {
        const std::string file = dir + (one ? "/assets/one.vrm" : "/assets/zero.vrm");
        asset::CookedModel cooked;
        TEST_CHECK(avatar(one).write(file) && asset::importModel(file, cooked, picture, error));
        TEST_CHECK(asset::readCookedModel(asset::writeCookedModel(cooked), m[one], error));
        if (m[one].lods.empty() || m[one].materials.size() != 2 || m[one].morphs.size() < 3) {
            TEST_CHECK(false);
            return;
        }
        const asset::VrmData& v = m[one].vrm;
        TEST_CHECK(v.version == (one ? 2u : 1u) && v.bones.size() == 4 && m[one].skeleton.joints[static_cast<size_t>(asset::humanJoint(v, "head"))].name == "neck end" && asset::humanJoint(v, "jaw") == -1);
        TEST_CHECK(v.expressions.size() == 3 && m[one].morphs[0].name == "aa" && m[one].morphs[1].name == "happy" && m[one].morphs[2].name == "blink" && v.expressions[1].binary);
        TEST_CHECK(asset::findMorph(m[one].morphs, "key1") >= 3); // the shape keys themselves stay
        TEST_CHECK(v.lookAt.present && !v.lookAt.expressions && v.lookAt.outer.input == 45.0f && v.lookAt.outer.output == 12.0f && v.lookAt.up.output == 9.0f && length(v.lookAt.offset - Vec3{0, 0.1f, -0.05f}) < 1e-6f);

        const size_t skin = m[one].notes[0].name == "skin" ? 0 : 1, cloth = 1 - skin;
        const asset::MtoonData& toon = m[one].notes[skin].mtoon;
        TEST_CHECK(toon.used && toon.shadeTexture == m[one].materials[skin].baseColorTexture && m[one].textures.size() == (one ? 2u : 1u) && toon.outline == asset::MtoonOutline::World && std::abs(toon.outlineWidth - 0.002f) < 1e-6f && m[one].notes[skin].ignored.empty());
        TEST_CHECK(std::abs(toon.shadeColor[1] - (one ? 0.25f : 0.214041f)) < 1e-4f && std::abs(toon.shadingToony - (one ? 0.8f : 0.95f)) < 1e-4f);
        const asset::MaterialData& drawn = m[one].materials[skin];
        TEST_CHECK((drawn.features & asset::kMaterialToon) && (drawn.features & asset::kMaterialOutline) && drawn.shadeMultiplyTexture == toon.shadeTexture && drawn.shadeColor[1] == toon.shadeColor[1] && drawn.shadingToony == toon.shadingToony);
        TEST_CHECK(drawn.outlineWidthMode == asset::kOutlineWorld && drawn.outlineWidth == toon.outlineWidth && drawn.outlineSmoothNormals == 1 && drawn.outlineLightingMix == (one ? 1.0f : 0.0f));
        TEST_CHECK(one ? drawn.shadingShiftTexture == 1 && drawn.outlineWidthMultiplyTexture == 1 && drawn.shadingShiftTextureScale == 0.5f : drawn.shadingShiftTexture == asset::kNoTexture);
        TEST_CHECK(drawn.matcapTexture == m[one].materials[skin].baseColorTexture && drawn.matcapColor[1] == (one ? 0.5f : 1.0f) && drawn.rimMultiplyTexture < m[one].textures.size());
        TEST_CHECK(drawn.parametricRimColor[1] == 1.0f && drawn.parametricRimColor[0] == 0.0f && drawn.parametricRimFresnelPower == 3.0f && drawn.parametricRimLift == 0.0f && drawn.rimLightingMix == 1.0f);
        TEST_CHECK(!(m[one].materials[cloth].features & (asset::kMaterialToon | asset::kMaterialOutline)));
        TEST_CHECK(m[one].materials[skin].metallic == 0.0f && !(m[one].materials[skin].features & asset::kMaterialUnlit)); // MToon is lit
        TEST_CHECK((m[one].materials[cloth].features & asset::kMaterialUnlit) && m[one].materials[cloth].emissive[0] == 0.0f && m[one].materials[cloth].normalTexture == asset::kNoTexture && !m[one].notes[cloth].mtoon.used);
    }
    // Vertices by their uv: the corner's number; on the hat the second set, moved and scaled (0.x: the first, and v counted from below)
    u32 found = 0;
    const auto where = [&](bool one, u32 corner) -> const asset::Vertex& {
        const f32 c = static_cast<f32>(corner);
        const u32 uv = corner < 12 ? asset::packHalf2(c, 0.0f) : one ? asset::packHalf2(c * 0.5f * 2.0f + 0.25f, 3.5f) : asset::packHalf2(c * 2.0f + 0.25f, 1.0f - 0.5f - 3.0f);
        const auto& list = m[one].lods[0].vertices;
        const auto it = std::find_if(list.begin(), list.end(), [&](const asset::Vertex& v) { return v.uv == uv; });
        found += it != list.end();
        return it != list.end() ? *it : list[0];
    };
    bool same = true;
    for (u32 c = 0; c < 15; ++c) same = same && length(where(false, c).position - where(true, c).position) < 1e-5f && (c >= 12 || length(where(false, c).normal - where(true, c).normal) < 1e-4f);
    TEST_CHECK(found >= 30 && same);
    const auto moved = [&](bool one, size_t morph, u32 corner) {
        const u32 vertex = static_cast<u32>(&where(one, corner) - m[one].lods[0].vertices.data());
        for (const asset::MorphDelta& d : m[one].morphs[morph].deltas)
            if (d.vertex == vertex) return d.position;
        return Vec3{};
    };
    for (const bool one : {false, true}) // "happy" is two shape keys together; glTF z is the other way here
        TEST_CHECK(length(moved(one, 1, 3) - Vec3{0.05f, -0.1f, 0}) < 1e-5f && length(moved(one, 1, 5) - Vec3{0.05f, 0, 0}) < 1e-5f && length(moved(one, 2, 4) - Vec3{0, 0, 0.2f}) < 1e-5f);
    // Bones: standing, and in the clip
    TEST_CHECK(m[0].skeleton.joints.size() == m[1].skeleton.joints.size() && m[0].clips.size() == 1 && m[1].clips.size() == 1);
    f32 worst = 0.0f;
    for (const f32 t : {-1.0f, 0.5f, 1.0f}) {
        std::vector<asset::JointPose> pose[2];
        std::vector<asset::BoneMatrix> palette[2];
        for (size_t k = 0; k < 2; ++k) {
            if (t < 0.0f) asset::restPose(m[k].skeleton, pose[k]);
            else asset::samplePose(m[k].skeleton, m[k].clips[0], t, false, pose[k]);
            asset::skinPalette(m[k].skeleton, pose[k], palette[k]);
        }
        for (size_t j = 0; j < palette[0].size() && j < palette[1].size(); ++j)
            for (int i = 0; i < 12; ++i) worst = std::max(worst, std::abs(palette[0][j].rows[i / 4][i % 4] - palette[1][j].rows[i / 4][i % 4]));
    }
    TEST_CHECK(worst < 1e-5f);

    // Moves in a file of their own, made on the avatar as it stood in its file
    {
        GltfFile moves = avatar(true);
        moves.meshes.clear(), moves.skins.clear(), moves.corners.clear(), moves.shapes.clear(), moves.more.clear();
        moves.nodes.resize(4);
        asset::CookedModel made;
        TEST_CHECK(moves.write(dir + "/moves.gltf") && asset::importModel(dir + "/moves.gltf", made, nullptr, error));
        const auto file = std::make_shared<const asset::AnimationFile>(asset::AnimationFile{made.skeleton, made.clips, made.scale});
        std::vector<asset::AnimationClip> clips;
        std::vector<std::string> problems;
        TEST_CHECK(asset::shareClips(file, m[1].skeleton, 1.0f, clips, problems, true) == 1 && problems.empty());
        std::vector<asset::JointPose> own, shared;
        f32 apart = clips.empty() ? 1.0f : 0.0f;
        for (const f32 t : {0.5f, 1.0f}) {
            if (clips.empty()) break;
            asset::samplePose(m[1].skeleton, m[1].clips[0], t, false, own);
            asset::samplePose(m[1].skeleton, clips[0], t, false, shared);
            for (size_t j = 0; j < own.size(); ++j)
                apart = std::max({apart, length(own[j].translation - shared[j].translation), std::abs(own[j].rotation.x - shared[j].rotation.x), std::abs(own[j].rotation.z - shared[j].rotation.z)});
        }
        TEST_CHECK(apart < 1e-5f);
    }

    const std::string project = projectRoot();
    setProjectRoot(dir);
    {
        asset::ModelCache models;
        {
            // Moves in a file of their own, through the cache: turned like the avatar
            GltfFile moves = avatar(true);
            moves.meshes.clear(), moves.skins.clear(), moves.corners.clear(), moves.shapes.clear(), moves.more.clear();
            moves.nodes.resize(4);
            moves.clips[0].first = "made apart";
            TEST_CHECK(moves.write(dir + "/assets/moves.gltf") && avatar(true).write(dir + "/assets/moving.vrm") && writeTextFile(dir + "/assets/moving.vrm.import", "@format import 1\nanimations moves.gltf\n"));
            const asset::Model* moving = models.get("moving.vrm");
            const asset::AnimationClip* apart = moving ? asset::findClip(moving->clips, "made apart") : nullptr;
            TEST_CHECK(apart && apart->sharedTurned);
        }
        const asset::Model* model = models.get("one.vrm");
        TEST_CHECK(model && model->vrm.valid());
        if (model) {
            std::vector<f32> w;
            TEST_CHECK(asset::setMouth(model->morphs, w, asset::MouthShape{0.8f, 0.6f, 0, 0, 0, 0}) && w[0] == 0.6f);
            TEST_CHECK(asset::setMorph(model->morphs, w, "blink", 1.0f) && asset::setMorph(model->morphs, w, "happy", 0.4f));
            std::vector<f32> ruled = w;
            asset::applyExpressionRules(model->vrm, ruled);
            TEST_CHECK(ruled[0] == 0.6f && ruled[1] == 0.0f && ruled[2] == 1.0f); // binary: not yet
            TEST_CHECK(asset::setMorph(model->morphs, w, "happy", 0.7f));
            ruled = w;
            asset::applyExpressionRules(model->vrm, ruled);
            TEST_CHECK(ruled[0] == 0.0f && ruled[1] == 1.0f && ruled[2] == 0.0f);

            // Eyes: to its left (-x) the left one goes further out than the right one comes in, whichever way the head is turned
            std::vector<asset::JointPose> pose;
            const size_t head = static_cast<size_t>(asset::humanJoint(model->vrm, "head"));
            for (const bool nod : {false, true}) {
                asset::restPose(model->skeleton, pose);
                Quat up = model->skeleton.joints[head].rest.rotation, turn;
                if (nod) turn = quatFromAxisAngle({0.6f, 0.8f, 0}, 0.7f), pose[head].rotation = turn * up;
                const Vec3 eyes = asset::jointPosition(model->skeleton, pose, static_cast<i32>(head)) + rotate(pose[head].rotation, model->vrm.lookAt.offset);
                for (const auto& [to, left, right, pitch] : {std::tuple{Vec3{0, 0, -1}, 0.0f, 0.0f, 0.0f}, std::tuple{Vec3{-1, 0, 0}, 12.0f, 8.0f, 0.0f}, std::tuple{Vec3{1, 0, 0}, -8.0f, -12.0f, 0.0f}, std::tuple{Vec3{0, 1, -1}, 0.0f, 0.0f, 4.5f}}) {
                    TEST_CHECK(asset::lookAt(*model, eyes + rotate(turn, to) * 5.0f, pose, w));
                    for (const bool l : {true, false}) {
                        const size_t eye = static_cast<size_t>(asset::humanJoint(model->vrm, l ? "leftEye" : "rightEye"));
                        const Quat rest = model->skeleton.joints[eye].rest.rotation;
                        const Vec3 ahead = rotate(Quat{-rest.x, -rest.y, -rest.z, rest.w}, rotate(Quat{-up.x, -up.y, -up.z, up.w}, Vec3{0, 0, -1})); // in the eye's own axes
                        const Vec3 now = rotate(up, rotate(pose[eye].rotation, ahead));
                        const f32 degree = 3.14159265f / 180.0f;
                        TEST_CHECK(std::abs(std::atan2(-now.x, -now.z) / degree - (l ? left : right)) < 0.01f && std::abs(std::asin(now.y) / degree - pitch) < 0.01f);
                    }
                }
            }
        }
    }
    setProjectRoot(project);

    // Eyes that are shape keys
    GltfFile f = avatar(true);
    const auto swap = [&](const std::string& from, const std::string& to) { const size_t at = f.more.find(from); if (at != std::string::npos) f.more.replace(at, from.size(), to); };
    swap("\"type\":\"bone\"", "\"type\":\"expression\"");
    swap("\"node\":5,\"index\":0", "\"node\":4,\"index\":1");
    swap("\"outputScale\":12", "\"outputScale\":1");
    TEST_CHECK(f.write(dir + "/eyes.vrm") && asset::importModel(dir + "/eyes.vrm", m[0], nullptr, error) && m[0].morphs.size() >= 4 && m[0].vrm.lookAt.expressions);
    asset::Model eyes;
    eyes.skeleton = m[0].skeleton, eyes.morphs = m[0].morphs, eyes.vrm = m[0].vrm;
    std::vector<asset::JointPose> pose;
    std::vector<f32> w;
    asset::restPose(eyes.skeleton, pose);
    const Vec3 from = asset::jointPosition(eyes.skeleton, pose, asset::humanJoint(eyes.vrm, "head")) + rotate(pose[static_cast<size_t>(asset::humanJoint(eyes.vrm, "head"))].rotation, eyes.vrm.lookAt.offset);
    asset::lookAt(eyes, from + Vec3{-0.41421356f, 0, -1}, pose, w); // 22.5 of 45 degrees
    TEST_CHECK(w.size() == eyes.morphs.size() && std::abs(w[static_cast<size_t>(asset::findMorph(eyes.morphs, "lookLeft"))] - 0.5f) < 1e-3f);

    // A damaged part: a plain model
    f = avatar(false);
    swap("\"humanBones\":[", "\"humanBones\":[nope,");
    TEST_CHECK(f.write(dir + "/damaged.vrm") && asset::importModel(dir + "/damaged.vrm", m[0], nullptr, error) && !m[0].vrm.valid() && m[0].vrm.expressions.empty() && m[0].morphs.size() == 3);
}
#endif

TEST_CASE(asset, cooked_assets) {
    // Import → cooked bytes → read back gives the same model (shipping reads only this), and the loaded model matches the source path
    asset::CookedModel cooked;
    std::string error;
    const std::string file = asset::ModelCache::resolve("models/characters/rig_figure.glb");
    TEST_CHECK(asset::importModel(file, cooked, nullptr, error));
    const std::string bytes = asset::writeCookedModel(cooked);
    asset::CookedModel back;
    TEST_CHECK(asset::readCookedModel(bytes, back, error));
    TEST_CHECK(back.fileHash == cooked.fileHash && back.hullPoints.size() == cooked.hullPoints.size() &&
               std::memcmp(back.hullPoints.data(), cooked.hullPoints.data(), back.hullPoints.size() * sizeof(Vec3)) == 0);
    TEST_CHECK(back.skeleton.joints.size() == 8 && back.skeleton.joints[0].name == "root" && back.clips.size() == 3 &&
               back.clips[0].poses.size() == cooked.clips[0].poses.size() && back.lods.size() == cooked.lods.size() &&
               back.lods[0].indices == cooked.lods[0].indices && back.lods[0].skin.size() == back.lods[0].vertices.size() &&
               back.materials.size() == cooked.materials.size());
    // Material notes (names, glTF meshes using each material) survive cooking: the [Materials] page of [Look Dev] reads them
    TEST_CHECK(!cooked.notes.empty() && back.notes.size() == cooked.materials.size());
    for (size_t i = 0; i < back.notes.size(); ++i)
        TEST_CHECK(back.notes[i].name == cooked.notes[i].name && back.notes[i].meshes == cooked.notes[i].meshes &&
                   back.notes[i].ignored == cooked.notes[i].ignored && !back.notes[i].meshes.empty());
    TEST_CHECK(!asset::readCookedModel(bytes.substr(0, bytes.size() - 1), back, error));
    TEST_CHECK(!asset::readCookedModel("junk", back, error));

    std::vector<asset::CameraClip> clips, clipsBack;
    TEST_CHECK(asset::loadCameraClips(findAssetFile("models/cutscenes/intro.glb"), clips, error) && !clips.empty());
    TEST_CHECK(asset::readCameraClips(asset::writeCameraClips(clips), clipsBack, error) && clipsBack.size() == clips.size() &&
               clipsBack[0].keys.size() == clips[0].keys.size() && clipsBack[0].duration == clips[0].duration);

    // A cooked file next to a missing source loads like the source (pack files put only cooked files in)
    const std::string dir = executableDirectory() + "/test_cooked";
    createDirectories(dir + "/assets/models");
    PackWriter w;
    for (const char* name : {"rig", "rig2", "rig3", "rig4"}) w.add(std::string("assets/models/") + name + ".glb" + asset::kCookedModelSuffix, bytes);
    TEST_CHECK(w.write(dir + "/c.pak", error) && mountPack(dir + "/c.pak", error));
    {
        asset::ModelCache models;
        const asset::Model* m = models.get("models/rig.glb");
        TEST_CHECK(m && m->skinned() && m->bones == 8 && m->fileHash == cooked.fileHash && m->lodCount == cooked.lods.size());
    }
    // Streaming: view() queues and returns nullptr, pump() publishes (a worker prepares, or pump does without one), a missing file fails once,
    // get() wins over a queued request, a zero budget publishes one model per call, and dropping a cache with requests pending is safe
    {
        asset::ModelCache s;
        s.setStreaming(true);
        TEST_CHECK(!s.view("models/rig.glb") && s.pending() == 1 && !s.view("models/rig.glb") && s.pending() == 1);
        TEST_CHECK(!s.view("models/rig2.glb") && !s.view("models/none.glb") && s.pending() == 3);
        u32 published = 0;
        for (int i = 0; i < 4000 && s.pending() > 0; ++i) {
            published += s.pump(1000.0);
            if (s.pending() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        TEST_CHECK(s.pending() == 0 && published == 3); // the failed one is published too, as a model that isn't valid
        const asset::Model* a = s.view("models/rig.glb");
        TEST_CHECK(a && a->skinned() && a->bones == 8 && a->fileHash == cooked.fileHash && s.view("models/rig2.glb") && !s.view("models/none.glb"));
        TEST_CHECK(s.pending() == 0); // the missing path isn't queued again

        TEST_CHECK(!s.view("models/rig3.glb") && s.pending() == 1);
        const asset::Model* g = s.get("models/rig3.glb"); // the simulation's synchronous read comes first
        TEST_CHECK(g && g->valid);
        for (int i = 0; i < 4000 && s.pending() > 0; ++i) {
            s.pump(1000.0);
            if (s.pending() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        TEST_CHECK(s.pending() == 0 && s.view("models/rig3.glb") == g); // the queued result was dropped, the address is the same

        asset::ModelCache t;
        t.setStreaming(true);
        TEST_CHECK(!t.view("models/rig4.glb") && !t.view("models/rig5.glb") && t.pending() == 2);
        // t goes away with both pending
        asset::ModelCache plain; // without streaming view() is get()
        TEST_CHECK(plain.view("models/rig4.glb") && plain.pending() == 0 && plain.pump(0.0) == 0);
    }
    unmountPacks();
    removeFile(dir + "/c.pak");
}
#endif

#if MEALKIT_TEST_UI

// The Blender add-on's supported range schema matches engine loading. If different, rewrite the file with mealkit_tests --write-asset-schema
TEST_CASE(asset, asset_schema) {
    const std::string path = std::string(MEALKIT_ENGINE_DIR) + "/tools/blender-addon/mealkit/schema.json";
    const std::string expected = asset::modelSchemaJson();
    std::string text;
    TEST_CHECK(readTextFile(path, text));
    std::erase(text, '\r'); // git autocrlf
    TEST_CHECK(text == expected);
}
#endif

#if MEALKIT_TEST_UI

// Style preset material features: mealkit_ keys in glTF extras (Blender custom properties) → material bits and values, bad keys/values become problems
TEST_CASE(asset, material_extras) {
    render::MaterialData m;
    std::vector<std::string> problems;
    asset::applyMaterialExtras(R"({"mealkit_outline": 0.05, "mealkit_outlineColor": [0.1, 0.2, 0.3], "other": {"a": [1, "x"]},
                                   "mealkit_rimColor": [1, 0, 0], "mealkit_wind": 1e-1})",
                               m, problems);
    TEST_CHECK(problems.empty());
    TEST_CHECK(m.features == (render::kMaterialOutline | render::kMaterialWind)); // a rim with only color isn't turned on
    TEST_CHECK(m.outlineWidth == 0.05f && m.outlineColor[2] == 0.3f && m.rimColor[1] == 0.0f && m.windStrength == 0.1f);

    render::MaterialData d;
    asset::applyMaterialExtras(R"({"mealkit_dissolve": [1, 2], "mealkit_rim": "big", "mealkit_sparkle": 1, "mealkit_rimColor": 2})", d,
                               problems);
    TEST_CHECK(problems.size() == 4 && d.features == 0);
    render::MaterialData g; // animated emissive: speed and flicker alone leave it off, the main key turns it on
    std::vector<std::string> glowProblems;
    asset::applyMaterialExtras(R"({"mealkit_glowSpeed": 2, "mealkit_glowFlicker": 0.5})", g, glowProblems);
    TEST_CHECK(glowProblems.empty() && g.features == 0 && g.glowSpeed == 2.0f && g.glowFlicker == 0.5f);
    asset::applyMaterialExtras(R"({"mealkit_glow": 0.8})", g, glowProblems);
    TEST_CHECK(glowProblems.empty() && g.features == render::kMaterialGlow && g.glowDepth == 0.8f);
    render::MaterialData s;
    std::vector<std::string> sssProblems;
    asset::applyMaterialExtras(R"({"mealkit_subsurfaceTint": [1, 0.2, 0.1]})", s, sssProblems);
    TEST_CHECK(sssProblems.empty() && s.features == 0 && s.subsurfaceTint[1] == 0.2f); // color alone leaves it off
    asset::applyMaterialExtras(R"({"mealkit_subsurface": 0.7})", s, sssProblems);
    TEST_CHECK(sssProblems.empty() && s.features == render::kMaterialSubsurface && s.subsurfaceWrap == 0.7f);
    render::MaterialData w;
    std::vector<std::string> waterProblems;
    asset::applyMaterialExtras(R"({"mealkit_waterDeepColor": [0.1, 0.2, 0.3], "mealkit_waterFoam": 0.5})", w, waterProblems);
    TEST_CHECK(waterProblems.empty() && w.features == 0 && w.waterDeepColor[2] == 0.3f && w.waterSurface[3] == 0.5f); // values alone leave it off
    asset::applyMaterialExtras(R"({"mealkit_water": 0.2})", w, waterProblems);
    TEST_CHECK(waterProblems.empty() && w.features == render::kMaterialWater && w.waterWave[0] == 0.2f);
    render::MaterialData t;
    std::vector<std::string> toonProblems;
    asset::applyMaterialExtras(R"({"mealkit_shadeColor": [0.5, 0.2, 0.1], "mealkit_shadingShift": -0.25, "mealkit_outlineWidthMode": 1, "mealkit_outlineSmoothNormals": 1})", t, toonProblems);
    TEST_CHECK(toonProblems.empty() && t.features == 0 && t.shadingShift == -0.25f && t.outlineWidthMode == asset::kOutlineScreen && t.outlineSmoothNormals == 1);
    asset::applyMaterialExtras(R"({"mealkit_parametricRimColor": [0, 0, 0.5], "mealkit_parametricRimLift": -0.5, "mealkit_hairHighlightColor": [1, 1, 1], "mealkit_hairHighlightPosition": -0.25})", t, toonProblems);
    TEST_CHECK(toonProblems.empty() && t.features == 0 && t.parametricRimColor[2] == 0.5f && t.parametricRimLift == -0.5f && t.hairHighlightColor[0] == 1.0f && t.hairHighlightPosition == -0.25f);
    asset::applyMaterialExtras(R"({"mealkit_toon": 1, "mealkit_outline": 0.002, "mealkit_receiveShadow": 0})", t, toonProblems);
    TEST_CHECK(toonProblems.empty() && t.features == (render::kMaterialToon | render::kMaterialOutline) && t.shadingToony == 1.0f && t.receiveShadow == 0.0f && t.shadeColor[1] == 0.2f);
    asset::applyMaterialExtras(nullptr, d, problems); // no extras
    asset::applyMaterialExtras("not json", d, problems);
    TEST_CHECK(problems.size() == 4 && d.features == 0);

    // Instance values in the upper 16 bits of flags (still 48 bytes)
    const u32 flags = render::instanceDissolve(render::instanceFlash(render::kInstanceHighlight, 1.0f), 0.5f);
    TEST_CHECK((flags & 0xFFFFu) == render::kInstanceHighlight && ((flags >> render::kInstanceFlashShift) & 0xFFu) == 255 &&
               (flags >> render::kInstanceDissolveShift) == 128);
    TEST_CHECK(render::instanceFlash(flags, 0.0f) >> render::kInstanceFlashShift == 128u << 8);
}
#endif

#if MEALKIT_TEST_UI

// Sky HDRI baking: RGB9E5 round trip, cube face directions, a uniform sky of brightness 1 gives 1 for ambient/reflection/sky
// Color grading LUT (.cube): tables of other sizes are trilinearly resampled to 32 cells, DOMAIN is honored, 1D/short tables are rejected
TEST_CASE(asset, terrain_heightmap) {
    // The test data's 16-bit PNG loads square (writing heightmaps is MkRender's), and bytes that aren't a PNG fail with a reason
    asset::Heightmap hills;
    std::string error;
    TEST_CHECK(asset::loadHeightmap(std::string(MEALKIT_ENGINE_DIR) + "/engine/tests/data/assets/terrain/hills.png", hills, error) && hills.valid());
    const u8 junk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    asset::Heightmap bad;
    TEST_CHECK(!asset::decodeHeightmap(junk, sizeof(junk), bad, error) && !error.empty());
    asset::Heightmap map = asset::flatHeightmap(33, 1000);
    for (u32 z = 0; z < 33; ++z)
        for (u32 x = 0; x < 33; ++x) map.samples[z * 33 + x] = static_cast<u16>(x * 1900 + z * 7);

    // Surface height matches the samples, and the physics height field agrees with it
    const Vec3 center{10.0f, 5.0f, -4.0f}, size{64.0f, 20.0f, 64.0f};
    f32 y = 0.0f;
    TEST_CHECK(asset::terrainHeightAt(map, center, size, center.x - 32.0f, center.z - 32.0f, &y));
    TEST_CHECK(std::fabs(y - (center.y - 10.0f + 20.0f * map.at(0, 0) / 65535.0f)) < 1e-3f);
    TEST_CHECK(!asset::terrainHeightAt(map, center, size, center.x + 40.0f, center.z, &y));
    physics::PhysicsWorld w;
    w.init(64, 1);
    std::vector<f32> heights;
    asset::terrainHeights(map, size.y, heights);
    physics::BodyDesc d;
    d.position = center;
    TEST_CHECK(w.createHeightField(heights.data(), map.size, size * -0.5f, size.x / 32.0f, size.z / 32.0f, d) != physics::kInvalidBody);
    const f32 px = center.x + 7.3f, pz = center.z - 3.1f;
    TEST_CHECK(asset::terrainHeightAt(map, center, size, px, pz, &y));
    physics::RayHit hit;
    TEST_CHECK(w.castRay({px, 100.0f, pz}, {0.0f, -200.0f, 0.0f}, hit));
    TEST_CHECK(std::fabs((100.0f - 200.0f * hit.fraction) - y) < 0.05f); // Jolt quantizes heights slightly
    const f32 t = asset::raycastTerrain(map, center, size, {px, 100.0f, pz}, {0.0f, -1.0f, 0.0f}, 1000.0f);
    TEST_CHECK(std::fabs((100.0f - t) - y) < 0.01f);
    w.shutdown();

    // Chunks: 32 cells -> one chunk, LODs halve the grid
    TEST_CHECK(asset::terrainChunks(map) == 1);
    render::MeshData lod0, lod1;
    asset::buildTerrainChunk(map, size, 0, 0, 0, lod0);
    asset::buildTerrainChunk(map, size, 0, 0, 1, lod1);
    TEST_CHECK(lod0.vertices.size() == 33 * 33 + 4 * 33 && lod1.vertices.size() == 17 * 17 + 4 * 17);
}
#endif

TEST_CASE(asset, terrain_holes) {
    // Gray + alpha, 8 bit, 3x3: alpha 0 at the middle. The same heights without alpha load with no holes and the same hash as ever
    const u8 cut[] = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x03,
                      0x00, 0x00, 0x00, 0x03, 0x08, 0x04, 0x00, 0x00, 0x00, 0xfc, 0x21, 0x7d, 0x34, 0x00, 0x00, 0x00, 0x13, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x70, 0xf8, 0x0f, 0x82, 0x0c, 0x40, 0x82, 0x01, 0x42, 0x01, 0x21, 0x00, 0x68, 0x85, 0x0a, 0x39, 0x12, 0x60, 0xef, 0x6e, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
    asset::Heightmap small;
    std::string error;
    TEST_CHECK(asset::decodeHeightmap(cut, sizeof(cut), small, error) && small.size == 3 && small.hasHoles());
    TEST_CHECK(small.hole(1, 1) && !small.hole(0, 0) && small.at(0, 0) == 0x4040);
    asset::Heightmap solid = small;
    solid.holes.clear();
    TEST_CHECK(solid.hash() == asset::flatHeightmap(3, 0x4040).hash() && small.hash() != solid.hash());

    // A hole in the middle of a flat 32 x 32 m terrain: queries, rays, meshes and collision agree
    asset::Heightmap map = asset::flatHeightmap(33, 32768);
    map.holes.assign(map.samples.size(), 0);
    for (u32 z = 14; z <= 18; ++z)
        for (u32 x = 14; x <= 18; ++x) map.holes[z * 33 + x] = 1;
    const Vec3 center{}, size{32.0f, 10.0f, 32.0f};
    f32 y = 0.0f;
    TEST_CHECK(!asset::terrainHeightAt(map, center, size, 0.3f, 0.2f, &y) && asset::terrainHeightAt(map, center, size, 8.0f, 8.0f, &y));
    TEST_CHECK(asset::raycastTerrain(map, center, size, {0.3f, 20.0f, 0.2f}, {0.0f, -1.0f, 0.0f}, 100.0f) < 0.0f);
    TEST_CHECK(std::fabs(asset::raycastTerrain(map, center, size, {8.0f, 20.0f, 8.0f}, {0.0f, -1.0f, 0.0f}, 100.0f) - 20.0f) < 0.01f);
    // Slanting down through the hole and on under the ground: nothing is hit
    TEST_CHECK(asset::raycastTerrain(map, center, size, {-2.0f, 2.0f, 0.2f}, normalize(Vec3{1.0f, -1.0f, 0.0f}), 100.0f) < 0.0f);
    physics::PhysicsWorld w;
    w.init(64, 1);
    std::vector<f32> heights;
    asset::terrainHeights(map, size.y, heights);
    physics::BodyDesc d;
    TEST_CHECK(w.createHeightField(heights.data(), map.size, size * -0.5f, 1.0f, 1.0f, d) != physics::kInvalidBody);
    physics::RayHit hit;
    TEST_CHECK(!w.castRay({0.3f, 20.0f, 0.2f}, {0.0f, -40.0f, 0.0f}, hit));
    TEST_CHECK(w.castRay({8.0f, 20.0f, 8.0f}, {0.0f, -40.0f, 0.0f}, hit));
    std::vector<Vec3> solidTriangles;
    w.staticTriangles(solidTriangles);
    render::MeshData mesh, coarse;
    asset::buildTerrainChunk(map, size, 0, 0, 0, mesh);
    asset::buildTerrainChunk(map, size, 0, 0, 2, coarse); // holes: full detail at every LOD
    TEST_CHECK(mesh.indices == coarse.indices && solidTriangles.size() < 32 * 32 * 6);
    // Neither has a triangle on a hole sample; 36 cells around the hole lose 70 of their triangles (Jolt's list may repeat some)
    for (const Vec3& p : solidTriangles) TEST_CHECK(!map.hole(static_cast<u32>(std::lround(p.x + 16.0f)), static_cast<u32>(std::lround(p.z + 16.0f))));
    TEST_CHECK(mesh.indices.size() == (32 * 32 * 2 - 70) * 3 + 4 * 32 * 12); // surface + skirts
    w.shutdown();

    // All hole: nothing to stand on, and still a mesh the renderer takes
    map.holes.assign(map.samples.size(), 1);
    asset::terrainHeights(map, size.y, heights);
    w.init(64, 1);
    w.createHeightField(heights.data(), map.size, size * -0.5f, 1.0f, 1.0f, d);
    TEST_CHECK(!w.castRay({8.0f, 20.0f, 8.0f}, {0.0f, -40.0f, 0.0f}, hit));
    asset::buildTerrainChunk(map, size, 0, 0, 0, mesh);
    TEST_CHECK(mesh.indices.size() == 3);
    w.shutdown();
}

#if MEALKIT_TEST_UI

TEST_CASE(asset, scatter_layer) {
    // Grouping into 32 m cells and the file round trip (painting is MkRender's)
    asset::Scatter s;
    for (u32 i = 0; i < 40; ++i) {
        asset::ScatterInstance a;
        a.position = {11.0f + static_cast<f32>(i % 8), 2.0f, 6.0f + static_cast<f32>(i / 8)};
        a.scale = 0.8f + 0.01f * static_cast<f32>(i);
        s.items.push_back(a);
    }
    asset::groupScatter(s);
    u32 grouped = 0;
    for (const asset::ScatterCell& c : s.cells) grouped += c.count;
    TEST_CHECK(s.grouped && grouped == s.items.size() && s.cells.size() == 1); // all inside one 32 m cell
    const std::string file = executableDirectory() + "/test_layer.scatter";
    std::string error;
    TEST_CHECK(asset::saveScatter(file, s, error));
    asset::Scatter back;
    TEST_CHECK(asset::loadScatter(file, back, error) && back.items.size() == s.items.size());
    TEST_CHECK(std::fabs(back.items[0].position.x - s.items[0].position.x) < 1e-3f);
    removeFile(file);
}
#endif

#if MEALKIT_TEST_UI

TEST_CASE(asset, cube_lut) {
    // 2-cell table: swaps red and blue (interpolation is linear, so it swaps exactly anywhere in the 32 cells)
    const std::string swap = "TITLE \"swap\"\n# comment\nLUT_3D_SIZE 2\n"
                             "0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n";
    std::vector<f32> lut;
    std::string error;
    TEST_CHECK(render::parseCubeLut(swap, lut, error));
    constexpr u32 n = render::kLutSize;
    TEST_CHECK(lut.size() == static_cast<size_t>(n) * n * n * 3);
    const auto at = [&](u32 r, u32 g, u32 b, u32 c) { return lut[((static_cast<size_t>(b) * n + g) * n + r) * 3 + c]; };
    TEST_CHECK(std::abs(at(31, 0, 0, 2) - 1.0f) < 1e-5f && at(31, 0, 0, 0) < 1e-5f); // red → blue
    TEST_CHECK(std::abs(at(10, 20, 5, 0) - 5.0f / 31.0f) < 1e-5f && std::abs(at(10, 20, 5, 1) - 20.0f / 31.0f) < 1e-5f);

    // The neutral LUT file reads back as identity
    const std::string path = std::string(MEALKIT_ENGINE_DIR) + "/build/check/neutral_test.cube";
    createDirectories(parentDirectory(path));
    TEST_CHECK(render::saveNeutralCubeLut(path));
    TEST_CHECK(render::loadCubeLut(path, lut, error));
    TEST_CHECK(std::abs(at(7, 13, 29, 0) - 7.0f / 31.0f) < 1e-5f && std::abs(at(7, 13, 29, 2) - 29.0f / 31.0f) < 1e-5f);
    removeFile(path);

    TEST_CHECK(!render::parseCubeLut("LUT_1D_SIZE 4\n0 0 0\n", lut, error));
    TEST_CHECK(!render::parseCubeLut("LUT_3D_SIZE 2\n0 0 0\n", lut, error) && error.find("expected 8") != std::string::npos);
}
#endif

#if MEALKIT_TEST_UI

TEST_CASE(asset, environment_bake) {
    for (const f32 v : {0.0f, 0.001f, 0.5f, 1.0f, 3.7f, 250.0f}) {
        f32 back[3];
        render::unpackRgb9e5(render::packRgb9e5(v, v * 0.5f, 0.0f), back);
        TEST_CHECK(std::abs(back[0] - v) <= v * 0.01f + 1e-6f && std::abs(back[1] - v * 0.5f) <= v * 0.01f + 1e-6f && back[2] == 0.0f);
    }
    f32 neg[3];
    render::unpackRgb9e5(render::packRgb9e5(-1.0f, 1e9f, 0.25f), neg); // negatives become 0, too large becomes max (the shared exponent makes small channels 0)
    TEST_CHECK(neg[0] == 0.0f && neg[1] > 60000.0f && neg[2] < 1.0f);
    const Vec3 px = render::cubeDirection(0, 0, 0), py = render::cubeDirection(2, 0, 0), nz = render::cubeDirection(5, 0, 0);
    TEST_CHECK(px.x > 0.99f && py.y > 0.99f && nz.z < -0.99f);
    const Vec3 corner = render::cubeDirection(4, 1, -1); // top right of the +Z face = +x, +y
    TEST_CHECK(corner.x > 0.5f && corner.y > 0.5f && corner.z > 0.5f);

    std::vector<f32> flat(64 * 32 * 3, 1.0f);
    render::EnvironmentMap env;
    render::bakeEnvironment(flat.data(), 64, 32, env);
    TEST_CHECK(env.skySize == 16 && env.sky.size() == 16u * 16 * 6 && env.reflectMips == 6);
    for (const Vec3 n : {Vec3{0, 1, 0}, Vec3{0, -1, 0}, Vec3{1, 0, 0}, normalize(Vec3{1, 1, -1})}) {
        const Vec3 a = render::evalSh(env.sh, n);
        TEST_CHECK(std::abs(a.x - 1.0f) < 0.03f && std::abs(a.y - 1.0f) < 0.03f && std::abs(a.z - 1.0f) < 0.03f);
    }
    f32 texel[3];
    render::unpackRgb9e5(env.sky[123], texel);
    TEST_CHECK(std::abs(texel[0] - 1.0f) < 0.02f);
    render::unpackRgb9e5(env.reflect.back(), texel); // roughest mip
    TEST_CHECK(std::abs(texel[1] - 1.0f) < 0.02f);
}
#endif

#if MEALKIT_TEST_UI

// Reflection probes: the cube face cameras the editor draws have the same layout as cubeDirection, and baking/file round trips preserve values
TEST_CASE(asset, reflection_probe) {
    static const Vec3 kForward[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}; // same as editor/Editor.cpp
    static const Vec3 kUp[6] = {{0, 1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}};
    const Mat4 proj = perspectiveReversedZ(3.14159265f * 0.5f, 1.0f, 0.05f, 100.0f);
    for (u32 face = 0; face < 6; ++face) {
        const Mat4 viewProj = lookAtLH({}, kForward[face], kUp[face]) * proj;
        for (const f32 s : {-0.5f, 0.25f})
            for (const f32 t : {-0.75f, 0.5f}) {
                const Vec3 d = render::cubeDirection(face, s, t);
                const f32 x = d.x * viewProj.m[0][0] + d.y * viewProj.m[1][0] + d.z * viewProj.m[2][0] + viewProj.m[3][0];
                const f32 y = d.x * viewProj.m[0][1] + d.y * viewProj.m[1][1] + d.z * viewProj.m[2][1] + viewProj.m[3][1];
                const f32 w = d.x * viewProj.m[0][3] + d.y * viewProj.m[1][3] + d.z * viewProj.m[2][3] + viewProj.m[3][3];
                TEST_CHECK(std::abs(x / w - s) < 1e-4f && std::abs(y / w + t) < 1e-4f); // image rows go top to bottom (t = -NDC y)
            }
    }
    // A different color per face: the mirror mip is that face's color, the roughest mip the blended color
    const u32 size = 32;
    std::vector<f32> faces(size * size * 18);
    for (u32 face = 0; face < 6; ++face)
        for (u32 i = 0; i < size * size; ++i) faces[(face * size * size + i) * 3 + face % 3] = 1.0f;
    render::ProbeMap probe;
    render::bakeProbe(faces.data(), size, probe);
    TEST_CHECK(probe.size == 32 && probe.mips == 4); // 32 → 4
    f32 texel[3];
    render::unpackRgb9e5(probe.reflect[size * size / 2 + size / 2], texel); // center of the +X face = red
    TEST_CHECK(texel[0] > 0.95f && texel[1] < 0.05f && texel[2] < 0.05f);
    const std::string path = executableDirectory() + "/test_probe.mkprobe";
    TEST_CHECK(render::saveProbe(path, probe));
    render::ProbeMap back;
    std::string error;
    TEST_CHECK(render::loadProbe(path, back, error) && back.size == probe.size && back.mips == probe.mips && back.reflect == probe.reflect);
    removeFile(path);
    TEST_CHECK(!render::loadProbe(path, back, error) && !error.empty());
}
#endif

#if MEALKIT_TEST_UI

// Skeletal animation: skin/clips of the sample figure (rig_figure.glb), rest pose palette = identity, tick sampling = seconds sampling of the same frame
TEST_CASE(asset, skeletal_animation) {
    asset::ModelCache models; // without a renderer (CPU data only)
    const asset::Model* rig = models.get("models/characters/rig_figure.glb");
    TEST_CHECK(rig && rig->skinned() && rig->bones == 8 && rig->clips.size() == 3);
    if (!rig || !rig->skinned()) return;
    for (size_t j = 0; j < rig->skeleton.joints.size(); ++j) // parents first
        TEST_CHECK(rig->skeleton.joints[j].parent < static_cast<i32>(j));
    TEST_CHECK(rig->skeleton.joints[0].name == "root" && asset::findClip(rig->clips, "run") && !asset::findClip(rig->clips, "fly"));
    std::vector<asset::JointPose> pose;
    std::vector<asset::BoneMatrix> palette;
    asset::restPose(rig->skeleton, pose);
    asset::skinPalette(rig->skeleton, pose, palette);
    for (const asset::BoneMatrix& b : palette)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) TEST_CHECK(std::abs(b.rows[r][c] - (r == c ? 1.0f : 0.0f)) < 1e-5f);
    const asset::AnimationClip& run = *asset::findClip(rig->clips, "run");
    TEST_CHECK(run.frames == 19 && std::abs(run.duration - 0.6f) < 1e-5f); // 0.6 s × 30 Hz + 1
    std::vector<asset::JointPose> byTick, bySeconds;
    asset::samplePoseTick(rig->skeleton, run, 9, 30, true, byTick); // tick 9 @30 Hz = frame 9
    asset::samplePose(rig->skeleton, run, 9.0f / 30.0f, true, bySeconds);
    for (size_t j = 0; j < byTick.size(); ++j)
        TEST_CHECK(std::abs(byTick[j].rotation.x - bySeconds[j].rotation.x) < 1e-5f && std::abs(byTick[j].translation.y - bySeconds[j].translation.y) < 1e-5f);
    // Leg-swinging frame: the left leg joint moved, and the toe transformed by the palette differs from the rest pose (including z flip)
    asset::samplePose(rig->skeleton, run, 0.15f, true, pose);
    asset::skinPalette(rig->skeleton, pose, palette);
    const i32 leg = [&] { for (size_t j = 0; j < rig->skeleton.joints.size(); ++j) if (rig->skeleton.joints[j].name == "leg.L") return static_cast<i32>(j); return -1; }();
    TEST_CHECK(leg > 0);
    const asset::BoneMatrix& m = palette[static_cast<size_t>(leg)];
    const Vec3 foot{0.15f, 0.0f, 0.0f}; // MealKit coordinates (z-flipped vertex)
    const Vec3 moved{m.rows[0][0] * foot.x + m.rows[0][1] * foot.y + m.rows[0][2] * foot.z + m.rows[0][3],
                     m.rows[1][0] * foot.x + m.rows[1][1] * foot.y + m.rows[1][2] * foot.z + m.rows[1][3],
                     m.rows[2][0] * foot.x + m.rows[2][1] * foot.y + m.rows[2][2] * foot.z + m.rows[2][3]};
    TEST_CHECK(std::abs(moved.z) > 0.2f && moved.y > 0.0f); // 35 degree swing: the foot moves forward or back, and up
    std::vector<Mat4> world;
    asset::jointMatrices(rig->skeleton, pose, world);
    const Mat4& hip = world[static_cast<size_t>(leg)]; // leg joint = beside the hip (z flip of 0 is the same)
    TEST_CHECK(std::abs(length(moved - Vec3{hip.m[3][0], hip.m[3][1], -hip.m[3][2]}) - 0.7f) < 1e-3f); // leg length unchanged
}
#endif

#if MEALKIT_TEST_UI

// Animation state table: parsing, transitions (conditions, triggers, end), 1D blend, crossfade, events once per cycle crossing
TEST_CASE(asset, camera_clip) {
    const std::string path = findAssetFile("models/cutscenes/intro.glb");
    TEST_CHECK(!path.empty());
    std::vector<asset::CameraClip> clips;
    std::string error;
    TEST_CHECK(asset::loadCameraClips(path, clips, error));
    if (clips.empty()) return;
    TEST_CHECK(clips[0].name == "intro");
    TEST_CHECK(std::fabs(clips[0].duration - 3.0f) < 1e-4f && clips[0].keys.size() == 91);
    // First key: generator eye (sin(-60) * 34, 20, cos(-60) * 34) in glTF → z flipped, looking at the arena center
    const asset::CameraKey k = asset::sampleCamera(clips[0], 0.0f);
    TEST_CHECK(std::fabs(k.position.x + 29.4449f) < 1e-3f && std::fabs(k.position.y - 20.0f) < 1e-3f &&
               std::fabs(k.position.z + 17.0f) < 1e-3f);
    TEST_CHECK(dot(rotate(k.rotation, Vec3{0, 0, 1}), normalize(Vec3{0, 1, 0} - k.position)) > 0.9999f);
    TEST_CHECK(std::fabs(k.fovDegrees - 50.0f) < 1e-3f);
    TEST_CHECK(!asset::loadCameraClips(findAssetFile("models/tree.glb"), clips, error) && error == "no camera node");

    asset::Cutscenes cutscenes;
    std::vector<std::string> errs;
    TEST_CHECK(cutscenes.parse("@format cutscene 1\nfile models/cutscenes/intro.glb\nevent 2 B\nevent 0.5 A\n", "intro.cutscene", "intro", errs));
    TEST_CHECK(!cutscenes.parse("@format cutscene 1\nfile models/missing.glb\nevent x A\nfrob 1\n", "broken.cutscene", "broken", errs));
    std::string warnings;
    for (const std::string& e : errs) warnings += e + "\n";
    TEST_CHECK(warnings.find("broken.cutscene(3): expected \"event") != std::string::npos && warnings.find("not found") != std::string::npos &&
               warnings.find("frob") != std::string::npos);
    const asset::Cutscenes::Cutscene* intro = cutscenes.find("intro");
    TEST_CHECK(intro && intro->clip && intro->events.size() == 2 && intro->events[0].second == "A");

    // Brain playback: events in order, input blocked, back to the game camera at the end
    camera::Brain brain;
    brain.load(scene::Scene{});
    TEST_CHECK(brain.playCutscene(cutscenes, "intro") && !brain.playCutscene(cutscenes, "broken") && brain.blocksInput());
    std::vector<std::string> events;
    camera::BrainInput in;
    in.dt = 0.1f;
    for (int i = 0; i < 29; ++i) brain.update(in, &events);
    TEST_CHECK(events.size() == 2 && events[0] == "A" && events[1] == "B" && brain.cutscenePlaying());
    for (int i = 0; i < 3; ++i) brain.update(in, &events);
    TEST_CHECK(!brain.cutscenePlaying() && !brain.blocksInput() && brain.currentName().empty());
}
#endif

// What stands on a cutscene's timeline besides the camera: places between keys, showing and hiding, sounds, effects and subtitles; and that files of
// version 1 read as before
TEST_CASE(asset, cutscene_timeline) {
    asset::Cutscenes cutscenes;
    std::vector<std::string> errs;
    TEST_CHECK(cutscenes.parse("@format cutscene 2\nhidePlayers true\n"
                               "actor Mina models/tree.glb\n  key 2 4 0 0 turn 0 90 0 scale 2\n  key 0 0 0 0\n  straight\n  anim 1 wave once blend 0.5\n  anim 0 walk\n  face 1 happy 1\n"
                               "object Big Gate\n  hide 3\n  show 5\n"
                               "sound 0.5 door_open for 2 at Big Gate\nvoice 1 hello at Mina\neffect 2 spark\nsubtitle 3 4 Mina: cut.hello\nevent 1 Boom\n",
                               "meet.cutscene", "meet", errs));
    TEST_CHECK(errs.empty());
    const asset::Cutscenes::Cutscene* c = cutscenes.find("meet");
    TEST_CHECK(c && c->playable() && !c->clip && c->stage && c->length == 7.0f);
    if (c && c->stage && c->stage->objects.size() == 2 && c->stage->cues.size() == 4) {
        const asset::StageObject* mina = c->stage->find("Mina");
        const asset::StageObject* gate = c->stage->find("Big Gate");
        TEST_CHECK(c->stage->hidePlayers && mina && mina->actor() && gate && !gate->actor());
        asset::StageKey at;
        TEST_CHECK(!gate->place(0.0f, at) && gate->visible(0.0f) && !gate->visible(3.5f) && gate->visible(5.0f));
        TEST_CHECK(mina->place(1.0f, at) && std::fabs(at.position.x - 2.0f) < 1e-4f && std::fabs(at.scale - 1.5f) < 1e-4f);
        TEST_CHECK(std::fabs(dot(rotate(at.rotation, Vec3{0, 0, 1}), rotate(asset::quatFromDegrees({0, 45, 0}), Vec3{0, 0, 1})) - 1.0f) < 1e-3f);
        TEST_CHECK(mina->place(-1.0f, at) && at.position.x == 0.0f && mina->place(99.0f, at) && at.position.x == 4.0f && at.scale == 2.0f);
        TEST_CHECK(mina->clips.size() == 2 && mina->clips[0].clip == "walk" && mina->clips[1].once && mina->clips[1].blend == 0.5f);
        const asset::StageCue& sound = c->stage->cues[0];
        const asset::StageCue& line = c->stage->cues[3];
        TEST_CHECK(sound.kind == asset::StageCue::Kind::Sound && sound.seconds == 2.0f && sound.object == "Big Gate" && sound.name == "door_open");
        TEST_CHECK(line.kind == asset::StageCue::Kind::Subtitle && line.seconds == 4.0f && line.object == "Mina" && line.name == "cut.hello");
    } else
        TEST_CHECK(false);
    // Turning by 90 degrees about y looks along +x
    TEST_CHECK(length(rotate(asset::quatFromDegrees({0, 90, 0}), Vec3{0, 0, 1}) - Vec3{1, 0, 0}) < 1e-5f);

    // A pose: the clip before fades out while the next one comes in, and `once` stays on its last frame
    asset::Model model;
    model.skeleton.joints.push_back({});
    for (const auto& [name, x] : {std::pair{"walk", 1.0f}, {"wave", 3.0f}}) {
        asset::AnimationClip clip;
        clip.name = name, clip.duration = 1.0f;
        clip.frames = static_cast<u32>(asset::kClipFrameRate) + 1;
        asset::JointPose joint;
        joint.translation = {x, 0, 0};
        clip.poses.assign(clip.frames, joint);
        clip.keyed = {1};
        model.clips.push_back(clip);
    }
    if (c && c->stage && !c->stage->objects.empty()) {
        std::vector<asset::JointPose> pose;
        const auto x = [&](f32 seconds) { return asset::stagePose(c->stage->objects[0], model, seconds, pose) ? pose[0].translation.x : -1.0f; };
        TEST_CHECK(std::fabs(x(0.5f) - 1.0f) < 1e-4f && std::fabs(x(5.0f) - 3.0f) < 1e-4f);
        const f32 middle = x(1.25f);
        TEST_CHECK(middle > 1.2f && middle < 2.8f);
        TEST_CHECK(x(-1.0f) == -1.0f);
    }

    // Lines that say nothing useful are reported by their number, the rest still plays
    TEST_CHECK(!cutscenes.parse("@format cutscene 2\nkey 0 1 2 3\nactor A\nsound x y\nsubtitle 1 2 hi\n", "bad.cutscene", "bad", errs));
    std::string all;
    for (const std::string& e : errs) all += e + "\n";
    TEST_CHECK(all.find("bad.cutscene(2)") != std::string::npos && all.find("bad.cutscene(3)") != std::string::npos && all.find("bad.cutscene(4)") != std::string::npos);
}

TEST_CASE(asset, animation_layers) {
    // hips > spine > arm, hips > leg; each clip moves every joint by its own amount on x, and turns the arm by `turn` per second
    asset::Skeleton sk;
    for (const auto& [name, parent] : {std::pair{"hips", -1}, {"spine", 0}, {"arm", 1}, {"leg", 0}}) {
        sk.joints.push_back({});
        sk.joints.back().name = name;
        sk.joints.back().parent = parent;
    }
    std::vector<asset::MorphTarget> targets(2);
    std::vector<asset::AnimationClip> clips;
    const auto add = [&](const char* name, f32 x, f32 perFrame, f32 turn, f32 smile) {
        asset::AnimationClip c;
        c.name = name;
        c.frames = 31; // one second
        c.duration = 1.0f;
        for (u32 f = 0; f < c.frames; ++f)
            for (u32 j = 0; j < 4; ++j) {
                asset::JointPose p;
                p.translation.x = x + perFrame * static_cast<f32>(f);
                if (j == 2) p.rotation = quatFromAxisAngle({0, 0, 1}, turn * static_cast<f32>(f) / 30.0f);
                c.poses.push_back(p);
            }
        if (smile >= 0.0f)
            for (u32 f = 0; f < c.frames; ++f) c.morphs.insert(c.morphs.end(), {smile + 0.01f * static_cast<f32>(f), 0.0f});
        clips.push_back(std::move(c));
    };
    add("run", 1.0f, 0.0f, 0.0f, 0.2f);
    add("shoot", 5.0f, 0.0f, 0.0f, 0.6f);
    add("breathe", 7.0f, 0.1f, 1.0f, 0.5f);
    add("up", 9.0f, 0.0f, 0.0f, -1.0f);

    const auto parse = [](const char* text, asset::AnimStates& states) {
        std::vector<std::string> errors;
        states.parse((std::string("@format anim 1\n") + text).c_str(), "p.anim", "p", errors);
        std::string all;
        for (const std::string& e : errors) all += e + "\n";
        return all;
    };
    const std::string upper = "state run\n  clip run\nlayer upper\n  mask spine\n  mask arm 0.5\nstate none\n  empty\n  blendIn 0.5\n  -> shoot on fire\n"
                              "state shoot\n  clip shoot\n  blendIn 0.5\n  event 0.9 Shot\n  -> none if !firing\n";
    asset::AnimStates states;
    TEST_CHECK(parse(upper.c_str(), states).empty());
    TEST_CHECK(states.set(0).states.size() == 1 && states.set(0).layers.size() == 1 && states.set(0).layers[0].states.size() == 2);
    asset::AnimInstance anim;
    asset::AnimParams params;
    std::vector<asset::JointPose> pose;
    std::vector<f32> morphs;
    std::vector<std::string> events;
    const auto x = [&](u32 j) { return pose[j].translation.x; };
    const auto near = [](f32 a, f32 b) { return std::fabs(a - b) < 1e-4f; };
    const auto step = [&](f32 dt) {
        asset::updateAnim(states, 0, clips, anim, params, dt, &events);
        asset::animPose(states, sk, clips, anim, pose);
        asset::animMorphs(states, targets, clips, anim, morphs);
    };
    step(0.0f); // an empty state shows what is under it
    TEST_CHECK(near(x(0), 1.0f) && near(x(1), 1.0f) && near(x(2), 1.0f) && near(x(3), 1.0f) && near(morphs[0], 0.2f));
    params.set("firing", true);
    params.trigger("fire");
    step(0.25f); // half faded in: the spine half way to the clip, the arm at half of that, the legs run on
    TEST_CHECK(near(anim.layers[0].fade, 0.5f) && near(x(0), 1.0f) && near(x(1), 3.0f) && near(x(2), 2.0f) && near(x(3), 1.0f));
    TEST_CHECK(near(morphs[0], 0.5f * (0.2f + 0.075f) + 0.5f * (0.6f + 0.075f)));
    step(0.25f);
    TEST_CHECK(near(x(0), 1.0f) && near(x(1), 5.0f) && near(x(2), 3.0f) && near(x(3), 1.0f) && events.empty());
    step(0.45f);
    TEST_CHECK(events.size() == 1 && events[0] == "Shot" && anim.state == 0); // the layer's event; the run was not interrupted
    params.set("firing", false);
    step(0.125f); // out again: a quarter gone
    TEST_CHECK(near(x(1), 4.0f) && near(x(3), 1.0f));
    params.set("firing", true);
    params.trigger("fire");
    step(0.0f); // fired again while going out: it goes on from there
    TEST_CHECK(near(x(1), 4.0f));
    step(0.125f);
    TEST_CHECK(near(x(1), 5.0f));
    params.set("firing", false);
    step(0.5f);
    TEST_CHECK(near(x(1), 1.0f) && near(x(2), 1.0f));

    // Weight from a parameter; at 0 the layer is silent
    TEST_CHECK(parse("state run\n  clip run\nlayer aim\n  mask arm\n  weight aiming\nstate shoot\n  clip shoot\n  event 0.5 Shot\n", states).empty());
    anim = {}, params = {}, events.clear();
    step(0.6f);
    TEST_CHECK(near(x(2), 1.0f) && events.empty());
    params.set("aiming", 0.25f);
    step(0.0f);
    TEST_CHECK(near(x(1), 1.0f) && near(x(2), 2.0f));
    params.set("aiming", 7.0f);
    step(0.0f);
    TEST_CHECK(near(x(2), 5.0f));

    // Additive: what the clip moved since its first frame, whatever pose it is put on
    TEST_CHECK(parse("state run\n  clip run\nlayer breath\n  additive\n  weight 0.5\nstate breathe\n  clip breathe\n", states).empty());
    anim = {};
    step(0.5f);
    TEST_CHECK(near(x(0), 1.0f + 0.75f) && near(x(3), 1.75f) && near(morphs[0], 0.35f + 0.075f));
    TEST_CHECK(near(pose[2].rotation.z, std::sin(0.125f)) && pose[0].rotation.w == 1.0f);
    // From another clip's first frame: the aim offset
    TEST_CHECK(parse("state run\n  clip run\nlayer aim\n  additive shoot\n  mask spine\nstate aim\n  blend pitch\n    shoot 0\n    up 1\n", states).empty());
    anim = {}, params = {};
    step(0.1f);
    TEST_CHECK(near(x(1), 1.0f) && near(x(0), 1.0f));
    params.set("pitch", 0.5f);
    step(0.1f);
    TEST_CHECK(near(x(0), 1.0f) && near(x(1), 3.0f) && near(x(2), 3.0f));
    // A joint or a clip the model doesn't have: the layer changes nothing
    TEST_CHECK(parse("state run\n  clip run\nlayer a\n  mask tail\nstate s\n  clip shoot\nlayer b\n  additive nothing\nstate s\n  clip up\n", states).empty());
    step(0.1f);
    TEST_CHECK(anim.layers.size() == 2); // a changed file: the layers start over
    for (u32 j = 0; j < 4; ++j) TEST_CHECK(near(x(j), 1.0f));

    // The same inputs give the same bits: two machines, or a match and its replay
    TEST_CHECK(parse(upper.c_str(), states).empty());
    const auto run = [&] {
        asset::AnimInstance a;
        asset::AnimParams p;
        std::vector<asset::JointPose> out;
        std::vector<f32> bits;
        for (u32 i = 0; i < 120; ++i) {
            p.set("firing", i % 40 < 25);
            if (i % 40 == 3) p.trigger("fire");
            asset::updateAnim(states, 0, clips, a, p, 1.0f / 60.0f);
            asset::animPose(states, sk, clips, a, out);
            for (const asset::JointPose& j : out) bits.insert(bits.end(), {j.translation.x, j.rotation.z, j.rotation.w});
        }
        return bits;
    };
    const std::vector<f32> one = run();
    TEST_CHECK(one == run() && *std::max_element(one.begin(), one.end()) > 4.0f);

    // Mistakes
    const auto fails = [&](const char* text, const char* with) {
        asset::AnimStates bad;
        const std::string got = parse(text, bad);
        asset::AnimInstance a;
        asset::AnimParams p;
        asset::updateAnim(bad, 0, clips, a, p, 0.1f); // what is left still plays
        asset::animPose(bad, sk, clips, a, pose);
        return got.find(with) != std::string::npos;
    };
    TEST_CHECK(fails("state a\n  clip run\n  empty\n", "only a state of a layer"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\nstate b\n  loop true\n", "has no clip"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\nstate b\n  empty\n  clip run\n", "is empty and has a clip"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\n", "has no states"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\nstate b\n  clip run\nlayer l\nstate b\n  clip run\n", "'l' is defined twice"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\nstate b\n  clip run\n  -> a if x\n", "unknown state 'a' of layer 'l'"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\nstate b\n  clip run\n  rootMotion hips\n", "before the first layer"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\n  mask hips 2\nstate b\n  clip run\n", "mask <joint>"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\n  weight 2\nstate b\n  clip run\n", "0 to 1"));
    TEST_CHECK(fails("state a\n  clip run\nlayer l\n  clip run\nstate b\n  clip run\n", "of a layer (mask"));
    TEST_CHECK(fails("layer l\nstate b\n  clip run\n", "layers need states"));
}

#if MEALKIT_TEST_UI

TEST_CASE(asset, animation_states) {
    asset::ModelCache models;
    const asset::Model* rig = models.get("models/characters/rig_figure.glb");
    TEST_CHECK(rig && rig->skinned());
    if (!rig || !rig->skinned()) return;
    asset::AnimStates states;
    std::vector<std::string> errs;
    states.parse("@format anim 1\n"
                 "state idle\n  clip idle\n  -> move if speed > 0.6 and grounded\n  -> wave on push\n  -> nowhere if x\n"
                 "state move\n  blend speed\n    run 3\n    idle 0\n  blendIn 0.2\n  event 0.25 Footstep\n  event 0.75 Footstep\n"
                 "  -> idle if speed < 0.4\n  -> bad\n"
                 "state wave\n  clip wave\n  loop false\n  blendIn 0\n  -> idle if end\n"
                 "frob\n",
                 "pawn.anim", "pawn", errs);
    std::string warnings;
    for (const std::string& e : errs) warnings += e + "\n";
    TEST_CHECK(states.setCount() == 1 && states.findSet("pawn") == 0 && states.findSet("crate") < 0);
    TEST_CHECK(warnings.find("unknown state 'nowhere'") != std::string::npos && warnings.find("pawn.anim(15)") != std::string::npos &&
               warnings.find("pawn.anim(21): expected \"state") != std::string::npos);    const asset::AnimStates::Set& set = states.set(0);
    TEST_CHECK(set.states.size() == 3 && set.states[1].points.size() == 2 && set.states[1].points[0].clip == "idle"); // sorted by value
    TEST_CHECK(set.states[0].transitions.size() == 2 && set.states[0].transitions[0].conds.size() == 2);

    asset::AnimInstance anim;
    asset::AnimParams params;
    std::vector<std::string> events;
    const f32 dt = 1.0f / 60.0f;
    asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.set == 0 && anim.state == 0 && anim.fade == 1.0f);
    params.set("speed", 2.0f); // not grounded yet: both conditions must hold
    asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.state == 0);
    params.set("grounded", true);
    asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.state == 1 && anim.from == 0 && anim.fade > 0.0f && anim.fade < 1.0f && anim.blend == 2.0f);
    std::vector<asset::JointPose> pose;
    asset::animPose(states, rig->skeleton, rig->clips, anim, pose);
    TEST_CHECK(pose.size() == rig->skeleton.joints.size());
    // Two full cycles (cycle = lerp of idle/run lengths at speed 2): four footsteps, fade finished
    const f32 cycle = [&] {
        const f32 i = asset::findClip(rig->clips, "idle")->duration, r = asset::findClip(rig->clips, "run")->duration;
        return i + (r - i) * (2.0f / 3.0f);
    }();
    events.clear();
    for (f32 t = 0.0f; t < cycle * 2.0f - dt; t += dt) asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(events.size() == 4 && events[0] == "Footstep" && anim.fade == 1.0f && anim.state == 1);
    // Trigger from move isn't listed → stays; slowing down returns to idle, then the trigger plays wave until its end
    params.trigger("push");
    asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.state == 1 && params.triggers.empty());
    params.set("speed", 0.0f);
    asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.state == 0);
    params.trigger("push");
    asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.state == 2 && anim.fade == 1.0f);
    const f32 waveSeconds = asset::findClip(rig->clips, "wave")->duration;
    for (f32 t = 0.0f; t < waveSeconds + 0.1f; t += dt) asset::updateAnim(states, 0, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.state == 0);
    // Unknown set resets
    asset::updateAnim(states, 5, rig->clips, anim, params, dt, &events);
    TEST_CHECK(anim.set == -1);
}
#endif

#if MEALKIT_TEST_UI

// Two-bone IK, 2D blend space, root motion and motion warping (view side, docs/DECISIONS.md 2026-11-25)
TEST_CASE(asset, animation_ik_rootmotion) {
    // hip(0) → knee(1) → ankle(2): a leg hanging down, thigh and shin 1 long, hip at height 2; "hips" root joint above
    asset::Skeleton sk;
    const auto joint = [&](const char* name, i32 parent, Vec3 t) {
        asset::Skeleton::Joint j;
        j.name = name;
        j.parent = parent;
        j.rest.translation = t;
        sk.joints.push_back(j);
    };
    joint("hips", -1, {0, 2, 0});
    joint("knee", 0, {0, -1, 0});
    joint("ankle", 1, {0, -1, 0});
    std::vector<asset::JointPose> pose;
    asset::restPose(sk, pose);
    asset::IkJoints leg;
    leg.root = 0, leg.mid = 1, leg.tip = 2;
    leg.pole = {0, 0, 1};
    leg.hasPole = true;
    // Forward kinematics here must agree with the skinning matrices
    std::vector<Mat4> world;
    asset::jointMatrices(sk, pose, world);
    TEST_CHECK(length(asset::jointPosition(sk, pose, 2) - Vec3{0, 0, 0}) < 1e-5f && std::fabs(world[2].m[3][1]) < 1e-5f);
    // Reachable target: the ankle lands on it, the knee bends towards the pole
    const Vec3 target{0.5f, 0.6f, 0.3f};
    TEST_CHECK(asset::solveTwoBone(sk, leg, target, 1.0f, pose));
    TEST_CHECK(length(asset::jointPosition(sk, pose, 2) - target) < 1e-3f);
    const Vec3 knee = asset::jointPosition(sk, pose, 1);
    TEST_CHECK(std::fabs(length(knee - Vec3{0, 2, 0}) - 1.0f) < 1e-3f && knee.z > 0.3f); // bone length kept, bends forward
    // Out of reach: stretches straight towards the target and reports false
    asset::restPose(sk, pose);
    TEST_CHECK(!asset::solveTwoBone(sk, leg, {3.0f, 2.0f, 0.0f}, 1.0f, pose));
    const Vec3 far = asset::jointPosition(sk, pose, 2);
    TEST_CHECK(far.x > 1.9f && std::fabs(far.y - 2.0f) < 0.05f);
    // Weight 0 leaves the pose; 0.5 is part of the way
    asset::restPose(sk, pose);
    asset::solveTwoBone(sk, leg, target, 0.0f, pose);
    TEST_CHECK(length(asset::jointPosition(sk, pose, 2)) < 1e-5f);
    asset::solveTwoBone(sk, leg, target, 0.5f, pose);
    const f32 half = length(asset::jointPosition(sk, pose, 2) - target);
    TEST_CHECK(half > 1e-3f && half < length(target));
    // Feet on terrain: ground target keeps x/z, height = ground + ankle; hips offset lowers the whole leg
    leg.ankle = 0.1f;
    asset::restPose(sk, pose);
    const Vec3 g = asset::groundTarget(sk, leg, pose, 0.4f);
    TEST_CHECK(std::fabs(g.y - 0.5f) < 1e-5f && std::fabs(g.x) < 1e-5f);
    asset::offsetJoint(sk, 0, -0.25f, pose);
    TEST_CHECK(std::fabs(asset::jointPosition(sk, pose, 2).y + 0.25f) < 1e-5f);

    // IK table: ids, joint resolution, bad rows
    sim::Table<asset::IkChain> table;
    const auto row = [&](const char* id, const char* r, const char* m, const char* t, const char* pole) {
        asset::IkChain c;
        c.root = r, c.mid = m, c.tip = t, c.pole = pole;
        table.ids.push_back(id);
        table.rows.push_back(c);
    };
    row("pawn.legL", "hips", "knee", "ankle", "0 0 1");
    row("pawn.bad", "hips", "knee", "nope", "x");
    row("nodot", "hips", "knee", "ankle", "");
    asset::IkChains chains;
    std::string warnings;
    chains.build(table, &warnings);
    TEST_CHECK(chains.find("pawn", "legL", sk).valid() && chains.find("pawn", "legL", sk).hasPole);
    TEST_CHECK(!chains.find("pawn", "bad", sk).valid() && !chains.find("pawn", "legR", sk).valid());
    TEST_CHECK(chains.names("pawn").size() == 2 && warnings.find("nodot") != std::string::npos && warnings.find("pole") != std::string::npos);

    // Root motion: a 1 s looping clip whose hips travel 2 units along x per cycle
    asset::AnimationClip walk;
    walk.name = "walk";
    walk.frames = asset::kClipFrameRate + 1;
    walk.duration = 1.0f;
    for (u32 f = 0; f < walk.frames; ++f) {
        std::vector<asset::JointPose> p;
        asset::restPose(sk, p);
        p[0].translation.x = 2.0f * static_cast<f32>(f) / static_cast<f32>(asset::kClipFrameRate);
        walk.poses.insert(walk.poses.end(), p.begin(), p.end());
    }
    TEST_CHECK(length(asset::clipRootTravel(sk, walk, 0) - Vec3{2, 0, 0}) < 1e-4f);
    TEST_CHECK(length(asset::clipRootDelta(sk, walk, 0, 0.75f, 1.25f, true) - Vec3{1, 0, 0}) < 1e-4f); // across the loop point
    std::vector<asset::JointPose> moved;
    asset::samplePose(sk, walk, 0.5f, true, moved);
    const Vec3 removed = asset::stripRootMotion(sk, 0, moved);
    TEST_CHECK(std::fabs(removed.x - 1.0f) < 1e-4f && std::fabs(moved[0].translation.x) < 1e-6f && moved[0].translation.y == 2.0f);

    // State with rootMotion: pose stays in place, the per-update delta sums to the clip travel; a 2D blend space picks clips by weight
    asset::AnimStates anims;
    std::vector<std::string> aw;
    anims.parse("@format anim 1\nstate walk\n  blend x y\n    walk 0 0\n    walk 1 1\n  rootMotion hips\n", "pawn.anim", "pawn", aw);
    TEST_CHECK(aw.empty() && anims.set(0).states[0].points.size() == 2 && anims.set(0).states[0].points[1].at2 == 1.0f);
    std::vector<asset::AnimationClip> clips{walk};
    asset::AnimInstance inst;
    asset::AnimParams params;
    Vec3 sum{};
    const f32 dt = 1.0f / 60.0f;
    for (int i = 0; i < 120; ++i) { // two cycles
        asset::updateAnim(anims, 0, clips, inst, params, dt);
        sum += asset::animRootDelta(anims, sk, clips, inst);
    }
    TEST_CHECK(std::fabs(sum.x - 4.0f) < 0.02f && std::fabs(sum.y) < 1e-6f);
    asset::animPose(anims, sk, clips, inst, moved);
    TEST_CHECK(std::fabs(moved[0].translation.x) < 1e-6f);

    // Root offset eases back to the simulation position; warp scales and turns the travel onto a target
    asset::RootOffset off;
    off.add({1, 0, 0});
    for (int i = 0; i < 600; ++i) off.update(dt, 0.5f);
    TEST_CHECK(length(off.offset) == 0.0f);
    const asset::MotionWarp warp = asset::MotionWarp::make({2, 0, 0}, {0, 0, 3});
    const Vec3 warped = warp.apply({2, 0, 0});
    TEST_CHECK(warp.active && length(warped - Vec3{0, 0, 3}) < 1e-4f && std::fabs(warp.apply({0, 0.5f, 0}).y - 0.5f) < 1e-6f);
    TEST_CHECK(!asset::MotionWarp::make({0, 0, 0}, {1, 0, 0}).active);
    TEST_CHECK(asset::MotionWarp::make({1, 0, 0}, {10, 0, 0}, 2.0f).scale == 2.0f); // scale is capped
}
#endif

#if MEALKIT_TEST_UI

// Texture cache mipmaps: size halves, sRGB averages in linear, normals renormalize to length 1. half conversion
TEST_CASE(asset, texture_mips) {
    std::vector<u8> rgba(4 * 2 * 4); // 4x2: left half white, right half black
    for (u32 y = 0; y < 2; ++y)
        for (u32 x = 0; x < 4; ++x)
            for (u32 c = 0; c < 4; ++c) rgba[(y * 4 + x) * 4 + c] = (x < 2 || c == 3) ? 255 : 0;
    std::vector<std::vector<u8>> mips;
    render::buildMips(rgba.data(), 4, 2, true, false, mips);
    TEST_CHECK(mips.size() == 3 && mips[1].size() == 2 * 1 * 4 && mips[2].size() == 4);
    TEST_CHECK(mips[2][0] == 188 && mips[2][3] == 255); // linear average of white/black 0.5 = sRGB 188
    render::buildMips(rgba.data(), 4, 2, false, false, mips);
    TEST_CHECK(mips[2][0] == 128);
    std::vector<u8> normals = {255, 128, 128, 255, 0, 128, 128, 255}; // +x, -x → average points toward z
    render::buildMips(normals.data(), 2, 1, false, true, mips);
    TEST_CHECK(mips.size() == 2 && mips[1][0] == 128);
    TEST_CHECK(render::packHalf2(1.0f, 0.5f) == (0x3C00u | (0x3800u << 16)) && render::packHalf2(0.0f, -2.0f) == (0xC000u << 16));
}
#endif

#if MEALKIT_TEST_UI

// Model kinds: kind is the first folder under models/
TEST_CASE(asset, asset_model_kind) {
    TEST_CHECK(asset::modelKind("models/characters/hero.glb") == asset::ModelKind::Character);
    TEST_CHECK(asset::modelKind("models/environment/cliff.glb") == asset::ModelKind::Environment);
    TEST_CHECK(asset::modelKind("models/tree.glb") == asset::ModelKind::Prop);
    TEST_CHECK(asset::modelKind("models\\environment\\rock.glb") == asset::ModelKind::Environment); // backslashes
    TEST_CHECK(asset::modelKind("models/other/x.glb") == asset::ModelKind::Prop);
}
#endif


#if MEALKIT_ASSET_IMPORT
// Recast bake: a 20 x 20 m floor with a wall (x 0..1 m, z -10..4 m, 3 m high) that leaves a gap at z 4..10. A path from one side to the other
// must go through the gap; the same input bakes to the same mesh; the baked bytes load back.
TEST_CASE(asset, navmesh_bake) {
    std::vector<Vec3> tris;
    const auto quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d) { // a, b, c, d around a face, normal = cross(b - a, c - a) points out
        tris.insert(tris.end(), {a, b, c, a, c, d});
    };
    quad({-10, 0, -10}, {-10, 0, 10}, {10, 0, 10}, {10, 0, -10}); // floor, facing up
    const f32 x0 = 0.0f, x1 = 1.0f, z0 = -10.0f, z1 = 4.0f, h = 3.0f;
    quad({x0, h, z0}, {x0, h, z1}, {x1, h, z1}, {x1, h, z0}); // top
    quad({x0, 0, z1}, {x0, h, z1}, {x0, h, z0}, {x0, 0, z0}); // -x side
    quad({x1, 0, z0}, {x1, h, z0}, {x1, h, z1}, {x1, 0, z1}); // +x side
    quad({x0, 0, z1}, {x1, 0, z1}, {x1, h, z1}, {x0, h, z1}); // +z end
    quad({x0, 0, z0}, {x0, h, z0}, {x1, h, z0}, {x1, 0, z0}); // -z end

    asset::NavMeshBakeSettings s;
    sim::NavMesh mesh, again;
    TEST_CHECK(asset::bakeNavMesh(tris.data(), static_cast<u32>(tris.size() / 3), s, mesh) && !mesh.empty());
    TEST_CHECK(asset::bakeNavMesh(tris.data(), static_cast<u32>(tris.size() / 3), s, again));
    Hasher h1, h2;
    mesh.hash(h1);
    again.hash(h2);
    TEST_CHECK(h1.value == h2.value);

    sim::NavMeshSearch search;
    Vec3 out[32];
    u32 n = 0;
    TEST_CHECK(sim::findNavPath(mesh, search, {-5.0f, 0.0f, -5.0f}, {5.0f, 0.0f, -5.0f}, out, 32, n) == sim::PathResult::Found);
    bool aroundWall = false;
    for (u32 i = 0; i < n; ++i) aroundWall = aroundWall || out[i].z >= 4.0f; // the route turns at the wall's free end
    TEST_CHECK(n >= 2 && aroundWall);
    TEST_CHECK(sim::findNavPath(mesh, search, {-5.0f, 0.0f, 5.0f}, {5.0f, 0.0f, 5.0f}, out, 32, n) == sim::PathResult::Found && n == 1); // gap: straight

    // The agent radius keeps the mesh off the wall and the edge of the floor
    sim::NavVert at;
    TEST_CHECK(mesh.locate({0.5f, 3.0f, -5.0f}, at, 0.5f, 0.0f) == sim::NavMesh::kNone); // on top of the wall: no floor there
    TEST_CHECK(mesh.locate({-9.9f, 0.0f, 0.0f}, at, 0.5f, 0.0f) == sim::NavMesh::kNone);

    const std::vector<u8> bytes = mesh.serialize();
    sim::NavMesh loaded;
    TEST_CHECK(loaded.deserialize(bytes.data(), bytes.size()));
    Hasher h3;
    loaded.hash(h3);
    TEST_CHECK(h3.value == h1.value);

    // A hill (a 4 m high dome, 20 m across, on the floor's grid): the mesh follows it within maxHeightError, and stays in one piece
    const auto height = [](i32 x, i32 z) { return std::max(0.0f, 4.0f - 0.04f * static_cast<f32>(x * x + z * z)); };
    std::vector<Vec3> hill;
    for (i32 x = -16; x < 16; ++x)
        for (i32 z = -16; z < 16; ++z) {
            const auto at3 = [&](i32 i, i32 j) { return Vec3{static_cast<f32>(i), height(i, j), static_cast<f32>(j)}; };
            hill.insert(hill.end(), {at3(x, z), at3(x, z + 1), at3(x + 1, z + 1), at3(x, z), at3(x + 1, z + 1), at3(x + 1, z)});
        }
    sim::NavMesh rough, fine;
    asset::NavMeshBakeSettings any = s;
    any.maxHeightError = 0.0f;
    TEST_CHECK(asset::bakeNavMesh(hill.data(), static_cast<u32>(hill.size() / 3), any, rough));
    TEST_CHECK(asset::bakeNavMesh(hill.data(), static_cast<u32>(hill.size() / 3), s, fine) && fine.polyCount() > rough.polyCount());
    u32 missed = 0;
    for (i32 x = -14; x <= 14; ++x)
        for (i32 z = -14; z <= 14; ++z) // 0.8 m: the allowed error, a voxel of height and the slope over half a cell
            missed += fine.locate({static_cast<f32>(x), height(x, z), static_cast<f32>(z)}, at, 0.8f, 0.0f) == sim::NavMesh::kNone ? 1u : 0u;
    TEST_CHECK(missed == 0);
    TEST_CHECK(rough.locate({0.0f, 4.0f, 0.0f}, at, 0.75f, 0.0f) == sim::NavMesh::kNone); // without it the top is far above the mesh
    TEST_CHECK(sim::findNavPath(fine, search, {-14.0f, 0.0f, -13.0f}, {14.0f, 0.0f, 13.0f}, out, 32, n) == sim::PathResult::Found);

    sim::NavMesh none;
    TEST_CHECK(!asset::bakeNavMesh(nullptr, 0, s, none) && none.empty());
    asset::NavMeshBakeSettings bad = s;
    bad.cellSize = 0.0f;
    TEST_CHECK(!asset::bakeNavMesh(tris.data(), static_cast<u32>(tris.size() / 3), bad, none));
}
#endif

// A baked mesh as a project file: found by the scene's name, the same bytes read back, damaged files refused, and the geometry fingerprint of a
// physics world's static collision tells a changed scene from an unchanged one
#if MEALKIT_ASSET_IMPORT
TEST_CASE(asset, navmesh_scene_file) {
    physics::PhysicsWorld world;
    world.init(64, 1);
    physics::BodyDesc d;
    d.motion = physics::Motion::Static;
    d.position = {0.0f, -0.5f, 0.0f};
    world.createBox({8.0f, 0.5f, 8.0f}, d);
    std::vector<Vec3> triangles;
    world.staticTriangles(triangles);
    const asset::NavMeshBakeSettings settings;
    asset::NavMeshFile file;
    TEST_CHECK(asset::bakeNavMesh(triangles.data(), static_cast<u32>(triangles.size() / 3), settings, file.mesh));
    file.geometry = asset::navMeshGeometry(triangles);
    file.settings = asset::navMeshSettingsHash(settings);

    const std::string bytes = file.write();
    asset::NavMeshFile back;
    TEST_CHECK(back.read(bytes) && back.geometry == file.geometry && back.settings == file.settings && back.write() == bytes);
    TEST_CHECK(!back.read(bytes.substr(0, bytes.size() - 1)) && back.mesh.empty() && !back.read("MKNF") && !back.read({}));

    // The order of the triangles doesn't matter, a moved corner does
    std::vector<Vec3> other(triangles.begin() + 3, triangles.end());
    other.insert(other.end(), triangles.begin(), triangles.begin() + 3);
    TEST_CHECK(asset::navMeshGeometry(other) == file.geometry);
    other[0].y += 0.01f;
    TEST_CHECK(asset::navMeshGeometry(other) != file.geometry);
    asset::NavMeshBakeSettings thin = settings;
    thin.agentRadius = 0.2f;
    TEST_CHECK(asset::navMeshSettingsHash(thin) != file.settings);

    TEST_CHECK(asset::navMeshFileFor("arena") == "navmesh/arena.navmesh" && asset::navMeshFileFor({}).empty());
    const std::string before = projectRoot(), root = userDataDirectory() + "/mealkit-test-navmesh";
    TEST_CHECK(createDirectories(root + "/assets/navmesh") && writeTextFile(root + "/assets/navmesh/arena.navmesh", bytes));
    setProjectRoot(root);
    scene::Scene s;
    sim::NavMesh mesh;
    TEST_CHECK(!asset::loadSceneNavMesh(s, world, mesh) && asset::hashSceneNavMesh(s) == 0); // a scene without a file name
    s.name = "arena";
    TEST_CHECK(asset::loadSceneNavMesh(s, world, mesh) && mesh.polyCount() == file.mesh.polyCount() && asset::hashSceneNavMesh(s) != 0);
    s.name = "other";
    TEST_CHECK(!asset::loadSceneNavMesh(s, world, mesh) && mesh.empty() && asset::hashSceneNavMesh(s) == 0);
    setProjectRoot(before);
    removeFile(root + "/assets/navmesh/arena.navmesh");
}
#endif

// Root motion as whole millimeters per tick: the travel comes out exactly whatever the tick rate, speed and scale only change what they say, and
// the velocity follows the facing. `rootMotion <joint> sim` takes the travel out of the pose without a visual offset
TEST_CASE(asset, root_motion_curve) {
    asset::Skeleton sk;
    asset::Skeleton::Joint hips;
    hips.name = "hips";
    hips.rest.translation = {0.0f, 1.0f, 0.0f};
    sk.joints.push_back(hips);
    asset::AnimationClip lunge; // half a second: 2 m forward (glTF -z), 0.3 m right, hopping 0.5 m halfway
    lunge.name = "lunge";
    lunge.frames = 16;
    lunge.duration = 0.5f;
    for (u32 f = 0; f < 16; ++f) {
        const f32 t = static_cast<f32>(f) / 15.0f;
        asset::JointPose p = hips.rest;
        p.translation = {0.3f * t, 1.0f + 2.0f * t * (1.0f - t), -2.0f * t * t};
        lunge.poses.push_back(p);
    }
    const asset::RootMotion at30 = asset::bakeRootMotion(sk, lunge, 0, 1.0f, 1.0f, true, 30);
    TEST_CHECK(at30.ticks() == 15 && at30.travel() == (asset::RootStep{300, 0, 2000}) && at30.at[0] == asset::RootStep{});
    const asset::RootMotion at60 = asset::bakeRootMotion(sk, lunge, 0, 1.0f, 1.0f, true, 60);
    TEST_CHECK(at60.ticks() == 30 && at60.travel() == at30.travel() && at60.at[20] == at30.at[10]);
    const asset::RootMotion slow = asset::bakeRootMotion(sk, lunge, 0, 0.7f, 2.0f, false, 30);
    TEST_CHECK(slow.ticks() == 22 && slow.travel() == (asset::RootStep{600, 0, 4000})); // 15 / 0.7 = 21.4: the last tick is cut short
    TEST_CHECK(asset::bakeRootMotion(sk, lunge, -1, 1.0f, 1.0f, false, 30).ticks() == 0);

    // The velocities of all ticks add up to the travel, turned to the facing: +x is forward here, so right is -z
    Vec3 moved{};
    for (u32 t = 0; t < at30.ticks(); ++t) moved += at30.velocity(t, {1.0f, 0.0f, 0.0f}) * (1.0f / 30.0f);
    TEST_CHECK(length(moved - Vec3{2.0f, 0.0f, -0.3f}) < 1e-3f && at30.velocity(3, {0, 0, 1}).y > 0.0f);
    TEST_CHECK(slow.velocity(3, {0, 0, 1}).y == 0.0f && lengthSq(at30.velocity(15, {0, 0, 1})) == 0.0f);

    // An armature in centimeters, turned upright by the node above it (Blender export): the same travel
    asset::Skeleton cm = sk;
    asset::JointPose above;
    above.scale = {0.01f, 0.01f, 0.01f};
    cm.root = asset::composeTrs(above);
    asset::AnimationClip big = lunge;
    for (asset::JointPose& p : big.poses) p.translation = p.translation * 100.0f;
    TEST_CHECK(asset::bakeRootMotion(cm, big, 0, 1.0f, 1.0f, true, 30).travel() == at30.travel());

    asset::AnimStates states;
    std::vector<std::string> errors;
    TEST_CHECK(states.parse("@format anim 1\nstate a\n  clip lunge\n  loop false\n  rootMotion hips sim\nstate b\n  clip lunge\n  rootMotion hips sim y\n"
                            "state c\n  clip lunge\n  loop false\n  rootMotion hips\n", "t.anim", "t", errors));
    TEST_CHECK(!states.parse("@format anim 1\nstate a\n  clip lunge\n  rootMotion hips simulate\n", "u.anim", "u", errors) && errors.size() == 1);
    const std::vector<asset::AnimationClip> clips = {lunge};
    for (u32 i = 0; i < 3; ++i) {
        asset::AnimInstance anim;
        anim.set = 0;
        anim.state = i;
        asset::AnimParams params;
        asset::updateAnim(states, 0, clips, anim, params, 0.25f);
        std::vector<asset::JointPose> pose;
        asset::animPose(states, sk, clips, anim, pose);
        TEST_CHECK(pose[0].translation.x == 0.0f && pose[0].translation.z == 0.0f);
        TEST_CHECK(i == 1 ? pose[0].translation.y == 1.0f : pose[0].translation.y > 1.4f);
        TEST_CHECK((lengthSq(asset::animRootDelta(states, sk, clips, anim)) > 0.0f) == (i == 2));
    }
}

} // namespace

TEST_CASE(asset, surface_param_extras) {
    asset::MaterialData data;
    std::vector<std::string> problems;
    std::string surface;
    std::vector<asset::SurfaceValue> values;
    asset::applyMaterialExtras(R"({"mealkit_surface": "lava", "mealkit_param_glow": 7.5, "mealkit_param_tint": [1, 0.5, 0], "mealkit_param_bad": "../x.png"})",
                               data, problems, &surface, &values);
    TEST_CHECK(surface == "lava" && values.size() == 2 && problems.size() == 1);
    TEST_CHECK(values[0].name == "glow" && values[0].count == 1 && values[0].value[0] == 7.5f && values[1].count == 3);

    values.clear(), problems.clear();
    asset::applyMaterialExtras(R"({"mealkit_param_foam": "textures/foam.png", "mealkit_param_unset": ""})", data, problems, &surface, &values);
    TEST_CHECK(values.size() == 1 && values[0].path == "textures/foam.png" && values[0].count == 0 && problems.empty());
}
