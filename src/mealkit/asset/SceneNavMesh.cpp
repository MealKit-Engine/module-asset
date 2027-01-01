#include "mealkit/asset/SceneNavMesh.h"

#include "mealkit/asset/Cooked.h" // MEALKIT_ASSET_IMPORT
#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/physics/PhysicsWorld.h"
#include "mealkit/platform/Paths.h"
#include "mealkit/scene/Scene.h"

namespace mealkit::asset {
namespace {

constexpr char kFileMagic[4] = {'M', 'K', 'N', 'F'};
constexpr u32 kFileVersion = 1;
constexpr size_t kFileHeader = 4 + 4 + 8 + 8;

void putInt(std::string& out, u64 v, u32 bytes) {
    for (u32 i = 0; i < bytes; ++i) out.push_back(static_cast<char>(static_cast<u8>(v >> (8 * i))));
}

u64 getInt(const std::string& in, size_t at, u32 bytes) {
    u64 v = 0;
    for (u32 i = 0; i < bytes; ++i) v |= static_cast<u64>(static_cast<u8>(in[at + i])) << (8 * i);
    return v;
}

} // namespace

std::string NavMeshFile::write() const {
    std::string out(kFileMagic, sizeof kFileMagic);
    putInt(out, kFileVersion, 4);
    putInt(out, geometry, 8);
    putInt(out, settings, 8);
    const std::vector<u8> bytes = mesh.serialize();
    out.append(bytes.begin(), bytes.end());
    return out;
}

bool NavMeshFile::read(const std::string& bytes) {
    *this = NavMeshFile{};
    if (bytes.size() < kFileHeader || bytes.compare(0, sizeof kFileMagic, kFileMagic, sizeof kFileMagic) != 0 || getInt(bytes, 4, 4) != kFileVersion)
        return false;
    if (!mesh.deserialize(reinterpret_cast<const u8*>(bytes.data()) + kFileHeader, bytes.size() - kFileHeader)) return false;
    geometry = getInt(bytes, 8, 8);
    settings = getInt(bytes, 16, 8);
    return true;
}

std::string navMeshFileFor(const std::string& sceneName) {
    return sceneName.empty() ? std::string() : std::string(kNavMeshFolder) + "/" + sceneName + ".navmesh";
}

u64 navMeshGeometry(const std::vector<Vec3>& triangles) {
    u64 sum = 0;
    for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
        Hasher h;
        for (size_t c = t; c < t + 3; ++c) {
            h.add(sim::navToMm(triangles[c].x));
            h.add(sim::navToMm(triangles[c].y));
            h.add(sim::navToMm(triangles[c].z));
        }
        sum += h.value;
    }
    Hasher h;
    h.add(static_cast<u64>(triangles.size() / 3));
    h.add(sum);
    return h.value;
}

u64 navMeshSettingsHash(const NavMeshBakeSettings& settings) {
    Hasher h;
    reflect::hashStruct(reflect::typeOf<NavMeshBakeSettings>(), &settings, h);
    return h.value;
}

bool loadSceneNavMesh(const scene::Scene& scene, [[maybe_unused]] const physics::PhysicsWorld& physics, sim::NavMesh& out) {
    out = sim::NavMesh{};
    const std::string asset = navMeshFileFor(scene.name);
    const std::string path = asset.empty() ? std::string() : findAssetFile(asset);
    std::string bytes;
    if (path.empty() || !readTextFile(path, bytes)) return false;
    NavMeshFile file;
    if (!file.read(bytes)) {
        MEALKIT_ERROR("assets/%s is not a navigation mesh this engine reads - bake it again (Scene > Bake Navigation Mesh)", asset.c_str());
        return false;
    }
#if MEALKIT_ASSET_IMPORT
    std::vector<Vec3> triangles;
    physics.staticTriangles(triangles);
    if (navMeshGeometry(triangles) != file.geometry)
        MEALKIT_WARN("assets/%s doesn't fit this match's collision: the scene changed since the bake, or MkRender baked it without the built game and "
                     "the game's code adds walls or floors - bake it again (MkEditor: Scene > Bake Navigation Mesh)", asset.c_str());
#endif
    out = std::move(file.mesh);
    return true;
}

u64 hashSceneNavMesh(const scene::Scene& scene) {
    const std::string asset = navMeshFileFor(scene.name);
    const std::string path = asset.empty() ? std::string() : findAssetFile(asset);
    std::string bytes;
    if (path.empty() || !readTextFile(path, bytes)) return 0;
    Hasher h;
    h.bytes(bytes.data(), bytes.size());
    return h.value;
}

} // namespace mealkit::asset
