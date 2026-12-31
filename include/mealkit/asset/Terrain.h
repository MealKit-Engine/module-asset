#pragma once

#include "mealkit/core/Math.h"
#include "mealkit/asset/MeshData.h"

#include <cfloat>
#include <string>
#include <vector>

// Heightmap terrain (scene kind scene::kTypeTerrain): 16-bit PNG heights filling the object's box.
// Sample (x, z) sits at center + (-size.x/2 + x * size.x/(n-1), -size.y/2 + s/65535 * size.y, -size.z/2 + z * size.z/(n-1)).
// The same samples feed the collision (physics::PhysicsWorld::createHeightField, integer decode, so the same on every PC),
// and the view's chunk meshes (same diagonal as Jolt's triangles). Painting is MkRender's (mkterrain), which writes the PNG.
namespace mealkit::asset {

// Holes: the alpha of a gray + alpha PNG (MkRender's hole brush; alpha 0 = hole, anything else solid; other PNG kinds have none).
// A hole sample takes away every triangle that uses it: in the view's meshes, the collision, raycasts and height queries.
inline constexpr f32 kNoHeight = FLT_MAX; // terrainHeights' value for a hole: Jolt's "no collision" sample

// Samples in grid order: index = z * size + x, z = 0 at the -z edge (PNG rows are flipped on load/save: the image's top row is +z)
struct Heightmap {
    u32 size = 0; // samples per side
    std::vector<u16> samples;
    std::vector<u8> holes; // same order, 1 = hole (the height stays in samples). Empty = no holes

    bool hasHoles() const { return !samples.empty() && holes.size() == samples.size(); }
    bool hole(u32 x, u32 z) const { return hasHoles() && holes[static_cast<size_t>(z) * size + x] != 0; }
    bool valid() const { return size >= 2 && samples.size() == static_cast<size_t>(size) * size; }
    u16 at(u32 x, u32 z) const { return samples[static_cast<size_t>(z) * size + x]; }
    u64 hash() const;
};

Heightmap flatHeightmap(u32 size, u16 value);
// PNG (16-bit or 8-bit, any channel count: the first channel is read; holes from gray + alpha) → heightmap. Must be square
bool decodeHeightmap(const u8* png, size_t bytes, Heightmap& out, std::string& error);
bool loadHeightmap(const std::string& file, Heightmap& out, std::string& error);

// Heights in meters above the box bottom, grid order (collision). A hole is kNoHeight
void terrainHeights(const Heightmap& map, f32 height, std::vector<f32>& out);
// Surface height (world y) at world x/z on the collision triangles. false outside the terrain and over a hole
bool terrainHeightAt(const Heightmap& map, Vec3 center, Vec3 size, f32 x, f32 z, f32* y);
// First hit of a ray (dir normalized) with the surface (it passes through holes): distance, or -1 if none within maxDistance (editor picking)
f32 raycastTerrain(const Heightmap& map, Vec3 center, Vec3 size, Vec3 origin, Vec3 dir, f32 maxDistance);

// ---------------------------------------------------------------- View: layer weights (splat map)
// RGBA8 PNG over the same box (view only, not in the content hash): R, G, B, A = weights of terrain layers 0..3 (TerrainFields::layers).
// Like the heightmap, the image's top row is the +z edge. Any square size; sampled bilinearly at each vertex.
// A second map of the same form (TerrainFields::splatmap2) holds layers 4..7; the renderer reads it per pixel
struct Splatmap {
    u32 size = 0;
    std::vector<u32> texels; // grid order like Heightmap (z = 0 at the -z edge), RGBA8 little endian (R in the low byte)
    bool valid() const { return size >= 2 && texels.size() == static_cast<size_t>(size) * size; }
};
bool decodeSplatmap(const u8* png, size_t bytes, Splatmap& out, std::string& error);
bool loadSplatmap(const std::string& file, Splatmap& out, std::string& error);
// Weights at u, v in 0..1 over the box (u along +x, v along +z), bilinear, packed RGBA8
u32 sampleSplatmap(const Splatmap& map, f32 u, f32 v);

// ---------------------------------------------------------------- View: chunk meshes
inline constexpr u32 kTerrainChunkCells = 32; // cells per chunk side at LOD 0
inline constexpr u32 kTerrainLods = 3;        // LOD n skips 2^n samples
u32 terrainChunks(const Heightmap& map);      // chunks per side
// One chunk's mesh, vertices relative to the box center (instance at the center, scale 1), with skirts that hide cracks between LODs.
// A chunk with holes is built at full detail whatever lod says (a coarser one would close or widen them).
// With a splat map the vertex colors are its weights and every vertex uses `material` (a kMaterialTerrain material)
void buildTerrainChunk(const Heightmap& map, Vec3 size, u32 cx, u32 cz, u32 lod, MeshData& out, const Splatmap* splat = nullptr,
                       u16 material = 0);
// LOD by distance from the camera to the chunk center (in chunk widths)
u32 terrainLod(f32 distance, f32 chunkWidth);

} // namespace mealkit::asset
