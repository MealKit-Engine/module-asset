#include "mealkit/asset/Terrain.h"

#include "mealkit/core/Hash.h"
#include "mealkit/core/Zip.h"
#include "mealkit/platform/Paths.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Core-side PNG decode (headless servers load heightmaps too). Static copies so they don't clash with the front end's stb_image (ui/StbImpl.cpp)
#pragma warning(push, 0)
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"
#pragma warning(pop)

namespace mealkit::asset {
namespace {

constexpr f32 kMaxSample = 65535.0f;

struct Grid { // sample spacing of a placed heightmap
    Vec3 origin; // world position of sample (0, 0) at height 0
    f32 dx, dz, height;
};

Grid gridOf(const Heightmap& map, Vec3 center, Vec3 size) {
    const f32 cells = static_cast<f32>(map.size - 1);
    return {center - size * 0.5f, size.x / cells, size.z / cells, size.y};
}

f32 sampleMeters(const Heightmap& map, u32 x, u32 z, f32 height) { return static_cast<f32>(map.at(x, z)) * (height / kMaxSample); }

} // namespace

u64 Heightmap::hash() const {
    Hasher h;
    h.add(size);
    if (!samples.empty()) h.bytes(samples.data(), samples.size() * sizeof(u16));
    if (hasHoles()) h.bytes(holes.data(), holes.size()); // without holes: the hash of before
    return h.value;
}

Heightmap flatHeightmap(u32 size, u16 value) {
    Heightmap map;
    map.size = std::max(size, 2u);
    map.samples.assign(static_cast<size_t>(map.size) * map.size, value);
    return map;
}

bool decodeHeightmap(const u8* png, size_t bytes, Heightmap& out, std::string& error) {
    int w = 0, h = 0, channels = 0;
    // Gray + alpha carries the holes; every other kind is read as one channel
    const bool alpha = stbi_info_from_memory(png, static_cast<int>(bytes), &w, &h, &channels) && channels == 2;
    stbi_us* pixels = stbi_load_16_from_memory(png, static_cast<int>(bytes), &w, &h, &channels, alpha ? 2 : 1);
    if (!pixels) {
        error = std::string("not a readable PNG (") + stbi_failure_reason() + ")";
        return false;
    }
    if (w != h || w < 2) {
        stbi_image_free(pixels);
        error = "heightmap must be square with at least 2 samples per side (got " + std::to_string(w) + "x" +
                std::to_string(h) + ")";
        return false;
    }
    out.size = static_cast<u32>(w);
    out.samples.resize(static_cast<size_t>(w) * w);
    out.holes.clear();
    const size_t step = alpha ? 2 : 1;
    bool anyHole = false;
    std::vector<u8> holes(alpha ? out.samples.size() : 0);
    for (int row = 0; row < h; ++row) { // image top row = +z edge
        const size_t to = static_cast<size_t>(h - 1 - row) * w;
        for (int x = 0; x < w; ++x) {
            const stbi_us* p = pixels + (static_cast<size_t>(row) * w + x) * step;
            out.samples[to + x] = p[0];
            if (alpha && p[1] == 0) holes[to + x] = 1, anyHole = true;
        }
    }
    if (anyHole) out.holes = std::move(holes);
    stbi_image_free(pixels);
    return true;
}

bool loadHeightmap(const std::string& file, Heightmap& out, std::string& error) {
    FILE* f = openFile(file, "rb");
    if (!f) {
        error = "cannot open " + file;
        return false;
    }
    std::vector<u8> bytes;
    fseek(f, 0, SEEK_END);
    bytes.resize(static_cast<size_t>(std::max(0L, ftell(f))));
    fseek(f, 0, SEEK_SET);
    const size_t read = bytes.empty() ? 0 : fread(bytes.data(), 1, bytes.size(), f);
    fclose(f);
    if (read != bytes.size() || bytes.empty()) {
        error = "cannot read " + file;
        return false;
    }
    return decodeHeightmap(bytes.data(), bytes.size(), out, error);
}

void terrainHeights(const Heightmap& map, f32 height, std::vector<f32>& out) {
    out.resize(map.samples.size());
    const f32 scale = height / kMaxSample;
    const bool holes = map.hasHoles();
    for (size_t i = 0; i < out.size(); ++i) out[i] = holes && map.holes[i] ? kNoHeight : static_cast<f32>(map.samples[i]) * scale;
}

namespace {

// The surface with the holes closed; solid: whether the triangle there exists
bool surfaceAt(const Heightmap& map, Vec3 center, Vec3 size, f32 x, f32 z, f32* y, bool* solid) {
    if (!map.valid()) return false;
    const Grid g = gridOf(map, center, size);
    const f32 fx = (x - g.origin.x) / g.dx, fz = (z - g.origin.z) / g.dz;
    const f32 cells = static_cast<f32>(map.size - 1);
    if (!(fx >= 0.0f && fz >= 0.0f && fx <= cells && fz <= cells)) return false;
    const u32 i = std::min(static_cast<u32>(fx), map.size - 2), j = std::min(static_cast<u32>(fz), map.size - 2);
    const f32 u = fx - static_cast<f32>(i), v = fz - static_cast<f32>(j);
    const f32 a = sampleMeters(map, i, j, g.height), b = sampleMeters(map, i + 1, j, g.height);
    const f32 c = sampleMeters(map, i + 1, j + 1, g.height), d = sampleMeters(map, i, j + 1, g.height);
    // Same diagonal as Jolt's height field: (i, j) - (i + 1, j + 1)
    const f32 h = v >= u ? a + (c - d) * u + (d - a) * v : a + (b - a) * u + (c - b) * v;
    *y = g.origin.y + h;
    *solid = !(map.hole(i, j) || map.hole(i + 1, j + 1) || (v >= u ? map.hole(i, j + 1) : map.hole(i + 1, j)));
    return true;
}

} // namespace

bool terrainHeightAt(const Heightmap& map, Vec3 center, Vec3 size, f32 x, f32 z, f32* y) {
    f32 h = 0.0f;
    bool solid = false;
    if (!surfaceAt(map, center, size, x, z, &h, &solid) || !solid) return false;
    *y = h;
    return true;
}

f32 raycastTerrain(const Heightmap& map, Vec3 center, Vec3 size, Vec3 origin, Vec3 dir, f32 maxDistance) {
    if (!map.valid()) return -1.0f;
    const Vec3 lo = center - size * 0.5f, hi = center + size * 0.5f;
    f32 t0 = 0.0f, t1 = maxDistance; // clip to the box
    const f32 o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z}, l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
    for (int k = 0; k < 3; ++k) {
        if (std::fabs(d[k]) < 1e-8f) {
            if (o[k] < l[k] || o[k] > h[k]) return -1.0f;
            continue;
        }
        f32 a = (l[k] - o[k]) / d[k], b = (h[k] - o[k]) / d[k];
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        if (t0 > t1) return -1.0f;
    }
    const Grid g = gridOf(map, center, size);
    const f32 step = std::max(0.05f, std::min(g.dx, g.dz) * 0.5f);
    bool solid = false;
    auto above = [&](f32 t, bool* inside) {
        const Vec3 p = origin + dir * t;
        f32 y = 0.0f;
        *inside = surfaceAt(map, center, size, p.x, p.z, &y, &solid);
        return p.y - y;
    };
    bool inside = false;
    f32 prevT = t0, prev = above(t0, &inside);
    if (inside && solid && prev <= 0.0f) return t0;
    for (f32 t = t0 + step;; t += step) {
        const f32 tc = std::min(t, t1);
        const f32 cur = above(tc, &inside);
        // With holes the ray can be under the ground without having hit it: only a crossing from above counts
        if (inside && cur <= 0.0f && (!map.hasHoles() || prev > 0.0f)) { // bisect between prevT and tc
            f32 a = prevT, b = tc;
            for (int k = 0; k < 16; ++k) {
                const f32 m = (a + b) * 0.5f;
                bool in = false;
                (above(m, &in) > 0.0f ? a : b) = m;
            }
            bool in = false;
            above(b, &in);
            if (solid) return b;
        }
        prevT = tc;
        prev = cur;
        if (tc >= t1) return -1.0f;
    }
}

u32 terrainChunks(const Heightmap& map) {
    return map.valid() ? (map.size - 1 + kTerrainChunkCells - 1) / kTerrainChunkCells : 0;
}

u32 terrainLod(f32 distance, f32 chunkWidth) {
    const f32 widths = distance / std::max(chunkWidth, 0.001f);
    return widths < 2.5f ? 0u : widths < 5.0f ? 1u : 2u;
}

bool decodeSplatmap(const u8* png, size_t bytes, Splatmap& out, std::string& error) {
    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = stbi_load_from_memory(png, static_cast<int>(bytes), &w, &h, &channels, 4);
    if (!pixels) {
        error = std::string("not a readable PNG (") + stbi_failure_reason() + ")";
        return false;
    }
    if (w != h || w < 2) {
        stbi_image_free(pixels);
        error = "splat map must be square (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    out.size = static_cast<u32>(w);
    out.texels.resize(static_cast<size_t>(w) * h);
    for (int z = 0; z < h; ++z) // image top row = +z edge
        std::memcpy(&out.texels[static_cast<size_t>(z) * w], pixels + static_cast<size_t>(h - 1 - z) * w * 4, static_cast<size_t>(w) * 4);
    stbi_image_free(pixels);
    return true;
}

bool loadSplatmap(const std::string& file, Splatmap& out, std::string& error) {
    FILE* f = openFile(file, "rb");
    if (!f) return error = "cannot open " + file, false;
    std::vector<u8> bytes;
    fseek(f, 0, SEEK_END);
    bytes.resize(static_cast<size_t>(std::max(0L, ftell(f))));
    fseek(f, 0, SEEK_SET);
    const size_t got = bytes.empty() ? 0 : fread(bytes.data(), 1, bytes.size(), f);
    fclose(f);
    if (got != bytes.size()) return error = "cannot read " + file, false;
    return decodeSplatmap(bytes.data(), bytes.size(), out, error);
}

u32 sampleSplatmap(const Splatmap& map, f32 u, f32 v) {
    if (!map.valid()) return 0x000000FFu;
    const f32 last = static_cast<f32>(map.size - 1);
    const f32 fx = std::clamp(u, 0.0f, 1.0f) * last, fz = std::clamp(v, 0.0f, 1.0f) * last;
    const u32 x0 = static_cast<u32>(fx), z0 = static_cast<u32>(fz);
    const u32 x1 = std::min(x0 + 1, map.size - 1), z1 = std::min(z0 + 1, map.size - 1);
    const f32 tx = fx - static_cast<f32>(x0), tz = fz - static_cast<f32>(z0);
    auto at = [&](u32 x, u32 z, int c) { return static_cast<f32>((map.texels[static_cast<size_t>(z) * map.size + x] >> (c * 8)) & 0xFFu); };
    u32 out = 0;
    for (int c = 0; c < 4; ++c) {
        const f32 a = at(x0, z0, c) + (at(x1, z0, c) - at(x0, z0, c)) * tx;
        const f32 b = at(x0, z1, c) + (at(x1, z1, c) - at(x0, z1, c)) * tx;
        out |= static_cast<u32>(std::lround(std::clamp(a + (b - a) * tz, 0.0f, 255.0f))) << (c * 8);
    }
    return out;
}

void buildTerrainChunk(const Heightmap& map, Vec3 size, u32 cx, u32 cz, u32 lod, MeshData& out, const Splatmap* splat, u16 material) {
    out.vertices.clear();
    out.indices.clear();
    out.skin.clear();
    if (!map.valid()) return;
    const u32 cells = map.size - 1;
    u32 step = 1u << std::min(lod, kTerrainLods - 1);
    bool holes = false; // in this chunk
    if (map.hasHoles())
        for (u32 z = cz * kTerrainChunkCells; z <= std::min((cz + 1) * kTerrainChunkCells, cells) && !holes; ++z)
            for (u32 x = cx * kTerrainChunkCells; x <= std::min((cx + 1) * kTerrainChunkCells, cells); ++x) holes = holes || map.hole(x, z);
    if (holes) step = 1;
    auto axis = [&](u32 c, std::vector<u32>& list) {
        const u32 a = c * kTerrainChunkCells, b = std::min(a + kTerrainChunkCells, cells);
        list.clear();
        for (u32 i = a; i < b; i += step) list.push_back(i);
        list.push_back(b);
    };
    thread_local std::vector<u32> xs, zs;
    axis(cx, xs);
    axis(cz, zs);
    const Grid g = gridOf(map, {}, size);
    const f32 uvScale = 1.0f / static_cast<f32>(cells);
    auto h = [&](u32 x, u32 z) { return sampleMeters(map, x, z, g.height); };
    auto vertex = [&](u32 x, u32 z, f32 drop) {
        const u32 xl = x > 0 ? x - 1 : x, xr = std::min(x + 1, cells), zd = z > 0 ? z - 1 : z, zu = std::min(z + 1, cells);
        const Vec3 n = normalize(Vec3{-(h(xr, z) - h(xl, z)) / (static_cast<f32>(xr - xl) * g.dx), 1.0f,
                                  -(h(x, zu) - h(x, zd)) / (static_cast<f32>(zu - zd) * g.dz)});
        Vertex v;
        v.position = {g.origin.x + static_cast<f32>(x) * g.dx, g.origin.y + h(x, z) - drop, g.origin.z + static_cast<f32>(z) * g.dz};
        v.normal = n;
        v.uv = packHalf2(static_cast<f32>(x) * uvScale, static_cast<f32>(z) * uvScale);
        if (splat && splat->valid()) {
            v.color = sampleSplatmap(*splat, static_cast<f32>(x) * uvScale, static_cast<f32>(z) * uvScale);
            v.material = material;
        }
        out.vertices.push_back(v);
    };
    const u32 w = static_cast<u32>(xs.size());
    for (u32 z : zs)
        for (u32 x : xs) vertex(x, z, 0.0f);
    // The two triangles of cell (i, j): the one along its -x/+z sides (a, d, c) and along its +x/-z sides (a, c, b)
    auto left = [&](u32 i, u32 j) { return !holes || !(map.hole(xs[i], zs[j]) || map.hole(xs[i], zs[j + 1]) || map.hole(xs[i + 1], zs[j + 1])); };
    auto right = [&](u32 i, u32 j) { return !holes || !(map.hole(xs[i], zs[j]) || map.hole(xs[i + 1], zs[j + 1]) || map.hole(xs[i + 1], zs[j])); };
    for (u32 j = 0; j + 1 < zs.size(); ++j)
        for (u32 i = 0; i + 1 < w; ++i) {
            const u32 a = j * w + i, b = a + 1, d = a + w, c = d + 1;
            // front face clockwise from above (makeBox)
            if (left(i, j)) out.indices.insert(out.indices.end(), {a, d, c});
            if (right(i, j)) out.indices.insert(out.indices.end(), {a, c, b});
        }
    // Skirts: each edge copied downward, both windings (seen from either side)
    const f32 drop = g.height * 0.02f + std::max(g.dx, g.dz) * static_cast<f32>(step);
    auto skirt = [&](auto index, u32 count, auto present) {
        const u32 base = static_cast<u32>(out.vertices.size());
        for (u32 k = 0; k < count; ++k) {
            Vertex v = out.vertices[index(k)];
            v.position.y -= drop;
            out.vertices.push_back(v);
        }
        for (u32 k = 0; k + 1 < count; ++k) {
            if (!present(k)) continue;
            const u32 a = index(k), b = index(k + 1), a2 = base + k, b2 = base + k + 1;
            out.indices.insert(out.indices.end(), {a, b, b2, a, b2, a2, a, b2, b, a, a2, b2});
        }
    };
    const u32 rows = static_cast<u32>(zs.size());
    skirt([&](u32 k) { return k; }, w, [&](u32 k) { return right(k, 0); });
    skirt([&](u32 k) { return (rows - 1) * w + k; }, w, [&](u32 k) { return left(k, rows - 2); });
    skirt([&](u32 k) { return k * w; }, rows, [&](u32 k) { return left(0, k); });
    skirt([&](u32 k) { return k * w + w - 1; }, rows, [&](u32 k) { return right(w - 2, k); });
    if (out.indices.empty()) out.indices = {0, 0, 0}; // all hole: the renderer takes no empty mesh
}

} // namespace mealkit::asset
