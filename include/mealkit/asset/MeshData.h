#pragma once

#include "mealkit/core/Math.h"

#include <string>
#include <vector>

// CPU mesh, material and texture data: what model import, cooking and terrain produce and the renderer uploads.
// The renderer (render/Mesh.h, render/Renderer.h) uses these same types; asset never includes render or rhi
// (docs/ENGINE_MODULES.md "Modules"). Layouts here are part of the cooked model format (asset/Cooked.h kLayout).
namespace mealkit::asset {

// 36 bytes (docs/DECISIONS.md 2026-10-21 "Vertex format"): texture coordinates are two halfs, material is an index into the renderer's material table
struct Vertex {
    Vec3 position;
    Vec3 normal;
    u32 color = 0xFFFFFFFF; // RGBA8 sRGB. Multiplied with the instance color and material base color (glTF COLOR_0)
    u32 uv = 0;             // TEXCOORD_0 (half u | half v << 16, packHalf2)
    u16 material = 0;       // Renderer::createMaterial index (0 = default white)
    u16 reserved = 0;
};
static_assert(sizeof(Vertex) == 36);

// two floats → two halfs (rounded, out of range becomes infinity)
u32 packHalf2(f32 u, f32 v);

// Four joints of a skinned vertex (skeletal animation): indices u8 ×4, weights unorm8 ×4 (sum 255). On the GPU appended after Vertex for 44 bytes
struct SkinWeights {
    u32 joints = 0;
    u32 weights = 0xFFu; // first joint 1
};
static_assert(sizeof(SkinWeights) == 8);
inline constexpr u32 kSkinnedVertexStride = sizeof(Vertex) + sizeof(SkinWeights);

// One slot of the skin palette (48 bytes read by the HLSL vertex shader: three rows, p' = (dot(r0, p1), dot(r1, p1), dot(r2, p1))). Filled by asset::skinPalette
struct BoneMatrix {
    f32 rows[3][4];
};
static_assert(sizeof(BoneMatrix) == 48);

// What moves one vertex in the bind pose, before the skin: blend shapes and cloth (asset/Deform.h). The renderer reads it per vertex
struct VertexOffset {
    Vec3 position;
    Vec3 normal; // added to the vertex's normal, then normalized
};
static_assert(sizeof(VertexOffset) == 24);

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<u32> indices; // with fewer than 65536 vertices, uploaded to the GPU as 16-bit
    std::vector<SkinWeights> skin; // empty for static meshes, one per vertex if present (skinned mesh)
};

// Box centered at the origin with side 1. Each face has its own vertices so normals come out faceted.
MeshData makeBox();

// Renderer mesh handle (Renderer::createMesh)
using MeshId = u32;
inline constexpr MeshId kNoMesh = 0xFFFFFFFFu; // not drawn (ModelCache::pickLod below the cull size)

// Materials (supported range of glTF PBR metallic-roughness, docs/CODING_MODEL.md "Models, materials, textures"). The renderer keeps them in a table
// and writes it to the upload ring every frame (shaders/Forward.hlsl Material, 64 bytes). Textures are bindless indices (kNoTexture = none)
inline constexpr u32 kNoTexture = 0xFFFFFFFFu;

// Material features (glTF extras "mealkit_<key>", materialFeatures in asset::modelSchemaJson). Not shader variants but
// chosen inside the shader by material table bits: even if materials with different features mix in one mesh, it's still one draw call
inline constexpr u32 kMaterialOutline = 1u;  // outline: inverted hull pass (if any material in a mesh has it, that mesh is drawn once more)
inline constexpr u32 kMaterialWind = 2u;     // wind sway: strength is painted in vertex color alpha (1 for models without alpha)
inline constexpr u32 kMaterialRim = 4u;      // rim light: edges get brighter
inline constexpr u32 kMaterialDissolve = 8u; // dissolve: disappears by the instance's dissolve progress (instanceDissolve)
inline constexpr u32 kMaterialDoubleSided = 32u; // set by glTF doubleSided: back faces are drawn with a flipped normal
inline constexpr u32 kMaterialBlend = 16u;   // translucent magic: set by glTF alphaMode BLEND; drawn last, back to front, emissive glows, no shadow (static meshes)
// Layered terrain (terrain objects only, asset/Terrain.h): the four texture slots are four layers (RGB albedo, A height) blended by the
// vertex color weights (splat map), slope and height rules and the layers' heights, with world-space UVs
inline constexpr u32 kMaterialTerrain = 64u;
// No collision: physics mesh collision (Model::collisionTriangles) leaves this material's triangles out: thatch eaves, leaves, ropes,
// cloth. Extras key "mealkit_noCollide" (any number but 0). Nothing to do with drawing
inline constexpr u32 kMaterialNoCollide = 128u;
// Animated emissive: the emissive color pulses over view time (extras "mealkit_glow" = depth, "mealkit_glowSpeed", "mealkit_glowFlicker"); view only
inline constexpr u32 kMaterialGlow = 256u;
// Subsurface wrap: the sun light wraps past the terminator and the wrapped part takes subsurfaceTint (extras "mealkit_subsurface" = wrap, "mealkit_subsurfaceTint"); view only
inline constexpr u32 kMaterialSubsurface = 512u;
// Water surface (a horizontal sheet): vertex waves, two scrolling detail normals, Fresnel sky/probe reflection, sun glint, depth color and shoreline foam; implies kMaterialBlend.
// Extras "mealkit_water" = wave height (m, turns the feature on), "mealkit_waterWaveLength", "mealkit_waterWaveSpeed", "mealkit_waterFoamWidth", "mealkit_waterDeepColor",
// "mealkit_waterDepth", "mealkit_waterNormalTiling", "mealkit_waterFlow", "mealkit_waterReflection", "mealkit_waterFoam"; the base color is the shallow color and opacity; view only
inline constexpr u32 kMaterialWater = 1024u;
// Cloth (asset/Cloth.h): capes, flags, banners. The vertices swing on the CPU, view only. Extras "mealkit_cloth" = how far (m) a vertex painted with
// alpha 1 may leave its animated place (alpha 0 = pinned), "mealkit_clothStiffness", "mealkit_clothDamping", "mealkit_clothWind"
inline constexpr u32 kMaterialCloth = 2048u;
// Unlit (glTF KHR_materials_unlit): the base color as it is, whatever light there is
inline constexpr u32 kMaterialUnlit = 4096u;
// Toon look of its own, VRM's MToon shading, under the Pbr and Toon lighting models alike (the fields below): no highlight and no reflections but its own (matcap, rim, hair highlight); kMaterialRim, emissive
// and glow work as elsewhere. Extras "mealkit_toon" = shadingToony, "mealkit_shadeColor", "mealkit_shadingShift", "mealkit_receiveShadow", "mealkit_giEqualization"
inline constexpr u32 kMaterialToon = 32768u;
// MaterialData::outlineWidthMode
inline constexpr u32 kOutlineWorld = 0u;  // outlineWidth in meters
inline constexpr u32 kOutlineScreen = 1u; // outlineWidth as a share of the picture's height, the same at every distance

struct MaterialData {
    f32 baseColor[4] = {1, 1, 1, 1}; // linear
    f32 emissive[3] = {0, 0, 0};
    f32 metallic = 0.0f;
    f32 roughness = 1.0f;
    f32 normalScale = 1.0f;
    f32 alphaCutoff = 0.0f; // > 0 means alpha mask (alpha below this isn't drawn)
    u32 baseColorTexture = kNoTexture;
    u32 normalTexture = kNoTexture;
    u32 metallicRoughnessTexture = kNoTexture; // G = roughness, B = metal (glTF)
    u32 emissiveTexture = kNoTexture;
    // Style preset material features (kMaterial* bits and values). Colors are linear
    u32 features = 0;
    f32 outlineWidth = 0.02f; // meters (world units, independent of instance scale), or a share of the picture's height (outlineWidthMode)
    f32 outlineColor[3] = {0, 0, 0};
    u32 outlineWidthMode = kOutlineWorld;
    u32 outlineWidthMultiplyTexture = kNoTexture; // G multiplies the width (linear): 0 = no outline there
    f32 outlineLightingMix = 0.0f;                // kMaterialToon only: 0 = the color as is, 1 = multiplied with the surface's lit color
    u32 outlineSmoothNormals = 0;                 // 1: the outline follows normals averaged over the vertices at one point, so hard edges and seams don't tear it open.
                                                  // The renderer makes them with the mesh: a mesh made while this was 0 keeps its own normals
    f32 windStrength = 0.1f;  // meters (sway amplitude at vertex alpha 1 and FrameParams::windStrength 1)
    f32 rimStrength = 0.5f;
    f32 rimColor[3] = {1, 1, 1};
    f32 dissolveEdge = 0.05f; // glowing width of the disappearing edge (in progress units 0..1)
    f32 dissolveColor[3] = {4.0f, 1.6f, 0.4f}; // edge emission (linear, brighter above 1)
    f32 glowDepth = 0.5f;   // kMaterialGlow: how far the emissive dips (0 = steady, 1 = off at the lowest point)
    f32 glowSpeed = 1.0f;   // pulses per second of the view time
    f32 glowFlicker = 0.0f; // 0 = smooth sine pulse, 1 = random flicker
    f32 subsurfaceWrap = 0.5f;                    // kMaterialSubsurface: how far past the terminator the light wraps (0..1)
    f32 subsurfaceTint[3] = {1.0f, 0.35f, 0.25f}; // linear color of the wrapped light
    // kMaterialToon only. Names and values as in VRMC_materials_mtoon 1.0 (without "Factor"), but for receiveShadow and the ramp. The lit color is baseColor
    f32 shadeColor[3] = {0, 0, 0};           // linear color of the side away from the light and of shadows
    u32 shadeMultiplyTexture = kNoTexture;   // sRGB, multiplied with shadeColor
    f32 shadingShift = 0.0f;                 // -1..1: moves the edge of the shade; above 0 more of the surface is lit
    f32 shadingToony = 0.9f;                 // 0..1: 1 = a hard edge, 0 = a gradual one
    u32 shadingShiftTexture = kNoTexture;    // R (linear), times the scale, is added to shadingShift
    f32 shadingShiftTextureScale = 1.0f;
    f32 giEqualization = 0.9f;               // 0..1: how far the ambient light is the same from every side
    f32 receiveShadow = 1.0f;                // 0..1: how much shadow maps darken it
    u32 shadingRampTexture = kNoTexture;     // sRGB, first row: left (shade) to right (lit), the share of the lit color per channel
    // Added light of kMaterialToon, off while it is black or has no picture. Matcap and rim are MToon's too ("rim" above is the one without kMaterialToon's rules)
    u32 matcapTexture = kNoTexture;              // sRGB, a picture of a ball: the middle faces the camera, the top is up
    f32 matcapColor[3] = {1, 1, 1};              // linear, multiplied with the matcap
    f32 parametricRimColor[3] = {0, 0, 0};       // linear color of the light on the edges
    f32 parametricRimFresnelPower = 5.0f;        // higher: a narrower rim
    f32 parametricRimLift = 0.0f;                // added before the power: above 0 it reaches further in
    u32 rimMultiplyTexture = kNoTexture;         // sRGB, multiplied with matcap and rim: black = none there
    f32 rimLightingMix = 1.0f;                   // 0..1: 0 = matcap and rim shine by themselves, 1 = they are as bright as the light that falls here
    // The band of light around the hair ("angel ring"), around the up axis of the head (the model's up, turned with the joints)
    f32 hairHighlightColor[3] = {0, 0, 0};       // linear
    f32 hairHighlightPosition = 0.35f;           // -1..1: its height, 0 = where the hair stands upright, 1 = the top. It follows the camera halfway up and down
    f32 hairHighlightWidth = 0.1f;               // in the same measure
    f32 hairHighlightSoftness = 0.3f;            // 0..1: 0 = hard edges
    u32 hairHighlightTexture = kNoTexture;       // sRGB, multiplied with the color: black = none there
    u32 hairHighlightShiftTexture = kNoTexture;  // R (linear), times the scale, moves the band up strand by strand
    f32 hairHighlightShiftTextureScale = 0.2f;
    // Face shadow map: R (linear) says for each spot how far the sun may turn away from the face's front until the spot goes dark: 0 = always dark, 0.5 = a quarter
    // turn, 1 = always lit. Painted for a sun on the right of the picture, mirrored around faceShadowCenter for one on the left. It replaces the normals for the sun;
    // shadingShift, shadingToony, the ramp and received shadows still count. The model looks along +z at rest, and the face turns with its joints
    u32 faceShadowTexture = kNoTexture;
    f32 faceShadowCenter = 0.5f; // where the middle of the face is across that picture (0..1): what it is mirrored around
    // Read only with physically based shading (project setting physicalShading; not terrain or water)
    u32 occlusionTexture = kNoTexture; // R = ambient occlusion (glTF occlusionTexture, often the metallicRoughness one)
    f32 occlusionStrength = 1.0f;
    f32 clearcoat = 0.0f;              // 0..1: a clear lacquer layer on top (car paint, glazed ceramics)
    f32 clearcoatRoughness = 0.1f;
    // kMaterialWater only (baseColor = shallow color and opacity, roughness, normalScale = detail normal strength, normalTexture = detail normals)
    f32 waterDeepColor[3] = {0.01f, 0.05f, 0.07f}; // linear color the water takes with depth
    f32 waterDepth = 2.0f;                         // meters of water for the deep color to reach about 63%
    f32 waterWave[4] = {0.12f, 9.0f, 1.0f, 0.6f};  // wave height (m), longest wavelength (m), wave speed (1 = deep water), shoreline foam width (m, 0 = none)
    f32 waterSurface[4] = {6.0f, 0.02f, 1.0f, 0.8f}; // detail normal tiling (m per repeat), detail scroll (repeats per second), reflection strength, foam strength (0..1)
    // kMaterialTerrain only, per layer 0..3 (the textures are the baseColor, normal, metallicRoughness and emissive slots)
    f32 terrainTiling[4] = {4.0f, 4.0f, 4.0f, 4.0f};      // meters per texture repeat
    f32 terrainRoughness[4] = {0.9f, 0.9f, 0.35f, 0.85f};
    f32 terrainRules[4] = {0.35f, -1000.0f, 0.6f, 0.06f}; // rock slope start (1 - normal y) → layer 3, wet height (world y) → layer 2,
                                                          // wet band (m), bump height (m)
    // Layers 4..7, only with terrainSplat2 (without it the terrain has four layers): terrainSplat2 = their weights over the box
    // (square RGBA8 linear, one mip, row 0 = the -z edge; terrainSplat2Size texels per side), read per pixel at the mesh's uv
    u32 terrainSplat2 = kNoTexture;
    u32 terrainSplat2Size = 0;
    u32 terrainTextures2[4] = {kNoTexture, kNoTexture, kNoTexture, kNoTexture}; // base color (A height)
    f32 terrainTiling2[4] = {4.0f, 4.0f, 4.0f, 4.0f};
    f32 terrainRoughness2[4] = {0.9f, 0.9f, 0.9f, 0.9f};
    // kMaterialCloth only (the renderer doesn't read them)
    f32 clothReach = 1.0f;     // m at vertex alpha 1
    f32 clothStiffness = 0.2f; // against bending, 0 (silk) .. 1 (leather)
    f32 clothDamping = 1.0f;   // how fast swinging dies out (per second)
    f32 clothWind = 1.0f;      // how much wind and the air of its own movement push it
};

// What the importer knows about a material besides what is drawn (cooked with the model, shown on the [Materials] page of [Look Dev])
// A value a material gives to its surface shader's parameter (extras "mealkit_param_<name>": a number, up to 4 numbers, or for
// a texture parameter its path under assets)
struct SurfaceValue {
    std::string name;
    u32 count = 0;
    f32 value[4] = {};
    std::string path; // texture parameters (count 0)
};

// A path under assets that stays there: no drive, no leading slash, no ".."
inline bool isAssetRelativePath(const std::string& p) {
    return !p.empty() && p[0] != '/' && p[0] != '\\' && p.find(':') == std::string::npos && p.find("..") == std::string::npos;
}

// The values of a VRM avatar's MToon material, as VRMC_materials_mtoon 1.0 means them (0.x ones are converted). Colors are linear. Kept as the file has
// them; what the renderer draws of them is in MaterialData (kMaterialToon, kMaterialOutline)
enum class MtoonOutline : u32 { None, World, Screen }; // outlineWidth: meters, or a part of the screen's height
struct MtoonData {
    u32 used = 0; // 1: the material is MToon
    f32 shadeColor[3] = {0, 0, 0};
    u32 shadeTexture = kNoTexture; // multiplies shadeColor; often the base color's. Like the texture fields of the material beside it
    // Lit from -1 + shadingToony to 1 - shadingToony of dot(normal, light) + shadingShift
    f32 shadingShift = 0.0f, shadingToony = 0.9f;
    f32 giEqualization = 0.9f; // 1: light from around is the same on all sides
    f32 receiveShadow = 1.0f;  // 0.x only
    f32 rimColor[3] = {0, 0, 0};
    f32 rimPower = 5.0f, rimLift = 0.0f, rimLightingMix = 1.0f;
    f32 matcapColor[3] = {1, 1, 1};
    MtoonOutline outline = MtoonOutline::None;
    f32 outlineWidth = 0.0f;
    f32 outlineColor[3] = {0, 0, 0};
    f32 outlineLightingMix = 1.0f;
    u32 transparentWithZWrite = 0;
    i32 renderQueueOffset = 0; // among see-through materials: higher is drawn later
    f32 uvScroll[2] = {0, 0}, uvRotation = 0.0f; // per second: texture sizes, radians
};

struct MaterialNotes {
    std::string name;                 // glTF material name ("" = none)
    std::vector<std::string> meshes;  // glTF mesh names using it, in file order, each once
    std::vector<std::string> ignored; // what loading ignored, in English ("clearcoat is not supported (ignored)")
    std::string surface;              // extras "mealkit_surface": assets/shaders/<name>.surface.hlsl ("" = none)
    std::vector<SurfaceValue> surfaceValues;
    MtoonData mtoon;
};

// Model textures (render/TextureCache.h compresses them): what a glTF slot is used for
// A phone's pack has ASTC 4x4 for all three, of the same size
enum class TextureUsage : u8 {
    Color,  // baseColor·emissive: sRGB BC7
    Linear, // metallicRoughness: BC7 (linear)
    Normal, // normal map: BC5 (x, y. The shader reconstructs z)
};

// Block-compressed texture formats. Same values as rhi::Format (render checks it), so cooked models store them unchanged
enum class TextureFormat : u8 { Rgba8Unorm = 1, Bc7Unorm = 3, Bc7Srgb = 4, Bc5Unorm = 5, Astc4x4Unorm = 9, Astc4x4Srgb = 10 }; // Rgba8Unorm: terrain layer weights only

struct CompressedTexture {
    u32 width = 0, height = 0, mipLevels = 0;
    TextureFormat format = TextureFormat::Bc7Unorm;
    std::vector<u8> data; // from mip 0, 16 bytes per 4x4 block each (Rgba8Unorm: 4 bytes per texel) (rhi::textureMipBytes, rhi::TextureInit)
};

} // namespace mealkit::asset
