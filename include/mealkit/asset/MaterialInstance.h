// Material instances: a text asset that names one material of a model file and overrides some of its factors.
//   @format material 1
//   base models/props/paint.glb#red
//   baseColor 1 0.2 0.2 1     (linear, as glTF's baseColorFactor)
//   metallic 0.5
//   roughness 0.3
//   emissive 0 0 0            (linear)
// Toon look and outline (MaterialData has what the values mean; names as in VRM's MToon, without "Factor"). MkRender writes them:
//   toon 1                                            0 or 1: kMaterialToon
//   shadeColor 0.6 0.3 0.4                            (linear)
//   shadeMultiplyTexture textures/face_shade.png      a picture under assets, or none
//   shadingShift -0.1
//   shadingToony 0.9
//   shadingShiftTexture textures/face_shift.png
//   shadingShiftTextureScale 1
//   shadingRampTexture textures/skin_ramp.png
//   giEqualization 0.9
//   receiveShadow 1
//   outlineWidthMode screenCoordinates                none, worldCoordinates or screenCoordinates: also turns the outline on and off
//   outlineWidth 0.002                                meters, or a share of the picture's height
//   outlineColor 0.1 0 0.2                            (linear)
//   outlineWidthMultiplyTexture textures/face_outline.png
//   outlineLightingMix 0
//   outlineSmoothNormals 1                            0 or 1
// A line that is left out keeps the base material's value. An object's `material` field takes the file's path ("materials/red.material").
// Drawing only: not in the content hash (ModelCache::withMaterial)
#pragma once

#include "mealkit/asset/MeshData.h"

#include <optional>
#include <string>
#include <string_view>

namespace mealkit::asset {

inline constexpr std::string_view kMaterialInstanceSuffix = ".material";

struct MaterialInstance {
    std::string base; // "<model file>.glb#<material name>"
    struct Color {
        f32 value[4];
    };
    std::optional<Color> baseColor, emissive, shadeColor, outlineColor; // all but baseColor use the first three
    std::optional<f32> metallic, roughness, shadingShift, shadingToony, shadingShiftTextureScale, giEqualization, receiveShadow, outlineWidth, outlineLightingMix;
    std::optional<bool> toon, outlineSmoothNormals;
    enum class Outline : u8 { None, World, Screen };
    std::optional<Outline> outlineWidthMode;
    std::optional<std::string> shadeMultiplyTexture, shadingShiftTexture, shadingRampTexture, outlineWidthMultiplyTexture; // "" = none
};

// false and a reason (English) when the text isn't a material instance of this version
bool parseMaterialInstance(std::string_view text, MaterialInstance& out, std::string& error);
// The base material's values with the instance's own over them, but its pictures: see kMaterialPictures
void applyMaterialInstance(const MaterialInstance& instance, MaterialData& material);

// The picture lines: each one's value, what it is used for and its field of MaterialData
struct MaterialPicture {
    const char* key;
    std::optional<std::string> MaterialInstance::*path;
    TextureUsage usage;
    u32 MaterialData::*texture;
};
inline constexpr MaterialPicture kMaterialPictures[] = {
    {"shadeMultiplyTexture", &MaterialInstance::shadeMultiplyTexture, TextureUsage::Color, &MaterialData::shadeMultiplyTexture},
    {"shadingShiftTexture", &MaterialInstance::shadingShiftTexture, TextureUsage::Linear, &MaterialData::shadingShiftTexture},
    {"shadingRampTexture", &MaterialInstance::shadingRampTexture, TextureUsage::Color, &MaterialData::shadingRampTexture},
    {"outlineWidthMultiplyTexture", &MaterialInstance::outlineWidthMultiplyTexture, TextureUsage::Linear, &MaterialData::outlineWidthMultiplyTexture},
};

} // namespace mealkit::asset
