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
// Toon look: added light (off while the color is black or there is no picture) and the face shadow map
//   matcapTexture textures/hair_matcap.png
//   matcapColor 1 1 1               (linear)
//   parametricRimColor 0.3 0.3 0.4  (linear)
//   parametricRimFresnelPower 5
//   parametricRimLift 0
//   rimMultiplyTexture textures/rim_mask.png
//   rimLightingMix 1
//   hairHighlightColor 0.5 0.5 0.6  (linear)
//   hairHighlightPosition 0.35
//   hairHighlightWidth 0.1
//   hairHighlightSoftness 0.3
//   hairHighlightTexture textures/hair_ring.png
//   hairHighlightShiftTexture textures/hair_strands.png
//   hairHighlightShiftTextureScale 0.2
//   faceShadowTexture textures/face_shadow.png
//   faceShadowCenter 0.5            where the middle of the face is across that picture
// A line that is left out keeps the base material's value. An object's `material` field takes the file's path ("materials/red.material").
// A "material" line in a model's .import file (asset/CollisionImport.h) gives it to one material of that model instead of all.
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
    std::optional<Color> baseColor, emissive, shadeColor, outlineColor, matcapColor, parametricRimColor, hairHighlightColor; // all but baseColor use the first three
    std::optional<f32> metallic, roughness, shadingShift, shadingToony, shadingShiftTextureScale, giEqualization, receiveShadow, outlineWidth, outlineLightingMix;
    std::optional<f32> parametricRimFresnelPower, parametricRimLift, rimLightingMix, hairHighlightPosition, hairHighlightWidth, hairHighlightSoftness, hairHighlightShiftTextureScale, faceShadowCenter;
    std::optional<bool> toon, outlineSmoothNormals;
    enum class Outline : u8 { None, World, Screen };
    std::optional<Outline> outlineWidthMode;
    std::optional<std::string> shadeMultiplyTexture, shadingShiftTexture, shadingRampTexture, outlineWidthMultiplyTexture; // "" = none
    std::optional<std::string> matcapTexture, rimMultiplyTexture, hairHighlightTexture, hairHighlightShiftTexture, faceShadowTexture;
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
    {"matcapTexture", &MaterialInstance::matcapTexture, TextureUsage::Color, &MaterialData::matcapTexture},
    {"rimMultiplyTexture", &MaterialInstance::rimMultiplyTexture, TextureUsage::Color, &MaterialData::rimMultiplyTexture},
    {"hairHighlightTexture", &MaterialInstance::hairHighlightTexture, TextureUsage::Color, &MaterialData::hairHighlightTexture},
    {"hairHighlightShiftTexture", &MaterialInstance::hairHighlightShiftTexture, TextureUsage::Linear, &MaterialData::hairHighlightShiftTexture},
    {"faceShadowTexture", &MaterialInstance::faceShadowTexture, TextureUsage::Linear, &MaterialData::faceShadowTexture},
};

} // namespace mealkit::asset
