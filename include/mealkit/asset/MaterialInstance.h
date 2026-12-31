// Material instances: a text asset that names one material of a model file and overrides some of its factors.
//   @format material 1
//   base models/props/paint.glb#red
//   baseColor 1 0.2 0.2 1     (linear, as glTF's baseColorFactor)
//   metallic 0.5
//   roughness 0.3
//   emissive 0 0 0            (linear)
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
    std::optional<Color> baseColor, emissive; // emissive uses the first three
    std::optional<f32> metallic, roughness;
};

// false and a reason (English) when the text isn't a material instance of this version
bool parseMaterialInstance(std::string_view text, MaterialInstance& out, std::string& error);
// The base material's values with the instance's own over them
void applyMaterialInstance(const MaterialInstance& instance, MaterialData& material);

} // namespace mealkit::asset
