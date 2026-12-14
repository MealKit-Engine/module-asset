#pragma once

#include "mealkit/core/Types.h"

#include <string>

// Model kinds (docs/CODING_MODEL.md "Model kinds"). Model kind is decided by folder:
//   assets/models/characters/... = character, models/environment/... = environment, anything else = prop
// Per-kind draw settings are in mealkit.project (cull<Kind>Size), defaults in the table below. Unrelated to the simulation.
// (Per-kind triangle/texture/bone/material limits and their load warnings were removed 2026-12-14: graphics settings decide the real cost.)
namespace mealkit::asset {

enum class ModelKind : u8 { Character, Prop, Environment, Count };
inline constexpr u32 kModelKindCount = static_cast<u32>(ModelKind::Count);

struct ModelKindSettings {
    // Instances smaller on screen than this (bounding radius / distance, the LOD measure) aren't drawn. 0 = always drawn
    f32 cullSize = 0.0f;
};

inline constexpr ModelKindSettings kDefaultKindSettings[kModelKindCount] = {
    {0.0f},   // character
    {0.004f}, // prop (0.004 = about 2.5 px radius at 720p)
    {0.0f},   // environment
};

// Folder name = kind name ("characters", "props", "environment")
inline const char* modelKindFolder(ModelKind kind) {
    switch (kind) {
    case ModelKind::Character: return "characters";
    case ModelKind::Environment: return "environment";
    default: return "props";
    }
}

// Kind of a model path relative to assets ("models/characters/hero.glb"). Prop if not in a kind folder
inline ModelKind modelKind(const std::string& path) {
    std::string p = path;
    for (char& c : p)
        if (c == '\\') c = '/';
    const std::string prefix = "models/";
    const size_t start = p.rfind(prefix, 0) == 0 ? prefix.size() : 0;
    const size_t slash = p.find('/', start);
    if (slash == std::string::npos) return ModelKind::Prop;
    const std::string folder = p.substr(start, slash - start);
    for (u32 k = 0; k < kModelKindCount; ++k)
        if (folder == modelKindFolder(static_cast<ModelKind>(k))) return static_cast<ModelKind>(k);
    return ModelKind::Prop;
}

} // namespace mealkit::asset
