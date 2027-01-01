#pragma once

#include "mealkit/asset/MeshData.h"
#include "mealkit/asset/Vrm.h"

#include <string>
#include <utility>
#include <vector>

struct cgltf_data;

// Reads the VRM part of a glTF file (asset/ModelImport.cpp only; not in shipping builds)
namespace mealkit::asset {

struct VrmSource {
    struct Bind { // a shape key an expression moves, by its mesh (0.x) or node (1.0)
        i32 mesh = -1, node = -1;
        u32 target = 0;
        f32 weight = 1.0f;
    };
    VrmData data; // joints and morphs are not known yet
    std::vector<std::pair<std::string, u32>> bones; // human bone → node
    std::vector<std::vector<Bind>> binds;           // per data.expressions
    struct Material {
        MtoonData mtoon;      // its pictures are not loaded yet: see shade
        i32 shade = -1;       // glTF texture of the shade color
        std::vector<std::string> ignored;
    };
    std::vector<Material> materials; // per glTF material, also for MToon in a file that is no VRM
    std::vector<std::string> problems; // English
};

// Also puts into the glTF materials what 0.x keeps in its own list only: unlit shaders, the place of the textures. What MToon
// and unlit materials don't have is taken out of theirs (metallic and such)
void readVrm(cgltf_data& data, VrmSource& out);

} // namespace mealkit::asset
