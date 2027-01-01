#pragma once

#include "mealkit/asset/Animation.h"
#include "mealkit/asset/MeshData.h"
#include "mealkit/asset/SpringBone.h"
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
        i32 shade = -1, shift = -1, outlineWidth = -1, matcap = -1, rim = -1; // glTF textures
        f32 shiftScale = 1.0f;
        std::vector<std::string> ignored;
    };
    std::vector<Material> materials; // per glTF material, also for MToon in a file that is no VRM
    SpringBones springs; // joint, center: glTF nodes. Points: in the rest pose, model space
    std::vector<JointConstraint> constraints; // joint, source: glTF nodes
    std::vector<std::string> problems; // English
};

// Also puts into the glTF materials what 0.x keeps in its own list only: unlit shaders, the place of the textures. What MToon
// and unlit materials don't have is taken out of theirs (metallic and such)
void readVrm(cgltf_data& data, VrmSource& out);
// Only the human bones (bone, node), also of a VRM Animation (VRMC_vrm_animation)
std::vector<std::pair<std::string, u32>> humanBones(const cgltf_data& data);
// The values the renderer draws MToon with: kMaterialToon and the outline. Moving textures are not among them. Pictures are the caller's
void applyMtoon(const MtoonData& m, MaterialData& out);

} // namespace mealkit::asset
