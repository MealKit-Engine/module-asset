#include "mealkit/asset/CollisionImport.h"

#include "mealkit/asset/MeshData.h"
#include "mealkit/asset/Retarget.h"

#include "mealkit/core/DetMath.h"
#include "mealkit/core/TextFormat.h"

#include <algorithm>
#include <cmath>

namespace mealkit::asset {
namespace {

// Degrees to the quaternion of a scene object's rotation (MkRender's fromEuler), with the deterministic sine
Quat fromDegrees(Vec3 deg) {
    constexpr f32 k = kDetPi / 180.0f;
    return normalize(detQuatFromAxisAngle({0, 1, 0}, deg.y * k) * detQuatFromAxisAngle({1, 0, 0}, deg.x * k) *
                     detQuatFromAxisAngle({0, 0, 1}, deg.z * k));
}

CollisionPrimitive fitted(CollisionKind kind, Vec3 lo, Vec3 hi) {
    CollisionPrimitive p;
    p.center = (lo + hi) * 0.5f;
    const Vec3 half = (hi - lo) * 0.5f;
    if (kind == CollisionKind::Box) {
        p.size = half;
    } else if (kind == CollisionKind::Sphere) { // the longest half side: a round model's radius
        p.type = CollisionPrimitiveType::Sphere;
        p.size = {std::max({half.x, half.y, half.z}), 0.0f, 0.0f};
    } else { // upright, as wide as the model and as tall
        p.type = CollisionPrimitiveType::Capsule;
        const f32 radius = std::max(half.x, half.z);
        p.size = {radius, std::max(half.y - radius, 0.0f), 0.0f};
    }
    return p;
}

bool optionKey(std::string_view key) {
    return key == "scale" || key == "lods" || key == "texturesize" || key == "attach" || key == "animations" ||
           key == "bone" || key == "spring" || key == "springcollider" || key == "springs";
}

} // namespace

ImportOptions readImportOptions(std::string_view source, const std::string& path, std::vector<std::string>& problems) {
    ImportOptions out;
    text::LineReader reader(source, text::kModelImport, path);
    text::Line line;
    std::vector<std::string_view> words;
    while (reader.next(line)) {
        text::splitWords(line.text, words);
        const std::string_view key = words[0];
        if (!optionKey(key)) continue;
        if (key == "attach") {
            f32 n[6] = {};
            bool good = words.size() >= 9 && out.attach.size() < kMaxAttachPoints;
            for (size_t i = 0; good && i < 6; ++i) good = text::parseNumber(words[i + 2], n[i]) && std::fabs(n[i]) <= 1.0e6f;
            if (!good) {
                reader.error(line, "attach <name> <x y z> <rotation x y z> <joint>, at most " + std::to_string(kMaxAttachPoints) + " of them");
                continue;
            }
            AttachPoint p;
            p.name = std::string(words[1]);
            p.joint = std::string(words[8]);
            for (size_t i = 9; i < words.size(); ++i) p.joint += " " + std::string(words[i]);
            p.position = {n[0], n[1], n[2]};
            p.rotation = fromDegrees({n[3], n[4], n[5]});
            out.attach.push_back(std::move(p));
            continue;
        }
        if (key == "animations") {
            std::string file = words.size() > 1 ? std::string(words[1].data(), static_cast<size_t>(words.back().data() + words.back().size() - words[1].data())) : "";
            if (isAssetRelativePath(file) && out.animations.size() < kMaxAnimationFiles) out.animations.push_back(std::move(file));
            else reader.error(line, "animations <glTF file under assets>, at most " + std::to_string(kMaxAnimationFiles) + " of them");
            continue;
        }
        if (key == "bone") {
            if (words.size() > 2 && out.bones.size() < kHumanBones && humanBoneNamed(words[1]) >= 0) // the joint is the rest of the line, as it is
                out.bones.emplace_back(words[1], std::string(words[2].data(), static_cast<size_t>(words.back().data() + words.back().size() - words[2].data())));
            else reader.error(line, "bone <human bone: hips, spine, leftUpperArm ...> <joint, or none>");
            continue;
        }
        if (key == "spring" || key == "springcollider") {
            const bool spring = key == "spring";
            const size_t count = spring ? 4 : 7;
            f32 n[7] = {};
            bool good = words.size() >= count + 2 && (spring ? out.springs.size() : out.springColliders.size()) < kMaxImportSprings;
            for (size_t i = 0; good && i < count; ++i) good = text::parseNumber(words[i + 1], n[i]) && std::fabs(n[i]) <= 1000.0f;
            if (good) good = spring ? n[0] >= 0.0f && n[1] >= 0.0f && n[1] <= 1.0f && n[3] >= 0.0f : n[6] > 0.0f;
            if (!good) {
                reader.error(line, (spring ? "spring <stiffness> <drag 0 to 1> <gravity> <radius> <joint>, at most " : "springcollider <x y z> <x y z> <radius above 0> <joint>, at most ") +
                                       std::to_string(kMaxImportSprings) + " of them");
                continue;
            }
            std::string joint(words[count + 1]);
            for (size_t i = count + 2; i < words.size(); ++i) joint += " " + std::string(words[i]);
            if (spring) out.springs.push_back({std::move(joint), n[0], n[1], n[2], n[3]});
            else out.springColliders.push_back({std::move(joint), {n[0], n[1], n[2]}, {n[3], n[4], n[5]}, n[6]});
            continue;
        }
        if (key == "springs") {
            if (words.size() == 2 && (words[1] == "on" || words[1] == "off")) out.fileSprings = words[1] == "on";
            else reader.error(line, "springs on or springs off");
            continue;
        }
        f32 v = 0.0f;
        const bool number = words.size() == 2 && text::parseNumber(words[1], v);
        if (key == "scale") {
            if (number && v >= 0.001f && v <= 1000.0f) out.scale = v;
            else reader.error(line, "scale <factor from 0.001 to 1000>");
        } else if (key == "texturesize") {
            if (number && v >= 64.0f && v <= 16384.0f) out.textureSize = static_cast<u32>(v);
            else reader.error(line, "texturesize <pixels from 64 to 16384>");
        } else if (words.size() == 2 && (words[1] == "on" || words[1] == "off")) {
            out.lods = words[1] == "on";
        } else {
            reader.error(line, "lods on or lods off");
        }
    }
    // The file format's own errors are reported once, by readModelCollision
    for (const std::string& e : reader.errors())
        if (e.find("scale <") != std::string::npos || e.find("texturesize <") != std::string::npos || e.find("lods on") != std::string::npos ||
            e.find("attach <") != std::string::npos || e.find("animations <") != std::string::npos || e.find("bone <") != std::string::npos ||
            e.find("spring <") != std::string::npos || e.find("springcollider <") != std::string::npos || e.find("springs on") != std::string::npos)
            problems.push_back(e);
    return out;
}

ModelCollision readModelCollision(std::string_view source, const std::string& path, Vec3 boundsMin, Vec3 boundsMax,
                                  std::vector<std::string>& problems) {
    ModelCollision out;
    text::LineReader reader(source, text::kModelImport, path);
    text::Line line;
    std::vector<std::string_view> words;
    bool tooMany = false;
    while (reader.next(line)) {
        text::splitWords(line.text, words);
        const std::string_view key = words[0];
        if (optionKey(key)) continue; // readImportOptions
        if (key == "collision") {
            static constexpr std::string_view names[] = {"hull", "box", "sphere", "capsule", "mesh", "none"};
            const auto found = words.size() == 2 ? std::find(std::begin(names), std::end(names), words[1]) : std::end(names);
            if (found == std::end(names)) reader.error(line, "collision is hull, box, sphere, capsule, mesh or none");
            else out.kind = static_cast<CollisionKind>(found - std::begin(names));
            continue;
        }
        const bool box = key == "box", sphere = key == "sphere", capsule = key == "capsule";
        if (!box && !sphere && !capsule) {
            reader.error(line, "unknown key '" + std::string(key) + "' (ignored)");
            continue;
        }
        f32 v[9] = {};
        const size_t count = words.size() - 1;
        bool good = box ? count == 6 || count == 9 : sphere ? count == 4 : count == 5 || count == 8;
        for (size_t i = 0; good && i < count; ++i) good = text::parseNumber(words[i + 1], v[i]) && std::fabs(v[i]) <= 1.0e6f;
        if (good) good = box ? v[3] > 0 && v[4] > 0 && v[5] > 0 : sphere ? v[3] > 0 : v[3] > 0 && v[4] > 0;
        if (!good) {
            reader.error(line, box      ? "box <x y z> <size x y z> [<rotation x y z>], sizes above 0"
                               : sphere ? "sphere <x y z> <radius above 0>"
                                        : "capsule <x y z> <radius> <height> [<rotation x y z>], both above 0");
            continue;
        }
        if (out.primitives.size() >= kMaxImportShapes) {
            if (!tooMany) reader.error(line, "more than " + std::to_string(kMaxImportShapes) + " shapes (the rest is ignored)");
            tooMany = true;
            continue;
        }
        CollisionPrimitive p;
        p.center = {v[0], v[1], v[2]};
        if (box) {
            p.size = {v[3] * 0.5f, v[4] * 0.5f, v[5] * 0.5f};
            if (count == 9) p.rotation = fromDegrees({v[6], v[7], v[8]});
        } else if (sphere) {
            p.type = CollisionPrimitiveType::Sphere;
            p.size = {v[3], 0.0f, 0.0f};
        } else {
            p.type = CollisionPrimitiveType::Capsule;
            p.size = {v[3], std::max(v[4] * 0.5f - v[3], 0.0f), 0.0f};
            if (count == 8) p.rotation = fromDegrees({v[5], v[6], v[7]});
        }
        out.primitives.push_back(p);
    }
    problems.insert(problems.end(), reader.errors().begin(), reader.errors().end());
    if (!out.primitives.empty()) out.kind = CollisionKind::Shapes;
    else if (out.kind == CollisionKind::Box || out.kind == CollisionKind::Sphere || out.kind == CollisionKind::Capsule)
        out.primitives.push_back(fitted(out.kind, boundsMin, boundsMax));
    return out;
}

} // namespace mealkit::asset
