#include "mealkit/asset/Retarget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <tuple>
#include <unordered_map>

namespace mealkit::asset {
namespace {

// ---------------------------------------------------------------- Bones

struct BoneInfo {
    const char* name;
    i32 parent;
};
constexpr u32 kHips = 0, kSpine = 1, kChest = 2, kUpperChest = 3, kNeck = 4, kHead = 5, kLeftEye = 6, kRightEye = 7, kJaw = 8;
constexpr u32 kLeg[2] = {9, 13}, kArm[2] = {17, 21}, kFingers[2] = {25, 40}; // upper leg, lower leg, foot, toes; shoulder, upper arm, lower arm, hand; five times three
constexpr BoneInfo kHuman[kHumanBones] = {
    {"hips", -1}, {"spine", 0}, {"chest", 1}, {"upperChest", 2}, {"neck", 3}, {"head", 4}, {"leftEye", 5}, {"rightEye", 5}, {"jaw", 5},
    {"leftUpperLeg", 0}, {"leftLowerLeg", 9}, {"leftFoot", 10}, {"leftToes", 11}, {"rightUpperLeg", 0}, {"rightLowerLeg", 13}, {"rightFoot", 14}, {"rightToes", 15},
    {"leftShoulder", 3}, {"leftUpperArm", 17}, {"leftLowerArm", 18}, {"leftHand", 19}, {"rightShoulder", 3}, {"rightUpperArm", 21}, {"rightLowerArm", 22}, {"rightHand", 23},
    {"leftThumbMetacarpal", 20}, {"leftThumbProximal", 25}, {"leftThumbDistal", 26}, {"leftIndexProximal", 20}, {"leftIndexIntermediate", 28}, {"leftIndexDistal", 29},
    {"leftMiddleProximal", 20}, {"leftMiddleIntermediate", 31}, {"leftMiddleDistal", 32}, {"leftRingProximal", 20}, {"leftRingIntermediate", 34}, {"leftRingDistal", 35},
    {"leftLittleProximal", 20}, {"leftLittleIntermediate", 37}, {"leftLittleDistal", 38},
    {"rightThumbMetacarpal", 24}, {"rightThumbProximal", 40}, {"rightThumbDistal", 41}, {"rightIndexProximal", 24}, {"rightIndexIntermediate", 43}, {"rightIndexDistal", 44},
    {"rightMiddleProximal", 24}, {"rightMiddleIntermediate", 46}, {"rightMiddleDistal", 47}, {"rightRingProximal", 24}, {"rightRingIntermediate", 49}, {"rightRingDistal", 50},
    {"rightLittleProximal", 24}, {"rightLittleIntermediate", 52}, {"rightLittleDistal", 53}};

bool above(const Skeleton& s, i32 ancestor, i32 joint) { // joint itself isn't
    if (ancestor < 0 || joint < 0) return false;
    for (i32 j = s.joints[static_cast<size_t>(joint)].parent; j >= 0; j = s.joints[static_cast<size_t>(j)].parent)
        if (j == ancestor) return true;
    return false;
}

u32 depthOf(const Skeleton& s, i32 joint) {
    u32 d = 0;
    for (i32 j = s.joints[static_cast<size_t>(joint)].parent; j >= 0; j = s.joints[static_cast<size_t>(j)].parent) ++d;
    return d;
}

// ---------------------------------------------------------------- Names

// What a joint's name says: "mixamorig:LeftForeArm", "DEF-upper_arm.L.001", "J_Bip_L_UpperArm", "Bip001 L Finger02", "左ひじ"
struct JointName {
    std::vector<std::string> words; // lower case, without the side, numbers and what every joint is called
    std::string number;
    i32 side = -1; // 0 left, 1 right
    bool sideFirst = false;
    std::string core() const {
        std::string all;
        for (const std::string& w : words) all += w;
        return all;
    }
    i32 count() const { return number.empty() ? -1 : std::atoi(number.substr(0, 6).c_str()); }
};

bool oneOf(std::string_view word, std::initializer_list<std::string_view> list) { return std::find(list.begin(), list.end(), word) != list.end(); }

JointName readName(std::string_view name, size_t skip) {
    if (const size_t colon = name.find_last_of(":|"); colon != std::string_view::npos) name.remove_prefix(colon + 1);
    std::vector<std::string> tokens;
    enum class Kind { None, Lower, Upper, Digit, Other };
    Kind last = Kind::None;
    for (size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const auto starts = [&](const char* s) { return name.substr(i).starts_with(s); };
        if (starts("左") || starts("右")) {
            tokens.push_back(starts("左") ? "left" : "right");
            last = Kind::None, i += 2;
            continue;
        }
        char d = c;
        Kind kind = c >= 'a' && c <= 'z' ? Kind::Lower : c >= 'A' && c <= 'Z' ? Kind::Upper : c >= '0' && c <= '9' ? Kind::Digit : static_cast<unsigned char>(c) >= 0x80 ? Kind::Other : Kind::None;
        if (starts("\xEF\xBC") && i + 2 < name.size() && static_cast<unsigned char>(name[i + 2]) >= 0x90 && static_cast<unsigned char>(name[i + 2]) <= 0x99) { // wide digits
            d = static_cast<char>('0' + (static_cast<unsigned char>(name[i + 2]) - 0x90));
            kind = Kind::Digit, i += 2;
        }
        if (kind == Kind::None) {
            last = kind;
            continue;
        }
        const bool lowerNext = i + 1 < name.size() && name[i + 1] >= 'a' && name[i + 1] <= 'z';
        const bool goesOn = kind == last ? kind != Kind::Upper || !lowerNext : kind == Kind::Lower && last == Kind::Upper;
        if (!goesOn || tokens.empty()) tokens.emplace_back();
        tokens.back() += kind == Kind::Upper ? static_cast<char>(d + 32) : d;
        last = kind;
    }
    JointName out;
    bool dropNumber = true;
    for (size_t i = std::min(skip, tokens.size()); i < tokens.size(); ++i) {
        std::string t = tokens[i];
        if (t[0] >= '0' && t[0] <= '9') {
            if (!dropNumber) out.number += t;
            continue;
        }
        for (const char* side : {"left", "right"}) { // leftarm
            if (t != side && !(t.starts_with(side) && out.side < 0)) continue;
            out.side = side[0] == 'l' ? 0 : 1, out.sideFirst = out.words.empty();
            t.erase(0, std::string_view(side).size());
            break;
        }
        if (out.side < 0 && (t == "l" || t == "r")) out.side = t == "l" ? 0 : 1, out.sideFirst = out.words.empty(), t.clear();
        if (t.empty()) continue;
        dropNumber = oneOf(t, {"mixamorig", "j", "bip", "c", "def", "bone", "jnt", "joint", "bn", "b", "sk", "valve", "biped", "armature", "rig", "cc", "base", "f", "m", "bind",
                               "character", "human", "humanoid"});
        if (!dropNumber) out.words.push_back(std::move(t));
    }
    return out;
}

enum class Part { None, Hips, Center, Trunk, Neck, Head, Jaw, Eye, Shoulder, UpperArm, Arm, LowerArm, Hand, UpperLeg, Leg, LowerLeg, Foot, Toes, Finger };
struct Named {
    Part part = Part::None;
    i32 finger = -1;  // thumb index middle ring little
    i32 segment = -1; // of a 3ds Max finger
};

Named partOf(const JointName& n) {
    const std::string c = n.core();
    const bool sided = n.side >= 0;
    if (!sided) {
        if (oneOf(c, {"hips", "hip", "pelvis", "下半身"})) return {Part::Hips};
        if (oneOf(c, {"センター", "center"})) return {Part::Center};
        if (oneOf(c, {"spine", "chest", "upperchest", "torso", "waist", "abdomen", "abdomenlower", "abdomenupper", "chestlower", "chestupper", "spinelower", "spinemiddle", "spinemid",
                      "spineupper", "lowerspine", "upperspine", "midspine", "ribcage", "upperbody", "上半身"}))
            return {Part::Trunk};
        if (oneOf(c, {"neck", "necklower", "首"})) return {Part::Neck};
        if (oneOf(c, {"head", "頭"})) return {Part::Head};
        if (c == "jaw") return {Part::Jaw};
        return {};
    }
    if (oneOf(c, {"eye", "目"})) return {Part::Eye};
    if (oneOf(c, {"shoulder", "clavicle", "collar", "collarbone", "肩"})) return {Part::Shoulder};
    if (oneOf(c, {"upperarm", "uparm", "armupper", "shldr", "shldrbend", "腕"})) return {Part::UpperArm};
    if (c == "arm") return {Part::Arm};
    if (oneOf(c, {"lowerarm", "forearm", "forearmbend", "armlower", "elbow", "ひじ", "肘"})) return {Part::LowerArm};
    if (oneOf(c, {"hand", "wrist", "手首"})) return {Part::Hand};
    if (oneOf(c, {"upperleg", "upleg", "legupper", "thigh", "thighbend", "hip", "足"})) return {Part::UpperLeg};
    if (c == "leg") return {Part::Leg};
    if (oneOf(c, {"lowerleg", "leglower", "shin", "calf", "knee", "ひざ", "膝"})) return {Part::LowerLeg};
    if (oneOf(c, {"foot", "ankle", "足首"})) return {Part::Foot};
    if (oneOf(c, {"toe", "toes", "ball", "つま先", "足先ex"})) return {Part::Toes};
    if (c == "finger" && !n.number.empty() && n.number[0] <= '4') return {Part::Finger, n.number[0] - '0', n.number.size() > 1 ? n.number[1] - '0' : 0};
    std::string finger;
    bool palm = false;
    for (std::string w : n.words) {
        if (w.size() > 6 && w.ends_with("finger")) w.resize(w.size() - 6);
        if (oneOf(w, {"hand", "finger", "proximal", "intermediate", "distal"})) continue;
        if (w == "metacarpal" || w == "meta") {
            palm = true;
            continue;
        }
        finger += w;
    }
    constexpr const char* kNames[5][4] = {{"thumb", "親指", "", ""}, {"index", "人指", "人差指", "人差し指"}, {"middle", "中指", "", ""}, {"ring", "薬指", "", ""}, {"little", "pinky", "小指", ""}};
    for (i32 f = 0; f < 5; ++f)
        for (const char* k : kNames[f])
            if (!finger.empty() && finger == k && !(palm && f)) return {Part::Finger, f};
    return {};
}

using BoneMap = std::array<i32, kHumanBones>; // joints

u32 found(const BoneMap& map) { return static_cast<u32>(std::count_if(map.begin(), map.end(), [](i32 j) { return j >= 0; })); }

BoneMap guessBones(const Skeleton& s, size_t skip) {
    BoneMap map;
    map.fill(-1);
    struct Candidate {
        i32 joint;
        JointName name;
        Named is;
        u32 depth;
    };
    std::vector<Candidate> all;
    for (size_t j = 0; j < s.joints.size(); ++j) {
        JointName name = readName(s.joints[j].name, skip);
        const Named is = partOf(name);
        if (is.part != Part::None) all.push_back({static_cast<i32>(j), std::move(name), is, depthOf(s, static_cast<i32>(j))});
    }
    // The one below the bone it hangs from, then the lowest number (the second half of a split upper arm is .001), then the highest up
    const auto pick = [&](Part part, i32 side, i32 under) {
        const Candidate* best = nullptr;
        const auto rank = [&](const Candidate& c) { return std::tuple(under >= 0 && !above(s, under, c.joint), c.name.count(), c.depth, c.joint); };
        for (const Candidate& c : all)
            if (c.is.part == part && c.name.side == side && (!best || rank(c) < rank(*best))) best = &c;
        return best ? best->joint : -1;
    };
    for (i32 side = 0; side < 2; ++side) {
        i32* arm = &map[kArm[side]];
        i32* leg = &map[kLeg[side]];
        arm[0] = pick(Part::Shoulder, side, -1);
        arm[1] = pick(Part::UpperArm, side, arm[0]);
        if (arm[1] < 0) arm[1] = pick(Part::Arm, side, arm[0]);
        if (arm[1] < 0) arm[1] = std::exchange(arm[0], -1); // shoulder, elbow, wrist
        arm[2] = pick(Part::LowerArm, side, arm[1]);
        arm[3] = pick(Part::Hand, side, arm[2] >= 0 ? arm[2] : arm[1]);
        leg[0] = pick(Part::UpperLeg, side, -1);
        leg[1] = pick(Part::LowerLeg, side, leg[0]);
        i32& other = leg[0] < 0 ? leg[0] : leg[1];
        if (other < 0) other = pick(Part::Leg, side, leg[0]); // LeftUpLeg, LeftLeg; leg.L alone
        leg[2] = pick(Part::Foot, side, leg[1] >= 0 ? leg[1] : leg[0]);
        leg[3] = pick(Part::Toes, side, leg[2]);
        map[kLeftEye + static_cast<u32>(side)] = pick(Part::Eye, side, -1);
        for (i32 f = 0; f < 5; ++f) {
            std::vector<std::tuple<i32, u32, i32, i32>> list; // 3ds Max segment, depth, number, joint
            for (const Candidate& c : all)
                if (c.is.part == Part::Finger && c.name.side == side && c.is.finger == f) list.emplace_back(c.is.segment, c.depth, c.name.count(), c.joint);
            std::sort(list.begin(), list.end());
            const size_t first = f == 0 && list.size() == 2 ? 1 : 0; // a thumb of two: without the one in the palm
            for (size_t k = 0; k + first < 3 && k < list.size(); ++k) map[kFingers[side] + static_cast<u32>(f) * 3 + k + first] = std::get<3>(list[k]);
        }
    }
    map[kNeck] = pick(Part::Neck, -1, -1);
    map[kHead] = pick(Part::Head, -1, map[kNeck]);
    map[kJaw] = pick(Part::Jaw, -1, map[kHead]);

    std::vector<const Candidate*> trunk;
    for (const Candidate& c : all)
        if (c.is.part == Part::Trunk) trunk.push_back(&c);
    std::sort(trunk.begin(), trunk.end(), [](const Candidate* a, const Candidate* b) { return std::tuple(a->depth, a->name.count(), a->joint) < std::tuple(b->depth, b->name.count(), b->joint); });
    const i32 legs[2] = {map[kLeg[0]], map[kLeg[1]]}, arms[2] = {map[kArm[0]] >= 0 ? map[kArm[0]] : map[kArm[0] + 1], map[kArm[1]] >= 0 ? map[kArm[1]] : map[kArm[1] + 1]};
    const auto carries = [&](i32 joint, const i32 (&limbs)[2]) { return above(s, joint, limbs[0]) && above(s, joint, limbs[1]); };
    const auto hipRank = [&](const Candidate& c) { return std::tuple(carries(c.joint, legs) ? carries(c.joint, arms) ? 0 : 1 : 2, c.depth, c.joint); };
    const Candidate* hips = nullptr;
    for (const Candidate& c : all)
        if (c.is.part == Part::Hips && (!hips || hipRank(c) < hipRank(*hips))) hips = &c;
    if (hips) map[kHips] = hips->joint;
    else if (!trunk.empty() && carries(trunk[0]->joint, legs)) map[kHips] = trunk[0]->joint, trunk.erase(trunk.begin()); // Rigify: spine, spine.001 ...
    else if (const i32 center = pick(Part::Center, -1, -1); center >= 0) map[kHips] = center;
    else if (legs[0] >= 0 && legs[1] >= 0) { // whatever both legs hang from
        i32 j = s.joints[static_cast<size_t>(legs[0])].parent;
        while (j >= 0 && !above(s, j, legs[1])) j = s.joints[static_cast<size_t>(j)].parent;
        map[kHips] = j;
    }
    const auto onTheWay = [&](const Candidate* c) { return above(s, c->joint, map[kHead]) || above(s, c->joint, map[kNeck]) || above(s, c->joint, arms[0]) || above(s, c->joint, arms[1]); };
    if (std::any_of(trunk.begin(), trunk.end(), onTheWay) && map[kHead] >= 0) std::erase_if(trunk, [&](const Candidate* c) { return !onTheWay(c); });
    if (map[kHead] < 0 && std::any_of(trunk.begin(), trunk.end(), [&](const Candidate* c) { return carries(c->joint, arms); })) { // Rigify: the spine goes on up to the head
        size_t last = 0;
        for (size_t i = 0; i < trunk.size(); ++i)
            if (carries(trunk[i]->joint, arms)) last = i;
        if (last + 1 < trunk.size()) {
            map[kHead] = trunk.back()->joint;
            if (map[kNeck] < 0 && last + 2 < trunk.size()) map[kNeck] = trunk[last + 1]->joint;
            trunk.resize(last + 1);
        }
    }
    if (trunk.size() == 1) map[trunk[0]->name.core().find("chest") != std::string::npos ? kChest : kSpine] = trunk[0]->joint;
    else if (trunk.size() > 1) {
        map[kSpine] = trunk[0]->joint;
        map[kChest] = trunk[trunk.size() == 2 ? 1 : trunk.size() / 2]->joint;
        if (trunk.size() > 2) map[kUpperChest] = trunk.back()->joint;
    }
    return map;
}

// ---------------------------------------------------------------- Poses

Quat mul(Quat a, Quat b) { // b first
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
Quat back(Quat q) { return {-q.x, -q.y, -q.z, q.w}; }
Quat unit(Quat q) {
    const f32 n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return n > 1e-12f ? Quat{q.x / n, q.y / n, q.z / n, q.w / n} : Quat{};
}
Vec3 times(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
Vec3 over(Vec3 a, Vec3 b) {
    const auto by = [](f32 v, f32 s) { return std::fabs(s) > 1e-12f ? v / s : 0.0f; };
    return {by(a.x, b.x), by(a.y, b.y), by(a.z, b.z)};
}
Quat arcBetween(Vec3 a, Vec3 b) { // shortest, unit vectors
    const f32 d = dot(a, b);
    if (d < -0.99999f) {
        const Vec3 axis = normalize(std::fabs(a.x) < 0.9f ? cross(Vec3{1, 0, 0}, a) : cross(Vec3{0, 1, 0}, a));
        return {axis.x, axis.y, axis.z, 0.0f};
    }
    const Vec3 c = cross(a, b);
    return unit({c.x, c.y, c.z, 1.0f + d});
}

struct Place { // in the model's space
    Quat rotation;
    Vec3 position, scale{1, 1, 1};
};
Place below(const Place& up, const JointPose& p) {
    return {unit(mul(up.rotation, p.rotation)), up.position + rotate(up.rotation, times(p.translation, up.scale)), times(up.scale, p.scale)};
}
Place rootOf(const Skeleton& s) {
    Vec3 axis[3];
    Place p;
    f32 size[3];
    for (int i = 0; i < 3; ++i) {
        axis[i] = {s.root.m[i][0], s.root.m[i][1], s.root.m[i][2]};
        size[i] = length(axis[i]);
        axis[i] = normalize(axis[i]);
    }
    if (size[0] < 1e-12f || size[1] < 1e-12f || size[2] < 1e-12f || dot(cross(axis[0], axis[1]), axis[2]) < 0.5f) return p; // flat or mirrored: as if it weren't there
    const Quat first = arcBetween({1, 0, 0}, axis[0]); // x, then y around it
    const Vec3 y = rotate(first, {0, 1, 0});
    Quat second{};
    if (const f32 d = dot(y, axis[1]); d > -0.99999f) second = arcBetween(y, axis[1]);
    else second = {axis[0].x, axis[0].y, axis[0].z, 0.0f};
    p.rotation = unit(mul(second, first));
    p.position = {s.root.m[3][0], s.root.m[3][1], s.root.m[3][2]};
    p.scale = {size[0], size[1], size[2]};
    return p;
}
std::vector<Place> restPlaces(const Skeleton& s) {
    std::vector<Place> out(s.joints.size());
    const Place root = rootOf(s);
    for (size_t j = 0; j < out.size(); ++j) out[j] = below(s.joints[j].parent >= 0 ? out[static_cast<size_t>(s.joints[j].parent)] : root, s.joints[j].rest);
    return out;
}

bool human(const Skeleton& s) { return s.human.size() == kHumanBones; }

// How a skeleton stands
struct Stance {
    Vec3 forward{0, 0, -1};
    bool mirrored = false; // what it calls left is on its right
};
Stance stanceOf(const Skeleton& s, const std::vector<Place>& at) {
    Stance out;
    const auto joint = [&](u32 b) { return static_cast<i32>(s.human[b]); };
    const auto place = [&](i32 j) { return at[static_cast<size_t>(j)].position; };
    Vec3 left, feet, soles;
    bool hasFeet = false;
    for (const u32 b : {kLeg[0], kLeg[0] + 1, kArm[0], kArm[0] + 1, kArm[0] + 2})
        if (joint(b) >= 0 && joint(humanBoneMirror(b)) >= 0) left += place(joint(b)) - place(joint(humanBoneMirror(b)));
    left.y = 0.0f;
    for (const u32 leg : kLeg) {
        const i32 foot = joint(leg + 2), toes = joint(leg + 3);
        if (foot < 0) continue;
        hasFeet = true;
        if (toes >= 0) feet += place(toes) - place(foot);
        const Place& p = at[static_cast<size_t>(foot)];
        soles += rotate(p.rotation, times(s.joints[static_cast<size_t>(foot)].tip, p.scale));
    }
    const auto points = [](Vec3& v) { // not (nearly) straight down
        const f32 all = length(v);
        v.y = 0.0f;
        return length(v) > 0.2f * all && all > 1e-6f;
    };
    // Toes, else the shape of the feet, else left and right. A simple figure without feet looks the way every model here does
    if (points(feet)) out.forward = normalize(feet);
    else if (points(soles)) out.forward = normalize(soles);
    else if (hasFeet && length(left) > 1e-6f) out.forward = normalize(cross(left, {0, 1, 0}));
    out.mirrored = dot(cross({0, 1, 0}, out.forward), left) < 0.0f;
    return out;
}

} // namespace

const char* humanBoneName(u32 bone) { return bone < kHumanBones ? kHuman[bone].name : ""; }
i32 humanBoneParent(u32 bone) { return bone < kHumanBones ? kHuman[bone].parent : -1; }
u32 humanBoneMirror(u32 b) {
    if (b == kLeftEye || b == kRightEye) return kLeftEye + kRightEye - b;
    for (const auto& [at, count] : {std::pair{kLeg, 4u}, std::pair{kArm, 4u}, std::pair{kFingers, 15u}}) {
        if (b >= at[0] && b < at[0] + count) return b - at[0] + at[1];
        if (b >= at[1] && b < at[1] + count) return b - at[1] + at[0];
    }
    return b;
}
i32 humanBoneNamed(std::string_view name) {
    for (u32 b = 0; b < kHumanBones; ++b)
        if (name == kHuman[b].name) return static_cast<i32>(b);
    return -1;
}

void mapHumanBones(Skeleton& s, const std::vector<std::pair<std::string, i32>>& known, const std::vector<std::pair<std::string, std::string>>& chosen,
                   std::vector<std::string>& problems) {
    s.human.clear();
    if (s.joints.empty()) return;
    BoneMap map;
    map.fill(-1);
    for (const auto& [name, joint] : known)
        if (const i32 b = humanBoneNamed(name); b >= 0 && joint >= 0 && static_cast<size_t>(joint) < s.joints.size()) map[static_cast<size_t>(b)] = joint;
    if (map[kHips] < 0) {
        map = guessBones(s, 0);
        for (size_t skip = 1; skip <= 2 && found(map) < 6; ++skip) // the character's own name in front of every joint's
            if (const BoneMap other = guessBones(s, skip); found(other) > found(map)) map = other;
    }
    for (const auto& [name, joint] : chosen) {
        const i32 b = humanBoneNamed(name);
        if (b < 0) {
            problems.push_back("bone " + name + ": no such human bone (hips, spine, leftUpperArm ...)");
            continue;
        }
        const auto at = std::find_if(s.joints.begin(), s.joints.end(), [&](const Skeleton::Joint& j) { return j.name == joint; });
        if (at == s.joints.end() && joint != "none") {
            problems.push_back("bone " + name + ": no joint '" + joint + "'");
            continue;
        }
        const i32 index = at == s.joints.end() ? -1 : static_cast<i32>(at - s.joints.begin());
        for (i32& j : map)
            if (j == index) j = -1; // one bone each
        map[static_cast<size_t>(b)] = index;
    }
    u32 main = 0;
    for (const u32 b : {kHead, kLeg[0], kLeg[1], kArm[0] + 1, kArm[1] + 1}) main += map[b] >= 0;
    if (map[kHips] < 0 || main < (chosen.empty() ? 3u : 1u) || s.joints.size() > 0x7FFF) return;
    s.human.assign(map.begin(), map.end());
}

i32 humanJointLike(const Skeleton& s, std::string_view name) {
    if (!human(s)) return -1;
    const JointName n = readName(name, 0);
    const Named is = partOf(n);
    const size_t side = n.side > 0 ? 1 : 0;
    const auto first = [&](std::initializer_list<u32> bones) {
        for (const u32 b : bones)
            if (s.human[b] >= 0) return static_cast<i32>(s.human[b]);
        return -1;
    };
    switch (is.part) {
    case Part::Hips: return first({kHips});
    case Part::Trunk: {
        const std::string c = n.core();
        if (c == "upperchest" || c == "chestupper" || c == "upperspine" || c == "spineupper") return first({kUpperChest, kChest, kSpine});
        if (c.find("chest") != std::string::npos || n.count() > 1 || c == "ribcage") return first({kChest, kUpperChest, kSpine});
        return first({kSpine, kChest, kUpperChest});
    }
    case Part::Neck: return first({kNeck});
    case Part::Head: return first({kHead});
    case Part::Jaw: return first({kJaw});
    case Part::Eye: return first({kLeftEye + static_cast<u32>(side)});
    case Part::Shoulder: return first({kArm[side]});
    case Part::UpperArm:
    case Part::Arm: return first({kArm[side] + 1});
    case Part::LowerArm: return first({kArm[side] + 2});
    case Part::Hand: return first({kArm[side] + 3});
    case Part::UpperLeg: return first({kLeg[side]});
    case Part::Leg: return first({kLeg[side] + (n.sideFirst ? 1 : 0)}); // Mixamo's LeftLeg is the lower one
    case Part::LowerLeg: return first({kLeg[side] + 1});
    case Part::Foot: return first({kLeg[side] + 2});
    case Part::Toes: return first({kLeg[side] + 3});
    default: return -1;
    }
}

std::vector<BonePair> pairBones(const Skeleton& from, const Skeleton& to) {
    std::vector<BonePair> out;
    if (!human(from) || !human(to)) return out;
    const bool swapped = stanceOf(from, restPlaces(from)).mirrored != stanceOf(to, restPlaces(to)).mirrored;
    const auto top = [](const Skeleton& s) { return s.human[kUpperChest] >= 0 ? kUpperChest : s.human[kChest] >= 0 ? kChest : kSpine; };
    for (u32 b = 0; b < kHumanBones; ++b) {
        u32 source = swapped ? humanBoneMirror(b) : b;
        if (b == top(to)) source = top(from); // what carries neck and arms, however many joints the trunk has
        if (to.human[b] >= 0 && from.human[source] >= 0) out.push_back({b, from.human[source], to.human[b]});
    }
    return out;
}

bool sameRig(const Skeleton& from, const Skeleton& to, const std::vector<BonePair>& pairs, f32 scale) {
    for (const BonePair& p : pairs) {
        const Skeleton::Joint &a = from.joints[static_cast<size_t>(p.from)], &b = to.joints[static_cast<size_t>(p.to)];
        if (a.name != b.name) return false;
        if (p.bone == kHips) continue; // it may stand anywhere, and a file's rest pose may be its first frame
        if ((a.parent < 0) != (b.parent < 0)) return false;
        if (b.parent >= 0 && from.joints[static_cast<size_t>(a.parent)].name != to.joints[static_cast<size_t>(b.parent)].name) return false;
        const Vec3 want = b.rest.translation, has = a.rest.translation * scale;
        if (length(want - has) > 0.1f * std::max({length(want), length(has), 1e-4f})) return false;
    }
    return true;
}

void retargetClip(const Skeleton& from, const AnimationClip& clip, const Skeleton& to, const std::vector<BonePair>& pairs, AnimationClip& out, std::vector<i16>& joints) {
    const size_t count = to.joints.size(), theirs = from.joints.size();
    std::vector<Place> restFrom = restPlaces(from);
    const std::vector<Place> restTo = restPlaces(to);
    const Stance stanceFrom = stanceOf(from, restFrom), stanceTo = stanceOf(to, restTo);
    const bool swapped = stanceFrom.mirrored != stanceTo.mirrored;

    // The clip's skeleton looks where the model does, by quarter turns
    const f32 c = dot(stanceFrom.forward, stanceTo.forward), side = cross(stanceFrom.forward, stanceTo.forward).y;
    constexpr f32 kHalf = 0.70710678f;
    const Quat turn = std::fabs(c) >= std::fabs(side) ? (c >= 0.0f ? Quat{} : Quat{0, 1, 0, 0}) : Quat{0, side > 0.0f ? kHalf : -kHalf, 0, kHalf};
    Place rootFrom = rootOf(from);
    const auto turned = [&](Place& p) { p.rotation = mul(turn, p.rotation), p.position = rotate(turn, p.position); };
    turned(rootFrom);
    for (Place& p : restFrom) turned(p);
    const Place rootTo = rootOf(to);

    std::vector<i32> source(count, -1), bone(count, -1);
    for (const BonePair& p : pairs) source[static_cast<size_t>(p.to)] = p.from;
    for (u32 b = 0; b < kHumanBones; ++b)
        if (to.human[b] >= 0) bone[static_cast<size_t>(to.human[b])] = static_cast<i32>(b);
    std::vector<u8> taken(theirs, 0); // is a human bone
    for (const i16 j : from.human)
        if (j >= 0) taken[static_cast<size_t>(j)] = 1;
    std::unordered_map<std::string, i32> names;
    for (size_t j = theirs; j-- > 0;)
        if (!taken[j] && j < clip.keyed.size() && clip.keyed[j]) names[from.joints[j].name] = static_cast<i32>(j);
    std::vector<u8> extra(count, 0);
    for (size_t j = 0; j < count; ++j)
        if (const auto at = names.find(to.joints[j].name); bone[j] < 0 && at != names.end()) source[j] = std::exchange(at->second, -1), extra[j] = source[j] >= 0;

    // A bone that doesn't hang from the one it grows from (the parts of a ragdoll, all below the root) follows it all the same
    std::vector<i32> follows(count, -1);
    for (size_t j = 0; j < count; ++j) {
        if (bone[j] < 0) continue;
        i32 b = humanBoneParent(static_cast<u32>(bone[j]));
        while (b >= 0 && to.human[static_cast<size_t>(b)] < 0) b = humanBoneParent(static_cast<u32>(b));
        const i32 up = b >= 0 ? to.human[static_cast<size_t>(b)] : -1;
        if (up >= 0 && !above(to, up, static_cast<i32>(j)) && !above(to, static_cast<i32>(j), up)) follows[j] = up;
    }
    std::vector<size_t> order;
    std::vector<u8> state(count, 0); // 1: what it needs is being placed, 2: placed
    const auto visit = [&](const auto& self, size_t j) -> bool {
        if (state[j]) return state[j] == 2;
        state[j] = 1;
        if (follows[j] >= 0 && !self(self, static_cast<size_t>(follows[j]))) follows[j] = -1; // a circle
        if (to.joints[j].parent >= 0 && !self(self, static_cast<size_t>(to.joints[j].parent))) return state[j] = 0, false;
        state[j] = 2;
        order.push_back(j);
        return true;
    };
    for (size_t j = 0; j < count; ++j) visit(visit, j);

    // Limbs of the model brought to point where the clip's do at rest
    const auto jointOf = [&](const Skeleton& s, u32 b) { return static_cast<i32>(s.human[&s == &from && swapped ? humanBoneMirror(b) : b]); };
    const auto pointing = [&](const Skeleton& s, const std::vector<Place>& at, u32 b, Vec3& d) {
        const i32 j = jointOf(s, b);
        if (j < 0) return false;
        i32 next = -1;
        const auto either = [&](std::initializer_list<u32> bones) {
            for (const u32 n : bones)
                if (next < 0) next = jointOf(s, n);
        };
        const u32 k = b >= kArm[1] && b < kFingers[0] ? 1 : 0;
        if (b == kLeg[0] || b == kLeg[1] || b == kArm[0] + 1 || b == kArm[1] + 1) either({b + 1, b + 2});
        else if (b == kLeg[0] + 1 || b == kLeg[1] + 1 || b == kArm[0] + 2 || b == kArm[1] + 2) either({b + 1});
        else if (b == kArm[k] + 3) either({kFingers[k] + 6, kFingers[k] + 3, kFingers[k] + 9});
        else if (b >= kFingers[0] && (b - kFingers[0]) % 3 < 2) either({b + 1});
        else return false;
        const Place& p = at[static_cast<size_t>(j)];
        d = next >= 0 ? at[static_cast<size_t>(next)].position - p.position
            : b < kFingers[0] ? rotate(p.rotation, times(s.joints[static_cast<size_t>(j)].tip, p.scale)) : Vec3{};
        d = normalize(d);
        return lengthSq(d) > 0.5f;
    };
    std::array<Quat, kHumanBones> align{};
    for (u32 b = 0; b < kHumanBones; ++b) {
        const bool leg = b == kLeg[0] || b == kLeg[0] + 1 || b == kLeg[1] || b == kLeg[1] + 1, arm = b >= kArm[0] && b != kArm[0] && b != kArm[1];
        if (!leg && !arm) continue; // trunk, shoulders and feet only turn as far as the clip's do
        const Quat up = align[static_cast<size_t>(humanBoneParent(b))];
        Vec3 want, has;
        align[b] = up;
        if (pointing(from, restFrom, b, want) && pointing(to, restTo, b, has)) align[b] = unit(mul(arcBetween(normalize(rotate(up, has)), want), up));
    }
    std::vector<Quat> ready(count); // per joint: its rest rotation in the model's space, aligned
    std::vector<Quat> aligned(count);
    for (const size_t j : order) {
        const i32 parent = follows[j] >= 0 ? follows[j] : to.joints[j].parent;
        aligned[j] = bone[j] >= 0 ? align[static_cast<size_t>(bone[j])] : parent >= 0 ? aligned[static_cast<size_t>(parent)] : Quat{};
        ready[j] = unit(mul(aligned[j], restTo[j].rotation));
    }

    // Travel: by how high the legs begin above the lowest joint or the ground
    const auto height = [&](const Skeleton& s, const std::vector<Place>& at, bool legs) {
        f32 ground = 0.0f;
        for (const i16 j : s.human)
            if (j >= 0) ground = std::min(ground, at[static_cast<size_t>(j)].position.y);
        const auto y = [&](u32 b) { return at[static_cast<size_t>(s.human[b])].position.y; };
        return (legs ? (y(kLeg[0]) + y(kLeg[1])) * 0.5f : y(kHips)) - ground;
    };
    const auto legs = [](const Skeleton& s) { return s.human[kLeg[0]] >= 0 && s.human[kLeg[1]] >= 0; };
    const f32 high = height(to, restTo, legs(from) && legs(to)), low = height(from, restFrom, legs(from) && legs(to));
    const f32 stride = low > 1e-4f && high > 1e-4f ? high / low : 1.0f;

    joints.clear();
    for (size_t j = 0; j < count; ++j)
        if (source[j] >= 0 || follows[j] >= 0) joints.push_back(static_cast<i16>(j));
    out = {};
    out.name = clip.name;
    out.frames = clip.frames;
    out.duration = clip.duration;
    out.keyed.assign(count, 0);
    std::vector<u8> moving(theirs, 0); // its source moves it: itself, or a joint above that moves nothing else here
    std::vector<u8> used(theirs, 0);
    for (const i32 j : source)
        if (j >= 0) used[static_cast<size_t>(j)] = 1;
    for (size_t j = 0; j < theirs; ++j) {
        const i32 parent = from.joints[j].parent;
        moving[j] = (j < clip.keyed.size() && clip.keyed[j]) || (parent >= 0 && !used[static_cast<size_t>(parent)] && moving[static_cast<size_t>(parent)]);
    }
    for (const size_t j : order) out.keyed[j] = (source[j] >= 0 && moving[static_cast<size_t>(source[j])]) || (follows[j] >= 0 && out.keyed[static_cast<size_t>(follows[j])]);

    std::vector<Place> now(theirs), then(count);
    out.poses.resize(static_cast<size_t>(clip.frames) * joints.size());
    for (u32 f = 0; f < clip.frames; ++f) {
        const JointPose* pose = clip.frame(f, static_cast<u32>(theirs));
        for (size_t j = 0; j < theirs; ++j) now[j] = below(from.joints[j].parent >= 0 ? now[static_cast<size_t>(from.joints[j].parent)] : rootFrom, pose[j]);
        JointPose* frame = out.poses.data() + static_cast<size_t>(f) * joints.size();
        for (const size_t j : order) {
            const JointPose& rest = to.joints[j].rest;
            const Place& up = to.joints[j].parent >= 0 ? then[static_cast<size_t>(to.joints[j].parent)] : rootTo;
            JointPose local = rest;
            const size_t s = static_cast<size_t>(source[j]);
            if (source[j] >= 0) local.rotation = unit(mul(back(up.rotation), mul(mul(now[s].rotation, back(restFrom[s].rotation)), ready[j])));
            if (bone[j] == static_cast<i32>(kHips) && source[j] >= 0) {
                const Vec3 at = restTo[j].position + (now[s].position - restFrom[s].position) * stride;
                local.translation = over(rotate(back(up.rotation), at - up.position), up.scale);
            } else if (follows[j] >= 0) {
                const size_t k = static_cast<size_t>(follows[j]);
                const Vec3 at = then[k].position + rotate(mul(then[k].rotation, back(restTo[k].rotation)), restTo[j].position - restTo[k].position);
                local.translation = over(rotate(back(up.rotation), at - up.position), up.scale);
            } else if (extra[j]) { // moved in its parent's space: theirs, then the model's, then this one's
                const i32 a = from.joints[s].parent, b = to.joints[j].parent;
                const Place& parentFrom = a >= 0 ? restFrom[static_cast<size_t>(a)] : rootFrom;
                const Vec3 moved = rotate(parentFrom.rotation, times(pose[s].translation - from.joints[s].rest.translation, parentFrom.scale)) * stride;
                const Quat ours = b >= 0 ? ready[static_cast<size_t>(b)] : rootTo.rotation;
                local.translation = rest.translation + over(rotate(back(ours), moved), up.scale);
            }
            then[j] = below(up, local);
            if (source[j] < 0 && follows[j] < 0) continue;
            const size_t slot = static_cast<size_t>(std::lower_bound(joints.begin(), joints.end(), static_cast<i16>(j)) - joints.begin());
            frame[slot] = local;
        }
    }
}

} // namespace mealkit::asset
