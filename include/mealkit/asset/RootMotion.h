#pragma once

#include "mealkit/asset/Animation.h"
#include "mealkit/core/Reflect.h"
#include "mealkit/sim/Table.h"

#include <string>
#include <string_view>
#include <vector>

// Root motion in the simulation (docs/CODING_MODEL.md "Animation"): a lunge, a dodge or a knockback moves the character exactly as its clip does.
// At match start each row of assets/tables/motion.table becomes a curve of whole millimeters per tick, computed from the model's clip; a
// character playing it asks for the step of its tick and gives it to the mover as MoveIntent::drive (sim/Movement.h), so walls still stop it.
//
//   MEALKIT_TABLE(asset::RootMotionRow, asset::kMotionTable, 0);   // sim/: opts in; the curves go into the content hash
//   motions.load(models);                                          // match start (app/), before the simulation runs
//   const asset::RootMotion* m = world.motions.find("pawn.lunge");
//   if (pawn.lungeTick < m->ticks()) { intent.drive = m->velocity(pawn.lungeTick++, forward); intent.driven = true; }
//
// The tick (when the motion started) is the simulation's state; the curve isn't. The view plays the clip with `rootMotion <joint> sim` in its
// .anim state, which takes the travel out of the pose without adding the visual offset (asset/AnimStates.h).
namespace mealkit::asset {

inline constexpr const char* kMotionTable = "tables/motion.table"; // relative to assets

MEALKIT_STRUCT(RootMotionRow) {
    MEALKIT_FIELD(std::string, model, {}, "Model with the clip (under assets, models/characters/x.glb)");
    MEALKIT_FIELD(std::string, clip, {}, "Animation clip");
    MEALKIT_FIELD(std::string, joint, {}, "Joint whose travel moves the character (usually hips or root)");
    MEALKIT_FIELD(f32, speed, 1.0f, "Playback speed");
    MEALKIT_FIELD(f32, scale, 1.0f, "Travel factor (the scale the model is drawn at)");
    MEALKIT_FIELD(bool, vertical, false, "Also moves up and down, instead of gravity");
};

// Travel since the start in whole millimeters, x right, y up, z forward of the character
struct RootStep {
    i32 x = 0, y = 0, z = 0;
    bool operator==(const RootStep&) const = default;
};

struct RootMotion {
    std::string id;           // row name
    std::vector<RootStep> at; // travel after n ticks; at[0] = 0
    bool vertical = false;
    u32 tickRate = 30;        // the ticks it was made for

    u32 ticks() const { return at.empty() ? 0u : static_cast<u32>(at.size()) - 1; }
    RootStep travel() const { return at.empty() ? RootStep{} : at.back(); }
    // World velocity (m/s) that makes tick `tick` (0 = the first) of the motion for a character facing `forward` (horizontal unit vector).
    // Zero past the end. y only with vertical
    Vec3 velocity(u32 tick, Vec3 forward) const;
};

// The curve of one clip. Empty when the joint is missing. Same input gives the same numbers on every PC (integer ticks, arithmetic only)
RootMotion bakeRootMotion(const Skeleton& skeleton, const AnimationClip& clip, i32 joint, f32 speed, f32 scale, bool vertical, u32 tickRate);

class ModelCache;

class RootMotions {
public:
    // Curves of every row, for the process tick rate. A row whose model, clip or joint is missing has no ticks (logged)
    void build(const sim::Table<RootMotionRow>& table, ModelCache& models);
    // Reads the table file (relative to assets). False if missing
    bool load(ModelCache& models, const char* table = kMotionTable);
    // nullptr when no row has the name
    const RootMotion* find(std::string_view id) const;
    const std::vector<RootMotion>& all() const { return m_motions; }
    void hash(Hasher& hasher) const;

private:
    std::vector<RootMotion> m_motions;
};

} // namespace mealkit::asset
