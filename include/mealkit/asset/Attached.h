#pragma once

#include "mealkit/asset/Animation.h"
#include "mealkit/asset/CollisionImport.h"
#include "mealkit/asset/MeshData.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

// Particle effects, weapon trails and held models that stay at a model's attach points, declared next to the model ("<model>.import", no code):
//   attach blade_base 0 0.1 0 0 0 0 hand.R
//   attach blade_tip 0 1.1 0 0 0 0 hand.R
//   trail blade_base blade_tip 0.25 #9FE8FF add on SwordOn off SwordOff
//   effect sword_glow blade_tip on SwordOn off SwordOff
//   effect torch blade_tip                               <- no "on": always
//   attach grip 0 0 0 0 0 0 hand.R
//   hold models/weapons/sword.glb grip                   <- or on Draw off Sheathe stay
// The events are the animation state table's (assets/animation/<set>.anim, "event 0.2 SwordOn"). They play from deform() (asset/Deform.h), so wherever
// a model is drawn with its DeformState: render::addDeformed, addModel with DeformStates, SceneDraw with options.deforms. For the events, give that
// call the character's AnimInstance. View only, by view time: nothing of it is in the simulation, its hash or a replay.
namespace mealkit::asset {

struct Model;
struct AnimInstance;
struct DeformState;
class ModelCache;

// A place on a model as the palette moves it
struct AttachedPlace {
    i32 joint = -1; // -1: the model itself (no skeleton)
    Vec3 at;        // model space, in the bind pose
    Vec3 x{1, 0, 0}, y{0, 1, 0}; // its axes there
};
struct AttachedEffect {
    ImportEffect line;
    AttachedPlace place, tip; // tip: a trail's other edge
    ModelCache* models = nullptr; // where a held model comes from (the cache that loaded this one)
};
// Finds the lines' attach points and joints. What can't be found is left out and said in problems (English)
std::vector<AttachedEffect> linkEffects(const std::vector<ImportEffect>& lines, const std::vector<AttachPoint>& points, const Skeleton& skeleton,
                                        std::vector<std::string>& problems);

// Plays particle effects for deform(). The game and the editor provide one (core/Services.h: services::provide<EffectSink>, game::AttachedEffects);
// without one only trails are drawn
class EffectSink {
public:
    virtual ~EffectSink() = default;
    // Every frame while the effect is on. A new id starts one; an id that is not held any more stops (its particles fade)
    virtual void hold(u64 id, const std::string& effect, Vec3 position, Quat rotation) = 0;
    virtual u32 picture(const std::string& file) = 0; // a trail's picture (relative to assets) as the renderer's texture index, ~0: none
};

// A trail's edges at one moment, in the world
struct TrailPoint {
    Vec3 base, tip;
    f64 at = 0.0;     // view seconds
    bool first = false; // not joined to the one before
};
inline constexpr u32 kMaxTrailPoints = 128; // per trail, the oldest go first

// What plays on one drawn model, kept between frames (DeformState::attached)
struct AttachedState {
    struct Line {
        bool on = false;
        u32 order = 0; // AnimInstance's, when it was switched on
        u32 picture = ~0u;
        std::vector<TrailPoint> points; // oldest first
        // A held model: null while it is off, still loading or can't be read. Its place in the world, and what moves on it (made by render::addDeformed)
        const Model* held = nullptr;
        Vec3 position;
        Quat rotation;
        std::shared_ptr<DeformState> deform;
    };
    std::vector<Line> lines; // one per Model::effects
    u64 id = 0;
};
struct AttachedInput {
    const std::vector<BoneMatrix>* palette = nullptr; // as drawn; null or empty: the bind pose
    const AnimInstance* anim = nullptr;               // null: only the lines without "on"
    Vec3 position;
    Quat rotation;
    Vec3 scale{1, 1, 1};
    f64 seconds = 0.0;
    bool moved = true; // time has passed since the last update
};
void updateAttached(const std::vector<AttachedEffect>& effects, AttachedState& state, const AttachedInput& in);
// Whether a line is on for that character, and since which order
bool effectOn(const ImportEffect& line, const AnimInstance* anim, u32& order);
// Where a place is now, in the world
void attachedPlace(const AttachedPlace& place, const AttachedInput& in, Vec3& position, Quat& rotation);

} // namespace mealkit::asset
