#pragma once

#include "mealkit/asset/Deform.h"
#include "mealkit/core/Math.h"
#include "mealkit/core/Types.h"

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mealkit::asset {

struct JointPose;
struct Model;

// What a cutscene does besides moving the camera (asset/Cutscene.h describes the file): models that only it shows, objects of the scene it moves, hides and
// animates, and sounds, voice lines, effects and subtitles along its time. View only: the simulation never hears of it, a moved object's body stays where it is.
// Everything here is worked out from the time alone, so a cutscene looks the same from any moment: MkRender shows it with the same rules (tool/CutsceneStage).

struct StageKey {
    f32 at = 0.0f;    // seconds
    Vec3 position;    // world
    Quat rotation;
    f32 scale = 1.0f; // times the object's own size
};
struct StageClip {
    f32 at = 0.0f;
    std::string clip;   // an animation of the model
    bool once = false;  // stays on its last frame; else it goes round
    f32 blend = 0.2f;   // seconds to fade from the clip before
};
struct StageFace {
    f32 at = 0.0f;
    std::string shape;  // a shape key or expression of the model ("happy")
    f32 weight = 1.0f;  // reached kStageFaceSeconds later
};
inline constexpr f32 kStageFaceSeconds = 0.15f;

struct StageObject {
    std::string name;  // actor: its own. Else the scene object's
    std::string model; // actor: what it looks like. Empty: an object of the scene
    bool smooth = true; // curves through the keys; false: straight from one to the next
    std::vector<StageKey> keys; // the lists are by time
    std::vector<StageClip> clips;
    std::vector<StageFace> faces;
    std::vector<std::pair<f32, bool>> shown; // from then on shown or hidden; before the first one it is the other way round

    bool actor() const { return !model.empty(); }
    bool visible(f32 seconds) const;
    // false: it has no keys and stands where the scene has it
    bool place(f32 seconds, StageKey& out) const;
};

struct StageCue {
    enum class Kind : u8 { Sound, Voice, Effect, Subtitle } kind = Kind::Sound;
    f32 at = 0.0f;
    f32 seconds = 0.0f;  // 0: sounds and effects play to their own end. A subtitle always says how long
    std::string name;    // sound event, effect, or the subtitle: a key of the strings, or the text itself
    std::string object;  // where: an actor or an object. Empty: everywhere (an effect: the world's middle). A subtitle: who speaks
};

struct Stage {
    std::vector<StageObject> objects;
    std::vector<StageCue> cues; // by time
    bool hidePlayers = false;   // the game leaves the players' characters out while it plays (camera::Brain::hidesPlayers)

    const StageObject* find(std::string_view name) const;
    bool empty() const { return objects.empty() && cues.empty() && !hidePlayers; }
    f32 length() const; // when the last thing on it is over
};

// A cutscene at a moment, as camera::Brain hands it to whoever draws the frame (render::stageOf(frame))
struct StageFrame {
    std::shared_ptr<const Stage> stage;
    f32 seconds = 0.0f;
    u32 serial = 0; // another number each time a cutscene starts
};

// The pose of a staged model: its clips with their fades. false: no clip has begun, `pose` is the rest pose
bool stagePose(const StageObject& object, const Model& model, f32 seconds, std::vector<JointPose>& pose);
// Its face: the clip's shape keys, the face lines, and for actors a blink now and then and a mouth that moves while a subtitle has them speak
void stageFace(const Stage& stage, const StageObject& object, const Model& model, f32 seconds, std::vector<f32>& weights);

// Degrees about x, y and z, turned in the order z, x, y: the numbers scene tools show
Quat quatFromDegrees(Vec3 degrees);

} // namespace mealkit::asset
