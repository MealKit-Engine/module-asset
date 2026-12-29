#pragma once

#include "mealkit/asset/ModelCache.h"
#include "mealkit/sim/Fracture.h"

// From a model with pieces (Model::pieces) to what the simulation breaks (sim/Fracture.h). At match start, for each model once:
//   if (const asset::Model* model = models.get(entity.model)) shapes.push_back(asset::breakShape(*model));
// The view draws ModelPiece::mesh at a piece's position and rotation, with the scale of the object it came from.
namespace mealkit::asset {

inline sim::BreakShape breakShape(const Model& model) {
    sim::BreakShape shape;
    shape.hull = model.hullPoints;
    shape.pieces.reserve(model.pieces.size());
    for (const ModelPiece& p : model.pieces) shape.pieces.push_back({p.center, p.volume, p.hullPoints});
    return shape;
}

} // namespace mealkit::asset
