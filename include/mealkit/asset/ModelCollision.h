#pragma once

#include "mealkit/asset/ModelCache.h"
#include "mealkit/physics/PhysicsWorld.h"

#include <cmath>
#include <utility>

// The body of an object with a model, as the model's import settings say (asset/CollisionImport.h). At match start, in scene order:
//   const asset::Model* model = e.model.empty() ? nullptr : models.get(e.model);
//   asset::createModelBody(world.physics, model, e.scale, desc);
// The body's origin is the model's origin, whatever the shape.
namespace mealkit::asset {

// model = nullptr: a box of the object's size. kInvalidBody for a model that collides with nothing (and for a mesh without triangles).
// A triangle mesh can't move: a body that isn't static gets the convex hull instead
inline physics::BodyId createModelBody(physics::PhysicsWorld& world, const Model* model, Vec3 scale, const physics::BodyDesc& desc) {
    if (!model) return world.createBox(scale * 0.5f, desc);
    const ModelCollision& c = model->collision;
    const auto scaled = [&](Vec3 p) { return Vec3{p.x * scale.x, p.y * scale.y, p.z * scale.z}; };
    if (c.kind == CollisionKind::None) return physics::kInvalidBody;
    if (c.kind == CollisionKind::Mesh && desc.motion == physics::Motion::Static && !model->collisionTriangles.empty()) {
        std::vector<Vec3> corners;
        corners.reserve(model->collisionTriangles.size());
        for (const Vec3& p : model->collisionTriangles) corners.push_back(scaled(p));
        if (scale.x * scale.y * scale.z < 0.0f) // mirrored: keep the fronts outside
            for (size_t i = 0; i + 2 < corners.size(); i += 3) std::swap(corners[i + 1], corners[i + 2]);
        return world.createMesh(corners.data(), static_cast<u32>(corners.size() / 3), desc);
    }
    if (c.primitives.empty()) { // Hull, and a mesh that can't be one (skinned, or a moving body)
        std::vector<Vec3> points;
        points.reserve(model->hullPoints.size());
        for (const Vec3& p : model->hullPoints) points.push_back(scaled(p));
        return world.createConvexHull(points.data(), static_cast<u32>(points.size()), desc);
    }
    const Vec3 s{std::fabs(scale.x), std::fabs(scale.y), std::fabs(scale.z)};
    const auto stretched = [&](Vec3 p) { return Vec3{p.x * s.x, p.y * s.y, p.z * s.z}; };
    const bool even = scale.x == scale.y && scale.y == scale.z && scale.x > 0.0f;
    std::vector<physics::ShapePart> parts;
    parts.reserve(c.primitives.size());
    for (const CollisionPrimitive& p : c.primitives) {
        physics::ShapePart part;
        part.position = scaled(p.center);
        const bool turned = p.rotation.x != 0.0f || p.rotation.y != 0.0f || p.rotation.z != 0.0f;
        if (p.type == CollisionPrimitiveType::Sphere) {
            part.type = physics::ShapePartType::Sphere;
            part.radius = p.size.x * std::max({s.x, s.y, s.z});
        } else if (p.type == CollisionPrimitiveType::Capsule) {
            part.type = physics::ShapePartType::Capsule;
            const Vec3 up = stretched(rotate(p.rotation, {0, 1, 0}));
            const f32 along = length(up);
            part.halfHeight = p.size.y * along;
            part.radius = p.size.x * std::max(length(stretched(rotate(p.rotation, {1, 0, 0}))), length(stretched(rotate(p.rotation, {0, 0, 1}))));
            if (turned && along > 1.0e-6f) { // from +y onto the stretched axis, by the shortest way
                const Vec3 to = scaled(rotate(p.rotation, {0, 1, 0})) * (1.0f / along);
                part.rotation = to.y < -0.9999f ? Quat{1.0f, 0.0f, 0.0f, 0.0f} : normalize(Quat{to.z, 0.0f, -to.x, 1.0f + to.y});
            }
        } else if (!turned) {
            part.type = physics::ShapePartType::Box;
            part.halfExtents = stretched(p.size);
        } else if (even) {
            part.type = physics::ShapePartType::Box;
            part.halfExtents = p.size * scale.x;
            part.rotation = p.rotation;
        } else { // a turned box under an uneven scale is no box: the hull of its eight corners
            part.type = physics::ShapePartType::Hull;
            part.position = {};
            for (int i = 0; i < 8; ++i)
                part.points.push_back(scaled(p.center + rotate(p.rotation, {(i & 1) ? p.size.x : -p.size.x, (i & 2) ? p.size.y : -p.size.y,
                                                                            (i & 4) ? p.size.z : -p.size.z})));
        }
        parts.push_back(std::move(part));
    }
    return world.createCompound(parts.data(), static_cast<u32>(parts.size()), desc);
}

} // namespace mealkit::asset
