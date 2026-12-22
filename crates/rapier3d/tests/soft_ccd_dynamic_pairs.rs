//! Soft-CCD widens the contact prediction between two dynamic bodies only. Against a fixed trimesh, the
//! widened prediction reached upright faces the body passes over, and the solver stopped the body at
//! the plane of these faces.

use rapier3d::prelude::*;

const DT: f32 = 1.0 / 120.0;
const SPEED: f32 = 28.0;

struct Scene {
    bodies: RigidBodySet,
    colliders: ColliderSet,
}

impl Scene {
    fn new() -> Self {
        Scene {
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
        }
    }

    /// A 1.6 x 0.2 x 4 box at `pos` moving at `vel`, looking one step ahead when `soft_ccd`.
    fn add_box(&mut self, pos: Vector, vel: Vector, soft_ccd: bool) -> RigidBodyHandle {
        let body = RigidBodyBuilder::dynamic()
            .translation(pos)
            .linvel(vel)
            .soft_ccd_prediction(if soft_ccd { vel.length() * DT } else { 0.0 });
        let handle = self.bodies.insert(body);
        self.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.8, 0.1, 2.0).density(800.0),
            handle,
            &mut self.bodies,
        );
        handle
    }

    /// Steps without gravity, and calls `after_step` after every step.
    fn run(&mut self, steps: usize, mut after_step: impl FnMut(&RigidBodySet)) {
        let mut pipeline = PhysicsPipeline::new();
        let mut islands = IslandManager::new();
        let mut broad_phase = DefaultBroadPhase::new();
        let mut narrow_phase = NarrowPhase::new();
        let mut impulse_joints = ImpulseJointSet::new();
        let mut multibody_joints = MultibodyJointSet::new();
        let mut ccd = CCDSolver::new();
        let params = IntegrationParameters {
            dt: DT,
            ..Default::default()
        };
        for _ in 0..steps {
            pipeline.step(
                Vector::ZERO,
                &params,
                &mut islands,
                &mut broad_phase,
                &mut narrow_phase,
                &mut self.bodies,
                &mut self.colliders,
                &mut impulse_joints,
                &mut multibody_joints,
                &mut ccd,
                &(),
                &(),
            );
            after_step(&self.bodies);
        }
    }
}

/// The largest velocity change of a box flying `gap` above a flat trimesh, with an upright sliver
/// (11 mm high, facing the box) hanging from the edge between two of its triangles.
fn fly_over_sliver(soft_ccd: bool, gap: f32, start_z: f32) -> f32 {
    let vertices = vec![
        Vector::new(-0.3, 0.0, 0.0),
        Vector::new(0.3, 0.0, 0.0),
        Vector::new(0.3, 0.0, 4.0),
        Vector::new(-0.3, 0.0, 4.0),
        Vector::new(0.3, 0.0, -4.0),
        Vector::new(-0.3, 0.0, -4.0),
        Vector::new(-0.12, -0.011, 0.0),
        // Far from the box: makes the mesh's AABB overlap the box's.
        Vector::new(20.0, 0.0, 0.0),
        Vector::new(20.0, 2.0, 1.0),
        Vector::new(21.0, 0.0, 1.0),
    ];
    let indices = vec![
        [0, 3, 2],
        [0, 2, 1],
        [0, 1, 4],
        [0, 4, 5],
        [0, 6, 1],
        [7, 8, 9],
    ];
    let mut scene = Scene::new();
    let ground =
        ColliderBuilder::trimesh_with_flags(vertices, indices, TriMeshFlags::FIX_INTERNAL_EDGES)
            .unwrap();
    scene.colliders.insert(ground);
    let vel = Vector::new(0.0, 0.0, -SPEED);
    let handle = scene.add_box(Vector::new(0.0, gap + 0.1, start_z), vel, soft_ccd);
    let mut change = 0.0f32;
    scene.run(12, |bodies| {
        change = change.max((bodies[handle].linvel() - vel).length())
    });
    change
}

#[test]
fn soft_ccd_ignores_fixed_faces_the_body_flies_over() {
    for gap in [0.03, 0.05, 0.12] {
        // Every distance to the sliver the steps can start from.
        for k in 0..24 {
            let start_z = 2.9 + 0.01 * k as f32;
            for soft_ccd in [false, true] {
                let change = fly_over_sliver(soft_ccd, gap, start_z);
                assert_eq!(
                    change, 0.0,
                    "gap {gap}, start {start_z}, soft-CCD {soft_ccd}"
                );
            }
        }
    }
}

/// The deepest overlap of two boxes meeting head-on.
fn deepest_overlap(soft_ccd: bool) -> f32 {
    let mut scene = Scene::new();
    let vel = Vector::new(0.0, 0.0, SPEED);
    let b1 = scene.add_box(Vector::new(0.0, 0.0, -2.33), vel, soft_ccd);
    let b2 = scene.add_box(Vector::new(0.0, 0.0, 2.33), -vel, soft_ccd);
    let mut overlap = 0.0f32;
    scene.run(10, |bodies| {
        let gap = bodies[b2].translation().z - bodies[b1].translation().z - 4.0;
        overlap = overlap.max(-gap);
    });
    overlap
}

#[test]
fn soft_ccd_still_stops_two_dynamic_bodies_before_they_overlap() {
    let (with, without) = (deepest_overlap(true), deepest_overlap(false));
    assert!(with < 0.1, "overlap with soft-CCD: {with} m");
    assert!(without > 1.0, "overlap without soft-CCD: {without} m");
}
