"""The support-plane problem -- spec §5's "most important thing in this document".

Three groups of tests:

* the intersection maths is right,
* degenerate geometry **raises** instead of returning a plausible number,
* ambiguity between candidate surfaces shows up in the confidence rather than
  being resolved silently by a coin flip.

The third group is the one that matters for the person using this system. A
confident wrong location sends someone with dementia searching, failing and
getting distressed, which spec §1 says is worse than no answer at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.camera import Camera, CameraIntrinsics, Ray
from perception.geometry.errors import DegenerateGeometryError, OutOfBoundsError
from perception.geometry.frames import Pose
from perception.geometry.surfaces import (
    SupportSurface,
    SurfaceModel,
    candidate_hits,
    intersect_ray_with_plane,
    intersect_ray_with_surface,
    resolve_pixel,
    support_plane_error_m,
)


class TestPlaneIntersection:
    def test_straight_down_hits_directly_below(self):
        ray = Ray(origin=[2.0, 3.0, 2.6], direction=[0.0, 0.0, -1.0])
        point, distance = intersect_ray_with_plane(ray, 0.0)
        assert np.allclose(point, [2.0, 3.0, 0.0])
        assert distance == pytest.approx(2.6)

    def test_forty_five_degrees_travels_equally_out_and_down(self):
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[1.0, 0.0, -1.0])
        point, _ = intersect_ray_with_plane(ray, 0.0)
        assert np.allclose(point, [1.0, 0.0, 0.0])

    def test_intersection_with_a_raised_plane(self):
        ray = Ray(origin=[0.0, 0.0, 2.0], direction=[1.0, 0.0, -1.0])
        point, _ = intersect_ray_with_plane(ray, 0.75)
        assert np.allclose(point, [1.25, 0.0, 0.75])


class TestDegenerateGeometryRaises:
    """Spec §5: "These must raise, not return a plausible-looking number."
    """

    def test_grazing_ray_raises(self):
        # 2 degrees above horizontal. The arithmetic yields a finite, entirely
        # ordinary-looking coordinate about 29 m away. Returning it would be
        # the exact failure the spec forbids.
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[np.cos(np.radians(2.0)), 0.0,
                                                     -np.sin(np.radians(2.0))])
        with pytest.raises(DegenerateGeometryError, match="elevation"):
            intersect_ray_with_plane(ray, 0.0)

    def test_exactly_horizontal_ray_raises(self):
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[1.0, 0.0, 0.0])
        with pytest.raises(DegenerateGeometryError):
            intersect_ray_with_plane(ray, 0.0)

    def test_plane_behind_the_camera_raises(self):
        # Looking upward, asked for the floor: the intersection is behind the
        # camera at negative t.
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[0.0, 0.0, 1.0])
        with pytest.raises(DegenerateGeometryError, match="behind"):
            intersect_ray_with_plane(ray, 0.0)

    def test_the_error_message_quantifies_the_amplification(self):
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[np.cos(np.radians(3.0)), 0.0,
                                                     -np.sin(np.radians(3.0))])
        with pytest.raises(DegenerateGeometryError) as caught:
            intersect_ray_with_plane(ray, 0.0)
        # 1/tan(3 deg) is about 19; the operator should be told that, not just
        # that something failed.
        assert "19." in str(caught.value)

    def test_threshold_is_configurable_for_deliberate_shallow_use(self):
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[np.cos(np.radians(5.0)), 0.0,
                                                     -np.sin(np.radians(5.0))])
        with pytest.raises(DegenerateGeometryError):
            intersect_ray_with_plane(ray, 0.0)
        point, _ = intersect_ray_with_plane(ray, 0.0, min_elevation_deg=1.0)
        assert np.isfinite(point).all()


class TestBoundedSurfaces:
    def test_hit_inside_the_extent_is_returned(self):
        table = SupportSurface("table", 0.75, (1.0, 3.0), (1.0, 3.0))
        ray = Ray(origin=[2.0, 2.0, 2.6], direction=[0.0, 0.0, -1.0])
        hit = intersect_ray_with_surface(ray, table)
        assert hit.surface.name == "table"
        assert np.allclose(hit.point_world, [2.0, 2.0, 0.75])
        assert hit.margin_m == pytest.approx(1.0)

    def test_hit_outside_the_extent_raises_out_of_bounds(self):
        table = SupportSurface("table", 0.75, (1.0, 3.0), (1.0, 3.0))
        ray = Ray(origin=[5.0, 5.0, 2.6], direction=[0.0, 0.0, -1.0])
        with pytest.raises(OutOfBoundsError, match="outside its extent"):
            intersect_ray_with_surface(ray, table)

    def test_margin_shrinks_towards_the_edge(self):
        table = SupportSurface("table", 0.75, (1.0, 3.0), (1.0, 3.0))
        middle = intersect_ray_with_surface(
            Ray(origin=[2.0, 2.0, 2.6], direction=[0.0, 0.0, -1.0]), table
        )
        edge = intersect_ray_with_surface(
            Ray(origin=[2.95, 2.0, 2.6], direction=[0.0, 0.0, -1.0]), table
        )
        assert edge.margin_m < middle.margin_m
        assert edge.margin_m == pytest.approx(0.05)

    def test_invalid_bounds_are_rejected(self):
        with pytest.raises(ValueError, match="increasing"):
            SupportSurface("bad", 0.0, (3.0, 1.0), (0.0, 1.0))


class TestNearestHitWins:
    """An opaque surface hides whatever is behind it."""

    def test_table_is_chosen_over_the_floor_behind_it(self, room):
        model = room.surface_model
        # Looking down through the middle of the dining table. The ray meets
        # the table top first and the floor 0.75 m further on; the floor point
        # is not visible, so the table must win.
        ray = Ray(origin=[2.0, 1.3, 2.6], direction=[0.0, 0.0, -1.0])
        hits = candidate_hits(ray, model)
        assert hits[0].surface.name == "dining_table"
        assert hits[0].distance_m < hits[1].distance_m
        assert {hit.surface.name for hit in hits} == {"dining_table", "floor"}

    def test_floor_is_chosen_where_there_is_no_furniture(self, room):
        ray = Ray(origin=[4.0, 3.0, 2.6], direction=[0.0, 0.0, -1.0])
        hits = candidate_hits(ray, room.surface_model)
        assert hits[0].surface.name == "floor"

    def test_hits_are_sorted_by_distance(self, room):
        ray = Ray(origin=[2.0, 1.3, 2.6], direction=[0.0, 0.0, -1.0])
        distances = [hit.distance_m for hit in candidate_hits(ray, room.surface_model)]
        assert distances == sorted(distances)


class TestSurfaceModel:
    def test_duplicate_names_are_rejected(self):
        with pytest.raises(ValueError, match="duplicate"):
            SurfaceModel(
                (
                    SupportSurface("floor", 0.0, (0.0, 1.0), (0.0, 1.0)),
                    SupportSurface("floor", 0.5, (0.0, 1.0), (0.0, 1.0)),
                )
            )

    def test_empty_model_is_rejected(self):
        with pytest.raises(ValueError, match="at least one surface"):
            SurfaceModel(())

    def test_lookup_by_name(self, room):
        assert room.surface_model["dining_table"].height_m == pytest.approx(0.75)
        with pytest.raises(KeyError):
            room.surface_model["hammock"]

    def test_round_trip_through_a_dict(self, room):
        restored = SurfaceModel.from_dict(room.surface_model.to_dict())
        assert [s.name for s in restored] == [s.name for s in room.surface_model]
        assert restored["kitchen_counter"].height_m == pytest.approx(0.92)


class TestConfidenceReflectsAmbiguity:
    """Spec §5.2: ambiguity "must be visible in the output confidence"."""

    def test_middle_of_a_table_is_confident(self, room):
        camera = room.cameras["cam_sw"]
        point = room.point_on("dining_table", 0.5, 0.5)
        pixel, visible = camera.project_one(point)
        assert visible
        estimate = resolve_pixel(camera, pixel, room.surface_model, pixel_noise_px=2.0)
        assert estimate.surface.name == "dining_table"
        assert estimate.surface_agreement == pytest.approx(1.0)
        assert estimate.confidence > 0.9
        assert not estimate.is_ambiguous

    def test_table_edge_is_not_confident(self, room):
        # Right on the table's edge, a couple of pixels of detector noise
        # flips the answer between the table top and the floor beyond it.
        # The estimate is still produced -- but it must not claim certainty.
        camera = room.cameras["cam_sw"]
        edge_point = room.point_on("dining_table", 1.0, 0.5)
        pixel, visible = camera.project_one(edge_point)
        assert visible
        estimate = resolve_pixel(
            camera, pixel, room.surface_model, pixel_noise_px=3.0, samples=200
        )
        assert estimate.surface_agreement < 0.95
        assert estimate.is_ambiguous
        assert estimate.confidence < 0.9

    def test_edge_is_less_confident_than_the_middle(self, room):
        camera = room.cameras["cam_sw"]
        middle = resolve_pixel(
            camera,
            camera.project_one(room.point_on("dining_table", 0.5, 0.5))[0],
            room.surface_model,
            pixel_noise_px=3.0,
            samples=200,
        )
        edge = resolve_pixel(
            camera,
            camera.project_one(room.point_on("dining_table", 1.0, 0.5))[0],
            room.surface_model,
            pixel_noise_px=3.0,
            samples=200,
        )
        assert edge.confidence < middle.confidence

    def test_alternatives_name_the_other_candidate(self, room):
        camera = room.cameras["cam_sw"]
        pixel, _ = camera.project_one(room.point_on("dining_table", 0.5, 0.5))
        estimate = resolve_pixel(camera, pixel, room.surface_model)
        assert [hit.surface.name for hit in estimate.alternatives] == ["floor"]

    def test_ambiguity_spread_reports_the_cost_of_being_wrong(self, room):
        # This is the number the report uses to justify overlapping coverage:
        # how far away the answer would land on the runner-up surface.
        camera = room.cameras["cam_sw"]
        pixel, _ = camera.project_one(room.point_on("dining_table", 0.5, 0.5))
        estimate = resolve_pixel(camera, pixel, room.surface_model)
        assert estimate.ambiguity_spread_m > 0.5

    def test_more_pixel_noise_lowers_confidence(self, room):
        camera = room.cameras["cam_sw"]
        pixel, _ = camera.project_one(room.point_on("floor", 0.5, 0.5))
        quiet = resolve_pixel(camera, pixel, room.surface_model, pixel_noise_px=1.0, samples=200)
        noisy = resolve_pixel(camera, pixel, room.surface_model, pixel_noise_px=15.0, samples=200)
        assert noisy.confidence < quiet.confidence

    def test_no_explaining_surface_raises(self, room):
        # Aimed at the ceiling: no surface in the model can account for it.
        camera = room.cameras["cam_sw"]
        upward = Camera(
            "upward",
            camera.intrinsics,
            Pose.look_at(camera.position_world, camera.position_world + np.array([1.0, 1.0, 0.5])),
        )
        with pytest.raises(DegenerateGeometryError, match="no surface"):
            resolve_pixel(
                upward,
                [upward.intrinsics.cx, upward.intrinsics.cy],
                room.surface_model,
            )

    def test_zero_noise_gives_the_bare_geometric_answer(self, room):
        camera = room.cameras["cam_sw"]
        truth = room.point_on("dining_table", 0.5, 0.5)
        pixel, _ = camera.project_one(truth)
        estimate = resolve_pixel(camera, pixel, room.surface_model, pixel_noise_px=0.0)
        assert estimate.jitter_spread_m == pytest.approx(0.0)
        assert np.linalg.norm(estimate.point_world - truth) < 1e-6


class TestSupportPlaneErrorFormula:
    """The spec's ``height_error / tan(theta)``, checked directly."""

    @pytest.mark.parametrize(
        "elevation_deg, expected_multiplier",
        [(45.0, 1.0), (30.0, 1.7320508), (15.0, 3.7320508), (10.0, 5.6712818)],
    )
    def test_known_multipliers(self, elevation_deg, expected_multiplier):
        assert support_plane_error_m(1.0, elevation_deg) == pytest.approx(
            expected_multiplier, rel=1e-6
        )

    def test_the_spec_worked_example(self):
        # Spec §5: an object on a 0.75 m table assumed to be on the floor
        # lands roughly 0.75/tan(theta) away. At 20 degrees that is over 2 m.
        assert support_plane_error_m(0.75, 20.0) == pytest.approx(2.0607, abs=1e-3)

    def test_horizontal_ray_is_infinite(self):
        assert support_plane_error_m(0.75, 0.0) == float("inf")
