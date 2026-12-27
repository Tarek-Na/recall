"""Positional uncertainty -- spec §5's "accuracy figures for the project report".

Two acceptance criteria from §9 live here:

* "Reported uncertainty grows with assumed measurement noise."
* "A multi-camera estimate beats a single-camera one on the same noisy input."

Plus the measurement that §9 asks for without a pass/fail threshold: the error
produced when an object's supporting surface is misidentified.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.errors import GeometryError
from perception.geometry.uncertainty import (
    compare_single_and_multi_view,
    monte_carlo_uncertainty,
    multi_view_uncertainty,
    single_view_uncertainty,
    surface_misidentification_error,
)


def _multi_view_estimator(room, names):
    cameras = [room.cameras[name] for name in names]

    def estimate(pixels):
        from perception.geometry.triangulation import triangulate_rays

        rays = [camera.pixel_to_ray(pixel) for camera, pixel in zip(cameras, pixels)]
        return triangulate_rays(rays).point_world

    return estimate, cameras


class TestUncertaintyGrowsWithNoise:
    """Spec §9: "Reported uncertainty grows with assumed measurement noise"."""

    def test_single_view_uncertainty_grows(self, room):
        camera = room.cameras["cam_sw"]
        floor = room.surface_model["floor"]
        point = np.array([2.5, 2.0, 0.0])
        pixel, visible = camera.project_one(point)
        assert visible

        sigmas = [
            single_view_uncertainty(camera, pixel, floor, noise).sigma_horizontal_m
            for noise in (0.5, 1.0, 2.0, 4.0, 8.0)
        ]
        assert sigmas == sorted(sigmas)
        assert sigmas[0] > 0.0

    def test_uncertainty_scales_linearly_with_pixel_noise(self, room):
        # The estimator is linear in the pixel perturbation for a fixed
        # surface, so doubling the noise must double the reported sigma.
        camera = room.cameras["cam_sw"]
        floor = room.surface_model["floor"]
        pixel, _ = camera.project_one([2.5, 2.0, 0.0])
        one = single_view_uncertainty(camera, pixel, floor, 1.0).sigma_horizontal_m
        four = single_view_uncertainty(camera, pixel, floor, 4.0).sigma_horizontal_m
        assert four / one == pytest.approx(4.0, rel=1e-3)

    def test_multi_view_uncertainty_grows(self, room):
        names = ["cam_sw", "cam_ne"]
        cameras = [room.cameras[name] for name in names]
        point = np.array([2.5, 2.0, 0.75])
        pixels = np.vstack([camera.project_one(point)[0] for camera in cameras])

        sigmas = [
            multi_view_uncertainty(cameras, pixels, noise).sigma_horizontal_m
            for noise in (0.5, 1.0, 2.0, 4.0)
        ]
        assert sigmas == sorted(sigmas)


class TestLinearisedAgreesWithMonteCarlo:
    @pytest.mark.slow
    def test_the_two_methods_agree_in_a_well_conditioned_case(self, room, rng):
        # Agreement is the evidence that the linearisation can be trusted;
        # the report quotes the Monte Carlo numbers and uses this to show the
        # cheap method is consistent with them.
        camera = room.cameras["cam_sw"]
        floor = room.surface_model["floor"]
        point = np.array([2.5, 2.0, 0.0])
        pixel, _ = camera.project_one(point)

        linearised = single_view_uncertainty(camera, pixel, floor, 2.0)
        sampled, _ = monte_carlo_uncertainty(
            lambda pixels: _single_point(camera, pixels, floor),
            pixel.reshape(1, 2),
            2.0,
            samples=4000,
            rng=rng,
        )
        assert sampled.sigma_horizontal_m == pytest.approx(
            linearised.sigma_horizontal_m, rel=0.15
        )


def _single_point(camera, pixels, surface):
    from perception.geometry.surfaces import intersect_ray_with_plane

    ray = camera.pixel_to_ray(np.asarray(pixels).reshape(-1, 2)[0])
    return intersect_ray_with_plane(ray, surface.height_m)[0]


class TestMultiViewBeatsSingleView:
    """Spec §9: "A multi-camera estimate beats a single-camera one on the same
    noisy input."
    """

    @pytest.mark.slow
    def test_multi_view_has_lower_error_at_the_room_centre(self, room, rng):
        cameras = [room.cameras["cam_sw"], room.cameras["cam_ne"]]
        result = compare_single_and_multi_view(
            cameras,
            [2.5, 2.0, 0.75],
            room.surface_model["dining_table"],
            pixel_noise_px=2.0,
            samples=600,
            rng=rng,
        )
        assert result["multi_view"]["median_m"] < result["single_view"]["median_m"]
        assert result["multi_view"]["p95_m"] < result["single_view"]["p95_m"]

    @pytest.mark.slow
    def test_the_advantage_holds_even_with_the_correct_surface_assumed(self, room, rng):
        # The comparison is deliberately generous to the single-view path: it
        # is handed the *right* surface. Multi-view still wins, and that is
        # before the surface-misidentification error below is counted at all.
        for surface_name, uv in (("floor", (0.3, 0.3)), ("kitchen_counter", (0.5, 0.5))):
            point = room.point_on(surface_name, *uv)
            visible = room.visible_from(point)
            if len(visible) < 2:
                continue
            cameras = [room.cameras[name] for name in visible[:2]]
            result = compare_single_and_multi_view(
                cameras,
                point,
                room.surface_model[surface_name],
                pixel_noise_px=2.0,
                samples=400,
                rng=rng,
            )
            assert result["improvement_factor"] > 1.0, surface_name


class TestSurfaceMisidentification:
    """Spec §9's headline measurement: "Expect this to be large."
    """

    def test_assuming_the_floor_for_a_table_object_is_badly_wrong(self, room):
        camera = room.cameras["cam_sw"]
        truth = room.point_on("dining_table", 0.5, 0.5)
        result = surface_misidentification_error(camera, truth, 0.0)
        # A 0.75 m height error on an obliquely mounted corner camera. The
        # spec predicts "easily over a metre"; anything less than half a metre
        # would mean the synthetic room is not reproducing the real problem.
        assert result["horizontal_error_m"] > 0.5

    def test_measured_error_matches_the_closed_form_prediction(self, room):
        camera = room.cameras["cam_sw"]
        truth = room.point_on("dining_table", 0.5, 0.5)
        result = surface_misidentification_error(camera, truth, 0.0)
        assert result["horizontal_error_m"] == pytest.approx(
            result["predicted_error_m"], rel=1e-6
        )

    def test_error_grows_as_the_ray_flattens(self, room):
        # The same height error, seen from a camera with a shallower view of
        # the object, produces a larger horizontal error.
        camera = room.cameras["cam_sw"]
        near = surface_misidentification_error(camera, room.point_on("dining_table", 0.1, 0.1), 0.0)
        far = surface_misidentification_error(camera, room.point_on("kitchen_counter", 0.9, 0.5), 0.0)
        assert far["ray_elevation_deg"] < near["ray_elevation_deg"]
        assert far["horizontal_error_m"] / far["height_error_m"] > (
            near["horizontal_error_m"] / near["height_error_m"]
        )

    def test_zero_height_error_gives_zero_positional_error(self, room):
        camera = room.cameras["cam_sw"]
        truth = room.point_on("dining_table", 0.5, 0.5)
        result = surface_misidentification_error(camera, truth, 0.75)
        assert result["horizontal_error_m"] == pytest.approx(0.0, abs=1e-9)

    def test_invisible_point_raises(self, room):
        camera = room.cameras["cam_sw"]
        with pytest.raises(GeometryError, match="cannot see"):
            surface_misidentification_error(camera, [50.0, 50.0, 0.0], 0.0)


class TestUncertaintyReporting:
    def test_horizontal_radius_is_larger_than_sigma(self, room):
        camera = room.cameras["cam_sw"]
        pixel, _ = camera.project_one([2.5, 2.0, 0.0])
        uncertainty = single_view_uncertainty(camera, pixel, room.surface_model["floor"], 2.0)
        assert uncertainty.horizontal_radius_m(0.95) > uncertainty.sigma_horizontal_m

    def test_anisotropy_is_large_for_a_single_view(self, room):
        # A single view constrains the position across the ray well and along
        # it not at all; the error ellipsoid is a cigar pointed at the camera.
        camera = room.cameras["cam_sw"]
        pixel, _ = camera.project_one([2.5, 2.0, 0.0])
        uncertainty = single_view_uncertainty(camera, pixel, room.surface_model["floor"], 2.0)
        assert uncertainty.anisotropy > 3.0

    def test_probability_outside_the_unit_interval_is_rejected(self, room):
        camera = room.cameras["cam_sw"]
        pixel, _ = camera.project_one([2.5, 2.0, 0.0])
        uncertainty = single_view_uncertainty(camera, pixel, room.surface_model["floor"], 2.0)
        with pytest.raises(ValueError, match="probability"):
            uncertainty.horizontal_radius_m(1.5)

    def test_monte_carlo_reports_how_many_draws_survived(self, room, rng):
        camera = room.cameras["cam_sw"]
        floor = room.surface_model["floor"]
        pixel, _ = camera.project_one([2.5, 2.0, 0.0])
        uncertainty, cloud = monte_carlo_uncertainty(
            lambda pixels: _single_point(camera, pixels, floor),
            pixel.reshape(1, 2),
            2.0,
            samples=300,
            rng=rng,
        )
        assert uncertainty.n_samples == cloud.shape[0]
        assert cloud.shape[0] > 250
