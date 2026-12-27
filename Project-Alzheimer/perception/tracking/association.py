"""Deciding which detections belong to which object.

Two distinct questions, and the geometry already built answers the harder one.

**Which existing track does this detection belong to?** Every track carries a
world position, so it can be *projected* into each camera and compared against
that camera's detections in pixels. Cheap, and it uses the calibration rather
than duplicating it.

**Which detections in different cameras are the same physical object?** This is
the question that makes multi-camera tracking hard in general, and it usually
gets answered with epipolar distance plus appearance. Here there is something
stronger available: triangulate the candidate pair and look at how well the
rays actually agree. Two cameras seeing the same pair of glasses produce rays
that pass within about 8 mm of each other; two cameras seeing *different*
glasses usually produce rays that miss by tens of centimetres -- which matters,
because at 17 px per object the appearance signal is nearly absent (spec §7).

*Usually* is the honest word, and it was measured: across random pairs of
different objects on the room's surfaces, seen by two different cameras, the
rays met within 5 cm at a plausible point in the room 5.2% of the time. That is
the epipolar ambiguity every two-view system has -- any object lying near the
other camera's line of sight will do -- and without an appearance signal two
views cannot resolve it. Three views can: a third ray passing through the same
coincidental point is not a coincidence. So joining views of an object the
tracker already follows asks for three cameras whenever another object of the
kind is about (see :meth:`~perception.tracking.ObjectTracker.update`); the
clustering of brand-new detections below still accepts two, and carries that
risk when two objects of one kind are in view.

Fusing two different objects into one track is the specific failure this must
not make: the estimator would return a confident position somewhere in between,
where nothing is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..detection.base import Detection
from ..geometry.camera import Camera
from ..geometry.errors import GeometryError
from ..geometry.triangulation import triangulate_observations

# Pixel radius within which a detection may be claimed by a track, before the
# object's own size is added. Generous, because the gate's job is to exclude
# the obviously-unrelated, and because everything inside it still competes on
# cost rather than being accepted outright.
DEFAULT_GATE_PX = 60.0

# How much appearance can shift a match, as a fraction of the gate. Deliberately
# small: for the object sizes in this room the embedding is weak evidence, and
# letting it override clear geometric disagreement would swap the identities of
# two similar objects sitting near each other.
DEFAULT_APPEARANCE_WEIGHT = 0.3

# Rays from cameras seeing the same object should very nearly meet. This is the
# threshold on their RMS miss distance for calling two detections the same
# object, and it is measured rather than guessed: across the synthetic room
# under realistic detector noise, two cameras viewing the *same* object agree
# to a median of 0.34 cm and a 90th percentile of 1.05 cm.
#
# 5 cm is about five times that 90th percentile -- ample room for noise, while
# still far below the spacing between two objects anyone would describe as
# being in different places. The looser 12 cm this started at cost real
# accuracy: it let unrelated detections merge, which both invented objects and
# dragged genuine positions, and tightening it improved median error from
# 0.47 cm to 0.38 cm while never once splitting a real object into two tracks.
#
# The remaining tail matters less than it looks. Above the 90th percentile the
# figure jumps sharply, but those cases are camera pairs viewing the object
# from nearly the same direction, where the triangulation is ill-conditioned
# and its position untrustworthy anyway. Excluding them is a second reason to
# keep this tight, not a cost of doing so.
DEFAULT_MAX_RAY_RMS_M = 0.05

# Overlap at which a box no track claimed is taken to be a second box of an
# object already claimed in the same image, rather than a second object. Across
# labels the bar is higher: a phone lying on a wallet overlaps it, but rarely
# this much.
DUPLICATE_IOU = 0.5
CROSS_LABEL_DUPLICATE_IOU = 0.7

_INFEASIBLE = 1e6


@dataclass(frozen=True)
class Observation:
    """One camera's view of one object, ready for the estimator."""

    camera: Camera
    detection: Detection

    @property
    def camera_name(self) -> str:
        return self.camera.name


def _match_cost(
    track_position: np.ndarray,
    track_embedding: np.ndarray | None,
    camera: Camera,
    detection: Detection,
    *,
    gate_px: float,
    appearance_weight: float,
) -> float:
    """Cost of claiming ``detection`` for a track at ``track_position``.

    Returns ``_INFEASIBLE`` for anything outside the gate, so an assignment
    solver that is forced to pick it can be detected and the pairing dropped.
    """
    pixel, visible = camera.project_one(track_position)
    if not visible:
        return _INFEASIBLE

    # The gate grows with the object: a 60 px box's centroid moves further in
    # absolute pixels for the same relative error than a 12 px box's does.
    gate = gate_px + 0.5 * detection.apparent_size_px
    distance = float(np.linalg.norm(detection.centroid_px - pixel))
    if distance > gate:
        return _INFEASIBLE

    cost = distance / gate
    similarity = None
    if track_embedding is not None and detection.embedding is not None:
        similarity = float(np.dot(track_embedding, detection.embedding))
    if similarity is not None:
        # Similar appearance pulls the cost down, dissimilar pushes it up,
        # but never past the geometric gate.
        cost -= appearance_weight * similarity
    return float(cost)


def match_to_tracks(
    tracks,
    detections_by_camera: dict[str, list[Detection]],
    cameras: dict[str, Camera],
    *,
    gate_px: float = DEFAULT_GATE_PX,
    appearance_weight: float = DEFAULT_APPEARANCE_WEIGHT,
) -> tuple[dict[str, list[Observation]], dict[str, list[Detection]]]:
    """Assign this frame's detections to existing tracks.

    Solved per camera as a rectangular assignment problem, which is what
    guarantees that two tracks cannot both claim the same detection and that
    the globally cheapest consistent set of pairings wins. A greedy nearest
    match gets this wrong exactly when it matters most -- two similar objects
    close together, where greedy will happily give both tracks the same box.

    Returns ``(matched, leftover)``: observations grouped by track id, and the
    detections no track claimed, grouped by camera.
    """
    matched: dict[str, list[Observation]] = {}
    leftover: dict[str, list[Detection]] = {}

    for camera_name, detections in detections_by_camera.items():
        camera = cameras.get(camera_name)
        if camera is None or not detections:
            leftover[camera_name] = suppress_duplicates(detections)
            continue

        # Label agreement is enforced in the cost matrix rather than here, so
        # that a track competes only for boxes of its own class but still
        # appears in the assignment problem.
        candidates = [track for track in tracks if track.position_world is not None]
        if not candidates:
            leftover[camera_name] = suppress_duplicates(detections)
            continue

        cost = np.full((len(candidates), len(detections)), _INFEASIBLE)
        for i, track in enumerate(candidates):
            embedding = track.mean_embedding
            for j, detection in enumerate(detections):
                if detection.label != track.label:
                    continue
                cost[i, j] = _match_cost(
                    track.position_world, embedding, camera, detection,
                    gate_px=gate_px, appearance_weight=appearance_weight,
                )

        rows, columns = linear_sum_assignment(cost)
        claimed: set[int] = set()
        for i, j in zip(rows, columns):
            if cost[i, j] >= _INFEASIBLE:
                continue
            matched.setdefault(candidates[i].track_id, []).append(
                Observation(camera=camera, detection=detections[j])
            )
            claimed.add(j)

        leftover[camera_name] = suppress_duplicates(
            [detection for j, detection in enumerate(detections) if j not in claimed],
            already=[detections[j] for j in claimed],
        )

    return matched, leftover


def _same_box(a: Detection, b: Detection) -> bool:
    """Whether two boxes in one image are the same object boxed twice.

    Overlap alone misses small objects: a 12 px box shifted by three or four
    pixels overlaps its twin by less than half more often than not, measured.
    So for the same label, centres closer than half the smaller box also count
    -- two separate objects side by side are at least a box apart.
    """
    if a.label != b.label:
        return a.iou(b) >= CROSS_LABEL_DUPLICATE_IOU
    if a.iou(b) >= DUPLICATE_IOU:
        return True
    reach = 0.5 * min(a.apparent_size_px, b.apparent_size_px)
    return float(np.linalg.norm(a.centroid_px - b.centroid_px)) < reach


def suppress_duplicates(detections, already=()) -> list[Detection]:
    """Drop boxes that are a second box of an object already accounted for in the same image.

    Whatever the detector does about duplicates, the tracker must not turn them
    into objects: one camera sees one object once, so a box overlapping one
    already claimed -- or a higher-scoring unclaimed one -- is the same object
    again. Left in, each becomes a ghost track that confirms alongside the real
    one, and an item marked unique in the home then cannot be named at all.
    """
    kept = list(already)
    survivors = []
    for detection in sorted(detections, key=lambda d: -d.score):
        duplicate = any(_same_box(detection, other) for other in kept)
        if not duplicate:
            kept.append(detection)
            survivors.append(detection)
    return survivors


def ray_disagreement(observations: list[Observation], *, min_ray_angle_deg: float = 3.0) -> float:
    """RMS distance, in metres, by which these views' rays miss their common point; ``inf`` if unsolvable."""
    return _cluster_disagreement(list(observations), min_ray_angle_deg=min_ray_angle_deg)


def _cluster_disagreement(cluster: list[Observation], *, min_ray_angle_deg: float) -> float:
    """How badly the rays in a cluster fail to meet, in metres.

    ``inf`` when the geometry cannot support the question at all -- rays too
    close to parallel, or an intersection behind a camera. Refusing is the
    right answer there: a near-parallel pair produces an intersection that can
    be tens of metres out while looking perfectly ordinary.
    """
    if len(cluster) < 2:
        return 0.0
    try:
        estimate = triangulate_observations(
            [(o.camera, o.detection.centroid_px) for o in cluster],
            min_ray_angle_deg=min_ray_angle_deg,
        )
    except (GeometryError, ValueError):
        return float("inf")
    return float(estimate.ray_rms_distance_m)


def cluster_across_cameras(
    leftover: dict[str, list[Detection]],
    cameras: dict[str, Camera],
    *,
    max_ray_rms_m: float = DEFAULT_MAX_RAY_RMS_M,
    min_ray_angle_deg: float = 3.0,
) -> list[list[Observation]]:
    """Group unclaimed detections into candidate new objects.

    Greedy agglomerative clustering on triangulation agreement: repeatedly
    merge the pair of clusters whose rays meet most closely, until no remaining
    merge meets the threshold. Clusters never contain two detections from the
    same camera, since one camera cannot see one object twice.

    Detections that merge with nothing are returned as singletons. They are
    still worth a track -- a single-view fix against the surface model is a
    real answer, just one carrying the support-plane risk -- but the caller
    decides that, not this function.
    """
    clusters: list[list[Observation]] = [
        [Observation(camera=cameras[name], detection=detection)]
        for name, detections in leftover.items()
        if name in cameras
        for detection in detections
    ]

    while True:
        best: tuple[float, int, int] | None = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                if clusters[a][0].detection.label != clusters[b][0].detection.label:
                    continue
                names_a = {o.camera_name for o in clusters[a]}
                if names_a & {o.camera_name for o in clusters[b]}:
                    continue
                disagreement = _cluster_disagreement(
                    clusters[a] + clusters[b], min_ray_angle_deg=min_ray_angle_deg
                )
                if disagreement <= max_ray_rms_m and (best is None or disagreement < best[0]):
                    best = (disagreement, a, b)
        if best is None:
            return clusters
        _, a, b = best
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
