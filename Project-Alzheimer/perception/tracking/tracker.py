"""Detections in, tracked objects out -- spec §7.

This is the layer that turns "some boxes appeared in some cameras" into "object
`track_0003`, which is probably the reading glasses, is on the dining table".

How long to wait before believing something is gone
---------------------------------------------------
Spec §7 says not to declare an object gone the first time a frame misses it.
The obvious implementation -- wait N frames -- hides a dependency that turns
out to dominate everything: N is a function of the detector's recall, and this
project's recall is *low*.

If each frame independently finds the object with probability ``r``, then ``k``
consecutive misses have probability ``(1 - r)^k``, so believing absence at
confidence ``c`` needs

    k = log(1 - c) / log(1 - r)

frames. That is :func:`frames_for_confident_absence`, and the numbers it gives
are the argument for measuring recall before tuning a tracker:

These are OWLv2 B/16's recalls, measured per item against human labels
(``DetectorProfile.measured_per_item``, from
``experiments/colab/open_vocab_lvis.py``), read against this room's geometry:

=============================  ======  ======  ==========================
object                         size    recall  frames before 99% confident
=============================  ======  ======  ==========================
glasses at 2 m                 38 px   0.77    3.2
glasses at 3 m                 25 px   0.73    3.5
glasses at 4.5 m               17 px   0.51    6.4
remote at 3 m                  29 px   0.44    7.8
phone at 3 m                   27 px   0.31    12.4
wallet at 3 m                  20 px   0.06    79
keys at 3 m                    14 px   0.03    153
=============================  ======  ======  ==========================

A tracker tuned for the glasses and deployed against the phone declares it
missing while it sits in plain view. Tuned for the keys, it would take minutes
of real time to notice a genuine removal -- which is the honest way of saying
that keys at this range are not trackable by this detector at all.

Note how far the numbers move across one room. The same pair of glasses needs 3
frames of absence to be believed at 2 m and 6 at 4.5 m, purely because of how
many pixels it occupies; at 3 m a phone needs three and a half times as many as
the glasses. Detector recall is not a property of the model alone. It belongs
to the model, the item and the camera placement together, and it sets the
responsiveness of everything built on top.

The same table for DETR-R50, the model these figures replaced, had glasses at
4.5 m needing 24 frames -- and DETR-R50 cannot name glasses in the first place.

Believing absence, per object
-----------------------------
The table is per camera. What decides whether a sweep finds an object is
every camera that can see it: four cameras that each find a phone 31% of the
time find it in 77% of sweeps. And the same wallet, found by each camera 6% of
the time, is found in barely one sweep in five -- where a fixed fifteen seconds
of misses is a coin toss. Measured in the simulation with the old fixed rule, a
wallet sitting still in view for an hour was declared gone 51 times.

So a confirmed track is lost only after as many consecutive misses as its *own*
detection rate says are needed for ``absence_confidence``: the rate over its
recent watched frames, before the current run of misses, taken at the cautious
end of a Wilson interval (:meth:`Track.detection_rate_lower_bound`). A pair of
glasses found in nine sweeps out of ten needs a handful; the wallet needs
tens, capped at ``max_misses_for_absence``; and ``lost_after_s`` stays as a
floor in time.

**The arithmetic assumes each sweep is an independent chance, and a real
detector breaks that.** Looking at an unchanged scene, it tends to miss the
same object in the same way frame after frame -- a glint, an angle, a threshold
it sits just under -- so runs of misses are longer than independent draws
predict, and the object is called gone sooner than the confidence says. Using
the track's measured rate rather than a benchmark figure helps, because that
rate already includes whatever this camera, angle and lighting do; it does not
make the misses independent. People walking past are what break the runs up in
a lived-in room. It was measured for OWLv2 B/16 by showing it the same
photograph with camera-like perturbations (``experiments/colab/miss_persistence.py``):
two looks at one item agree with a latent correlation of 0.96, about a minute
of persistence; in the simulation (``experiments/correlated_misses.py``) that
makes a still phone "gone" some 15 times an hour.

So the misses the confidence arithmetic asks for must also be spread over
time: ``TrackerConfig.detector_miss_correlation_s`` each, which the pipeline
takes from the detector's own ``miss_correlation_s``. A run of misses is then
judged against the detection rate as it stood when the run began
(:meth:`Track.detection_rate_lower_bound`), since a run that long pushes the
earlier hits out of the look window. The price is a later report when an
object really is taken -- minutes, for a poorly detected one -- during which
the answer is where it was last seen, and when. How the correlation decays over
hours is still unmeasured; recorded video of the real room would settle it.

A camera that did not look
--------------------------
All of the above assumes every miss was a real attempt. In a live installation
it often is not: a Wi-Fi stream freezes, a camera fails its drift check, the
detector throws on one frame. A frame that was never examined finds nothing,
and if it counted as a miss, every object in that camera's view would be
declared gone a few seconds into the outage -- and would reappear, as new
arrivals, when the stream came back.

So :meth:`ObjectTracker.update` is told which cameras actually looked, and a
confirmed track counts a miss only when one of them had its position in view.
Otherwise the frame is *unwatched*: the absence clock stops, and the track
stays exactly as it was. It is not reported gone, and -- just as important --
it is not re-confirmed either; :attr:`~perception.tracking.track.Track.last_watched`
falls behind and the pipeline stops vouching for it, so the person is told
where it was last seen and when, which is all anyone knows.

A camera that looked and could not see
--------------------------------------
"In view" starts with the field of view, but a person standing at the table
hides what is on it, and a camera that looked straight at their back learned
nothing about the glasses. Counted as a miss, ordinary comings and goings
declared objects gone that never moved.

So a detector may report people, as anonymous boxes labelled with one of
``TrackerConfig.occluder_labels``. Those boxes never become tracks; they only
take a camera out of ``_watched`` for any track whose position falls inside
one, and keep doing so for ``occluder_hold_s`` after the detector last drew
it, because a person detector misses people now and then and a person does
not vanish between frames. A box says nothing about depth -- the object might be in front of the
person, not behind -- so a covered view is always discounted, which errs
towards "last seen", never towards a false "gone". The price is paid when
someone picks the object up: its loss is reported only once they have moved
out of the way, which is measured in ``experiments/people.py``.

A person the detector misses still counts as a camera that looked, and so
does furniture in the way, which is not modelled at all. Both err the way the
tracker always did, towards believing absence, and never towards inventing a
sighting.

Tentative tracks get no such allowance. They have earned no benefit of the
doubt, and a false positive whose position no camera can see would otherwise
never die.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..detection.base import Detection
from ..geometry.camera import Camera
from ..geometry.errors import GeometryError
from ..geometry.estimator import METHOD_SINGLE_VIEW, PositionEstimator, PositionFix
from .association import (
    DEFAULT_APPEARANCE_WEIGHT,
    DEFAULT_GATE_PX,
    DEFAULT_MAX_RAY_RMS_M,
    Observation,
    cluster_across_cameras,
    match_to_tracks,
    ray_disagreement,
)
from .track import Track, TrackState


def frames_for_confident_absence(recall: float, confidence: float = 0.99) -> float:
    """Consecutive missed frames needed before absence is believable.

    See the module docstring. ``inf`` for a detector that never finds the
    object, which is the honest answer: if recall is zero, no number of
    missed frames is evidence of anything.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if recall <= 0.0:
        return float("inf")
    if recall >= 1.0:
        return 1.0
    return math.log(1.0 - confidence) / math.log(1.0 - recall)


def seconds_for_confident_absence(
    recall: float, frame_interval_s: float, confidence: float = 0.99
) -> float:
    """The same figure in seconds, which is what the lifecycle is tuned in.

    Frame counts are the wrong unit for a system whose frame rate is a
    deployment choice: dropping from 2 fps to 0.5 fps to save power must not
    silently change how long an object has to be absent before the person is
    told it is gone.
    """
    return frames_for_confident_absence(recall, confidence) * float(frame_interval_s)


@dataclass(frozen=True)
class RegisteredItem:
    """A specific object the person owns, with a reference appearance.

    ``embedding`` is what makes *their* glasses distinguishable from any
    glasses. Without one, tracks of this label can never be bound to it, which
    is the correct behaviour rather than a limitation.
    """

    item_id: str
    label: str
    embedding: np.ndarray | None = None
    unique_in_home: bool = False
    """The installer's statement that the home holds no other object of this kind.

    It lets a track be bound without an appearance signal -- the only way a
    detector that produces no embeddings, such as OWLv2, can answer for a
    specific item at all. It is a statement, not evidence, and is off by
    default: a visitor's phone on the table would be reported as the person's.
    The tracker still refuses when the evidence contradicts it, i.e. when two
    objects of the kind are visible at once.
    """

    size_m: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.embedding is not None:
            embedding = np.asarray(self.embedding, dtype=float).reshape(-1)
            norm = float(np.linalg.norm(embedding))
            if norm > 0:
                embedding = embedding / norm
            embedding.flags.writeable = False
            object.__setattr__(self, "embedding", embedding)


@dataclass
class TrackerConfig:
    """Thresholds, all in one place so an installation can be retuned.

    The lifecycle values assume roughly one frame per second and a detector
    with middling recall on these objects. For a real detector, derive
    ``lost_after_s`` from its measured recall with
    :func:`seconds_for_confident_absence` rather than keeping this default.
    """

    min_hits_to_confirm: int = 3
    """Detections before a corroborated track is believed.

    Applies once two or more cameras have agreed on the object in a single
    frame, which is strong evidence on its own -- see
    :attr:`~perception.tracking.track.Track.max_cameras_seen`.
    """
    min_hits_to_confirm_single_view: int = 10
    """Detections before an *uncorroborated* track is believed.

    Much higher, because a detection only ever seen by one camera is the shape
    a false positive has. At a realistic false-positive rate this threshold is
    the difference between one confirmed object and nine: spurious boxes land
    somewhere new each frame, so while a few will fall inside a gate by chance
    and collect two or three hits, none survives ten.

    It is a threshold rather than a prohibition because a room may genuinely
    have single-camera corners, and an object there is still worth tracking --
    it just has to earn it over more frames.
    """
    max_tentative_misses: int = 2
    """Misses that kill an unconfirmed track. Short, so false positives die fast."""
    absence_confidence: float = 0.99
    """How sure the tracker must be that a confirmed object has gone, not merely been missed.

    Turned into a number of consecutive misses from the track's *own* recent
    detection rate -- see "Believing absence, per object" in the module docstring.
    """
    max_misses_for_absence: int = 60
    """Upper limit on those misses, so an object found only now and then can still be called gone."""
    detector_miss_correlation_s: float = 0.0
    """How long the detector's misses on an unchanged scene persist, in seconds.

    The misses ``absence_confidence`` asks for are counted as independent
    chances, and a real detector's are not: looking at the same scene, it
    misses the same object the same way sweep after sweep. So each of those
    misses must also be this far apart in time -- absence is believed only
    after ``misses_for_absence x detector_miss_correlation_s`` seconds of
    looking. 0 is the old rule. See "Believing absence, per object".
    """
    lost_after_s: float = 15.0
    """Looked for without success this long and a confirmed track is no longer 'visible'.

    Time spent looked *for*, not merely unseen -- see "A camera that did not
    look" in the module docstring.
    """
    forget_after_s: float = 1800.0
    """Looked for without success this long and the track is dropped entirely.

    Long, deliberately. A track that is forgotten loses its identity binding,
    so an object that reappears after a short absence should rejoin its old
    track rather than start a new unidentified one.
    """

    label_conflict_radius_m: float = 0.3
    """Tracks of different labels this close may be one object under two names.

    Measured in the simulation with one phone box in five labelled "remote": a
    confirmed remote track formed on the phone. The radius is generous because
    a mislabelled box resolves through the same pixels as the real one, but a
    single-view track of it can still land a little way off.
    """
    label_dominance: float = 2.0
    """How many times the detections a rival needs before a track is set aside as its mislabelling.

    Below that, and above its reciprocal, the two are contested: both stay,
    neither is bound to an item by ``unique_in_home``.

    The cost is deliberate: a real keyring lying on a wallet that is found far
    more often is set aside too, and asked for, the keys come back "not seen"
    rather than being reported somewhere wrong.
    """

    same_object_radius_m: float = 0.10
    """Two tracks of one label closer than this are one object, and are merged.

    Whatever doubled it -- a duplicate box the detection-level check missed, a
    second view that founded its own track -- two confirmed "phones" two
    centimetres apart block an item marked unique in the home from being named
    at all. Measured with duplicated boxes, such ghosts sat a median 2 cm and at
    most 7 cm from the real track. The price: two identical objects genuinely
    touching are reported as one.
    """
    confirmation_ray_distance_m: float = 0.05
    """How close one camera's ray must pass to a triangulated track to count as seeing it there.

    A genuine detection's ray passes within about a centimetre at room
    distances. At 10 cm, random boxes under a flood of false alarms confirmed
    tracks of their own; 5 cm, the same limit rays from different cameras must
    meet within, does not let them.
    """

    occluder_labels: tuple[str, ...] = ("person",)
    """Detector labels for things that stand in the way, never items.

    Their boxes are not tracked; a camera whose view of a track falls inside
    one did not see it, and is not counted as having looked. Anonymous by
    design: a box, never who is in it.
    """
    occluder_margin_px: float = 10.0
    """How far outside an occluder's box a track still counts as covered.

    About half the box of a typical item at these distances (20-40 px), so an
    object half hidden at the edge of a person is discounted too. Not tuned,
    and the simulation cannot tune it: the mock hides an object only when the
    line to its centre is blocked, so 0 px and 10 px measured the same
    (``experiments/people.py``). Partial occlusion needs real video.
    """
    occluder_hold_s: float = 6.0
    """How long a camera's person box keeps covering its view after the detector last drew it.

    People do not vanish between frames, but person boxes do. Measured with
    each camera missing the person one frame in twenty, a seated person's
    glasses were declared gone within about a minute: with four cameras, one
    sweep in five had a camera with no box, and each such sweep was a miss.
    Six seconds is three sweeps at 2 s; a camera missing a person three times
    running at 80% recall happens under 1% of the time. The price: once a
    person really has moved away, that spot stays discounted this long longer.
    """

    gate_px: float = DEFAULT_GATE_PX
    appearance_weight: float = DEFAULT_APPEARANCE_WEIGHT
    max_ray_rms_m: float = DEFAULT_MAX_RAY_RMS_M

    min_identity_similarity: float = 0.55
    """Appearance similarity below which no binding is made at all."""
    min_identity_margin: float = 0.02
    """Floor on how far the best candidate must beat the runner-up.

    This is the guard spec §7 actually asks for. Two similar objects produce
    two high similarities, and binding to the higher one is a coin flip
    presented as a fact. Requiring a margin means ambiguity leaves the track
    unidentified, which is the outcome the spec prefers.

    It is only a floor, because the margin that matters is not a constant --
    see :attr:`identity_margin_sigmas`. A track with thirty clean observations
    of a 32 px object knows its own appearance far better than one with three
    noisy glimpses of a 17 px object, and demanding the same separation of both
    is wrong in whichever direction it is set.
    """
    min_identity_observations: int = 5
    """Frames of appearance evidence before any binding is considered.

    The defence against the one failure a margin test structurally cannot see.
    A margin asks whether the observations *disagree*; with three noisy crops
    of two objects that are 90% alike, they can agree closely with one another
    and still average out nearer the wrong item. The error is in the mean, so
    no amount of spread-checking finds it -- only more observations do.
    """
    identity_margin_sigmas: float = 3.0
    """Margin required, in standard errors of the track's own appearance noise.

    The real threshold is ``max(min_identity_margin, sigmas x standard_error)``,
    so the separation demanded scales with how noisy this track's appearance
    observations actually are.

    Why not a constant, measured at decoy similarity 0.9. A fixed 0.12 margin
    gave no wrong bindings but identified only 18% of tracks correctly when
    evidence was plentiful. Dropping it to a fixed 0.06 identified 98%
    correctly but produced 6% *wrong* bindings once evidence was scarce.
    Neither setting is right, because the right separation is not the same
    quantity in the two situations.

    Scaling by the noise, together with ``min_identity_observations``, gave
    96% correct under plentiful evidence and **no wrong bindings in any
    condition tested** -- including ones where both fixed thresholds failed in
    one direction or the other.
    """

    min_size_fraction: float = 0.70
    """Minimum largest view as a fraction of the item's diagonal.

    In 40 simulated scenes at three image qualities, a real item's largest
    view was never below 0.78 of its diagonal. A lunch box and a toy box
    mistaken for a suitcase never exceeded 0.46 and 0.66 respectively.
    Chosen on those scenes, simulation only. An item every camera sees only
    partly may be set aside, costing an answer but never giving a wrong one.
    """


@dataclass
class ObjectTracker:
    """Maintains object identity over time across several cameras."""

    estimator: PositionEstimator
    config: TrackerConfig = field(default_factory=TrackerConfig)
    id_prefix: str = "track"
    """Start of every track id. Give each run its own when ids outlive the process.

    Ids are numbered from 1 each time a tracker is made, and storage keys
    unidentified sightings by track id -- so a server that restarts and calls a
    new object ``track_0003`` would otherwise merge it with yesterday's
    ``track_0003``, and yesterday's sighting would silently drop out of every
    answer.
    """

    _tracks: list[Track] = field(default_factory=list, repr=False)
    _items: dict[str, RegisteredItem] = field(default_factory=dict, repr=False)
    _dismissals: list = field(default_factory=list, repr=False)
    _occluders: dict = field(default_factory=dict, repr=False)
    """Camera -> [(timestamp, box)]: person boxes still within ``occluder_hold_s``."""
    _next_id: int = field(default=1, repr=False)

    @property
    def cameras(self) -> dict[str, Camera]:
        return self.estimator.cameras

    @property
    def tracks(self) -> list[Track]:
        """Every live track, including tentative ones."""
        return list(self._tracks)

    @property
    def reportable_tracks(self) -> list[Track]:
        """Tracks downstream layers should act on: confirmed or recently lost."""
        return [track for track in self._tracks if track.is_reportable]

    def register_item(self, item_id: str, label: str, embedding=None, *,
                      unique_in_home: bool = False,
                      size_m: tuple[float, float, float] | None = None) -> None:
        """Tell the tracker about an object the person owns.

        ``unique_in_home`` is honoured only while this is the sole registered
        item of its label; two registered phones cannot both be the only one.
        """
        self._items[item_id] = RegisteredItem(item_id, label, embedding, unique_in_home, size_m)

    def set_dismissals(self, dismissals) -> None:
        """Spots where a person has said an object of a kind is not one.

        Each needs ``covers(label, point) -> bool``, as
        :class:`~perception.storage.Dismissal` has. A track inside one is marked
        dismissed from the next update -- unless its identity rests on
        appearance, which is evidence about the object itself, where a
        dismissal only answers for the detector's say-so.
        """
        self._dismissals = list(dismissals)
        self._apply_dismissals()

    def _apply_dismissals(self) -> None:
        for track in self._tracks:
            dismissed = track.identity_basis != "appearance" and any(
                dismissal.covers(track.label, track.position_world) for dismissal in self._dismissals
            )
            if dismissed and not track.dismissed and track.identity_basis == "unique_in_home":
                track.item_id, track.identity_basis = None, None
            track.dismissed = dismissed

    def _apply_label_conflicts(self) -> None:
        """Set aside tracks that are another, better-evidenced object under the wrong name."""
        placed = [track for track in self._tracks
                  if track.state in (TrackState.CONFIRMED, TrackState.LOST) and track.position_world is not None]
        radius, dominance = self.config.label_conflict_radius_m, self.config.label_dominance
        for track in self._tracks:
            rivals = [] if track not in placed or track.identity_basis == "appearance" else [
                rival for rival in placed
                if rival.label != track.label and rival.state is TrackState.CONFIRMED
                and float(np.linalg.norm(rival.position_world - track.position_world)) <= radius
            ]
            mine = max(track.observation_count, 1)
            outvoted = any(rival.observation_count >= dominance * mine for rival in rivals)
            contested = not outvoted and any(rival.observation_count * dominance > mine for rival in rivals)
            if (outvoted or contested) and track.identity_basis == "unique_in_home":
                track.item_id, track.identity_basis = None, None
            track.outvoted, track.label_contested = outvoted, contested

    def track_for_item(self, item_id: str) -> Track | None:
        """The track currently bound to a registered item, if any.

        A confirmed track outranks a lost one, and among equals the most
        recently seen wins -- so an object that has been picked up and put down
        elsewhere answers from where it is now, not from where it used to be.
        """
        candidates = [
            track
            for track in self._tracks
            if track.item_id == item_id and track.is_reportable
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda t: (t.state is TrackState.CONFIRMED, t.last_seen),
        )

    # -- the main loop ----------------------------------------------------

    def update(self, detections_by_camera: dict[str, list[Detection]], timestamp: float,
               looked=None, changed=None):
        """Fold one frame from every camera into the track set.

        ``looked`` names the cameras whose frames were actually examined, and
        defaults to every camera. Leave a camera out when it had no fresh
        frame, was distrusted, or its detector failed: a camera that did not
        look is not evidence that anything has gone.

        ``changed`` names tracks whose spot no longer looks as it did when they
        were last seen (:class:`~perception.runtime.change.ViewChangeMonitor`).
        A run of misses that all came with a changed spot is believed without
        waiting out ``detector_miss_correlation_s``.

        Returns the reportable tracks after the update.
        """
        looked = set(self.cameras) if looked is None else set(looked)
        changed = set(changed or ())
        unknown = looked - set(self.cameras)
        if unknown:
            raise ValueError(f"unknown cameras in looked: {sorted(unknown)}")
        unlooked = set(detections_by_camera) - looked
        if unlooked:
            raise ValueError(f"detections from cameras that did not look: {sorted(unlooked)}")

        # People are what stands in the way, not what is looked for.
        blockers, hold = self.config.occluder_labels, self.config.occluder_hold_s
        for name, found in detections_by_camera.items():
            self._occluders.setdefault(name, []).extend((timestamp, d.bbox_px) for d in found if d.label in blockers)
        for name in self._occluders:
            self._occluders[name] = [(t, box) for t, box in self._occluders[name] if timestamp - t <= hold]
        occluders = {name: [box for _, box in held] for name, held in self._occluders.items()}
        detections_by_camera = {name: [d for d in found if d.label not in blockers]
                                for name, found in detections_by_camera.items()}

        matched, leftover = match_to_tracks(
            self._tracks,
            detections_by_camera,
            self.cameras,
            gate_px=self.config.gate_px,
            appearance_weight=self.config.appearance_weight,
        )

        matched = self._join_views_of_one_object(matched, leftover)

        for track in self._tracks:
            observations = matched.get(track.track_id)
            if observations:
                track.observation_count += len(observations)
                if any(o.detection.metadata.get("visual_code") for o in observations):
                    current = _mean_embedding(observations)
                    previous = track.mean_embedding
                    if current is None or (previous is not None and not np.array_equal(current, previous)):
                        track.forget_appearance()
            if observations and self._confirms_precise_position(track, observations):
                view = observations[0]
                track.confirm(timestamp, embedding=_mean_embedding(observations),
                              view=(view.camera_name, view.detection.centroid_px))
                _record_view_sizes(track, observations)
                if track.state is TrackState.LOST:
                    track.state = TrackState.CONFIRMED
                continue
            fix = self._estimate(observations) if observations else None
            if fix is None:
                # Either nothing matched, or the geometry refused. Both are
                # "no position this frame", which is a miss rather than a
                # reason to invent one -- provided someone was looking.
                if track.state is TrackState.TENTATIVE or self._watched(track, looked, occluders):
                    track.mark_missed(timestamp, view_changed=track.track_id in changed)
                else:
                    track.mark_unwatched(timestamp)
                continue
            track.update(fix, timestamp, embedding=_mean_embedding(observations))
            _record_view_sizes(track, observations)
            if track.state is TrackState.LOST:
                track.state = TrackState.CONFIRMED

        for cluster in cluster_across_cameras(
            leftover, self.cameras, max_ray_rms_m=self.config.max_ray_rms_m
        ):
            fix = self._estimate(cluster)
            if fix is None:
                continue
            track = Track(
                track_id=f"{self.id_prefix}_{self._next_id:04d}",
                label=cluster[0].detection.label,
                created_at=timestamp,
            )
            self._next_id += 1
            track.observation_count = len(cluster)
            track.update(fix, timestamp, embedding=_mean_embedding(cluster))
            _record_view_sizes(track, cluster)
            self._tracks.append(track)

        self._apply_lifecycle(timestamp)
        self._merge_coincident_tracks()
        self._bind_identities()
        return self.reportable_tracks

    def _merge_coincident_tracks(self) -> None:
        """Fold together tracks of one label sitting in one place. See ``same_object_radius_m``."""
        radius = self.config.same_object_radius_m
        placed = sorted((t for t in self._tracks if t.position_world is not None and not t.dismissed),
                        key=lambda t: (t.item_id is None, t.state is not TrackState.CONFIRMED,
                                       -t.observation_count, t.created_at))
        gone: set[str] = set()
        for index, keep in enumerate(placed):
            if keep.track_id in gone:
                continue
            for other in placed[index + 1:]:
                if (other.track_id not in gone and other.label == keep.label
                        and not (other.item_id and keep.item_id and other.item_id != keep.item_id)
                        and float(np.linalg.norm(other.position_world - keep.position_world)) <= radius):
                    keep.absorb(other)
                    if keep.state is not TrackState.CONFIRMED and other.state is TrackState.CONFIRMED:
                        keep.state = TrackState.CONFIRMED
                    gone.add(other.track_id)
        if gone:
            self._tracks = [t for t in self._tracks if t.track_id not in gone]

    def _confirms_precise_position(self, track: Track, observations: list[Observation]) -> bool:
        """One camera's view of a track already placed by triangulation, passing through that place.

        The residual risk, stated rather than hidden: an object moved *along*
        that camera's line of sight -- within ``confirmation_ray_distance_m`` of
        the ray -- keeps confirming its old place from that camera for as long
        as the others miss it. It needs the new spot to lie on one particular
        line through the room, and the other cameras still build a track where
        it really is; but until that track is bound the answer is the old place.
        """
        if (track.state is TrackState.TENTATIVE or len({o.camera_name for o in observations}) != 1
                or not track.has_precise_position):
            return False
        observation = observations[0]
        ray = observation.camera.pixel_to_ray(observation.detection.centroid_px)
        return ray.distance_to_point(track.position_world) <= self.config.confirmation_ray_distance_m

    def _join_views_of_one_object(self, matched, leftover):
        """Put views of one object back together when a track caught only some of them.

        A track placed from one camera on an assumed surface -- the floor, for a
        phone on a sofa the surface model does not know about -- projects into
        the other cameras well away from where they see the object, so their
        views of it fall outside its gate and found tracks of their own. Measured
        in the simulation, a phone on an unmodelled seat ended up as three to
        five confirmed tracks, and the answer was over half a metre out 76-100%
        of the time.

        Views whose rays meet are views of one thing, with a caveat that was
        also measured: rays to two *different* objects from two cameras pass
        within 5 cm inside the room about 5% of the time. So two views are
        joined only when no other object of the kind is being tracked; with
        others about, it takes three cameras agreeing, which coincidence does not
        manage. Matched tracks whose views agree are merged into the best
        evidenced of them; a leftover detection that agrees -- and is the only
        one in its camera that does -- joins the track.

        Only for objects already believed in: at least one track in a merge,
        and the track a leftover joins, must be confirmed. Tentative tracks earn
        confirmation the ordinary way. Measured, letting them join views too
        confirmed twice as many invented objects under a flood of false alarms,
        which found agreeing rays among themselves.
        """
        by_id = {track.track_id: track for track in self._tracks}
        live = [t for t in self._tracks if t.state is not TrackState.LOST and not t.dismissed]
        limit = self.config.max_ray_rms_m

        def others_of_kind(label, involved):
            return sum(1 for t in live if t.label == label and t.track_id not in involved)

        def agrees(observations, involved, label):
            if len({o.camera_name for o in observations}) != len(observations) or len(observations) < 2:
                return False
            if len(observations) == 2 and others_of_kind(label, involved) > 0:
                return False
            if ray_disagreement(observations) > limit:
                return False
            fix = self._estimate(observations)
            return fix is not None and fix.method != METHOD_SINGLE_VIEW

        for label in sorted({by_id[track_id].label for track_id in matched}):
            group = sorted((by_id[track_id] for track_id in matched if by_id[track_id].label == label),
                           key=lambda t: (t.item_id is None, t.state is not TrackState.CONFIRMED,
                                          -t.agreeing_hits, t.created_at))
            if len(group) < 2:
                continue
            keep, observations, joined = group[0], list(matched[group[0].track_id]), [group[0]]
            for other in group[1:]:
                candidate = observations + matched[other.track_id]
                involved = {t.track_id for t in joined} | {other.track_id}
                if len({o.camera_name for o in candidate}) == len(candidate) and ray_disagreement(candidate) <= limit:
                    if len(candidate) >= 3 or others_of_kind(label, involved) == 0:
                        observations, joined = candidate, joined + [other]
            believed = any(t.state is not TrackState.TENTATIVE for t in joined)
            if len(joined) > 1 and believed and agrees(observations, {t.track_id for t in joined}, label):
                matched[keep.track_id] = observations
                for other in joined[1:]:
                    keep.absorb(other)
                    matched.pop(other.track_id)
                    self._tracks.remove(other)

        for track_id, observations in matched.items():
            track = by_id[track_id]
            if track.state is TrackState.TENTATIVE:
                continue
            for camera_name, detections in leftover.items():
                if camera_name not in self.cameras or camera_name in {o.camera_name for o in observations}:
                    continue
                camera = self.cameras[camera_name]
                fitting = [d for d in detections if d.label == track.label
                           and agrees(observations + [Observation(camera, d)], {track_id}, track.label)]
                if len(fitting) == 1:
                    observations.append(Observation(camera, fitting[0]))
                    detections.remove(fitting[0])
        return matched

    def _watched(self, track: Track, looked: set[str], occluders=None) -> bool:
        """Whether any camera that looked this frame had the track's position in view, uncovered.

        ``occluders`` maps a camera to the boxes of people in its recent frames
        (see ``occluder_hold_s``); a view
        whose pixel falls inside one, give or take ``occluder_margin_px``, saw
        nothing. See "A camera that looked and could not see".
        """
        point = track.position_world
        if point is None:
            return bool(looked)
        occluders = occluders or {}
        for name in looked:
            pixel, visible = self.cameras[name].project_one(point)
            if visible and not self._inside(pixel, occluders.get(name, ())):
                return True
        return False

    def _inside(self, pixel, boxes) -> bool:
        margin = self.config.occluder_margin_px
        return any(box[0] - margin <= pixel[0] <= box[2] + margin and box[1] - margin <= pixel[1] <= box[3] + margin
                   for box in boxes)

    def covered(self, camera_name: str, pixel) -> bool:
        """Whether a person box, as currently held, covers ``pixel`` in this camera."""
        return self._inside(pixel, [box for _, box in self._occluders.get(camera_name, [])])

    def _estimate(self, observations: list[Observation] | None) -> PositionFix | None:
        """Fuse one object's observations into a position, or ``None``.

        The choice of pixel is not incidental. Triangulation wants the box
        centroid, because both cameras see the object's centre; a surface
        intersection wants the bottom-centre, because the support-plane
        assumption is that *that* point lies on the surface. So when a
        multi-camera estimate falls back to a single view, the estimate is
        redone with support points rather than left using centroids -- which
        would otherwise bias the result away from the camera by half the
        object's apparent height.
        """
        if not observations:
            return None

        if len(observations) == 1:
            return self._try_estimate(
                [(observations[0].camera, observations[0].detection.support_px)]
            )

        fix = self._try_estimate(
            [(o.camera, o.detection.centroid_px) for o in observations]
        )
        if fix is not None and fix.method == METHOD_SINGLE_VIEW:
            chosen = next(
                (o for o in observations if o.camera_name in fix.camera_names), None
            )
            if chosen is not None:
                redone = self._try_estimate([(chosen.camera, chosen.detection.support_px)])
                if redone is not None:
                    return redone
        return fix

    def _try_estimate(self, pairs) -> PositionFix | None:
        try:
            return self.estimator.estimate(pairs)
        except (GeometryError, ValueError):
            # Spec §1: "I don't know where it is" is a first-class answer, and
            # this is where it enters the tracking layer.
            return None

    def _apply_lifecycle(self, timestamp: float) -> None:
        """Promote, demote and retire, then drop what is left."""
        survivors: list[Track] = []
        for track in self._tracks:
            # Evidence of absence, not time since the last sighting: the two
            # part company whenever the cameras that could see it are down.
            absent = track.absent_s

            if track.state is TrackState.TENTATIVE:
                needed = (
                    self.config.min_hits_to_confirm
                    if track.max_cameras_seen >= 2
                    else self.config.min_hits_to_confirm_single_view
                )
                if track.agreeing_hits >= needed:
                    track.state = TrackState.CONFIRMED
                elif track.consecutive_misses > self.config.max_tentative_misses:
                    # A spurious detection does not repeat in the same place,
                    # so it never survives this.
                    continue
            elif (track.state is TrackState.CONFIRMED and absent > self.config.lost_after_s
                  and track.consecutive_misses >= self.misses_for_absence(track)
                  and (absent >= self.seconds_for_absence(track)
                       # Every miss counted came with the spot looking changed: the
                       # misses are not the detector repeating itself.
                       or track.changed_misses >= self.misses_for_absence(track))):
                track.state = TrackState.LOST
            elif track.state is TrackState.LOST and absent > self.config.forget_after_s:
                continue

            survivors.append(track)
        self._tracks = survivors

    def misses_for_absence(self, track: Track) -> int:
        """Consecutive watched misses before this track's object is believed gone."""
        needed = frames_for_confident_absence(track.detection_rate_lower_bound(), self.config.absence_confidence)
        if not math.isfinite(needed):
            # No hit left in the look window: the rate estimate is 0 and no
            # number of misses is enough, which is what the cap is for.
            return self.config.max_misses_for_absence
        return int(min(math.ceil(needed), self.config.max_misses_for_absence))

    def seconds_for_absence(self, track: Track) -> float:
        """Looking time before this track's object is believed gone: one correlation time per miss needed."""
        return self.misses_for_absence(track) * self.config.detector_miss_correlation_s

    def _bind_identities(self) -> None:
        """Decide which registered item each confirmed track is, if any.

        Two gates, and the second is the one that matters. A high similarity to
        the best candidate is not enough if the runner-up scores almost as
        highly -- that is precisely the situation where the appearance signal
        cannot tell two similar objects apart, and spec §7 requires the track
        to stay unidentified rather than be bound by a coin flip.
        """
        proposals: dict[str, tuple[str, float]] = {}
        for track in self._tracks:
            if track.state is not TrackState.CONFIRMED:
                continue
            embedding = track.mean_embedding
            if embedding is None:
                continue
            if track.n_appearance_observations < self.config.min_identity_observations:
                # Not enough appearance evidence yet to choose safely. The
                # track is still followed and still has a position -- it just
                # cannot say whose object it is, which is the answer spec §7
                # asks for when the signal is weak.
                continue

            scored = sorted(
                (
                    (float(np.dot(embedding, item.embedding)), item.item_id)
                    for item in self._items.values()
                    if item.label == track.label and item.embedding is not None
                ),
                reverse=True,
            )
            if not scored:
                continue

            best, best_id = scored[0]
            runner_up = scored[1][0] if len(scored) > 1 else -1.0
            margin = best - runner_up

            # Ask for separation in proportion to how well this track actually
            # knows its own appearance. A track with no spread estimate yet
            # (too few observations) falls back to the fixed floor, which is
            # the conservative direction.
            demanded = track.identity_margin_requirement(
                self.config.identity_margin_sigmas
            )
            required = self.config.min_identity_margin
            if demanded is not None:
                required = max(required, demanded)

            track.identity_similarity = best
            track.identity_margin = margin
            track.identity_margin_required = required
            if best >= self.config.min_identity_similarity and margin >= required:
                proposals[track.track_id] = (best_id, best)
            else:
                # Explicitly cleared, not merely left alone: an earlier
                # confident binding that has since become ambiguous must not
                # keep answering as though it were still certain.
                track.item_id = None
                track.identity_basis = None

        # A confirmed rival remains a plausible match through a brief miss.
        # Only tracks that have actually become LOST are excluded above.
        claims: dict[str, list[Track]] = {}
        for track in self._tracks:
            if track.track_id in proposals:
                item_id, _ = proposals[track.track_id]
                claims.setdefault(item_id, []).append(track)

        winners: dict[str, str] = {}
        for item_id, candidates in claims.items():
            ranked = sorted(candidates, key=lambda t: proposals[t.track_id][1], reverse=True)
            best = ranked[0]
            if len(ranked) > 1:
                rival = ranked[1]
                margin = proposals[best.track_id][1] - proposals[rival.track_id][1]
                if margin < max(best.identity_margin_required, rival.identity_margin_required):
                    continue
            winners[item_id] = best.track_id

        for track in self._tracks:
            proposed = proposals.get(track.track_id)
            if proposed is not None:
                item_id = proposed[0]
                track.item_id = item_id if winners.get(item_id) == track.track_id else None
                track.identity_basis = "appearance" if track.item_id else None
            elif track.item_id in claims:
                # A lost track still holding an item that a live track has now
                # claimed. Releasing it is what lets the answer move with the
                # object rather than staying where it was last seen.
                track.item_id = None
                track.identity_basis = None

        self._apply_label_conflicts()
        self._apply_dismissals()
        self._apply_size_check()
        self._bind_unique_items()

    def _apply_size_check(self) -> None:
        for track in self._tracks:
            items = [item for item in self._items.values() if item.label == track.label]
            track.too_small = track.identity_basis != "appearance" and bool(items) and all(
                item.size_m is not None
                and track.largest_view_m < self.config.min_size_fraction * math.hypot(*item.size_m)
                for item in items
            )
            if track.too_small and track.identity_basis == "unique_in_home":
                track.item_id, track.identity_basis = None, None

    def _bind_unique_items(self) -> None:
        """Bind items declared ``unique_in_home``, but only where the evidence allows.

        Honoured only for an item that is the sole registered item of its label
        and has no reference appearance (with one, appearance decides). Then:

        - exactly one confirmed track of the label: it is the item;
        - none confirmed: whatever lost track holds the item keeps it, so the
          answer stays "last seen there" rather than being erased;
        - several confirmed at once: the statement that there is only one is
          contradicted. Continuity is kept -- if the item was already bound to
          one of them, that binding stands, since tracking followed it there --
          but no new binding is made, and the newcomers stay unidentified.
        """
        by_label: dict[str, list[RegisteredItem]] = {}
        for item in self._items.values():
            by_label.setdefault(item.label, []).append(item)

        for label, items in by_label.items():
            item = items[0]
            if len(items) != 1 or not item.unique_in_home or item.embedding is not None:
                continue
            of_kind = [track for track in self._tracks
                       if track.label == label and not track.dismissed and not track.outvoted
                       and not track.label_contested and not track.too_small]
            confirmed = [track for track in of_kind if track.state is TrackState.CONFIRMED]
            if not confirmed:
                continue
            if len(confirmed) == 1:
                winner = confirmed[0]
            else:
                winner = next((t for t in confirmed if t.item_id == item.item_id), None)
            for track in of_kind:
                if track is winner:
                    track.item_id, track.identity_basis = item.item_id, "unique_in_home"
                elif track.item_id == item.item_id and (winner is not None or track.state is TrackState.CONFIRMED):
                    track.item_id, track.identity_basis = None, None


def _record_view_sizes(track: Track, observations: list[Observation]) -> None:
    for view in observations:
        box = view.detection.bbox_px
        top_left = view.camera.pixel_to_ray(box[:2])
        bottom_right = view.camera.pixel_to_ray(box[2:])
        cosine = float(top_left.direction @ bottom_right.direction)
        angle = math.acos(max(-1.0, min(1.0, cosine)))
        distance = math.dist(view.camera.position_world, track.position_world)
        track.largest_view_m = max(track.largest_view_m, 2 * distance * math.tan(angle / 2))


def _mean_embedding(observations: list[Observation]) -> np.ndarray | None:
    """Average this frame's appearance across the cameras that saw the object."""
    embeddings = [
        o.detection.embedding for o in observations if o.detection.embedding is not None
    ]
    if not embeddings:
        return None
    if any(o.detection.metadata.get("visual_code") for o in observations):
        if any(not np.array_equal(e, embeddings[0]) for e in embeddings[1:]):
            return None
    mean = np.mean(embeddings, axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else None
