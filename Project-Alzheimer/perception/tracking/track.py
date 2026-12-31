"""One tracked object: its lifecycle, its smoothed position, its identity.

Spec §7 asks for four things from a track, and three of them are in tension
with the fourth:

- identity across frames, *through brief occlusions*,
- no track promoted from a single spurious detection,
- nothing declared gone on the first missed frame,
- smoothed positions rather than raw per-frame jitter.

The tension is that "don't declare it gone too early" and "don't smooth across
a real move" pull in opposite directions, and this module is where both are
resolved.

Why there is no velocity model
------------------------------
Every general-purpose tracker -- SORT, ByteTrack, DeepSORT -- predicts the next
position with a constant-velocity Kalman filter, because they were built for
pedestrians and vehicles, which move continuously and predictably.

Household objects do not. A pair of glasses sits perfectly still for six hours
and then *teleports*: someone picks it up, carries it out of view, and puts it
down in another room. There is no observable trajectory between the two
positions, because the object is occluded by the person carrying it for the
whole journey.

So the motion model here is "stationary until proven otherwise", and a velocity
estimate would be actively harmful -- it would predict the object drifting in
whatever direction the last two noisy fixes happened to differ, widening the
association gate in a meaningless direction.

What replaces it is the observation that a static object's *repeated* fixes are
independent samples of one fixed position, so they can simply be averaged. That
is strictly better than a filter tuned for motion, as long as genuine moves are
detected and not averaged through.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..geometry.estimator import PositionFix

# How many recent fixes contribute to the smoothed position. Beyond roughly
# this many the noise is already averaged down to well under the error from
# other sources, and a longer window only makes a genuine move slower to adopt.
DEFAULT_SMOOTHING_WINDOW = 8

# How many observations of appearance a track remembers. Much longer than the
# position window above, and deliberately so: the two have opposite memory
# requirements.
#
# Position must forget quickly, because an object picked up and put down across
# the room has to be re-estimated from recent evidence alone -- averaging in
# where it used to be would report it somewhere between. Appearance is the
# reverse: what an object looks like does not change when it moves, so old
# observations remain evidence.
#
# The concrete reason for the length is measurement rather than principle. The
# appearance noise estimated from n samples is badly biased low when n is small
# relative to the embedding's 32 dimensions -- a handful of high-dimensional
# vectors sit close to their own mean whatever their true spread. Measured, the
# estimate climbs from 0.017 at four samples to a true level near 0.071, and
# only settles past about twenty. Capping the sample at the position window's
# eight would leave every track permanently convinced its appearance
# measurements were twice as precise as they are, and the identity threshold
# that depends on them correspondingly too lax.
DEFAULT_APPEARANCE_WINDOW = 64

# How many recent watched frames a track's own detection rate is estimated from.
# About two minutes at a sweep every two seconds: long enough for a rate near
# 0.2 to be pinned down, short enough to follow a change of lighting.
DEFAULT_LOOK_WINDOW = 60

# A fix further than this from the smoothed position is treated as evidence
# that the object has moved rather than as noise. Matched to storage's
# movement threshold, so the tracker and the log agree on what "moved" means.
DEFAULT_MOVE_RESET_M = 0.15

# ...but one such fix is not enough. A single-view fix that resolves against
# the wrong surface lands a median of 0.58 m away (see results/RESULTS.md),
# which would trip any sane distance threshold while the object has not moved
# at all. Two consecutive disagreeing fixes is evidence; one is an outlier.
DEFAULT_MOVE_CONFIRM_COUNT = 2

# Typical error of each kind of fix, from results/RESULTS.md. Used as standard
# deviations for inverse-variance weighting when averaging a track's position,
# which is why they are measured numbers rather than tuning knobs.
TRIANGULATED_SIGMA_M = 0.012
SURFACE_ASSUMED_SIGMA_M = 0.58


def _precision_weight(fix: PositionFix) -> float:
    """How much say a fix gets in the smoothed position: ``1 / sigma^2``.

    The two kinds of fix differ in accuracy by a factor of about fifty, so any
    weighting that does not reflect that lets the worse kind dominate whenever
    it is more numerous -- which, at the detector's measured recall, it often
    is.
    """
    sigma = SURFACE_ASSUMED_SIGMA_M if fix.surface_assumed else TRIANGULATED_SIGMA_M
    # Confidence modulates within a kind: a grazing single-view intersection is
    # worse than a square-on one, and the estimator already reports that.
    return 1.0 / (sigma / max(fix.confidence, 0.05)) ** 2


class TrackState(str, Enum):
    """Where a track is in its life.

    ``str`` mixin so the value serialises to JSON and compares to a plain
    string in tests without ceremony.
    """

    TENTATIVE = "tentative"
    """Seen, but not yet enough times to be believed. Not reported downstream."""

    CONFIRMED = "confirmed"
    """Believed to be a real object. This is what storage and queries see."""

    LOST = "lost"
    """Confirmed once, but not seen recently enough to call it visible.

    Distinct from deletion: a lost track keeps its position and identity, so an
    object that reappears in the same place is recognised as the same object
    rather than becoming a new track with no history.
    """


@dataclass
class Track:
    """One physical object, followed over time.

    Created tentative, promoted on repeated agreement, and retired when it has
    not been seen for long enough that absence is more likely than a run of
    missed detections.
    """

    track_id: str
    label: str
    created_at: float

    state: TrackState = TrackState.TENTATIVE
    hits: int = 0
    """Total frames in which this track was matched to at least one detection."""
    agreeing_hits: int = 0
    """Matches that landed where the track already believed the object to be.

    This, not :attr:`hits`, is what a track is confirmed on, and the difference
    is what keeps false positives out. A spurious box that falls inside the
    association gate is still a match, but it lands somewhere new each time, so
    a track fed on rubbish accumulates matches that never agree with one
    another. A real static object produces observations that agree by
    definition. Counting bare matches confirms a track on ten mutually
    contradictory sightings; counting agreements does not.
    """
    consecutive_misses: int = 0
    last_seen: float = 0.0
    """Timestamp of the most recent frame that updated this track."""
    last_watched: float = 0.0
    """Timestamp of the most recent frame in which a camera that looked had this
    track's position in view -- whether or not it found the object there.

    Later than :attr:`last_seen` during a run of ordinary misses; *earlier*
    than the current frame when every camera that could see the spot was out
    of action, which is the case where nothing may be concluded about it.
    """
    absent_s: float = 0.0
    """Seconds this track has been watched without being found since it was last seen.

    The evidence of absence the lifecycle runs on, rather than time since the
    last sighting. The two differ exactly when cameras drop out: an object
    whose only camera has frozen for ten minutes has been *unseen* for ten
    minutes and *looked for* not at all, and only the second is a reason to
    believe it has gone.
    """
    max_cameras_seen: int = 0
    """The most cameras that ever agreed on this object in one frame.

    The strongest single piece of evidence that a track is real. Coverage in
    this room is 96-100% multi-view, so a genuine object is normally seen by
    two or more cameras at once -- while two *independent* false positives in
    different cameras essentially never produce rays that meet within 12 cm of
    each other, so a spurious track is almost always stuck at one camera.
    """

    item_id: str | None = None
    """The registered item this track is believed to be, or ``None``.

    Spec §7: when the appearance signal is weak this *stays* ``None``. A wrong
    binding produces a confident answer about the wrong object, which is worse
    than admitting the track is unidentified.
    """
    identity_basis: str | None = None
    """Why ``item_id`` is what it is: ``"appearance"``, ``"unique_in_home"``, or ``None``.

    The two are not equally strong. An appearance binding is evidence about
    this particular object; a ``unique_in_home`` binding rests on the installer's
    statement that the home holds only one object of this kind, and is only as
    good as that statement.
    """
    observation_count: int = 0
    """Detections that have landed on this track, counting each camera separately.

    The measure of how often *this label* is seen here. Frames with a hit are
    not: with four cameras, a label given to one box in five still turns up in
    most frames.
    """
    label_contested: bool = False
    """Another label is seen here nearly as often: the object may be either.

    Still reported as seen, under its label, but not bound to an item on the
    strength of ``unique_in_home`` -- that would pick one of two names by a
    near coin toss and state it as fact.
    """
    outvoted: bool = False
    """Sharing its place with a far better-evidenced object of another label.

    An open-vocabulary detector gives each box the prompt it scores highest,
    and near a tie that choice flips from frame to frame: a phone is now and
    then a "remote". Those boxes build a track of their own, in the phone's
    place, and with the real remote in a drawer it is the only remote the
    tracker has -- so an item marked unique in the home would be answered with
    the phone's position. See ``TrackerConfig.label_conflict_radius_m``.
    """
    dismissed: bool = False
    """Inside a spot a person has said holds no object of this kind.

    A dismissed track is still followed -- so the false alarms that made it keep
    landing on it instead of starting new tracks -- but it is not reported and
    not bound to any item. See :meth:`ObjectTracker.set_dismissals`.
    """
    identity_similarity: float | None = None
    identity_margin: float | None = None
    """How far the best-matching item beat the runner-up. Small means ambiguous."""
    identity_margin_required: float | None = None
    """How far it needed to beat the runner-up, given this track's uncertainty.

    Recorded alongside the achieved margin so that "unidentified" can be
    explained rather than merely asserted -- the pair says whether the track
    was refused because two items genuinely look alike, or because this track
    has not yet seen enough to tell.
    """

    _window: list[PositionFix] = field(default_factory=list, repr=False)
    observed_fix: PositionFix | None = field(default=None, init=False, repr=False)
    """Raw measurement for this sweep, including a possible move awaiting confirmation.

    A miss, an unwatched frame or a single ray confirming a previous position
    supplies no new position measurement.
    """
    confirming_view: tuple[str, np.ndarray] | None = field(default=None, init=False, repr=False)
    """Camera and centroid for a single ray confirming this track in this sweep."""
    _pending_move: list[PositionFix] = field(default_factory=list, repr=False)
    _smoothed: np.ndarray | None = field(default=None, repr=False)
    _embeddings: list[np.ndarray] = field(default_factory=list, repr=False)
    _last_frame_at: float | None = field(default=None, repr=False)
    _looks: deque = field(default_factory=lambda: deque(maxlen=DEFAULT_LOOK_WINDOW), repr=False)
    """Recent watched frames, oldest first: True where the object was found."""
    _rate_before_run: float | None = field(default=None, repr=False)
    """:meth:`detection_rate_lower_bound` as it stood when the current run of misses began."""
    changed_misses: int = 0
    """Misses in a row that came with the spot looking changed since the last sighting."""

    smoothing_window: int = DEFAULT_SMOOTHING_WINDOW
    appearance_window: int = DEFAULT_APPEARANCE_WINDOW
    move_reset_m: float = DEFAULT_MOVE_RESET_M
    move_confirm_count: int = DEFAULT_MOVE_CONFIRM_COUNT
    largest_view_m: float = 0.0
    """Largest apparent diagonal ever seen, retained through partial occlusion."""
    too_small: bool = False

    def __post_init__(self) -> None:
        if self.last_seen == 0.0:
            self.last_seen = self.created_at
        if self.last_watched == 0.0:
            self.last_watched = self.last_seen
        if self._last_frame_at is None:
            self._last_frame_at = self.last_seen

    # -- position ---------------------------------------------------------

    @property
    def position_world(self) -> np.ndarray | None:
        """The smoothed position, or ``None`` before the first fix."""
        return self._smoothed

    @property
    def latest_fix(self) -> PositionFix | None:
        """The most recent raw fix, with its method and diagnostics intact."""
        return self._window[-1] if self._window else None

    @property
    def confidence(self) -> float:
        """Confidence in the smoothed position.

        Rises with repeated agreement: ten consistent fixes are worth more than
        one, because the noise in them averages down. Capped below 1.0 because
        systematic error -- a wrong surface, a bumped camera -- does not average
        away no matter how many frames agree, so no amount of repetition
        justifies certainty.
        """
        if not self._window:
            return 0.0
        mean_confidence = float(np.mean([fix.confidence for fix in self._window]))
        support = min(len(self._window), self.smoothing_window) / self.smoothing_window
        return float(np.clip(mean_confidence * (0.7 + 0.3 * support), 0.0, 0.99))

    def current_fix(self) -> PositionFix | None:
        """The smoothed position packaged as a :class:`PositionFix` for storage.

        Carries the smoothed point with the *latest* fix's method, cameras and
        surface, because those describe how the position is currently being
        obtained. Storage records this rather than a raw fix, which is what
        spec §7's "smooth rather than exposing raw jitter" means in practice:
        without it, a stationary object jittering either side of the movement
        threshold would write a `moved` row every few frames.
        """
        latest = self.latest_fix
        if latest is None or self._smoothed is None:
            return None
        # Described by the evidence the smoothed point rests on, not by the last
        # frame: one triangulated fix outweighs the surface-assumed ones around
        # it some fifty-fold, so a single-camera frame does not make the
        # position a guess again.
        precise = [fix for fix in self._window if not fix.surface_assumed]
        basis = precise[-1] if precise else latest
        return PositionFix(
            point_world=self._smoothed,
            confidence=self.confidence,
            method=basis.method,
            camera_names=basis.camera_names,
            surface_name=basis.surface_name,
            surface_assumed=not precise,
            quality={**latest.quality, "smoothed_over": len(self._window),
                     "track_id": self.track_id},
        )

    # -- updates ----------------------------------------------------------

    def forget_appearance(self):
        """A categorical visual match was contradicted or lost on a fresh crop."""
        self._embeddings.clear()
        if self.identity_basis == "appearance":
            self.item_id = self.identity_basis = None
            self.identity_similarity = self.identity_margin = self.identity_margin_required = None

    def update(self, fix: PositionFix, timestamp: float, *, embedding=None) -> bool:
        """Fold in a new fix. Returns True if the object was judged to have moved.

        A fix far from the smoothed position is held back rather than applied:
        if the next fix agrees with it, the object has moved and the window is
        rebuilt around the new position; if the next fix comes back near the old
        one, the outlier is discarded. This is what stops a single bad
        single-view resolution -- which lands a median of 0.58 m away when it
        picks the wrong surface -- from dragging a stationary object's recorded
        position across the room.
        """
        self.confirming_view = None
        self.observed_fix = fix
        self.hits += 1
        self._looks.append(True)
        self.consecutive_misses = 0
        self.changed_misses = 0
        self.last_seen = self.last_watched = self._last_frame_at = float(timestamp)
        self.absent_s = 0.0
        if embedding is not None:
            self._embeddings.append(np.asarray(embedding, dtype=float))
            del self._embeddings[:-self.appearance_window]

        if self._smoothed is not None:
            distance = float(np.linalg.norm(fix.point_world - self._smoothed))
            if distance > self.move_reset_m:
                self._pending_move.append(fix)
                if len(self._pending_move) < self._confirmations_needed():
                    # One disagreeing fix is an outlier, not news. It does not
                    # move the track and it does not count towards confirming
                    # it -- an observation that contradicts the track is not
                    # evidence for the track.
                    return False
                # Several in a row agreeing with each other: the object moved.
                # Rebuild around the new position rather than averaging across
                # the move, which would report it somewhere it has never been.
                self._window = list(self._pending_move)
                self._pending_move = []
                # How many observations support the *current* position starts
                # over; how well corroborated this object has ever been does
                # not. max_cameras_seen is a high-water mark -- evidence that
                # the object is real survives it moving.
                self.agreeing_hits = len(self._window)
                self._recompute()
                return True
            # Agreed with the old position, so the held-back fixes were noise.
            self._pending_move.clear()

        self.agreeing_hits += 1
        self.max_cameras_seen = max(self.max_cameras_seen, fix.n_cameras)
        self._window.append(fix)
        del self._window[:-self.smoothing_window]
        self._recompute()
        return False

    @property
    def has_precise_position(self) -> bool:
        """Whether any fix behind the current position was triangulated rather than surface-assumed."""
        return any(not fix.surface_assumed for fix in self._window)

    def confirm(self, timestamp: float, *, embedding=None, view=None) -> None:
        """A sighting that agrees with where the track already is, without a new position.

        One camera cannot measure depth. When its ray passes through a position
        already triangulated from several cameras, that is a sighting of the
        object *there*; resolving the same pixel against the surface model
        instead would put it on whatever surface the ray meets -- the floor
        behind a sofa -- and treat the disagreement as news.
        """
        self.confirming_view = view
        self.observed_fix = None
        self.hits += 1
        self.agreeing_hits += 1
        self._looks.append(True)
        self.consecutive_misses = 0
        self.changed_misses = 0
        self.last_seen = self.last_watched = self._last_frame_at = float(timestamp)
        self.absent_s = 0.0
        self._pending_move.clear()
        if embedding is not None:
            self._embeddings.append(np.asarray(embedding, dtype=float))
            del self._embeddings[:-self.appearance_window]

    def absorb(self, other: "Track") -> None:
        """Take in a track found to be another view of this same object."""
        if self.item_id is None and other.item_id is not None:
            self.item_id, self.identity_basis = other.item_id, other.identity_basis
        self.max_cameras_seen = max(self.max_cameras_seen, other.max_cameras_seen)
        self.largest_view_m = max(self.largest_view_m, other.largest_view_m)
        self.observation_count += other.observation_count
        self.created_at = min(self.created_at, other.created_at)
        self._embeddings = (other._embeddings + self._embeddings)[-self.appearance_window:]

    def _confirmations_needed(self) -> int:
        """How many disagreeing fixes it takes to accept that the object moved.

        More, when the evidence for the move is weaker than the evidence for
        where the object already is. A surface-assumed fix carries a median
        error of 0.58 m, which is four times the movement threshold -- so two
        of them landing on the wrong surface look exactly like a move, and
        because the geometry is the same each frame they will land on the
        *same* wrong surface and agree with each other. Consistency between
        them is therefore not evidence of anything.

        Requiring twice as many is not a proof against that, but it means a
        confidently triangulated position is not surrendered to a pair of
        guesses.
        """
        if not self._window or not self._pending_move:
            return self.move_confirm_count
        established_is_precise = not any(fix.surface_assumed for fix in self._window)
        established_is_vague = all(fix.surface_assumed for fix in self._window)
        proposal_is_vague = all(fix.surface_assumed for fix in self._pending_move)
        proposal_is_precise = not any(fix.surface_assumed for fix in self._pending_move)
        if established_is_precise and proposal_is_vague:
            return self.move_confirm_count * 2
        if established_is_vague and proposal_is_precise:
            # A position that rested only on assumed surfaces gives way at once to
            # a triangulated one, some fifty times more accurate: the likelier
            # story is that the surface was wrong, not that the object moved.
            return 1
        return self.move_confirm_count

    def mark_missed(self, timestamp: float, *, view_changed: bool = False) -> None:
        """Record that a camera looked where this track is and did not find it.

        The time since this track's previous frame is added to
        :attr:`absent_s`: that is how long the object has now been looked for
        without success. A frame the tracker was never given in between cannot
        be told apart from one that missed, so call the tracker every sweep,
        even when no camera has anything to offer.

        ``view_changed`` says the pixels where it lay no longer look as they did
        when it was last seen; :attr:`changed_misses` counts the misses in a row
        that came with that.
        """
        self.confirming_view = None
        self.observed_fix = None
        timestamp = float(timestamp)
        self.changed_misses = self.changed_misses + 1 if view_changed else 0
        if self.consecutive_misses == 0:
            # The rate this run will be judged against, taken before the run can
            # push the hits it rests on out of the look window.
            self._rate_before_run = self.detection_rate_lower_bound()
        self.consecutive_misses += 1
        self._looks.append(False)
        self.absent_s += max(0.0, timestamp - self._last_frame_at)
        self.last_watched = self._last_frame_at = timestamp

    def detection_rate_lower_bound(self, z: float = 1.28) -> float:
        """A cautious estimate of how often this object is found when it is there.

        The fraction of recent watched frames that found it, *before* the current
        run of misses -- the run is the thing being judged, and counting it would
        let an object's absence lower the bar for believing in its absence. Taken
        at the lower end of a Wilson interval, so a track with little history is
        assumed hard to find, and is slow to be called gone.

        During a run it is the figure taken when the run began. Recomputed, it
        would shrink as the run pushes earlier hits out of the look window --
        and with absence counted in correlation times, a run lasts long enough
        for that to happen: taken glasses were then never reported gone.
        """
        if self.consecutive_misses and self._rate_before_run is not None:
            return self._rate_before_run
        looks = list(self._looks)
        run = min(self.consecutive_misses, len(looks))
        history = looks[: len(looks) - run]
        n = len(history)
        if n == 0:
            return 0.0
        rate = sum(history) / n
        denominator = 1.0 + z * z / n
        centre = rate + z * z / (2 * n)
        margin = z * float(np.sqrt(rate * (1.0 - rate) / n + z * z / (4 * n * n)))
        return max(0.0, (centre - margin) / denominator)

    def mark_unwatched(self, timestamp: float) -> None:
        """Record a frame in which no camera that looked could see this track's position.

        Nothing is learned about the object, so nothing about the track changes
        except that the frame is spent: the absence clock does not run through
        it, and the next miss counts only from here.
        """
        self.confirming_view = None
        self.observed_fix = None
        self._last_frame_at = float(timestamp)

    def _recompute(self) -> None:
        """Inverse-variance weighted mean of the window.

        Weighting by confidence alone is not enough, and the measurements say
        why. A triangulated fix is accurate to about 1 cm; a single-view fix
        that had to assume a supporting surface carries a median error of
        0.58 m. Those differ by a factor of roughly fifty, while their
        confidence figures differ by perhaps twenty percent -- so a
        confidence-weighted mean lets a handful of single-view fixes drag a
        well-triangulated position metres off.

        That stayed hidden while the detector's recall was assumed to be high,
        because nearly every frame then had several cameras and the fallback
        path was rare. With the *measured* recall it is common, and a
        stationary object's smoothed position was ending up worse than the
        median of the raw fixes it was built from.

        Inverse-variance weighting is the standard way to combine estimates of
        differing precision, and here the variances are known by measurement
        rather than guessed.
        """
        points = np.array([fix.point_world for fix in self._window])
        weights = np.array([_precision_weight(fix) for fix in self._window])
        self._smoothed = np.average(points, axis=0, weights=weights)
        self._smoothed.flags.writeable = False

    @property
    def embedding_standard_error(self) -> float | None:
        """How noisy this track's appearance observations are, or ``None``.

        Read this as a measure of *noise level*, not of accumulated evidence.
        It is the standard error of the per-observation similarities, so it
        responds strongly to how clean the crops are -- which is what scales
        the identity threshold to the conditions.

        It does **not** fall as ``1/sqrt(n)`` the way the formula suggests,
        because the spread it divides is itself estimated from the same
        samples, and in 32 dimensions a small sample sits misleadingly close to
        its own mean. The measured spread rises with ``n`` almost as fast as
        ``sqrt(n)`` does, so the ratio is roughly flat once the sample is large
        enough to be meaningful. Requiring *enough* observations is therefore a
        separate control -- see ``min_identity_observations`` -- rather than
        something this figure delivers on its own.

        Scaling the threshold by this instead of fixing it is what allows both
        halves of the measured result: a fixed margin set high enough to keep
        wrong bindings out of a three-frame glimpse of a noisy crop also
        refuses four cases in five that plentiful clean observations would have
        settled correctly. See ``results/RESULTS.md``.
        """
        if len(self._embeddings) < 3:
            return None
        samples = np.array(
            [
                embedding / norm
                for embedding in self._embeddings
                if (norm := float(np.linalg.norm(embedding))) > 0
            ]
        )
        if len(samples) < 3:
            return None
        mean = samples.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm == 0:
            return None
        similarities = samples @ (mean / norm)
        return float(np.std(similarities, ddof=1) / np.sqrt(len(samples)))

    @property
    def n_appearance_observations(self) -> int:
        """How many frames have contributed to this track's appearance estimate.

        Kept separate from :attr:`hits` because identity needs a different
        amount of evidence than position does, and because a scarce-evidence
        binding fails in a way no margin test can catch: a handful of noisy
        observations can *agree with each other* while collectively pointing at
        the wrong item, putting the error in the mean rather than in the
        spread. Demanding more sigmas cannot see that -- measured, raising the
        requirement from 2 to 6 sigma left the wrong-binding rate unchanged at
        1% while costing a third of the correct answers. Waiting for more
        observations can.
        """
        return len(self._embeddings)

    def identity_margin_requirement(self, sigmas: float) -> float | None:
        """Separation this track must see before an identity binding is safe."""
        standard_error = self.embedding_standard_error
        if standard_error is None:
            return None
        return sigmas * standard_error

    @property
    def mean_embedding(self) -> np.ndarray | None:
        """Average appearance over the window, re-normalised, or ``None``.

        Averaging helps: the noise in a small crop's embedding is largely
        independent per frame, so several observations of the same object carry
        more identity information than any one of them. It does not help
        without limit -- a 15 px crop has little signal to average.
        """
        if not self._embeddings:
            return None
        mean = np.mean(self._embeddings, axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm > 0 else None

    # -- lifecycle --------------------------------------------------------

    @property
    def is_reportable(self) -> bool:
        """Whether downstream layers should be told about this track at all."""
        return (self.state in (TrackState.CONFIRMED, TrackState.LOST)
                and not self.dismissed and not self.outvoted and not self.too_small)

    def age_s(self, now: float) -> float:
        """Seconds since this track was last seen."""
        return float(now) - self.last_seen

    def describe(self) -> str:
        identity = self.item_id or "unidentified"
        if self._smoothed is None:
            return f"{self.track_id} [{self.label}] {self.state.value}, no position"
        x, y, z = self._smoothed
        return (
            f"{self.track_id} [{self.label}] {self.state.value} as {identity} "
            f"at ({x:.2f}, {y:.2f}, {z:.2f}) confidence {self.confidence:.2f} "
            f"from {self.hits} hits"
        )
