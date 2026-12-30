"""Run the perception server on a configured installation.

    python -m perception.run --config config/room.json

Loads the room, refuses anything malformed, prints the warnings an installer
must hear, loads the detector -- which checks itself against its reference
photograph and refuses to start if it gets it wrong -- opens every camera
stream, and then sweeps: a frame from each camera, detection, tracking, and an
event in the database when something changes. Every few minutes each camera
is checked against its permanent markers, and a camera that has been knocked
is left out until it checks out again.

``--sweeps N`` stops after N sweeps, for trying a configuration out; without
it the server runs until interrupted.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from .clock import DEFAULT_CLOCK, Clock
from .config import RoomConfig
from .runtime.drift import DRIFTED, INCONSISTENT, NO_MARKER, DriftMonitor
from .runtime.pipeline import PerceptionPipeline, SweepReport
from .runtime.sources import open_source
from .storage import DEFAULT_VISIBLE_TIMEOUT_S, ItemStore

log = logging.getLogger("perception")


class SweepFailure(RuntimeError):
    """Too many consecutive sweeps raised exceptions."""


def _capture_cohort(times, max_skew):
    """Select the largest coherent group, preferring the latest group on ties."""
    ordered = sorted(times, key=times.get)
    best = []
    start = 0
    for end, camera in enumerate(ordered):
        while times[camera] - times[ordered[start]] > max_skew:
            start += 1
        if end - start + 1 >= len(best):
            best = ordered[start:end+1]
    return set(best)


@dataclass
class Runtime:
    config: RoomConfig
    pipeline: PerceptionPipeline
    sources: dict
    clock: Clock = DEFAULT_CLOCK
    drift_monitor: DriftMonitor | None = None
    _last_drift_check: float | None = field(default=None, repr=False)
    _left_out: dict = field(default_factory=dict, repr=False)
    _last_sweep_at: float | None = field(default=None, repr=False)
    _sweep_period_s: float | None = field(default=None, repr=False)

    @property
    def store(self) -> ItemStore:
        return self.pipeline.store

    def frames(self, now: float) -> dict:
        """The newest frame from each camera, or ``None`` where it is missing or too old."""
        return self._read_frames(now)[0]

    def _read_frames(self, now):
        max_age = self.config.runtime.max_frame_age_s
        frames = {}
        times = {}
        for name, source in self.sources.items():
            frame, captured_at = source.read()
            fresh = frame is not None and captured_at is not None and 0 <= now - captured_at <= max_age
            frames[name] = frame if fresh else None
            if fresh:
                times[name] = captured_at
        return frames, times

    def sweep(self) -> SweepReport:
        now = self.clock.now()
        self._keep_visible_window_ahead_of_sweeps(now)
        frames, times = self._read_frames(now)
        if self.drift_monitor is not None and (
            self._last_drift_check is None
            or now - self._last_drift_check >= self.config.runtime.drift_check_interval_s
        ):
            self.check_drift(frames)
            self._last_drift_check = now
        skew = self.config.runtime.max_inter_camera_skew_s
        excluded = set()
        if skew is not None:
            trusted = {name: captured for name, captured in times.items() if name not in self.pipeline.untrusted}
            cohort = _capture_cohort(trusted, skew)
            excluded = trusted.keys() - cohort
            for name in excluded:
                frames[name] = None
        report = self.pipeline.step(frames, now)
        if excluded:
            reason = f"outside the {skew:g} s inter-camera capture window"
            report = replace(report, cameras_skipped={**report.cameras_skipped,
                                                       **dict.fromkeys(excluded, reason)})
        self._note_left_out(report.cameras_skipped)
        for line in report.events:
            log.info(line)
        log.debug("sweep: %d cameras, %s detections, %d unidentified, %d out of view, %.2f s%s",
                  len(report.cameras_used), sum(report.detections.values()),
                  report.unidentified_tracks, report.unwatched_tracks, report.seconds,
                  f", skipped {report.cameras_skipped}" if report.cameras_skipped else "")
        return report

    def _keep_visible_window_ahead_of_sweeps(self, now: float) -> None:
        """Widen "visible" to three sweep periods when sweeps are slow, and say so."""
        if self._last_sweep_at is not None:
            period = now - self._last_sweep_at
            self._sweep_period_s = period if self._sweep_period_s is None else 0.8 * self._sweep_period_s + 0.2 * period
            wanted = max(DEFAULT_VISIBLE_TIMEOUT_S, 3.0 * self._sweep_period_s)
            current = self.store.effective_visible_timeout()
            if abs(wanted - current) > 0.25 * current:
                self.store.publish_visible_timeout(wanted)
                log.info(f"sweeps come every {self._sweep_period_s:.1f} s; an object now stays 'visible' "
                         f"for {wanted:.0f} s after it was last confirmed")
        self._last_sweep_at = now

    def _note_left_out(self, skipped: dict) -> None:
        """Say once when a camera drops out of the sweep, and once when it is back."""
        for name, reason in skipped.items():
            if self._left_out.get(name) != reason:
                log.warning(f"{name}: left out ({reason}); what only it can see is kept as last seen, "
                            f"not reported gone")
        for name in self._left_out.keys() - skipped.keys():
            log.info(f"{name}: back in the sweep")
        self._left_out = dict(skipped)

    def check_drift(self, frames: dict) -> None:
        for name, frame in frames.items():
            if frame is None:
                continue
            check = self.drift_monitor.check(name, frame)
            if check.status == DRIFTED:
                if name not in self.pipeline.untrusted:
                    log.error(check.describe())
                self.pipeline.distrust(name, f"drifted {check.worst_px:.1f} px from calibration")
            elif check.status == INCONSISTENT:
                log.warning(check.describe())
            elif check.status == NO_MARKER:
                log.debug(check.describe())
            else:
                if name in self.pipeline.untrusted:
                    log.info(f"{name}: back within its drift budget; using it again")
                self.pipeline.trust(name)

    def run(self, sweeps: int | None = None, sleep: Callable = time.sleep) -> int:
        """Sweep until interrupted, or ``sweeps`` times. Returns how many ran."""
        interval = self.config.runtime.sweep_interval_s
        limit = self.config.runtime.max_consecutive_failures
        failures = 0
        done = 0
        while sweeps is None or done < sweeps:
            started = self.clock.now()
            try:
                self.sweep()
            except Exception as error:
                failures += 1
                if failures >= limit:
                    log.exception("%d consecutive sweeps failed: %s", failures, error)
                    raise SweepFailure(f"{failures} consecutive sweeps failed") from error
                log.exception("sweep failed; continuing")
            else:
                failures = 0
            done += 1
            if sweeps is not None and done >= sweeps:
                break
            sleep(max(0.0, interval - (self.clock.now() - started)))
        return done

    def close(self) -> None:
        for source in self.sources.values():
            source.close()
        self.store.close()


def _visual_evidence(config, detector, references, person_threshold):
    import cv2
    import numpy as np
    from .detection.evidence import EvidenceDetector, fingerprints
    from .detection.huggingface import ClosedVocabularyDetector

    people = None
    if person_threshold is not None:
        if not 0 < person_threshold <= 1:
            raise ValueError("Invalid person threshold")
        people = ClosedVocabularyDetector(label_map={"person": "person"},
                                          score_threshold=person_threshold,
                                          input_size_px=384, local_files_only=True).load()
    items = {item.item_id: item for item in config.items}
    templates, codes = [], {}
    for spec in references:
        key, sep, path = spec.partition("=")
        if not sep or key not in items or key in codes or items[key].unique_in_home:
            raise ValueError("Use one ITEM_ID=local_crop for each non-unique item")
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        templates.append((items[key].label, fingerprints(image, required=True)))
        codes[key] = np.eye(len(references))[len(templates) - 1]
    return EvidenceDetector(detector, templates, people), codes


def _camera_crops(config, specifications):
    regions = {}
    for spec in specifications:
        camera, _, rectangle = spec.partition("=")
        if camera not in config.cameras:
            raise ValueError(f"Crop camera {camera!r} is not calibrated")
        bounds = tuple(map(int, rectangle.split(",")))
        if len(bounds) != 4:
            raise ValueError("Expected CAMERA=x0,y0,x1,y1")
        x0, y0, x1, y1 = bounds
        intrinsics = config.cameras[camera].intrinsics
        if not (0 <= x0 < x1 <= intrinsics.width and 0 <= y0 < y1 <= intrinsics.height):
            raise ValueError(f"Invalid crop {bounds} for {camera}")
        regions.setdefault(camera, []).append(bounds)
    return regions


def build_runtime(config: RoomConfig, *, detector=None, sources=None, store=None,
                  references=(), person_threshold=None,
                  camera_crops=(), item_tags=(),
                  clock: Clock = DEFAULT_CLOCK) -> Runtime:
    """Everything the loop needs, from a configuration. Any part can be supplied instead."""
    if config.runtime is None:
        raise ValueError("the configuration has no runtime section: nothing says where frames come from")
    if not config.is_calibrated:
        raise ValueError("the configuration has no calibrated cameras; calibrate them first "
                         "with python -m perception.calibrate")
    regions = _camera_crops(config, camera_crops)
    if detector is None:
        if config.detector is None:
            raise ValueError("the configuration has no detector section")
        detector = config.detector.build().load()
        if detector.reference_check is not None:
            log.info(detector.reference_check.detail)
    codes = {}
    if regions:
        from .detection.tiling import CameraCropDetector
        detector = CameraCropDetector(detector, regions)
    if references or person_threshold is not None:
        detector, codes = _visual_evidence(config, detector, references, person_threshold)
    if item_tags:
        from .detection.item_tags import configure_tags
        detector = configure_tags(config, detector, item_tags, codes)
    if store is None:
        database = Path(config.runtime.database)
        database.parent.mkdir(parents=True, exist_ok=True)
        store = ItemStore(database, clock=clock)
    if sources is None:
        sources = {name: open_source(name, spec, clock=clock)
                   for name, spec in config.runtime.streams.items() if name in config.cameras}
    closed = store.close_open_sightings()
    if closed:
        log.info(f"closed {closed} sightings left open by the previous run")
    pipeline = PerceptionPipeline.from_config(config, detector, store)
    for item in config.items:
        if item.item_id in codes:
            pipeline.tracker.register_item(item.item_id, item.label, codes[item.item_id])
    markers = config.permanent_marker_ids()
    monitor = None
    if config.marker_layout is not None and markers:
        monitor = DriftMonitor(config.cameras, config.marker_layout, markers,
                               budget_px=config.runtime.drift_budget_px,
                               dictionary=config.runtime.aruco_dictionary)
    return Runtime(config, pipeline, sources, clock, monitor)


def main(argv=None) -> int:
    """Run the server and return its exit code.

    1 means startup failed, 2 means the configuration is missing or invalid,
    and 3 means consecutive sweep failures reached the configured limit.
    """
    parser = argparse.ArgumentParser(prog="python -m perception.run", description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="the installation's room.json")
    parser.add_argument("--sweeps", type=int, default=None, help="stop after this many sweeps")
    parser.add_argument("--log-file", default=None, help="also write the log here")
    parser.add_argument("--verbose", action="store_true", help="log every sweep")
    parser.add_argument("--reference", action="append", default=[], metavar="ITEM_ID=CROP",
                        help="experimental local reference crop, repeat per item")
    parser.add_argument("--person-threshold", type=float, help="enable local anonymous YOLOS person boxes")
    parser.add_argument("--item-tag", action="append", default=[], metavar="ITEM_ID=MARKER_ID",
                        help="track a category by enrolled ArUco tags, repeat for each item")
    parser.add_argument("--camera-crop", action="append", default=[], metavar="CAMERA=X0,Y0,X1,Y1",
                        help="experimental extra detector pass within a native-resolution camera region")
    options = parser.parse_args(argv)

    handlers = [logging.StreamHandler()]
    if options.log_file:
        handlers.append(logging.FileHandler(options.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.DEBUG if options.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)

    try:
        config = RoomConfig.load(options.config)
    except (FileNotFoundError, ValueError) as error:
        log.error(str(error))
        return 2
    for note in config.warnings():
        log.warning(note)
    try:
        runtime = build_runtime(config, references=options.reference, camera_crops=options.camera_crop,
                                item_tags=options.item_tag,
                                person_threshold=options.person_threshold)
    except Exception as error:  # noqa: BLE001 - report why the server cannot start, then stop
        log.error(f"cannot start: {type(error).__name__}: {error}")
        return 1
    log.info(f"running: {len(runtime.sources)} cameras, {len(config.items)} items, "
             f"a sweep every {config.runtime.sweep_interval_s:g} s, events to {config.runtime.database}")
    try:
        runtime.run(options.sweeps)
    except SweepFailure as error:
        log.error("stopping after %s", error)
        return 3
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
