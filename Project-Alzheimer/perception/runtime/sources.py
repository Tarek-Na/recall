"""Where frames come from: USB cameras, network streams, or recorded video.

A live stream is read continuously on its own thread, keeping only the newest
frame. Reading one frame per sweep straight from ``cv2.VideoCapture`` does not
work for network cameras: the stream buffers, and a sweep every two seconds
would be handed frames from progressively further in the past. The reader also
reconnects after a dropped stream, with backoff, because a camera that reboots
at 3 a.m. must not take the system down until someone notices.

Every frame carries the time it was captured, so the caller can refuse one that
is too old. A frozen stream that keeps returning its last image would otherwise
pass for a room in which nothing moves.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

from ..clock import DEFAULT_CLOCK, Clock


@dataclass(frozen=True)
class SourceHealth:
    frames: int
    reconnects: int
    last_frame_at: float | None
    last_error: str | None


STREAM_TIMEOUT_MS = 10_000
"""How long opening or reading a network stream may block before it is given up.

OpenCV's own limit is about thirty seconds, during which a hung camera holds
the reader thread and no reconnect can begin.
"""


def _default_capture(spec):
    import cv2

    if isinstance(spec, str) and "://" in spec:
        return cv2.VideoCapture(spec, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_TIMEOUT_MS,
                                                       cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_TIMEOUT_MS])
    return cv2.VideoCapture(spec)


def redact(spec) -> str:
    """A stream spec fit to print: ``rtsp://user:secret@host`` becomes ``rtsp://user:***@host``."""
    # Greedy to the last "@" before the host: passwords may contain "@" themselves.
    return re.sub(r"(://[^:/@\s]+):[^/\s]*@", r"\1:***@", str(spec))


class VideoFileSource:
    """A recording, frame by frame: each read returns the next frame, stamped now.

    For replaying a session through the pipeline, not for live use. Returns
    ``None`` once the file is exhausted.
    """

    def __init__(self, name: str, path: str, *, clock: Clock = DEFAULT_CLOCK,
                 capture_factory: Callable = _default_capture) -> None:
        self.name = name
        self.path = path
        self.clock = clock
        self._capture = capture_factory(path)
        self._frames = 0
        if not self._capture.isOpened():
            raise OSError(f"{name}: cannot open video file {path}")

    def read(self):
        ok, frame = self._capture.read()
        if not ok:
            return None, None
        self._frames += 1
        return frame, self.clock.now()

    def health(self) -> SourceHealth:
        return SourceHealth(self._frames, 0, None, None)

    def close(self) -> None:
        self._capture.release()


class LiveSource:
    """A camera or network stream, read on a background thread; ``read`` gives the newest frame."""

    def __init__(self, name: str, spec, *, clock: Clock = DEFAULT_CLOCK,
                 capture_factory: Callable = _default_capture,
                 max_backoff_s: float = 30.0, sleep: Callable = time.sleep) -> None:
        self.name = name
        self.spec = spec
        self.clock = clock
        self._factory = capture_factory
        self._max_backoff_s = max_backoff_s
        self._sleep = sleep
        self._lock = threading.Lock()
        self._latest = (None, None)
        self._frames = 0
        self._reconnects = 0
        self._last_error: str | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"camera-{name}", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        backoff = 1.0
        while self._running:
            capture = None
            try:
                capture = self._factory(self.spec)
                if not capture.isOpened():
                    raise OSError(f"cannot open {redact(self.spec)}")
                failures = 0
                while self._running:
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        with self._lock:
                            self._latest = (frame, self.clock.now())
                            self._frames += 1
                        backoff, failures = 1.0, 0
                    else:
                        failures += 1
                        if failures >= 25:
                            raise OSError("stream stopped delivering frames")
                        self._sleep(0.02)
            except Exception as error:  # noqa: BLE001 - any failure means reconnect
                with self._lock:
                    self._last_error = redact(f"{type(error).__name__}: {error}")
            finally:
                if capture is not None:
                    capture.release()
            if self._running:
                self._reconnects += 1
                self._sleep(backoff)
                backoff = min(backoff * 2.0, self._max_backoff_s)

    def read(self):
        """``(frame, captured_at)`` for the newest frame, or ``(None, None)`` before the first."""
        with self._lock:
            return self._latest

    def health(self) -> SourceHealth:
        with self._lock:
            return SourceHealth(self._frames, self._reconnects, self._latest[1], self._last_error)

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=5.0)


def open_source(name: str, spec, *, clock: Clock = DEFAULT_CLOCK, capture_factory: Callable = _default_capture):
    """A device index or a URL is live; anything else is taken to be a video file."""
    if isinstance(spec, int) or (isinstance(spec, str) and "://" in spec):
        return LiveSource(name, spec, clock=clock, capture_factory=capture_factory)
    return VideoFileSource(name, spec, clock=clock, capture_factory=capture_factory)
