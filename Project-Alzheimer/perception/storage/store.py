"""Where things are, when we last knew, and how sure we were.

Spec §6. Two ideas shape this module, and both are about honesty rather than
about databases.

**Writes are event-driven, not per-frame.** Polling a tracker at 5 Hz and
storing the result produces tens of thousands of near-identical rows a day and
buries the three that matter. Only meaningful changes are recorded: an object
*appeared*, *moved* beyond a threshold that ignores estimation jitter, or
*disappeared*.

**Disappearance is the most valuable event in the system.** Spec §6 says so
directly: "Last seen on the counter at 14:32, not visible since" is precisely
what the person needs to hear, and it is only possible if absence is recorded
as an event rather than inferred from silence. So the schema has a row type
with no position, and :meth:`ItemStore.where_is` distinguishes "I can see it"
from "I saw it and then it went" from "I have never seen it".

The design that follows from that
---------------------------------
The table is an **append-only event log**, not a mutable current-position
table. A current-position table cannot represent "gone", cannot answer "where
was it before", and loses the history the report needs. Current state is
derived from the log, which is cheap with the right index and always
consistent with what was actually observed.

:meth:`ItemStore.where_is` never returns a bare coordinate and never returns
``None``. It returns an :class:`ItemStatus` that always carries the age of the
information and a status, including for items that have never been seen --
spec §6: the caller must get the unknown case "without needing special-case
handling". An interaction layer that forgets to check a flag should still find
it impossible to state a stale position as a current fact.

Sharing the file
----------------
The perception server writes; the interaction layer, a separate process, reads.
The server's store puts the database in write-ahead-log mode, and readers open
it with ``read_only=True``. In SQLite's default journal mode a reader holding a
read open blocks every write, and the writer's commits in turn stall readers:
measured with a busy writer, answering "where is everything" for twenty items
took a median of 1.7 s against 1 ms uncontended. In WAL mode the same question
took 2 ms (15 ms worst), and neither side waits for the other. A read-only store
cannot write by accident -- SQLite refuses -- and never touches the schema.
WAL needs a local disk: keep the database off network shares.

Dismissals
----------
An open-vocabulary detector's worst false alarms repeat: a picture frame that
reads as a phone from one camera reads as one every frame, is confirmed like a
real object, and -- measured in the synthetic room -- is announced within half
a minute and kept up for the rest of the day. Nothing in the tracker can tell
it from a phone, because the only evidence is the detector's.

So a person can say so. A *dismissal* records that the thing of a given kind
at a given spot is not one, and from then on it is not reported: the tracker
stops binding it, the sightings it produced are left out of every answer, and
an item position that rested only on it is disregarded. Its cost is plain and
deliberate: a real phone put down within the radius is not reported either,
which makes the answer "I don't know" -- never a wrong place.
"""

from __future__ import annotations

import json
import sqlite3
from functools import wraps
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..clock import DEFAULT_CLOCK, Clock
from ..geometry.estimator import PositionFix

# How far an object must move before it is worth a row. Below this, movement
# is indistinguishable from estimation jitter -- the multi-view path's own
# noise is a few centimetres, and the single-view path's is worse. Recording
# jitter as movement would fill the log with an object apparently twitching on
# a table it has not left.
DEFAULT_MOVEMENT_THRESHOLD_M = 0.15

# How long after the last position report an item may still be called
# "currently visible". Beyond this the tracker has stopped confirming it, and
# claiming visibility would be asserting something no longer checked.
DEFAULT_VISIBLE_TIMEOUT_S = 10.0

EVENT_APPEARED = "appeared"
EVENT_MOVED = "moved"
EVENT_DISAPPEARED = "disappeared"

STATUS_VISIBLE = "visible"
STATUS_SEEN_EARLIER = "seen_earlier"
STATUS_UNKNOWN = "unknown"

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    item_id       TEXT PRIMARY KEY,
    label         TEXT NOT NULL,
    display_name  TEXT NOT NULL,
    registered_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS item_aliases (
    item_id TEXT NOT NULL REFERENCES items(item_id),
    name TEXT NOT NULL,
    PRIMARY KEY (item_id, name)
);

-- Append-only. A row is an event, not a state. Rows are never updated or
-- deleted, so the log is always a truthful record of what was observed.
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id         TEXT NOT NULL REFERENCES items(item_id),
    event           TEXT NOT NULL
                    CHECK (event IN ('appeared', 'moved', 'disappeared')),
    timestamp       REAL NOT NULL,
    -- NULL for 'disappeared': there is no position, and storing the last
    -- known one here would make a departure indistinguishable from a sighting.
    x               REAL,
    y               REAL,
    z               REAL,
    confidence      REAL,
    method          TEXT,
    camera_names    TEXT,
    surface_name    TEXT,
    surface_assumed INTEGER,
    track_id        TEXT,
    quality         TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_item_time
    ON events (item_id, timestamp DESC, id DESC);

-- Objects of a known kind that could not be tied to a registered item: "a pair
-- of glasses", not "your reading glasses". Keyed by track, because that is all
-- the identity such a sighting has. Append-only, with the same event rules as
-- items, plus 'identified' for a track later bound to an item -- after which
-- the item's own events carry it.
CREATE TABLE IF NOT EXISTS sightings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id        TEXT NOT NULL,
    label           TEXT NOT NULL,
    event           TEXT NOT NULL
                    CHECK (event IN ('appeared', 'moved', 'disappeared', 'identified')),
    timestamp       REAL NOT NULL,
    x               REAL,
    y               REAL,
    z               REAL,
    confidence      REAL,
    method          TEXT,
    camera_names    TEXT,
    surface_name    TEXT,
    surface_assumed INTEGER,
    item_id         TEXT,
    quality         TEXT
);

CREATE INDEX IF NOT EXISTS idx_sightings_label_time
    ON sightings (label, timestamp DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_sightings_track_time
    ON sightings (track_id, timestamp DESC, id DESC);

-- Not an event log: when the tracker last confirmed each subject still where the
-- log says it is. One row per subject ('item:<id>' or 'track:<id>'), overwritten.
-- Without it a stationary object -- one 'appeared' row, then nothing, because
-- nothing changed -- would read as unseen within seconds while in plain view.
CREATE TABLE IF NOT EXISTS last_confirmed (
    subject   TEXT PRIMARY KEY,
    timestamp REAL NOT NULL
);

-- "The thing of this kind at this spot is not one." Written by a person, never
-- by the server; see "Dismissals" in the module docstring. Removal is recorded
-- rather than deleting the row, so it can be seen that a spot was once dismissed.
-- Settings the server publishes for every reader of this file, so that a
-- separate process answering questions applies the same rules the server does.
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dismissals (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    label      TEXT NOT NULL,
    x          REAL NOT NULL,
    y          REAL NOT NULL,
    z          REAL NOT NULL,
    radius_m   REAL NOT NULL CHECK (radius_m > 0),
    created_at REAL NOT NULL,
    note       TEXT,
    removed_at REAL
);
"""

EVENT_IDENTIFIED = "identified"

DEFAULT_DISMISSAL_RADIUS_M = 0.3
"""How far around a dismissed spot its kind is disregarded.

Twice the movement threshold. A false alarm's position is steady -- the same
pixels resolve to the same point each frame -- so this is about the spot, not
about estimation noise; larger hides more of the room from that kind of item.
"""

DEFAULT_UNIDENTIFIED_WINDOW_S = 24 * 3600.0
"""How far back an unidentified sighting is still worth mentioning."""

KIND_PHRASES = {
    "glasses": "a pair of glasses",
    "keys": "some keys",
    "wallet": "a wallet",
    "remote": "a remote control",
    "phone": "a phone",
}
"""How to name an object known only by its kind, in a spoken answer."""


def _kind_phrase(label: str) -> str:
    return KIND_PHRASES.get(label, f"something that looked like a {label.replace('_', ' ')}")


def _where(surface_name: str | None, assumed: bool = False) -> str:
    """Where, in words -- hedged when the surface was assumed rather than measured.

    A single camera cannot tell a phone on the floor from one on a seat the
    surface model does not know about; its position is only as good as the
    assumption. Saying "on the floor" in the same words as a position
    triangulated to a centimetre would claim more than is known.
    """
    if not surface_name:
        return "somewhere I could see"
    place = f"on the {surface_name.replace('_', ' ')}"
    return f"probably {place}" if assumed else place


@dataclass(frozen=True)
class Sighting:
    """An object of a kind, seen but not identified as any registered item."""

    track_id: str
    label: str
    status: str
    """``visible`` or ``seen_earlier``."""
    position_world: np.ndarray
    age_seconds: float
    last_seen_at: float
    confidence: float | None
    camera_names: tuple[str, ...]
    surface_name: str | None
    surface_assumed: bool

    def describe(self) -> str:
        kind = _kind_phrase(self.label)
        if self.status == STATUS_VISIBLE:
            return f"I can see {kind} {_where(self.surface_name, self.surface_assumed)} right now, but I can't tell whose."
        return (f"I saw {kind} {_where(self.surface_name, self.surface_assumed)}, {_describe_age(self.age_seconds)}, "
                "but I couldn't tell whose.")

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "status": self.status,
            "position_world": self.position_world.tolist(),
            "age_seconds": self.age_seconds,
            "last_seen_at": self.last_seen_at,
            "confidence": self.confidence,
            "camera_names": list(self.camera_names),
            "surface_name": self.surface_name,
            "surface_assumed": self.surface_assumed,
            "description": self.describe(),
        }


@dataclass(frozen=True)
class Dismissal:
    """A person's word that the thing of ``label`` near ``position_world`` is not one."""

    id: int
    label: str
    position_world: np.ndarray
    radius_m: float
    created_at: float
    note: str | None = None
    removed_at: float | None = None

    @property
    def active(self) -> bool:
        return self.removed_at is None

    def covers(self, label: str, point_world) -> bool:
        if not self.active or label != self.label or point_world is None:
            return False
        distance = float(np.linalg.norm(np.asarray(point_world, dtype=float).reshape(3) - self.position_world))
        return distance <= self.radius_m

    def describe(self) -> str:
        x, y, z = self.position_world
        text = f"#{self.id}: not {_kind_phrase(self.label)} within {self.radius_m:g} m of ({x:.2f}, {y:.2f}, {z:.2f})"
        if self.note:
            text += f" -- {self.note}"
        if not self.active:
            text += " (removed)"
        return text


@dataclass(frozen=True)
class ItemStatus:
    """The answer to "where is my X", with the honesty built in.

    ``position_world`` is never present without ``age_seconds``. Spec §6:
    "Never return a last-known value stripped of its age; that is what turns a
    stale record into a confident lie."
    """

    item_id: str
    status: str
    """One of ``visible``, ``seen_earlier``, ``unknown``."""
    display_name: str | None = None
    position_world: np.ndarray | None = None
    age_seconds: float | None = None
    last_seen_at: float | None = None
    confidence: float | None = None
    method: str | None = None
    camera_names: tuple[str, ...] = ()
    surface_name: str | None = None
    surface_assumed: bool = False
    disappeared_at: float | None = None
    identity_basis: str | None = None
    """How the last position was tied to this item: ``appearance`` or ``unique_in_home``."""
    unidentified_sightings: tuple = ()
    """Objects of this item's kind seen more recently than the item itself, whose
    owner could not be told. Newest first. Only offered when the item is not
    currently visible -- they are the honest answer to "then have you seen any?"
    """

    def __post_init__(self) -> None:
        if self.position_world is not None:
            point = np.asarray(self.position_world, dtype=float).reshape(3)
            point.flags.writeable = False
            object.__setattr__(self, "position_world", point)
        if self.position_world is not None and self.age_seconds is None:
            raise ValueError(
                "an ItemStatus carrying a position must carry its age; "
                "a position without an age is exactly the stale-record-as-fact "
                "failure spec §6 forbids"
            )

    @property
    def is_known(self) -> bool:
        """True if there is any position to report at all."""
        return self.position_world is not None

    @property
    def age_minutes(self) -> float | None:
        return None if self.age_seconds is None else self.age_seconds / 60.0

    def describe(self) -> str:
        """A sentence in the register spec §1 requires.

        "The correct answer is 'your glasses were on the kitchen counter about
        ten minutes ago', never a bare coordinate."
        """
        # Every phrasing below is built to avoid agreeing a verb or a pronoun
        # with the item's name. "Glasses" and "keys" are plural, "phone" and
        # "wallet" are singular, and the display name comes from a
        # configuration file, so "your glasses was on the counter" is
        # otherwise waiting to happen. Speech output makes that more jarring
        # than it looks on a page.
        name = self.display_name or self.item_id

        if self.status == STATUS_UNKNOWN:
            answer = f"I don't know where to find {name}. I haven't seen it recently."
        elif self.status == STATUS_VISIBLE:
            return f"I can see {name} now, {_where(self.surface_name, self.surface_assumed)}."
        else:
            answer = f"I last saw {name} {_where(self.surface_name, self.surface_assumed)}, {_describe_age(self.age_seconds)}."

        if self.unidentified_sightings:
            latest = self.unidentified_sightings[0]
            kind, where = _kind_phrase(latest.label), _where(latest.surface_name, latest.surface_assumed)
            if latest.status == STATUS_VISIBLE and self.status == STATUS_UNKNOWN:
                answer += f" I can see {kind} {where} right now, but I can't tell whose."
            elif latest.status == STATUS_VISIBLE:
                answer += f" Right now I can see {kind} {where}, but I can't tell whose."
            else:
                lead = "I did see" if self.status == STATUS_UNKNOWN else "Since then I've seen"
                answer += (f" {lead} {kind} {where}, {_describe_age(latest.age_seconds)}, "
                           "but I couldn't tell whose.")
        return answer

    def to_dict(self) -> dict:
        """JSON-friendly, for the interaction layer across the process boundary."""
        return {
            "item_id": self.item_id,
            "display_name": self.display_name,
            "status": self.status,
            "position_world": (
                None if self.position_world is None else self.position_world.tolist()
            ),
            "age_seconds": self.age_seconds,
            "last_seen_at": self.last_seen_at,
            "confidence": self.confidence,
            "method": self.method,
            "camera_names": list(self.camera_names),
            "surface_name": self.surface_name,
            "surface_assumed": self.surface_assumed,
            "disappeared_at": self.disappeared_at,
            "identity_basis": self.identity_basis,
            "unidentified_sightings": [sighting.to_dict() for sighting in self.unidentified_sightings],
            "description": self.describe(),
        }


def _describe_age(age_seconds: float | None) -> str:
    """Vague, human phrasing. Deliberately not "612 seconds ago"."""
    if age_seconds is None:
        return "at some point"
    if age_seconds < 90:
        return "just now"
    minutes = age_seconds / 60.0
    if minutes < 50:
        return f"about {int(round(minutes / 5.0) * 5) or 5} minutes ago"
    hours = minutes / 60.0
    if hours < 24:
        return f"about {int(round(hours))} hour{'s' if round(hours) != 1 else ''} ago"
    days = hours / 24.0
    return f"about {int(round(days))} day{'s' if round(days) != 1 else ''} ago"


@dataclass(frozen=True)
class StoredEvent:
    """One row of the event log."""

    id: int
    item_id: str
    event: str
    timestamp: float
    position_world: np.ndarray | None
    confidence: float | None
    method: str | None
    camera_names: tuple[str, ...]
    surface_name: str | None
    surface_assumed: bool
    track_id: str | None
    quality: dict


def _consistent_read(method):
    """Keep position, last confirmation and dismissal checks on one WAL snapshot."""
    @wraps(method)
    def read(self, *args, **kwargs):
        db = self._connection
        if db.in_transaction:
            return method(self, *args, **kwargs)
        db.execute("BEGIN")
        try:
            return method(self, *args, **kwargs)
        finally:
            db.rollback()
    return read


def _atomic_fix(method):
    """Commit the confirmation and its optional event together, or neither."""
    @wraps(method)
    def write(self, *args, **kwargs):
        with self._connection:
            return method(self, *args, **kwargs)
    return write


class ItemStore:
    """SQLite-backed record of where items are, and when we last knew.

    The clock is injected so information age is testable without sleeping --
    spec §9: "Information age is computed against an injectable clock, so it is
    testable."
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        clock: Clock = DEFAULT_CLOCK,
        movement_threshold_m: float = DEFAULT_MOVEMENT_THRESHOLD_M,
        visible_timeout_s: float = DEFAULT_VISIBLE_TIMEOUT_S,
        unidentified_window_s: float = DEFAULT_UNIDENTIFIED_WINDOW_S,
        read_only: bool = False,
    ) -> None:
        self.path = str(path)
        self.read_only = bool(read_only)
        self.clock = clock
        self.movement_threshold_m = float(movement_threshold_m)
        self.visible_timeout_s = float(visible_timeout_s)
        self.unidentified_window_s = float(unidentified_window_s)

        if self.read_only:
            self._connection = _connect_read_only(self.path)
            self._connection.row_factory = sqlite3.Row
            return

        self._connection = sqlite3.connect(self.path)
        self._connection.row_factory = sqlite3.Row
        # Foreign keys are off by default in SQLite, which would let events be
        # written for items that were never registered.
        self._connection.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            # Persistent in the file, so readers get it too. See "Sharing the file".
            self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.executescript(SCHEMA)
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ItemStore":
        return self

    def __exit__(self, *exception) -> None:
        self.close()

    # -- registration ------------------------------------------------------

    def bind_room(self, name, width_m, depth_m, height_m, origin_marker_id):
        """Refuse reuse across different room definitions, without storing streams."""
        identity = json.dumps([name, float(width_m), float(depth_m), float(height_m),
                               origin_marker_id], separators=(",", ":"))
        with self._connection as db:
            db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES ('room_frame',?)",
                       (identity,))
            saved = db.execute("SELECT value FROM settings WHERE key='room_frame'").fetchone()
            if saved["value"] != identity:
                raise ValueError("Room frame differs from the stored map. Use a separate database.")

    @_atomic_fix
    def register_item(self, item_id: str, label: str, display_name: str | None = None,
                      *, aliases=None) -> None:
        """Record an item the system should look for.

        Registration is separate from observation: an item can be registered
        and never seen, which must produce a clean "I don't know" rather than
        an error.

        Registering again -- every server start does -- may change the display
        name but not the label. The item's recorded positions were sightings of
        a thing of that kind; relabelled, "the TV remote" would be answered with
        where a phone was seen. A different kind of item needs a new item id.
        """
        row = self._connection.execute("SELECT label FROM items WHERE item_id = ?", (item_id,)).fetchone()
        if row is not None and row["label"] != label:
            raise ValueError(
                f"item {item_id!r} is recorded as a {row['label']!r}; registering it as a {label!r} would "
                "report where the old kind of object was seen. Give the new item a new item_id."
            )
        self._connection.execute(
            "INSERT INTO items (item_id, label, display_name, registered_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(item_id) DO UPDATE SET display_name = excluded.display_name",
            (item_id, label, display_name or item_id, self.clock.now()),
        )
        if aliases is not None:
            if not isinstance(aliases, (list, tuple)) or any(
                    not isinstance(a, str) or not a.strip() for a in aliases):
                raise ValueError("aliases must be a list of nonempty names")
            self._connection.execute("DELETE FROM item_aliases WHERE item_id=?", (item_id,))
            self._connection.executemany("INSERT OR IGNORE INTO item_aliases VALUES (?,?)",
                                         ((item_id, alias.strip()) for alias in aliases))

    def publish_visible_timeout(self, seconds: float) -> None:
        """Set, for this process and every reader of the file, how long an unconfirmed object stays "visible".

        The right value depends on how often the server sweeps, which only the
        server knows: on a machine that takes 45 s a sweep, a 10 s window would
        turn every item into "I last saw it" between sweeps, and back.
        """
        if not seconds > 0:
            raise ValueError(f"visible timeout must be positive, got {seconds}")
        self.visible_timeout_s = float(seconds)
        self._connection.execute(
            "INSERT INTO settings (key, value) VALUES ('visible_timeout_s', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (repr(float(seconds)),)
        )
        self._connection.commit()

    def effective_visible_timeout(self) -> float:
        """The server's published window if there is one, else this store's own."""
        try:
            row = self._connection.execute("SELECT value FROM settings WHERE key = 'visible_timeout_s'").fetchone()
        except sqlite3.OperationalError:  # a database written before settings existed, opened read-only
            return self.visible_timeout_s
        return float(row["value"]) if row else self.visible_timeout_s

    @_consistent_read
    def items(self) -> list[dict]:
        items = {r["item_id"]: dict(r) for r in self._connection.execute("SELECT * FROM items")}
        # Also support read-only databases made before personal names were added.
        if self._connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='item_aliases'").fetchone():
            for key, name in self._connection.execute("SELECT item_id,name FROM item_aliases ORDER BY name"):
                items[key].setdefault("aliases", []).append(name)
        return list(items.values())

    # -- writing events ----------------------------------------------------

    @_atomic_fix
    def record_fix(
        self,
        item_id: str,
        fix: PositionFix,
        *,
        timestamp: float | None = None,
        track_id: str | None = None,
        identity_basis: str | None = None,
    ) -> str | None:
        """Record a position, but only if it is worth recording.

        Returns the event type written (``"appeared"`` or ``"moved"``), or
        ``None`` if the object has not meaningfully changed and nothing was
        stored. Spec §6: "Sub-threshold movement produces no stored record;
        supra-threshold movement does."

        Call this every time the tracker has a position; the decision about
        whether it is worth a row belongs here, not in the caller, so that the
        threshold is applied consistently.
        """
        when = self.clock.now() if timestamp is None else float(timestamp)
        subject = f"item:{item_id}"
        self._validate_fix(fix, when)
        # Two different questions, and they need two different rows. Whether
        # this is a return from absence is answered by the latest event of any
        # kind; how far it has moved is answered by the latest event that
        # carried a position. A departure row has no position, so looking only
        # at positioned rows would make a return from absence look like a tiny
        # movement and silently discard it.
        latest = self._last_event(item_id)
        if latest and when < self._last_seen(subject, latest.timestamp, None):
            return None
        self._confirm(subject, when)
        last_position = self._last_position_event(item_id)

        if last_position is None or (latest is not None and latest.event == EVENT_DISAPPEARED):
            # Never seen, or seen, gone, and now back. Both are appearances.
            event = EVENT_APPEARED
        else:
            moved = float(np.linalg.norm(fix.point_world - last_position.position_world))
            if moved < self.movement_threshold_m:
                if (last_position.surface_assumed == fix.surface_assumed
                        and last_position.surface_name == fix.surface_name
                        and last_position.quality.get("identity_basis") == identity_basis):
                    return None
                fix = replace(fix, quality={**fix.quality, "evidence_changed": True,
                                            "refined": _refines(last_position.surface_assumed, fix)})
            event = EVENT_MOVED

        self._write_event(item_id, event, when, fix=fix, track_id=track_id,
                          identity_basis=identity_basis)
        return event

    def record_disappearance(
        self, item_id: str, *, timestamp: float | None = None,
        track_id: str | None = None,
    ) -> bool:
        """Record that a tracked object is no longer visible anywhere.

        Returns True if an event was written, False if the item was already
        known to be gone. Spec §9: "an object that leaves is declared gone
        exactly once" -- the idempotence lives here so that a tracker which
        reports the absence repeatedly cannot fill the log.
        """
        when = self.clock.now() if timestamp is None else float(timestamp)
        last = self._last_event(item_id)
        if not np.isfinite(when):
            raise ValueError("Expected a finite timestamp")
        if last and when < self._last_seen(f"item:{item_id}", last.timestamp, None):
            return False

        if last is None:
            # Never seen in the first place. There is nothing to have left,
            # and writing a departure would imply a sighting that never
            # happened.
            return False
        if last.event == EVENT_DISAPPEARED:
            return False

        self._write_event(item_id, EVENT_DISAPPEARED, when, fix=None, track_id=track_id)
        return True

    def _write_event(
        self,
        item_id: str,
        event: str,
        timestamp: float,
        *,
        fix: PositionFix | None,
        track_id: str | None,
        identity_basis: str | None = None,
    ) -> None:
        if fix is None:
            values = (item_id, event, timestamp, None, None, None, None, None,
                      None, None, None, track_id, "{}")
        else:
            quality = dict(fix.quality)
            if identity_basis is not None:
                quality["identity_basis"] = identity_basis
            values = (
                item_id,
                event,
                timestamp,
                float(fix.point_world[0]),
                float(fix.point_world[1]),
                float(fix.point_world[2]),
                float(fix.confidence),
                fix.method,
                json.dumps(list(fix.camera_names)),
                fix.surface_name,
                int(bool(fix.surface_assumed)),
                track_id,
                json.dumps(_jsonable(quality)),
            )
        try:
            self._connection.execute(
                "INSERT INTO events (item_id, event, timestamp, x, y, z, confidence, "
                "method, camera_names, surface_name, surface_assumed, track_id, quality) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                values,
            )
        except sqlite3.IntegrityError as error:
            raise KeyError(
                f"cannot record an event for unregistered item {item_id!r}; "
                "call register_item() first"
            ) from error
        self._connection.commit()

    # -- unidentified sightings --------------------------------------------

    @_atomic_fix
    def record_sighting(self, track_id: str, label: str, fix: PositionFix, *,
                        timestamp: float | None = None) -> str | None:
        """Record where an unidentified object of ``label`` is, if it is worth a row.

        The same event-driven rules as :meth:`record_fix`, per track: an
        ``appeared`` row, then ``moved`` rows only beyond the movement threshold.
        """
        when = self.clock.now() if timestamp is None else float(timestamp)
        rows = self._sighting_rows(track_id)
        self._validate_fix(fix, when)
        if rows and when < self._last_seen(f"track:{track_id}", rows[0]["timestamp"], None):
            return None
        if rows and rows[0]["event"] == EVENT_IDENTIFIED:
            return None
        self._confirm(f"track:{track_id}", when)
        positioned = next((row for row in rows if row["x"] is not None), None)
        if positioned is None or rows[0]["event"] == EVENT_DISAPPEARED:
            event = EVENT_APPEARED
        else:
            last = np.array([positioned["x"], positioned["y"], positioned["z"]], dtype=float)
            if float(np.linalg.norm(fix.point_world - last)) < self.movement_threshold_m:
                if (bool(positioned["surface_assumed"]) == fix.surface_assumed
                        and positioned["surface_name"] == fix.surface_name):
                    return None
                fix = replace(fix, quality={**fix.quality, "evidence_changed": True,
                                            "refined": _refines(bool(positioned["surface_assumed"]), fix)})
            event = EVENT_MOVED
        self._write_sighting(track_id, label, event, when, fix=fix)
        return event

    def record_sighting_gone(self, track_id: str, *, timestamp: float | None = None) -> bool:
        """An unidentified object is no longer visible. Idempotent, like disappearance."""
        rows = self._sighting_rows(track_id)
        if not rows or rows[0]["event"] in (EVENT_DISAPPEARED, EVENT_IDENTIFIED):
            return False
        when = self.clock.now() if timestamp is None else float(timestamp)
        self._write_sighting(track_id, rows[0]["label"], EVENT_DISAPPEARED, when, fix=None)
        return True

    def record_sighting_identified(self, track_id: str, item_id: str, *,
                                   timestamp: float | None = None) -> bool:
        """An unidentified track turned out to be a registered item; its sighting closes."""
        rows = self._sighting_rows(track_id)
        if not rows or rows[0]["event"] == EVENT_IDENTIFIED:
            return False
        when = self.clock.now() if timestamp is None else float(timestamp)
        self._write_sighting(track_id, rows[0]["label"], EVENT_IDENTIFIED, when, fix=None, item_id=item_id)
        return True

    def close_open_sightings(self) -> int:
        """Close sightings a previous run left open. Returns how many.

        Track ids do not survive a restart, so an open sighting from the last
        run can never be updated or closed by the new one. Each is closed at the
        time it was last actually seen, not at the restart -- the log must not
        claim the object was in view while the server was down.
        """
        rows = self._connection.execute(
            "SELECT s.* FROM sightings s JOIN (SELECT track_id, MAX(id) AS last_id FROM sightings "
            "GROUP BY track_id) latest ON s.id = latest.last_id "
            "WHERE s.event NOT IN ('disappeared', 'identified')"
        ).fetchall()
        for row in rows:
            positioned = next((r for r in self._sighting_rows(row["track_id"]) if r["x"] is not None), None)
            seen_at = float(row["timestamp"]) if positioned is None else self._last_seen(
                f"track:{row['track_id']}", float(positioned["timestamp"]), None)
            self._write_sighting(row["track_id"], row["label"], EVENT_DISAPPEARED, seen_at, fix=None)
        return len(rows)

    # -- dismissals ----------------------------------------------------------

    def dismiss(self, label: str, point_world, *, radius_m: float = DEFAULT_DISMISSAL_RADIUS_M,
                note: str | None = None, timestamp: float | None = None) -> Dismissal:
        """Record that the thing of ``label`` around ``point_world`` is not one."""
        if radius_m <= 0:
            raise ValueError(f"radius_m must be positive, got {radius_m}")
        point = np.asarray(point_world, dtype=float).reshape(3)
        when = self.clock.now() if timestamp is None else float(timestamp)
        cursor = self._connection.execute(
            "INSERT INTO dismissals (label, x, y, z, radius_m, created_at, note) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (label, float(point[0]), float(point[1]), float(point[2]), float(radius_m), when, note),
        )
        self._connection.commit()
        return Dismissal(int(cursor.lastrowid), label, point, float(radius_m), when, note)

    def dismiss_sighting(self, track_id: str, *, radius_m: float = DEFAULT_DISMISSAL_RADIUS_M,
                         note: str | None = None, timestamp: float | None = None) -> Dismissal:
        """Dismiss the spot where an unidentified sighting was last placed."""
        positioned = next((row for row in self._sighting_rows(track_id) if row["x"] is not None), None)
        if positioned is None:
            raise KeyError(f"no sighting with a position for track {track_id!r}")
        return self.dismiss(positioned["label"], (positioned["x"], positioned["y"], positioned["z"]),
                            radius_m=radius_m, note=note, timestamp=timestamp)

    def remove_dismissal(self, dismissal_id: int, *, timestamp: float | None = None) -> bool:
        """Take a dismissal back. Returns False if there was no active one with that id."""
        when = self.clock.now() if timestamp is None else float(timestamp)
        cursor = self._connection.execute(
            "UPDATE dismissals SET removed_at = ? WHERE id = ? AND removed_at IS NULL", (when, int(dismissal_id))
        )
        self._connection.commit()
        return cursor.rowcount > 0

    def dismissals(self, *, include_removed: bool = False) -> list[Dismissal]:
        query = "SELECT * FROM dismissals" + ("" if include_removed else " WHERE removed_at IS NULL") + " ORDER BY id"
        return [
            Dismissal(int(row["id"]), row["label"], np.array([row["x"], row["y"], row["z"]], dtype=float),
                      float(row["radius_m"]), float(row["created_at"]), row["note"],
                      None if row["removed_at"] is None else float(row["removed_at"]))
            for row in self._connection.execute(query).fetchall()
        ]

    def dismissals_version(self) -> tuple:
        """Changes whenever a dismissal is added or removed; cheap enough to ask every sweep."""
        row = self._connection.execute(
            "SELECT COUNT(*), MAX(id), MAX(removed_at), COUNT(removed_at) FROM dismissals"
        ).fetchone()
        return tuple(row)

    def unidentified_sightings(self, label: str, *, since: float | None = None,
                               limit: int = 5) -> list[Sighting]:
        """Unidentified objects of ``label`` last seen after ``since``, newest first.

        Also bounded by ``unidentified_window_s``: a stray pair of glasses from
        last week is not an answer to anything. Tracks later identified as an
        item are left out -- their item's own events tell that story.
        """
        now = self.clock.now()
        earliest = now - self.unidentified_window_s
        if since is not None:
            earliest = max(earliest, float(since))
        rows = self._connection.execute(
            "SELECT * FROM sightings WHERE label = ? ORDER BY timestamp DESC, id DESC LIMIT 5000",
            (label,),
        ).fetchall()
        latest_by_track: dict[str, sqlite3.Row] = {}
        positioned_by_track: dict[str, sqlite3.Row] = {}
        for row in rows:
            latest_by_track.setdefault(row["track_id"], row)
            if row["x"] is not None:
                positioned_by_track.setdefault(row["track_id"], row)

        dismissals = self.dismissals()
        visible_timeout = self.effective_visible_timeout()
        sightings = []
        for track_id, latest in latest_by_track.items():
            positioned = positioned_by_track.get(track_id)
            if latest["event"] == EVENT_IDENTIFIED or positioned is None:
                continue
            point = (positioned["x"], positioned["y"], positioned["z"])
            if any(dismissal.covers(label, point) for dismissal in dismissals):
                continue
            gone = latest["event"] == EVENT_DISAPPEARED
            last_seen = self._last_seen(f"track:{track_id}", float(positioned["timestamp"]),
                                        float(latest["timestamp"]) if gone else None)
            if last_seen < earliest or not np.isfinite(last_seen) or last_seen > now:
                continue
            age = now - last_seen
            visible = not gone and age <= visible_timeout
            sightings.append(Sighting(
                track_id=track_id,
                label=label,
                status=STATUS_VISIBLE if visible else STATUS_SEEN_EARLIER,
                position_world=np.array([positioned["x"], positioned["y"], positioned["z"]], dtype=float),
                age_seconds=float(age),
                last_seen_at=last_seen,
                confidence=positioned["confidence"],
                camera_names=tuple(json.loads(positioned["camera_names"])) if positioned["camera_names"] else (),
                surface_name=positioned["surface_name"],
                surface_assumed=bool(positioned["surface_assumed"]),
            ))
        sightings.sort(key=lambda s: (s.status != STATUS_VISIBLE, s.age_seconds))
        return sightings[:limit]

    @staticmethod
    def _validate_fix(fix, timestamp):
        if not np.isfinite([*fix.point_world, fix.confidence, timestamp]).all():
            raise ValueError("Expected finite coordinates, confidence and timestamp")

    def _confirm(self, subject: str, timestamp: float) -> None:
        self._connection.execute(
            "INSERT INTO last_confirmed (subject, timestamp) VALUES (?, ?) "
            "ON CONFLICT(subject) DO UPDATE SET timestamp = MAX(timestamp, excluded.timestamp)",
            (subject, timestamp),
        )

    def _last_seen(self, subject: str, position_time: float, gone_at: float | None) -> float:
        """When the subject was last actually seen: its last row, or a later confirmation.

        A confirmation after a recorded departure cannot extend the sighting --
        whatever confirmed it then was not this departure's object -- so it is
        capped at the departure.
        """
        row = self._connection.execute(
            "SELECT timestamp FROM last_confirmed WHERE subject = ?", (subject,)
        ).fetchone()
        confirmed = float(row["timestamp"]) if row else position_time
        if gone_at is not None:
            confirmed = min(confirmed, gone_at)
        return max(position_time, confirmed)

    def _sighting_rows(self, track_id: str) -> list[sqlite3.Row]:
        return self._connection.execute(
            "SELECT * FROM sightings WHERE track_id = ? ORDER BY timestamp DESC, id DESC",
            (track_id,),
        ).fetchall()

    def _write_sighting(self, track_id: str, label: str, event: str, timestamp: float, *,
                        fix: PositionFix | None, item_id: str | None = None) -> None:
        if fix is None:
            position = (None,) * 8
            quality = "{}"
        else:
            position = (
                float(fix.point_world[0]), float(fix.point_world[1]), float(fix.point_world[2]),
                float(fix.confidence), fix.method, json.dumps(list(fix.camera_names)),
                fix.surface_name, int(bool(fix.surface_assumed)),
            )
            quality = json.dumps(_jsonable(fix.quality))
        self._connection.execute(
            "INSERT INTO sightings (track_id, label, event, timestamp, x, y, z, confidence, method, "
            "camera_names, surface_name, surface_assumed, item_id, quality) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (track_id, label, event, timestamp, *position, item_id, quality),
        )
        self._connection.commit()

    # -- querying ----------------------------------------------------------

    @_consistent_read
    def where_is(self, item_id: str) -> ItemStatus:
        """Where is this item, how old is that information, and how sure are we?

        Always returns an :class:`ItemStatus`. Never returns ``None``, never
        raises for an unknown item, never fabricates a position. Spec §6: the
        unknown case must arrive "without needing special-case handling".
        """
        row = self._connection.execute(
            "SELECT display_name, label FROM items WHERE item_id = ?", (item_id,)
        ).fetchone()
        display_name = row["display_name"] if row else None
        label = row["label"] if row else None

        last_position = self._last_position_event(item_id, label)
        if last_position is None:
            # Never observed. Registered or not, the answer is the same one --
            # plus anything of its kind seen that could not be identified.
            return ItemStatus(
                item_id=item_id, status=STATUS_UNKNOWN, display_name=display_name,
                unidentified_sightings=tuple(self.unidentified_sightings(label)) if label else (),
            )

        latest = self._last_event(item_id)
        now = self.clock.now()
        gone = latest is not None and latest.event == EVENT_DISAPPEARED
        # The position comes from the log; how recently it was true comes from
        # the last confirmation, which a stationary object keeps refreshing.
        last_seen = self._last_seen(f"item:{item_id}", last_position.timestamp,
                                    latest.timestamp if gone else None)
        # A suppressed newer fix must never renew the age of an older position.
        newest = self._last_position_event(item_id)
        superseded = newest is not None and newest.id != last_position.id
        if superseded:
            last_seen = last_position.timestamp
        age = now - last_seen

        if not np.isfinite(age) or age < 0:
            # A clock rollback can put a confirmation in the reader's future.
            return ItemStatus(item_id=item_id, status=STATUS_UNKNOWN, display_name=display_name)
        if gone or superseded:
            status = STATUS_SEEN_EARLIER
        elif age <= self.effective_visible_timeout():
            status = STATUS_VISIBLE
        else:
            # The tracker has stopped confirming it without reporting it gone
            # -- a crash, a camera outage. Not a sighting.
            status = STATUS_SEEN_EARLIER

        return ItemStatus(
            item_id=item_id,
            status=status,
            display_name=display_name,
            position_world=last_position.position_world,
            age_seconds=float(age),
            last_seen_at=last_seen,
            confidence=last_position.confidence,
            method=last_position.method,
            camera_names=last_position.camera_names,
            surface_name=last_position.surface_name,
            surface_assumed=last_position.surface_assumed,
            disappeared_at=latest.timestamp if gone else None,
            identity_basis=last_position.quality.get("identity_basis"),
            unidentified_sightings=(
                tuple(self.unidentified_sightings(label, since=last_seen))
                if label and status != STATUS_VISIBLE else ()
            ),
        )

    @_consistent_read
    def where_are(self, item_ids=None) -> dict[str, ItemStatus]:
        """:meth:`where_is` for several items, or for every registered item."""
        if item_ids is None:
            item_ids = [row["item_id"] for row in self.items()]
        return {item_id: self.where_is(item_id) for item_id in item_ids}

    def history(self, item_id: str, limit: int = 50) -> list[StoredEvent]:
        """Recent events for an item, newest first."""
        rows = self._connection.execute(
            "SELECT * FROM events WHERE item_id = ? ORDER BY timestamp DESC, id DESC LIMIT ?",
            (item_id, int(limit)),
        )
        return [_row_to_event(row) for row in rows]

    def event_count(self, item_id: str | None = None) -> int:
        """How many events are stored. The measure of write discipline."""
        if item_id is None:
            row = self._connection.execute("SELECT COUNT(*) AS n FROM events").fetchone()
        else:
            row = self._connection.execute(
                "SELECT COUNT(*) AS n FROM events WHERE item_id = ?", (item_id,)
            ).fetchone()
        return int(row["n"])

    # -- internals ---------------------------------------------------------

    def _last_event(self, item_id: str) -> StoredEvent | None:
        row = self._connection.execute(
            "SELECT * FROM events WHERE item_id = ? ORDER BY timestamp DESC, id DESC LIMIT 1",
            (item_id,),
        ).fetchone()
        return _row_to_event(row) if row else None

    def _last_position_event(self, item_id: str, label: str | None = None) -> StoredEvent | None:
        """The most recent event that actually carried a position.

        Given the item's ``label``, a position inside a dismissal is passed
        over unless it rested on appearance: that sighting was the dismissed
        thing, taken for the item because nothing said otherwise.
        """
        dismissals = self.dismissals() if label is not None else []
        rows = self._connection.execute(
            "SELECT * FROM events WHERE item_id = ? AND x IS NOT NULL ORDER BY timestamp DESC, id DESC",
            (item_id,),
        )
        for row in rows:
            event = _row_to_event(row)
            if (event.quality.get("identity_basis") != "appearance"
                    and any(d.covers(label, event.position_world) for d in dismissals)):
                continue
            return event
        return None


def _refines(recorded_was_assumed: bool, fix: PositionFix) -> bool:
    """A measured position arriving for one that rested on an assumed surface.

    Worth a row even when it lies within the movement threshold: the object has
    not moved, but what is known about where it is has changed, and the answer
    read back from the log -- "probably on the table" or "on the table" --
    would otherwise stay as vague as the first glimpse forever.
    """
    return recorded_was_assumed and not fix.surface_assumed


def _connect_read_only(path: str) -> sqlite3.Connection:
    """A connection that can read the server's database and cannot change it."""
    if path == ":memory:" or path.startswith("file:"):
        raise ValueError("a read-only store needs the path of the server's database file")
    if not Path(path).is_file():
        raise FileNotFoundError(f"no item database at {path}; has the perception server run yet?")
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def _row_to_event(row: sqlite3.Row) -> StoredEvent:
    has_position = row["x"] is not None
    return StoredEvent(
        id=int(row["id"]),
        item_id=row["item_id"],
        event=row["event"],
        timestamp=float(row["timestamp"]),
        position_world=(
            np.array([row["x"], row["y"], row["z"]], dtype=float) if has_position else None
        ),
        confidence=None if row["confidence"] is None else float(row["confidence"]),
        method=row["method"],
        camera_names=tuple(json.loads(row["camera_names"])) if row["camera_names"] else (),
        surface_name=row["surface_name"],
        surface_assumed=bool(row["surface_assumed"]),
        track_id=row["track_id"],
        quality=json.loads(row["quality"]) if row["quality"] else {},
    )


def _jsonable(value):
    """Quality dicts contain numpy scalars, which sqlite3/json cannot store."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value
