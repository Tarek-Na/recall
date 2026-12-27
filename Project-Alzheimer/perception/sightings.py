"""What the server is seeing that it cannot name, and telling it what is not an item.

    python -m perception.sightings --config config/room.json
    python -m perception.sightings --config config/room.json dismiss track_0007 --note "picture frame"
    python -m perception.sightings --config config/room.json dismiss --all-visible --note "survey"
    python -m perception.sightings --config config/room.json dismissals
    python -m perception.sightings --config config/room.json restore 3

The detector's worst false alarms repeat -- a picture frame that reads as a
phone reads as one all day -- and nothing but a person can say it is not one.
See "Dismissals" in :mod:`perception.storage.store` for what a dismissal does
and what it costs.

**At installation**, put every item the system should find out of sight, run
the server for ten minutes, and look at the list: everything on it is
something the detector mistakes for an item. ``dismiss --all-visible`` dismisses
them all. After that, dismiss one at a time, when a wrong claim is heard.

The server picks a dismissal up within one sweep; it does not need restarting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import RoomConfig
from .storage import DEFAULT_DISMISSAL_RADIUS_M, ItemStore
from .storage.store import KIND_PHRASES, STATUS_VISIBLE


def _database(options) -> Path:
    if options.database:
        return Path(options.database)
    if options.config:
        config = RoomConfig.load(options.config)
        if config.runtime is not None:
            return Path(config.runtime.database)
    raise ValueError("say which database: --database, or --config with a runtime section")


def _labels(store: ItemStore) -> list[str]:
    return sorted({item["label"] for item in store.items()} | set(KIND_PHRASES))


def list_sightings(store: ItemStore, limit: int = 20) -> list:
    """Unidentified sightings of every kind, visible ones first."""
    sightings = [s for label in _labels(store) for s in store.unidentified_sightings(label, limit=limit)]
    sightings.sort(key=lambda s: (s.status != STATUS_VISIBLE, s.age_seconds))
    return sightings[:limit]


def _command_list(store: ItemStore, options) -> int:
    sightings = list_sightings(store, options.limit)
    if not sightings:
        print("nothing seen that could not be identified")
    for sighting in sightings:
        x, y, z = sighting.position_world
        print(f"{sighting.track_id}  {sighting.describe()}  at ({x:.2f}, {y:.2f}, {z:.2f})")
    dismissals = store.dismissals()
    if dismissals:
        print(f"\n{len(dismissals)} dismissal(s) in force; see 'dismissals'")
    return 0


def _command_dismiss(store: ItemStore, options) -> int:
    if options.all_visible:
        targets = [s.track_id for s in list_sightings(store, limit=1000) if s.status == STATUS_VISIBLE]
        if not targets:
            print("nothing unidentified is visible right now")
            return 0
    elif options.track_id:
        targets = [options.track_id]
    else:
        print("name a track from the list, or pass --all-visible", file=sys.stderr)
        return 2
    for track_id in targets:
        dismissal = store.dismiss_sighting(track_id, radius_m=options.radius_m, note=options.note)
        print(f"dismissed {track_id}: {dismissal.describe()}")
    return 0


def _command_dismissals(store: ItemStore, options) -> int:
    dismissals = store.dismissals(include_removed=options.all)
    if not dismissals:
        print("no dismissals")
    for dismissal in dismissals:
        print(dismissal.describe())
    return 0


def _command_restore(store: ItemStore, options) -> int:
    if store.remove_dismissal(options.dismissal_id):
        print(f"dismissal #{options.dismissal_id} removed; that spot is watched for its kind again")
        return 0
    print(f"no dismissal #{options.dismissal_id} in force", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m perception.sightings", description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="room.json; its runtime section names the database")
    parser.add_argument("--database", help="the item database, instead of --config")
    commands = parser.add_subparsers(dest="command")

    listing = commands.add_parser("list", help="unidentified sightings, visible first (the default)")
    listing.add_argument("--limit", type=int, default=20)

    dismiss = commands.add_parser("dismiss", help="say that a sighting is not an item")
    dismiss.add_argument("track_id", nargs="?")
    dismiss.add_argument("--all-visible", action="store_true", help="every unidentified sighting visible now")
    dismiss.add_argument("--radius-m", type=float, default=DEFAULT_DISMISSAL_RADIUS_M)
    dismiss.add_argument("--note", help="what it really is, for whoever reads the list later")

    dismissals = commands.add_parser("dismissals", help="the dismissals in force")
    dismissals.add_argument("--all", action="store_true", help="include removed ones")

    restore = commands.add_parser("restore", help="take a dismissal back")
    restore.add_argument("dismissal_id", type=int)

    options = parser.parse_args(argv)
    command = options.command or "list"
    if command == "list" and not hasattr(options, "limit"):
        options.limit = 20
    try:
        path = _database(options)
        read_only = command in ("list", "dismissals")
        with ItemStore(path, read_only=read_only) as store:
            return {"list": _command_list, "dismiss": _command_dismiss, "dismissals": _command_dismissals,
                    "restore": _command_restore}[command](store, options)
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
