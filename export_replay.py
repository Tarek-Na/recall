"""Export only synthetic scenarios to a standalone page. No live database access."""
import json
from pathlib import Path

from recall_demo import simulated_home, DEFAULT_ROOM_FILE
from evaluate_guidance import tag_options
from perception.detection import SceneObject
from perception.simulation import default_room


def scenarios():
    cases = []
    for title, question, delay in [
        ("Glasses", "Where are my glasses?", 0),
        ("Remote", "Find the TV remote", 0),
        ("Moved remote", "Find the TV remote", 0),
        ("Phone", "Where is my phone?", 0),
        ("Marked phone", "Where is my phone?", 0),
        ("Keys", "Where are my keys?", 0),
        ("Stale sighting", "Where are my glasses?", 600),
    ]:
        moved = title == "Moved remote"
        options = {}
        if title == "Marked phone":
            room = default_room()
            options = tag_options(55, 2, .55)
            options["objects"] = [
                SceneObject("target", "phone", room.point_on("dining_table"), .15),
                SceneObject("lookalike", "phone", room.point_on("kitchen_counter"), .15),
            ]
            options["seed"] = 0
        with simulated_home(perfect=moved, **options) as home:
            start = home.xy
            home.clock.advance(delay)

            moved_at = []

            def move_remote(elapsed):
                # Fire once, on the first control step at or after 2 s.
                if not moved_at and elapsed >= 2.:
                    moved_at.append(elapsed)
                    home.pipeline.detector.move("remote", default_room().point_on("kitchen_counter"))
                return True

            response, result = home.ask(question, keep_going=move_remote if moved else None)
            area = response.area
            cases.append(dict(title=title, question=question, answer=response.text,
                              route=result.trajectory if result and result.trajectory else [(0, *start)],
                              centre=area.centre_xy if area else None, radius=area.radius_m if area else None,
                              age=area.age_seconds if area else None,
                              end=(result.phrase or result.reason) if result else "No destination issued"))
    return cases


def main():
    config = json.loads(DEFAULT_ROOM_FILE.read_text())
    data = dict(cases=scenarios(), furniture=config["surfaces"][1:], **config["room"])
    page = Path(__file__).with_name("replay.template.html").read_text(encoding="utf-8")
    Path(__file__).with_name("Recall.html").write_text(
        page.replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c")), encoding="utf-8")


if __name__ == "__main__":
    main()
