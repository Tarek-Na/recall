"""Export only synthetic scenarios to a standalone page. No live database access."""
import json
from pathlib import Path

from recall_demo import simulated_home, DEFAULT_ROOM_FILE


def scenarios():
    cases = []
    for title, question, delay in [
        ("Glasses", "Where are my glasses?", 0),
        ("Remote", "Find the TV remote", 0),
        ("Phone", "Where is my phone?", 0),
        ("Keys", "Where are my keys?", 0),
        ("Stale sighting", "Where are my glasses?", 600),
    ]:
        with simulated_home() as home:
            start = home.xy
            home.clock.advance(delay)
            response, result = home.ask(question)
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
