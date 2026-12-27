"""Draw boxes around the items in room photographs, in a plain OpenCV window.

No labelling platform, account or upload: the photographs are of someone's
home, and they stay on this machine. Run it with::

    python -m experiments.room_photos label

Controls, also shown in the window:

========  ==========================================================
key       action
========  ==========================================================
1-5       choose the item: glasses, keys, wallet, remote, phone
drag      draw a box around one instance of the chosen item
right     (click) delete the box under the pointer
u         undo the last box
c         mark the photo incomplete (some item left unboxed) or back
n, space  save and go to the next photo
p         save and go to the previous photo
q, Esc    save and quit
========  ==========================================================

Moving on from a photo **saves it**, including a photo with no boxes: that
records "checked, none of the items is here", which is exactly the kind of
photo needed to count false alarms.
"""

from __future__ import annotations

from dataclasses import dataclass

from .labels import ITEMS, LabelledBox, PhotoLabels

MIN_DRAG_PX = 3.0
"""Shorter drags, in screen pixels, are treated as stray clicks rather than boxes."""

ITEM_COLOURS_BGR = {
    "glasses": (255, 170, 0),
    "keys": (0, 200, 255),
    "wallet": (180, 90, 255),
    "remote": (80, 220, 80),
    "phone": (60, 60, 255),
}


@dataclass
class LabelSession:
    """Editing state for one photograph, in its own pixels.

    Screen coordinates are converted by ``display_scale`` -- the factor the
    photograph was shrunk by to fit the window -- so boxes are always stored
    in the original photograph's pixels, whatever the screen size.
    """

    labels: PhotoLabels
    display_scale: float = 1.0
    item: str = ITEMS[0]

    def select_item(self, key: str) -> bool:
        if key.isdigit() and 1 <= int(key) <= len(ITEMS):
            self.item = ITEMS[int(key) - 1]
            return True
        return False

    def to_photo(self, point) -> tuple[float, float]:
        return (point[0] / self.display_scale, point[1] / self.display_scale)

    def add_box(self, start, end) -> LabelledBox | None:
        """A box from a drag between two screen points, clipped to the photograph."""
        if max(abs(end[0] - start[0]), abs(end[1] - start[1])) < MIN_DRAG_PX:
            return None
        (ax, ay), (bx, by) = self.to_photo(start), self.to_photo(end)
        x1, x2 = sorted((min(max(ax, 0.0), self.labels.width), min(max(bx, 0.0), self.labels.width)))
        y1, y2 = sorted((min(max(ay, 0.0), self.labels.height), min(max(by, 0.0), self.labels.height)))
        if x2 <= x1 or y2 <= y1:
            return None
        box = LabelledBox(self.item, (x1, y1, x2, y2))
        self.labels.boxes.append(box)
        return box

    def undo(self) -> LabelledBox | None:
        return self.labels.boxes.pop() if self.labels.boxes else None

    def delete_at(self, point) -> LabelledBox | None:
        """Remove the smallest box containing a screen point: the one the user most likely meant."""
        x, y = self.to_photo(point)
        containing = [box for box in self.labels.boxes
                      if box.xyxy[0] <= x <= box.xyxy[2] and box.xyxy[1] <= y <= box.xyxy[3]]
        if not containing:
            return None
        target = min(containing, key=lambda b: (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]))
        self.labels.boxes.remove(target)
        return target

    def toggle_complete(self) -> bool:
        self.labels.complete = not self.labels.complete
        return self.labels.complete


def fit_scale(width: int, height: int, max_width: int = 1600, max_height: int = 900) -> float:
    return min(1.0, max_width / width, max_height / height)


def run_labeller(photos, root, max_width: int = 1600, max_height: int = 900) -> int:
    """Open each photograph in turn for labelling. Returns how many were saved."""
    import cv2

    from .labels import camera_for, load_labels, load_photo, new_labels, save_labels, StaleLabelsError

    window = "room photos - label the items"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    index, saved = 0, 0
    drag = {"start": None, "now": None}

    while 0 <= index < len(photos):
        path = photos[index]
        image = load_photo(path)
        try:
            labels = load_labels(path) or new_labels(path)
        except StaleLabelsError as error:
            print(f"{error}; starting it afresh")
            labels = new_labels(path)
        scale = fit_scale(labels.width, labels.height, max_width, max_height)
        shown = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        session = LabelSession(labels, scale)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                drag["start"], drag["now"] = (x, y), (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and drag["start"] is not None:
                drag["now"] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and drag["start"] is not None:
                session.add_box(drag["start"], (x, y))
                drag["start"] = drag["now"] = None
            elif event == cv2.EVENT_RBUTTONDOWN:
                session.delete_at((x, y))

        cv2.setMouseCallback(window, on_mouse)
        action = None
        while action is None:
            canvas = shown.copy()
            for box in session.labels.boxes:
                x1, y1, x2, y2 = (int(round(v * scale)) for v in box.xyxy)
                colour = ITEM_COLOURS_BGR[box.label]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(canvas, box.label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
            if drag["start"] is not None:
                cv2.rectangle(canvas, drag["start"], drag["now"], ITEM_COLOURS_BGR[session.item], 1)
            status = (f"[{index + 1}/{len(photos)}] {camera_for(path, root) or '-'}/{path.name} | "
                      f"item: {session.item} | boxes: {len(session.labels.boxes)} | "
                      f"{'complete' if session.labels.complete else 'INCOMPLETE'}")
            help_line = "1-5 item  drag box  right-click delete  u undo  c complete  n/space next  p prev  q quit"
            for row, text in enumerate((status, help_line)):
                cv2.putText(canvas, text, (8, 20 + 20 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(canvas, text, (8, 20 + 20 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                action = "quit"
            elif key == 255:
                continue
            elif session.select_item(chr(key)):
                continue
            elif chr(key) == "u":
                session.undo()
            elif chr(key) == "c":
                session.toggle_complete()
            elif chr(key) in ("n", " ") or key == 13:
                action = "next"
            elif chr(key) == "p":
                action = "previous"
            elif chr(key) == "q" or key == 27:
                action = "quit"

        save_labels(session.labels, path)
        saved += 1
        if action == "quit":
            break
        index += 1 if action == "next" else -1
        index = max(index, 0)

    cv2.destroyAllWindows()
    return saved
