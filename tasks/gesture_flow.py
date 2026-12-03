"""Gesture dialogue for the table assistant: wake -> robot proposes -> confirm / cancel.

States and the ONLY gestures each one listens to (everything else is ignored):
    idle          open_palm -> listening (robot nods)
    listening     thumbs_up -> do the suggestion (set the table, or clear it when it is set)
                  point     -> select that item (robot hovers over it) -> target
                  thumbs_down -> idle                         (times out after LISTEN_TIMEOUT s)
    target        point     -> destination (robot hovers there) -> confirm
                  thumbs_down / open_palm -> idle
    confirm       thumbs_up -> move item; thumbs_down / open_palm -> idle
    busy          open_palm -> STOP; done() -> idle

update() returns actions for the arm, e.g. ("nod",), ("hover", xy), ("set_table",), ("clear_table",),
("move", src_xy, dst_xy), ("cancel",), ("stop",). xy = fingertip pixel (-> robot via vision/hand_point.py).
"""

from __future__ import annotations

LISTEN_TIMEOUT = 6.0
PROMPTS = {
    "idle": "show an OPEN PALM to wake me",
    "listening": "THUMBS UP: {suggestion}   POINT: pick an item   THUMBS DOWN: cancel",
    "target": "POINT where it should go   THUMBS DOWN: cancel",
    "confirm": "THUMBS UP: move it   THUMBS DOWN: cancel",
    "busy": "{busy}...   OPEN PALM: stop",
}


class GestureFlow:
    def __init__(self):
        self.state = "idle"
        self.table_set = False  # later: from vision (are there items on the table?)
        self.src = self.dst = None
        self.busy_with = ""
        self._t_state = 0.0

    @property
    def suggestion(self) -> str:
        return "clear the table" if self.table_set else "set the table"

    @property
    def prompt(self) -> str:
        return PROMPTS[self.state].format(suggestion=self.suggestion, busy=self.busy_with)

    def _go(self, state, t):
        self.state, self._t_state = state, t

    def update(self, ev, t: float) -> list[tuple]:
        s = self.state
        if s in ("listening", "target", "confirm") and t - self._t_state > LISTEN_TIMEOUT:
            self._go("idle", t)
            return [("cancel",)]
        if ev is None:
            return []
        g = ev.pose
        if s == "idle" and g == "open_palm":
            self._go("listening", t)
            return [("nod",)]
        if s == "listening":
            if g == "thumbs_up":
                self.busy_with = self.suggestion
                self._go("busy", t)
                return [("clear_table",) if self.table_set else ("set_table",)]
            if g == "point":
                self.src = tuple(ev.tip)
                self._go("target", t)
                return [("hover", self.src)]
            if g == "thumbs_down":
                self._go("idle", t)
                return [("cancel",)]
        if s == "target":
            if g == "point":
                self.dst = tuple(ev.tip)
                self._go("confirm", t)
                return [("hover", self.dst)]
            if g in ("thumbs_down", "open_palm"):
                self._go("idle", t)
                return [("cancel",)]
        if s == "confirm":
            if g == "thumbs_up":
                self.busy_with = "moving the item"
                self._go("busy", t)
                return [("move", self.src, self.dst)]
            if g in ("thumbs_down", "open_palm"):
                self._go("idle", t)
                return [("cancel",)]
        if s == "busy" and g == "open_palm":
            self._go("idle", t)
            return [("stop",)]
        return []

    def done(self, t: float) -> None:
        """The arm finished the busy action."""
        if self.busy_with == "set the table":
            self.table_set = True
        elif self.busy_with == "clear the table":
            self.table_set = False
        self._go("idle", t)
