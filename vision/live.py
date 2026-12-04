"""Continuous detection for live views: ``ObjectLocator.detect`` per frame + temporal tracking.

The perception node's HUD, ``zed_live``, the MJPEG stream and the simulator all use this, so they show exactly what
a scan would return: same segmenter, same Locator filters, same colour rule, plus label voting over time.
"""

from __future__ import annotations

import threading

from vision.detect import Detection
from vision.tracker import TemporalObjectTracker


class LiveDetector:
    def __init__(self, locator, *, min_hits: int = 2, max_misses: int = 3, window: int = 5,
                 match_radius_m: float = 0.06, emit_missed: bool = False) -> None:
        self.locator = locator  # vision.api.ObjectLocator (real or sim camera)
        self._kw = dict(
            match_radius_m=match_radius_m,
            min_hits=min_hits,
            max_misses=max_misses,
            window=window,
            emit_missed=emit_missed,
        )
        self.tracker = TemporalObjectTracker(**self._kw)
        self._lock = threading.Lock()

    def update(self, img, depth, K) -> list[Detection]:
        """Detect on this frame and return the confirmed, label-smoothed objects (biggest first)."""
        dets = self.locator.detect(img, depth, K)
        with self._lock:
            self.tracker.update(dets)
            return self.tracker.confirmed_detections()

    def reset(self) -> None:
        with self._lock:
            self.tracker.reset()


def open_live_detector(cam, *, roi="auto", seg_kw: dict | None = None, **kw) -> LiveDetector | None:
    """LiveDetector for ``cam`` (sim camera or a calibrated real one); None without a table calibration."""
    from vision.api import ObjectLocator

    try:
        loc = ObjectLocator(cam, seg_kw=seg_kw, frames=1, roi=roi)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[live] no table calibration ({exc}); raw segmentation only")
        return None
    return LiveDetector(loc, **kw)
