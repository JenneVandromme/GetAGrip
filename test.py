import sys; sys.path.insert(0, "."); import numpy as np
from vision.camera import open_camera
from vision.calibration import detect_board, board_corners_page, TableCalibration
cal = TableCalibration.load("vision/calib/table.json")
cam = open_camera("zed:localhost"); found = detect_board(cam.read())
ids = sorted(found); xy = cal.pixel_to_table(np.array([found[i] for i in ids])); page = board_corners_page()[ids]
A, B = page - page.mean(0), xy - xy.mean(0)
print(len(ids), "/24 corners;  scale vs real board: %.3f (want 1.00 +- 0.02)" % np.sqrt((B**2).sum() / (A**2).sum()))
