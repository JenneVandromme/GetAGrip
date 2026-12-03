# Convenience shortcuts for macOS/Linux. Windows: run the `uv run ...` commands from README.md.
.PHONY: setup test demo view eval cad sheet vision zed-live hands gestures handshake-sim ui compare check firmware flash halberd

setup:            ## install deps + download MuJoCo models + Halberd toolchain (needs internet)
	uv sync --extra sim-extra
	uv run python scripts/fetch_assets.py
	uv run pio run -d firmware/halberd

test:
	uv run pytest

demo:             ## sim pick-and-place with viewer
	uv run python scripts/pick_place.py --object cube --viewer

view:
	uv run python scripts/view_scene.py --viewer

eval:             ## batch sim evaluation, all objects
	uv run python scripts/evaluate.py --trials 10

cad:              ## export all fingertips to cad/out/
	uv run python scripts/export_cad.py

vision:           ## sim vision -> grasp demo
	uv run python scripts/vision_demo.py --execute

zed-live:         ## live ZED + YOLOE feed (override: make zed-live CAM=zed)
	uv run python scripts/zed_live.py --camera $(or $(CAM),zed:wolf.local)

hands:            ## live hand detection (MediaPipe) on the ZED over USB (override: make hands CAM=1)
	uv run python scripts/hand_live.py --camera $(or $(CAM),zed-uvc)

gestures:         ## gesture dialogue demo (palm/point/thumbs) on the laptop cam (override: make gestures CAM=zed-uvc)
	uv run python scripts/gesture_live.py --camera $(or $(CAM),0)

handshake-sim:    ## handshake demo on the simulated arm (shake = palm up/down in front of the laptop cam)
	uv run python scripts/handshake.py --sim --camera $(or $(CAM),0)

ui:               ## G.R.I.P. control UI (same as: python3 launch.py)
	python3 launch.py

compare:
	uv run python scripts/compare_results.py logs/sim_trials.csv

check:            ## robot laptop readiness (IP override: make check IP=172.16.0.2)
	uv run python scripts/robot_check.py --robot-ip $(or $(IP),172.16.0.2)

firmware:         ## build Halberd firmware -> firmware/halberd/.pio/build/halberd/firmware.uf2
	uv run pio run -d firmware/halberd

flash:            ## build + upload Halberd firmware over USB
	uv run pio run -d firmware/halberd -t upload

halberd:          ## BLE check (name override: make halberd NAME=MEGAGRIPPER)
	uv run python scripts/halberd_check.py $(if $(NAME),--name $(NAME))
