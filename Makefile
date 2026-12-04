# Convenience shortcuts for macOS/Linux. Windows: run the `uv run ...` commands from README.md.
.PHONY: setup test zed-node perception-node perception-node-shared gripper-node bus-monitor table-demo demo demo-sim legacy-demo preflight preflight-sim view eval cad sheet vision zed-live hands gestures handshake-sim ui compare check firmware flash halberd

setup:            ## install deps + download MuJoCo models + Halberd toolchain (needs internet)
	uv sync --extra sim-extra
	uv run python scripts/fetch_assets.py
	uv run pio run -d firmware/halberd

test:
	uv run pytest

zed-node:         ## shared ZED HTTP frame server (:8554) for zed:127.0.0.1 clients
	uv run python zed_node/app.py

perception-node:  ## persistent ZED + YOLOE + MediaPipe Hands node on the IPC bus (override: CAM=zed)
	uv run python scripts/perception_node.py --camera $(or $(CAM),zed)

perception-node-shared:  ## perception_node connected to local zed_node (:8554)
	uv run python scripts/perception_node.py --camera zed:127.0.0.1

gripper-node:     ## persistent Halberd BLE gripper node on the IPC bus (override: NAME=MEGAGRIPPER)
	uv run python scripts/gripper_node.py --name $(or $(NAME),MEGAGRIPPER)

bus-monitor:      ## live IPC bus topic & RPC monitor (like lcm-spy)
	uv run python scripts/bus_monitor.py

table-demo:       ## run table_demo attached to already-running bus nodes
	uv run python -m tasks.table_demo --bus

demo:             ## 1-command real-hardware demo (bus + perception + gripper + table_demo, +20 mm hover)
	uv run python scripts/launch_demo.py --hover-mm 20

demo-sim:         ## 1-command MuJoCo simulation demo (auto-starts nodes + spawns set + runs demo)
	uv run python scripts/launch_demo.py --sim --yes

preflight:        ## Day-2 venue read-only check against Fairino FR3
	uv run python scripts/morning_preflight.py --ip $(or $(IP),192.168.58.2)

preflight-sim:    ## offline read-only check in MuJoCo sim
	uv run python scripts/morning_preflight.py --sim

legacy-demo:      ## legacy Franka sim pick-and-place with viewer
	uv run python scripts/legacy_franka/pick_place.py --object cube --viewer

view:
	uv run python scripts/legacy_franka/view_scene.py --viewer

eval:             ## legacy Franka batch sim evaluation, all objects
	uv run python scripts/legacy_franka/evaluate.py --trials 10

cad:              ## export all fingertips to cad/out/
	uv run python scripts/legacy_franka/export_cad.py

vision:           ## legacy Franka sim vision -> grasp demo
	uv run python scripts/legacy_franka/vision_demo.py --execute

zed-live:         ## live ZED + YOLOE feed (override: make zed-live CAM=zed)
	uv run python scripts/zed_live.py --camera $(or $(CAM),zed:wolf.local)

hands:            ## live hand detection (MediaPipe) on the 3D ZED stream (override: make hands CAM=zed-uvc)
	uv run python scripts/hand_live.py --camera $(or $(CAM),zed)

gestures:         ## gesture dialogue demo on the 3D ZED stream (override: make gestures CAM=0)
	uv run python scripts/gesture_live.py --camera $(or $(CAM),zed)

handshake-sim:    ## handshake demo on the simulated arm (shake = palm up/down in front of the laptop cam)
	uv run python scripts/handshake.py --sim --camera $(or $(CAM),0)

ui:               ## G.R.I.P. control UI (same as: python3 launch.py)
	python3 launch.py

compare:
	uv run python scripts/legacy_franka/compare_results.py logs/sim_trials.csv

check:            ## Fairino arm readiness check (override: make check IP=192.168.58.2)
	uv run python scripts/fairino_check.py --ip $(or $(IP),192.168.58.2)

firmware:         ## build Halberd firmware -> firmware/halberd/.pio/build/halberd/firmware.uf2
	uv run pio run -d firmware/halberd

flash:            ## build + upload Halberd firmware over USB
	uv run pio run -d firmware/halberd -t upload

halberd:          ## BLE check (name override: make halberd NAME=MEGAGRIPPER)
	uv run python scripts/halberd_check.py $(if $(NAME),--name $(NAME))
