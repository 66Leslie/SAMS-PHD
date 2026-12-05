# SPHD ROS Noetic Docker

This setup runs the ROS 1 Noetic workspace in its Ubuntu 20.04 container
without installing ROS 1 on the host.

## What it builds

The container builds only the paper-facing Noetic experiment chain:

- `phd_msgs`
- `maps`
- `phd_sensor`
- `phd_filter`
- `mot17_tools`

## Commands

From `LLM_PHDmix/`:

```bash
bash docker/noetic/build_image.sh
bash docker/noetic/build_workspace.sh
bash docker/noetic/run_container.sh bash
```

If your user cannot access Docker yet, use:

```bash
sudo bash docker/noetic/build_image.sh
sudo bash docker/noetic/build_workspace.sh
sudo bash docker/noetic/run_container.sh bash
```

The runtime script preserves your original UID/GID even when launched through `sudo`, so files in the mounted project stay owned by your normal user.

## GUI

For RViz or other X11 apps:

```bash
xhost +local:docker
sudo bash docker/noetic/run_container.sh bash
```

Then inside the container:

```bash
roscore
```

and in another shell:

```bash
sudo bash docker/noetic/run_container.sh bash
roslaunch mot17_tools mot17_demo.launch rviz:=true
```

## Quick experiment

For paper-facing runs, prefer the repository-level manifest/runner so the
experiment name, condition, prompt profile, and output layout stay aligned:

```bash
cd /path/to/SPHD
python3 experiments/run.py list
python3 experiments/run.py command cat3-car-only --condition live --profile smoke \
  --out-dir runs/open_source/cat3-car-only/live-smoke
```

The command is printed but not executed until `--execute` is added.

For a lower-level headless MOT17 smoke test, run from `LLM_PHDmix/`:

```bash
sudo bash docker/noetic/run_container.sh bash -lc 'source /opt/ros/noetic/setup.bash && source /opt/sphd/devel/setup.bash && roscore'
```

Then in another shell:

```bash
sudo bash docker/noetic/run_container.sh bash -lc 'source /opt/ros/noetic/setup.bash && source /opt/sphd/devel/setup.bash && timeout 120s roslaunch mot17_tools mot17_demo.launch rviz:=false frame_end:=20'
```

With the Docker launcher, `SPHD_ROOT` is exported automatically, so you no longer need to pass `sphd_root:=/workspace/SPHD` by hand.

## Notes

- The source tree is mounted from the host at `/workspace/SPHD`.
- Build, devel, install, logs, and ROS home live in Docker named volumes under `/opt/sphd`, so the NTFS-mounted source tree does not accumulate catkin build output.
- This machine currently has `docker` installed but not the `docker compose` plugin, so the plain shell scripts are the primary entrypoint.
- `mot17_demo.launch` still expects a map service because the range-bearing sensor uses line-of-sight checks against `/static_map`; seeing one early retry before `map_server` is ready is normal.
