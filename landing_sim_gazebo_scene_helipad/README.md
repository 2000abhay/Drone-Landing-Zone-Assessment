# Landing simulation scene with aligned helipad collision footprint

This package extends the existing Gazebo Harmonic terrain prototype. The original terrain model and texture are preserved.

## Run

From this package directory:

```bash
export GZ_SIM_RESOURCE_PATH="$PWD/models:$GZ_SIM_RESOURCE_PATH"
gz sim -v 4 worlds/landing_sim_scene.sdf
```

## Helipad collision footprint

A separate static collision-only mesh is included as `model://helipad_collision`. It has no visual geometry, so the original helipad markings remain visible in the terrain texture. The collision footprint is a thin polygon slab.

Approximate image-derived corners, converted using the provisional 80 m x 45 m terrain mapping:

- (-13.4375, 8.7500) m
- (  5.6250,12.8125) m
- ( 10.0000,-6.8750) m
- (-10.0000,-11.2500) m

The slab spans z = 0.002 m to z = 0.032 m. Coordinates and dimensions are provisional, not surveyed measurements. Verify alignment in Gazebo before using the collision surface for landing or control tests.

This is collision geometry only, not a separately rendered concrete platform. The texture remains the visible surface. The assumed terrain scale is still 80 x 45 m.

## Closed-loop vision landing with the board app (ROS 2 Jazzy)

```
Gazebo down camera ──ros_gz_bridge──> gazebo_ros_to_udp.py ──RTP/JPEG UDP 5600──> board
board: landing_assessment (Hailo seg + helipad detector → fusion → tracker → telemetry)
   ──MAVLink UDP 14550──> lz_sim_autopilot.py   LANDING_TARGET, LZ_* named values, STATUSTEXT
   ──RTP/JPEG UDP 5601──> lz_sim_autopilot.py   the app's annotated overlay, shown unchanged
lz_sim_autopilot.py ──MAVLink UDP 14551──> board   HEARTBEAT, GLOBAL_POSITION_INT, ATTITUDE,
                                                   DISTANCE_SENSOR (altitude/yaw) + operator commands
lz_sim_autopilot.py ──/model/landing_test_quadrotor/cmd_vel──> Gazebo VelocityControl
```

PC (192.168.1.76), from this directory:

```bash
source /opt/ros/jazzy/setup.bash
ros2 launch launch/landing_sim.launch.py            # board_ip:=192.168.1.2 gz_gui:=false display:=false
```

Board (192.168.1.2), the modified app is built in `~/lz_sim`:

```bash
cd ~/lz_sim && make sim-gazebo                      # SIM_VIDEO_PORT=5600 GCS_IP=192.168.1.76
```

The order doesn't matter: the app waits for video, and the node sends RESET_TRACKER and APP_START on startup.

**GCS window.** Left: the app's own overlay video, received from the board. If no overlay arrives, the raw sim camera is shown instead. Right: decoded MAVLink in the app's terms: state, target id/source/safety/score/reasons, body/NED offsets, altitude, clear radius, advisory velocity, `LANDING_TARGET`, STATUSTEXT log and link counters. Below that: the sim autopilot's phase, pose, the error to the true pad centre and the velocity command.
Keys: `s` start, `p` pause, `a` abort, `r` reset tracker, `g` ping, `t` restart the flight, `q` quit. Headless: `ros2 topic pub --once /lz/restart std_msgs/msg/Empty`.

**Sim autopilot** (it stands in for the PX4/ArduPilot precision-land mode):

- LOCKED, ALIGNING, DESCENDING, FINAL: it flies the app's advisory body-frame velocity (`LZ_VX/VY/VZ`).
- HOLD: it hovers. ABORT: it climbs back to the start altitude.
- FINAL below 3 m, or HOLD for 3 s below 10 m after DESCENDING/FINAL: TOUCHDOWN. It lands at 0.5 m/s on the median world position of the last 1.5 s of `LANDING_TARGET` fixes. Each fix uses the pose at frame capture time, with `video_latency` 0.35 s.
- Every flight is logged to `logs/lz_flight_*.csv`.

ROS topics: `/lz/state`, `/lz/telemetry` (JSON), `/lz/landing_target` (PointStamped, body FRD), `/lz/overlay` (Image).

Files: `worlds/landing_sim_ros.sdf` is the scene without the test sphere on the pad, with the drone starting at 20 m. `models/quadrotor` is now a gravity-free kinematic flyer with the VelocityControl and OdometryPublisher plugins (the originals are in `backup_pre_ros_landing/`). `scripts/lz_sim_autopilot.py` and `launch/landing_sim.launch.py` are new.

Notes:
- The board has no H.264 decoder (no `/dev/mxc_vpu`, no libav), so the sim sends RTP/JPEG (launch `codec:=jpeg`, the default). `codec:=h264` with `make sim-gazebo` plus `--stream-codec h264` is kept for receivers that can decode H.264.
- On this texture the helipad detector fires only from about 20 m down to about 12 m, and it boxes each arm of the cross separately. `sim-gazebo` therefore runs with `--det-thresh 0.2 --merge-pad-parts`. Without these, the app prefers a segmentation flat area on the apron about 10 m from the pad.
- Tested result: the app locks `HELIPAD`, descends, and loses the pad near 8 m, where only one arm fills the view. The drone touches down on the cross marking, about 3.4 m from its centre.
