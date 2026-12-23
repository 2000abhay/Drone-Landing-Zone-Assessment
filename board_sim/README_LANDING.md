# Landing-zone assessment: fusion, assessment, tracking, telemetry

```
camera frame ─┬─ SceneSegmenter (Hailo, 12 AeroScapes classes) ─┐
              └─ LandingDetector (Hailo, Helipad / Landable)  ────┤
                                                                   ▼
        landing_zone_fusion      boxes + mask → candidates (helipad / landable / flat area)
        landing_zone_assessment  candidate → score 0..1, SAFE / CAUTION / UNSAFE + reasons
        landing_zone_tracker     stable IDs across frames, target selection with hysteresis
        landing_telemetry        displacement nadir → target, landing state machine
        mavlink/MavlinkManager   MAVLink 2 over UDP (and UART later)
        landing_overlay          annotated output video
```

One shared Hailo `VDevice` serves both networks (the board has a single Hailo-8).
The original sources are kept in `backup_pre_landing_modules/`.

## Modules

| File | Role |
|---|---|
| `landing_types.hpp/.cpp` | Shared types: `CameraModel` (nadir pinhole, HFOV → px↔m), `Detection`, `LandingCandidate`, reason bits |
| `landing_detector.hpp/.cpp` | Helipad/Landable YOLO with on-chip NMS (moved out of `main.cpp`) |
| `landing_zone_fusion.hpp/.cpp` | Maps the segmentation classes to SAFE (road), MARGINAL (background), ROUGH (vegetation), HAZARD (obstacle, construction), DYNAMIC (person, bike, car, drone, boat, animal) or INVALID (sky). An appearance check reclassifies "background" pixels that are deep shadow or strongly green (the segmenter labels dark tree canopy as background) as ROUGH. Each detection gets surface statistics for its interior and for a ring 1.6× its size. Flat-area candidates are the peaks of a distance transform: the clear radius, with the frame border counted as an obstacle. Overlapping Helipad/Landable boxes are merged and labelled Helipad. |
| `landing_zone_assessment.hpp/.cpp` | **UNSAFE vetoes:** a moving object inside the zone or its ring; hazardous surface inside; clear radius < 0.6 × required. **CAUTION:** obstacles in the ring, rough surface, partial view, weak detection, unknown altitude, clear radius below required. Required clear radius = vehicle radius 0.8 m + margin 1.7 m. |
| `landing_zone_tracker.hpp/.cpp` | Constant-velocity prediction plus greedy gated association (the gate scales with zone size). A track is tentative until 3 hits, then confirmed. Long-lived tracks coast through detector drop-outs: the locked target for up to 100 frames, other tracks for up to 40, and edge-clipped boxes don't update velocity. A flat area on a pad, or a much smaller detection inside a pad (one arm of the marking at low altitude), only keeps the pad alive; it never moves, shrinks or re-assesses it. The target switches only when another zone is better by 0.15 for 8 frames, or the current one is UNSAFE for 5 frames or lost. |
| `landing_telemetry.hpp/.cpp` | Displacement as pixels, angles (as in `LANDING_TARGET`), body forward/right metres, NED north/east (needs yaw), distance, bearing and clear radius; advisory velocity. **States:** SEARCHING, CANDIDATE, LOCKED, ALIGNING, DESCENDING, FINAL, HOLD, ABORT. Alignment tolerance = max(1 m, 4 % of altitude) with hysteresis. FINAL means aligned and either below 15 m or the target fills 85 % of the frame (hand over to the rangefinder). ABORT needs 3 consecutive UNSAFE frames or an operator command. |
| `mavlink/MavlinkManager.hpp/.cpp` | Same design as `sample_code/visual_based_navigation` (TX/RX threads, UDP and optional UART, sys/comp 191/191) |
| `landing_overlay.hpp/.cpp` | **Main view:** the plain camera video with raw detector boxes, tracked zones (ID, class, score, verdict), the target with a nadir→target arrow and distance, the alignment circle, the state bar and the telemetry panel. **Small window (bottom right):** scene segmentation with the tracked zones. |

## Altitude and yaw (needed for metres)

Priority per frame: MAVLink from the vehicle (`DISTANCE_SENSOR` facing down, then `GLOBAL_POSITION_INT.relative_alt`; heading from `ATTITUDE`/`hdg`, used if under 1 s old), then `--truth file.csv` (columns `alt_m`, `yaw_deg`), then `--alt M`. With no altitude, the output is pixels and angles only, with reason `no_scale`.

## MAVLink

Messages sent to the GCS (`--mavlink-ip`, default 192.168.1.76):

- Ports: telemetry goes to UDP 14550; commands are received on UDP 14551.
- HEARTBEAT at 1 Hz.
- STATUSTEXT on every state change, e.g. `LZ ALIGNING->DESCENDING tgt 28` (ABORT is sent as a warning).
- At `--mavlink-hz` (default 10):
  - **`LANDING_TARGET`** (#149): `MAV_FRAME_BODY_FRD`, angle_x/y, distance (line of sight), size_x/y, x = forward m, y = right m, z = altitude, `position_valid`. It isn't sent while the target is coasting. This is the standard precision-landing input for PX4/ArduPilot once the UART link to the autopilot is enabled.
  - Named values:

| Name | Meaning |
|---|---|
| `LZ_STATE` | 0 SEARCHING, 1 CANDIDATE, 2 LOCKED, 3 ALIGNING, 4 DESCENDING, 5 FINAL, 6 HOLD, 7 ABORT |
| `LZ_TGT_ID`, `LZ_TGT_SRC` | Track id; source 0 helipad, 1 landable, 2 flat area, -1 none |
| `LZ_SAFETY`, `LZ_REASONS`, `LZ_SCORE` | 1 UNSAFE, 2 CAUTION, 3 SAFE; reason bitmask; score 0..1 |
| `LZ_FWD_M`, `LZ_RIGHT_M`, `LZ_DIST_M`, `LZ_BRG_DEG` | Body-frame displacement drone → target |
| `LZ_NORTH_M`, `LZ_EAST_M` | NED displacement (needs yaw) |
| `LZ_DX_PX`, `LZ_DY_PX` | Pixel offset from the image centre |
| `LZ_CLEAR_M`, `LZ_ALT_M`, `LZ_ALIGNED` | Clear radius, altitude used, aligned flag |
| `LZ_VX`, `LZ_VY`, `LZ_VZ` | Advisory velocity in body frame (not sent as setpoints) |
| `LZ_NCAND`, `LZ_NTRACK`, `LZ_FRAME`, `LZ_FPS` | Bookkeeping |

Commands (`COMMAND_LONG` to 191/191, accepted only from the GCS IP, ACKed):

| Command | ID | Effect |
|---|---:|---|
| APP_START | `MAV_CMD_USER_1` (31010) | Resume guidance, clear abort |
| APP_STOP | `MAV_CMD_USER_2` (31011) | Pause: state HOLD |
| SELECT_TARGET | `MAV_CMD_USER_3` (31012) | param1 = track id (0 = automatic) |
| ABORT_LANDING | `MAV_CMD_USER_4` (31013) | Force ABORT until APP_START |
| RESET_TRACKER | `MAV_CMD_USER_5` (31014) | Drop all tracks and the target |
| APP_PING | 31015 | Replies with STATUSTEXT "LZ pong" |

## Build and run (on the board)

The MAVLink headers are copied from the sample into `third_party/mavlink/c_library_v2` (common, standard, minimal).

```
make
make landing-sim        # synthetic helipad landing, truth altitude/yaw, MAVLink to 192.168.1.76
make sim-flight         # navigation sim flight at 60 m, MAVLink on
./landing_assessment --hef yolov26_scene_seg_hailo8_fixed.hef --det-hef ~/yolov11_drone_land_hailo8.hef \
    --camera /dev/video4 --mavlink --headless --record --alt 30    # live
```

Gazebo simulation in the loop (see `landing_sim_gazebo_scene_helipad/README.md`):
`make sim-gazebo` = `--stream 5600` (RTP/JPEG from the sim; `--stream-codec h264 --gst-decoder X` or `--gst-in PIPELINE` for other sources), `--view-out 192.168.1.76:5601` (annotated overlay back as RTP/JPEG; `--gst-out PIPELINE` to customise), `--hfov 60`, `--det-thresh 0.2` (also lowers the fusion score floor) and `--merge-pad-parts` (touching Helipad boxes are joined into one pad: the detector boxes each arm of a cross-shaped marking on its own). Altitude and yaw come from the sim over MAVLink. Sources changed for this are backed up in `backup_pre_sim_stream/`.

Options: `--max-frames N`, `--det-thresh 0.25`, `--hfov 70`, `--alt M`, `--truth csv`, `--realtime`, `--mavlink-ip/-port/-local-port/-hz`, `--mavlink-uart --mavlink-device /dev/ttymxc1 --mavlink-baud 115200`.

Outputs: `<out>/landing_result.avi`, `<out>/landing_telemetry.csv` (one row per frame) and `<out>/landing_tracks.csv` (every track, every frame).

To run in the background over ssh, detach fully, otherwise ssh waits for the process:
`setsid nohup ./landing_assessment ... > out.log 2>&1 < /dev/null &`

## On the ground computer (192.168.1.76)

```
python3 scripts/lz_telemetry_monitor.py [--csv rx.csv]           # live decode, CRC checked, no pymavlink
python3 scripts/lz_telemetry_monitor.py --send ping              # or start|stop|select --param ID|abort|reset
python3 scripts/eval_landing_telemetry.py output/landing_sim/landing_telemetry.csv data/landing_sim.avi.truth.csv
```

Only one program can listen on UDP 14550 at a time: stop the live monitor before sending a command.

## Synthetic landing video

`scripts/make_landing_video.py MAP.png PAD_A.jpg PAD_B.jpg out.avi` composites two real helipad crops (detector validation frames 0167 and 0224) onto the navigation map. Each pad is warped from its own high-resolution patch, so it stays sharp at low altitude. The flight:

1. 60 m cruise past pad B
2. Arrival 9 m east / 6 m south of pad A
3. 6 s of alignment while yaw turns 55° → 0°
4. Descent from 60 m to 14 m with gusts
5. 3 s hover

The truth CSV gives the true body-frame offset of both pads for every frame.

## Limits

- Metric displacement assumes flat ground and a nadir camera. Tilt and lens distortion are not compensated yet.
- The appearance thresholds (shadow max(B,G,R) < 50, excess green > 0.08) were tuned on this imagery. Check them on real camera footage.
- Advisory velocities are informational. Nothing here commands the autopilot.
