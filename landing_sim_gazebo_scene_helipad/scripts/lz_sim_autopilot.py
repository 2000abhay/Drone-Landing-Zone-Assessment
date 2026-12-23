#!/usr/bin/env python3
"""Closed-loop vision landing in Gazebo, driven by the board's landing-zone app.

    Gazebo down camera --ROS--> gazebo_ros_to_udp.py --RTP/H.264 UDP 5600--> board
    board landing_assessment (Hailo seg + helipad detector, tracker, telemetry)
        --MAVLink UDP 14550--> this node (LANDING_TARGET, LZ_* named values, STATUSTEXT)
        --RTP/JPEG UDP 5601--> this node (the app's annotated overlay, shown as-is)
    this node --MAVLink UDP 14551--> board (HEARTBEAT, GLOBAL_POSITION_INT, ATTITUDE,
        DISTANCE_SENSOR: the altitude / yaw the app needs for metric offsets;
        COMMAND_LONG operator commands from the keyboard)
    this node --ROS /model/<drone>/cmd_vel--> Gazebo VelocityControl

The node plays the autopilot: it follows the app's advisory body-frame velocity
(LZ_VX/VY/VZ) while the app is LOCKED/ALIGNING/DESCENDING/FINAL, hovers on HOLD,
climbs on ABORT, and below `touchdown_alt` (where the pad fills the view and
the app hands over to the rangefinder) finishes the landing on the last
world-frame target fix.

Keys in the window: s start  p pause  a abort  r reset tracker  g ping
                    t restart flight (drone back to start)  q quit
"""
import collections
import csv
import json
import math
import os
import socket
import struct
import subprocess
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Empty, String

# ----------------------------------------------------------------------------
# MAVLink 2 (no pymavlink): same decoder as board_drone_landing/scripts/lz_telemetry_monitor.py
# ----------------------------------------------------------------------------
STATES = ["SEARCHING", "CANDIDATE", "LOCKED", "ALIGNING", "DESCENDING", "FINAL", "HOLD", "ABORT"]
SOURCES = {-1: "-", 0: "HELIPAD", 1: "LANDABLE", 2: "SEG_AREA"}
SAFETY = ["UNKNOWN", "UNSAFE", "CAUTION", "SAFE"]
REASONS = ["too_small", "moving_obstacle", "obstacle_near", "hazard_surface", "rough_surface",
           "partial_view", "low_conf", "no_scale", "unconfirmed"]
CRC_EXTRA = {0: 50, 30: 39, 33: 104, 76: 152, 77: 143, 132: 85, 149: 200, 251: 170, 252: 44, 253: 83}
MSG_NAMES = {0: "HEARTBEAT", 77: "COMMAND_ACK", 149: "LANDING_TARGET", 251: "NAMED_VALUE_FLOAT",
             252: "NAMED_VALUE_INT", 253: "STATUSTEXT"}
COMMANDS = {"start": 31010, "stop": 31011, "select": 31012, "abort": 31013, "reset": 31014, "ping": 31015}
# BGR colours per landing state (window)
STATE_COLORS = [(160, 160, 160), (0, 220, 255), (255, 255, 0), (0, 165, 255), (0, 220, 0),
                (80, 255, 80), (255, 0, 255), (0, 0, 255)]


def x25(data, crc=0xFFFF):
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def mav_parse(buf):
    """Yield (sysid, compid, msgid, payload, crc_ok) per MAVLink 2 frame."""
    i = 0
    while i < len(buf):
        if buf[i] != 0xFD:
            i += 1
            continue
        if i + 10 > len(buf):
            break
        plen, incompat = buf[i + 1], buf[i + 2]
        end = i + 10 + plen + 2 + (13 if incompat & 1 else 0)
        if end > len(buf):
            break
        msgid = buf[i + 7] | (buf[i + 8] << 8) | (buf[i + 9] << 16)
        payload = bytes(buf[i + 10:i + 10 + plen])
        crc_rx = struct.unpack_from("<H", buf, i + 10 + plen)[0]
        crc_ok = None
        if msgid in CRC_EXTRA:
            crc_ok = x25(bytes([CRC_EXTRA[msgid]]), x25(bytes(buf[i + 1:i + 10 + plen]))) == crc_rx
        yield buf[i + 5], buf[i + 6], msgid, payload, crc_ok
        i = end


def mav_pack(seq, sysid, compid, msgid, payload):
    hdr = bytes([len(payload), 0, 0, seq & 0xFF, sysid, compid, msgid & 0xFF, (msgid >> 8) & 0xFF, msgid >> 16])
    crc = x25(bytes([CRC_EXTRA[msgid]]), x25(hdr + payload))
    return b"\xFD" + hdr + payload + struct.pack("<H", crc)


def pad(payload, n):
    return payload + b"\0" * (n - len(payload))   # MAVLink 2 trims trailing zeros


def reasons_str(bits):
    names = [n for i, n in enumerate(REASONS) if bits & (1 << i)]
    return "|".join(names) if names else "ok"


class LzLink:
    """UDP MAVLink link to the board. Bound on gcs_port (the app sends there) and
    sending to board:board_port from the same socket (the app only accepts its
    configured ground-computer IP)."""

    def __init__(self, board_ip, board_port, gcs_port, on_landing_target):
        self.board = (board_ip, board_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", gcs_port))
        self.sock.settimeout(0.2)
        self.on_landing_target = on_landing_target
        self.lock = threading.Lock()
        self.vals = {}
        self.vals_time = 0.0
        self.lt = None
        self.lt_time = 0.0
        self.heartbeat_time = 0.0
        self.texts = collections.deque(maxlen=9)
        self.counts = collections.Counter()
        self.bad_crc = 0
        self.tx = 0
        self.seq = 0
        self.running = True
        self.thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.sock.close()

    def send(self, msgid, payload, sysid=1, compid=1):
        pkt = mav_pack(self.seq, sysid, compid, msgid, payload)
        self.seq = (self.seq + 1) & 0xFF
        try:
            self.sock.sendto(pkt, self.board)
            self.tx += 1
        except OSError:
            pass

    def send_command(self, name, p1=0.0):
        payload = struct.pack("<7fHBBB", p1, 0, 0, 0, 0, 0, 0, COMMANDS[name], 191, 191, 0)
        self.send(76, payload, sysid=255, compid=190)
        self.log_text(f"> sent {name}")

    def log_text(self, txt):
        with self.lock:
            self.texts.append((time.time(), txt))

    def snapshot(self):
        with self.lock:
            return (dict(self.vals), self.vals_time, dict(self.lt) if self.lt else None, self.lt_time,
                    self.heartbeat_time, list(self.texts), dict(self.counts), self.bad_crc)

    def _rx_loop(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(8192)
            except (socket.timeout, OSError):
                continue
            now = time.time()
            for sysid, compid, msgid, p, crc_ok in mav_parse(data):
                if crc_ok is False:
                    self.bad_crc += 1
                    continue
                name = MSG_NAMES.get(msgid, f"MSG_{msgid}")
                with self.lock:
                    self.counts[name] += 1
                    if msgid == 0:
                        self.heartbeat_time = now
                    elif msgid in (251, 252):
                        fmt = "<If10s" if msgid == 251 else "<Ii10s"
                        _, v, n = struct.unpack(fmt, pad(p, 18))
                        self.vals[n.rstrip(b"\0").decode(errors="replace")] = v
                        self.vals_time = now
                    elif msgid == 253:
                        sev, txt = struct.unpack("<B50s", pad(p, 51)[:51])
                        self.texts.append((now, f"[{sev}] " + txt.split(b"\0")[0].decode(errors="replace")))
                    elif msgid == 77:
                        cmd, res = struct.unpack("<HB", pad(p, 3)[:3])
                        self.texts.append((now, f"ACK {cmd} {'ACCEPTED' if res == 0 else 'result %d' % res}"))
                if msgid == 149:
                    f = struct.unpack("<Q5fBB3f4fBB", pad(p, 60))
                    lt = dict(angle_x=f[1], angle_y=f[2], dist=f[3], size_x=f[4], size_y=f[5], id=f[6],
                              frame=f[7], x=f[8], y=f[9], z=f[10], type=f[15], valid=f[16])
                    with self.lock:
                        self.lt, self.lt_time = lt, now
                    self.on_landing_target(lt, now)


class OverlayReceiver:
    """The app's annotated overlay, RTP/JPEG on a UDP port."""

    def __init__(self, port):
        self.pipeline = (f'udpsrc port={port} caps="application/x-rtp,media=video,encoding-name=JPEG,'
                         'payload=26,clock-rate=90000" ! rtpjitterbuffer latency=30 ! rtpjpegdepay ! jpegdec ! '
                         'videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false')
        self.frame, self.time, self.fps = None, 0.0, 0.0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
        last = None
        while self.running and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            now = time.time()
            if last:
                self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            self.frame, self.time = frame, now
        cap.release()


# ----------------------------------------------------------------------------
# Node
# ----------------------------------------------------------------------------
class LzSimAutopilot(Node):
    def __init__(self):
        super().__init__("lz_sim_autopilot")
        p = self.declare_parameter
        self.board_ip = p("board_ip", "192.168.1.2").value
        self.model = p("model", "landing_test_quadrotor").value
        self.world = p("world", "landing_sim_ros").value
        self.ground_z = float(p("ground_z", 0.0).value)
        self.camera_offset = float(p("camera_offset", 0.13).value)
        self.touchdown_alt = float(p("touchdown_alt", 3.0).value)    # below: land on the last target fix
        self.handover_alt = float(p("handover_alt", 10.0).value)     # HOLD below this after FINAL -> touchdown
        self.hold_timeout = float(p("hold_timeout", 3.0).value)      # ... after this long in HOLD
        self.video_latency = float(p("video_latency", 0.35).value)   # frame capture -> LANDING_TARGET arrival
        self.max_xy = float(p("max_xy_mps", 3.0).value)
        self.start_pose = [float(v) for v in p("start_pose", [2.0, -2.5, 20.0, 0.61]).value]
        self.pad_truth = [float(v) for v in p("pad_truth_xy", [-1.95, 0.85]).value]
        self.display = bool(p("display", True).value)
        self.snapshot_path = p("snapshot_path", "none").value   # write the window to a PNG ("none" = off)
        if self.snapshot_path == "none":
            self.snapshot_path = ""
        self.log_dir = p("log_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")).value
        overlay_port = int(p("overlay_port", 5601).value)

        self.lock = threading.Lock()
        self.pos = None          # ENU world (x, y, z)
        self.yaw = 0.0           # ENU yaw (rad, CCW from +x)
        self.vel = (0.0, 0.0, 0.0)
        self.odom_time = 0.0
        self.target_world = None  # (x, y, time) touchdown point: median of recent world fixes
        self.fixes = collections.deque(maxlen=200)      # (time, target id, x, y) world fixes
        self.pose_hist = collections.deque(maxlen=200)  # (time, x, y, yaw) for latency compensation
        self.hold_since = None
        self.touchdown_point = None
        self.phase = "WAIT_LINK"
        self.last_engaged_state = None
        self.cmd = (0.0, 0.0, 0.0)   # body FRD m/s
        self.landed_err = None
        self.t0 = time.time()
        self.raw_frame = None
        self.bridge = CvBridge()

        self.link = LzLink(self.board_ip, int(p("board_port", 14551).value), int(p("gcs_port", 14550).value),
                           self._on_landing_target)
        self.overlay = OverlayReceiver(overlay_port)

        self.cmd_pub = self.create_publisher(Twist, f"/model/{self.model}/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/lz/state", 10)
        self.telem_pub = self.create_publisher(String, "/lz/telemetry", 10)
        self.target_pub = self.create_publisher(PointStamped, "/lz/landing_target", 10)
        self.overlay_pub = self.create_publisher(Image, "/lz/overlay", 2)
        self.create_subscription(Odometry, f"/model/{self.model}/odometry", self._on_odom, 10)
        self.create_subscription(Image, "/drone/down_camera/image", self._on_image, 1)
        # ros2 topic pub --once /lz/restart std_msgs/msg/Empty  (same as key t)
        self.create_subscription(Empty, "/lz/restart", lambda _: self.restart_flight(), 1)
        self.create_timer(0.05, self._control_step)      # 20 Hz control + vehicle state to the board
        self.create_timer(1.0, self._heartbeat)
        self.create_timer(0.1, self._publish_ros)

        os.makedirs(self.log_dir, exist_ok=True)
        log_path = os.path.join(self.log_dir, time.strftime("lz_flight_%Y%m%d_%H%M%S.csv"))
        self.log_file = open(log_path, "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["t", "x", "y", "z", "alt", "yaw_deg", "phase", "lz_state", "tgt_id", "safety",
                           "lt_fwd", "lt_right", "lz_vx", "lz_vy", "lz_vz", "cmd_vx", "cmd_vy", "cmd_vz",
                           "tw_x", "tw_y", "pad_err_m"])
        self.get_logger().info(f"MAVLink <-> {self.board_ip}:14551 (rx :14550), overlay rx :{overlay_port}, "
                               f"log {log_path}")

    # ---------------- inputs
    def _on_odom(self, msg):
        q = msg.pose.pose.orientation
        with self.lock:
            self.pos = (msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z)
            self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            # odometry twist is in the body frame (FLU); rotate to world ENU
            vx, vy = msg.twist.twist.linear.x, msg.twist.twist.linear.y
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.vel = (c * vx - s * vy, s * vx + c * vy, msg.twist.twist.linear.z)
            self.odom_time = time.time()
            self.pose_hist.append((self.odom_time, self.pos[0], self.pos[1], self.yaw))

    def _on_image(self, msg):
        try:
            self.raw_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:  # noqa: BLE001
            pass

    def _on_landing_target(self, lt, now):
        """LANDING_TARGET body FRD (x fwd, y right) -> world ENU fix, using the pose when the
        frame was captured (arrival - video_latency). The touchdown point is the median of
        the last 1.5 s of fixes on the same target id (one fix can come from a partial view)."""
        if not lt["valid"]:
            return
        with self.lock:
            if not self.pose_hist:
                return
            t_cap = now - self.video_latency
            _, px, py, yaw = min(self.pose_hist, key=lambda h: abs(h[0] - t_cap))
            c, s = math.cos(yaw), math.sin(yaw)
            # forward = (c, s), right = (s, -c) in ENU
            self.fixes.append((now, lt["id"], px + lt["x"] * c + lt["y"] * s, py + lt["x"] * s - lt["y"] * c))
            recent = [f for f in self.fixes if now - f[0] < 1.5 and f[1] == lt["id"]]
            self.target_world = (float(np.median([f[2] for f in recent])),
                                 float(np.median([f[3] for f in recent])), now)

    def altitude(self):
        return self.pos[2] - self.camera_offset - self.ground_z if self.pos else -1.0

    # ---------------- vehicle state to the board (the app's altitude / yaw source)
    def _heartbeat(self):
        # MAV_TYPE_QUADROTOR, MAV_AUTOPILOT_GENERIC, base_mode custom|guided|armed, MAV_STATE_ACTIVE
        self.link.send(0, struct.pack("<IBBBBB", 0, 2, 0, 0x81 | 0x08, 4, 3))

    def _send_vehicle_state(self):
        with self.lock:
            if self.pos is None or time.time() - self.odom_time > 1.0:
                return
            x, y, z = self.pos
            yaw_ned = (math.pi / 2 - self.yaw + math.pi) % (2 * math.pi) - math.pi
            ve, vn, vu = self.vel
        alt = max(self.altitude(), 0.0)
        ms = int((time.time() - self.t0) * 1000) & 0xFFFFFFFF
        lat0, lon0 = 47.397742, 8.545594   # arbitrary origin for the simulated GPS
        lat = lat0 + y / 111320.0
        lon = lon0 + x / (111320.0 * math.cos(math.radians(lat0)))
        hdg = int(round(math.degrees(yaw_ned) % 360.0 * 100)) % 36000
        self.link.send(33, struct.pack("<IiiiihhhH", ms, int(lat * 1e7), int(lon * 1e7), int((488.0 + alt) * 1000),
                                       int(alt * 1000), int(vn * 100), int(ve * 100), int(-vu * 100), hdg))
        self.link.send(30, struct.pack("<I6f", ms, 0.0, 0.0, yaw_ned, 0.0, 0.0, 0.0))
        # downward rangefinder (MAV_SENSOR_ROTATION_PITCH_270 = 25), 0.1..40 m
        dist_cm = int(round(alt * 100))
        if 10 <= dist_cm <= 4000:
            self.link.send(132, struct.pack("<IHHHBBBB", ms, 10, 4000, dist_cm, 0, 0, 25, 0))

    # ---------------- guidance
    def _control_step(self):
        self._send_vehicle_state()
        now = time.time()
        vals, vals_t, lt, lt_t, hb_t, _, _, _ = self.link.snapshot()
        with self.lock:
            have_pose = self.pos is not None and now - self.odom_time < 1.0
            tw = self.target_world
        if not have_pose:
            self._command(0, 0, 0)
            return
        alt = self.altitude()
        fresh = now - vals_t < 1.0
        lt_fresh = lt is not None and now - lt_t < 0.6
        st = int(vals.get("LZ_STATE", 0)) if fresh else -1
        tw_fresh = tw is not None and now - tw[2] < 8.0
        vx = vy = vz = 0.0

        if self.phase == "LANDED":
            pass
        elif self.phase == "TOUCHDOWN":
            tw = self.touchdown_point
            if alt <= 0.06:
                self.phase = "LANDED"
                with self.lock:
                    self.landed_err = math.hypot(self.pos[0] - self.pad_truth[0], self.pos[1] - self.pad_truth[1])
                self.link.log_text(f"* LANDED, {self.landed_err:.2f} m from pad centre")
                self.get_logger().info(f"Touchdown: {self.landed_err:.2f} m from the pad centre")
            else:
                vx, vy = self._toward_world(tw, kp=0.8, vmax=1.0) if tw else (0.0, 0.0)
                vz = 0.5 if alt > 1.0 else 0.25
        elif st < 0:
            self.phase = "WAIT_LINK" if hb_t == 0 or now - hb_t > 3 else "HOVER (stale)"
        elif st in (2, 3, 4, 5):   # LOCKED ALIGNING DESCENDING FINAL: follow the app's advisory velocity
            self.phase = "FOLLOW_APP"
            self.last_engaged_state = st
            if lt_fresh or st == 5:
                vx, vy, vz = vals.get("LZ_VX", 0.0), vals.get("LZ_VY", 0.0), vals.get("LZ_VZ", 0.0)
            self.hold_since = None
            if st == 5 and alt <= self.touchdown_alt and tw_fresh:
                self._enter_touchdown(tw, f"* touchdown at {alt:.1f} m on")
        elif st == 6:              # HOLD: target lost (coasting) or paused
            self.hold_since = self.hold_since or now
            if (self.last_engaged_state in (4, 5) and alt <= self.handover_alt and tw_fresh
                    and now - self.hold_since >= self.hold_timeout):
                # the pad fills the view / left the detector's range near the ground
                self._enter_touchdown(tw, f"* lost target at {alt:.1f} m, landing on")
            else:
                self.phase = "HOLD"
        elif st == 7:              # ABORT: climb back to the start altitude
            self.phase = "ABORT_CLIMB"
            vz = -1.0 if self.pos[2] < self.start_pose[2] else 0.0
        else:                      # SEARCHING / CANDIDATE
            self.phase = "HOVER (search)"
        if st != 6:
            self.hold_since = None

        n = math.hypot(vx, vy)
        if n > self.max_xy:
            vx, vy = vx * self.max_xy / n, vy * self.max_xy / n
        self._command(vx, vy, vz)

        with self.lock:
            pos = self.pos
        self.log.writerow([f"{now - self.t0:.2f}", f"{pos[0]:.3f}", f"{pos[1]:.3f}", f"{pos[2]:.3f}", f"{alt:.2f}",
                           f"{math.degrees(self.yaw):.1f}", self.phase, STATES[st] if 0 <= st < 8 else "",
                           int(vals.get("LZ_TGT_ID", 0)), int(vals.get("LZ_SAFETY", 0)),
                           f"{lt['x']:.3f}" if lt_fresh else "", f"{lt['y']:.3f}" if lt_fresh else "",
                           f"{vals.get('LZ_VX', 0):.2f}", f"{vals.get('LZ_VY', 0):.2f}", f"{vals.get('LZ_VZ', 0):.2f}",
                           f"{vx:.2f}", f"{vy:.2f}", f"{vz:.2f}",
                           f"{tw[0]:.2f}" if tw else "", f"{tw[1]:.2f}" if tw else "",
                           f"{math.hypot(pos[0] - self.pad_truth[0], pos[1] - self.pad_truth[1]):.2f}"])

    def _enter_touchdown(self, tw, why):
        self.phase = "TOUCHDOWN"
        self.touchdown_point = tw
        self.link.log_text(f"{why} ({tw[0]:+.1f}, {tw[1]:+.1f})")

    def _toward_world(self, tw, kp, vmax):
        with self.lock:
            ex, ey = tw[0] - self.pos[0], tw[1] - self.pos[1]
            c, s = math.cos(self.yaw), math.sin(self.yaw)
        fwd, right = ex * c + ey * s, ex * s - ey * c
        vx, vy = kp * fwd, kp * right
        n = math.hypot(vx, vy)
        return (vx * vmax / n, vy * vmax / n) if n > vmax else (vx, vy)

    def _command(self, vx_fwd, vy_right, vz_down):
        self.cmd = (vx_fwd, vy_right, vz_down)
        t = Twist()
        t.linear.x, t.linear.y, t.linear.z = float(vx_fwd), float(-vy_right), float(-vz_down)   # FRD -> FLU
        self.cmd_pub.publish(t)

    def restart_flight(self):
        x, y, z, yaw = self.start_pose
        self._command(0, 0, 0)
        req = (f'name: "{self.model}", position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
        subprocess.Popen(["gz", "service", "-s", f"/world/{self.world}/set_pose", "--reqtype", "gz.msgs.Pose",
                          "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", req],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self.lock:
            self.target_world = None
            self.fixes.clear()
            self.landed_err = None
        self.hold_since = None
        self.touchdown_point = None
        self.phase = "WAIT_LINK"
        self.last_engaged_state = None
        self.link.send_command("reset")
        self.link.send_command("start")
        self.link.log_text("* flight restarted")

    # ---------------- ROS outputs
    def _publish_ros(self):
        vals, vals_t, lt, lt_t, *_ = self.link.snapshot()
        st = int(vals.get("LZ_STATE", -1)) if time.time() - vals_t < 1.0 else -1
        self.state_pub.publish(String(data=STATES[st] if 0 <= st < 8 else "NO_LINK"))
        self.telem_pub.publish(String(data=json.dumps({**vals, "phase": self.phase, "lt": lt})))
        if lt and time.time() - lt_t < 0.6:
            m = PointStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "base_link_frd"
            m.point.x, m.point.y, m.point.z = lt["x"], lt["y"], lt["z"]
            self.target_pub.publish(m)
        if self.overlay.frame is not None and self.overlay_pub.get_subscription_count():
            self.overlay_pub.publish(self.bridge.cv2_to_imgmsg(self.overlay.frame, encoding="bgr8"))

    # ---------------- ground-station window
    def render(self):
        now = time.time()
        vals, vals_t, lt, lt_t, hb_t, texts, counts, bad_crc = self.link.snapshot()
        H, PW = 600, 460
        ov = self.overlay.frame
        if ov is not None and now - self.overlay.time < 2.0:
            video, label = ov, f"APP OVERLAY from board  {self.overlay.fps:4.1f} fps"
        elif self.raw_frame is not None:
            video, label = self.raw_frame.copy(), "RAW SIM CAMERA (no overlay from board)"
        else:
            video, label = np.zeros((480, 640, 3), np.uint8), "NO VIDEO"
        vw = int(video.shape[1] * H / video.shape[0])
        canvas = np.zeros((H, vw + PW, 3), np.uint8)
        canvas[:, :vw] = cv2.resize(video, (vw, H))
        cv2.rectangle(canvas, (0, 0), (vw, 22), (0, 0, 0), -1)
        cv2.putText(canvas, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        x0, y = vw + 12, 0
        canvas[:, vw:] = (32, 28, 24)

        def line(txt, color=(230, 230, 230), scale=0.48, dy=21, bold=1):
            nonlocal y
            y += dy
            cv2.putText(canvas, txt, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)

        link_ok = hb_t and now - hb_t < 3
        fresh = now - vals_t < 1.0
        line("LANDING-ZONE GCS  (MAVLink sys 191)", (255, 200, 120), 0.55, 26, 1)
        line(f"link {'OK' if link_ok else 'NO HEARTBEAT'}  rx {sum(counts.values())}  tx {self.link.tx}  "
             f"badcrc {bad_crc}", (0, 220, 0) if link_ok else (0, 0, 255))
        st = int(vals.get("LZ_STATE", -1)) if fresh else -1
        line(STATES[st] if 0 <= st < 8 else "NO TELEMETRY", STATE_COLORS[st] if 0 <= st < 8 else (0, 0, 255),
             0.95, 38, 2)
        if fresh:
            src = SOURCES.get(int(vals.get("LZ_TGT_SRC", -1)), "?")
            saf = int(vals.get("LZ_SAFETY", 0))
            line(f"target #{int(vals.get('LZ_TGT_ID', 0))}  {src}  {SAFETY[saf] if 0 <= saf < 4 else saf}  "
                 f"score {vals.get('LZ_SCORE', 0):.2f}",
                 [(200, 200, 200), (0, 0, 255), (0, 200, 255), (0, 230, 0)][saf if 0 <= saf < 4 else 0])
            line(f"reasons {reasons_str(int(vals.get('LZ_REASONS', 0)))}", scale=0.42, dy=19)
            line(f"fwd {vals.get('LZ_FWD_M', 0):+6.2f}  right {vals.get('LZ_RIGHT_M', 0):+6.2f}  "
                 f"dist {vals.get('LZ_DIST_M', -1):5.2f} m")
            line(f"brg {vals.get('LZ_BRG_DEG', 0):+6.1f}  N {vals.get('LZ_NORTH_M', 0):+6.2f}  "
                 f"E {vals.get('LZ_EAST_M', 0):+6.2f}")
            line(f"alt {vals.get('LZ_ALT_M', -1):5.1f} m  clear {vals.get('LZ_CLEAR_M', 0):5.1f} m  "
                 f"aligned {int(vals.get('LZ_ALIGNED', 0))}")
            line(f"dx {vals.get('LZ_DX_PX', 0):+6.1f} dy {vals.get('LZ_DY_PX', 0):+6.1f} px  "
                 f"cand {int(vals.get('LZ_NCAND', 0))} trk {int(vals.get('LZ_NTRACK', 0))}")
            line(f"adv vel  fwd {vals.get('LZ_VX', 0):+5.2f} right {vals.get('LZ_VY', 0):+5.2f} "
                 f"down {vals.get('LZ_VZ', 0):+5.2f}")
            line(f"frame {int(vals.get('LZ_FRAME', 0))}  app {vals.get('LZ_FPS', 0):4.1f} fps")
        else:
            for _ in range(8):
                line("")
        if lt and now - lt_t < 0.6:
            line(f"LANDING_TARGET x{lt['x']:+.2f} y{lt['y']:+.2f} z{lt['z']:.1f} "
                 f"ang {math.degrees(lt['angle_x']):+.1f}/{math.degrees(lt['angle_y']):+.1f}", (255, 255, 0), 0.44)
        else:
            line("LANDING_TARGET -", (120, 120, 120), 0.44)

        with self.lock:
            pos, yaw, landed = self.pos, self.yaw, self.landed_err
        line("SIM AUTOPILOT", (255, 200, 120), 0.52, 30)
        line(f"phase {self.phase}", (0, 255, 0) if self.phase == "LANDED" else (255, 255, 255))
        if pos:
            err = math.hypot(pos[0] - self.pad_truth[0], pos[1] - self.pad_truth[1])
            line(f"pos {pos[0]:+6.2f} {pos[1]:+6.2f} {pos[2]:6.2f}  hdg {(90 - math.degrees(yaw)) % 360:5.1f}")
            line(f"alt sent {max(self.altitude(), 0):5.2f} m   pad err {err:5.2f} m"
                 + (f"  LANDED {landed:.2f}" if landed is not None else ""))
        c = self.cmd
        line(f"cmd fwd {c[0]:+5.2f} right {c[1]:+5.2f} down {c[2]:+5.2f}")
        y += 6
        for t, txt in texts[-7:]:
            line(f"{time.strftime('%H:%M:%S', time.localtime(t))} {txt}"[:52], (200, 200, 120), 0.4, 17)
        cv2.putText(canvas, "s start p pause a abort r reset g ping t restart q quit", (x0, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        return canvas

    def close(self):
        self._command(0, 0, 0)
        self.overlay.running = False
        self.link.close()
        self.log_file.close()


def main():
    rclpy.init()
    node = LzSimAutopilot()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    keys = {ord("s"): "start", ord("p"): "stop", ord("a"): "abort", ord("r"): "reset", ord("g"): "ping"}
    last_snap = 0.0
    try:
        node.link.send_command("reset")   # fresh tracker on the board for a new flight
        node.link.send_command("start")
        while rclpy.ok():
            canvas = node.render()
            if node.snapshot_path and time.time() - last_snap > 1.0:
                cv2.imwrite(node.snapshot_path, canvas)
                last_snap = time.time()
            if node.display:
                cv2.imshow("Landing zone - Gazebo sim", canvas)
                k = cv2.waitKey(50) & 0xFF
                if k in keys:
                    node.link.send_command(keys[k])
                elif k == ord("t"):
                    node.restart_flight()
                elif k in (ord("q"), 27):
                    break
            else:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
