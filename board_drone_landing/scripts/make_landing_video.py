#!/usr/bin/env python3
"""Render a synthetic downward-camera LANDING flight: cruise over the nav map,
pass a secondary helipad, reach the primary helipad, align over it and descend.

Helipad textures are real aerial crops (from the detector's validation frames)
composited onto the satellite map with a feathered alpha, each warped straight
from its own higher-resolution patch so the pad stays sharp at low altitude.

  python3 scripts/make_landing_video.py MAP.png PAD_A.jpg PAD_B.jpg out.avi \
          [--gsd 0.28] [--hfov 70] [--fps 10] [--size 1280x720]

Writes out.avi (MJPG) and out.avi.truth.csv with per-frame ground truth:
  frame,phase,x_m,y_m,alt_m,yaw_deg,padA_fwd_m,padA_right_m,padB_fwd_m,padB_right_m
x_m/y_m: drone position in map metres (x east, y south = image down).
padX_fwd_m/padX_right_m: pad centre relative to the drone in the BODY frame
(forward = top of the image, right = right of the image) -> compare with the
displacement telemetry of the landing pipeline.
"""
import argparse
import math
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("map"); ap.add_argument("pad_a"); ap.add_argument("pad_b"); ap.add_argument("out")
ap.add_argument("--gsd", type=float, default=0.28, help="map metres per pixel")
ap.add_argument("--hfov", type=float, default=70.0)
ap.add_argument("--fps", type=float, default=10.0)
ap.add_argument("--size", default="1280x720")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

W, H = map(int, args.size.split("x"))
world = cv2.imread(args.map)
assert world is not None, args.map
G = args.gsd


def load_pad(path, crop, pad_gsd):
    img = cv2.imread(path)
    assert img is not None, path
    x0, y0, x1, y1 = crop
    return img[y0:y1, x0:x1].copy(), pad_gsd


def feather_mask(h, w, border):
    m = np.zeros((h, w), np.float32)
    cv2.rectangle(m, (border, border), (w - border - 1, h - border - 1), 1.0, cv2.FILLED)
    m = cv2.GaussianBlur(m, (0, 0), border / 2.5)
    return m


# Pad A (primary): grass-field helipad, crop centred on the pad.
# Pad B (secondary): helipad on a lot; both crops avoid the image watermark.
PAD_A = dict(tex=load_pad(args.pad_a, (70, 63, 550, 543), 0.09), centre_m=(1045 * G, 435 * G))
PAD_B = dict(tex=load_pad(args.pad_b, (90, 80, 530, 520), 0.09), centre_m=(905 * G, 690 * G))
for p in (PAD_A, PAD_B):
    tex, pg = p["tex"]
    p["img"], p["gsd"] = tex, pg
    p["mask"] = feather_mask(tex.shape[0], tex.shape[1], 40)

# ---------------------------------------------------------------- trajectory
# Each sample: (x_m, y_m, alt_m, yaw_deg, phase)
traj = []
fps = args.fps
start = np.array([640 * G, 760 * G])
padA = np.array(PAD_A["centre_m"])
# arrive 9 m east / 6 m south of the pad (imperfect approach), then align
arrive = padA + np.array([9.0, 6.0])
cruise_speed = 6.0
yaw0 = math.degrees(math.atan2(arrive[0] - start[0], -(arrive[1] - start[1])))  # 0 = north, CW
L = np.linalg.norm(arrive - start)
n = int(L / cruise_speed * fps)
for i in range(n):
    p = start + (arrive - start) * i / n
    traj.append((p[0], p[1], 60.0, yaw0, "APPROACH"))
# hover/align: exponential convergence to the pad centre, yaw rotating to 0
n_align = int(6 * fps)
for i in range(n_align):
    a = 1.0 - math.exp(-3.0 * i / n_align)
    p = arrive + (padA + np.array([1.5, 1.0]) - arrive) * a
    yaw = yaw0 + (0.0 - yaw0) * a
    traj.append((p[0], p[1], 60.0, yaw, "ALIGN"))
# descent 60 -> 14 m at ~2 m/s with gusty drift that the vehicle corrects
n_desc = int(23 * fps)
rng_w = np.random.default_rng(args.seed)
off = np.array([1.5, 1.0])
for i in range(n_desc):
    t = i / fps
    alt = 60.0 - 46.0 * i / (n_desc - 1)
    gust = np.array([math.sin(t * 0.9) * 0.08, math.cos(t * 0.7) * 0.06]) + rng_w.normal(0, 0.01, 2)
    off = off * 0.97 + gust
    traj.append((padA[0] + off[0], padA[1] + off[1], alt, 3.0 * math.sin(t * 0.4), "DESCENT"))
# short hover at the final altitude
for i in range(int(3 * fps)):
    traj.append((padA[0] + off[0], padA[1] + off[1], 14.0, traj[-1][3], "HOVER"))

# smooth heading over the approach->align transition
yaws = np.unwrap(np.radians([t[3] for t in traj]))
yaws = np.degrees(np.convolve(np.pad(yaws, 7, mode="edge"), np.ones(15) / 15, mode="valid"))


def to_h(A):
    return np.vstack([A, [0, 0, 1]])


def body_offset(drone_xy, yaw_deg, target_xy):
    """Target relative to the drone: (forward, right) metres in the body frame."""
    d = np.asarray(target_xy) - np.asarray(drone_xy)      # map: x east, y south
    north, east = -d[1], d[0]
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return north * c + east * s, -north * s + east * c


vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
assert vw.isOpened(), args.out
truth = open(args.out + ".truth.csv", "w")
truth.write("frame,phase,x_m,y_m,alt_m,yaw_deg,padA_fwd_m,padA_right_m,padB_fwd_m,padB_right_m\n")
rng = np.random.default_rng(args.seed + 1)
for i, ((x, y, alt, _, phase), yaw) in enumerate(zip(traj, yaws)):
    frame_gsd = 2 * alt * math.tan(math.radians(args.hfov / 2)) / W     # m per frame px
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[c, -s], [s, c]])
    # frame px -> world metres
    Am = np.zeros((2, 3))
    Am[:, :2] = R * frame_gsd
    Am[:, 2] = np.array([x, y]) - Am[:, :2] @ np.array([W / 2, H / 2])
    # frame px -> map px
    Amap = Am / G
    f = cv2.warpAffine(world, Amap, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    for pad in (PAD_B, PAD_A):
        ph, pw = pad["img"].shape[:2]
        # pad px -> world metres
        P = np.array([[pad["gsd"], 0, pad["centre_m"][0] - pad["gsd"] * pw / 2],
                      [0, pad["gsd"], pad["centre_m"][1] - pad["gsd"] * ph / 2]])
        # frame px -> pad px
        F = (np.linalg.inv(to_h(P)) @ to_h(Am))[:2]
        tex = cv2.warpAffine(pad["img"], F, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        m = cv2.warpAffine(pad["mask"], F, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT)[..., None]
        f = f * (1 - m) + tex * m
    # camera look: exposure/colour change, optics blur, sensor noise
    f = np.clip(((f / 255.0) ** 0.9) * 255 * 1.05 + 4, 0, 255)
    f = cv2.GaussianBlur(f, (0, 0), 0.8)
    f = np.clip(f + rng.normal(0, 3.5, f.shape), 0, 255).astype(np.uint8)
    vw.write(f)
    fa = body_offset((x, y), yaw, PAD_A["centre_m"])
    fb = body_offset((x, y), yaw, PAD_B["centre_m"])
    truth.write(f"{i},{phase},{x:.3f},{y:.3f},{alt:.2f},{yaw % 360:.2f},"
                f"{fa[0]:.3f},{fa[1]:.3f},{fb[0]:.3f},{fb[1]:.3f}\n")
vw.release(); truth.close()
print(f"{len(traj)} frames ({len(traj) / fps:.0f} s) -> {args.out}")
