#!/usr/bin/env python3
"""Ground-side monitor for the landing-zone MAVLink telemetry (no pymavlink
needed). Run it on the computer the board sends to (default 192.168.1.76):

  python3 lz_telemetry_monitor.py                 # listen on UDP 14550, print a live summary
  python3 lz_telemetry_monitor.py --csv rx.csv    # also log every decoded value
  python3 lz_telemetry_monitor.py --send ping --board 192.168.1.2   # send a command, show the ACK

Commands (COMMAND_LONG to the board's UDP 14551, sys/comp 191/191):
  start (MAV_CMD_USER_1)  stop (USER_2)  select <id> (USER_3)  abort (USER_4)
  reset (USER_5)          ping (31015)

Decodes HEARTBEAT, LANDING_TARGET, NAMED_VALUE_FLOAT/INT, STATUSTEXT,
COMMAND_ACK; checks the MAVLink 2 CRC of each packet.
"""
import argparse
import socket
import struct
import sys
import time

STATES = ["SEARCHING", "CANDIDATE", "LOCKED", "ALIGNING", "DESCENDING", "FINAL", "HOLD", "ABORT"]
SOURCES = {-1: "-", 0: "HELIPAD", 1: "LANDABLE", 2: "SEG_AREA"}
SAFETY = ["UNKNOWN", "UNSAFE", "CAUTION", "SAFE"]
# msgid: (name, crc_extra)
MSGS = {0: ("HEARTBEAT", 50), 77: ("COMMAND_ACK", 143), 149: ("LANDING_TARGET", 200),
        251: ("NAMED_VALUE_FLOAT", 170), 252: ("NAMED_VALUE_INT", 44), 253: ("STATUSTEXT", 83),
        76: ("COMMAND_LONG", 152)}
COMMANDS = {"start": 31010, "stop": 31011, "select": 31012, "abort": 31013, "reset": 31014, "ping": 31015}


def x25(data, crc=0xFFFF):
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def parse(buf):
    """Yield (sysid, compid, msgid, payload, crc_ok) for each MAVLink 2 frame."""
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
        sysid, compid = buf[i + 5], buf[i + 6]
        msgid = buf[i + 7] | (buf[i + 8] << 8) | (buf[i + 9] << 16)
        payload = bytes(buf[i + 10:i + 10 + plen])
        crc_rx = struct.unpack_from("<H", buf, i + 10 + plen)[0]
        crc_ok = None
        if msgid in MSGS:
            crc_ok = x25(bytes([MSGS[msgid][1]]), x25(bytes(buf[i + 1:i + 10 + plen]))) == crc_rx
        yield sysid, compid, msgid, payload, crc_ok
        i = end


def pad(payload, n):
    return payload + b"\0" * (n - len(payload))   # MAVLink 2 trims trailing zeros


def build_command_long(seq, command, p1=0.0, target=(191, 191), src=(255, 190)):
    payload = struct.pack("<7fHBBB", p1, 0, 0, 0, 0, 0, 0, command, target[0], target[1], 0)
    while len(payload) > 1 and payload[-1] == 0:
        payload = payload[:-1]
    hdr = bytes([len(payload), 0, 0, seq & 0xFF, src[0], src[1], 76, 0, 0])
    crc = x25(bytes([152]), x25(hdr + payload))
    return b"\xFD" + hdr + payload + struct.pack("<H", crc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=14550)
    ap.add_argument("--csv", default="")
    ap.add_argument("--send", default="", help="start|stop|select|abort|reset|ping")
    ap.add_argument("--param", type=float, default=0.0, help="param1 (select: track id)")
    ap.add_argument("--board", default="192.168.1.2")
    ap.add_argument("--board-port", type=int, default=14551)
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until Ctrl-C)")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.5)
    if args.send:
        # sent from the bound socket; the board only accepts its configured GCS IP
        sock.sendto(build_command_long(0, COMMANDS[args.send], args.param), (args.board, args.board_port))
        print(f"sent {args.send} ({COMMANDS[args.send]}) p1={args.param} -> {args.board}:{args.board_port}")

    log = open(args.csv, "w") if args.csv else None
    if log:
        log.write("t_rx,sysid,msg,name,value\n")
    vals, counts, bad_crc = {}, {}, 0
    t0 = time.time()
    last_print = 0.0
    try:
        while not args.duration or time.time() - t0 < args.duration:
            try:
                data, peer = sock.recvfrom(4096)
            except socket.timeout:
                data = b""
            now = time.time()
            for sysid, compid, msgid, p, crc_ok in parse(data):
                name = MSGS.get(msgid, (f"MSG_{msgid}",))[0]
                counts[name] = counts.get(name, 0) + 1
                if crc_ok is False:
                    bad_crc += 1
                    continue
                if msgid == 251:
                    _, v, n = struct.unpack("<If10s", pad(p, 18))
                    key = n.rstrip(b"\0").decode()
                    vals[key] = v
                    if log: log.write(f"{now:.3f},{sysid},NVF,{key},{v:.4f}\n")
                elif msgid == 252:
                    _, v, n = struct.unpack("<Ii10s", pad(p, 18))
                    key = n.rstrip(b"\0").decode()
                    vals[key] = v
                    if log: log.write(f"{now:.3f},{sysid},NVI,{key},{v}\n")
                elif msgid == 149:
                    f = struct.unpack("<Q5fBB3f4fBB", pad(p, 60))
                    vals["LT"] = dict(ax=f[1], ay=f[2], dist=f[3], id=f[6], x=f[8], y=f[9], z=f[10], valid=f[16])
                    if log: log.write(f"{now:.3f},{sysid},LANDING_TARGET,x/y/z,{f[8]:.3f}/{f[9]:.3f}/{f[10]:.2f}\n")
                elif msgid == 253:
                    sev, txt = struct.unpack("<B50s", pad(p, 51)[:51])
                    txt = txt.split(b"\0")[0].decode(errors="replace")
                    print(f"\n[STATUSTEXT sev {sev}] {txt}")
                    if log: log.write(f"{now:.3f},{sysid},STATUSTEXT,{sev},{txt}\n")
                elif msgid == 77:
                    cmd, res = struct.unpack("<HB", pad(p, 3)[:3])
                    print(f"\n[COMMAND_ACK] command {cmd} result {res} ({'ACCEPTED' if res == 0 else 'not accepted'})")
            if now - last_print > 0.5 and vals:
                last_print = now
                st = int(vals.get("LZ_STATE", 0))
                lt = vals.get("LT")
                line = (f"\r{STATES[st] if 0 <= st < len(STATES) else st:<10} tgt #{int(vals.get('LZ_TGT_ID', 0))} "
                        f"{SOURCES.get(int(vals.get('LZ_TGT_SRC', -1)), '?'):<8} "
                        f"{SAFETY[int(vals.get('LZ_SAFETY', 0))]:<7} score {vals.get('LZ_SCORE', 0):.2f} | "
                        f"fwd {vals.get('LZ_FWD_M', 0):+6.2f} right {vals.get('LZ_RIGHT_M', 0):+6.2f} "
                        f"dist {vals.get('LZ_DIST_M', -1):5.2f} m alt {vals.get('LZ_ALT_M', -1):5.1f} | "
                        f"frame {int(vals.get('LZ_FRAME', 0))} {vals.get('LZ_FPS', 0):.1f} fps"
                        + (f" | LT x{lt['x']:+.2f} y{lt['y']:+.2f}" if lt else "") + "   ")
                sys.stdout.write(line)
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    print(f"\npackets: {counts}  bad_crc: {bad_crc}")
    if log:
        log.close()


if __name__ == "__main__":
    main()
