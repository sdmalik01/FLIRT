"""Session CSV logger, OLED/XIAO packet format, small helpers."""
import csv
import os
import socket
import time

import config as C

LOG_FIELDS = ["time", "t", "person", "slot", "score", "level_idx", "level",
              "label", "t_since_label", "yaw", "pitch"] + C.CUE_NAMES


def oled_packet(people):
    """One line, people ordered LEFT to RIGHT:
        <count>;<id>,<pct>,<level_idx>;<id>,<pct>,<level_idx>...\\n
    level_idx: 0 WRAP IT UP .. 4 ENGAGED, -1 = unknown (face lost).
    e.g.  "2;1,87,4;2,34,1\\n"      nobody: "0;\\n"
    """
    parts = [f"{p['id']},{p['pct']},{p['level_idx']}" for p in people]
    return f"{len(people)};" + ";".join(parts) + "\n"


def lan_ip():
    """This computer's address on the Wi-Fi (what your phone should open)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))     # no packet is sent; just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class SessionLogger:
    """Every visible person, LOG_HZ rows/s, into logs/session_<date>_<time>.csv.
    The 'label' column is what you were acting in record mode (0 = no label)."""

    def __init__(self, folder=C.LOG_DIR):
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, time.strftime("session_%Y%m%d_%H%M%S.csv"))
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(LOG_FIELDS)
        self.t0 = None
        self.last_log = -1.0
        self.last_flush = 0.0
        self.label, self.label_t = 0, 0.0
        self.rows = 0

    def set_label(self, label, t):
        label = int(label)
        if label != self.label:
            self.label, self.label_t = label, t

    def log(self, people, t):
        if self.t0 is None:
            self.t0 = t
        if t - self.last_log < 1.0 / C.LOG_HZ:
            return
        self.last_log = t
        clock = time.strftime("%H:%M:%S") + f".{int((time.time() % 1) * 1000):03d}"
        for p in people:
            if not p["visible"]:
                continue
            self.w.writerow([clock, f"{t - self.t0:.2f}", p["id"], p["slot"], f"{p['score']:.4f}",
                             p["level_idx"], p["level"], self.label,
                             f"{t - self.label_t:.2f}" if self.label else "",
                             p["yaw"], p["pitch"]] + [f"{p['cues'][k]:.4f}" for k in C.CUE_NAMES])
            self.rows += 1
        if t - self.last_flush > 1.0:
            self.f.flush()
            self.last_flush = t

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()
        print(f"Saved {self.rows} rows to {self.path}")
