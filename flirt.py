"""
F.L.I.R.T - live multi-person engagement meter + web dashboard.

    python flirt.py                         # webcam, window + dashboard on http://<this-pc>:5000
    python flirt.py --no-window             # dashboard only (watch from your phone)
    python flirt.py --source http://<esp32-ip>:81/stream     # ESP32-CAM
    python flirt.py --udp <xiao-ip>:4210    # send left-to-right verdicts to the XIAO + OLED

Window keys:  q / Esc quit    d debug info on/off
              0..5 record label (1 = WRAP IT UP ... 5 = ENGAGED, 0 = off) - also on the web page
Every run is logged to logs/session_*.csv  ->  python analyze.py  for graphs.
"""
import argparse
import os
import socket
import time

import cv2

import config as C
from engine import EngagementEngine
from outputs import SessionLogger, lan_ip, oled_packet
from webserver import Hub, start_server

LABEL_NAMES = {0: "off", 1: "WRAP IT UP", 2: "LOSING INTEREST", 3: "NEUTRAL", 4: "INTERESTED", 5: "ENGAGED"}
FACE_POINTS = [33, 263, 61, 291, 1, 152]


def open_source(src, width, height):
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap, True             # webcam: mirror it so it feels natural
    return cv2.VideoCapture(src), False


def text(img, s, org, scale=0.5, col=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def draw(frame, people, mirror, debug, fps, label, url):
    """Draw every person's box, verdict and score bar onto the (already mirrored) frame."""
    h, w = frame.shape[:2]
    X = (lambda x: (1 - x) * w) if mirror else (lambda x: x * w)

    for p in people:
        _, name, short, col = p.level
        x0, y0, x1, y1 = p.box
        bx0, bx1 = sorted((int(X(x0)), int(X(x1))))
        by0, by1 = int(y0 * h), int(y1 * h)
        pcol = C.person_colour(p.id)
        cv2.rectangle(frame, (bx0, by0), (bx1, by1), col, 2 if p.visible else 1)
        if p.visible and p.face_landmarks:
            for i in FACE_POINTS:
                lm = p.face_landmarks[i]
                cv2.circle(frame, (int(X(lm.x)), int(lm.y * h)), 2, (255, 255, 255), -1)
        if p.visible and p.pose_landmarks:
            pl = p.pose_landmarks
            for a, b in [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]:
                if pl[a].visibility > 0.5 and pl[b].visibility > 0.5:
                    cv2.line(frame, (int(X(pl[a].x)), int(pl[a].y * h)),
                             (int(X(pl[b].x)), int(pl[b].y * h)), pcol, 2)

        # label tag above the box
        tag = f"P{p.id}  {name}  {int(round(p.score * 100))}%" if p.visible and p.cues else f"P{p.id}  ?"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(by0 - 8, th + 6)
        cv2.rectangle(frame, (bx0, ty - th - 6), (bx0 + tw + 10, ty + 4), col, -1)
        cv2.putText(frame, tag, (bx0 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        # vertical score bar on the right of the box
        bh = by1 - by0
        cv2.rectangle(frame, (bx1 + 6, by0), (bx1 + 14, by1), (70, 70, 70), -1)
        cv2.rectangle(frame, (bx1 + 6, by1 - int(bh * p.score)), (bx1 + 14, by1), col, -1)

        if debug and p.visible and p.cues:
            pos, neg = p.scorer.top_reasons(2)
            lines = [f"yaw {p.raw['yaw']:+.0f} pitch {p.raw['pitch']:+.0f}"]
            lines += [f"+{k} {v:.1f}" for k, v in pos] + [f"-{k} {abs(v):.1f}" for k, v in neg]
            for k, s in enumerate(lines):
                text(frame, s, (bx0, by1 + 16 + 15 * k), 0.42,
                     (200, 200, 200) if k == 0 else ((80, 220, 80) if s[0] == "+" else (90, 90, 255)))

    # bottom strip: the lineup exactly as the OLED will show it (left to right)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 34), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    x = 10
    if not people:
        text(frame, "looking for faces...", (x, h - 11), 0.55, (170, 170, 170))
    for p in people:
        _, _, short, col = p.level
        s = f"P{p.id} {short} {int(round(p.score * 100))}%" if p.visible and p.cues else f"P{p.id} ?"
        text(frame, s, (x, h - 11), 0.55, col, 1)
        x += cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 24

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    top = f"{fps:4.1f} fps   {len(people)} people   {url}"
    cv2.putText(frame, top, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    if label:
        rec = f"REC {label}: {LABEL_NAMES[label]}"
        (tw, _), _ = cv2.getTextSize(rec, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.circle(frame, (w - tw - 26, 13), 5, (60, 60, 255), -1)
        cv2.putText(frame, rec, (w - tw - 14, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 255), 1, cv2.LINE_AA)


def build_state(people, t, fps, engine, logger, url):
    ppl = [p.summary() for p in people]
    return {"t": round(t, 3), "fps": round(fps, 1), "people": ppl,
            "oled": oled_packet(ppl).strip(), "label": logger.label,
            "label_name": LABEL_NAMES[logger.label], "session": os.path.basename(logger.path),
            "weights_source": engine.weights_source, "url": url,
            "levels": [{"thr": thr, "name": n, "short": s, "color": C.bgr_hex(c)} for thr, n, s, c in C.LEVELS]}


def main():
    ap = argparse.ArgumentParser(description="F.L.I.R.T engagement meter")
    ap.add_argument("--source", default="0", help="webcam index or stream URL")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--max-people", type=int, default=C.MAX_PEOPLE)
    ap.add_argument("--no-pose", action="store_true", help="skip body pose (faster)")
    ap.add_argument("--tiles", type=int, default=0,
                    help="also scan N zoomed slices for small/far faces (try 3; slower)")
    ap.add_argument("--default-weights", action="store_true", help="ignore weights.json")
    ap.add_argument("--no-window", action="store_true", help="no OpenCV window, web dashboard only")
    ap.add_argument("--no-web", action="store_true", help="don't start the web dashboard")
    ap.add_argument("--port", type=int, default=C.WEB_PORT)
    ap.add_argument("--udp", help="HOST:PORT of the XIAO, gets the left-to-right verdict line")
    args = ap.parse_args()

    cap, mirror = open_source(args.source, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {args.source!r}")
    engine = EngagementEngine(use_pose=not args.no_pose, use_trained_weights=not args.default_weights,
                              max_people=args.max_people, mirror=mirror, tiles=args.tiles)
    logger = SessionLogger()
    print(f"Weights: {engine.weights_source}")
    print(f"Logging to {logger.path}")

    hub, url = None, "web off"
    if not args.no_web:
        hub = Hub()
        hub.log_path = logger.path
        hub.flush_callback = logger.flush
        hub.label_callback = lambda lbl: logger.set_label(lbl, time.monotonic())
        start_server(hub, args.port)
        url = f"http://{lan_ip()}:{args.port}"
        print(f"\n  Dashboard:  {url}   (same Wi-Fi on your phone)\n             http://localhost:{args.port}  (this computer)\n")

    udp = None
    if args.udp:
        host, port = args.udp.rsplit(":", 1)
        udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))

    debug, fps, last, fails = True, 0.0, time.monotonic(), 0
    last_udp = last_web = last_state = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails % 10 == 1:
                    print("Frame grab failed, retrying...")
                if fails % 25 == 0:          # stream dropped (ESP32 Wi-Fi etc.): reopen it
                    cap.release()
                    cap, _ = open_source(args.source, args.width, args.height)
                time.sleep(0.2)
                continue
            fails = 0
            t = time.monotonic()
            people = engine.process(frame, t)
            fps = 0.9 * fps + 0.1 / max(t - last, 1e-3)
            last = t

            state = build_state(people, t, fps, engine, logger, url)
            logger.log(state["people"], t)

            if udp and t - last_udp >= 1.0 / C.UDP_HZ:
                udp[0].sendto((state["oled"] + "\n").encode(), udp[1])
                last_udp = t

            if mirror:
                frame = cv2.flip(frame, 1)
            draw(frame, people, mirror, debug, fps, logger.label, url)

            if hub:
                if t - last_state >= 0.1:
                    hub.put_state(state)
                    last_state = t
                if t - last_web >= 1.0 / C.WEB_MAX_FPS:
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, C.WEB_JPEG_QUALITY])
                    if ok:
                        hub.put_frame(jpg.tobytes())
                    last_web = t

            if not args.no_window:
                cv2.imshow("F.L.I.R.T", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("d"):
                    debug = not debug
                if ord("0") <= key <= ord("5"):
                    logger.set_label(key - ord("0"), t)
    except KeyboardInterrupt:
        pass
    finally:
        if hub:
            hub.running = False
        logger.close()
        cap.release()
        cv2.destroyAllWindows()
        engine.close()


if __name__ == "__main__":
    main()
