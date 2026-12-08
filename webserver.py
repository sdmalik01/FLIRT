"""
Live dashboard server (Python standard library only, no Flask needed).

    /               dashboard page (web/index.html)
    /video          annotated camera feed (MJPEG)
    /events         live data, 10x per second (Server-Sent Events)
    /api/state      latest data as JSON
    /api/history    last few minutes of scores, for the graph
    /api/label      POST {"label": 0..5}  (record mode from your phone)
    /download       the current session CSV
"""
import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
HISTORY_SECONDS = 300


class Hub:
    """Everything the camera loop shares with the web clients."""

    def __init__(self):
        self.lock = threading.Condition()
        self.jpeg, self.frame_id = None, 0
        self.state_json = "{}"
        self.history = deque()               # (t, {id: score})
        self.label_callback = None
        self.log_path = None
        self.flush_callback = None
        self.running = True

    def put_frame(self, jpeg_bytes):
        with self.lock:
            self.jpeg = jpeg_bytes
            self.frame_id += 1
            self.lock.notify_all()

    def wait_frame(self, last_id, timeout=2.0):
        with self.lock:
            if self.frame_id == last_id:
                self.lock.wait(timeout)
            return self.jpeg, self.frame_id

    def put_state(self, state):
        js = json.dumps(state)
        with self.lock:
            self.state_json = js
            t = state["t"]
            self.history.append((t, {str(p["id"]): p["score"] for p in state["people"] if p["visible"]}))
            while self.history and t - self.history[0][0] > HISTORY_SECONDS:
                self.history.popleft()

    def get_state(self):
        with self.lock:
            return self.state_json

    def get_history(self):
        with self.lock:
            return [{"t": t, "scores": s} for t, s in self.history]


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):        # keep the console quiet
            pass

        def _send(self, code, body, ctype, extra=None):
            body = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path in ("/", "/index.html"):
                    with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                elif path == "/video":
                    self._stream_video()
                elif path == "/events":
                    self._stream_events()
                elif path == "/api/state":
                    self._send(200, hub.get_state(), "application/json")
                elif path == "/api/history":
                    self._send(200, json.dumps(hub.get_history()), "application/json")
                elif path == "/download" and hub.log_path and os.path.exists(hub.log_path):
                    if hub.flush_callback:
                        hub.flush_callback()
                    with open(hub.log_path, "rb") as f:
                        name = os.path.basename(hub.log_path)
                        self._send(200, f.read(), "text/csv",
                                   {"Content-Disposition": f'attachment; filename="{name}"'})
                else:
                    self._send(404, "not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            if self.path == "/api/label":
                n = int(self.headers.get("Content-Length", 0))
                try:
                    label = int(json.loads(self.rfile.read(n) or b"{}").get("label", 0))
                    if hub.label_callback and 0 <= label <= 5:
                        hub.label_callback(label)
                    self._send(200, '{"ok": true}', "application/json")
                except (ValueError, TypeError):
                    self._send(400, '{"ok": false}', "application/json")
            else:
                self._send(404, "not found", "text/plain")

        def _stream_video(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            last = -1
            while hub.running:
                jpeg, fid = hub.wait_frame(last)
                if jpeg is None or fid == last:
                    continue
                last = fid
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()

        def _stream_events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            while hub.running:
                self.wfile.write(b"data: " + hub.get_state().encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.1)

    return Handler


def start_server(hub, port, host="0.0.0.0"):
    server = ThreadingHTTPServer((host, port), make_handler(hub))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
