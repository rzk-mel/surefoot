"""An imitation of the servers of Slack, on this computer."""

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

BOT, APP = "xoxb-bot", "xapp-app"
PEOPLE = {
    "U7": {"name": "ani", "locale": "en-US", "profile": {"display_name": "Ani"}},
    "U8": {"name": "budi", "locale": "id-ID", "profile": {"display_name": "", "real_name": "Budi S"}},
    "UBOT": {"name": "shop", "profile": {}},
}


class Slack:
    def __init__(self):
        self.sent, self.calls, self.files, self.uploads = [], [], {}, {}
        self.waiting, self.acked = {}, []  # envelopes that nobody has confirmed, and those that somebody has
        self.wrong = []  # answers instead of the next ones to messages
        self.thread = []  # what conversations.replies returns
        self.lose = 0.0  # how often an answer gets lost
        self.close_after = 0  # envelopes after which a connection has to be renewed
        self.connections, self.count = 0, 0
        self.lock, outer = threading.RLock(), self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def give(self, status, data, **headers):
                raw = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(status)
                for k, v in {"content-length": str(len(raw)), **headers}.items():
                    self.send_header(k.replace("_", "-"), v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.headers["authorization"] != f"Bearer {BOT}":
                    return self.give(200, b"<html>Sign in", content_type="text/html")
                return self.give(200, outer.files[self.path.split("/")[-1]])

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["content-length"]))
                method = self.path.split("/")[-1]
                if self.path.startswith("/upload/"):
                    outer.uploads[method]["data"] = raw
                    return self.give(200, b"OK")
                token = APP if method == "apps.connections.open" else BOT
                if self.headers["authorization"] != f"Bearer {token}":
                    return self.give(200, {"ok": False, "error": "invalid_auth"})
                made = outer.answer(method, {k: v[0] for k, v in parse_qs(raw.decode()).items()})
                if made is None:
                    self.close_connection = True
                    return None
                return self.give(*made) if isinstance(made, tuple) else self.give(200, made)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.sockets = serve(self.socket, "127.0.0.1", 0)
        threading.Thread(target=self.sockets.serve_forever, daemon=True).start()

    def socket(self, to):
        """One connection. An envelope goes to one of them, and again to another one if it is not confirmed."""
        done = 0
        with self.lock:
            self.connections += 1
        try:
            to.send(json.dumps({"type": "hello"}))
            while True:
                with self.lock:
                    now = time.time()
                    ready = [w for w in self.waiting.values() if w["again"] <= now]
                    for w in ready:
                        w["again"] = now + 1.0
                for w in ready:
                    to.send(json.dumps(w["envelope"]))
                    done += 1
                    if self.close_after and done >= self.close_after:
                        to.send(json.dumps({"type": "disconnect", "reason": "refresh_requested"}))
                        while True:  # what it still has to say, until it goes
                            self.confirm(json.loads(to.recv(timeout=5)))
                try:
                    self.confirm(json.loads(to.recv(timeout=0.02)))
                except TimeoutError:
                    continue
        except (ConnectionClosed, TimeoutError):
            pass

    def confirm(self, found):
        with self.lock:
            self.acked.append(found["envelope_id"])
            self.waiting.pop(found["envelope_id"], None)

    def answer(self, method, data):
        with self.lock:
            self.calls.append((method, data))
            if method == "auth.test":
                return {"ok": True, "user_id": "UBOT", "user": "shop", "team": "Toko"}
            if method == "apps.connections.open":
                return {"ok": True, "url": f"ws://127.0.0.1:{self.sockets.socket.getsockname()[1]}/"}
            if method == "users.info":
                if data["user"] not in PEOPLE:
                    return {"ok": False, "error": "user_not_found"}
                return {"ok": True, "user": PEOPLE[data["user"]]}
            if method == "conversations.replies":
                return {"ok": True, "messages": self.thread}
            if method == "files.getUploadURLExternal":
                id = f"F{len(self.uploads)}"
                self.uploads[id] = data
                return {"ok": True, "upload_url": f"{self.url}/upload/{id}", "file_id": id}
            if method in ("chat.postMessage", "files.completeUploadExternal"):
                if self.wrong:
                    return self.wrong.pop(0)
                self.sent.append(data)
                if random.random() < self.lose:
                    return None
        return {"ok": True}

    def write(self, text="", user="U7", channel="D7", twice=False, **more):
        """Somebody writes to the app. Returns the ts of the message."""
        with self.lock:
            self.count += 1
            ts = f"{1000 + self.count}.000100"
            event = {"type": "message", "channel_type": "im"} if channel[0] == "D" else {"type": "app_mention"}
            event |= {"user": user, "channel": channel, "ts": ts, "text": text} | more
            for n in range(1 + twice):
                id = f"{self.count}-{n}"
                payload = {"event_id": f"Ev{id}", "event": event}
                self.waiting[id] = {
                    "again": 0,
                    "envelope": {"type": "events_api", "envelope_id": id, "payload": payload},
                }
        return ts

    def texts(self, channel="D7"):
        found = [s for s in self.sent if s.get("channel") == channel]
        return [json.loads(s["blocks"])[0]["text"] if "blocks" in s else s["text"] for s in found]
