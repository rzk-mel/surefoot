"""An imitation of the servers of Telegram, on this computer."""

import json
import random
import threading
import time
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = "123456:" + "A" * 35


class Telegram:
    def __init__(self):
        self.updates, self.sent, self.calls, self.files = [], [], [], {}
        self.wrong = []  # answers instead of the next ones to messages: (status, about it)
        self.lose = 0.0  # how often an answer gets lost
        self.lock, outer = threading.Lock(), self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def give(self, status, data):
                raw = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(status)
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                assert self.path.startswith(f"/file/bot{TOKEN}/")
                self.give(200, outer.files[self.path.split("/")[-1]])

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["content-length"]))
                kind = self.headers["content-type"]
                if kind == "application/json":
                    data = json.loads(raw)
                else:
                    parts = BytesParser().parsebytes(f"Content-Type: {kind}\r\n\r\n".encode() + raw).get_payload()
                    where = "content-disposition"
                    data = {p.get_param("name", header=where): p.get_payload(decode=True) for p in parts}
                _, bot, method = self.path.split("/")
                if bot != f"bot{TOKEN}":
                    return self.give(401, {"ok": False, "error_code": 401, "description": "Unauthorized"})
                made = outer.answer(method, data)
                if made is None:
                    self.close_connection = True
                    return None
                return self.give(made[0], made[1])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, method, data):
        if method == "getUpdates":
            end = time.time() + min(data["timeout"], 0.3)
            while True:
                with self.lock:
                    self.updates = [u for u in self.updates if u["update_id"] >= data["offset"]]
                    if self.updates or time.time() > end:
                        return 200, {"ok": True, "result": self.updates[:100]}
                time.sleep(0.01)
        with self.lock:
            self.calls.append(method)
            if method.startswith("send") and method != "sendChatAction":
                if self.wrong:
                    status, about = self.wrong.pop(0)
                    return status, {"ok": False, "error_code": status, **about}
                self.sent.append(data)
            if random.random() < self.lose:
                return None
        if method == "getMe":
            return 200, {"ok": True, "result": {"id": 99, "username": "Shop_bot"}}
        if method == "getFile":
            return 200, {"ok": True, "result": {"file_path": f"docs/{data['file_id']}"}}
        return 200, {"ok": True, "result": True}

    def write(self, text="", person=7, about=None, **more):
        """Somebody writes to the bot."""
        with self.lock:
            self.count = getattr(self, "count", 0) + 1
            message = {"message_id": self.count, "chat": {"id": person, "type": "private"},
                       "from": {"id": person, "is_bot": False, "username": f"User{person}"}}  # fmt: skip
            message |= (about or {}) | more
            self.updates.append({"update_id": self.count, "message": message | ({"text": text} if text else {})})

    def texts(self, chat=7):
        return [s["text"] for s in self.sent if str(s["chat_id"]) == str(chat) and "text" in s]
