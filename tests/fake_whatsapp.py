"""An imitation of the servers of Meta for WhatsApp, on this computer. It follows what their documents say."""

import hashlib
import hmac
import json
import random
import threading
import time
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN, SECRET, NUMBER = "EAAtoken", "app-secret", "106540352242922"


class WhatsApp:
    def __init__(self):
        self.sent, self.calls, self.files, self.uploads = [], [], {}, {}
        self.wrong = []  # answers instead of the next ones to messages: (status, error)
        self.lose = 0.0  # how often an answer gets lost
        self.count, self.lock, outer = 0, threading.Lock(), self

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

            def known(self):
                if self.headers.get("authorization") == f"Bearer {TOKEN}":
                    return True
                self.give(401, {"error": {"message": "Session has expired", "type": "OAuthException", "code": 190}})
                return False

            def do_GET(self):
                path = self.path.split("?")[0].strip("/")
                if not self.known():
                    return
                if path == NUMBER:
                    self.give(200, {"verified_name": "Shop", "display_phone_number": "+62 811", "id": NUMBER})
                elif path.startswith("load/"):
                    self.give(200, outer.files[path[5:]])
                elif path in outer.files:
                    size = 30_000_000 if path == "large" else len(outer.files[path])
                    self.give(200, {"url": f"{outer.url}/load/{path}", "mime_type": "", "file_size": size, "id": path,
                                    "messaging_product": "whatsapp"})  # fmt: skip
                else:
                    self.give(400, {"error": {"message": "Unsupported get request.", "code": 100}})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["content-length"]))
                if not self.known():
                    return
                kind = self.headers["content-type"]
                if self.path == f"/{NUMBER}/media":
                    parts = BytesParser().parsebytes(f"Content-Type: {kind}\r\n\r\n".encode() + raw).get_payload()
                    where = "content-disposition"
                    data = {p.get_param("name", header=where): p for p in parts}
                    assert data["messaging_product"].get_payload() == "whatsapp"
                    id = str(len(outer.uploads) + 1)
                    outer.uploads[id] = (data["file"].get_content_type(), data["file"].get_payload(decode=True))
                    self.give(200, {"id": id})
                    return
                assert self.path == f"/{NUMBER}/messages"
                made = outer.answer(json.loads(raw))
                if made is None:
                    self.close_connection = True
                else:
                    self.give(*made)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, data):
        assert data["messaging_product"] == "whatsapp"
        with self.lock:
            if "status" in data:
                self.calls.append(data)
                return 200, {"success": True}
            assert ("to" in data) != ("recipient" in data)
            assert len(data.get("text", {}).get("body", "")) <= 4096
            if self.wrong:
                status, error = self.wrong.pop(0)
                return status, {"error": error}
            self.sent.append(data)
            if random.random() < self.lose:
                return None
            return 200, {"messaging_product": "whatsapp", "messages": [{"id": f"wamid.out{len(self.sent)}"}]}

    def texts(self, person="6281"):
        return [s["text"]["body"] for s in self.sent if person in (s.get("to"), s.get("recipient")) and "text" in s]

    def message(self, text="", person="6281", at=None, **more):
        """Somebody writes to the number. Returns one value, as it is in a delivery."""
        with self.lock:
            self.count += 1
            id = f"wamid.in{self.count}"
        hidden = not person.isdigit()
        sender = {"from_user_id": person} if hidden else {"from": person, "from_user_id": f"ID.{person}"}
        contact = {"profile": {"name": "Ani", "username": "ani"}, "user_id": person} if hidden else {
            "profile": {"name": "Ani"}, "wa_id": person, "user_id": f"ID.{person}"}  # fmt: skip
        content = more or {"type": "text", "text": {"body": text}}
        when = str(int(at or time.time()))
        return {"contacts": [contact], "messages": [{**sender, "id": id, "timestamp": when, **content}]}


def delivery(*values, number=NUMBER):
    """The body of a request of Meta."""
    about = {"messaging_product": "whatsapp", "metadata": {"display_phone_number": "62811", "phone_number_id": number}}
    changes = [{"field": "messages", "value": about | v} for v in values]
    return json.dumps({"object": "whatsapp_business_account", "entry": [{"id": "1", "changes": changes}]}).encode()


def signature(raw, secret=SECRET):
    return "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
