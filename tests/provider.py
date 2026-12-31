"""An imitation of the batches of Anthropic, OpenAI, Google and Mistral, on this computer."""

import datetime as dt
import json
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = {"claude": "claude-sonnet-5-6", "gpt": "gpt-6-luna", "gemini": "gemini-3.1-flash-lite", "mistral": "small"}


def text_of(body):
    """The last thing that was said to the model, and by whom."""
    messages = body.get("messages") or body.get("input")
    last = messages[-1]
    if last.get("type") == "function_call_output":
        return "tool", last["output"]
    content = last["content"]
    if isinstance(content, list):
        part = content[0]
        return ("tool", part["content"]) if part["type"] == "tool_result" else ("user", part["text"])
    return last["role"], content


class Provider:
    def __init__(self, answer=None, slow=0.0):
        self.answer = answer or (lambda body: f"<{text_of(body)[1]}>")
        self.slow = slow
        self.files, self.batches, self.deleted = {}, {}, []
        self.asked = []  # every question that was paid for
        self.no_billing = False  # as Google answers then
        self.lose = 0  # so many batches begin without an answer
        self.refuse = {}  # custom answers of whole batches: a function that gets the lines
        self.problems = {}  # by the text of a question: a list of errors that come first
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do(self):
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                with outer.lock:
                    found = outer.handle(self.command, self.path, self.headers, raw)
                if found is None:
                    self.close_connection = True
                    return
                status, data, *more = found
                body = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(status)
                for k, v in (more[0] if more else {}).items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_DELETE = do

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def base(self, kind):
        return self.url + {"gemini": "/v1beta/openai"}.get(kind, "/v1")

    def handle(self, method, path, headers, raw):
        path = path.partition("?")[0]
        path = re.sub("^/(v1beta/openai|v1)/", "/", path)
        # -- files
        if path == "/files" and method == "POST":
            assert b'name="purpose"' in raw
            return 200, {"id": self.keep(raw.split(b"\r\n\r\n")[-1].rpartition(b"\r\n--")[0])}
        if path == "/upload/v1beta/files":
            assert headers["x-goog-api-key"]
            assert headers["authorization"] is None
            return 200, {}, {"x-goog-upload-url": f"{self.url}/upload/here"}
        if path == "/upload/here":
            return 200, {"file": {"name": self.keep(raw)}}
        if found := re.fullmatch(r"/files/(.+)/content", path) or re.fullmatch(r"/download/v1beta/(.+):download", path):
            return 200, self.files[found[1]].encode()
        if method == "DELETE":
            name = path.removeprefix("/v1beta/").split("/", 1)[-1] if "v1beta" not in path else path[8:]
            self.deleted.append(name.lstrip("/"))
            return 200, {}
        # -- batches
        if path in ("/messages/batches", "/batches", "/batch/jobs") and method == "POST":
            given = json.loads(raw)
            if self.no_billing:
                return 400, [{"error": {"code": 400, "message": "Precondition check failed."}}]
            if "requests" in given:
                lines = [(r["custom_id"], r["params"]) for r in given["requests"]]
            else:
                file = given.get("input_file_id") or given["input_files"][0]
                lines = [(r["custom_id"], r["body"]) for r in map(json.loads, self.files[file].split("\n"))]
                given["file"] = file
            assert not any(b.get("stream") for _, b in lines)
            assert len({i for i, _ in lines}) == len(lines)
            assert all(re.fullmatch("[a-zA-Z0-9_-]{1,64}", i) for i, _ in lines)
            id = f"batch{len(self.batches)}"
            self.batches[id] = made = {"id": id, "made": time.time(), "given": given, "lines": lines, "path": path}
            made["why"] = self.refuse.pop("next", lambda _: "")(lines)
            if not made["why"]:
                self.asked += [text_of(b)[1] for _, b in lines]
            if self.lose:
                self.lose -= 1
                return None
            return 200, self.shown(made)
        if path in ("/messages/batches", "/batches", "/batch/jobs"):
            return 200, {"data": [self.shown(b) for b in reversed(self.batches.values())], "has_more": False}
        if found := re.fullmatch(r"/messages/batches/(\w+)/results", path):
            return 200, "\n".join(json.dumps(line) for line in self.results(self.batches[found[1]])).encode()
        if found := re.fullmatch(r"/(?:messages/batches|batches|batch/jobs)/(\w+)", path):
            return 200, self.shown(self.batches[found[1]])
        return 404, {"error": {"message": f"nothing at {method} {path}"}}

    def keep(self, raw):
        name = f"files/f{len(self.files)}"
        self.files[name] = raw.decode()
        return name

    def shown(self, batch):
        over = time.time() - batch["made"] >= self.slow
        if batch["path"] == "/messages/batches":
            made = dt.datetime.fromtimestamp(batch["made"], dt.UTC).isoformat()
            counts = {"processing": 0, "succeeded": len(batch["lines"])}
            return {"id": batch["id"], "processing_status": "ended" if over else "in_progress", "created_at": made,
                    "request_counts": counts}  # fmt: skip
        mistral, file = batch["path"] == "/batch/jobs", batch["given"]["file"]
        shown = {"id": batch["id"], "created_at": int(batch["made"]), "input_file_id": file, "input_files": [file]}
        if batch["why"]:
            errors = {"data": [{"code": batch["why"], "message": f"about {batch['why']}"}]}
            return shown | {"status": "failed", "errors": errors}
        if not over:
            return shown | {"status": "RUNNING" if mistral else "in_progress"}
        if "files" not in batch:
            lines = self.results(batch)
            good = [json.dumps(r, ensure_ascii=False) for r in lines if not r["error"]]
            bad = [json.dumps(r) for r in lines if r["error"]]
            batch["files"] = [self.keep("\n".join(x).encode()) if x else None for x in (good, bad)]
        names = ("output_file", "error_file") if mistral else ("output_file_id", "error_file_id")
        return shown | {"status": "SUCCESS" if mistral else "completed"} | dict(zip(names, batch["files"], strict=True))

    def results(self, batch):
        if "results" not in batch:
            batch["results"] = [self.result(batch, id, body) for id, body in batch["lines"]]
            random.shuffle(batch["results"])
        return batch["results"]

    def result(self, batch, id, body):
        kind = "claude" if batch["path"] == "/messages/batches" else "gpt" if "input" in body else "chat"
        waiting = self.problems.get(text_of(body)[1])
        problem = waiting.pop(0) if waiting else None
        if kind == "claude":
            if problem == "expired":
                return {"custom_id": id, "result": {"type": "expired"}}
            if problem:
                error = {"type": "error", "error": {"type": "invalid_request_error", "message": problem}}
                return {"custom_id": id, "result": {"type": "errored", "error": error}}
        elif problem == "expired":
            error = {"code": "batch_expired", "message": "too late"}
            return {"custom_id": id, "response": None, "error": error}
        elif problem:
            response = {"status_code": 400, "body": {"error": {"message": problem}}}
            return {"custom_id": id, "response": response, "error": {"message": problem}}
        said = self.answer(body)
        call = said if isinstance(said, dict) else None
        if kind == "claude":
            use = {"type": "tool_use", "id": f"t{id[-9:]}", "name": call["name"], "input": call["args"]} if call else {}
            message = {"content": [use or {"type": "text", "text": said}],
                       "stop_reason": "tool_use" if call else "end_turn",
                       "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000}}  # fmt: skip
            return {"custom_id": id, "result": {"type": "succeeded", "message": message}}
        arguments = json.dumps(call["args"]) if call else ""
        if kind == "gpt":
            item = {"type": "function_call", "call_id": f"c{id[-9:]}", "name": call["name"], "arguments": arguments} \
                if call else {"type": "message", "content": [{"type": "output_text", "text": said}]}  # fmt: skip
            body = {"status": "completed", "output": [{"type": "reasoning", "id": "r"}, item],
                    "usage": {"input_tokens": 100_000, "output_tokens": 100_000}}  # fmt: skip
        else:
            function = {"name": call["name"], "arguments": arguments} if call else {}
            message = {"content": None if call else said}
            if call:
                message["tool_calls"] = [{"id": f"c{id[-9:]}", "type": "function", "function": function}]
            body = {"choices": [{"message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}}  # fmt: skip
        return {"custom_id": id, "response": {"status_code": 200, "body": body}, "error": None}


def model_at(provider, kind):
    """The real model of surefoot, which asks the imitation."""
    from surefoot.models import find

    model = find(f"mistral/{MODELS[kind]}" if kind == "mistral" else MODELS[kind])
    model.base_url = provider.base(kind)
    if kind == "mistral":
        from surefoot.models.places import MistralPlace

        model.batches = lambda: MistralPlace(model, "/v1/chat/completions")
    return model
