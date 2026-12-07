"""A tiny OpenAI-compatible chat server for offline tests (scripted, deterministic).

It imitates a tool-calling model well enough to drive LangChain's real code paths:
* forced function calls (``with_structured_output``) return a Verdict / SubClaims;
* in agent mode it searches with up to two tools, then calls ``Verdict`` citing E1.
Magic words in the claim change behaviour: LOOP (never stops searching), NOCITE (no citations).
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REQUESTS: list[dict] = []


def _claim(messages) -> str:
    for m in messages:
        if m.get("role") == "user":
            return str(m.get("content"))
    return ""


def _tool_call(name: str, args: dict, i: int = 0) -> dict:
    return {"id": f"call_{name}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def respond(body: dict) -> dict:
    msgs = body["messages"]
    tools = [t["function"]["name"] for t in body.get("tools", [])]
    choice = body.get("tool_choice")
    forced = choice.get("function", {}).get("name") if isinstance(choice, dict) else None
    text = _claim(msgs)
    n_tool_msgs = sum(1 for m in msgs if m.get("role") == "tool")
    calls = []
    if forced == "SubClaims":
        calls = [_tool_call("SubClaims", {"sub_claims": ["sub-claim one", "sub-claim two"]})]
    elif forced == "Verdict" or (tools == ["Verdict"]):
        ids = [] if "NOCITE" in text else (["E1"] if "[E1]" in json.dumps(msgs) else [])
        calls = [_tool_call("Verdict", {"label": "SUPPORTS", "confidence": 0.8, "evidence_ids": ids,
                                        "rationale": "scripted"})]
    elif tools:
        search = [t for t in tools if t != "Verdict"]
        if "LOOP" in text or n_tool_msgs < min(2, len(search)):
            name = search[n_tool_msgs % len(search)]
            calls = [_tool_call(name, {"query": f"query {n_tool_msgs}"}, n_tool_msgs)]
        else:
            ids = [] if "NOCITE" in text else ["E1"]
            calls = [_tool_call("Verdict", {"label": "REFUTES", "confidence": 0.9, "evidence_ids": ids,
                                            "rationale": "scripted agent"})]
    msg = {"role": "assistant", "content": "" if calls else '{"ok": true}'}
    if calls:
        msg["tool_calls"] = calls
    return {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "m"),
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": msg}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(body)
        out = json.dumps(respond(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def start(port: int = 0):
    srv = ThreadingHTTPServer(("127.0.0.1", port), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"
