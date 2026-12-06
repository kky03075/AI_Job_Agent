"""OpenAIClient를 로컬 가짜 서버(OpenAI 호환)에 연결해 실제 HTTP 경로를 검증 (API 키·비용 불필요)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_client import LLMError, OpenAIClient, call_structured
from schemas import InterviewSet


def _server(handler_fn):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code, payload = handler_fn(body)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload, ensure_ascii=False).encode())

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def _ok(content):
    return 200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": content}}]}


def test_unsupported_temperature_is_dropped_and_retried():
    seen = []

    def handler(body):
        seen.append(body)
        if "temperature" in body:
            return 400, {"error": {"message": "Unsupported parameter: 'temperature'", "type": "invalid_request_error"}}
        return _ok(json.dumps({"questions": [{"question": "Q", "qtype": "문제 해결"}]}, ensure_ascii=False))
    srv, url = _server(handler)
    try:
        c = OpenAIClient(api_key="sk-test", model="m", base_url=url)
        r = call_structured(c, "sys", "user", InterviewSet, task="interview")
        assert r.questions[0].qtype == "문제 해결"
        assert seen[0]["response_format"] == {"type": "json_object"}
        assert "temperature" not in seen[-1]
    finally:
        srv.shutdown()


def test_auth_error_message_hides_key():
    srv, url = _server(lambda b: (401, {"error": {"message": "Incorrect API key sk-secret-123", "type": "auth"}}))
    try:
        c = OpenAIClient(api_key="sk-secret-123", model="m", base_url=url)
        with pytest.raises(LLMError) as ei:
            c.complete("s", "u")
        assert "sk-secret" not in str(ei.value) and "인증" in str(ei.value)
    finally:
        srv.shutdown()
