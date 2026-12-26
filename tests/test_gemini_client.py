"""Talks to a small fake Gemini server, so an SDK update that changes the calls is caught without a key."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from google.genai import errors
from pydantic import BaseModel

from rag.config import Settings
from rag.gemini import EMBED_DIM, Gemini


class Fake(BaseHTTPRequestHandler):
    requests: list = []
    replies: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.requests.append((self.path, body))
        status, reply = Fake.replies.pop(0) if Fake.replies else (200, self.default(body))
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def default(self, body):
        if "embed" in self.path.lower():
            count = len(body.get("requests", [None]))
            return {"embeddings": [{"values": [3.0] + [0.0] * (EMBED_DIM - 1)}] * count}
        return {"candidates": [{"content": {"role": "model", "parts": [{"text": '{"city": "Moratuwa"}'}]}}]}

    def log_message(self, *args):
        pass


@pytest.fixture
def gemini(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Fake.requests, Fake.replies = [], []
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield Gemini(Settings.from_env())
    server.shutdown()


def test_embeddings_have_length_one_and_big_lists_are_split(gemini):
    vectors = gemini.embed_documents([f"t{i}" for i in range(150)])
    assert vectors.shape == (150, EMBED_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert len(Fake.requests) == 2


def test_text_and_json_answers(gemini):
    class Place(BaseModel):
        city: str

    assert "Moratuwa" in gemini.generate("where?", system="be short")
    path, body = Fake.requests[-1]
    assert path.endswith(":generateContent") and body["systemInstruction"]["parts"][0]["text"] == "be short"
    assert gemini.generate_json("where?", Place).city == "Moratuwa"


def test_errors_are_the_type_the_api_handles(gemini):
    Fake.replies = [(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})]
    with pytest.raises(errors.APIError) as caught:
        gemini.generate("x")
    assert caught.value.code == 400
