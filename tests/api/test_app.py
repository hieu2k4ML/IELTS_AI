import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import app, get_scorer
from writing.inference.task2_scorer import Task2Scorer

PROMPT = "Some people think history is the most important school subject. Discuss."
WORDS = [a + b + c for a in "bcdfghjk" for b in "aeiou" for c in "lmnprstv"][:300]
URL = "/v1/writing/task2/score"


class _Constant:
    def predict(self, X):
        return np.tile([6.1, 6.6, 7.0, 7.4], (len(X), 1))


@pytest.fixture
def client():
    app.dependency_overrides[get_scorer] = lambda: Task2Scorer(_Constant(), "stub", None)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_scores_an_essay(client):
    body = client.post(URL, json={"prompt": PROMPT, "essay": " ".join(WORDS)}).json()
    assert body["criteria"] == {"tr": 6.0, "cc": 6.5, "lr": 7.0, "gr": 7.5}
    assert body["overall"] == 7.0  # 6.75 rounds up
    assert body["word_count"] == 300 and body["applied_rules"] == []
    assert "not IELTS examiners" in body["notice"]


def test_short_essay_is_capped(client):
    body = client.post(URL, json={"prompt": PROMPT, "essay": " ".join(WORDS[:60])}).json()
    assert body["criteria"]["tr"] == body["criteria"]["cc"] == 4.0
    assert len(body["applied_rules"]) == 2


@pytest.mark.parametrize("payload", [
    {"prompt": PROMPT, "essay": "too short"},
    {"prompt": "?", "essay": " ".join(WORDS)},
    {"essay": " ".join(WORDS)},
])
def test_invalid_input_is_rejected(client, payload):
    assert client.post(URL, json=payload).status_code == 422


def test_untrained_model_gives_503(monkeypatch):
    def missing():
        raise FileNotFoundError("shipped.json not found")

    monkeypatch.setattr("api.app._load_scorer", missing)
    assert TestClient(app).get("/health").status_code == 503


def test_demo_page(client):
    assert "Writing Task 2" in client.get("/").text
