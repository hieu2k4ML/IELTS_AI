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


class _FakeRelevance:
    """Returns orthogonal vectors when flagged off-topic or drifting in the second half."""

    def __init__(self, whole: float, second: float) -> None:
        self.whole, self.second = whole, second

    def embed(self, texts):
        assert len(texts) == 3
        p = np.array([1.0, 0.0], dtype=np.float32)
        w = np.array([self.whole, np.sqrt(max(0.0, 1 - self.whole**2))], dtype=np.float32)
        s = np.array([self.second, np.sqrt(max(0.0, 1 - self.second**2))], dtype=np.float32)
        return np.stack([p, w, s])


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


def test_off_topic_essay_is_capped():
    scorer = Task2Scorer(_Constant(), "stub", None, relevance=_FakeRelevance(0.72, 0.72))
    res = scorer.score(PROMPT, " ".join(WORDS))
    assert res.criteria == {"tr": 4.0, "cc": 4.0, "lr": 4.0, "gr": 4.0}
    assert res.overall == 4.0
    assert len(res.applied_rules) == 4
    assert all("off_topic_essay" in r for r in res.applied_rules)


def test_partial_topic_drift_caps_tr_only():
    scorer = Task2Scorer(_Constant(), "stub", None, relevance=_FakeRelevance(0.86, 0.72))
    res = scorer.score(PROMPT, " ".join(WORDS))
    assert res.criteria == {"tr": 5.5, "cc": 6.5, "lr": 7.0, "gr": 7.5}
    assert res.applied_rules == ["CAP:tr<=5.5:partial_task_response"]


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
