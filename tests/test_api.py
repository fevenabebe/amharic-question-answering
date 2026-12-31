"""The model is replaced by a fake, so these run without a GPU or downloads."""
import pytest
from fastapi.testclient import TestClient

from src.api import app, get_generator
from src.evaluate import evaluate, exact_match, token_f1

client = TestClient(app)


@pytest.fixture(autouse=True)
def fake_model():
    app.dependency_overrides[get_generator] = lambda: lambda context, question: "አዲስ አበባ"
    yield
    app.dependency_overrides.clear()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_answer():
    body = {"context": "የኢትዮጵያ ዋና ከተማ አዲስ አበባ ናት።", "question": "የኢትዮጵያ ዋና ከተማ ማን ናት?"}
    response = client.post("/answer", json=body)
    assert response.status_code == 200
    assert response.json() == {"answer": "አዲስ አበባ"}


@pytest.mark.parametrize(
    "body",
    [{}, {"context": "ምንባብ"}, {"context": "  ", "question": "ጥያቄ"}, {"context": "ምንባብ", "question": ""}],
)
def test_invalid_input(body):
    assert client.post("/answer", json=body).status_code == 422


def test_ethiopic_punctuation_is_ignored():
    assert exact_match("አዲስ አበባ።", "አዲስ አበባ") == 1.0


def test_token_f1():
    assert token_f1("አዲስ", "አዲስ አበባ") == pytest.approx(2 / 3)
    assert token_f1("", "አዲስ") == 0.0


def test_evaluate_uses_best_reference():
    assert evaluate(["አበባ"], [["አዲስ", "አበባ"]]) == {"exact_match": 1.0, "f1": 1.0}


def test_evaluate_rejects_length_mismatch():
    with pytest.raises(ValueError):
        evaluate(["a"], [])
