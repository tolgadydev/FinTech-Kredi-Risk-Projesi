import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DEMO = Path(__file__).parents[2] / "demo"
PERSON = {
    "sk_id_curr": 100001,
    "application": {"AMT_CREDIT": 500000.0, "AMT_ANNUITY": None, "FLAG_OWN_CAR": "Y"},
}


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEMO))
    import api_client

    class FakeClient:
        sent = []
        error = None

        def __init__(self, base_url):
            pass

        def login(self, username, password):
            pass

        def submit(self, sk_id_curr, application, model):
            FakeClient.sent.append((sk_id_curr, application, model))
            if FakeClient.error:
                raise api_client.DemoError(FakeClient.error)
            return {
                "decision": {
                    "probability": 0.242,
                    "band": "manual_review",
                    "model_version": "test",
                    "data_scope": "real" if model == "A" else "synthetic_demo",
                    "behaviour_missing": False,
                    "reasons": [{"text": "Gecikme riski artırdı", "contribution": 0.3}],
                }
            }

    people = tmp_path / "applicants.json"
    people.write_text(json.dumps([PERSON]), encoding="utf-8")
    monkeypatch.setattr(api_client, "ApiClient", FakeClient)
    monkeypatch.setenv("DEMO_APPLICANTS", str(people))
    monkeypatch.setenv("DEMO_USERNAME", "demo")
    monkeypatch.setenv("DEMO_PASSWORD", "test")
    return AppTest.from_file(str(DEMO / "app.py"), default_timeout=30).run(), FakeClient


def test_screen_opens_without_sending_anything(app):
    screen, fake = app
    assert not screen.exception
    assert len(screen.title) == 1
    assert fake.sent == []


def test_result_is_shown_after_submit(app):
    screen, fake = app
    screen.button[0].click().run()
    assert not screen.exception
    assert screen.metric[0].value == "%24,2"
    assert fake.sent == [
        (100001, {"AMT_CREDIT": 500000.0, "FLAG_OWN_CAR": "Y", "FLAG_OWN_REALTY": "N"}, "A")
    ]


def test_synthetic_model_shows_warning(app):
    screen, _ = app
    screen.radio[0].set_value("B")
    screen.button[0].click().run()
    assert any("sentetik" in warning.value for warning in screen.warning)


def test_service_error_is_shown_as_message(app):
    screen, fake = app
    fake.error = "Skorlama servisi şu an kapalı"
    screen.button[0].click().run()
    assert not screen.exception
    assert "kapalı" in screen.error[0].value


def test_screen_opens_without_applicants_file(app, monkeypatch):
    screen, _ = app
    monkeypatch.setenv("DEMO_APPLICANTS", "olmayan.json")
    screen.run()
    assert not screen.exception
    assert len(screen.selectbox) == 1