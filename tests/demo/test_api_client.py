import json

import httpx
import pytest

from demo.api_client import ApiClient, DemoError


def _client(handler) -> ApiClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api")
    return ApiClient("http://api", http=http)


def test_login_token_is_sent_with_application():
    seen = {}

    def handler(request):
        if request.url.path == "/api/v1/token/":
            return httpx.Response(200, json={"access": "bilet", "refresh": "x"})
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": 1, "status": "scored"})

    client = _client(handler)
    client.login("demo", "sifre")
    result = client.submit(100001, {"AMT_CREDIT": 1.0}, "B")
    assert result["status"] == "scored"
    assert seen["auth"] == "Bearer bilet"
    assert seen["body"] == {
        "sk_id_curr": 100001,
        "model": "B",
        "application": {"AMT_CREDIT": 1.0},
    }


@pytest.mark.parametrize(
    "status, message",
    [(401, "Giriş"), (400, "hatalı"), (503, "beklemede"), (500, "500")],
)
def test_error_codes_become_readable_messages(status, message):
    client = _client(lambda request: httpx.Response(status, json={}))
    with pytest.raises(DemoError, match=message):
        client.submit(100001, {}, "A")


def test_unreachable_api_gives_readable_message():
    def handler(request):
        raise httpx.ConnectError("kapalı")

    with pytest.raises(DemoError, match="ulaşılamıyor"):
        _client(handler).login("demo", "sifre")

def test_empty_credentials_do_not_blame_the_form():
    client = _client(lambda request: httpx.Response(400, json={}))
    with pytest.raises(DemoError, match="Kullanıcı adı"):
        client.login("", "")
