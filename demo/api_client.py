import httpx

MESSAGES = {
    400: "Başvuru bilgileri hatalı, formu kontrol et.",
    401: "Giriş yapılamadı veya oturum süresi doldu.",
    503: "Skorlama servisi şu an kapalı, başvuru beklemede.",
}


class DemoError(Exception):
    """Ekranda doğrudan gösterilebilecek, anlaşılır bir hata mesajı taşır."""


class ApiClient:
    def __init__(self, base_url: str, http: httpx.Client | None = None):
        self._http = http or httpx.Client(base_url=base_url, timeout=30.0)
        self._token: str | None = None

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        try:
            response = self._http.post(path, json=body, headers=headers)
        except httpx.HTTPError as error:
            raise DemoError("API'ye ulaşılamıyor, Django çalışıyor mu?") from error
        if response.is_error:
            code = response.status_code
            raise DemoError(MESSAGES.get(code, f"Beklenmeyen hata (HTTP {code})."))
        return response.json()

    def login(self, username: str, password: str) -> None:
        self._token = None
        body = {"username": username, "password": password}
        self._token = self._post("/api/v1/token/", body)["access"]

    def submit(self, sk_id_curr: int, application: dict, model: str) -> dict:
        return self._post(
            "/api/v1/applications",
            {"sk_id_curr": sk_id_curr, "model": model, "application": application},
        )