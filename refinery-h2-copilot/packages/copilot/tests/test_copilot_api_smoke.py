from fastapi.testclient import TestClient

from refinery_copilot.api.main import app


client = TestClient(app)


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["ok"] is True
