from fastapi.testclient import TestClient

from refinery_sim.api import app


client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_tags_endpoint() -> None:
    res = client.get("/tags")
    assert res.status_code == 200
    body = res.json()
    assert "tags" in body
    names = [t["name"] for t in body["tags"]]
    assert "H2_Header_Pressure" in names
    assert "H2_Compressor_Load" in names
