"""Tests for the root and health endpoints."""

from __future__ import annotations


def test_root_returns_service_info(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "CosmeticVision AI"
    assert body["docs"] == "/docs"
    assert body["health"] == "/api/health"


def test_health_ok_in_mock_mode(client, test_storage):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "ok"
    assert body["app"] == "CosmeticVision AI"
    assert body["environment"] == "development"

    # Database reachable
    assert body["database"] == {"status": "ok", "engine": "sqlite", "detail": None}

    # YOLO availability reported without loading the model
    assert body["yolo"]["installed"] is True
    assert body["yolo"]["model"] == "yolov8n.pt"
    assert isinstance(body["yolo"]["weights_present"], bool)
    assert body["yolo"]["available"] is (body["yolo"]["installed"] and body["yolo"]["weights_present"])

    # Gemini configuration reported without the secret
    gemini = body["gemini"]
    assert gemini["mock_mode"] is True
    assert gemini["api_key_configured"] is False  # tests force an empty key
    assert gemini["model"] == "gemini-decision-1"
    assert gemini["api_version"] == "v1beta"
    assert gemini["sdk_installed"] is True
    assert gemini["sdk_version"] is not None
    assert gemini["mode"] == "mock"


def test_health_never_leaks_secrets_or_server_paths(client, test_storage):
    response = client.get("/api/health")
    raw = response.text
    assert str(test_storage) not in raw
    assert "cosmeticvision.db" not in raw
    assert "AQ." not in raw  # no API key material of any form
    assert "api_key" not in {key for key in response.json()["gemini"]}


def test_unknown_route_returns_consistent_error_envelope(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert isinstance(body["error"]["message"], str)
    assert body["error"]["message"]
