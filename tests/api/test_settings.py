from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.routes.settings import get_settings_service
from rag.crag import CragConfig

LIMITS = "/api/v1/settings/rate-limit"
DAILY = {"system_requests_per_day": 50, "user_requests_per_day": 5}
MAXIMUMS = {
    "system_requests_per_day": 10_000_000,
    "user_requests_per_day": 100_000,
    "user_requests_per_minute": 100_000,
    "input_tokens_per_day": 2**53 - 1,
    "output_tokens_per_day": 2**53 - 1,
    "embedding_tokens_per_day": 2**53 - 1,
}


@pytest.fixture
def limits_client(monkeypatch):
    service = AsyncMock()
    monkeypatch.setitem(app.dependency_overrides, get_settings_service, lambda: service)
    return TestClient(app), service


@pytest.mark.parametrize("name", MAXIMUMS)
@pytest.mark.parametrize("value", [None, True, False, "3", 1.0, 1.5, 0, -1])
def test_invalid_limit(limits_client, name, value):
    client, service = limits_client
    response = client.put(LIMITS, json={**DAILY, name: value})
    assert response.status_code == 422
    service.update_rate_limit_settings.assert_not_awaited()


def test_limit_schema_and_bounds(limits_client):
    client, service = limits_client
    schemas = app.openapi()["components"]["schemas"]
    update = schemas["RateLimitSettingsUpdate"]
    assert set(update["required"]) == set(DAILY)
    assert set(schemas["RateLimitSettings"]["required"]) == set(MAXIMUMS)
    assert set(update["properties"]) == set(MAXIMUMS)
    assert set(schemas["RateLimitUsage"]["required"]) == {
        "date",
        "as_of",
        "resets_at",
        "requests",
        "input_tokens",
        "output_tokens",
        "embedding_tokens",
    }
    for key in DAILY:
        assert client.put(LIMITS, json={key: 1}).status_code == 422
    for name, maximum in MAXIMUMS.items():
        field = update["properties"][name]
        assert field["type"] == "integer"
        assert field["minimum"] == 1
        assert field["maximum"] == maximum
        assert client.put(LIMITS, json={**DAILY, name: maximum + 1}).status_code == 422
    service.update_rate_limit_settings.assert_not_awaited()
    service.update_rate_limit_settings.return_value = MAXIMUMS
    assert client.put(LIMITS, json=MAXIMUMS).json() == MAXIMUMS
    service.update_rate_limit_settings.assert_awaited_once_with(**MAXIMUMS)


def test_rate_limit_outage(limits_client):
    client, service = limits_client
    for method in (
        service.get_rate_limit_settings,
        service.update_rate_limit_settings,
        service.get_rate_limit_usage,
    ):
        method.side_effect = RuntimeError("internal detail")
    for response in (
        client.get(LIMITS),
        client.put(LIMITS, json=DAILY),
        client.get(f"{LIMITS}/usage"),
    ):
        assert response.status_code == 503
        assert response.json() == {"detail": "Database unavailable"}


class TestCragSettings:
    def setup_method(self):
        self.client = TestClient(app)

    def teardown_method(self):
        app.dependency_overrides.pop(get_settings_service, None)

    def test_get_crag_settings(self):
        cfg = CragConfig(
            enabled=False,
            relevance_threshold=0.7,
            min_chunks=3,
            allow_refine=False,
            use_faculty_table=True,
            max_graded_chunks=8,
        )
        with patch("api.routes.settings.load_crag_config", AsyncMock(return_value=cfg)):
            response = self.client.get("/api/v1/settings/crag")

        assert response.status_code == 200
        data = response.json()
        assert data["enabled"] is False
        assert data["relevance_threshold"] == 0.7
        assert data["min_chunks"] == 3
        assert data["max_graded_chunks"] == 8

    def test_update_crag_settings(self):
        service = AsyncMock()
        app.dependency_overrides[get_settings_service] = lambda: service
        updated = CragConfig(
            enabled=True,
            relevance_threshold=0.6,
            min_chunks=1,
            allow_refine=True,
            use_faculty_table=False,
            max_graded_chunks=10,
        )
        with patch(
            "api.routes.settings.load_crag_config", AsyncMock(return_value=updated)
        ):
            response = self.client.put(
                "/api/v1/settings/crag",
                json={
                    "enabled": True,
                    "relevance_threshold": 0.6,
                    "min_chunks": 1,
                    "allow_refine": True,
                    "use_faculty_table": False,
                    "max_graded_chunks": 10,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["use_faculty_table"] is False
        assert data["relevance_threshold"] == 0.6
        service.update_crag_settings.assert_awaited_once()

    def test_update_crag_settings_invalid_threshold(self):
        response = self.client.put(
            "/api/v1/settings/crag",
            json={
                "enabled": True,
                "relevance_threshold": 2,
                "min_chunks": 1,
                "allow_refine": True,
                "use_faculty_table": True,
                "max_graded_chunks": 10,
            },
        )

        assert response.status_code == 422


class TestFaqSettings:
    def setup_method(self):
        self.client = TestClient(app)

    def teardown_method(self):
        app.dependency_overrides.pop(get_settings_service, None)

    def test_get_faq_settings(self):
        with patch("api.routes.settings.load_faq_threshold", AsyncMock(return_value=0.8)):
            response = self.client.get("/api/v1/settings/faq")

        assert response.status_code == 200
        assert response.json() == {"similarity_threshold": 0.8}

    def test_update_faq_settings_rejects_low_threshold(self):
        """Порог ниже 0.5 превратил бы FAQ в ответ на любой вопрос."""
        response = self.client.put(
            "/api/v1/settings/faq",
            json={"similarity_threshold": 0.3},
        )
        assert response.status_code == 422

    def test_update_faq_settings(self):
        service = AsyncMock()
        app.dependency_overrides[get_settings_service] = lambda: service
        with (
            patch(
                "api.routes.settings.load_faq_threshold",
                AsyncMock(return_value=0.75),
            ),
            patch("api.routes.settings.get_faq_matcher") as get_matcher,
        ):
            response = self.client.put(
                "/api/v1/settings/faq",
                json={"similarity_threshold": 0.75},
            )

        assert response.status_code == 200
        assert response.json() == {"similarity_threshold": 0.75}
        service.update_faq_settings.assert_awaited_once_with(similarity_threshold=0.75)
        # Порог применяется к матчеру этого процесса сразу.
        assert get_matcher.return_value.threshold == 0.75

    def test_update_faq_settings_invalid_threshold(self):
        response = self.client.put(
            "/api/v1/settings/faq",
            json={"similarity_threshold": 2},
        )

        assert response.status_code == 422
