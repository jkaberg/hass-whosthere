"""Immich API client: request shapes and error mapping, against a mocked server."""

from datetime import datetime

from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
import pytest

from custom_components.whosthere.immich import ImmichAuthError, ImmichError
from custom_components.whosthere.immich_api import ImmichAPI, ImmichNotFound

URL = "http://immich:2283"


def api(hass: HomeAssistant) -> ImmichAPI:
    return ImmichAPI(async_get_clientsession(hass), URL + "/", "k")


async def test_version_user_and_album_lookup(hass: HomeAssistant, aioclient_mock) -> None:
    aioclient_mock.get(f"{URL}/api/server/version", json={"major": 3, "minor": 4, "patch": 2})
    # Immich 3.4: album lists carry no owner id; isOwned filters on the server
    aioclient_mock.get(
        f"{URL}/api/albums",
        params={"isOwned": "true"},
        json=[
            {"id": "new", "albumName": "Front door", "createdAt": "2026-12-02"},
            {"id": "old", "albumName": "Front door", "createdAt": "2026-12-01"},
            {"id": "x", "albumName": "Garden party", "createdAt": "2026-12-01"},
        ],
    )
    a = api(hass)
    assert await a.version() == (3, 4, 2)
    assert await a.find_album("Front door") == "old"  # the oldest of that name
    assert await a.find_album("Garden") is None
    assert all(h["x-api-key"] == "k" for _m, _u, _d, h in aioclient_mock.mock_calls)


async def test_upload_add_and_delete(hass: HomeAssistant, aioclient_mock) -> None:
    aioclient_mock.post(f"{URL}/api/assets", json={"id": "a1", "status": "created"})
    aioclient_mock.put(f"{URL}/api/albums/al/assets", json=[{"id": "a1", "success": True}])
    aioclient_mock.delete(f"{URL}/api/assets", status=204)
    a = api(hass)
    assert await a.upload(b"jpg", "f.jpg", datetime(2026, 12, 4, 18), True, {"whosthere": {"kind": "unknown"}}) == "a1"
    await a.add_to_album("al", ["a1"])
    await a.delete(["a1"])
    assert aioclient_mock.mock_calls[1][2] == {"ids": ["a1"]}
    assert aioclient_mock.mock_calls[2][2] == {"ids": ["a1"], "force": False}


@pytest.mark.parametrize(
    ("status", "path", "error"),
    [
        (403, "/albums/al/assets", ImmichAuthError),
        (401, "/assets", ImmichAuthError),
        (400, "/albums/al/assets", ImmichNotFound),
        (500, "/assets", ImmichError),
    ],
)
async def test_errors(hass: HomeAssistant, aioclient_mock, status, path, error) -> None:
    aioclient_mock.put(f"{URL}/api{path}", status=status, json={"message": "no"})
    aioclient_mock.post(f"{URL}/api{path}", status=status, json={"message": "no"})
    a = api(hass)
    with pytest.raises(error):
        if path.startswith("/albums"):
            await a.add_to_album("al", ["a1"])
        else:
            await a.upload(b"j", "f.jpg", datetime(2026, 12, 4), True, {})
