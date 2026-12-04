"""Immich server API: the few calls the door album needs. No Home Assistant imports.

The face library is read from the database (immich_db.py); this is only for
writing: uploads, the album and deleting expired uploads, so Immich's own jobs
(thumbnails, face detection, recognition) run as for any photo.
"""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any

import aiohttp

from .immich import ImmichAuthError, ImmichError

TIMEOUT = 30


class ImmichNotFound(ImmichError):
    """The album or asset is gone (or this key may not see it)."""


class ImmichAPI:
    def __init__(self, session: aiohttp.ClientSession, url: str, key: str) -> None:
        self._s = session
        self._url = url.rstrip("/")
        self._headers = {"x-api-key": key, "Accept": "application/json"}

    async def _req(
        self,
        method: str,
        path: str,
        *,
        body: Any = None,
        form: aiohttp.FormData | None = None,
        params: dict[str, str] | None = None,
    ) -> Any:
        try:
            async with self._s.request(
                method,
                f"{self._url}/api{path}",
                headers=self._headers,
                json=body,
                data=form,
                params=params,
                timeout=aiohttp.ClientTimeout(total=TIMEOUT),
            ) as r:
                if r.status in (401, 403):
                    raise ImmichAuthError(f"{method} {path}: HTTP {r.status} {await _message(r)}"[:300])
                if r.status in (400, 404) and path.startswith("/albums/"):
                    raise ImmichNotFound(f"{method} {path}: HTTP {r.status}")
                if r.status >= 400:
                    raise ImmichError(f"{method} {path}: HTTP {r.status} {await _message(r)}"[:300])
                text = await r.text()
                return json.loads(text) if text.strip() else None
        except (TimeoutError, aiohttp.ClientError) as e:
            raise ImmichError(f"{method} {path}: {type(e).__name__}") from e

    async def version(self) -> tuple[int, int, int]:
        d = await self._req("GET", "/server/version")
        return int(d["major"]), int(d["minor"]), int(d["patch"])

    async def user_id(self) -> str:
        """The Immich user this key belongs to."""
        return (await self._req("GET", "/users/me"))["id"]

    async def find_album(self, name: str) -> str | None:
        """The id of this user's own album with that name (the oldest if several).
        Immich 3.4 album lists carry no owner id, so ask for owned albums only."""
        albums = await self._req("GET", "/albums", params={"isOwned": "true"})
        albums = [a for a in albums if a.get("albumName") == name]
        albums.sort(key=lambda a: a.get("createdAt", ""))
        return albums[0]["id"] if albums else None

    async def create_album(self, name: str) -> str:
        return (await self._req("POST", "/albums", body={"albumName": name}))["id"]

    async def upload(self, jpeg: bytes, filename: str, taken: datetime, archive: bool, metadata: dict[str, Any]) -> str:
        """Upload one photo; returns its asset id (also when Immich already has
        the same file)."""
        at = taken.isoformat()
        form = aiohttp.FormData()
        form.add_field("assetData", jpeg, filename=filename, content_type="image/jpeg")
        form.add_field("filename", filename)
        form.add_field("fileCreatedAt", at)
        form.add_field("fileModifiedAt", at)
        form.add_field("visibility", "archive" if archive else "timeline")
        form.add_field("metadata", json.dumps([{"key": k, "value": v} for k, v in metadata.items()]))
        return (await self._req("POST", "/assets", form=form))["id"]

    async def add_to_album(self, album_id: str, asset_ids: list[str]) -> None:
        await self._req("PUT", f"/albums/{album_id}/assets", body={"ids": asset_ids})

    async def delete(self, asset_ids: list[str], force: bool = False) -> None:
        """To Immich's trash (or for good with force, or when the trash is off)."""
        await self._req("DELETE", "/assets", body={"ids": asset_ids, "force": force})


async def _message(r: aiohttp.ClientResponse) -> str:
    try:
        d = await r.json(content_type=None)
    except (ValueError, aiohttp.ClientError):
        return ""
    return str(d.get("message", "")) if isinstance(d, dict) else ""
