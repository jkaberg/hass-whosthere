"""Read the face library straight from Immich's database (read-only).

Immich stores every face's embedding (face_search) from the same model its
machine-learning service runs, so the gallery is a query, not a re-embedding
of photos. This reads Immich's internal tables: all SQL is here, written for
the Immich 3.x schema (people keyed by personGroupId), and probed on connect.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ssl

import numpy as np

from .immich import DEFAULT_MODEL, ImmichAuthError, ImmichError
from .models import FaceRecord

CONNECT_TIMEOUT = 10
QUERY_TIMEOUT = 30


class ImmichSchemaError(ImmichError):
    """The database does not look like a supported Immich version."""


@dataclass(frozen=True, slots=True)
class ImmichUser:
    id: str
    name: str
    email: str
    people: int  # named, visible people


_USERS = """
select u.id::text, u.name, u.email,
       (select count(*) from person p where p."ownerId" = u.id and p.name <> '' and not p."isHidden") people
from "user" u where u."deletedAt" is null order by people desc, u.name
"""

_MODEL = """
select value -> 'machineLearning' -> 'facialRecognition' ->> 'modelName'
from system_metadata where key = 'system-config'
"""

# Changes whenever a face, person, person group or the face model changes;
# the audit tables catch deletions. A few ms on an 84k-face library.
_REVISION = """
select concat_ws('|',
  (select "updateId"::text from asset_face order by "updateId" desc limit 1),
  (select "updateId"::text from person order by "updateId" desc limit 1),
  (select "updateId"::text from person_group order by "updateId" desc limit 1),
  (select count(*) from asset_face_audit)::text,
  (select count(*) from person_audit)::text,
  (select value -> 'machineLearning' -> 'facialRecognition' ->> 'modelName'
     from system_metadata where key = 'system-config'))
"""

# Asset metadata key of photos the door album uploaded.
DOOR_KEY = "whosthere"

# The newest usable faces of each named, visible person of one user. Faces in
# the locked folder, hidden or deleted faces and tiny faces are left out.
# Door album photos (tagged DOOR_KEY) are ranked apart with their own quota:
# they are always the newest, and would otherwise push out every photo. Their
# size limit is lower: Immich measures faces on its 1440 px preview, where a
# whole 1920 px door frame is shrunk to 75 % (48 px faces become 36 px).
# Door faces alternate night and day (newest night, newest day, next night,
# ...) so a run of daytime visits can't push out every infrared face. Night is
# a colourless frame, read from Immich's thumbhash: both chroma averages at
# their midpoint (32 | 32 << 6 = 2080) and no chroma detail (both scales 0).
# Postgres gives | & << >> one precedence, left to right: hence the brackets.
# Measured on 85 door frames: the 7 infrared ones exactly, none of the grey
# winter daylight ones.
_FACES = """
with faces as (
  select p."personGroupId" pid, p.name, f.id fid, fs.embedding, m."assetId" is not null door,
         a."fileCreatedAt" at,
         m."assetId" is not null and length(a.thumbhash) >= 5
           and (((get_byte(a.thumbhash, 0) | (get_byte(a.thumbhash, 1) << 8) | (get_byte(a.thumbhash, 2) << 16)) >> 6)
               & 4095) = 2080
           and ((get_byte(a.thumbhash, 3) | (get_byte(a.thumbhash, 4) << 8)) & 32760) = 0 night
  from person p
  join asset_face f on f."personGroupId" = p."personGroupId"
  join face_search fs on fs."faceId" = f.id
  join asset a on a.id = f."assetId"
  left join asset_metadata m on m."assetId" = a.id and m.key = 'whosthere'
  where p."ownerId" = $1::uuid and p.name <> '' and not p."isHidden"
    and f."deletedAt" is null and f."isVisible" and f."assetDeletedAt" is null
    and f."assetVisibility" <> 'locked'
    and least(f."boundingBoxX2" - f."boundingBoxX1", f."boundingBoxY2" - f."boundingBoxY1")
        >= case when m."assetId" is null then $2::int else $5::int end
), lit as (
  select *, row_number() over (partition by pid, door, night order by at desc) rl from faces
), ranked as (
  select *, row_number() over (partition by pid, door order by rl, at desc) rn from lit
)
select pid::text, name, fid::text, embedding::real[], door from ranked
where rn <= case when door then $4::int else $3::int end
"""

# Door album photos of one entry older than $3 days where no face has a named
# person and that are not favourites: due for the trash.
_EXPIRED = """
select a.id::text from asset a
join asset_metadata m on m."assetId" = a.id and m.key = 'whosthere'
where a."ownerId" = $1::uuid and m.value ->> 'entry' = $2 and a."deletedAt" is null and not a."isFavorite"
  and a."createdAt" < now() - make_interval(days => $3::int)
  and not exists (
    select 1 from asset_face f join person p on p."personGroupId" = f."personGroupId" and p."ownerId" = a."ownerId"
    where f."assetId" = a.id and f."deletedAt" is null and p.name <> '')
limit 500
"""


def _prefer_context() -> ssl.SSLContext:
    """Encrypt, but don't verify the server (blocking: loads the CA store)."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class ImmichDB:
    """One Immich database, one Immich user's people. Connects per call:
    calls are minutes apart."""

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        owner_id: str | None = None,
        faces_per_person: int = 40,
        min_face_px: int = 40,
        door_faces_per_person: int = 10,
        door_min_face_px: int = 32,
    ) -> None:
        self._dsn = {"host": host, "port": int(port), "user": user, "password": password, "database": database}
        self._ssl: ssl.SSLContext | bool | None = None  # None: not known yet
        self.owner_id = owner_id
        self.faces_per_person = faces_per_person
        self.min_face_px = min_face_px
        self.door_faces_per_person = door_faces_per_person
        self.door_min_face_px = door_min_face_px

    async def _connect(self):
        """Like libpq's sslmode=prefer: TLS without verification when the server
        offers it, plain otherwise. asyncpg's own 'prefer' loads certificate
        files inside the event loop, so the context is built in a thread."""
        import asyncpg

        if self._ssl is None:
            ctx = await asyncio.to_thread(_prefer_context)
            try:
                conn = await asyncpg.connect(**self._dsn, ssl=ctx, timeout=CONNECT_TIMEOUT)
            except (ssl.SSLError, ConnectionError) as e:
                if not isinstance(e, ssl.SSLError) and "SSL" not in str(e):
                    raise
                self._ssl = False  # the server does not do TLS (Immich's default)
            else:
                self._ssl = ctx
                return conn
        return await asyncpg.connect(**self._dsn, ssl=self._ssl, timeout=CONNECT_TIMEOUT)

    async def _run(self, fn):
        import asyncpg

        try:
            conn = await self._connect()
        except (asyncpg.InvalidPasswordError, asyncpg.InvalidAuthorizationSpecificationError) as e:
            raise ImmichAuthError(f"database login: {type(e).__name__}") from e
        except (TimeoutError, OSError, asyncpg.PostgresError) as e:
            raise ImmichError(f"database connect: {type(e).__name__}") from e
        try:
            return await fn(conn)
        except (asyncpg.UndefinedTableError, asyncpg.UndefinedColumnError, asyncpg.UndefinedObjectError) as e:
            raise ImmichSchemaError(f"unsupported Immich database schema: {e}"[:300]) from e
        except asyncpg.InsufficientPrivilegeError as e:
            raise ImmichAuthError(f"database permission: {e}"[:300]) from e
        except (TimeoutError, OSError, asyncpg.PostgresError) as e:
            raise ImmichError(f"database query: {type(e).__name__}") from e
        finally:
            await conn.close()

    async def users(self) -> list[ImmichUser]:
        rows = await self._run(lambda c: c.fetch(_USERS, timeout=QUERY_TIMEOUT))
        return [ImmichUser(r[0], r[1], r[2], r[3]) for r in rows]

    async def probe(self) -> None:
        """Run every query once (cheaply), so a schema change shows up at setup."""

        async def go(c):
            await c.fetchval(_REVISION, timeout=QUERY_TIMEOUT)
            nobody = self.owner_id or "00000000-0000-0000-0000-000000000000"
            await c.fetch(_FACES, nobody, 10**6, 1, 1, 10**6, timeout=QUERY_TIMEOUT)
            await c.fetch(_EXPIRED, nobody, "", 0, timeout=QUERY_TIMEOUT)

        await self._run(go)

    async def model(self) -> str:
        """Immich's configured face model (its default when never changed)."""
        return (await self._run(lambda c: c.fetchval(_MODEL, timeout=QUERY_TIMEOUT))) or DEFAULT_MODEL

    async def revision(self) -> str:
        return await self._run(lambda c: c.fetchval(_REVISION, timeout=QUERY_TIMEOUT))

    async def faces(self) -> list[FaceRecord]:
        if not self.owner_id:
            raise ImmichError("no Immich user chosen")
        rows = await self._run(
            lambda c: c.fetch(
                _FACES,
                self.owner_id,
                self.min_face_px,
                self.faces_per_person,
                self.door_faces_per_person,
                self.door_min_face_px,
                timeout=QUERY_TIMEOUT,
            )
        )
        return [FaceRecord(r[0], r[1], r[2], np.asarray(r[3], np.float32), bool(r[4])) for r in rows]

    async def expired_door_photos(self, entry_id: str, days: int) -> list[str]:
        """Asset ids of this entry's door album photos due for the trash."""
        if not self.owner_id:
            raise ImmichError("no Immich user chosen")
        rows = await self._run(lambda c: c.fetch(_EXPIRED, self.owner_id, entry_id, int(days), timeout=QUERY_TIMEOUT))
        return [r[0] for r in rows]
