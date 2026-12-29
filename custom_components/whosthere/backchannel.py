"""Send audio to a camera's speaker over RTSP (the ONVIF backchannel).

A camera with two-way audio lists an extra audio track when DESCRIBE asks for
it (`Require: www.onvif.org/ver20/backchannel`). The direction is the camera's
view of us as a viewer: `sendonly` is audio we send. The session is an ordinary
one, on the camera's own stream address and login, with that single track set
up and RTP written into the RTSP connection.

Only G.711 (PCMU, PCMA) is spoken: every ONVIF camera with a speaker has it.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
from dataclasses import dataclass
import hashlib
import re
import secrets
import ssl
import struct
from urllib.parse import unquote, urlsplit

REQUIRE = "www.onvif.org/ver20/backchannel"
TIMEOUT_S = 10  # connecting, and each answer
FRAME_S = 0.04  # audio per packet
KEEPALIVE_S = 25  # sessions time out after 60 s by default
CODECS = {"PCMU": "mulaw", "PCMA": "alaw"}  # RTP name: ffmpeg's name
_STATIC = {0: ("PCMU", 8000), 8: ("PCMA", 8000)}  # payload types that need no rtpmap

# A dropped, silent (TimeoutError is an OSError) or garbled connection.
_BROKEN = (OSError, EOFError, ValueError, IndexError, asyncio.LimitOverrunError)


class TalkError(Exception):
    """The speaker could not play. `key` names the translated message."""

    def __init__(self, key: str, detail: str = "") -> None:
        super().__init__(detail or key)
        self.key = key
        self.detail = detail


@dataclass(frozen=True, slots=True)
class Track:
    """The camera's audio input."""

    control: str
    payload_type: int
    codec: str  # RTP name
    rate: int


def find_track(sdp: str) -> Track:
    """The first audio track that takes sound from us in a codec we speak."""
    offered: list[str] = []
    for media in re.split(r"^m=", sdp, flags=re.M)[1:]:
        lines = [line.strip() for line in media.splitlines()]
        if not lines[0].startswith("audio ") or "a=sendonly" not in lines:
            continue
        control = next((line[10:] for line in lines if line.startswith("a=control:")), "")
        maps = {}
        for line in lines:
            if m := re.match(r"a=rtpmap:(\d+) ([\w.-]+)/(\d+)", line):
                maps[int(m[1])] = (m[2].upper(), int(m[3]))
        for pt in (int(p) for p in lines[0].split()[3:] if p.isdigit()):
            codec, rate = maps.get(pt) or _STATIC.get(pt, ("?", 0))
            if codec in CODECS:
                return Track(control, pt, codec, rate)
            offered.append(codec)
    if offered:
        raise TalkError("speaker_codec", ", ".join(offered))
    raise TalkError("speaker_no_backchannel")


class Backchannel:
    """One talk session: `open`, `play`, `send`, then always `close`."""

    def __init__(self, source: str) -> None:
        u = urlsplit(source)
        if u.scheme not in ("rtsp", "rtsps") or not u.hostname:
            raise TalkError("speaker_no_rtsp")
        self._host, self._tls = u.hostname, u.scheme == "rtsps"
        self._port = u.port or (322 if self._tls else 554)
        self._user, self._password = unquote(u.username or ""), unquote(u.password or "")
        # the login goes in a header, never in the request line
        self._url = u._replace(netloc=u.netloc.rpartition("@")[2], fragment="").geturl()
        self._challenge: str | None = None
        self._nc = 0
        self._cseq = 0
        self._session = ""
        self._channel = 0  # of our audio in the RTSP connection
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self.track: Track | None = None

    async def open(self) -> Track:
        """Connect and set up the camera's audio input. Nothing plays yet."""
        try:
            async with asyncio.timeout(TIMEOUT_S):
                self._reader, self._writer = await asyncio.open_connection(
                    self._host, self._port, ssl=_unverified() if self._tls else None
                )
            headers, body = await self._request("DESCRIBE", self._url, Accept="application/sdp", Require=REQUIRE)
            self.track = find_track(body)
            base = headers.get("content-base") or headers.get("content-location") or self._url
            control = self.track.control
            if not control.lower().startswith(("rtsp://", "rtsps://")):
                control = f"{base.rstrip('/')}/{control}" if control else base
            headers, _ = await self._request(
                "SETUP", control, Transport="RTP/AVP/TCP;unicast;interleaved=0-1", Require=REQUIRE
            )
            self._session = headers.get("session", "").split(";")[0].strip()
            m = re.search(r"interleaved=(\d+)", headers.get("transport", ""))
            if m:
                self._channel = int(m[1])
        except _BROKEN as e:
            raise TalkError("speaker_failed", f"RTSP: {type(e).__name__}") from e
        return self.track

    async def play(self) -> None:
        """Start the session: the camera listens from here on."""
        try:
            await self._request("PLAY", self._url, Range="npt=0.000-", Require=REQUIRE)
        except _BROKEN as e:
            raise TalkError("speaker_failed", f"RTSP: {type(e).__name__}") from e

    async def send(self, audio: bytes) -> None:
        """Send G.711 `audio` at its own pace. Returns when the last of it is sent."""
        assert self.track and self._writer
        rate, loop = self.track.rate, asyncio.get_running_loop()
        size = int(rate * FRAME_S)  # one byte per sample
        ssrc, seq, stamp = secrets.randbits(32), secrets.randbits(16), secrets.randbits(32)
        try:
            # whatever the camera sends back is read and dropped, or it would stall
            drain = asyncio.create_task(self._drain())
            try:
                start = alive = loop.time()
                for n, pos in enumerate(range(0, len(audio), size)):
                    if drain.done():
                        raise ConnectionResetError
                    chunk = audio[pos : pos + size]
                    first = 0x80 if n == 0 else 0  # the marker bit opens a burst of speech
                    rtp = struct.pack(
                        "!BBHII",
                        0x80,
                        first | self.track.payload_type,
                        (seq + n) & 0xFFFF,
                        (stamp + pos) & 0xFFFFFFFF,
                        ssrc,
                    )
                    self._writer.write(struct.pack("!cBH", b"$", self._channel, len(rtp) + len(chunk)) + rtp + chunk)
                    if loop.time() - alive > KEEPALIVE_S:
                        alive = loop.time()
                        self._write("OPTIONS", self._url)
                    async with asyncio.timeout(TIMEOUT_S):
                        await self._writer.drain()
                    await asyncio.sleep(max(0, start + (pos + len(chunk)) / rate - loop.time()))
            finally:
                drain.cancel()
                await asyncio.gather(drain, return_exceptions=True)
        except _BROKEN as e:
            raise TalkError("speaker_failed", f"RTSP: {type(e).__name__}") from e

    async def close(self) -> None:
        """End the session: the camera drops what it has not played yet."""
        if self._writer is None:
            return
        writer, self._writer = self._writer, None
        with contextlib.suppress(OSError):
            if self._session:
                writer.write(self._format("TEARDOWN", self._url, {}))
            writer.close()
            async with asyncio.timeout(2):
                await writer.wait_closed()

    # ------------------------------------------------------------ RTSP

    async def _request(self, method: str, url: str, **headers: str) -> tuple[dict[str, str], str]:
        for _ in range(2):  # the first answer may be a login challenge, or a new one
            async with asyncio.timeout(TIMEOUT_S):
                self._write(method, url, **headers)
                await self._writer.drain()
                status, answer, body = await self._response()
            if status != 401:
                break
            if not self._user or not answer.get("www-authenticate"):
                break
            self._challenge, self._nc = answer["www-authenticate"], 0
        if status == 401:
            raise TalkError("speaker_failed", "RTSP: the camera refused the login")
        if status == 551:  # Option not supported: it does not know the backchannel
            raise TalkError("speaker_no_backchannel")
        if status != 200:
            raise TalkError("speaker_failed", f"RTSP: {method} answered {status}")
        return answer, body

    def _write(self, method: str, url: str, **headers: str) -> None:
        self._writer.write(self._format(method, url, headers))

    def _format(self, method: str, url: str, headers: dict[str, str]) -> bytes:
        self._cseq += 1
        head = {"CSeq": str(self._cseq), "User-Agent": "whosthere", **headers}
        if self._session:
            head["Session"] = self._session
        if self._challenge:
            head["Authorization"] = self._authorization(method, url)
        return (f"{method} {url} RTSP/1.0\r\n" + "".join(f"{k}: {v}\r\n" for k, v in head.items()) + "\r\n").encode()

    def _authorization(self, method: str, url: str) -> str:
        scheme, _, rest = self._challenge.partition(" ")
        if scheme.lower() != "digest":
            return "Basic " + base64.b64encode(f"{self._user}:{self._password}".encode()).decode()
        p = {k.lower(): a or b for k, a, b in re.findall(r'(\w+)=(?:"([^"]*)"|([^\s,]+))', rest)}
        name = "sha256" if p.get("algorithm", "").upper() == "SHA-256" else "md5"

        def h(text: str) -> str:
            return hashlib.new(name, text.encode(), usedforsecurity=False).hexdigest()

        realm, nonce = p.get("realm", ""), p.get("nonce", "")
        ha1, ha2 = h(f"{self._user}:{realm}:{self._password}"), h(f"{method}:{url}")
        out = f'Digest username="{self._user}", realm="{realm}", nonce="{nonce}", uri="{url}"'
        if "auth" in re.split(r"[,\s]+", p.get("qop", "")):
            self._nc += 1
            nc, cnonce = f"{self._nc:08x}", secrets.token_hex(8)
            out += f', qop=auth, nc={nc}, cnonce="{cnonce}"'
            digest = h(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")
        else:
            digest = h(f"{ha1}:{nonce}:{ha2}")
        out += f', response="{digest}"'
        for k in ("algorithm", "opaque"):
            if k in p:
                out += f', {k}="{p[k]}"' if k == "opaque" else f", {k}={p[k]}"
        return out

    async def _response(self) -> tuple[int, dict[str, str], str]:
        """The next answer, past any media the camera sends in between."""
        while (first := await self._reader.readexactly(1)) == b"$":
            _, size = struct.unpack("!BH", await self._reader.readexactly(3))
            await self._reader.readexactly(size)
        lines = (first + await self._reader.readuntil(b"\r\n\r\n")).decode(errors="replace").strip().split("\r\n")
        headers: dict[str, str] = {}
        for line in lines[1:]:
            k, _, v = line.partition(":")
            k, v = k.strip().lower(), v.strip()
            # a camera may offer Basic and Digest: keep Digest
            if k != "www-authenticate" or v.lower().startswith("digest") or k not in headers:
                headers[k] = v
        body = await self._reader.readexactly(int(headers.get("content-length") or 0))
        return int(lines[0].split()[1]), headers, body.decode(errors="replace")

    async def _drain(self) -> None:
        while await self._reader.read(65536):
            pass


def _unverified() -> ssl.SSLContext:
    """Cameras have self-signed certificates."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx
