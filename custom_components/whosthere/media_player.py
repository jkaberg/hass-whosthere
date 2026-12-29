"""The camera's speaker as a media player, for messages such as a greeting.

Opt-in per camera (the "speaker" option, offered only for a camera with
two-way audio). Plays media sources, local media and text-to-speech through
the camera's two-way audio (talk.py). One clip at a time: a new one cuts off
the one playing, as an announcement should.
"""

from __future__ import annotations

from homeassistant.components import media_source
from homeassistant.components.media_player import (
    BrowseMedia,
    MediaPlayerDeviceClass,
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
    MediaType,
    async_process_play_media_url,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import WhosThereConfigEntry
from .backchannel import TalkError
from .const import DOMAIN
from .engine import Engine
from .entity import WhosThereEntity
from .talk import Talkback, is_web_url

KEY = "speaker"


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    reg = er.async_get(hass)
    for engine in entry.runtime_data.engines.values():
        if engine.speaker:
            add([Speaker(engine)], config_subentry_id=engine.id)
        elif old := reg.async_get_entity_id("media_player", DOMAIN, f"{engine.id}_{KEY}"):
            reg.async_remove(old)  # the option was turned off


class Speaker(WhosThereEntity, MediaPlayerEntity):
    _attr_device_class = MediaPlayerDeviceClass.SPEAKER
    _attr_media_content_type = MediaType.MUSIC
    _attr_supported_features = (
        MediaPlayerEntityFeature.PLAY_MEDIA
        | MediaPlayerEntityFeature.BROWSE_MEDIA
        | MediaPlayerEntityFeature.STOP
        | MediaPlayerEntityFeature.MEDIA_ANNOUNCE
    )
    _attr_state = MediaPlayerState.IDLE

    def __init__(self, engine: Engine) -> None:
        super().__init__(engine, KEY)
        self.talk = Talkback(engine.hass, engine.camera, self._idle)

    async def async_will_remove_from_hass(self) -> None:
        await self.talk.stop()

    async def async_browse_media(
        self, media_content_type: MediaType | str | None = None, media_content_id: str | None = None
    ) -> BrowseMedia:
        return await media_source.async_browse_media(
            self.hass,
            media_content_id,
            content_filter=lambda item: item.media_content_type.startswith("audio/"),
        )

    async def async_play_media(self, media_type: MediaType | str, media_id: str, **kwargs) -> None:
        if media_source.is_media_source_id(media_id):
            item = await media_source.async_resolve_media(self.hass, media_id, self.entity_id)
            media_id = item.url
        # ffmpeg fetches it, so a Home Assistant path becomes a signed full URL
        url = async_process_play_media_url(self.hass, media_id)
        if not is_web_url(url):  # any other scheme comes back unchanged
            raise _error(TalkError("speaker_bad_url"))
        try:
            started = await self.talk.play(url)
        except TalkError as e:
            raise _error(e) from e
        if started:
            self._attr_media_content_id = media_id
            self._set_state(MediaPlayerState.PLAYING)

    async def async_media_stop(self) -> None:
        await self.talk.stop()

    def _idle(self) -> None:
        self._set_state(MediaPlayerState.IDLE)

    def _set_state(self, state: MediaPlayerState) -> None:
        self._attr_state = state
        if state is MediaPlayerState.IDLE:
            self._attr_media_content_id = None
        if self.hass is not None and self.entity_id:
            self.async_write_ha_state()


def _error(e: TalkError) -> HomeAssistantError:
    return HomeAssistantError(
        translation_domain=DOMAIN, translation_key=e.key, translation_placeholders={"error": e.detail}
    )
