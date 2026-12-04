"""When to look: entity state changes turned into trigger edges.

Any Home Assistant entity can be a trigger, so no camera vendor needs code
here. A binary sensor (Reolink person, UniFi Protect person detected) gives an
active edge on `on` and an inactive edge on `off`. An event entity (UniFi
Protect doorbell ring) is a pulse: an active edge each time it fires, never an
inactive one.
"""

from __future__ import annotations

from collections.abc import Callable

from homeassistant.const import STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.event import async_track_state_change_event

ROLE_VISIT = "visit"  # start (or extend) recognition
ROLE_WARMUP = "warmup"  # prepare the stream and the face model

TRIGGER_DOMAINS = ["binary_sensor", "event"]


def is_pulse(entity_id: str) -> bool:
    return entity_id.split(".", 1)[0] == "event"


class TriggerWatcher:
    """Calls on_trigger(entity_id, role, active) for every edge."""

    def __init__(
        self, hass: HomeAssistant, visit: list[str], warmup: list[str], on_trigger: Callable[[str, str, bool], None]
    ) -> None:
        self.hass = hass
        self._roles = dict.fromkeys(warmup, ROLE_WARMUP) | dict.fromkeys(visit, ROLE_VISIT)
        self._on_trigger = on_trigger
        self._unsub: Callable | None = None

    def start(self) -> None:
        if self._roles:
            self._unsub = async_track_state_change_event(self.hass, list(self._roles), self._on_state)

    def stop(self) -> None:
        if self._unsub:
            self._unsub()
            self._unsub = None

    def is_active(self, role: str) -> bool:
        """Is any non-pulse trigger of this role on right now?"""
        return any(
            r == role and not is_pulse(eid) and (s := self.hass.states.get(eid)) is not None and s.state == STATE_ON
            for eid, r in self._roles.items()
        )

    @callback
    def _on_state(self, event: Event[EventStateChangedData]) -> None:
        eid = event.data["entity_id"]
        new, old = event.data["new_state"], event.data["old_state"]
        if new is None:
            return
        role = self._roles[eid]
        if is_pulse(eid):
            # state is the time it last fired; skip restores and availability changes
            if (
                old is not None
                and old.state != STATE_UNAVAILABLE
                and new.state != old.state
                and new.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN)
            ):
                self._on_trigger(eid, role, True)
            return
        was_on = old is not None and old.state == STATE_ON
        if new.state == STATE_ON and not was_on:
            self._on_trigger(eid, role, True)
        elif was_on and new.state != STATE_ON:
            self._on_trigger(eid, role, False)
