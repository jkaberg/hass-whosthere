# Speaker

An optional media player that plays sound on the camera's own speaker, through its two-way audio. Use it for a greeting when a known face unlocks the door, a recorded message for the postman, or any text-to-speech.

It is off by default. Who's There offers it only for a camera that supports two-way audio.

## Requirements

- Home Assistant 2026.11 or newer.
- A [go2rtc](https://github.com/AlexxIT/go2rtc) server whose API Who's There can reach, with ffmpeg next to it (the official Docker image has it). go2rtc must be able to reach the camera and Home Assistant. See [Which go2rtc](#which-go2rtc).
- A camera whose integration reports two-way audio. Reolink does this when the integration's protocol is RTSP (**Settings** > **Devices & services** > **Reolink** > **Configure** > **Protocol**).
- The Labs preview for two-way audio is not needed. It only adds the talk button to the camera's dashboard view.

## Turn it on

1. Open the Who's There entry and select **Reconfigure** on the camera. A new camera gets the same option while you add it.
2. Turn on **Speaker for messages**, and submit.
3. Enter the URL of the go2rtc server, eg `http://192.168.1.10:1984`, and its username and password if it has them.
4. `media_player.<camera>_speaker` appears on the camera's device.

Turn the option off and the media player is removed again.

## Which go2rtc

Any go2rtc server works, for example one you already run for other cameras. Home Assistant's own go2rtc is private by default. To use that one, open its API in `configuration.yaml` and restart Home Assistant:

```yaml
go2rtc:
  debug_ui: true
  username: whosthere
  password: choose-a-password
```

Then enter `http://localhost:11984` with that username and password. This also opens go2rtc's web page on port 11984 to your network, behind the same login.

## Use it

It plays `tts.speak`, `media_player.play_media` with a file from **Media**, and http(s) URLs. Anything else, such as `file://`, is refused.

```yaml
action: tts.speak
target:
  entity_id: tts.piper
data:
  media_player_entity_id: media_player.front_door_speaker
  message: Hei Joel, velkommen inn.
  language: no_NO
```

`media_player.media_stop` cuts a message off. A new message stops the one playing.

## Greet whoever the door opens for

Speak from the automation that unlocks the door for a known face. That is the one moment where someone stands at the door and their name is known. Unlock and greet in parallel, so the greeting plays while the lock turns:

```yaml
triggers:
  - trigger: event.received
    target:
      entity_id: event.front_door_face_recognition
    options:
      event_type: [recognized]
conditions:
  - condition: state
    entity_id: lock.front_door
    state: locked
variables:
  person: "{{ trigger.to_state.attributes.name }}"
actions:
  - parallel:
      - action: lock.unlock
        target:
          entity_id: lock.front_door
      - action: tts.speak
        continue_on_error: true
        target:
          entity_id: tts.piper
        data:
          media_player_entity_id: media_player.front_door_speaker
          message: "Hei {{ person }}, velkommen inn."
          language: no_NO
          options:
            voice: no_NO-talesyntese-medium
mode: single
```

- `person` is the name from `event.<camera>_face_recognition`. It only holds a name Who's There was sure of. See [tuning.md](tuning.md) for how sure. Add a state condition on its `name` attribute to unlock for some people only.
- `continue_on_error` keeps the unlock going if the TTS service fails.
- The greeting does not wait for the lock. If the lock fails, the visitor is welcomed in through a locked door. To greet only once it has opened, put the greeting after the unlock, behind a `wait_for_trigger` on the lock turning `unlocked`.

A plain trigger on `lock.front_door` turning `unlocked` greets the wrong moments. A lock that unlocks when you arrive home (phone presence) opens before you reach the door. A Zigbee lock that drops off the network reports `unlocked` again when it comes back. Neither knows who is there.

Piper has two Norwegian voices, `no_NO-talesyntese-medium` and `no_NO-nvcc-medium`, and none in high quality. It does not matter much here: the doorbell plays 8 kHz audio, phone quality, whatever the voice. Start Piper with the voice you use (`--voice no_NO-talesyntese-medium`). Piper downloads a voice the first time it's asked for, and that first greeting then comes several seconds late.

## Good to know

- One sound at a time. Talking through the camera from the dashboard while a message plays is untested. Expect one of them to be cut off.
- Volume is the camera's own speaker volume. On Reolink it's the camera's `Speak volume` number entity.
- A message starts about a second after the call, plus the time text-to-speech takes to make it. The doorbell buffers about a second before it plays.
- Each message gets 2.5 seconds of silence at the end, so the doorbell plays its last words before the call ends. The media player stays `playing` for that time too.
- The speaker is small and plays little below 1 kHz. Speech comes out thin but clear.

## How it works

Home Assistant's two-way audio sends the browser's microphone to go2rtc, which forwards it on the camera's RTSP backchannel. The speaker does the same with a file:

1. Home Assistant's ffmpeg reads the media (a text-to-speech result, a file from **Media**, a URL), and adds 2.5 seconds of silence at the end.
2. Who's There keeps the result in memory for five minutes, at a URL with a random token.
3. go2rtc's ffmpeg reads that URL and sends it on the backchannel, in a codec the camera takes (a Reolink doorbell wants PCMU at 8 kHz).

The silence is there because a doorbell buffers what it receives for about a second, and throws that buffer away when the call ends. go2rtc ends the call one second after the last sound. Without the silence, a short greeting lost most of itself and came out as hiss.

Who's There gives the speaker its own go2rtc stream, so it does not touch the one Home Assistant uses for viewing the camera.

The stream is added to go2rtc's memory only, so the camera's login is not written to go2rtc's configuration file.
