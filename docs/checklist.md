# Checklist for good recognition

Things to check, roughly in order of effect. Each item says why and what was measured. Unless noted otherwise, the numbers come from a Reolink D340P doorbell (2560x1920, 20 fps, 180° fisheye) replayed through the integration against an Immich library of about 1,000 faces and 28 people. They were measured in December 2026.

Items marked *(not measured)* are common practice or reasoning that has not been tested on this setup yet.

## The camera

- [ ] **Use the main (high-resolution) stream.** For Reolink that is the "Clear" camera entity, not "Fluent". The integration scales frames to 1920 px wide, so a 2-5 MP main stream is plenty.
- [ ] **Keep the shutter short.** Motion blur, not resolution, ruins most door faces. Of 66 faces that stayed unnamed, the frame with the most confident, largest face was at the median only 55 % as sharp as the sharpest frame of the same visit. At walking pace a face needs about 1/140 s or faster to stay recognisable. On Reolink: Display → Advanced → Exposure → **Anti-Smearing**, and lower the shutter range. Expect a darker, grainier picture at night. *(Shutter setting not measured yet.)*
- [ ] **Raise the main stream bitrate** to the highest the camera offers, at a constant bitrate. Compression smooths away eyes and eyebrows on moving faces. *(not measured)*
- [ ] **Set the I-frame (keyframe) interval to 1x the frame rate.** After a reconnect, the stream can only start at a keyframe. Keyframes themselves were not sharper than other frames (22 measured).
- [ ] **Keep the full frame rate** (20 fps on the D340P). More frames give more chances of a sharp one.
- [ ] **Try HDR off, or auto.** HDR merges exposures and can ghost moving faces. It helps against a bright background, so compare both. *(not measured)*
- [ ] **Lower the IR brightness if faces are washed out up close.** People stand close to a doorbell. *(not measured)*
- [ ] **Leave in-camera sharpening at its default.** It adds halos and noise, not detail. *(not measured)*

## Where faces appear

- [ ] **Faces near the middle of the picture work best on a fisheye.** The lens stretches faces towards the edges, and published work shows clear accuracy losses on fisheye faces. If you can choose the mounting height and angle, aim for people looking at the camera near the centre of the image while they wait.
- [ ] **Faces need about 48 px.** Smaller faces and detection scores under 0.7 are ignored (`min_face_px`, `min_face_score`).

## Home Assistant

- [ ] **Stream mode "Instant" (always)** if the camera allows a permanent connection: the first frame arrives in 55-118 ms instead of about 2 s for a new connection.
- [ ] **Use the camera's motion sensor as a warm-up sensor** and its person/visitor sensors as triggers. Motion starts looking for faces early, often before the camera reports a person.

## Immich

- [ ] **Name everyone who comes to the door, with recent photos.** The library uses each person's 40 newest faces. Children change fastest.
- [ ] **Fix wrong tags.** A wrongly tagged face is dropped as an outlier and logged ("faces dropped as outliers"), but it is better fixed at the source.
- [ ] **Keep Immich's facial recognition on, with its default model,** unless you have a reason to change it. The integration follows Immich's model, and after a change Immich has to re-process the whole library first.

## The door album (optional)

- [ ] **Upload the whole frame, not a crop.** Immich's detector found the face in 66 of 66 whole door frames, but in only 29 of 66 tight crops: on a crop it scores door faces under its 0.7 cutoff.
- [ ] **Don't draw faces by hand in Immich.** A face Immich did not detect has no embedding, so naming it does nothing for recognition. In one test, 12 of 14 named door faces were hand-drawn and unusable.
- [ ] **Name door faces from many different visits.** Door faces from the same visits you test on overstate the gain. Door faces are not validated on new visits yet ([door-album.md](door-album.md)).
- [ ] **Compare camera settings with the upload metadata.** Each upload records `sharpness`, `off_centre` and `face_px`. Change one camera setting at a time and compare the uploads before and after.

## What not to do

- **Don't rely on the camera's snapshot function for recognition.** Snapshots are full resolution but take 0.4-0.7 s on the D340P and are not in sync with the best moment. Some users report snapshots failing after long use.
- **Don't unlock anything on a face alone.** There is no liveness check: a photo held up to the camera is not detected as fake.
