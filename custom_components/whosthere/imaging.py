"""Image helpers (blocking: run in an executor)."""

from __future__ import annotations

import io

from .models import Box


def _scaled(box: Box, src_w: int, src_h: int, width: int, height: int) -> Box:
    """A box in src_w x src_h coordinates, in those of a width x height image."""
    sx, sy = width / max(src_w, 1), height / max(src_h, 1)
    return box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy


def crop_face(
    image_bytes: bytes,
    box: Box,
    src_w: int,
    src_h: int,
    pad: float = 0.6,
    out_max: int = 512,
) -> bytes | None:
    """Crop a face with margin. Box is in src_w x src_h coordinates."""
    from PIL import Image

    im = Image.open(io.BytesIO(image_bytes))
    im.draft("RGB", (im.width, im.height))
    im = im.convert("RGB")
    x1, y1, x2, y2 = _scaled(box, src_w, src_h, im.width, im.height)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    c = im.crop(
        (
            max(0, int(x1 - w * pad)),
            max(0, int(y1 - h * pad)),
            min(im.width, int(x2 + w * pad)),
            min(im.height, int(y2 + h * pad)),
        )
    )
    c.thumbnail((out_max, out_max))
    buf = io.BytesIO()
    c.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def face_sharpness(image_bytes: bytes, box: Box, src_w: int, src_h: int) -> float:
    """How sharp a face is: variance of the Laplacian over the face, scaled to
    112 px so faces of different sizes compare. Motion blur and focus both lower it."""
    import numpy as np
    from PIL import Image

    im = Image.open(io.BytesIO(image_bytes))
    x1, y1, x2, y2 = _scaled(box, src_w, src_h, im.width, im.height)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    face = im.crop((int(max(0, x1)), int(max(0, y1)), int(min(im.width, x2)), int(min(im.height, y2))))
    g = np.asarray(face.convert("L").resize((112, 112)), np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())
