"""Photo checks that run on the app's own computer, before a photo is sent to any AI service.

They catch blurred photos and photos with a person in them, so that those never leave the computer.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).parent / "local_models"

# Sharpness is measured on the sharpest tenth of the photo, so that a plain table does not count as blur.
# The 48 normal test plates score 669 or more and the motion-blurred one scores 59.
MIN_SHARPNESS = 120
SHARPNESS_SIDE = 1024
TILE = 64

# Papad and bowls reach 0.75 as a "face", and whole faces score about 0.9.
MIN_FACE_SCORE = 0.85
# The model's published default. The 48 normal test plates reach 0.28 at most.
MIN_PERSON_SCORE = 0.35
PERSON_SIDE = 416
PERSON_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
PERSON_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)

# The detectors keep state between calls and are shared by all users of the app.
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _face_detector() -> cv2.FaceDetectorYN:
    return cv2.FaceDetectorYN.create(
        str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"), "", (320, 320), MIN_FACE_SCORE
    )


@lru_cache(maxsize=1)
def _person_detector() -> cv2.dnn.Net:
    return cv2.dnn.readNet(str(MODEL_DIR / "object_detection_nanodet_2022nov.onnx"))


def sharpness(image: Image.Image) -> float:
    """Return how much fine detail the sharpest parts of the photo hold. Blur lowers it."""
    gray = image.convert("L")
    scale = SHARPNESS_SIDE / max(gray.size)
    if scale < 1:
        gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))))
    detail = cv2.Laplacian(np.asarray(gray), cv2.CV_64F)
    height, width = detail.shape
    tiles = [
        detail[y : y + TILE, x : x + TILE].var()
        for y in range(0, max(1, height - TILE + 1), TILE)
        for x in range(0, max(1, width - TILE + 1), TILE)
    ]
    return float(np.percentile(tiles, 90))


def _has_face(bgr: np.ndarray) -> bool:
    detector = _face_detector()
    detector.setInputSize((bgr.shape[1], bgr.shape[0]))
    return detector.detect(bgr)[1] is not None


def _has_person(bgr: np.ndarray) -> bool:
    """Catch people whose face is cut off by the edge of the photo, which the face detector misses."""
    scale = PERSON_SIDE / max(bgr.shape[:2])
    small = cv2.resize(bgr, (max(1, round(bgr.shape[1] * scale)), max(1, round(bgr.shape[0] * scale))))
    canvas = np.zeros((PERSON_SIDE, PERSON_SIDE, 3), np.float32)
    canvas[: small.shape[0], : small.shape[1]] = small
    detector = _person_detector()
    detector.setInput(((canvas - PERSON_MEAN) / PERSON_STD).transpose(2, 0, 1)[None])
    outputs = detector.forward(detector.getUnconnectedOutLayersNames())
    # Outputs with 80 columns hold the class scores, and class 0 is "person".
    scores = [out.reshape(-1, 80)[:, 0].max() for out in outputs if out.shape[-1] == 80]
    return max(scores) >= MIN_PERSON_SCORE


def check_photo(image: Image.Image) -> str | None:
    """Return "person" or "blurry" when the photo must not be used or sent on, otherwise None."""
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    with _lock:
        if _has_face(bgr) or _has_person(bgr):
            return "person"
    return "blurry" if sharpness(image) < MIN_SHARPNESS else None
