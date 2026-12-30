"""Dish masks from SAM 3, prompted with boxes from any detector.

Input is the app's own detection format, a list of {"label", "box_2d"} dicts, so this module does
not care which model found the dishes. torch and transformers are optional (requirements-sam3.txt)
and are imported only when masks are first requested.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import logging
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from models import _get_secret
from utils import to_pixels

MODEL_ID = "facebook/sam3"
# Pinned so that a later upload to the model page cannot change results.
MODEL_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"

# SAM 3 often outlines only the solid pieces or only the gravy of these dishes, so their outlines are
# joined. A curry counts as one dish, gravy included.
GRAVY_LABELS = frozenset({"Egg Curry", "Fish Curry", "Chicken Curry", "Paneer or Chhana Curry"})

_LOGGER = logging.getLogger(__name__)
_LOAD_LOCK = threading.Lock()


class SegmentationError(RuntimeError):
    """Raised with a user-facing message when masks cannot be produced."""


def is_available() -> bool:
    """Return True when the optional SAM 3 packages are installed."""
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, Any]:
    """Load the SAM 3 processor and model once per server process.

    The weights are gated, so a Hugging Face token is needed. HF_TOKEN is read from
    .streamlit/secrets.toml (or the environment).
    """
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    token = _get_secret("HF_TOKEN") or None
    processor = Sam3TrackerProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=token)
    model = Sam3TrackerModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=token).eval()
    return processor, model


def _predict(image: Image.Image, boxes: list[tuple[int, int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return SAM 3's final masks (boxes, height, width) and candidates (boxes, 3, height, width)."""
    import torch

    try:
        with _LOAD_LOCK:
            processor, model = _load_model()
    except OSError as exc:  # missing token, access not approved, no network, disk full
        _LOGGER.warning("SAM 3 could not be loaded: %s", type(exc).__name__)
        raise SegmentationError(
            "Dish masks are unavailable: the SAM 3 model could not be downloaded. "
            "Check that HF_TOKEN is set and that its account has access to facebook/sam3."
        ) from exc

    inputs = processor(
        images=image,
        input_boxes=[[[float(v) for v in box] for box in boxes]],
        return_tensors="pt",
    )
    sizes = inputs.pop("original_sizes")

    def run(device: str) -> tuple[np.ndarray, np.ndarray]:
        model.to(device)
        on_device = {name: value.to(device) for name, value in inputs.items()}

        def decode(multimask: bool) -> np.ndarray:
            outputs = model(image_embeddings=embeddings, **on_device, multimask_output=multimask)
            return processor.post_process_masks(outputs.pred_masks.cpu(), sizes)[0].numpy().astype(bool)

        with torch.inference_mode():
            # Reading the image is nearly all of the work, so do it once for both passes.
            embeddings = model.get_image_embeddings(on_device.pop("pixel_values"))
            return decode(False)[:, 0], decode(True)

    if torch.cuda.is_available():
        try:
            return run("cuda")
        except torch.cuda.OutOfMemoryError:
            _LOGGER.warning("SAM 3 does not fit in the free GPU memory; using the processor instead")
        # Outside the except block, so that the failed attempt's tensors can be freed.
        model.to("cpu")
        torch.cuda.empty_cache()
    return run("cpu")


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill areas fully enclosed by the mask, such as a piece of egg inside its gravy."""
    # A one-pixel empty border joins all of the outside into one region.
    # copy(): Pillow does not reliably write to an image that borrows a numpy buffer.
    canvas = Image.fromarray(np.pad(mask, 1).astype(np.uint8)).copy()
    ImageDraw.floodfill(canvas, (0, 0), 2)
    return np.asarray(canvas)[1:-1, 1:-1] != 2


def _join_gravy(
    index: int,
    masks: np.ndarray,
    candidates: np.ndarray,
    box: tuple[int, int, int, int],
) -> np.ndarray:
    """Return the mask of one curry with its solid pieces and gravy joined.

    Only pixels inside the dish's own box and outside every other dish are added.
    """
    x1, y1, x2, y2 = box
    area = np.s_[y1:y2, x1:x2]
    free = ~np.delete(masks, index, axis=0).any(axis=0)[area]
    joined = (candidates[index].any(axis=0) | masks[index])[area] & free
    result = masks[index].copy()
    result[area] |= _fill_holes(joined) & free
    return result


def segment_dishes(image: Image.Image, detections: list[dict[str, Any]]) -> list[np.ndarray | None]:
    """Return one boolean (height, width) mask per detection, in the same order.

    A detection whose box is invalid gets None.
    """
    pixel_boxes = [to_pixels(item.get("box_2d"), *image.size) for item in detections]
    usable = [(item, box) for item, box in zip(detections, pixel_boxes) if box is not None]
    if not usable:
        return [None] * len(detections)

    try:
        masks, candidates = _predict(image, [box for _, box in usable])
        finished = iter(
            [
                _join_gravy(i, masks, candidates, box) if item.get("label") in GRAVY_LABELS else masks[i]
                for i, (item, box) in enumerate(usable)
            ]
        )
    except SegmentationError:
        raise
    except Exception as exc:
        _LOGGER.exception("SAM 3 failed")
        raise SegmentationError("Dish masks could not be created for this photo.") from exc
    return [None if box is None else next(finished) for box in pixel_boxes]
