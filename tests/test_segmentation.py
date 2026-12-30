"""Offline tests for SAM 3 dish masks. No model is downloaded: SAM 3 itself is replaced by a stub."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import segmentation
import utils

IMAGE = Image.new("RGB", (200, 100), (255, 255, 255))
DETECTIONS = [
    {"label": "Steamed Rice", "box_2d": [0, 0, 1000, 500]},
    {"label": "Dal (Lentils)", "box_2d": [100, 100, 100, 500]},  # zero height, so unusable
    {"label": "Papad", "box_2d": [500, 500, 1000, 1000]},
]


def _predict_boxes(image: Image.Image, boxes: list[tuple[int, int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    masks = _fill_boxes(image, boxes)
    return masks, np.stack([masks] * 3, axis=1)


def _fill_boxes(image: Image.Image, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    masks = np.zeros((len(boxes), image.height, image.width), dtype=bool)
    for mask, (x1, y1, x2, y2) in zip(masks, boxes):
        mask[y1:y2, x1:x2] = True
    return masks


def test_masks_line_up_with_detections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmentation, "_predict", _predict_boxes)
    rice, dal, papad = segmentation.segment_dishes(IMAGE, DETECTIONS)
    assert rice.shape == (100, 200) and rice[:, :100].all() and not rice[:, 100:].any()
    assert dal is None
    assert papad.sum() == 50 * 100 and papad[50:, 100:].all()


def test_curry_joins_pieces_and_gravy_but_leaves_other_dishes_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    detections = [
        {"label": "Egg Curry", "box_2d": [0, 0, 1000, 500]},  # x 0-100, y 0-100
        {"label": "Steamed Rice", "box_2d": [0, 400, 1000, 1000]},  # x 80-200
    ]

    def predict(image: Image.Image, boxes: list) -> tuple[np.ndarray, np.ndarray]:
        egg, rice = _fill_boxes(image, [(30, 30, 50, 50), (80, 0, 200, 100)])
        ring = _fill_boxes(image, [(10, 10, 120, 90)])[0]  # gravy, spilling past the box and onto the rice
        ring[20:70, 20:70] = False  # leaves a gap between egg and gravy
        curry = np.stack([egg, ring, egg])
        return np.stack([egg, rice]), np.stack([curry, np.stack([rice, rice | ring, rice])])

    monkeypatch.setattr(segmentation, "_predict", predict)
    curry, rice = segmentation.segment_dishes(IMAGE, detections)
    assert curry[10:90, 10:80].all() and curry.sum() == 80 * 70
    assert rice.sum() == 100 * 120  # dishes without gravy keep SAM 3's own mask


def test_no_usable_box_never_loads_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmentation, "_predict", lambda *_: pytest.fail("model was called"))
    assert segmentation.segment_dishes(IMAGE, []) == []
    assert segmentation.segment_dishes(IMAGE, DETECTIONS[1:2]) == [None]


def test_missing_access_gives_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")

    def refuse() -> None:
        raise OSError("401 for hf_secret_value")

    monkeypatch.setattr(segmentation, "_load_model", refuse)
    with pytest.raises(segmentation.SegmentationError, match="HF_TOKEN") as info:
        segmentation.segment_dishes(IMAGE, DETECTIONS)
    assert "hf_secret_value" not in str(info.value)


@pytest.mark.parametrize(
    ("has_gpu", "gpu_is_full", "expected"),
    [(False, False, ["cpu"]), (True, False, ["cuda"]), (True, True, ["cuda", "cpu"])],
)
def test_uses_the_gpu_when_there_is_one_and_the_processor_otherwise(
    monkeypatch: pytest.MonkeyPatch, has_gpu: bool, gpu_is_full: bool, expected: list[str]
) -> None:
    torch = pytest.importorskip("torch")
    tried: list[str] = []

    class Tensor:
        def to(self, device: str) -> Tensor:
            return self

        def cpu(self) -> Tensor:
            return self

    class Model:
        device = "cpu"

        def to(self, device: str) -> None:
            self.device = device

        def get_image_embeddings(self, pixels: Tensor) -> Tensor:
            tried.append(self.device)
            if self.device == "cuda" and gpu_is_full:
                raise torch.cuda.OutOfMemoryError("full")
            return pixels

        def __call__(self, multimask_output: bool, **_: object) -> SimpleNamespace:
            return SimpleNamespace(pred_masks=Tensor())

    class Processor:
        def __call__(self, **_: object) -> dict[str, Tensor]:
            return {name: Tensor() for name in ("pixel_values", "input_boxes", "original_sizes")}

        def post_process_masks(self, masks: Tensor, sizes: Tensor) -> list:
            return [torch.ones(2, 3, 100, 200)]

    monkeypatch.setattr(segmentation, "_load_model", lambda: (Processor(), Model()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_gpu)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    rice, dal, papad = segmentation.segment_dishes(IMAGE, DETECTIONS)
    assert tried == expected
    assert rice.all() and dal is None and papad.all()


def test_draw_masks_tints_only_masked_dishes_and_keeps_the_original() -> None:
    masks = [None, None, _fill_boxes(IMAGE, [(120, 60, 180, 95)])[0]]
    drawn = utils.draw_masks(IMAGE, DETECTIONS, masks)
    assert drawn.size == IMAGE.size
    assert drawn.getpixel((150, 92)) != (255, 255, 255)
    assert drawn.getpixel((20, 90)) == (255, 255, 255)
    assert IMAGE.getpixel((150, 92)) == (255, 255, 255)


def test_draw_masks_keeps_the_food_colour_and_skips_specks() -> None:
    food = Image.new("RGB", (600, 600), (200, 150, 40))
    mask = np.zeros((600, 600), dtype=bool)
    mask[100:500, 100:500] = True
    mask[300:302, 200:202] = False  # a speck, smaller than the outline
    drawn = utils.draw_masks(food, [{"label": "Papad", "box_2d": [167, 167, 833, 833]}], [mask])
    inside = drawn.getpixel((300, 300))
    assert max(abs(a - b) for a, b in zip(inside, (200, 150, 40))) <= 30
    assert drawn.getpixel((201, 296)) == inside
    assert drawn.getpixel((497, 300)) == utils._color_for_label("Papad")


def _app(monkeypatch: pytest.MonkeyPatch, available: bool, job: Future | None = None) -> AppTest:
    monkeypatch.setattr(segmentation, "is_available", lambda: available)
    monkeypatch.setattr("photo_check.check_photo", lambda image: None)
    monkeypatch.setattr("models.check_plate", lambda image: "served")
    monkeypatch.setattr("models.detect_food", lambda image: DETECTIONS)
    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=30).run()
    app.selectbox[0].select_index(1).run()
    app.file_uploader[0].upload("plate.png", _png(), "image/png").run()
    if job is not None:
        monkeypatch.setattr("concurrent.futures.ThreadPoolExecutor.submit", lambda *a, **k: job)
    return app.button[0].click().run()


def _png() -> bytes:
    import io

    buffer = io.BytesIO()
    IMAGE.save(buffer, format="PNG")
    return buffer.getvalue()


def _text(app: AppTest) -> str:
    return " ".join(str(e.value) for kind in ("markdown", "info", "warning", "caption") for e in app.get(kind))


def test_app_shows_boxes_and_score_while_masks_are_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _app(monkeypatch, available=True, job=Future())
    assert not app.exception
    text = _text(app)
    assert "Identified Food with Bounded Boxes" in text and "Plate Score" in text
    assert "Outlining each dish" in text


def test_app_shows_masks_when_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmentation, "segment_dishes", lambda image, found: segmentation_result(image))
    app = _app(monkeypatch, available=True)
    for _ in range(50):
        if "Masks are drawn by AI" in _text(app.run()):
            break
        time.sleep(0.1)
    assert not app.exception
    assert "Masks are drawn by AI" in _text(app)


def segmentation_result(image: Image.Image) -> list[np.ndarray | None]:
    rice, papad = _fill_boxes(image, [(0, 0, 100, 100), (100, 50, 200, 100)])
    return [rice, None, papad]


def test_app_keeps_working_when_masks_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    job: Future = Future()
    job.set_exception(segmentation.SegmentationError("Dish masks are unavailable"))
    app = _app(monkeypatch, available=True, job=job)
    assert not app.exception
    assert "Dish masks are unavailable" in _text(app) and "Plate Score" in _text(app)


def test_app_is_unchanged_without_the_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _app(monkeypatch, available=False)
    assert not app.exception
    assert "Dish Masks" not in _text(app) and "Plate Score" in _text(app)
