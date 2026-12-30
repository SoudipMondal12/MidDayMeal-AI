"""Offline tests: plates that are not freshly served are declined instead of scored."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageFilter
from streamlit.testing.v1 import AppTest

import models
import photo_check
from prompts import PLATE_STATES

DISHES = [{"label": "Steamed Rice", "box_2d": [0, 0, 1000, 500]}]


def _client(text: str) -> SimpleNamespace:
    reply = SimpleNamespace(text=text, candidates=[])
    return SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: reply))


@pytest.mark.parametrize("state", PLATE_STATES)
def test_check_plate_returns_the_state(state: str) -> None:
    assert models.check_plate(Image.new("RGB", (50, 50)), client=_client(f'{{"state": "{state}"}}')) == state


@pytest.mark.parametrize("text", ['{"state": "tasty"}', '["served"]', "{}", "not json"])
def test_an_unclear_answer_is_an_error_not_a_pass(text: str) -> None:
    with pytest.raises(models.DetectionError):
        models.check_plate(Image.new("RGB", (50, 50)), client=_client(text))


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('{"cut_edges": ["left"], "state": "served"}', "cropped"),
        ('{"cut_edges": [], "state": "served"}', "served"),
        ('{"cut_edges": ["left"], "state": "several"}', "several"),
    ],
)
def test_a_served_plate_cut_by_the_photo_edge_is_cropped(answer: str, expected: str) -> None:
    assert models.check_plate(Image.new("RGB", (50, 50)), client=_client(answer)) == expected


def _png(color: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _start(monkeypatch: pytest.MonkeyPatch, check, local=lambda image: None) -> tuple[AppTest, list[int]]:
    named: list[int] = []
    monkeypatch.setattr("segmentation.is_available", lambda: False)
    monkeypatch.setattr("photo_check.check_photo", local)
    monkeypatch.setattr("models.check_plate", check)
    monkeypatch.setattr("models.detect_food", lambda image: named.append(1) or DISHES)
    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=30).run()
    app.selectbox[0].select_index(1).run()
    app.file_uploader[0].upload("plate.png", _png("white"), "image/png").run()
    return app.button[0].click().run(), named


def _scored(app: AppTest) -> bool:
    return any("Plate Score" in str(m.value) for m in app.markdown)


@pytest.mark.parametrize(("state", "words"), [
    ("eaten", "partly eaten"),
    ("empty", "no food was found"),
    ("person", "a person can be seen"),
    ("personal", "personal information"),
    ("screen", "on a screen or a printed page"),
    ("blurry", "blurred"),
    ("several", "more than one plate"),
    ("cropped", "outside this photo"),
])
def test_app_declines_and_does_not_score(monkeypatch: pytest.MonkeyPatch, state: str, words: str) -> None:
    app, named = _start(monkeypatch, lambda image: state)
    assert not app.exception
    message = " ".join(str(w.value) for w in app.warning)
    assert "Not evaluated" in message and words in message
    assert not named and not _scored(app)


def test_a_new_photo_clears_the_message_and_can_be_scored(monkeypatch: pytest.MonkeyPatch) -> None:
    states = iter(["eaten", "served"])
    app, named = _start(monkeypatch, lambda image: next(states))
    app.file_uploader[0].upload("fresh.png", _png("green"), "image/png").run()
    assert not app.warning
    app.button[0].click().run()
    assert not app.exception
    assert named and not app.warning and _scored(app)


def test_a_failed_check_shows_the_error_and_does_not_score(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(image: Image.Image) -> str:
        raise models.DetectionError("Gemini is busy")

    app, named = _start(monkeypatch, fail)
    assert "Gemini is busy" in app.error[0].value
    assert not named and not _scored(app)


@pytest.mark.parametrize("state", ["person", "blurry"])
def test_a_photo_stopped_locally_is_never_sent_out(monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    sent: list[int] = []
    app, named = _start(monkeypatch, lambda image: sent.append(1) or "served", local=lambda image: state)
    assert not app.exception and app.warning
    assert not sent and not named and not _scored(app)


def _detailed() -> Image.Image:
    noise = np.random.default_rng(0).integers(0, 256, (600, 800, 3), dtype=np.uint8)
    return Image.fromarray(noise)


def test_blur_is_caught_locally() -> None:
    sharp = _detailed()
    assert photo_check.check_photo(sharp) is None
    assert photo_check.check_photo(sharp.filter(ImageFilter.GaussianBlur(4))) == "blurry"


def test_a_plain_background_is_not_blur() -> None:
    photo = Image.new("RGB", (800, 600), "gray")
    photo.paste(_detailed().crop((0, 0, 400, 300)), (200, 150))
    assert photo_check.check_photo(photo) is None


@pytest.mark.parametrize("found", ["_has_face", "_has_person"])
def test_a_person_is_reported_before_blur(monkeypatch: pytest.MonkeyPatch, found: str) -> None:
    monkeypatch.setattr(photo_check, found, lambda bgr: True)
    assert photo_check.check_photo(Image.new("RGB", (300, 200), "gray")) == "person"
