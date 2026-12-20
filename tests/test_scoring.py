"""Offline tests for the plate-score rubric."""

from __future__ import annotations

import prompts
import scoring
from mock_data import MOCK_DETECTIONS


def _rows(*items):
    return [
        {"Include": inc, "Food Item": label, "Group": scoring.classify_label(label), "Portion": portion}
        for label, portion, inc in items
    ]


def test_weights_sum_to_100() -> None:
    assert sum(scoring.GROUP_WEIGHTS.values()) == 100


def test_every_menu_item_has_a_group() -> None:
    for item in prompts.MENU:
        assert item["en"] in scoring.MENU_GROUPS
        assert scoring.MENU_GROUPS[item["en"]] in scoring.GROUPS


def test_freeform_labels_are_classified() -> None:
    assert scoring.classify_label("Fish Curry") == "Protein"
    assert scoring.classify_label("Egg Curry") == "Protein"
    assert scoring.classify_label("Roti") == "Staple"
    assert scoring.classify_label("Fried Brinjal") == "Vegetable"
    assert scoring.classify_label("Moong Dal") == "Pulse"
    assert scoring.classify_label("Suji Halwa") == scoring.EXTRA_GROUP


def test_complete_plate_scores_100() -> None:
    rows = _rows(
        ("Steamed Rice", "Full", True),
        ("Dal (Lentils)", "Full", True),
        ("Potato Curry", "Full", True),
        ("Boiled Egg (Whole)", "Full", True),
    )
    result = scoring.compute_score(rows)
    assert result["total"] == 100
    assert result["grade"] == "Good"


def test_partial_missing_and_excluded() -> None:
    rows = _rows(
        ("Steamed Rice", "Full", True),
        ("Dal (Lentils)", "Full", True),
        ("Mixed Seasonal Vegetable Curry", "Partial", True),
        ("Boiled Egg (Whole)", "Full", False),  # unticked by the reviewer
    )
    result = scoring.compute_score(rows)
    assert result["total"] == 65
    assert result["grade"] == "Needs improvement"
    protein = next(b for b in result["breakdown"] if b["group"] == "Protein")
    assert protein["portion"] == "Missing" and protein["points"] == 0


def test_extras_add_nothing_and_empty_plate_is_poor() -> None:
    result = scoring.compute_score(_rows(("Papad", "Full", True), ("Sweets or Payesh", "Full", True)))
    assert result["total"] == 0
    assert result["grade"] == "Poor"


def test_best_portion_per_group_counts_once() -> None:
    rows = _rows(("Steamed Rice", "Partial", True), ("Pulao", "Full", True))
    staple = scoring.compute_score(rows)["breakdown"][0]
    assert staple["points"] == 30


def test_review_rows_deduplicate_labels() -> None:
    detections = [*MOCK_DETECTIONS, {"label": "Pulao", "box_2d": [0, 0, 100, 100]}]
    rows = scoring.build_review_rows(detections)
    assert [r["Food Item"] for r in rows] == [d["label"] for d in MOCK_DETECTIONS]
    assert all(r["Include"] and r["Portion"] == "Full" for r in rows)


def test_mock_plate_score() -> None:
    result = scoring.compute_score(scoring.build_review_rows(MOCK_DETECTIONS))
    assert result["total"] == 75  # Pulao 30 + vegetable 20 + soya 25; no pulse
