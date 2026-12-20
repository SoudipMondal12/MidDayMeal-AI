"""Plate score from four visible-food parameters, combined with AHP weights.

    S = w1*P1 + w2*P2 + w3*P3 + w4*P4        (each P is 0-100, weights sum to 1)

P1 Food Diversity  - how many different food items are on the plate (every item counts, extras too)
P2 Protein Sources - dal, egg, soya, paneer, rajma, chickpea, fish, chicken ... visible
P3 Vegetables      - vegetable dishes visible, and how many different ones
P4 Extra Items     - visible items beyond the core menu (fruit, sweet, chutney, papad, other)

P1 counts every different item on the plate; P2 and P3 judge only whether the protein /
vegetable categories are present, and P4 judges only extras. P4 never lowers the score just because no extra is served: it is
"not applicable" unless the day's menu schedules an extra.

This measures the variety and composition of the food VISIBLE in the photo. It does not estimate
portion, weight, calories or protein adequacy, and it does not check food safety.
"""

from __future__ import annotations

from typing import Any

from ahp import compute_weights
from prompts import MENU  # noqa: F401  (keeps menu labels and groups in sync with prompts.py)

EXTRA_GROUP = "Extra"
CORE_GROUPS: tuple[str, ...] = ("Staple", "Pulse", "Vegetable", "Protein")
GROUPS: tuple[str, ...] = (*CORE_GROUPS, EXTRA_GROUP)
PROTEIN_SOURCE_GROUPS: tuple[str, ...] = ("Pulse", "Protein")

# Scoring rules (change here).
DISH_TARGET = 4          # distinct food items on the plate that earn P1 = 100
PRESENCE_POINTS = 70     # P2 / P3: points for at least one item of the category
VARIETY_POINTS = 30      # P2 / P3: extra points for two or more different items
# (minimum score, grade), checked from the top.
GRADES: tuple[tuple[int, str], ...] = ((85, "Good"), (60, "Needs improvement"), (0, "Poor"))

PARAMETER_NAMES: dict[str, str] = {
    "P1": "Food Diversity",
    "P2": "Protein Sources",
    "P3": "Vegetables",
    "P4": "Extra Items",
}

# Food group of every item in the closed 19-item menu (keys are the English labels).
MENU_GROUPS: dict[str, str] = {
    "Steamed Rice": "Staple",
    "Pulao": "Staple",
    "Khichdi": "Staple",
    "Dal (Lentils)": "Pulse",
    "Rajma Curry": "Pulse",
    "Chickpea Curry": "Pulse",
    "Boiled Egg (Whole)": "Protein",
    "Egg Curry": "Protein",
    "Soyabean Curry": "Protein",
    "Paneer or Chhana Curry": "Protein",
    "Mixed Seasonal Vegetable Curry": "Vegetable",
    "Potato Curry": "Vegetable",
    "Potato-Peas Curry": "Vegetable",
    "Leafy Greens (Saag)": "Vegetable",
    "Mashed Potato": "Vegetable",
    "Chutney": EXTRA_GROUP,
    "Papad": EXTRA_GROUP,
    "Seasonal Fruit (Banana, etc.)": EXTRA_GROUP,
    "Sweets or Payesh": EXTRA_GROUP,
}

# The model may name dishes outside the menu (for example "Fish Curry" or "Roti").
# These keywords classify them; the first matching group wins, so protein is checked
# before vegetable ("egg curry" is protein, not a vegetable curry).
_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Protein", ("egg", "fish", "chicken", "mutton", "meat", "prawn", "shrimp", "soya", "soy", "paneer", "chhana", "tofu")),
    ("Pulse", ("dal", "lentil", "rajma", "chickpea", "chhola", "chole", "ghugni", "moong", "masoor", "peas curry", "sambar")),
    ("Staple", ("rice", "pulao", "pulav", "khichdi", "khichuri", "roti", "chapati", "chapatti", "paratha", "puri", "bread", "poha", "upma", "noodle")),
    ("Vegetable", ("vegetable", "veg", "sabzi", "potato", "aloo", "brinjal", "gourd", "pumpkin", "cabbage", "cauliflower", "beans", "carrot", "tomato", "saag", "greens", "spinach", "bhaji", "curry")),
)


def classify_label(label: str) -> str:
    """Return the food group for a detected English label (Extra when unknown)."""
    if label in MENU_GROUPS:
        return MENU_GROUPS[label]
    lowered = label.lower()
    for group, words in _KEYWORDS:
        if any(word in lowered for word in words):
            return group
    return EXTRA_GROUP


def build_review_rows(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One editable row per distinct detected label, in detection order."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in detections:
        label = item["label"]
        if label in seen:
            continue
        seen.add(label)
        rows.append({"Include": True, "Food Item": label, "Group": classify_label(label)})
    return rows


def _names(rows: list[dict[str, Any]]) -> str:
    return ", ".join(str(r["Food Item"]) for r in rows)


def _presence_and_variety(count: int) -> float:
    """0 when absent; PRESENCE_POINTS when one item; full 100 when two or more different items."""
    if count <= 0:
        return 0.0
    return float(PRESENCE_POINTS + (VARIETY_POINTS if count >= 2 else 0))


def compute_plate_score(rows: list[dict[str, Any]], extra_scheduled: bool = False) -> dict[str, Any]:
    """Score reviewed rows (keys: Include, Food Item, Group).

    extra_scheduled: True when the day's menu includes an extra item (fruit, sweet, ...).
    When no extra is scheduled and none is seen, P4 is not applicable and the remaining
    weights are scaled up to sum to 1, so the plate is not penalised.
    """
    included = [r for r in rows if r.get("Include")]
    protein = [r for r in included if r.get("Group") in PROTEIN_SOURCE_GROUPS]
    veg = [r for r in included if r.get("Group") == "Vegetable"]
    extras = [r for r in included if r.get("Group") == EXTRA_GROUP]

    dishes = {r["Food Item"] for r in included}
    p1 = 100.0 * min(1.0, len(dishes) / DISH_TARGET)
    p2 = _presence_and_variety(len({r["Food Item"] for r in protein}))
    p3 = _presence_and_variety(len({r["Food Item"] for r in veg}))
    if extras:
        p4: float | None = 100.0
        p4_found = _names(extras)
    elif extra_scheduled:
        p4, p4_found = 0.0, "Scheduled extra not seen"
    else:
        p4, p4_found = None, "No extra scheduled (not penalised)"

    ahp = compute_weights()
    base = ahp["weights"]
    applicable = {"P1": p1, "P2": p2, "P3": p3, **({"P4": p4} if p4 is not None else {})}
    weight_sum = sum(base[c] for c in applicable)

    found = {
        "P1": f"{len(dishes)} different items" + (f": {_names(included)}" if included else ""),
        "P2": _names(protein) or "None seen",
        "P3": _names(veg) or "None seen",
        "P4": p4_found,
    }
    params: list[dict[str, Any]] = []
    total = 0.0
    for code in ("P1", "P2", "P3", "P4"):
        score = {"P1": p1, "P2": p2, "P3": p3, "P4": p4}[code]
        if score is None:
            params.append(
                {"code": code, "name": PARAMETER_NAMES[code], "found": found[code], "weight": None,
                 "score": None, "weighted": None, "applicable": False}
            )
            continue
        weight = base[code] / weight_sum
        weighted = weight * score
        total += weighted
        params.append(
            {"code": code, "name": PARAMETER_NAMES[code], "found": found[code], "weight": weight,
             "score": round(score, 1), "weighted": round(weighted, 1), "applicable": True}
        )
    total = round(total, 1)
    grade = next(name for cutoff, name in GRADES if total >= cutoff)
    return {"total": total, "grade": grade, "params": params, "ahp": ahp,
            "renormalised": p4 is None}
