"""Plate score: food-group weights x portion rating (0-100).

Each core food group (Staple, Pulse, Vegetable, Protein) carries a weight. A group earns
its full weight when at least one included item of that group is a Full portion, half the
weight for a Partial portion, and nothing when it is missing. Extras (chutney, papad,
fruit, sweets, unclassified foods) are listed but carry no weight.

Change GROUP_WEIGHTS, PORTIONS, GRADES or MENU_GROUPS below to change the rubric.
The score checks what is on the plate; it is not a nutrient or food-safety measure.
"""

from __future__ import annotations

from typing import Any

from prompts import MENU

GROUP_WEIGHTS: dict[str, int] = {"Staple": 30, "Pulse": 25, "Vegetable": 20, "Protein": 25}
EXTRA_GROUP = "Extra"
GROUPS: tuple[str, ...] = (*GROUP_WEIGHTS, EXTRA_GROUP)

PORTIONS: dict[str, float] = {"Full": 1.0, "Partial": 0.5}
DEFAULT_PORTION = "Full"

# (minimum score, grade) checked from the top.
GRADES: tuple[tuple[int, str], ...] = ((85, "Good"), (60, "Needs improvement"), (0, "Poor"))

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
        rows.append(
            {
                "Include": True,
                "Food Item": label,
                "Group": classify_label(label),
                "Portion": DEFAULT_PORTION,
            }
        )
    return rows


def compute_score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Score reviewed rows (keys: Include, Food Item, Group, Portion)."""
    breakdown: list[dict[str, Any]] = []
    total = 0.0
    for group, weight in GROUP_WEIGHTS.items():
        items = [r for r in rows if r.get("Include") and r.get("Group") == group]
        factor = max((PORTIONS.get(str(r.get("Portion")), 0.0) for r in items), default=0.0)
        points = weight * factor
        total += points
        breakdown.append(
            {
                "group": group,
                "weight": weight,
                "found": ", ".join(str(r["Food Item"]) for r in items) or "Not found",
                "portion": "Full" if factor == 1.0 else "Partial" if factor > 0 else "Missing",
                "points": points,
            }
        )
    total = round(total, 1)
    grade = next(name for cutoff, name in GRADES if total >= cutoff)
    return {"total": total, "grade": grade, "breakdown": breakdown}
