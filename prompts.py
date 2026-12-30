"""Menu taxonomy, prompt template, and JSON response schema for food detection.

All 19 Kolkata Mid-Day Meal menu items, their Bengali translations, and visual
disambiguation cues live in this single module so prompts, validation, and UI
tables stay strictly in sync.
"""

from __future__ import annotations

# Fallback label when a detected food item is not among the menu dishes.
OTHER_LABEL = "Other Food Item"
OTHER_BENGALI = "অন্যান্য খাবার"

# Closed 19-item Kolkata Mid-Day Meal menu taxonomy.
# Each entry defines:
#   en  - canonical English label (sent to the model enum & drawn on images)
#   bn  - exact Bengali display name (looked up locally for the UI table)
#   cue - short visual cue to help the model separate lookalike dishes
MENU: list[dict[str, str]] = [
    {
        "en": "Steamed Rice",
        "bn": "সাদা ভাত",
        "cue": "Plain white boiled rice grains with no turmeric/yellow tint, whole spices, or mixed lentils.",
    },
    {
        "en": "Pulao",
        "bn": "পোলাও",
        "cue": "Fluffy, separate rice grains (often yellow or lightly spiced) with visible peas, carrots, raisins, or whole spices.",
    },
    {
        "en": "Khichdi",
        "bn": "খিচুড়ি",
        "cue": "Thick, soft, porridge-like yellow rice-and-lentil mash where grains are broken down and blended with dal/vegetables.",
    },
    {
        "en": "Dal (Lentils)",
        "bn": "ডাল",
        "cue": "Pourable yellow or orange lentil soup/gravy in a bowl or pooled on the plate, distinct from thick khichdi.",
    },
    {
        "en": "Egg (Whole)",
        "bn": "ডিম",
        "cue": "Whole or halved plain peeled white boiled egg with no curry gravy coating it.",
    },
    {
        "en": "Egg Curry",
        "bn": "ডিমের তরকারি (ঝোল)",
        "cue": "Boiled egg(s) served in spiced red/brown/yellow onion-tomato gravy (often with potato pieces).",
    },
    {
        "en": "Soyabean Curry",
        "bn": "সয়াবিনের তরকারি (আলু-সয়াবিন)",
        "cue": "Spongy, porous beige/brown textured soya chunks cooked in curry gravy, often alongside potato cubes.",
    },
    {
        "en": "Paneer or Chhana Curry",
        "bn": "পনির বা ছানার তরকারি",
        "cue": "Smooth, dense white/golden-fried cubes of paneer or soft chhana balls in thick rich gravy.",
    },
    {
        "en": "Rajma Curry",
        "bn": "রাজমার তরকারি",
        "cue": "Dark reddish-brown kidney beans in a thick spiced gravy.",
    },
    {
        "en": "Chickpea Curry",
        "bn": "ঘুগনি",
        "cue": "Round yellow/white dried peas (matar) or chickpeas in spiced gravy (ghugni).",
    },
    {
        "en": "Mixed Seasonal Vegetable Curry",
        "bn": "পাঁচমিশালি সবজি",
        "cue": "Medley of multiple cut vegetables (pumpkin, brinjal, gourd, beans, carrot, etc.) cooked together in dry or semi-dry curry.",
    },
    {
        "en": "Potato Curry",
        "bn": "আলু",
        "cue": "Predominantly potato cubes or slices in light or spiced curry gravy, without green peas, soya chunks, or paneer.",
    },
    {
        "en": "Potato-Peas Curry",
        "bn": "আলু-মটরের তরকারি",
        "cue": "Potato cubes cooked together with visible green peas (matar) in curry gravy, without soya chunks or paneer.",
    },
    {
        "en": "Leafy Greens (Saag)",
        "bn": "শাক",
        "cue": "Dark green wilted/chopped leafy greens stir-fried dry or lightly moist.",
    },
    {
        "en": "Mashed Potato",
        "bn": "আলু চোখা বা আলু মাখা",
        "cue": "Smooth or rustic mound of mashed boiled potato (often with mustard oil, green chilli, or onion bits), no gravy.",
    },
    {
        "en": "Chutney",
        "bn": "চাটনি",
        "cue": "Small glossy sweet-tangy portion (tomato, mango, or tamarind chutney), usually thick and red/amber/dark brown.",
    },
    {
        "en": "Papad",
        "bn": "পাঁপড়",
        "cue": "Thin crisp roasted or fried disc/shards, pale golden-tan with small blister bubbles.",
    },
    {
        "en": "Seasonal Fruit (Banana, etc.)",
        "bn": "মৌসুমি ফল (কলা ইত্যাদি)",
        "cue": "Fresh whole or cut fruit such as banana, apple slices, guava, or orange.",
    },
    {
        "en": "Sweets or Payesh",
        "bn": "মিষ্টি বা পায়েস",
        "cue": "Creamy white/off-white milk pudding with rice/vermicelli (payesh) or Indian sweet (rasgulla, sandesh, laddu).",
    },
]

# Ordered list of all valid schema labels (18 menu items + fallback).
LABELS: list[str] = [item["en"] for item in MENU] + [OTHER_LABEL]
ALLOWED_LABELS: frozenset[str] = frozenset(LABELS)

# Local English -> Bengali lookup table (model never generates Bengali text).
BENGALI: dict[str, str] = {item["en"]: item["bn"] for item in MENU}
BENGALI[OTHER_LABEL] = OTHER_BENGALI

# Strict JSON Schema passed to Gemini structured outputs.
# Note: confidence and bengali_label are intentionally excluded.
# No enum lock on `label` so dishes outside the 19-item menu receive specific
# food names instead of a generic "Other" label.
RESPONSE_SCHEMA: dict = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "label": {
                "type": "STRING",
                "description": (
                    "Exact matching menu label from the 19-item list, or a specific "
                    "English dish name if the food is not on that list. Never output 'Other'."
                ),
            },
            "box_2d": {
                "type": "ARRAY",
                "items": {"type": "INTEGER"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Tight bounding box [ymin, xmin, ymax, xmax] normalized to 0-1000.",
            },
            "visual_note": {
                "type": "STRING",
                "description": "Short internal visual cue explaining the choice (debug only).",
            },
        },
        "required": ["label", "box_2d"],
    },
}


# Asked before the dishes are named, so that build_prompt() and its measured accuracy stay unchanged.
PLATE_STATES: tuple[str, ...] = (
    "person", "personal", "screen", "blurry", "several", "empty", "cropped", "eaten", "served",
)
PLATE_STATE_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {
        "cut_edges": {
            "type": "ARRAY",
            "items": {"type": "STRING", "enum": ["left", "right", "top", "bottom"]},
        },
        "state": {"type": "STRING", "enum": list(PLATE_STATES)},
    },
    # The model names the edges that cut the plate before it settles on a state. Asked only for a state, it answered
    # "served" for plates with nearly half cut off.
    "propertyOrdering": ["cut_edges", "state"],
    "required": ["cut_edges", "state"],
}
PLATE_STATE_PROMPT = (
    "This photograph should show one Indian school Mid-Day Meal plate as it was served, before anyone eats.\n"
    "First look at the outline of the plate. cut_edges: the edges of the photo that cut the plate off, so that its rim "
    "leaves the photo there and does not come back round inside it. Leave it empty when the whole rim is in view, or "
    "when the rim only touches the edge.\n"
    "Then go through this list from the top and answer with the first state that fits:\n"
    "- person: a child or an adult is in the photo, even if only part of the body, the clothes or the back is visible "
    "and no face can be seen. Only a hand or fingers holding or serving the plate do not count.\n"
    "- personal: the photo shows personal information. Examples are an identity card or staff badge, an attendance "
    "register or roll list, a name, a phone number, or a school name or class details on paper or a board. "
    "Brand names and patterns on plates and packets are not personal.\n"
    "- screen: the food is not real food in front of the camera, but a picture of food on a phone, a computer screen, "
    "or a printed page or poster. Signs are a straight frame, black bars or a page margin around the picture, with "
    "another table or floor outside it.\n"
    "- blurry: the plate is so blurred or out of focus that the dishes have no clear edges.\n"
    "- several: more than one meal plate is in the photo. Small bowls, cups and a side dish that belong to one "
    "plate are not extra plates.\n"
    "- empty: there is no food on the plate, or no plate. Stains, printed patterns, leaf veins and spoons are not food.\n"
    "- cropped: a large part of the plate, about a quarter or more, is outside the photo, so dishes may be missing. "
    "A rim that only touches or slightly crosses the edge of the photo is not cropped.\n"
    "- eaten: someone has already eaten from the plate. Only leftovers remain, such as scattered rice grains, "
    "hand-mixed scraps, bitten pieces, or gravy smeared over areas where food used to be.\n"
    "- served: the food is in full portions, as put on the plate. Serving can be untidy: dal or gravy poured over "
    "rice, dishes touching or overlapping, broken papad, drips on the rim, mushy rice and small portions are all "
    "still served.\n"
    "If you are unsure between served and eaten, or between served and cropped, answer served.\n"
    'Return JSON, for example {"cut_edges": [], "state": "served"}.\n'
)


def build_prompt() -> str:
    """Build the food-identification prompt dynamically from MENU."""
    menu_lines = "\n".join(
        f"- {item['en']}: {item['cue']}" for item in MENU
    )
    return (
        "You are inspecting a photograph of an Indian school Mid-Day Meal plate (thali).\n"
        "Detect every distinct edible food portion visible in the image.\n\n"
        "Preferred standard food labels and visual cues:\n"
        f"{menu_lines}\n\n"
        "Strict rules:\n"
        "1. Detect ONLY edible food. Ignore the steel plate, foil or steel bowls, rims, spoons, hands, table surface, napkins, and stray spilled rice grains.\n"
        "2. Tight boxes: box_2d must wrap tightly around the food itself ([ymin, xmin, ymax, xmax] integers from 0 to 1000), not the surrounding bowl or plate rim.\n"
        "3. Separate portions: produce one box per separate food portion. Never merge touching curries, rice, or side dishes into a single box.\n"
        "4. Use the visual cues carefully to tell lookalike dishes apart (for example, Steamed Rice vs Pulao vs Khichdi, or Soyabean Curry vs Potato Curry vs Potato-Peas Curry vs Mixed Seasonal Vegetable Curry).\n"
        "5. If a dish matches one of the 19 preferred labels above, use that exact English label.\n"
        "6. If an edible food item does NOT match any of the 19 labels above, NEVER return 'Other', 'Other Food Item', or 'Unknown'. Instead, give it a specific, accurate English food name (for example, 'Fish Curry', 'Roti', 'Fried Brinjal', or 'Suji Halwa').\n"
        "7. If there is no edible food in the image, return an empty JSON array [].\n"
    )
