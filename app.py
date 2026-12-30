"""Single-screen, mobile-ready Streamlit app for Mid-Day Meal food identification."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import html
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st

from models import DetectionError, check_plate, detect_food
from photo_check import check_photo
from prompts import BENGALI
from schools import OTHER_SCHOOL_OPTION, SCHOOL_PLACEHOLDER, SCHOOLS
from scoring import DISH_TARGET, GROUPS, PRESENCE_POINTS, VARIETY_POINTS, build_review_rows, compute_plate_score
from segmentation import SegmentationError, is_available, segment_dishes
from utils import InvalidImageError, draw_boxes, draw_masks, load_image

APP_HEADING = "AI-Based Food Quality Assessment for the Mid-Day Meal Scheme"

try:
    IST_TZ = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")


def _current_ist_timestamp() -> str:
    """Return the current upload date and time formatted in IST."""
    return datetime.now(IST_TZ).strftime("%d %b %Y, %I:%M %p IST")


def _resolve_school_name(selected: str, custom_name: str) -> str:
    """Return the validated school name, or empty string if still missing."""
    if not selected or selected == SCHOOL_PLACEHOLDER:
        return ""
    if selected == OTHER_SCHOOL_OPTION:
        return custom_name.strip()
    return selected


def _deduplicated_rows(detections: list[dict]) -> list[dict[str, str]]:
    """Build de-duplicated Food Item | Bengali Name rows preserving detection order."""
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for item in detections:
        label = item["label"]
        if label in seen:
            continue
        seen.add(label)
        rows.append(
            {
                "Food Item": label,
                "Bengali Name": BENGALI.get(label, "—"),
            }
        )
    return rows


def _inject_custom_styles() -> None:
    """Apply clean white, mobile-friendly styling and an eye-catching upload zone."""
    st.markdown(
        """
        <style>
          .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
          }

          .block-container {
            max-width: 960px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            padding-left: 1rem;
            padding-right: 1rem;
          }

          .app-heading {
            font-size: clamp(1.35rem, 4vw, 2rem);
            font-weight: 700;
            line-height: 1.28;
            color: #0F172A;
            margin: 0 0 0.75rem 0;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid #E2E8F0;
          }

          .section-label {
            font-size: 0.98rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0.75rem 0 0.25rem 0;
          }

          .upload-guide {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin: 0.4rem 0 0.65rem 0;
            font-size: 0.92rem;
            color: #14532D;
            line-height: 1.45;
          }

          /* Eye-catchy dropzone styling for mobile & desktop */
          [data-testid="stFileUploaderDropzone"] {
            background-color: #F8FFFA !important;
            border: 2px dashed #16A34A !important;
            border-radius: 14px !important;
            padding: 1.25rem 1rem !important;
            transition: background-color 0.2s ease, border-color 0.2s ease;
          }

          [data-testid="stFileUploaderDropzone"]:hover {
            background-color: #ECFDF3 !important;
            border-color: #15803D !important;
          }

          [data-testid="stFileUploaderDropzone"] button {
            background-color: #16A34A !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.45rem 1rem !important;
          }

          /* Touch-friendly primary Analyze button */
          .stButton > button[kind="primary"] {
            min-height: 48px;
            font-size: 1rem;
            font-weight: 600;
            border-radius: 10px;
            margin-top: 0.4rem;
          }

          .result-meta {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #16A34A;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.9rem 0 1.1rem 0;
            font-size: 0.94rem;
            line-height: 1.65;
            color: #1E293B;
          }

          .result-section-heading {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.65rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 2px solid #E2E8F0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
          }

          .count-pill {
            font-size: 0.78rem;
            font-weight: 600;
            color: #15803D;
            background: #DCFCE7;
            border: 1px solid #BBF7D0;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            white-space: nowrap;
          }

          .food-table-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }

          .food-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.95rem;
          }

          .food-table thead th {
            background: #F0FDF4;
            color: #14532D;
            font-weight: 700;
            text-align: left;
            padding: 0.78rem 0.95rem;
            border-bottom: 1px solid #BBF7D0;
            font-size: 0.88rem;
            letter-spacing: 0.02em;
            text-transform: uppercase;
          }

          .food-table tbody td {
            padding: 0.82rem 0.95rem;
            border-bottom: 1px solid #E2E8F0;
            color: #0F172A;
            vertical-align: top;
            line-height: 1.45;
          }

          .food-table tbody tr:nth-child(even) {
            background: #F8FAFC;
          }

          .food-table tbody tr:last-child td {
            border-bottom: none;
          }

          .food-en {
            font-weight: 600;
            color: #0F172A;
          }

          .food-bn {
            font-weight: 500;
            color: #334155;
          }

          .score-card {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            text-align: center;
          }

          .score-num {
            font-size: 2.6rem;
            font-weight: 800;
            color: #15803D;
            line-height: 1.05;
          }

          .score-grade {
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.3rem;
          }

          .score-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.15rem;
          }

          .score-note {
            font-size: 0.82rem;
            color: #475569;
            line-height: 1.5;
            margin-top: 0.75rem;
          }

          .num-cell {
            text-align: right;
            white-space: nowrap;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_food_table(rows: list[dict[str, str]]) -> str:
    """Build a clean, responsive HTML table for identified food items."""
    body_rows = "\n".join(
        (
            "<tr>"
            f'<td class="food-en">{html.escape(row["Food Item"])}</td>'
            f'<td class="food-bn">{html.escape(row["Bengali Name"])}</td>'
            "</tr>"
        )
        for row in rows
    )
    return (
        '<div class="food-table-card">'
        '<table class="food-table">'
        "<thead><tr><th>Food Item</th><th>Bengali Name</th></tr></thead>"
        f"<tbody>{body_rows}</tbody>"
        "</table>"
        "</div>"
    )


def _render_breakdown_table(params: list[dict]) -> str:
    """Per-parameter table: what was found, weight, 0-100 score and weighted points."""
    def cell(value, fmt):
        return "—" if value is None else fmt.format(value)

    body_rows = "\n".join(
        (
            "<tr>"
            f'<td class="food-en">{html.escape(p["code"])} {html.escape(p["name"])}</td>'
            f'<td class="food-bn">{html.escape(p["found"])}</td>'
            f'<td class="num-cell">{cell(p["weight"], "{:.2f}")}</td>'
            f'<td class="num-cell">{cell(p["score"], "{:g}")}</td>'
            f'<td class="num-cell">{cell(p["weighted"], "{:g}")}</td>'
            "</tr>"
        )
        for p in params
    )
    return (
        '<div class="food-table-card">'
        '<table class="food-table">'
        "<thead><tr><th>Parameter</th><th>Found on plate</th><th>Weight</th><th>Score (0–100)</th><th>Weighted</th></tr></thead>"
        f"<tbody>{body_rows}</tbody>"
        "</table>"
        "</div>"
    )


def _render_score_section(detections: list[dict]) -> None:
    """Show the reviewable plate score under the detection results."""
    st.markdown(
        '<div class="result-section-heading"><span>Plate Score</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Check each item. Change its food group, or untick Include for anything that is not really on the plate, "
        "and the score updates."
    )

    review_rows = build_review_rows(detections)
    edited_rows = st.data_editor(
        review_rows,
        hide_index=True,
        disabled=["Food Item"],
        width="stretch",
        key=f"score_review_{st.session_state.get('analysis_id', 0)}",
        column_config={
            "Include": st.column_config.CheckboxColumn("Include"),
            "Food Item": st.column_config.TextColumn("Food Item"),
            "Group": st.column_config.SelectboxColumn("Group", options=list(GROUPS), required=True),
        },
    )
    extra_scheduled = st.checkbox(
        "Today's menu schedules an extra item (fruit, sweet or other approved food)",
        key="extra_scheduled",
        help="Leave unticked on days with no extra. Then a plate without an extra is not penalised.",
    )

    result = compute_plate_score(list(edited_rows), extra_scheduled)
    score_col, table_col = st.columns([1.0, 2.6], gap="large")
    with score_col:
        st.markdown(
            '<div class="score-card">'
            f'<div class="score-num">{result["total"]:g}/100</div>'
            f'<div class="score-grade">{html.escape(result["grade"])}</div>'
            '<div class="score-sub">Plate score</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with table_col:
        st.markdown(_render_breakdown_table(result["params"]), unsafe_allow_html=True)

    ahp = result["ahp"]
    weight_note = (
        "Weights are equal (0.25 each) until the AHP pairwise judgments are entered in <code>ahp.py</code>. "
        if ahp["placeholder"]
        else f"Weights from AHP (consistency ratio {ahp['cr']:.3f}"
        + ("" if ahp["consistent"] else ", above 0.10: revise the judgments")
        + "). "
    )
    renorm_note = (
        "No extra is scheduled, so P4 is not applicable and the other weights are scaled to sum to 1. "
        if result["renormalised"]
        else ""
    )
    st.markdown(
        '<div class="score-note">'
        "<strong>Score = w1·P1 + w2·P2 + w3·P3 + w4·P4</strong> (each P is 0–100, weights sum to 1). "
        f"P1 Food Diversity: different dishes on the plate ÷ {DISH_TARGET}, capped at 100%. "
        f"P2 Protein Sources and P3 Vegetables: {PRESENCE_POINTS} if one is seen, {PRESENCE_POINTS + VARIETY_POINTS} if two or more different ones. "
        "P4 Extra Items: 100 if an extra is seen, 0 only if the menu scheduled one and it is missing. "
        f"{weight_note}{renorm_note}"
        "Grades: 85+ Good, 60–84 Needs improvement, below 60 Poor. "
        "This rates the variety and composition of the food visible in the photo. It does not measure portion, weight, "
        "calories or protein adequacy, and it does not check food safety. AI detections must be confirmed by a person."
        "</div>",
        unsafe_allow_html=True,
    )


# Photos that are not scored, with the message shown instead of a score.
NOT_EVALUATED = {
    "person": (
        "Not evaluated: a person can be seen in this photo. To protect the privacy of children and "
        "staff, photos of people are not evaluated. Please take a new photo that shows only the food plate."
    ),
    "personal": (
        "Not evaluated: this photo shows personal information, such as an ID card, a name or a roll list. "
        "Please move these out of view and take a new photo that shows only the food plate."
    ),
    "screen": (
        "Not evaluated: this looks like a picture of food on a screen or a printed page. Only real plates are "
        "evaluated. Please photograph the plate itself."
    ),
    "blurry": (
        "Not evaluated: this photo is blurred. Please hold the phone steady, tap the plate to focus, "
        "and take the photo again."
    ),
    "several": (
        "Not evaluated: more than one plate is in this photo. Please photograph one plate at a time."
    ),
    "cropped": (
        "Not evaluated: part of the plate is outside this photo, so some dishes may be missing. "
        "Please take a new photo that shows the whole plate."
    ),
    "eaten": (
        "Not evaluated: this plate looks partly eaten. Only freshly served plates are evaluated. "
        "Please upload a photo taken after serving and before eating."
    ),
    "empty": (
        "Not evaluated: no food was found on the plate. Only freshly served plates are evaluated. "
        "Please upload a clear photo of a plate with food on it."
    ),
}


@st.cache_resource
def _mask_worker() -> ThreadPoolExecutor:
    """One shared worker, so that several users cannot run SAM 3 at once and exhaust memory."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam3")


def _clear_masks() -> None:
    """Forget the masks of the previous analysis and drop its job if it has not started."""
    job: Future | None = st.session_state.pop("mask_job", None)
    if job is not None:
        job.cancel()


@st.fragment(run_every=2)
def _wait_for_masks() -> None:
    """Poll the mask job without blocking the rest of the page."""
    job: Future | None = st.session_state.get("mask_job")
    if job is None or job.done():
        st.rerun()
    st.info("Outlining each dish. This can take up to a minute; you can review the score meanwhile.")


def _render_masks(image, detections: list[dict]) -> None:
    """Show dish masks when ready, or a progress note while they are being made."""
    if not is_available():
        return
    st.markdown(
        '<div class="result-section-heading"><span>Dish Masks</span></div>',
        unsafe_allow_html=True,
    )
    if "mask_job" not in st.session_state:
        st.session_state["mask_job"] = _mask_worker().submit(segment_dishes, image, detections)
    job: Future = st.session_state["mask_job"]
    if not job.done():
        _wait_for_masks()
        return
    try:
        masks = job.result()
    except SegmentationError as exc:
        st.warning(str(exc))
        return
    st.image(draw_masks(image, detections, masks), width="stretch")
    st.caption("Masks are drawn by AI from the boxes above. Dishes with loose gravy may be outlined incompletely.")


def main() -> None:
    st.set_page_config(
        page_title=APP_HEADING,
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _inject_custom_styles()

    st.markdown(f'<h1 class="app-heading">{html.escape(APP_HEADING)}</h1>', unsafe_allow_html=True)

    # Required School Name selector with a free-text fallback option at the end.
    school_options = [SCHOOL_PLACEHOLDER, *SCHOOLS, OTHER_SCHOOL_OPTION]
    selected_school = st.selectbox(
        "School Name (Required) *",
        options=school_options,
        index=0,
    )

    custom_school = ""
    if selected_school == OTHER_SCHOOL_OPTION:
        custom_school = st.text_input(
            "Enter School Name (Required) *",
            placeholder="e.g., Govt. Primary School, Santoshpur (Ward & DISE optional)",
        )

    school_name = _resolve_school_name(selected_school, custom_school)
    if not school_name:
        st.info("Please select your school (or choose 'Other' at the bottom to type it) to continue.")

    # Photo guidelines positioned directly near the upload photo control.
    st.markdown('<p class="section-label">Upload Food Photo (JPG, JPEG, PNG) *</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="upload-guide">'
        "<strong>Photo instructions:</strong> Capture only the food plate from a clear, well-lit, top-down angle. Show one whole plate, with no faces, ID cards, names or registers in view. "
        "<strong>(Accepted formats: JPG, JPEG, PNG)</strong>"
        "</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload Food Photo (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.session_state.pop("image_hash", None)
        st.session_state.pop("uploaded_at", None)
        st.session_state.pop("detections", None)
        st.session_state.pop("error_message", None)
        st.session_state.pop("not_evaluated", None)
        _clear_masks()
        st.button("Analyze Food Plate", type="primary", disabled=True, width="stretch")
        return

    raw_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    # Record upload timestamp and clear old detections whenever a new photo is uploaded.
    if st.session_state.get("image_hash") != file_hash:
        st.session_state["image_hash"] = file_hash
        st.session_state["uploaded_at"] = _current_ist_timestamp()
        st.session_state.pop("detections", None)
        st.session_state.pop("error_message", None)
        st.session_state.pop("not_evaluated", None)
        _clear_masks()

    uploaded_at = st.session_state.get("uploaded_at") or _current_ist_timestamp()

    try:
        processed_image = load_image(raw_bytes)
    except InvalidImageError as exc:
        st.error(str(exc))
        st.button("Analyze Food Plate", type="primary", disabled=True, width="stretch")
        return

    can_analyze = bool(school_name)
    analyze_clicked = st.button(
        "Analyze Food Plate",
        type="primary",
        disabled=not can_analyze,
        width="stretch",
    )

    if not can_analyze:
        st.warning("Enter the school name above to analyze the image.")

    if analyze_clicked and can_analyze:
        st.session_state.pop("error_message", None)
        st.session_state.pop("not_evaluated", None)
        _clear_masks()
        with st.spinner("Identifying food items..."):
            try:
                # The local check comes first, so that photos of people are never sent to the AI service.
                plate_state = check_photo(processed_image) or check_plate(processed_image)
                if plate_state in NOT_EVALUATED:
                    st.session_state.pop("detections", None)
                    st.session_state["not_evaluated"] = NOT_EVALUATED[plate_state]
                else:
                    st.session_state["detections"] = detect_food(processed_image)
                    st.session_state["analysis_id"] = st.session_state.get("analysis_id", 0) + 1
            except DetectionError as exc:
                st.session_state.pop("detections", None)
                st.session_state["error_message"] = str(exc)

    if "error_message" in st.session_state:
        st.error(st.session_state["error_message"])
        st.image(processed_image, caption="Uploaded photo (ready to retry)", width="stretch")
        return

    if "not_evaluated" in st.session_state:
        st.warning(st.session_state["not_evaluated"])
        st.image(processed_image, caption="Uploaded photo (not evaluated)", width="stretch")
        return

    if "detections" not in st.session_state:
        st.image(processed_image, caption=f"Selected plate photo • Uploaded: {uploaded_at}", width="stretch")
        return

    detections = st.session_state["detections"]
    st.markdown(
        '<div class="result-meta">'
        f"<div><strong>School Name:</strong> {html.escape(school_name)}</div>"
        f"<div><strong>Upload Date:</strong> {html.escape(uploaded_at)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if not detections:
        st.warning("No food detected, try a clearer top-down photo.")
        st.image(processed_image, caption="Uploaded photo", width="stretch")
        return

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.markdown(
            '<div class="result-section-heading"><span>Identified Food with Bounded Boxes</span></div>',
            unsafe_allow_html=True,
        )
        annotated_image = draw_boxes(processed_image, detections)
        st.image(annotated_image, width="stretch")
        _render_masks(processed_image, detections)

    with right_col:
        rows = _deduplicated_rows(detections)
        st.markdown(
            '<div class="result-section-heading">'
            "<span>Food Items</span>"
            f'<span class="count-pill">{len(rows)} detected</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(_render_food_table(rows), unsafe_allow_html=True)

    _render_score_section(detections)


if __name__ == "__main__":
    main()
