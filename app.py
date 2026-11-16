import streamlit as st
from food_analyzer import analyze_food

st.set_page_config(page_title="MidDayMeal AI", layout="wide")

st.title("MidDayMeal AI")

st.subheader("Indian School Mid-Day Meal Recognition System")

st.write(
    "Upload a photograph of a school meal to identify "
    "the food items and their possible ingredients."
)

st.divider()

uploaded_file = st.file_uploader("Upload a meal photograph",type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    st.image(
        image_bytes,
        caption="Uploaded Meal",
        use_container_width=True
    )

    if st.button("Analyze Meal", type="primary"):

        try:
            with st.spinner("Analyzing the meal..."):

                result = analyze_food(image_bytes, uploaded_file.type)

            st.success("Analysis completed!")

            st.divider()

            st.header("Food Analysis")

            st.markdown(result)

        except Exception as e:

            st.error(f"Analysis failed: {e}")

            st.info(
                "Please check your API key, internet "
                "connection and model availability."
            )

st.divider()

st.caption("MidDayMeal AI")