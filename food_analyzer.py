import os
import base64
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import streamlit as st

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    api_key = st.secrets["GEMINI_API_KEY"]

    
MODEL = "gemini-3.5-flash-lite"

llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key, temperature=0.2)

def analyze_food(image_bytes, mime_type="image/jpeg"):

    image_data = base64.b64encode(image_bytes).decode("utf-8")

    prompt = """
    Analyze this Indian school Mid-Day Meal photograph.

    Identify all visible food items.

    For each food item, provide:

    ### Food Name
    ### Description
    ### Possible Ingredients
    ### Confidence Level

    Also provide an overall description of the meal.

    Mention any items that are difficult to identify.

    Follow these instructions:
    - Identify only visible food items.
    - Do not invent ingredients.
    - Do not include nutritional information.
    - Do not provide calorie estimates.
    - Use simple and clear language.
    - Format the response using Markdown headings and bullet points.
    """

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:{mime_type};base64, {image_data}"}
        ]
    )

    response = llm.invoke([message])

    content = response.content

    # Extract only the text from Gemini's response
    if isinstance(content, list):

        text_parts = []

        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))

        content = "\n".join(text_parts)

    if not content or not isinstance(content, str):
        raise ValueError("Could not extract text from Gemini response.")

    return content