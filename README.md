# MidDayMeal-AI

Names the dishes on a Mid-Day Meal plate (Gemini, optional Groq backup), checks the photo first, outlines the dishes with SAM 3 and scores the plate.

## Setup (Windows PowerShell, Python 3.13)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-sam3.txt
```

With an NVIDIA GPU, run this before the last command:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
```

## Keys

1. Request access at https://huggingface.co/facebook/sam3 (approved by hand).
2. Create a **Read** token at https://huggingface.co/settings/tokens.
3. Fill in `.streamlit/secrets.toml`. Git ignores this file.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

SAM 3 (about 3.4 GB) downloads the first time a plate is outlined. It runs on your computer, so the token is used only for the download.

## Photo checks

Photos with a person or heavy blur are stopped on your computer. Other photos go to Gemini (or Groq), which declines personal information, screens, several plates, cropped, eaten and empty plates.
