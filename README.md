<div align="center">

# 🍛 MidDayMeal-AI

**Upload a school meal plate photo. Get the dishes, their outlines and a plate score.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-dish%20names-4285F4)
![SAM 3](https://img.shields.io/badge/SAM%203-outlines-16A34A)
![Status](https://img.shields.io/badge/status-prototype-orange)

[🚀 Quick start](#-quick-start) · [🔑 Keys](#-add-your-keys) · [🧭 How it works](#-how-it-works) · [📊 Score](#-plate-score) · [🛠️ Help](#️-troubleshooting)

</div>

---

## ✨ Features

| | Feature | Runs on |
|---|---|---|
| 🛡️ | Stops photos with people or heavy blur | Your computer |
| 🔍 | Declines unsuitable plates | Gemini or Groq |
| 🍚 | Names dishes (19-item menu, with Bengali names) | Gemini or Groq |
| ✂️ | Outlines each dish | Your computer (SAM 3) |
| 📊 | Scores the plate, with an editable review table | Your computer |

## 🧭 How it works

```mermaid
flowchart TD
    A[📷 Upload photo] --> B{Person or blur?}
    B -- Yes --> X[🚫 Not evaluated]
    B -- No --> C{Plate check<br/>Gemini / Groq}
    C -- Declined --> X
    C -- Served --> D[🍚 Name and box dishes]
    D --> E[✂️ SAM 3 outlines]
    D --> F[📊 Plate score]
    F --> G[✏️ You review and correct]
```

## 🚀 Quick start

You need **Python 3.13**, an internet connection and at least one of a Gemini or Groq API key. Open a terminal in the project folder.

<details open>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

</details>

<details>
<summary><b>🐧 Linux / 🍎 macOS</b></summary>

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

In the commands below, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

</details>

<details>
<summary><b>✂️ Add SAM 3 dish outlines (optional)</b></summary>

<br>

**NVIDIA GPU on Windows?** Run this first:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
```

**Everyone:**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-sam3.txt
```

SAM 3 downloads about 3.4 GB the first time it outlines a plate. Without a GPU it is much slower.

</details>

## 🔑 Add your keys

Open `.streamlit/secrets.toml` (create it if missing) and fill in:

```toml
GEMINI_API_KEY = ""
GROQ_API_KEY = ""   # optional backup
HF_TOKEN = ""       # only for SAM 3 outlines
```

<details>
<summary><b>Where do I get each key?</b></summary>

| Key | Where |
|---|---|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) |
| `GROQ_API_KEY` | [Groq Console](https://console.groq.com/keys) |
| `HF_TOKEN` | [Hugging Face tokens](https://huggingface.co/settings/tokens), **Read** type |

For SAM 3, also request access on the [facebook/sam3 page](https://huggingface.co/facebook/sam3). Approval is manual.

</details>

> [!CAUTION]
> Never commit or share `secrets.toml`. Uploading it through GitHub's web page can bypass `.gitignore`. If a key leaks, revoke it.

## ▶️ Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

Open <http://localhost:8501>, then:

1. 🏫 Select your school
2. 📤 Upload a JPG or PNG photo
3. 🔘 Click **Analyze Food Plate**
4. ✏️ Untick wrong items or change a food group

## 📸 Photo guide

| ✅ Do | ❌ Avoid |
|---|---|
| One whole plate | Several plates or a cut-off plate |
| Freshly served | Partly eaten or empty |
| Top-down, well lit, in focus | Blur |
| Food only | People, ID cards, names, registers |
| The real plate | Photos of screens or printed pictures |

> [!IMPORTANT]
> Photos that pass the local person and blur check are **sent to Google (Gemini) or Groq**. The local check can miss things, so keep people and personal details out of the frame.

## 📊 Plate score

`Score = w1·P1 + w2·P2 + w3·P3 + w4·P4`

| Part | Measures | Points (out of 100) |
|---|---|---|
| P1 Food diversity | Different items on the plate | 25 each, up to 100 |
| P2 Protein sources | Dal, egg, soya, paneer and others | 70 for one, 100 for two or more |
| P3 Vegetables | Vegetable dishes | 70 for one, 100 for two or more |
| P4 Extras | Fruit, sweet, chutney, papad | 100 if seen, 0 if scheduled but missing |

If no extra is scheduled or seen, P4 is left out and the other weights are rescaled.

🟢 **85+** Good · 🟡 **60 to 84** Needs improvement · 🔴 **below 60** Poor

<details>
<summary><b>⚖️ Change the weights</b></summary>

<br>

Weights are placeholders (0.25 each). Edit the six comparisons in `ahp.py`, then check them:

```powershell
.\.venv\Scripts\python.exe ahp.py
```

</details>

> [!NOTE]
> The score rates visible variety only. It does not measure portions, nutrition or food safety. A person must confirm the result.

## 🛠️ Troubleshooting

<details>
<summary><b>"GEMINI_API_KEY is missing"</b></summary>

Add a Gemini or Groq key to `.streamlit/secrets.toml`, and run the app from the project folder.
</details>

<details>
<summary><b>No "Dish Masks" section</b></summary>

Install `requirements-sam3.txt`, then restart the app.
</details>

<details>
<summary><b>"The SAM 3 model could not be downloaded"</b></summary>

Check `HF_TOKEN`, your access approval for facebook/sam3, your internet and disk space. Then restart the app.
</details>

<details>
<summary><b>Error 429 (quota or rate limit)</b></summary>

Wait a while and try again, or add a Groq key as backup.
</details>

## 🗂️ Project files

<details>
<summary><b>Show files</b></summary>

| File | Purpose |
|---|---|
| `app.py` | The web page and the order of steps |
| `models.py`, `prompts.py` | Gemini and Groq calls, menu and prompts |
| `photo_check.py`, `local_models/` | Local person and blur checks |
| `segmentation.py` | SAM 3 outlines |
| `scoring.py`, `ahp.py` | Plate score and weights |
| `utils.py` | Image loading and drawing |
| `schools.py` | School list |
| `tests/` | Automated tests |

</details>

## 🚧 Known limits

- Prototype: not yet run or tested after adding SAM 3 and the photo checks.
- Accuracy on real school photos has not been measured.
- `tests/test_scoring.py` still targets an older scoring function and is expected to fail.
- SAM 3 has Meta's own licence. Review it before any official rollout.
