# StreamShield AI — Real-Time Toxic Comment & Hate Speech Moderator (NLP Project #17)

> **Assignment Context:** NLP Individual Projects Assignment (Due December 10, 2026) — **Project #17**: *"Real-Time Toxic Comment & Hate Speech Moderator: Build a low-latency multi-label classifier to flag harassment, slurs, and spam in live chat streams."*

---

## 1. Purpose & Real-World Problem Statement

Live chat streams (gaming tournaments, livestreams, educational Q&As, and community forums) generate high-velocity message traffic where harmful behavior—**targeted harassment**, **identity-based hate speech & slurs**, **phishing/scam spam**, and **severe toxicity**—can overwhelm human moderators within seconds.

Traditional moderation tools suffer from three major limitations:
1. **Fragile keyword blocklists** fail against simple adversarial evasions (`y0u @r3 tr@sh`, `r e t a r d`, zero-width Unicode characters, Cyrillic homoglyphs) while triggering false positives on benign slang (`"you killed that boss!"`, `"this beat is sick!"`).
2. **Single-label classifiers** miss overlapping violations (e.g., a comment containing both a targeted personal attack and a slur or phishing URL).
3. **Heavy GPU transformers** introduce 60–250 ms inference latency and require expensive GPU cloud instances.

**StreamShield AI** addresses the assignment with an **adversarial Unicode normalizer**, a **hybrid Word + Character N-gram + Stream-Signal sparse multi-label classifier**, **stateful sliding-window flood detection**, and **Explainable AI (XAI)** in an ASGI WebSocket and REST service. The Streamlit Community Cloud deployment serves the existing interface together with its REST and WebSocket backend.

The current saved evaluation includes 159,571 Jigsaw training comments plus 288 curated project training examples. On the project's 66 curated held-out examples, the recorded micro-F1 is 0.8593. The 500-call benchmark with explanations enabled records a 3.505 ms mean and 5.721 ms P95. Latency depends on the machine and Python/library versions; these figures are measurements, not a guaranteed service-level objective. The held-out score is not a Kaggle validation result and should not be interpreted as performance on a large independent production corpus.

---

## 2. Core Functionality & Architecture

```
Live Chat Message (WebSocket / REST)
   │
   ▼
[1] Adversarial Unicode & Obfuscation Normalizer (`normalizer.py`)
    ├── Strips invisible zero-width chars (\u200b, \ufeff, etc.)
    ├── Maps Cyrillic/Greek homoglyphs -> ASCII
    ├── Decodes leetspeak (@->a, 0->o, 1->i, 3->e, $->s) & inline masking
    ├── Collapses spaced evasion ("r e t a r d" -> "retard") & stretched chars
    └── Extracts 8 stream signals (CAPS ratio, URL/mention counts, obfuscation score)
   │
   ▼
[2] Hybrid Sparse Feature Union (`classifier.py`)
    ├── Word N-grams (1–2, sublinear TF-IDF)
    ├── Character Boundary N-grams (char_wb 3–5, sublinear TF-IDF)
    └── Pragmatic Stream Signals (DictVectorizer)
   │
   ▼
[3] Multi-Label One-vs-Rest Classifier
    ├── Independent probabilities for: harassment | hate_speech_slurs | spam | severe_toxicity
    └── Exact linear feature contributions (feature_value * weight) for XAI
   │
   ▼
[4] Stateful Policy Engine, Flood Detector & Audit DB (`policy.py`)
    ├── 10s per-user sliding window (burst & duplicate copypasta detection)
    ├── Policy routing: ALLOW | FLAG_REVIEW | AUTO_BLOCK
    └── SQLite audit log + Human-in-the-Loop review feedback
```

### Key Features
- **True Bi-Directional WebSocket Stream (`WS /ws/stream`)**: Moderates live messages in real time and broadcasts verdicts, XAI explanations, and rolling KPIs to connected moderator consoles.
- **Built-In Live Stream Simulator**: Test `Mixed Livestream`, `Bot Raid & Spam Flood`, `Adversarial Evasion + Hard Negatives`, and `Clean Community Chat` scenarios at configurable message rates.
- **Explainable AI (XAI) Inspector**: Click any message to view exact multi-label probability bars, obfuscation telemetry, and top positive/negative feature attributions.
- **Publication Time**: Live and recently logged messages show their relative age, with the exact local date and time available on hover.
- **Human-in-the-Loop Review Queue**: Moderators can confirm violations or mark false positives, persisted to SQLite (`data/moderation_audit.db`).
- **Live Threshold Tuner**: Adjust `FLAG_REVIEW` and `AUTO_BLOCK` thresholds per label without restarting the server.

---

## 3. Project Structure

```text
IND-Project/
├── src/streamshield/
│   ├── __init__.py          # Package exports & label definitions
│   ├── normalizer.py        # Unicode, homoglyph, leetspeak & spaced-text normalizer
│   ├── dataset.py           # Disjoint train/test multi-label corpus + hard negatives
│   ├── classifier.py        # Hybrid TF-IDF + OvR LogisticRegression + XAI & benchmarks
│   ├── policy.py            # Sliding-window flood detector, thresholds & SQLite audit
│   ├── simulator.py         # Realistic live chat & raid stream simulator
│   └── server.py            # Starlette + Uvicorn ASGI WebSocket & REST service
├── static/                  # Interactive Real-Time Moderation Studio web UI
├── streamlit_app.py         # Streamlit page using the existing HTML/CSS/JS interface
├── asgi_app.py              # Streamlit ASGI launcher with the REST and WebSocket API
├── scripts/
│   ├── train_model.py       # Trains model & writes models/evaluation_report.json
│   └── generate_report.py   # Generates docs/Project17_Technical_Report.pdf
├── tests/
│   └── test_streamshield.py # Unit, adversarial, REST & WebSocket integration tests
├── Dockerfile               # Production container with pre-trained model & healthcheck
├── requirements.txt
└── README.md
```

---

## 4. Quick Start (Local Development)

### 1. Train & Benchmark the Model
```powershell
python scripts/train_model.py
```
This builds `data/moderation_dataset.jsonl`, trains the multi-label classifier, saves `models/streamshield_model.joblib`, and outputs `models/evaluation_report.json`.

### Optional: Augment Training with the Jigsaw Kaggle Dataset
Download the labeled `train.csv` from the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) after accepting its competition rules, then place it at `data/external/train.csv`. Train with:
```powershell
python scripts/train_model.py --kaggle-csv data/external/train.csv
```
The importer maps `insult` and `threat` to `harassment`, `identity_hate` to `hate_speech_slurs`, and `severe_toxic` to `severe_toxicity`. It does not map Jigsaw's broader `toxic` label to harassment because that label also covers non-targeted abuse. Jigsaw does not label spam, so those spam targets are marked unknown and excluded from spam training; the project's own labeled spam examples remain in use. The reported held-out metrics still use the project's 66 curated test examples, not a Kaggle validation split.

### 2. Generate the Technical PDF Report
```powershell
python scripts/generate_report.py
```
Generates `docs/Project17_Technical_Report.pdf` containing the measured evaluation metrics, architecture overview, and evaluation scope.

### 3. Run the Test Suite
```powershell
python -m unittest discover -s tests -v
```

### 4. Launch the Real-Time Moderation Server
```powershell
uvicorn streamshield.server:app --app-dir src --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to access the **Live Stream Moderation Studio**.

---

## 5. REST & WebSocket API Reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive Real-Time Moderation Studio UI |
| `/ws/stream` | `WS` | Real-time chat stream & simulator control |
| `/api/v1/moderate` | `POST` | Classify a single comment with XAI attributions |
| `/api/v1/moderate/batch` | `POST` | Vectorized batch classification (up to 500 messages) |
| `/api/v1/metrics` | `GET` | Live throughput, P50/P95/P99 latency & action counts |
| `/api/v1/evaluation` | `GET` | Held-out test F1, ROC-AUC & robustness benchmarks |
| `/api/v1/audit` | `GET` | Recent flagged/blocked events from SQLite |
| `/api/v1/audit/{id}/review` | `POST` | Submit human review (`CONFIRMED_VIOLATION` / `FALSE_POSITIVE`) |
| `/api/v1/policy` | `POST` | Update per-label flag/block thresholds live |
| `/api/v1/health` | `GET` | Service health check |

---

## 6. Deployment (Streamlit Community Cloud)

### Option A: Streamlit Community Cloud
The Streamlit deployment keeps the existing HTML/CSS/JavaScript interface and
serves its REST API and WebSocket backend through the same Streamlit ASGI app.
The deployment entry point is `asgi_app.py`; `streamlit_app.py` renders the
interface and `asgi_app.py` adds the existing moderation routes.

1. Push this repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and choose **Create app**.
3. Select this repository and branch, set the app file to `asgi_app.py`,
   then deploy. Use Python 3.12 in **Advanced settings** to match the project's
   tested deployment runtime.
4. For local testing, install `requirements.txt` and run:
   ```powershell
   streamlit run asgi_app.py
   ```

#   R e a l - T i m e - T o x i c - C o m m e n t - H a t e - S p e e c h - M o d e r a t o r .  
 