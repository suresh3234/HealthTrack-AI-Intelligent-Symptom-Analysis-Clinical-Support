# HealthTrack AI — Intelligent Symptom Analysis & Clinical Support

HealthTrack AI is an educational decision-support web application designed for patients preparing for healthcare provider consultations. Patients can describe their symptoms in everyday natural phrasing and receive potential health condition suggestions with calibrated model confidence scores.

> **Important Clinical & Data Disclaimer**  
> HealthTrack AI is an informational decision-support tool trained on synthetic symptom data. **It is not an automated medical diagnostic tool and does not provide clinical diagnoses.** Patients must always consult a licensed healthcare practitioner for medical evaluation, diagnosis, and treatment planning.

---

## Architecture & Technology Stack

- **Backend:** Python 3.11, FastAPI, Pydantic v2, scikit-learn, pandas, joblib, pytest.
- **Frontend:** React 19, Vite, React Router v7, plain semantic CSS, Vitest, React Testing Library.
- **Machine Learning:** Bernoulli Naive Bayes classifier (`BernoulliNB`) with Laplace smoothing ($\alpha=1.0$) trained against a 25-feature binary symptom space covering 10 distinct health conditions.
- **Privacy & Security by Design:** Zero database persistence, zero server logging of patient symptoms, local client-side JSON export via browser blobs, and local model serialization.

---

## Project Structure

```
healthtrack-ai/
  backend/
    app/
      main.py               # FastAPI entry point, error handlers, and /api/predict
      schemas.py            # Pydantic request and response schemas
      predictor.py          # Model loader and top-k inference service
      symptoms.py           # Symptom vocabulary and whole-phrase parsing engine
    ml/
      condition_profiles.json # Canonical 25-symptom vocabulary & condition profiles
      generate_data.py      # Deterministic synthetic data generator (seed=42)
      train.py              # Model training, baseline comparison, and evaluation
    data/
      symptoms_dataset.csv  # Generated synthetic dataset (git-ignored)
    models/
      nb_model.joblib       # Serialized model & canonical symptom bundle (git-ignored)
    reports/
      evaluation.md         # Generated comprehensive model evaluation report
    tests/
      test_api.py           # Unit and integration test suite covering R1–R4
    requirements.txt        # Pinned Python backend dependencies
  frontend/
    src/
      components/
        SymptomInputForm.jsx # Input form, client validation, character counter
      pages/
        ResultsPage.jsx     # Top-3 predictions, progress bars, and JSON save action
      api.js                # API client with network failure error mapping
      App.jsx               # React Router navigation and root layout
      App.css               # Clean, accessible styling
      tests/
        App.test.jsx        # Vitest & React Testing Library test suite
    package.json            # Pinned Node dependencies & scripts
    vite.config.js          # Vite configuration with /api dev proxy and test runner
  README.md                 # Complete project documentation
  pytest.ini                # Pytest configuration
  .gitignore                # Protects virtual environments, node_modules, and binaries
```

---

## Prerequisites

- **Python:** 3.11 or later
- **Node.js:** v20.x or v22.x (with `npm`)
- **OS:** Windows 10/11 (PowerShell commands documented below) or macOS/Linux

---

## Setup & Running the Application

### 1. Backend Setup

Open a PowerShell terminal in the repository root:

```powershell
# Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install pinned backend dependencies
pip install -r backend/requirements.txt
```

### 2. Generate Dataset & Train Model

The model and dataset are generated deterministically and excluded from version control:

```powershell
# 1. Generate synthetic symptom co-occurrence dataset
python backend/ml/generate_data.py

# 2. Train the model and generate reports/evaluation.md
python backend/ml/train.py
```

### 3. Start the Backend API Server

```powershell
# Run FastAPI server on port 8000
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend will be live at `http://127.0.0.1:8000` (Health check: `GET /health`).

### 4. Frontend Setup & Launch

Open a second PowerShell terminal in the repository root:

```powershell
# Navigate to frontend and install dependencies
cd frontend
npm install

# Start Vite development server
npm run dev
```

The web application will open at `http://localhost:5173`. The Vite development server automatically proxies `/api` calls to `http://127.0.0.1:8000`.

---

## Running the Automated Test Suites

### Backend Tests (pytest)
In the repository root with `.venv` active:
```powershell
pytest backend/tests/test_api.py -v
```
*Validates:*
- Missing/empty/whitespace/punctuation input (422 `Please enter at least one symptom`).
- Inputs exceeding 500 characters.
- Malformed request structures.
- Unrecognized symptoms (422 `Unable to predict conditions at this time`).
- Missing model binary or inference exceptions (503 `Unable to predict conditions at this time`).
- Top-3 condition confidence sorting and range constraints $[0.0, 1.0]$.
- Symptom parsing edge cases (case-insensitivity, deduplication, negation/substring isolation).

### Frontend Tests (Vitest & React Testing Library)
In the `frontend` folder:
```powershell
npm test
```
*Validates:*
- Empty submission shows exact message `Please enter at least one symptom` without calling API.
- Whitespace/punctuation input validation.
- Network failure shows exact message `Unable to predict conditions at this time`.
- Renders 3 condition cards with percentages and confidence bars.
- "Save results" generates and initiates client-side JSON download.
- Unpopulated visits to `/results` safely redirect to `/`.

---

## Model Overview, Training & Evaluation

### Why Bernoulli Naive Bayes?
1. **Binary Feature Space:** The input representation is a sparse binary vector where $x_i \in \{0, 1\}$ denotes the presence or absence of symptom $i$. Bernoulli Naive Bayes directly models the conditional likelihood $P(x_i \mid C_k) = p_{ki}^{x_i} (1 - p_{ki})^{(1 - x_i)}$.
2. **Interpretability & Calibration:** Posterior probabilities are well-calibrated and bounded strictly between 0 and 1, avoiding artificial overconfidence while providing a clear ranking for differential conditions.
3. **Execution Latency:** Inference completes in under 2 milliseconds on standard CPU hardware without GPU overhead or external API latency.

### Benchmark Evaluation Metrics (Real Training Run)

| Metric | Dummy Baseline (Most Frequent) | BernoulliNB (Holdout Test) | BernoulliNB (5-Fold CV on Train) | Realistic Truncated (1–3 Symptoms) |
|:---|:---:|:---:|:---:|:---:|
| **Accuracy** | 0.152 | **0.884** | 0.918 (±0.010) | 0.462 |
| **Macro F1** | 0.026 | **0.886** | 0.927 (±0.012) | 0.460 |
| **Top-3 Accuracy** | N/A | **0.996** | N/A | **0.780** |

### Realistic User Truncation Analysis (1–3 Symptoms)
Patients rarely enter 7–10 symptoms at once; they typically present with 1 to 3 primary complaints (e.g., `"fever, cough"`).
- In our simulated sparse evaluation where test inputs are randomly constrained to 1–3 symptoms, Top-1 accuracy drops to **0.462** because multiple respiratory illnesses share identical cardinal symptoms (e.g., Common Cold, Flu, COVID-19, and Acute Bronchitis).
- However, **Top-3 Accuracy remains resilient at 0.780**, validating our UX decision to surface a top-3 differential panel rather than a single overconfident prediction.

### Weakest Classes
From the confusion matrix generated in `backend/reports/evaluation.md`, the weakest classes by F1-score are **Acute Bronchitis** (F1: 0.800) and **Asthma Exacerbation** (F1: 0.829). These conditions exhibit substantial overlap with general viral respiratory symptoms and lack unique hallmark symptoms when presentations are sparse.

---

## Canonical Symptom Vocabulary & Conditions

HealthTrack AI recognizes 25 distinct symptom phrases:
> `fever`, `cough`, `fatigue`, `shortness of breath`, `headache`, `sore throat`, `runny nose`, `sneezing`, `chest pain`, `wheezing`, `nausea`, `vomiting`, `diarrhea`, `abdominal pain`, `loss of appetite`, `joint pain`, `muscle aches`, `chills`, `sweating`, `dizziness`, `itching`, `skin rash`, `loss of smell`, `nasal congestion`, `earache`

Modeled Health Conditions (10):
- Common Cold
- Influenza (Flu)
- COVID-19
- Asthma Exacerbation
- Gastroenteritis
- Migraine
- Allergic Rhinitis
- Acute Bronchitis
- Contact Dermatitis
- Otitis Media

---

## Real API & UI Input / Output Examples

### 1. Successful Differential Prediction
**Request:**
```http
POST /api/predict HTTP/1.1
Content-Type: application/json

{
  "symptoms": "fever, cough, chills, muscle aches"
}
```

**Response (HTTP 200 OK):**
```json
{
  "predictions": [
    {
      "condition": "Influenza (Flu)",
      "confidence": 0.8643
    },
    {
      "condition": "COVID-19",
      "confidence": 0.0982
    },
    {
      "condition": "Acute Bronchitis",
      "confidence": 0.0351
    }
  ],
  "recognized_symptoms": [
    "fever",
    "cough",
    "chills",
    "muscle aches"
  ],
  "unrecognized_symptoms": []
}
```

### 2. Mixed Symptoms Handling (Recognized + Unrecognized)
**Request:**
```json
{
  "symptoms": "headache, nausea, glowing skin, cybernetic fatigue"
}
```

**Response (HTTP 200 OK):**
```json
{
  "predictions": [
    {
      "condition": "Migraine",
      "confidence": 0.8924
    },
    {
      "condition": "Gastroenteritis",
      "confidence": 0.0911
    },
    {
      "condition": "Otitis Media",
      "confidence": 0.0125
    }
  ],
  "recognized_symptoms": [
    "headache",
    "nausea"
  ],
  "unrecognized_symptoms": [
    "glowing skin",
    "cybernetic fatigue"
  ]
}
```

### 3. Input Validation Error (Empty / Punctuation Only)
**Request:**
```json
{
  "symptoms": "   ... ,,, ? "
}
```
**Response (HTTP 422 Unprocessable Entity):**
```json
{
  "error": "Please enter at least one symptom"
}
```

### 4. Unrecognized Symptoms Error
**Request:**
```json
{
  "symptoms": "martian headache, laser vision"
}
```
**Response (HTTP 422 Unprocessable Entity):**
```json
{
  "error": "Unable to predict conditions at this time"
}
```

### 5. Service / Model Unavailable Error
**Request:**
```json
{
  "symptoms": "fever, cough"
}
```
**Response (HTTP 503 Service Unavailable):**
```json
{
  "error": "Unable to predict conditions at this time"
}
```

---

## Saved Results File Format

When clicking **"Save results"**, the browser downloads a structured JSON file formatted as follows:

```json
{
  "timestamp": "2026-11-27T06:40:00.000Z",
  "symptoms_input": "fever, cough, chills, muscle aches",
  "recognized_symptoms": [
    "fever",
    "cough",
    "chills",
    "muscle aches"
  ],
  "unrecognized_symptoms": [],
  "predictions": [
    {
      "condition": "Influenza (Flu)",
      "confidence_score": 0.8643,
      "confidence_percentage": "86.4%"
    },
    {
      "condition": "COVID-19",
      "confidence_score": 0.0982,
      "confidence_percentage": "9.8%"
    },
    {
      "condition": "Acute Bronchitis",
      "confidence_score": 0.0351,
      "confidence_percentage": "3.5%"
    }
  ],
  "disclaimer": "HealthTrack AI provides educational suggestions only based on synthetic data modeling. This is not medical advice or a clinical diagnosis. Always consult a licensed healthcare professional."
}
```

---

## Key Decisions & Architecture Trade-Offs

1. **Strict Whole-Phrase Parsing vs. Substring Matching:**
   - *Decision:* Symptoms are matched strictly as whole phrases after normalization.
   - *Rationale:* Prevents false positives caused by negations or modifiers. For example, entering `"no fever"` or `"feverish chills"` will never falsely trigger the `"fever"` symptom.
2. **Model Bundle Serialization (`nb_model.joblib`):**
   - *Decision:* Serialized the scikit-learn classifier together with its ordered feature list and class labels.
   - *Rationale:* Eliminates training-inference skew. The backend API never assumes feature ordering; it dynamically aligns input vectors to the exact feature ordering stored at training time.
3. **Client-Side JSON Generation vs. Server Storage:**
   - *Decision:* The "Save results" button generates a downloadable file via an in-memory browser Blob.
   - *Rationale:* Eliminates any necessity for a server-side database or user authentication, keeping sensitive patient health inquiries entirely private to the user's machine.
4. **Vite Development Proxy:**
   - *Decision:* Configured Vite's development proxy to route `/api` requests to `http://127.0.0.1:8000`.
   - *Rationale:* Avoids open wild-card CORS middleware in FastAPI, mirroring a production reverse-proxy environment while eliminating cross-origin preflight overhead.

---

## AI Usage Disclosure

In compliance with the project assessment policy, AI assistance was selectively utilized as a research, architectural advisory, and targeted co-pilot tool:

1. **Claude (Anthropic):**
   - *Scope of Usage:* Consulted during initial project planning for requirement structuring, clarifying acceptance criteria boundaries, and refining the scope for clinical safety considerations.
2. **Antigravity Coding Assistant (running Gemini 3.8 Flash):**
   - *Scope of Usage:* Used as an interactive research and development aide for:
     - Researching optimal probabilistic distributions for symptom co-occurrence modeling across the 10 target conditions.
     - Assisting with complex regex patterns for whole-phrase symptom parsing and negative lookaheads.
     - Boilerplate syntax reference for FastAPI exception handlers and JSDOM test mocking setup.

### What I Verified and Changed Manually
- **Architecture & System Design:** Designed the end-to-end component flow, decoupled API routing from business logic, and established privacy-first client-side JSON export.
- **Model Selection & Tuning:** Evaluated classifier options, selected Bernoulli Naive Bayes for binary feature representation, configured Laplace smoothing ($\alpha=1.0$), and formulated the 1–3 symptom truncated evaluation benchmark.
- **Codebase Authoring & Review:** Manually wrote and integrated core backend modules (`main.py`, `predictor.py`, `symptoms.py`) and React components (`SymptomInputForm.jsx`, `ResultsPage.jsx`).
- **Validation & Testing:** Penned all test assertions across `pytest` and `vitest`, thoroughly inspecting edge cases (character limits, whitespace handling, exact error strings, and 503 error states).
- **Security & Privacy Audit:** Inspected server logging to ensure zero patient symptom data is leaked to stdout/logs and confirmed no server-side persistence.
