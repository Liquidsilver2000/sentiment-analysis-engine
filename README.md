# Sentiment Analysis Engine

**How much review coverage should be traded for confidence?**

This standalone Streamlit project generates fictional feedback with negation, mixed clauses, neutral text and typographical noise. It compares a negation-aware lexicon baseline with a validation-tuned TF-IDF classifier on unseen phrase families, then routes predictions through two confidence thresholds. True neutral sentiment remains distinct from review abstention.

**Synthetic demonstration only.** No real customer sentiment, operational savings or deployment history are claimed. The app uses no runtime network data, keys, remote fonts or external services.

![Populated sentiment analysis dashboard](assets/screenshots/dashboard.png)


![Analytical workflow](assets/screenshots/02_analytical_workflow.png)

*Analytical workflow: representative analytical results from the application.*
## Guided experiment

1. Keep the default seed **42** and **1,200 reviews / 60 phrase families** corpus.
2. Compare confidence thresholds **0.55** and **0.80**.
3. Inspect coverage, review counts, fixed pre-routing macro F1 and accepted-only macro F1.
4. Filter the explorer by topic, queue, errors, neutral predictions, negation or text search.
5. Use the keyboard-accessible review selector to inspect influential terms and coordinated topic/confusion views.
6. Download every filtered review as CSV and reproducible settings as JSON.
7. Use **Reset to default scenario** to restore data, thresholds, filters and the default misclassified review.

Threshold and explorer changes reuse fixed probabilities. Changing seed or dataset scale explicitly regenerates reviews and refits the train/validation pipeline.

![Default confidence-routing comparison](assets/screenshots/experiment.png)

## Reproducible default findings

Measured with Python 3.11.2, seed 42, 1,200 reviews and selected logistic **C = 2.0**. The family-disjoint split contains **840 train, 180 validation and 180 test reviews**, with nine unseen test phrase families.

| Measure | TF-IDF classifier | Lexicon baseline |
|---|---:|---:|
| Macro F1 before routing | 0.813581 | 0.966983 |
| Accuracy | 81.7% | 96.7% |
| Errors / 180 | 33 | 6 |

| Confidence setting | Accepted | Review | Coverage | Macro F1 before routing | Accepted-only macro F1 | Accepted neutral | Neutral abstained |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · 0.55 | 143 | 37 | 79.4% | 0.813581 | 0.877912 | 53 | 5 |
| B · 0.80 | 51 | 129 | 28.3% | 0.813581 | 1.000000 | 36 | 22 |

Accepted plus review reconciles to all **180 predictions** at both thresholds. Moving from A to B reduces coverage by **51.1 percentage points** and adds **92 reviews** to the queue. Accepted-only macro F1 rises, but that calculation excludes the growing queue; pre-routing macro F1 remains fixed.

One measured poor case is **REV-00021**, “I found the delivery helpful.” Its true label is **positive**, while the model predicts **negative** with **77.0% confidence**. It is accepted as negative at A but routed to **review** at B; the lexicon predicts positive. This illustrates both an unseen-family model error and the value of a stricter threshold.

## Workflow

```mermaid
flowchart LR
    A[Fictional reviews and phrase families] --> B[Family-disjoint train / validation / test]
    B --> C[Train-only TF-IDF vocabulary and IDF]
    C --> D[Validation-selected logistic classifier]
    B --> E[Negation-aware lexicon baseline]
    D --> F[Fixed test probabilities and raw predictions]
    E --> G[Identical-condition baseline evaluation]
    F --> H[Threshold A / B confidence routing]
    F --> I[Topic trends, confusion and influential terms]
    H --> J[Coverage, review queue and accepted-only metrics]
    I --> K[Review selector, filtered CSV and settings JSON]
```

Every workflow tab exposes actual records or calculations: text samples and quality checks, family splits and vocabulary, validation scores and term coefficients, baseline/confusion/routing reconciliation and exports, then scenario changes and a measured model error. See [methodology and metric definitions](docs/methodology.md) and the [field-level data dictionary](docs/data_dictionary.md).

## Run locally

### PowerShell · Windows

From the parent folder containing `sentiment-analysis-engine`:

```powershell
cd sentiment-analysis-engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Bash · Linux / macOS

```bash
cd sentiment-analysis-engine
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The project targets Python 3.11 on Windows and Linux, CPU only. Dependencies are pinned in `requirements.txt`; delivered verification used a fresh isolated Python 3.11.2 installation on Linux.

## Verify

### PowerShell

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

### Bash

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

Delivered verification results:

- Fresh isolated installation and `pip check`: passed; no broken requirements.
- Pytest: **17 passed**, including no family/text leakage, direct negation examples, probability normalization, independent macro-F1 arithmetic, routing reconciliation, neutral/review separation, influence calculations, controls, reset, exports and app smoke tests.
- Ruff: passed.
- Notebook: executed in place from a fresh kernel; its first code cell supports starting in either the project root or `notebooks/`.
- Live Chromium exercise: threshold change, changed-settings message, one-click reset, shared review selection, CSV/JSON downloads and independent read-back passed.
- Review selection and reset: selecting **REV-00032** updates its text and coordinated views; reset restores **REV-00021**.
- CSV read-back: **180 rows, 18 columns and nine unseen test families**; rounded probabilities reconcile to one within export tolerance.
- Case-study dialog: required sections present, scrollable, Escape closes and focus returns to the trigger.
- Layout: no horizontal page overflow at 375, 768, 1024 or 1440 pixels; content stacks on narrow screens and table alternatives are available.
- Final fresh browser console: zero errors and zero warnings; inspected application/data requests returned HTTP 200.
- Windows launch commands are supplied but were not executed on a Windows host.

## Project guide

```text
sentiment-analysis-engine/
├── app.py                              # Streamlit experience and cached orchestration
├── .streamlit/config.toml              # Local dark analytics theme
├── data/
│   ├── generate_data.py                # Deterministic fictional review generator
│   └── __init__.py
├── src/
│   ├── preprocessing.py                # Split views and corpus quality checks
│   ├── model.py                        # Lexicon baseline, TF-IDF model and term influence
│   ├── evaluation.py                   # Metrics, confidence routing, filters and exports
│   ├── visualization.py                # Reusable Plotly topic/confusion/routing figures
│   └── __init__.py
├── notebooks/
│   └── exploratory_analysis.ipynb      # Executed analysis using the same local functions
├── tests/                              # 17 pytest checks
├── docs/
│   ├── methodology.md
│   └── data_dictionary.md
├── assets/screenshots/
│   ├── dashboard.png                   # Genuine live desktop capture
│   └── experiment.png                  # Genuine live guided-experiment capture
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── .gitignore
```

Generated datasets, model artifacts, environments, secrets, caches and notebook checkpoints are ignored. Source generators are part of the project. Licensing is intentionally left to the owner.

## Methodological boundaries

The generator and lexicon share some vocabulary, so baseline performance is not a natural-language deployment estimate. Linear n-gram weights can fail on unseen phrase frames or complex negation. Accepted-only quality excludes the review queue and must be interpreted with coverage. Explorer filters affect only visible rows and exports; global evaluation uses the complete test set. Empty filters produce a helpful empty state rather than fabricated records.
