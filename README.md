# ⚡ TransfoCare AI — Transformer DGA Diagnostic & Decision-Support System

[![Live App](https://img.shields.io/badge/Live%20Demo-transfocare--ai.streamlit.app-0F766E?logo=streamlit&logoColor=white)](https://transfocare-ai.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-0F766E)](https://xgboost.readthedocs.io/)
[![Standards](https://img.shields.io/badge/Standards-IEEE%20C57.104%20%7C%20IEC%2060599%20%7C%20Duval%201-1E293B)](#standards--domain-rules)
[![Tests](https://img.shields.io/badge/Tests-27%20Passing-16A34A)](#testing)

> [!TIP]
> ### 🌐 Live Web App: [https://transfocare-ai.streamlit.app](https://transfocare-ai.streamlit.app)
> [![Open Live App](https://img.shields.io/badge/LAUNCH%20LIVE%20APP-%20transfocare--ai.streamlit.app-0F766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://transfocare-ai.streamlit.app)

**TransfoCare AI** is a Dissolved Gas Analysis (DGA) decision-support application for power transformers. It combines an **XGBoost** multi-class fault classifier with classical engineering standards (**IEEE C57.104-2008**, **Duval Triangle 1**, and **IEC 60599 gas ratios**) behind a safety **Trust Gate** so engineers get transparent, explainable diagnostics rather than black-box guesses.

> **Decision Support Only:** TransfoCare AI is not validated on live field data. A qualified electrical engineer must verify results before taking maintenance or outage actions.

---

## 🧭 Diagnostic Pipeline

```mermaid
flowchart LR
    A["CSV / Excel Upload<br/>or Manual 5-Gas Input"] --> B["clean_history()<br/>Schema & Value Validation"]
    B --> C["IEEE C57.104<br/>Health Index & Trend"]
    B --> D["Feature Engineering<br/>log, %, & Gas Ratios"]
    D --> E["XGBoost Classifier<br/>+ SHAP Contributions"]
    B --> F["Duval Triangle 1<br/>& IEC 60599 Ratios"]
    C --> G{"Normal Limits &<br/>No Rising Gases?"}
    G -- "Yes" --> H["No Fault Indicated<br/>(Fault AI: Standby)"]
    G -- "No" --> I{"Trust Gate:<br/>AI == Duval?"}
    E --> I
    F --> I
    I -- "AGREE" --> J["Confirmed Fault Class<br/>+ Actionable Steps"]
    I -- "REVIEW" --> K["Engineer Review Required<br/>(Methods Disagree)"]
    H --> L["Interactive Dashboard<br/>& 1-Page Visual PDF Report"]
    J --> L
    K --> L
```

---

## ✨ Key Features

- **Flexible Input & Validation**: Upload single-unit or multi-transformer fleet histories (`.csv` or `.xlsx`), or enter a 5-gas sample (`H₂`, `CH₄`, `C₂H₆`, `C₂H₄`, `C₂H₂` in ppm) directly in the UI. Invalid dates, negative/NaN values, duplicates, and missing columns are caught cleanly by `clean_history()`.
- **Blended Health Index (0–100)**: Combines `55%` worst-gas score + `45%` average across all 5 gases against IEEE C57.104-2008 Condition 1–4 limits (`Good`, `Fair`, `Poor`, `Critical`).
- **Early-Warning Trend & Countdown**: Fits a linear rate-of-rise (ppm/month) on multi-date histories (`trend()`) and estimates `weeks_to_critical` before a rising gas crosses its IEEE critical limit.
- **Interactive Duval Triangle 1**: Plots the transformer's operating point over shaded `PD`, `T1/T2`, `T3`, `D1`, `D2`, and `DT` fault zones.
- **Trust Gate & Cross-Check**: Automatically diagnoses a fault only when XGBoost and Duval Triangle 1 agree (`AGREE`); otherwise flags `REVIEW` and displays IEC 60599 ratios alongside **XGBoost SHAP feature contributions**.
- **Fleet Urgency Ranking**: Ranks multi-transformer datasets by worst condition status, rising gases, and lowest Health Index.
- **1-Page Visual PDF Report**: Exports a single-page A4 diagnostic report (`report_pdf.py`) with executive KPI cards, numbered actionable recommendations, embedded gas-limit and Duval Triangle charts, and full measurements/ratios.

---

## 🧠 Fault Classes & Domain Standards

| Code | Fault Type | Typical Indicators |
| :--- | :--- | :--- |
| **`PD`** | Partial discharge | High `H₂` and `CH₄` (`CH₄ ≥ 98%` in Duval Triangle 1) |
| **`D1`** | Low-energy discharge | Elevated `C₂H₂` with low `C₂H₄` (`C₂H₂ ≥ 13%`, `C₂H₄ < 23%`) |
| **`D2`** | High-energy arcing | High `C₂H₂` and `C₂H₄` |
| **`T1/T2`** | Overheating below 700 °C | Elevated `CH₄` and `C₂H₆`, low `C₂H₂` (`< 4%`) |
| **`T3`** | Overheating above 700 °C | Dominant `C₂H₄` (`≥ 50%`), `C₂H₂ < 15%` |
| **`DT`** | Mixed thermal + discharge | Intermediate Duval Triangle zone (triggers `REVIEW`) |

---

## 📊 Model & Benchmark Accuracy

Trained in [train.py](train.py) on `data/data.xlsx` after removing `210` rows overlapping with the `data/tc10.xlsx` benchmark and deduplicating (`911` training rows, `228` unseen test rows, `113` IEC TC 10 rows). Results from [metrics.json](metrics.json):

| Method | Unseen Test (`228` cases) | IEC TC 10 (`113` cases) | Notes |
| :--- | :---: | :---: | :--- |
| **XGBoost** | **87.3%** (F1: 0.854) | 78.8% (F1: 0.770) | 5-fold CV: `83.3%` — deployed in `model.joblib` |
| **RandomForest** | 85.5% (F1: 0.821) | 77.9% (F1: 0.753) | 5-fold CV: `83.8%` |
| **Duval Triangle 1** | 44.7% (`22` ND/DT) | **88.5%** (`1` ND/DT) | Outperforms standalone ML on IEC TC 10 |
| **IEC 60599 Ratios** | 28.9% (`100` ND) | 52.2% (`21` ND) | High undetermined (`ND`) rate |

**Trust Gate Performance (`XGBoost == Duval`):**
- **Unseen Test**: Agree on `112 / 228` cases — **`98 / 112` (`87.5%`)** correct when they agree.
- **IEC TC 10**: Agree on `90 / 113` cases — **`84 / 90` (`93.3%`)** correct when they agree.

*(Mixed `DT` or undetermined `ND` outputs from Duval/IEC are counted as incorrect in the benchmark table.)*

---

## 🚀 Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/poojanjariwala/TransfoCare-AI.git
cd TransfoCare-AI

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
pip install fpdf matplotlib
```

### 2. Run Tests, Train, & Launch
```bash
# Run all 27 unit & Streamlit AppTest integration tests
pytest tests.py

# (Optional) Retrain XGBoost & regenerate model.joblib + metrics.json
python train.py

# Launch the web dashboard (opens at http://localhost:8501)
streamlit run app.py
```

---

## 📁 Project Structure

```text
TransfoCare-AI/
├── app.py                   # Streamlit dashboard (Diagnosis, Fleet ranking, Model accuracy)
├── dga.py                   # Core rules: features, Duval, IEC ratios, Health Index, trend, Trust Gate
├── report_pdf.py            # 1-page visual A4 PDF diagnostic report generator (FPDF + Matplotlib)
├── train.py                 # Leak-free data prep, XGBoost/RF training, benchmark evaluation
├── tests.py                 # 27 pytest unit & Streamlit AppTest integration tests
├── model.joblib             # Pre-trained XGBoost fault classifier
├── metrics.json             # Evaluation metrics & confusion matrices
├── requirements.txt         # Core Python package versions
├── .streamlit/config.toml   # Light precision-engineering UI theme
├── data/
│   ├── data.xlsx            # Training/test DGA dataset
│   └── tc10.xlsx            # IEC TC 10 benchmark dataset
├── demo_samples/            # 8 ready-to-upload .xlsx test scenarios + expected_outcomes.xlsx
├── sample.csv               # Single-transformer time-series sample
├── fleet_sample.csv         # Multi-transformer fleet sample
└── bad_sample.csv           # Malformed sample for testing error handling
```

---

## 🧪 Demo Scenarios (`demo_samples/`)

Upload any file from `demo_samples/` in the web UI and compare against [demo_samples/expected_outcomes.xlsx](demo_samples/expected_outcomes.xlsx):

- `01_healthy_unit.xlsx` — Healthy unit (`Good`, AI `Standby`)
- `02_partial_discharge_pd.xlsx` — Partial discharge (`PD`)
- `03_low_energy_discharge_d1.xlsx` — Low-energy discharge (`D1`)
- `04_high_energy_arcing_d2.xlsx` — High-energy arcing (`D2`, `Critical`)
- `05_thermal_low_t1_t2.xlsx` — Overheating below 700 °C (`T1/T2`)
- `06_thermal_high_t3.xlsx` — Overheating above 700 °C (`T3`)
- `07_rising_early_warning.xlsx` — Multi-month rising gas trend & `weeks_to_critical`
- `08_fleet_multi_transformer.xlsx` — Multi-transformer fleet ranking (`TR-A`, `TR-B`, `TR-C`)

---

## ⚠️ Known Limits & Engineering Notes

- **Gas limits** follow **IEEE C57.104-2008**; verify against the latest edition before field deployment.
- **Health Index weights, trend thresholds** (`> 10%`/month and `> 0.5x` Condition 1 limit), and the **Trust Gate** are team-designed decision-support rules.
- **No "Normal" AI class**: The XGBoost model was trained exclusively on faulted samples; units within Condition 1 limits with no rising gases are reported as `No fault indicated` without invoking the fault classifier.
- **Dataset sources**: Derived from public DGA datasets (`github.com/alan-456/transformer-fault-dataset` and `github.com/fedebenelli/DGANN`). Verify usage terms before commercial use.
