# ✈️ Flight Delay Prediction System

> **A production-grade machine learning pipeline that predicts U.S. domestic flight delays using only pre-departure information.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Overview

Flight delays cost the U.S. economy **$33 billion per year** (FAA, 2023) and affect millions of passengers. This project builds a complete machine learning pipeline on **538,837 real domestic flight records** from January 2023 to answer two key questions:

| Question | Task | Best Model |
|---|---|---|
| **Will this flight be delayed (≥ 15 min)?** | Binary Classification | Gradient Boosting — 81.1% accuracy |
| **By how many minutes?** | Regression | Random Forest — MAE 19.8 min |

The pipeline uses only information available **before departure** — making predictions actionable in real time.

---

## 📂 Project Structure

```
flight_delay_prediction/
│
├── flight_delay_prediction.ipynb   # Main notebook (all 16 steps)
│
├── models/                         # Saved trained models & encoders
│   ├── classifier.pkl              # Best classification model (tuned GB)
│   ├── regressor.pkl               # Regression model (Random Forest)
│   ├── le_airline.pkl              # Label encoder — airline codes
│   ├── le_origin.pkl               # Label encoder — origin airports
│   ├── le_dest.pkl                 # Label encoder — destination airports
│   └── meta.json                   # Feature list, airline/airport metadata
│
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

> **Note:** The raw dataset (`*.csv`, ~232 MB) and `weather_cache.json` (~8.5 MB) are excluded from the repo via `.gitignore`. See [Getting the Data](#-getting-the-data) below.

---

## 🗃️ Dataset

| Property | Detail |
|---|---|
| **Source** | [BTS On-Time Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ) |
| **Period** | January 2023 |
| **Raw rows** | 538,837 domestic U.S. flights |
| **Clean rows** | 527,197 (after removing cancelled & diverted) |
| **Airlines** | 15 carriers (AA, DL, UA, WN, AS, B6, NK, F9, G4, HA, OO, 9E, MQ, OH, YX) |
| **Airports** | 339 unique U.S. airports |
| **Delay rate** | 21.1% of flights delayed ≥ 15 minutes |

### Getting the Data

1. Go to the [BTS On-Time Performance page](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ)
2. Select year **2023**, month **January**, and download the CSV
3. Place it in the project root as:
   ```
   On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_1.csv
   ```
4. The `weather_cache.json` is auto-generated on first run (fetches from Open-Meteo API — free, no key required)

---

## 🔬 Methodology

### Pipeline Overview

```
Raw BTS CSV (110 cols)
     │
     ▼
 Column Selection & Renaming (24 cols kept)
     │
     ▼
 Data Quality Audit → Missing values, distribution
     │
     ▼
 Data Cleaning
  ├── Remove cancelled & diverted flights
  ├── Drop rows missing dep_delay_min
  └── Cap extreme outliers (> 360 min → 360)
     │
     ▼
 Feature Engineering (21 pre-flight features)
  ├── Time features (dep_hour, weekday, is_weekend, is_peak_hour)
  ├── Route features (distance_miles, distance_group, sched_duration_min)
  ├── Congestion features (dep_congestion, arr_congestion)
  └── Weather features (temp_c, precip_mm, windspeed, weather_severity)
     │
     ▼
 Weather Integration (Open-Meteo Archive API)
  └── Hourly weather merged per airport × date
     │
     ▼
 Exploratory Data Analysis (6 visualization sets)
     │
     ▼
 Model Training
  ├── Classification: Random Forest + Gradient Boosting
  └── Regression: Random Forest + Gradient Boosting
     │
     ▼
 Evaluation & Feature Importance
     │
     ▼
 Hyperparameter Tuning (GridSearchCV, 3-fold CV)
     │
     ▼
 Save Models → models/
     │
     ▼
 Interactive Prediction Widget (ipywidgets)
```

### Features Used

All 21 features are **strictly pre-departure** — no post-flight information leaks in:

| Category | Feature | Description |
|---|---|---|
| **Time** | `month`, `day`, `weekday` | Calendar position |
| **Time** | `dep_hour`, `dep_minute` | Scheduled departure time |
| **Time** | `arr_hour` | Scheduled arrival time |
| **Flags** | `is_weekend` | Saturday or Sunday |
| **Flags** | `is_peak_hour` | 06–09 or 16–20 departure window |
| **Flags** | `is_holiday_adj` | Day adjacent to a federal holiday |
| **Route** | `distance_miles` | Great-circle distance |
| **Route** | `distance_group` | BTS distance bucket (1–11) |
| **Route** | `sched_duration_min` | Scheduled flight duration |
| **Congestion** | `dep_congestion` | Total departures from origin that day |
| **Congestion** | `arr_congestion` | Total arrivals at destination that day |
| **Weather** | `temp_c` | Temperature at origin (°C) |
| **Weather** | `precip_mm` | Precipitation at origin (mm/hr) |
| **Weather** | `windspeed` | Wind speed at origin (km/h) |
| **Weather** | `weather_severity` | WMO severity level (0=clear … 4=thunder/snow) |
| **Categorical** | `airline_enc` | Airline (label-encoded) |
| **Categorical** | `origin_enc` | Origin airport (label-encoded) |
| **Categorical** | `dest_enc` | Destination airport (label-encoded) |

---

## 📊 Results

### Classification — Will the flight be delayed?

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | **75.99%** | 44.19% | **53.03%** | **48.21%** | **74.85%** |
| Gradient Boosting | **81.06%** | **67.75%** | 19.26% | 29.99% | 74.27% |
| Tuned Gradient Boosting *(saved)* | ↑ best | ↑ best | — | — | — |

**Training data:** 421,757 flights (80%) | **Test data:** 105,440 flights (20%) | Stratified split

#### Why these results?

- **Accuracy alone is misleading** here because only 21.1% of flights are actually delayed. A naïve classifier that always predicts "on time" would achieve 78.9% accuracy — so our models genuinely learn signal.
- **Random Forest** catches more true delays (higher Recall 53%) at the cost of more false alarms (lower Precision 44%). Better for passengers who'd rather get an early warning.
- **Gradient Boosting** is very conservative (only fires when highly confident), yielding high Precision (67.75%) but low Recall (19.26%). It misses many delays but is rarely wrong when it does predict one.
- **ROC-AUC ≈ 0.748** for both models means they rank flights correctly ~75% of the time — significantly better than random (0.5).
- The **F1 trade-off** reflects the fundamental difficulty: delay is driven by rare cascading events (weather, mechanical, late aircraft) that aren't fully captured by pre-flight features.

### Regression — By how many minutes?

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **Random Forest** | **19.83** | **38.41** | **0.176** |
| Gradient Boosting | 20.09 | 38.85 | 0.157 |

Trained on delayed flights only (111,076 flights in training set).

#### Why these results?

- **MAE of ~20 minutes** means the model is off by 20 minutes on average — reasonable given the chaotic nature of delay cascades.
- **Low R² (0.18)** is expected and common in operational delay prediction. The delay *magnitude* is highly stochastic: a 15-minute delay vs. a 3-hour delay often comes down to whether the incoming aircraft was on time (information we don't have pre-flight). Pre-flight features explain only ~18% of the variance in delay duration.
- **RMSE > MAE** shows the model struggles with very long delays (60–360 min), which are rare but severe outliers. This is why the BTS itself caps modelling at 360 minutes.
- **Random Forest beats Gradient Boosting on regression** likely because bagging reduces variance on a target with high noise — important when you can't fully explain the residuals.
- Real-world improvement would require real-time aircraft tracking (e.g., knowing the incoming plane is already 45 min late), which is only available at gate check-in, not at booking time.

### Key Insights from EDA

| Finding | Implication |
|---|---|
| Median departure delay is **−2 minutes** (early!) | Most flights run on schedule; outliers dominate the average (12.9 min) |
| **21.1% of flights delayed ≥ 15 min** | Strong class imbalance — need F1/AUC, not accuracy |
| Delay rate spikes after **4 PM** and peaks after **8 PM** | Cascading delays accumulate through the day; first flights of the morning are most reliable |
| **Spirit (NK) and Frontier (F9)** have highest delay rates | Budget carriers operate thinner schedules with less buffer time |
| **Delta (DL) and Alaska (AS)** have lowest delay rates | Larger buffer times and better hub management |
| **High precipitation + wind** correlate with longer delays | Weather severity score is a meaningful engineered feature |
| **dep_congestion** is among the top features | Busy airports create queueing delays even under good weather |

---

## ⚙️ Setup & Quickstart

### Prerequisites

- Python 3.10+
- Jupyter Notebook or JupyterLab

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/flight_delay_prediction.git
cd flight_delay_prediction

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place the BTS dataset CSV in the project root (see Getting the Data above)

# 5. Launch the notebook
jupyter notebook flight_delay_prediction.ipynb
```

### Running Order

The notebook is self-contained and runs top-to-bottom. Each section is clearly numbered (1–16). Estimated runtimes:

| Section | Approximate Time |
|---|---|
| Data Loading | ~30 seconds |
| Weather Fetch (first run) | ~5–10 minutes (then cached) |
| EDA Plots | ~2 minutes |
| Model Training (full data) | ~10–20 minutes |
| GridSearchCV Tuning | ~20–40 minutes |

> **Tip:** Set `SAMPLE = 150_000` in Cell 26 to train on 150k rows (~3 minutes total) for a quick run.

---

## 🏗️ Architecture Decisions

### Why Random Forest + Gradient Boosting?

Both are ensemble tree methods that:
- Handle **mixed feature types** natively (no scaling needed)
- Are robust to **outliers** (important given the delay distribution)
- Provide **feature importances** for interpretability
- Require **no feature normalization** — critical when iterating fast

Neural networks or XGBoost could potentially improve results but would require significantly more tuning and data.

### Why Label Encoding over One-Hot?

339 airports × one-hot = 339 binary columns. This would:
- Dramatically increase training time
- Introduce sparsity that hurts tree-based models
- Make the saved model file much larger

Label encoding (integer) works well because tree models can learn ordinal splits on encoded categoricals when the training data is large enough.

### Why Open-Meteo for Weather?

- **Free** — no API key, no rate limit concerns
- **Historical archive** — provides actual past conditions, not forecasts
- **Granularity** — hourly data at airport coordinates
- **WMO weather codes** — standardized severity classification

---

## 📦 Saved Models

The `models/` directory contains everything needed for inference without retraining:

```python
import joblib, json

classifier = joblib.load('models/classifier.pkl')   # Tuned GradientBoostingClassifier
regressor  = joblib.load('models/regressor.pkl')    # RandomForestRegressor
le_airline = joblib.load('models/le_airline.pkl')
le_origin  = joblib.load('models/le_origin.pkl')
le_dest    = joblib.load('models/le_dest.pkl')

with open('models/meta.json') as f:
    meta = json.load(f)
    # meta['features']  → ordered feature list
    # meta['airlines']  → valid airline codes
    # meta['airports']  → valid airport codes
```

The interactive widget (Section 16 of the notebook) loads these automatically.

---

## 📋 Report & Presentation

- **Full project report:** `BDA_Project_flight_delay_prediction_report.pdf`
- **Presentation slides:** `FlightDelayPrediction.pptx`

---

## 🤝 Acknowledgements

- **Dataset:** U.S. Bureau of Transportation Statistics — [On-Time Performance Database](https://www.transtats.bts.gov/)
- **Weather API:** [Open-Meteo](https://open-meteo.com/) — open-source weather API
- **ML Framework:** [scikit-learn](https://scikit-learn.org/)

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
