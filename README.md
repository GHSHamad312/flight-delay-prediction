<div align="center">

<br/>

# ✈️ Flight Delay Prediction System

### *Predicting U.S. domestic flight delays using machine learning — before the plane even leaves the gate.*

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)

<br/>

| 🗃️ Dataset | ✈️ Flights | 🏆 Best Classifier | 📉 Best Regressor |
|:---:|:---:|:---:|:---:|
| BTS On-Time Performance, Jan 2023 | **538,837** domestic U.S. flights | **81.1% accuracy** (Gradient Boosting) | **MAE 19.8 min** (Random Forest) |

<br/>

</div>

---

## 🧭 Table of Contents

- [📌 Overview](#-overview)
- [📂 Project Structure](#-project-structure)
- [🗃️ Dataset](#️-dataset)
- [🔬 Methodology](#-methodology)
- [📊 Results & Analysis](#-results--analysis)
- [💡 Key EDA Insights](#-key-eda-insights)
- [⚙️ Setup & Quickstart](#️-setup--quickstart)
- [🏗️ Architecture Decisions](#️-architecture-decisions)
- [📦 Using the Saved Models](#-using-the-saved-models)
- [📋 Report & Presentation](#-report--presentation)
- [🤝 Acknowledgements](#-acknowledgements)

---

## 📌 Overview

> Flight delays cost the U.S. economy **$33 billion per year** (FAA, 2023) and affect millions of passengers. This project builds a complete, end-to-end machine learning pipeline to answer two actionable questions — using only information available **before departure**.

<br/>

<div align="center">

```
┌─────────────────────────────────────────────────┐
│                                                 │
│   🔮  Will this flight be delayed ≥ 15 min?    │  ← Binary Classification
│                                                 │
│   ⏱️  If so, by how many minutes?              │  ← Regression
│                                                 │
└─────────────────────────────────────────────────┘
```

</div>

<br/>

Both models use exclusively **pre-flight features** — no post-departure data leaks in. This makes predictions actionable at booking time or gate check-in.

---

## 📂 Project Structure

```
flight_delay_prediction/
│
├── 📓 flight_delay_prediction.ipynb    ← Main notebook (16 self-contained sections)
│
├── 📁 models/                          ← Saved models & encoders (inference-ready)
│   ├── classifier.pkl                  ← Tuned GradientBoostingClassifier
│   ├── regressor.pkl                   ← RandomForestRegressor
│   ├── le_airline.pkl                  ← LabelEncoder for airline codes
│   ├── le_origin.pkl                   ← LabelEncoder for origin airports
│   ├── le_dest.pkl                     ← LabelEncoder for destination airports
│   └── meta.json                       ← Feature list, airport coords, airline names
│
├── 📄 BDA_Project_flight_delay_prediction_report.pdf
├── 📊 FlightDelayPrediction.pptx
├── 📋 requirements.txt
├── ⚖️  LICENSE
├── 🚫 .gitignore
└── 📖 README.md
```

> **ℹ️ Note:** The raw dataset (`*.csv`, ~232 MB) and `weather_cache.json` (~8.5 MB) are excluded via `.gitignore`. See [Getting the Data](#-getting-the-data) below.

---

## 🗃️ Dataset

<div align="center">

| Property | Value |
|:---|:---|
| **Source** | [BTS On-Time Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ) |
| **Period** | January 2023 |
| **Raw records** | 538,837 domestic U.S. flights |
| **After cleaning** | 527,197 flights (removed cancelled & diverted) |
| **Airlines** | 15 carriers |
| **Airports** | 339 unique U.S. airports |
| **Delay rate** | **21.1%** of flights delayed ≥ 15 minutes |
| **Delay target (regression)** | Capped at 360 min (0.31% of flights were beyond 6 hours) |

</div>

<details>
<summary><b>✈️ Airlines Covered (click to expand)</b></summary>
<br/>

| Code | Airline | Code | Airline | Code | Airline |
|:---:|:---|:---:|:---|:---:|:---|
| AA | American | DL | Delta | UA | United |
| WN | Southwest | AS | Alaska | B6 | JetBlue |
| NK | Spirit | F9 | Frontier | G4 | Allegiant |
| HA | Hawaiian | OO | SkyWest | 9E | Endeavor |
| MQ | Envoy | OH | PSA | YX | Republic |

</details>

<br/>

### 📥 Getting the Data

```bash
# 1. Go to the BTS On-Time Performance page:
#    https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ
# 2. Select Year: 2023, Month: January → Download CSV
# 3. Place it in the project root:
mv ~/Downloads/*.csv ./On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_1.csv

# Weather cache is auto-generated on first run (Open-Meteo API — free, no key needed)
```

---

## 🔬 Methodology

### Pipeline at a Glance

```
📥  Raw BTS CSV  (110 cols, 538,837 rows)
         │
         ▼
📋  Column Selection & Renaming  →  24 meaningful columns kept
         │
         ▼
🔍  Data Quality Audit  →  missing values, dtype inspection, target distribution
         │
         ▼
🧹  Data Cleaning
     ├── Remove cancelled & diverted flights
     ├── Drop rows with missing dep_delay_min
     └── Cap outliers: delays > 360 min → 360 min
         │
         ▼
🛠️  Feature Engineering  →  21 pre-flight features
     ├── Time  (dep_hour, weekday, is_weekend, is_peak_hour, is_holiday_adj)
     ├── Route (distance_miles, distance_group, sched_duration_min)
     └── Airport congestion (dep_congestion, arr_congestion)
         │
         ▼
🌦️  Weather Integration  →  Open-Meteo Archive API (hourly, per airport)
     └── temp_c, precip_mm, windspeed, weather_severity
         │
         ▼
📊  Exploratory Data Analysis  →  6 visualization sets
         │
         ▼
🤖  Model Training
     ├── Classification: Random Forest + Gradient Boosting
     └── Regression:     Random Forest + Gradient Boosting
         │
         ▼
📈  Evaluation → Accuracy, Precision, Recall, F1, ROC-AUC / MAE, RMSE, R²
         │
         ▼
🔧  Hyperparameter Tuning  →  GridSearchCV (3-fold stratified CV, F1-optimised)
         │
         ▼
💾  Save Models  →  models/  (classifier.pkl, regressor.pkl, encoders)
         │
         ▼
🎛️  Interactive Prediction Widget  (ipywidgets)
```

<br/>

### 🧩 Features Used

> All 21 features are **strictly pre-departure** — no post-flight information leaks in.

<details>
<summary><b>📋 Full Feature Table (click to expand)</b></summary>
<br/>

| # | Category | Feature | Description |
|:---:|:---:|:---|:---|
| 1 | ⏰ Time | `month` | Month number (1 = January) |
| 2 | ⏰ Time | `day` | Day of month |
| 3 | ⏰ Time | `weekday` | Day of week (1 = Mon … 7 = Sun) |
| 4 | ⏰ Time | `dep_hour` | Scheduled departure hour |
| 5 | ⏰ Time | `dep_minute` | Scheduled departure minute |
| 6 | ⏰ Time | `arr_hour` | Scheduled arrival hour |
| 7 | 🚩 Flag | `is_weekend` | 1 if Saturday or Sunday |
| 8 | 🚩 Flag | `is_peak_hour` | 1 if departure in 06–09 or 16–20 window |
| 9 | 🚩 Flag | `is_holiday_adj` | 1 if adjacent to a U.S. federal holiday |
| 10 | 🗺️ Route | `distance_miles` | Great-circle distance (miles) |
| 11 | 🗺️ Route | `distance_group` | BTS distance bucket (1–11) |
| 12 | 🗺️ Route | `sched_duration_min` | Scheduled flight duration (minutes) |
| 13 | 🏙️ Congestion | `dep_congestion` | Total departures from origin airport that day |
| 14 | 🏙️ Congestion | `arr_congestion` | Total arrivals at destination airport that day |
| 15 | 🌦️ Weather | `temp_c` | Temperature at origin airport (°C) |
| 16 | 🌦️ Weather | `precip_mm` | Hourly precipitation at origin (mm) |
| 17 | 🌦️ Weather | `windspeed` | Wind speed at origin (km/h) |
| 18 | 🌦️ Weather | `weather_severity` | WMO severity: 0=Clear, 1=Fog, 2=Rain, 3=Snow, 4=Thunder |
| 19 | 🏷️ Categorical | `airline_enc` | Airline (label-encoded integer) |
| 20 | 🏷️ Categorical | `origin_enc` | Origin airport (label-encoded integer) |
| 21 | 🏷️ Categorical | `dest_enc` | Destination airport (label-encoded integer) |

</details>

---

## 📊 Results & Analysis

### 🎯 Classification — *Will the flight be delayed?*

<div align="center">

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Random Forest | 75.99% | 44.19% | **53.03%** | **48.21%** | **74.85%** |
| Gradient Boosting | **81.06%** | **67.75%** | 19.26% | 29.99% | 74.27% |
| ⭐ Tuned Gradient Boosting *(saved)* | ↑ best | ↑ best | — | — | — |

*Train: 421,757 flights · Test: 105,440 flights · 80/20 stratified split*

</div>

<br/>

<details>
<summary><b>🔍 Why do the classification numbers look like this? (click to read)</b></summary>
<br/>

**Accuracy is deceptive here.** Only 21.1% of flights are actually delayed, so a naïve classifier that always predicts *"on time"* would still achieve **78.9% accuracy** — without learning anything. Our models genuinely learn signal above that baseline.

**The precision–recall trade-off:**

- **Random Forest** catches more true delays (Recall 53%) at the cost of more false alarms (Precision 44%). This profile is better for *passengers* — you'd rather get a warning that turns out to be unnecessary than miss a real delay.
- **Gradient Boosting** fires only when highly confident (Precision 67.75%) but misses most delays (Recall 19.26%). Better for *airlines* that want high-confidence alerts and can tolerate misses.

**ROC-AUC ≈ 0.748** for both models means they correctly rank a randomly picked delayed flight above a randomly picked on-time flight ~75% of the time — significantly better than random (0.50).

**Why isn't F1 higher?** Delay is fundamentally driven by *cascading* events — a late inbound aircraft, a gate conflict, a crew timing out — that are invisible from pre-flight data. The theoretical ceiling for pre-flight-only classification is estimated around 80–85% ROC-AUC in the literature.

</details>

<br/>

### 📉 Regression — *By how many minutes?*

<div align="center">

| Model | MAE (min) | RMSE (min) | R² |
|:---|:---:|:---:|:---:|
| ⭐ **Random Forest** | **19.83** | **38.41** | **0.176** |
| Gradient Boosting | 20.09 | 38.85 | 0.157 |

*Trained on delayed flights only · 111,076 training samples*

</div>

<br/>

<details>
<summary><b>🔍 Why do the regression numbers look like this? (click to read)</b></summary>
<br/>

**MAE of ~20 minutes** is a reasonable operational result. On average, the model's delay estimate is off by 20 minutes — useful for planning but not precise enough for real-time gate operations.

**Why is R² only 0.18?** This is expected and consistent with published research on pre-flight delay prediction. The *magnitude* of a delay is highly stochastic:

- A 15-minute delay vs. a 3-hour delay often comes down to whether the **incoming aircraft** was on time — information only available at gate check-in, not before departure.
- Very long delays (60–360 min) are rare but dominate RMSE; the model underestimates them because there are too few training examples in that range.

**Why does Random Forest beat Gradient Boosting on regression?** Bagging (Random Forest) reduces variance, which is crucial when the target has high noise. Gradient Boosting can overfit to the noisy training residuals in this setting.

**Real-world improvement path:** Incorporating real-time aircraft tracking (e.g., the inbound flight's current delay) has been shown to reduce MAE to under 10 minutes in industry models — but that data is unavailable at booking time.

</details>

---

## 💡 Key EDA Insights

<div align="center">

| # | Finding | Insight |
|:---:|:---|:---|
| 1 | Median delay is **−2 minutes** (early!) | Most flights run on schedule; the mean (12.9 min) is skewed by outliers |
| 2 | **21.1%** of flights are delayed ≥ 15 min | Strong class imbalance — F1 and ROC-AUC matter more than accuracy |
| 3 | Delay rate **spikes after 4 PM**, peaks after 8 PM | Cascading delays accumulate through the day; first morning flights are the safest |
| 4 | **Spirit (NK) & Frontier (F9)** have the highest delay rates | Budget carriers run thinner schedules with less buffer time between rotations |
| 5 | **Delta (DL) & Alaska (AS)** have the lowest delay rates | Strong hub management and operational buffers baked into schedules |
| 6 | High precipitation + wind → longer delays | Weather severity score is a meaningfully engineered feature |
| 7 | `dep_congestion` ranks among top features | Busy airports create queuing delays even in perfect weather |
| 8 | Weekday > Weekend for delays | Business-travel weekdays saturate hub capacity; leisure weekend schedules are lighter |

</div>

---

## ⚙️ Setup & Quickstart

### Prerequisites

- Python **3.10+**
- Jupyter Notebook or JupyterLab

### 🚀 Installation

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/flight_delay_prediction.git
cd flight_delay_prediction

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Place the BTS dataset CSV in the project root (see Dataset section above)

# 5. Launch the notebook
jupyter notebook flight_delay_prediction.ipynb
```

### ⏱️ Estimated Runtimes

| Notebook Section | Approximate Time |
|:---|:---:|
| Data Loading (Section 2) | ~30 seconds |
| Weather Fetch — first run (Section 6) | ~5–10 minutes |
| Weather Fetch — cached (Section 6) | ~5 seconds |
| EDA Visualisations (Section 8) | ~2 minutes |
| Model Training — full 421k rows (Sections 10–11) | ~15–25 minutes |
| GridSearchCV Tuning (Section 14) | ~20–40 minutes |

> **⚡ Quick run tip:** Set `SAMPLE = 150_000` in Cell 26 to train on 150k rows — total runtime drops to ~3 minutes.

---

## 🏗️ Architecture Decisions

<details>
<summary><b>Why Random Forest + Gradient Boosting? (not XGBoost or Neural Networks)</b></summary>
<br/>

Both are ensemble tree methods that:
- Handle **mixed feature types** natively — no scaling or normalisation needed
- Are robust to **outliers** — important given the heavy-tailed delay distribution
- Provide interpretable **feature importances** out of the box
- Require **no hyperparameter warmup** — strong defaults produce competitive baselines

Neural networks and XGBoost would likely squeeze out a few more points but require significantly more tuning, longer training cycles, and have higher infrastructure overhead for a research project.

</details>

<details>
<summary><b>Why Label Encoding over One-Hot Encoding for airports?</b></summary>
<br/>

339 airports × one-hot = **339 additional binary columns**. This would:
- Dramatically increase training time and memory usage
- Introduce sparsity that hurts tree-based models
- Make saved model files significantly larger

Label encoding (compact integer) works well because tree models can learn ordinal splits on encoded categoricals when the training dataset is large (~500k rows).

</details>

<details>
<summary><b>Why Open-Meteo for weather data?</b></summary>
<br/>

- **Free** — no API key required, no rate-limit headaches
- **Historical archive** — provides *actual past conditions*, not forecasts
- **Hourly granularity** — matches our per-flight departure time
- **WMO weather codes** — standardised international severity classification
- **Covers all 339 airports** in the dataset

</details>

---

## 📦 Using the Saved Models

The `models/` directory is fully inference-ready. Load and predict without retraining:

```python
import joblib, json, numpy as np

# ── Load ─────────────────────────────────────────────────────────────────────
classifier = joblib.load('models/classifier.pkl')   # GradientBoostingClassifier
regressor  = joblib.load('models/regressor.pkl')    # RandomForestRegressor
le_airline = joblib.load('models/le_airline.pkl')
le_origin  = joblib.load('models/le_origin.pkl')
le_dest    = joblib.load('models/le_dest.pkl')

with open('models/meta.json') as f:
    meta = json.load(f)
    # meta['features']      → ordered list of 21 feature names
    # meta['airlines']      → valid airline codes
    # meta['airports']      → valid airport codes
    # meta['airline_names'] → code → full name mapping

# ── Example prediction ────────────────────────────────────────────────────────
features = np.array([[
    1,      # month
    15,     # day
    2,      # weekday (Tuesday)
    8,      # dep_hour (8 AM)
    30,     # dep_minute
    10,     # arr_hour
    0,      # is_weekend
    1,      # is_peak_hour
    0,      # is_holiday_adj
    1200,   # distance_miles
    5,      # distance_group
    180,    # sched_duration_min
    320,    # dep_congestion
    280,    # arr_congestion
    5.0,    # temp_c
    0.0,    # precip_mm
    15.0,   # windspeed
    0,      # weather_severity
    le_airline.transform(['DL'])[0],  # airline_enc
    le_origin.transform(['JFK'])[0],  # origin_enc
    le_dest.transform(['LAX'])[0],    # dest_enc
]])

delay_prob = classifier.predict_proba(features)[0][1]
delay_mins = regressor.predict(features)[0]

print(f"Delay probability : {delay_prob:.1%}")
print(f"Predicted delay   : {delay_mins:.0f} minutes" if delay_prob > 0.5 else "Prediction        : On Time ✅")
```

---

## 📋 Report & Presentation

| Document | Description |
|:---|:---|
| 📄 `BDA_Project_flight_delay_prediction_report.pdf` | Full academic report — methodology, results, and analysis |
| 📊 `FlightDelayPrediction.pptx` | Presentation slides |

---

## 🤝 Acknowledgements

| Resource | Use |
|:---|:---|
| [U.S. Bureau of Transportation Statistics](https://www.transtats.bts.gov/) | Flight on-time performance dataset |
| [Open-Meteo](https://open-meteo.com/) | Free historical weather archive API |
| [scikit-learn](https://scikit-learn.org/) | Machine learning framework |
| [pandas](https://pandas.pydata.org/) | Data manipulation |
| [matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/) | Visualisation |

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<div align="center">

*Built with ❤️ using real-world aviation data*

</div>
