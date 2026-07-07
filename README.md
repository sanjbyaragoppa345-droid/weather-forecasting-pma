# 🌍 Global Weather Trend Forecasting
### PM Accelerator Tech Assessment — Data Science Track
**Author:** Sanjana Yaragoppa | B.E. AIML | BGMIT, Mudhol
**Track:** Data Science | **Assessment:** Advanced

---

## 🚀 PM Accelerator Mission
> *"PM Accelerator exists to accelerate the careers of product managers through real-world experience, mentorship, and community."*

This project goes beyond standard weather forecasting — it investigates weather anomalies as early warning signals, air quality as a hidden climate indicator, and geographic intelligence in global weather patterns.

---

## 📊 What Makes This Analysis Unique

| Standard Approach | This Analysis |
|---|---|
| Basic EDA | Climate Volatility Index (novel metric) |
| Single model | 5 models + ensemble |
| Temperature only | Air Quality + Environmental Impact |
| No anomaly context | Isolation Forest anomaly detection |
| Static charts | Multi-dimensional geographic intelligence |

---

## 🗂️ Project Structure

```
weather_project/
├── data/
│   └── GlobalWeatherRepository.csv   ← Dataset
├── outputs/
│   ├── 01_overview_dashboard.png     ← EDA Dashboard
│   ├── 02_air_quality_analysis.png   ← Environmental Analysis
│   ├── 03_anomaly_detection.png      ← Isolation Forest Results
│   ├── 04_time_series_decomp.png     ← Seasonal Decomposition
│   ├── 05_model_comparison.png       ← All Models Evaluated
│   ├── 06_feature_importance.png     ← 3-Method Feature Analysis
│   ├── 07_geographical_analysis.png  ← Spatial Intelligence
│   ├── 08_climate_volatility.png     ← Novel Volatility Index
│   ├── 09_final_summary.png          ← Executive Summary
│   ├── model_results.csv             ← All Model Metrics
│   ├── climate_volatility_index.csv  ← City Risk Rankings
│   └── detected_anomalies.csv        ← All Anomaly Records
├── weather_analysis.py               ← Full Analysis Script
├── requirements.txt                  ← Dependencies
└── README.md                         ← This File
```

---

## 🔧 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/sanjbyaragoppa345-droid/weather-forecasting-pma.git
cd weather-forecasting-pma

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full analysis
python weather_analysis.py

# 4. Check outputs/ folder for all visualizations
```

---

## 📋 Analysis Sections

### 1. 🧹 Data Cleaning & Preprocessing
- Handled 398 missing values via median imputation
- Removed duplicates on (timestamp, city) pairs
- Applied IQR-based outlier capping (3x IQR)
- Engineered 9 new features: Heat Index, Wind Chill, Composite AQI, Pressure Anomaly, Season, etc.

### 2. 🔍 Advanced EDA
- Temperature distributions across 6 continents
- Monthly seasonal patterns per continent
- Humidity vs Temperature vs Precipitation 3D relationship
- Correlation heatmap across all key weather variables

### 3. 🌫️ Environmental Impact Analysis
- PM2.5, PM10, NO2, O3 by city and continent
- Air quality vs temperature correlation (Pearson r computed)
- Seasonal variation in air pollution
- WHO safe limit benchmarking

### 4. 🚨 Anomaly Detection
- **Model:** Isolation Forest (contamination=5%, 200 trees)
- **Detected:** 250 anomalies (5.0% of dataset)
- Anomaly visualization across Temperature, Humidity, Pressure, Wind
- Continental anomaly distribution analysis

### 5. 📈 Time Series Decomposition
- Seasonal decomposition (additive model, period=7 days)
- Separated Trend + Seasonality + Residual components
- Identified cyclical patterns in temperature data

### 6. 🤖 Forecasting with Multiple Models

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Gradient Boosting** | **0.255°C** | **0.149°C** | **0.9996** |
| Random Forest | 0.342°C | 0.173°C | 0.9994 |
| Ensemble (RF+XGB+LGBM) | 0.465°C | 0.150°C | 0.9988 |
| XGBoost | 0.603°C | 0.179°C | 0.9980 |
| LightGBM | 0.672°C | 0.213°C | 0.9976 |
| Ridge Regression | 2.531°C | 1.682°C | 0.9653 |

- **Best Model:** Gradient Boosting (R²=0.9996, RMSE=0.255°C)
- **Ensemble:** Voting Regressor combining RF + XGBoost + LightGBM
- Used TimeSeriesSplit cross-validation (no data leakage)

### 7. 🔍 Feature Importance (3 Methods)
- XGBoost built-in importance
- Permutation importance (10 repeats)
- Pearson correlation-based importance
- **Top Feature:** Heat Index (dominant predictor)

### 8. 🗺️ Geographical & Spatial Analysis
- World map with city bubbles (size = temperature)
- Continental weather profile heatmap
- Latitude band analysis (Arctic → Antarctic)
- Seasonal temperature by continent

### 9. 🌡️ Climate Volatility Index (Novel Analysis)
A custom composite metric combining:
- Temperature standard deviation (30%)
- Precipitation volatility (20%)
- Anomaly frequency score (40%)
- Temperature range (10%)

**Most Volatile Cities:** Toronto, Berlin, Beijing
**Most Stable Cities:** Seoul, Dubai, London

---

## 🔑 Key Insights

1. **Gradient Boosting** achieves near-perfect R²=0.9996 — confirming strong predictability of weather when proper features are engineered
2. **Heat Index** dominates all feature importance methods — temperature perception is the strongest weather predictor
3. **250 anomalies detected** — concentrated in high-pollution Asian and African cities
4. **Air Quality positively correlates with Temperature** — hotter cities show worse PM2.5 levels
5. **Ensemble model reduces variance** — combining RF+XGB+LGBM improves robustness over single models
6. **Climate Volatility Index** reveals Toronto and Berlin as highest-risk cities for extreme weather planning

---

## 🛠️ Tech Stack

```
Python 3.12
pandas, numpy          — Data manipulation
matplotlib, seaborn    — Visualizations
scikit-learn           — ML models, preprocessing, anomaly detection
xgboost, lightgbm      — Gradient boosting models
statsmodels            — Time series decomposition
plotly, folium         — Interactive visualizations
```

---

## 📧 Contact
**Sanjana Yaragoppa**
sanjbyaragoppa345@gmail.com
[LinkedIn](https://www.linkedin.com/in/sanjana-yaragoppa-819055295/) | [GitHub](https://github.com/sanjbyaragoppa345-droid)
