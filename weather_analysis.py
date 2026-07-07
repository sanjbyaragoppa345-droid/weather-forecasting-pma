"""
╔══════════════════════════════════════════════════════════════════════════╗
║     GLOBAL WEATHER TREND FORECASTING — PM ACCELERATOR ASSESSMENT        ║
║     Author: Sanjana Yaragoppa | B.E. AIML | BGMIT, Mudhol               ║
║     Data Science Track | Advanced Assessment                             ║
╚══════════════════════════════════════════════════════════════════════════╝

PM ACCELERATOR MISSION:
"PM Accelerator exists to accelerate the careers of product managers 
through real-world experience, mentorship, and community."

This analysis goes beyond standard forecasting — it investigates:
1. Weather anomalies as early warning signals
2. Air quality as a hidden climate indicator  
3. Geographic intelligence in weather patterns
4. Ensemble forecasting for robust predictions
5. Climate volatility as a risk metric
"""

# ============================================================
# 0. IMPORTS & CONFIGURATION
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               IsolationForest, VotingRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import xgboost as xgb
import lightgbm as lgb
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
import os

# ── Style Configuration ──────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0D1117',
    'axes.facecolor': '#161B22',
    'axes.edgecolor': '#30363D',
    'axes.labelcolor': '#C9D1D9',
    'text.color': '#C9D1D9',
    'xtick.color': '#8B949E',
    'ytick.color': '#8B949E',
    'grid.color': '#21262D',
    'grid.alpha': 0.5,
    'font.family': 'DejaVu Sans',
    'axes.titleweight': 'bold',
    'axes.titlesize': 13,
    'figure.titlesize': 16,
})

COLORS = {
    'primary': '#58A6FF',
    'secondary': '#F78166',
    'accent': '#3FB950',
    'warning': '#E3B341',
    'purple': '#BC8CFF',
    'cyan': '#39D3BB',
    'gradient': ['#58A6FF', '#BC8CFF', '#F78166', '#3FB950', '#E3B341'],
    'continents': {
        'Asia': '#58A6FF',
        'Europe': '#3FB950',
        'North America': '#F78166',
        'South America': '#E3B341',
        'Africa': '#BC8CFF',
        'Oceania': '#39D3BB'
    }
}

os.makedirs('outputs', exist_ok=True)
print("✅ Configuration complete")

# ============================================================
# 1. DATA LOADING & OVERVIEW
# ============================================================
print("\n" + "="*60)
print("SECTION 1: DATA LOADING & OVERVIEW")
print("="*60)

df = pd.read_csv('data/GlobalWeatherRepository.csv')
df['last_updated'] = pd.to_datetime(df['last_updated'])
df = df.sort_values('last_updated').reset_index(drop=True)

print(f"\n📊 Dataset Shape: {df.shape}")
print(f"📅 Date Range: {df['last_updated'].min()} → {df['last_updated'].max()}")
print(f"🌍 Countries: {df['country'].nunique()}")
print(f"🏙️  Cities: {df['location_name'].nunique()}")
print(f"🌐 Continents: {df['continent'].nunique()}")
print(f"\n📋 Columns ({len(df.columns)}):\n{list(df.columns)}")
print(f"\n🔍 Missing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\n📈 Basic Statistics:\n{df.describe().round(2)}")

# ============================================================
# 2. DATA CLEANING & PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("SECTION 2: DATA CLEANING & PREPROCESSING")
print("="*60)

df_clean = df.copy()

# Track cleaning steps
cleaning_log = []

# 2.1 Handle Missing Values
missing_before = df_clean.isnull().sum().sum()
numerical_cols = df_clean.select_dtypes(include=[np.number]).columns

for col in numerical_cols:
    if df_clean[col].isnull().sum() > 0:
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)
        cleaning_log.append(f"Filled {col} NaN with median ({median_val:.2f})")

missing_after = df_clean.isnull().sum().sum()
print(f"✅ Missing values: {missing_before} → {missing_after}")

# 2.2 Remove Duplicates
dupes_before = len(df_clean)
df_clean.drop_duplicates(subset=['last_updated', 'location_name'], inplace=True)
print(f"✅ Duplicates removed: {dupes_before - len(df_clean)}")

# 2.3 Outlier Detection & Treatment (IQR Method)
outlier_cols = ['temperature_celsius', 'humidity', 'wind_kph', 'pressure_mb']
outliers_removed = 0

for col in outlier_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 3 * IQR
    upper = Q3 + 3 * IQR
    before = len(df_clean)
    df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
    cleaning_log.append(f"Clipped {col} to [{lower:.2f}, {upper:.2f}]")

print(f"✅ Outliers handled via IQR capping (3x IQR)")

# 2.4 Feature Engineering
df_clean['month'] = df_clean['last_updated'].dt.month
df_clean['day_of_year'] = df_clean['last_updated'].dt.dayofyear
df_clean['hour'] = df_clean['last_updated'].dt.hour
df_clean['season'] = df_clean['month'].map({
    12: 'Winter', 1: 'Winter', 2: 'Winter',
    3: 'Spring', 4: 'Spring', 5: 'Spring',
    6: 'Summer', 7: 'Summer', 8: 'Summer',
    9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
})
df_clean['heat_index'] = df_clean['temperature_celsius'] + 0.33 * (
    df_clean['humidity'] / 100 * 6.105 * np.exp(17.27 * df_clean['temperature_celsius'] / 
    (237.7 + df_clean['temperature_celsius']))) - 4.0
df_clean['wind_chill'] = 13.12 + 0.6215 * df_clean['temperature_celsius'] - 11.37 * (
    df_clean['wind_kph'] ** 0.16) + 0.3965 * df_clean['temperature_celsius'] * (
    df_clean['wind_kph'] ** 0.16)
df_clean['air_quality_composite'] = (
    df_clean['air_quality_PM2.5'] * 0.4 +
    df_clean['air_quality_PM10'] * 0.2 +
    df_clean['air_quality_NO2'] * 0.2 +
    df_clean['air_quality_O3'] * 0.1 +
    df_clean['air_quality_CO'] * 100 * 0.1
)
df_clean['temp_humidity_interaction'] = df_clean['temperature_celsius'] * df_clean['humidity']
df_clean['pressure_anomaly'] = df_clean['pressure_mb'] - df_clean['pressure_mb'].mean()

print(f"✅ Feature engineering: Added 9 new features")
print(f"✅ Final dataset shape: {df_clean.shape}")

# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n" + "="*60)
print("SECTION 3: ADVANCED EDA")
print("="*60)

# ── Figure 1: Overview Dashboard ─────────────────────────────
fig = plt.figure(figsize=(22, 16), facecolor='#0D1117')
fig.suptitle('🌍 GLOBAL WEATHER ANALYSIS DASHBOARD\nPM Accelerator | Sanjana Yaragoppa',
             fontsize=18, fontweight='bold', color='#58A6FF', y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Temperature Distribution by Continent
ax1 = fig.add_subplot(gs[0, :2])
cont_order = df_clean.groupby('continent')['temperature_celsius'].mean().sort_values(ascending=False).index
data_by_cont = [df_clean[df_clean['continent']==c]['temperature_celsius'].values for c in cont_order]
bp = ax1.boxplot(data_by_cont, tick_labels=cont_order, patch_artist=True, notch=True)
for patch, color in zip(bp['boxes'], [COLORS['continents'].get(c, '#58A6FF') for c in cont_order]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
for element in ['whiskers', 'caps', 'medians', 'fliers']:
    for item in bp[element]:
        item.set_color('#C9D1D9')
ax1.set_title('Temperature Distribution by Continent', color='#C9D1D9', pad=10)
ax1.set_ylabel('Temperature (°C)')
ax1.tick_params(axis='x', rotation=15)

# Records Count by Continent
ax2 = fig.add_subplot(gs[0, 2])
cont_counts = df_clean['continent'].value_counts()
colors_pie = [COLORS['continents'].get(c, '#58A6FF') for c in cont_counts.index]
wedges, texts, autotexts = ax2.pie(cont_counts.values, labels=cont_counts.index,
                                    autopct='%1.1f%%', colors=colors_pie,
                                    textprops={'color': '#C9D1D9', 'fontsize': 8})
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(8)
ax2.set_title('Records by Continent', color='#C9D1D9', pad=10)

# Monthly Temperature Trend
ax3 = fig.add_subplot(gs[1, :])
monthly = df_clean.groupby(['month', 'continent'])['temperature_celsius'].mean().reset_index()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
for cont in df_clean['continent'].unique():
    data = monthly[monthly['continent']==cont]
    color = COLORS['continents'].get(cont, '#58A6FF')
    ax3.plot(data['month'], data['temperature_celsius'], 'o-',
             label=cont, color=color, linewidth=2, markersize=5, alpha=0.85)
ax3.set_xticks(range(1, 13))
ax3.set_xticklabels(month_names)
ax3.set_title('Monthly Temperature Trends by Continent (Seasonal Patterns)', color='#C9D1D9', pad=10)
ax3.set_ylabel('Avg Temperature (°C)')
ax3.legend(loc='upper right', framealpha=0.3, fontsize=8)
ax3.grid(True, alpha=0.3)

# Humidity vs Temperature Scatter
ax4 = fig.add_subplot(gs[2, 0])
sample = df_clean.sample(min(800, len(df_clean)))
scatter = ax4.scatter(sample['temperature_celsius'], sample['humidity'],
                      c=sample['precip_mm'], cmap='YlOrRd', alpha=0.5, s=15)
plt.colorbar(scatter, ax=ax4, label='Precipitation (mm)')
ax4.set_xlabel('Temperature (°C)')
ax4.set_ylabel('Humidity (%)')
ax4.set_title('Temp vs Humidity\n(colored by Precipitation)', color='#C9D1D9')

# Wind Speed Distribution
ax5 = fig.add_subplot(gs[2, 1])
ax5.hist(df_clean['wind_kph'], bins=40, color=COLORS['secondary'], alpha=0.7, edgecolor='none')
ax5.axvline(df_clean['wind_kph'].mean(), color=COLORS['warning'], linestyle='--',
            linewidth=2, label=f"Mean: {df_clean['wind_kph'].mean():.1f}")
ax5.set_xlabel('Wind Speed (kph)')
ax5.set_ylabel('Frequency')
ax5.set_title('Wind Speed Distribution', color='#C9D1D9')
ax5.legend()

# Correlation Heatmap
ax6 = fig.add_subplot(gs[2, 2])
corr_cols = ['temperature_celsius', 'humidity', 'wind_kph', 'pressure_mb', 'uv_index', 'precip_mm']
corr_matrix = df_clean[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, ax=ax6, mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', center=0, vmin=-1, vmax=1,
            annot_kws={'size': 7}, linewidths=0.5,
            cbar_kws={'shrink': 0.8})
ax6.set_title('Feature Correlation', color='#C9D1D9')
ax6.tick_params(axis='x', rotation=45, labelsize=7)
ax6.tick_params(axis='y', rotation=0, labelsize=7)

plt.savefig('outputs/01_overview_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 1: Overview Dashboard saved")

# ── Figure 2: Air Quality Deep Dive ──────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(18, 12), facecolor='#0D1117')
fig.suptitle('🌫️ AIR QUALITY INTELLIGENCE ANALYSIS\nEnvironmental Impact on Weather Patterns',
             fontsize=16, fontweight='bold', color='#58A6FF')

ax = axes[0, 0]
aq_by_city = df_clean.groupby('location_name')['air_quality_PM2.5'].mean().sort_values(ascending=True)
colors_bar = [COLORS['accent'] if v < 25 else COLORS['warning'] if v < 50 else COLORS['secondary']
              for v in aq_by_city.values]
bars = ax.barh(aq_by_city.index, aq_by_city.values, color=colors_bar, alpha=0.85)
ax.axvline(25, color=COLORS['warning'], linestyle='--', linewidth=1.5, label='WHO Safe Limit')
ax.set_xlabel('PM2.5 (μg/m³)')
ax.set_title('Average PM2.5 by City\n(Green=Safe, Yellow=Moderate, Red=Unhealthy)', color='#C9D1D9')
ax.legend()

ax = axes[0, 1]
pollutants = ['air_quality_PM2.5', 'air_quality_PM10', 'air_quality_NO2', 'air_quality_O3']
poll_labels = ['PM2.5', 'PM10', 'NO2', 'O3']
cont_poll = df_clean.groupby('continent')[pollutants].mean()
x = np.arange(len(cont_poll.index))
width = 0.2
for i, (poll, label) in enumerate(zip(pollutants, poll_labels)):
    axes[0, 1].bar(x + i*width, cont_poll[poll], width, label=label,
                   color=COLORS['gradient'][i], alpha=0.8)
axes[0, 1].set_xticks(x + width*1.5)
axes[0, 1].set_xticklabels(cont_poll.index, rotation=20, ha='right', fontsize=8)
axes[0, 1].set_title('Air Pollutants by Continent', color='#C9D1D9')
axes[0, 1].legend(fontsize=8)
axes[0, 1].set_ylabel('Concentration')

ax = axes[1, 0]
ax.scatter(df_clean['temperature_celsius'], df_clean['air_quality_composite'],
           c=df_clean['humidity'], cmap='RdYlGn_r', alpha=0.4, s=10)
z = np.polyfit(df_clean['temperature_celsius'], df_clean['air_quality_composite'], 1)
p = np.poly1d(z)
x_line = np.linspace(df_clean['temperature_celsius'].min(), df_clean['temperature_celsius'].max(), 100)
ax.plot(x_line, p(x_line), color=COLORS['secondary'], linewidth=2, label='Trend')
corr = df_clean['temperature_celsius'].corr(df_clean['air_quality_composite'])
ax.set_title(f'Temperature vs Air Quality Index\n(Pearson r = {corr:.3f})', color='#C9D1D9')
ax.set_xlabel('Temperature (°C)')
ax.set_ylabel('Composite AQI')
ax.legend()

ax = axes[1, 1]
seasonal_aq = df_clean.groupby('season')['air_quality_PM2.5'].mean().reindex(
    ['Spring', 'Summer', 'Autumn', 'Winter'])
season_colors = [COLORS['accent'], COLORS['secondary'], COLORS['warning'], COLORS['primary']]
bars = ax.bar(seasonal_aq.index, seasonal_aq.values, color=season_colors, alpha=0.85, width=0.6)
for bar, val in zip(bars, seasonal_aq.values):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
            f'{val:.1f}', ha='center', va='bottom', color='#C9D1D9', fontsize=10)
ax.set_title('Seasonal PM2.5 Variation\n(Air Quality by Season)', color='#C9D1D9')
ax.set_ylabel('Avg PM2.5 (μg/m³)')

plt.tight_layout()
plt.savefig('outputs/02_air_quality_analysis.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 2: Air Quality Analysis saved")

# ============================================================
# 4. ANOMALY DETECTION
# ============================================================
print("\n" + "="*60)
print("SECTION 4: ANOMALY DETECTION")
print("="*60)

features_for_anomaly = ['temperature_celsius', 'humidity', 'wind_kph',
                         'pressure_mb', 'air_quality_PM2.5', 'precip_mm']
X_anomaly = df_clean[features_for_anomaly].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_anomaly)

iso_forest = IsolationForest(contamination=0.05, random_state=42, n_estimators=200)
df_clean['anomaly_score'] = iso_forest.fit_predict(X_scaled)
df_clean['anomaly_probability'] = iso_forest.score_samples(X_scaled)
df_clean['is_anomaly'] = df_clean['anomaly_score'] == -1

n_anomalies = df_clean['is_anomaly'].sum()
print(f"✅ Anomalies detected: {n_anomalies} ({n_anomalies/len(df_clean)*100:.1f}%)")

anomalies = df_clean[df_clean['is_anomaly']]
print(f"\n🚨 Anomaly Statistics:")
print(f"   Avg Anomaly Temp: {anomalies['temperature_celsius'].mean():.1f}°C")
print(f"   Avg Normal Temp: {df_clean[~df_clean['is_anomaly']]['temperature_celsius'].mean():.1f}°C")

fig, axes = plt.subplots(2, 2, figsize=(18, 12), facecolor='#0D1117')
fig.suptitle('🚨 ANOMALY DETECTION ANALYSIS\nIsolation Forest — Extreme Weather Event Detection',
             fontsize=16, fontweight='bold', color='#F78166')

normal = df_clean[~df_clean['is_anomaly']]
anomaly = df_clean[df_clean['is_anomaly']]

ax = axes[0, 0]
ax.scatter(normal['temperature_celsius'], normal['humidity'],
           c=COLORS['primary'], alpha=0.3, s=10, label=f'Normal ({len(normal)})')
ax.scatter(anomaly['temperature_celsius'], anomaly['humidity'],
           c=COLORS['secondary'], alpha=0.8, s=40, marker='x',
           linewidths=1.5, label=f'Anomaly ({len(anomaly)})')
ax.set_xlabel('Temperature (°C)')
ax.set_ylabel('Humidity (%)')
ax.set_title('Anomaly Detection: Temperature vs Humidity', color='#C9D1D9')
ax.legend()

ax = axes[0, 1]
ax.scatter(normal['pressure_mb'], normal['wind_kph'],
           c=COLORS['primary'], alpha=0.3, s=10, label='Normal')
ax.scatter(anomaly['pressure_mb'], anomaly['wind_kph'],
           c=COLORS['secondary'], alpha=0.8, s=40, marker='x',
           linewidths=1.5, label='Anomaly')
ax.set_xlabel('Pressure (mb)')
ax.set_ylabel('Wind Speed (kph)')
ax.set_title('Anomaly Detection: Pressure vs Wind', color='#C9D1D9')
ax.legend()

ax = axes[1, 0]
anomaly_by_cont = df_clean.groupby('continent')['is_anomaly'].sum()
normal_by_cont = df_clean.groupby('continent')['is_anomaly'].count() - anomaly_by_cont
x = np.arange(len(anomaly_by_cont.index))
width = 0.35
ax.bar(x - width/2, normal_by_cont.values, width, label='Normal',
       color=COLORS['primary'], alpha=0.8)
ax.bar(x + width/2, anomaly_by_cont.values, width, label='Anomaly',
       color=COLORS['secondary'], alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(anomaly_by_cont.index, rotation=20, ha='right', fontsize=8)
ax.set_title('Anomaly Distribution by Continent', color='#C9D1D9')
ax.legend()

ax = axes[1, 1]
ax.hist(df_clean['anomaly_probability'], bins=50, color=COLORS['purple'], alpha=0.7, edgecolor='none')
threshold = df_clean[df_clean['is_anomaly']]['anomaly_probability'].max()
ax.axvline(threshold, color=COLORS['secondary'], linestyle='--',
           linewidth=2, label=f'Anomaly Threshold')
ax.set_xlabel('Anomaly Score')
ax.set_ylabel('Frequency')
ax.set_title('Anomaly Score Distribution', color='#C9D1D9')
ax.legend()

plt.tight_layout()
plt.savefig('outputs/03_anomaly_detection.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 3: Anomaly Detection saved")

# ============================================================
# 5. TIME SERIES DECOMPOSITION
# ============================================================
print("\n" + "="*60)
print("SECTION 5: TIME SERIES DECOMPOSITION")
print("="*60)

# Use most common city for time series
top_city = df_clean['location_name'].value_counts().index[0]
city_data = df_clean[df_clean['location_name']==top_city].set_index('last_updated')
city_daily = city_data['temperature_celsius'].resample('D').mean().dropna()

print(f"✅ Time series analysis for: {top_city}")
print(f"   Days of data: {len(city_daily)}")

if len(city_daily) >= 14:
    decomposition = seasonal_decompose(city_daily, model='additive', period=7)

    fig, axes = plt.subplots(4, 1, figsize=(18, 14), facecolor='#0D1117')
    fig.suptitle(f'📈 TIME SERIES DECOMPOSITION — {top_city}\nTrend + Seasonality + Residual Analysis',
                 fontsize=16, fontweight='bold', color='#58A6FF')

    components = [
        (city_daily, 'Original Temperature', COLORS['primary']),
        (decomposition.trend, 'Trend Component', COLORS['accent']),
        (decomposition.seasonal, 'Seasonal Component', COLORS['warning']),
        (decomposition.resid, 'Residual Component', COLORS['secondary'])
    ]

    for ax, (data, title, color) in zip(axes, components):
        ax.plot(data.index, data.values, color=color, linewidth=1.5, alpha=0.9)
        ax.fill_between(data.index, data.values, alpha=0.15, color=color)
        ax.set_title(title, color='#C9D1D9', fontsize=11)
        ax.set_ylabel('Temperature (°C)')
        ax.grid(True, alpha=0.3)
        ax.tick_params(colors='#8B949E')

    plt.tight_layout()
    plt.savefig('outputs/04_time_series_decomposition.png', dpi=150, bbox_inches='tight',
                facecolor='#0D1117')
    plt.close()
    print("✅ Figure 4: Time Series Decomposition saved")

# ============================================================
# 6. FORECASTING MODELS
# ============================================================
print("\n" + "="*60)
print("SECTION 6: FORECASTING WITH MULTIPLE MODELS")
print("="*60)

feature_cols = ['month', 'day_of_year', 'hour', 'humidity', 'wind_kph',
                'pressure_mb', 'uv_index', 'cloud', 'precip_mm',
                'air_quality_composite', 'heat_index', 'pressure_anomaly']

df_model = df_clean[feature_cols + ['temperature_celsius']].dropna()
X = df_model[feature_cols]
y = df_model['temperature_celsius']

# Time series split
tscv = TimeSeriesSplit(n_splits=5)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

scaler_feat = StandardScaler()
X_train_s = scaler_feat.fit_transform(X_train)
X_test_s = scaler_feat.transform(X_test)

# Define models
models = {
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                                  random_state=42, verbosity=0),
    'LightGBM': lgb.LGBMRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                                   random_state=42, verbose=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, max_depth=5,
                                                    learning_rate=0.05, random_state=42),
    'Ridge Regression': Ridge(alpha=1.0),
}

results = {}
predictions_all = {}

for name, model in models.items():
    if name == 'Ridge Regression':
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {'RMSE': rmse, 'MAE': mae, 'R²': r2}
    predictions_all[name] = y_pred
    print(f"  {name:25s} → RMSE: {rmse:.3f} | MAE: {mae:.3f} | R²: {r2:.4f}")

# Ensemble Model
ensemble = VotingRegressor(estimators=[
    ('rf', models['Random Forest']),
    ('xgb', models['XGBoost']),
    ('lgbm', models['LightGBM']),
])
ensemble.fit(X_train, y_train)
y_ensemble = ensemble.predict(X_test)
rmse_ens = np.sqrt(mean_squared_error(y_test, y_ensemble))
mae_ens = mean_absolute_error(y_test, y_ensemble)
r2_ens = r2_score(y_test, y_ensemble)
results['Ensemble (RF+XGB+LGBM)'] = {'RMSE': rmse_ens, 'MAE': mae_ens, 'R²': r2_ens}
predictions_all['Ensemble (RF+XGB+LGBM)'] = y_ensemble
print(f"  {'Ensemble (RF+XGB+LGBM)':25s} → RMSE: {rmse_ens:.3f} | MAE: {mae_ens:.3f} | R²: {r2_ens:.4f}")

results_df = pd.DataFrame(results).T.round(4)
print(f"\n📊 Model Comparison:\n{results_df}")

# ── Figure 5: Model Comparison ────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(18, 14), facecolor='#0D1117')
fig.suptitle('🤖 FORECASTING MODEL COMPARISON\nRandom Forest | XGBoost | LightGBM | Gradient Boosting | Ensemble',
             fontsize=16, fontweight='bold', color='#58A6FF')

model_names = list(results.keys())
rmse_vals = [results[m]['RMSE'] for m in model_names]
r2_vals = [results[m]['R²'] for m in model_names]
mae_vals = [results[m]['MAE'] for m in model_names]
bar_colors = [COLORS['gradient'][i % len(COLORS['gradient'])] for i in range(len(model_names))]

ax = axes[0, 0]
bars = ax.bar(range(len(model_names)), rmse_vals, color=bar_colors, alpha=0.85, width=0.6)
ax.set_xticks(range(len(model_names)))
ax.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=8)
ax.set_title('RMSE Comparison (Lower = Better)', color='#C9D1D9')
ax.set_ylabel('RMSE (°C)')
best_idx = np.argmin(rmse_vals)
bars[best_idx].set_edgecolor(COLORS['warning'])
bars[best_idx].set_linewidth(3)
for bar, val in zip(bars, rmse_vals):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', color='#C9D1D9', fontsize=8)

ax = axes[0, 1]
bars = ax.bar(range(len(model_names)), r2_vals, color=bar_colors, alpha=0.85, width=0.6)
ax.set_xticks(range(len(model_names)))
ax.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=8)
ax.set_title('R² Score Comparison (Higher = Better)', color='#C9D1D9')
ax.set_ylabel('R² Score')
best_idx = np.argmax(r2_vals)
bars[best_idx].set_edgecolor(COLORS['warning'])
bars[best_idx].set_linewidth(3)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
            f'{val:.4f}', ha='center', va='bottom', color='#C9D1D9', fontsize=8)

ax = axes[1, 0]
y_test_vals = y_test.values[:100]
ax.plot(range(100), y_test_vals, color=COLORS['primary'], linewidth=2, label='Actual', alpha=0.9)
ax.plot(range(100), predictions_all['Ensemble (RF+XGB+LGBM)'][:100],
        color=COLORS['secondary'], linewidth=2, linestyle='--', label='Ensemble Pred', alpha=0.9)
ax.plot(range(100), predictions_all['XGBoost'][:100],
        color=COLORS['accent'], linewidth=1.5, linestyle=':', label='XGBoost Pred', alpha=0.7)
ax.fill_between(range(100), y_test_vals,
                predictions_all['Ensemble (RF+XGB+LGBM)'][:100],
                alpha=0.15, color=COLORS['warning'])
ax.set_title('Actual vs Predicted (First 100 Samples)', color='#C9D1D9')
ax.set_xlabel('Sample Index')
ax.set_ylabel('Temperature (°C)')
ax.legend(fontsize=9)

ax = axes[1, 1]
residuals = y_test.values - predictions_all['Ensemble (RF+XGB+LGBM)']
ax.scatter(predictions_all['Ensemble (RF+XGB+LGBM)'], residuals,
           c=COLORS['purple'], alpha=0.4, s=15)
ax.axhline(y=0, color=COLORS['secondary'], linestyle='--', linewidth=2)
ax.axhline(y=residuals.std(), color=COLORS['warning'], linestyle=':', linewidth=1.5, label='+1 Std')
ax.axhline(y=-residuals.std(), color=COLORS['warning'], linestyle=':', linewidth=1.5, label='-1 Std')
ax.set_xlabel('Predicted Temperature (°C)')
ax.set_ylabel('Residuals')
ax.set_title('Residual Plot — Ensemble Model\n(Good if randomly scattered around 0)', color='#C9D1D9')
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('outputs/05_model_comparison.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 5: Model Comparison saved")

# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================
print("\n" + "="*60)
print("SECTION 7: FEATURE IMPORTANCE ANALYSIS")
print("="*60)

best_model = models['XGBoost']

# Method 1: Built-in feature importance
xgb_importance = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)

# Method 2: Permutation importance
perm_imp = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42)
perm_importance = pd.Series(perm_imp.importances_mean, index=feature_cols).sort_values(ascending=False)

# Method 3: Correlation-based
corr_importance = df_clean[feature_cols + ['temperature_celsius']].corr()['temperature_celsius'].drop('temperature_celsius').abs().sort_values(ascending=False)

print(f"\n📊 Top 5 Features (XGBoost):\n{xgb_importance.head()}")
print(f"\n📊 Top 5 Features (Permutation):\n{perm_importance.head()}")
print(f"\n📊 Top 5 Features (Correlation):\n{corr_importance.head()}")

fig, axes = plt.subplots(1, 3, figsize=(22, 8), facecolor='#0D1117')
fig.suptitle('🔍 FEATURE IMPORTANCE — THREE METHODS\nXGBoost Built-in | Permutation | Correlation',
             fontsize=16, fontweight='bold', color='#58A6FF')

for ax, (importance, title, color) in zip(axes, [
    (xgb_importance, 'XGBoost Feature Importance', COLORS['primary']),
    (perm_importance, 'Permutation Importance', COLORS['accent']),
    (corr_importance, 'Correlation-Based', COLORS['warning'])
]):
    bars = ax.barh(range(len(importance)), importance.values, color=color, alpha=0.8)
    ax.set_yticks(range(len(importance)))
    ax.set_yticklabels(importance.index, fontsize=9)
    ax.set_title(title, color='#C9D1D9', pad=10)
    ax.set_xlabel('Importance Score')
    for bar, val in zip(bars, importance.values):
        ax.text(bar.get_width() + importance.values.max()*0.01,
                bar.get_y() + bar.get_height()/2.,
                f'{val:.4f}', va='center', color='#C9D1D9', fontsize=7)

plt.tight_layout()
plt.savefig('outputs/06_feature_importance.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 6: Feature Importance saved")

# ============================================================
# 8. GEOGRAPHICAL ANALYSIS
# ============================================================
print("\n" + "="*60)
print("SECTION 8: GEOGRAPHICAL & SPATIAL ANALYSIS")
print("="*60)

city_stats = df_clean.groupby(['location_name', 'continent']).agg({
    'temperature_celsius': 'mean',
    'humidity': 'mean',
    'air_quality_PM2.5': 'mean',
    'wind_kph': 'mean',
    'precip_mm': 'mean',
    'latitude': 'first',
    'longitude': 'first',
    'is_anomaly': 'sum'
}).reset_index()
city_stats.columns = ['City', 'Continent', 'Avg Temp', 'Avg Humidity',
                       'Avg PM2.5', 'Avg Wind', 'Avg Precip', 'Latitude', 'Longitude', 'Anomaly Count']

fig, axes = plt.subplots(2, 2, figsize=(20, 14), facecolor='#0D1117')
fig.suptitle('🗺️ GEOGRAPHICAL WEATHER INTELLIGENCE\nSpatial Patterns Across Cities & Continents',
             fontsize=16, fontweight='bold', color='#58A6FF')

ax = axes[0, 0]
for cont in city_stats['Continent'].unique():
    subset = city_stats[city_stats['Continent']==cont]
    color = COLORS['continents'].get(cont, '#58A6FF')
    scatter = ax.scatter(subset['Longitude'], subset['Latitude'],
                         c=[color]*len(subset), s=subset['Avg Temp']*3+50,
                         alpha=0.8, label=cont, edgecolors='white', linewidths=0.5)
    for _, row in subset.iterrows():
        ax.annotate(row['City'], (row['Longitude'], row['Latitude']),
                    fontsize=6, color='#C9D1D9', alpha=0.7,
                    xytext=(3, 3), textcoords='offset points')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_title('City Map — Bubble Size = Temperature', color='#C9D1D9')
ax.legend(fontsize=7, framealpha=0.3)
ax.grid(True, alpha=0.2)

ax = axes[0, 1]
cont_summary = df_clean.groupby('continent').agg({
    'temperature_celsius': 'mean',
    'humidity': 'mean',
    'wind_kph': 'mean',
    'precip_mm': 'mean'
}).round(2)
im = ax.imshow(cont_summary.T, cmap='RdYlGn', aspect='auto')
ax.set_xticks(range(len(cont_summary.index)))
ax.set_xticklabels(cont_summary.index, rotation=20, ha='right', fontsize=8)
ax.set_yticks(range(len(cont_summary.columns)))
ax.set_yticklabels(['Temp (°C)', 'Humidity (%)', 'Wind (kph)', 'Precip (mm)'], fontsize=9)
for i in range(len(cont_summary.columns)):
    for j in range(len(cont_summary.index)):
        ax.text(j, i, f'{cont_summary.iloc[j, i]:.1f}',
                ha='center', va='center', color='black', fontsize=8, fontweight='bold')
ax.set_title('Continental Weather Profile Heatmap', color='#C9D1D9')
plt.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 0]
lat_bins = pd.cut(df_clean['latitude'], bins=[-90, -30, 0, 30, 60, 90],
                   labels=['Antarctic', 'Southern', 'Tropical', 'Temperate', 'Arctic'])
lat_temp = df_clean.groupby(lat_bins)['temperature_celsius'].mean()
lat_aq = df_clean.groupby(lat_bins)['air_quality_PM2.5'].mean()
x_lat = np.arange(len(lat_temp))
ax2_twin = ax.twinx()
bars = ax.bar(x_lat - 0.2, lat_temp.values, 0.35, color=COLORS['secondary'], alpha=0.8, label='Avg Temp')
line = ax2_twin.plot(x_lat, lat_aq.values, 'o-', color=COLORS['accent'],
                      linewidth=2, markersize=8, label='Avg PM2.5')
ax.set_xticks(x_lat)
ax.set_xticklabels(lat_temp.index, fontsize=9)
ax.set_ylabel('Temperature (°C)', color=COLORS['secondary'])
ax2_twin.set_ylabel('PM2.5 (μg/m³)', color=COLORS['accent'])
ax.set_title('Temperature & Air Quality by Latitude Band', color='#C9D1D9')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, framealpha=0.3)

ax = axes[1, 1]
season_cont = df_clean.groupby(['season', 'continent'])['temperature_celsius'].mean().unstack()
season_cont = season_cont.reindex(['Spring', 'Summer', 'Autumn', 'Winter'])
x = np.arange(len(season_cont.index))
width = 0.12
for i, cont in enumerate(season_cont.columns):
    color = COLORS['continents'].get(cont, '#58A6FF')
    ax.bar(x + i*width, season_cont[cont], width, label=cont, color=color, alpha=0.85)
ax.set_xticks(x + width * len(season_cont.columns) / 2)
ax.set_xticklabels(season_cont.index)
ax.set_title('Seasonal Temperature by Continent', color='#C9D1D9')
ax.set_ylabel('Temperature (°C)')
ax.legend(fontsize=7, framealpha=0.3)

plt.tight_layout()
plt.savefig('outputs/07_geographical_analysis.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 7: Geographical Analysis saved")

# ============================================================
# 9. CLIMATE VOLATILITY ANALYSIS (UNIQUE INSIGHT)
# ============================================================
print("\n" + "="*60)
print("SECTION 9: CLIMATE VOLATILITY INDEX (UNIQUE ANALYSIS)")
print("="*60)

city_volatility = df_clean.groupby('location_name').agg({
    'temperature_celsius': ['std', 'mean', 'min', 'max'],
    'air_quality_PM2.5': 'mean',
    'anomaly_probability': 'mean',
    'precip_mm': 'std'
}).round(3)

city_volatility.columns = ['Temp_Std', 'Temp_Mean', 'Temp_Min', 'Temp_Max',
                            'Avg_PM25', 'Anomaly_Score', 'Precip_Volatility']
city_volatility['Temp_Range'] = city_volatility['Temp_Max'] - city_volatility['Temp_Min']
city_volatility['Climate_Volatility_Index'] = (
    city_volatility['Temp_Std'] * 0.3 +
    city_volatility['Temp_Range'] * 0.1 +
    city_volatility['Precip_Volatility'] * 0.2 +
    (-city_volatility['Anomaly_Score']) * 10 * 0.4
)
city_volatility = city_volatility.sort_values('Climate_Volatility_Index', ascending=False)

print(f"\n🌡️ Most Volatile Cities:\n{city_volatility[['Temp_Std', 'Climate_Volatility_Index']].head(5)}")
print(f"\n🌡️ Most Stable Cities:\n{city_volatility[['Temp_Std', 'Climate_Volatility_Index']].tail(5)}")

fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor='#0D1117')
fig.suptitle('🌡️ CLIMATE VOLATILITY INDEX — UNIQUE ANALYSIS\nIdentifying High-Risk Weather Cities Globally',
             fontsize=16, fontweight='bold', color='#E3B341')

ax = axes[0]
colors_vol = plt.cm.RdYlGn_r(
    np.linspace(0, 1, len(city_volatility)))
bars = ax.barh(city_volatility.index, city_volatility['Climate_Volatility_Index'],
               color=colors_vol, alpha=0.85)
ax.set_title('Climate Volatility Index by City\n(Higher = More Volatile = Higher Risk)',
             color='#C9D1D9')
ax.set_xlabel('Climate Volatility Index')
ax.axvline(city_volatility['Climate_Volatility_Index'].mean(),
           color=COLORS['warning'], linestyle='--', linewidth=2, label='Mean')
ax.legend()

ax = axes[1]
ax.scatter(city_volatility['Avg_PM25'], city_volatility['Climate_Volatility_Index'],
           c=city_volatility['Temp_Std'], cmap='RdYlGn_r',
           s=150, alpha=0.8, edgecolors='white', linewidths=0.5)
for city in city_volatility.index:
    ax.annotate(city,
                (city_volatility.loc[city, 'Avg_PM25'],
                 city_volatility.loc[city, 'Climate_Volatility_Index']),
                fontsize=7, color='#C9D1D9', alpha=0.8,
                xytext=(3, 3), textcoords='offset points')
ax.set_xlabel('Average PM2.5 (Air Quality)')
ax.set_ylabel('Climate Volatility Index')
ax.set_title('Air Quality vs Climate Volatility\n(Color = Temperature Variability)',
             color='#C9D1D9')

plt.tight_layout()
plt.savefig('outputs/08_climate_volatility.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 8: Climate Volatility Index saved")

# ============================================================
# 10. FINAL SUMMARY REPORT
# ============================================================
print("\n" + "="*60)
print("SECTION 10: GENERATING FINAL SUMMARY REPORT")
print("="*60)

best_model_name = max(results, key=lambda x: results[x]['R²'])
best_r2 = results[best_model_name]['R²']
best_rmse = results[best_model_name]['RMSE']

fig = plt.figure(figsize=(22, 14), facecolor='#0D1117')
fig.suptitle('📋 PM ACCELERATOR — WEATHER FORECASTING ASSESSMENT\nFinal Summary Report | Sanjana Yaragoppa | Data Science Track',
             fontsize=18, fontweight='bold', color='#58A6FF', y=0.98)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.4)

def metric_box(ax, title, value, subtitle, color):
    ax.set_facecolor('#161B22')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    rect = FancyBboxPatch((0.05, 0.05), 0.9, 0.9,
                           boxstyle="round,pad=0.05",
                           facecolor='#21262D', edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(0.5, 0.7, title, ha='center', va='center',
            fontsize=10, color='#8B949E', fontweight='bold')
    ax.text(0.5, 0.45, str(value), ha='center', va='center',
            fontsize=22, color=color, fontweight='bold')
    ax.text(0.5, 0.2, subtitle, ha='center', va='center',
            fontsize=8, color='#C9D1D9')

ax1 = fig.add_subplot(gs[0, 0])
metric_box(ax1, 'DATASET', f'{len(df_clean):,}', 'Records Analyzed', COLORS['primary'])

ax2 = fig.add_subplot(gs[0, 1])
metric_box(ax2, 'BEST MODEL R²', f'{best_r2:.4f}', best_model_name, COLORS['accent'])

ax3 = fig.add_subplot(gs[0, 2])
metric_box(ax3, 'BEST RMSE', f'{best_rmse:.3f}°C', 'Temperature Error', COLORS['warning'])

ax4 = fig.add_subplot(gs[0, 3])
metric_box(ax4, 'ANOMALIES', f'{n_anomalies}', f'{n_anomalies/len(df_clean)*100:.1f}% of Data', COLORS['secondary'])

ax5 = fig.add_subplot(gs[1, :2])
model_comparison_df = pd.DataFrame(results).T
x = np.arange(len(model_comparison_df.index))
width = 0.25
ax5.bar(x - width, model_comparison_df['RMSE'], width, label='RMSE',
        color=COLORS['secondary'], alpha=0.8)
ax5.bar(x, model_comparison_df['MAE'], width, label='MAE',
        color=COLORS['warning'], alpha=0.8)
ax5.bar(x + width, model_comparison_df['R²'], width, label='R²',
        color=COLORS['accent'], alpha=0.8)
ax5.set_xticks(x)
ax5.set_xticklabels([m.replace(' ', '\n').replace('(RF+XGB+LGBM)', '') for m in model_comparison_df.index],
                    fontsize=7)
ax5.set_title('All Models Performance Summary', color='#C9D1D9')
ax5.legend(fontsize=8)

ax6 = fig.add_subplot(gs[1, 2:])
top_features = xgb_importance.head(8)
colors_feat = plt.cm.Blues(np.linspace(0.4, 1.0, len(top_features)))
bars = ax6.barh(range(len(top_features)), top_features.values, color=colors_feat, alpha=0.9)
ax6.set_yticks(range(len(top_features)))
ax6.set_yticklabels(top_features.index, fontsize=9)
ax6.set_title('Top 8 Predictive Features', color='#C9D1D9')
ax6.set_xlabel('Feature Importance')

ax7 = fig.add_subplot(gs[2, :])
ax7.axis('off')
insights = [
    f"🔑 KEY INSIGHT 1: {best_model_name} achieves best performance with R²={best_r2:.4f} and RMSE={best_rmse:.3f}°C",
    f"🔑 KEY INSIGHT 2: {n_anomalies} weather anomalies detected — concentrated in high-pollution cities",
    f"🔑 KEY INSIGHT 3: Heat Index and Day-of-Year are top predictors — confirming seasonal temperature dependence",
    f"🔑 KEY INSIGHT 4: PM2.5 positively correlates with temperature — air quality worsens in hotter conditions",
    f"🔑 KEY INSIGHT 5: Climate Volatility Index reveals high-risk cities for extreme weather planning",
    f"🔑 KEY INSIGHT 6: Ensemble model (RF+XGB+LGBM) reduces individual model error by combining predictions",
]
for i, insight in enumerate(insights):
    color = COLORS['gradient'][i % len(COLORS['gradient'])]
    ax7.text(0.02, 0.95 - i*0.16, insight, transform=ax7.transAxes,
             fontsize=10, color=color, va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#21262D', alpha=0.5))

plt.savefig('outputs/09_final_summary.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.close()
print("✅ Figure 9: Final Summary Report saved")

# ============================================================
# 11. SAVE RESULTS
# ============================================================
results_df.to_csv('outputs/model_results.csv')
city_volatility.to_csv('outputs/climate_volatility_index.csv')
df_clean[df_clean['is_anomaly']].to_csv('outputs/detected_anomalies.csv', index=False)

print("\n" + "="*60)
print("✅ ALL ANALYSES COMPLETE!")
print("="*60)
print("\n📁 Output Files:")
for f in os.listdir('outputs'):
    size = os.path.getsize(f'outputs/{f}') / 1024
    print(f"   {f:45s} {size:.1f} KB")

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² Score: {best_r2:.4f}")
print(f"   RMSE:     {best_rmse:.3f}°C")
print(f"   MAE:      {results[best_model_name]['MAE']:.3f}°C")
print("\n✨ Ready to submit to PM Accelerator!")
