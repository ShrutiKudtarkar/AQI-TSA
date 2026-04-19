import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from pmdarima import auto_arima
from prophet import Prophet
from statsmodels.tsa.vector_ar.var_model import VAR
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from datetime import datetime, timedelta
import warnings

# Disable warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Mumbai AQI Forecasting", layout="wide", page_icon="🏙️")

# Custom CSS for UI improvement
st.markdown("""
<style>
    .main { background-color: #0b0f19; color: #c9d1d9; font-family: 'Inter', sans-serif;}
    .stApp { background-color: #0b0f19; }
    h1, h2, h3, h4 { color: #58a6ff; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #58a6ff; }
    
    /* Enhance Tabs Design */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1c2331;
        border-radius: 8px 8px 0 0;
        padding: 10px 16px;
        color: #8b949e;
        border: 1px solid #30363d;
        border-bottom: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #238636;
        color: white !important;
        font-weight: bold;
    }
    
    /* Metrics panel */
    [data-testid="stMetric"] {
        background-color: #161b22;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #30363d;
        box-shadow: 0 4px 6px rgba(0,0,0,0.4);
    }
</style>
""", unsafe_allow_html=True)

st.title("Mumbai Air Quality Index (AQI) Forecasting 🏙️")
st.markdown("A complete end-to-end Time Series Analysis project using real-time API data to forecast PM2.5 levels in Mumbai. This covers pre-processing, EDA, statistical smoothing, stationarity, ML forecasting, and multivariate analysis.")

@st.cache_data
def load_data():
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=2*365)).strftime('%Y-%m-%d') # Get 2 years of data
    
    # Using Open-Meteo Air Quality API
    url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude=19.0760&longitude=72.8777&hourly=pm10,pm2_5,nitrogen_dioxide&start_date={start_date}&end_date={end_date}"
    response = requests.get(url)
    
    if response.status_code != 200:
        st.error("Error fetching data from API.")
        return pd.DataFrame()
        
    data = response.json()
    
    hourly = data['hourly']
    df = pd.DataFrame({
        'Date': pd.to_datetime(hourly['time']),
        'pm25': hourly['pm2_5'],
        'pm10': hourly['pm10'],
        'no2': hourly['nitrogen_dioxide']
    })
    df.set_index('Date', inplace=True)
    return df

with st.spinner("Fetching Real-Time AQI Data for Mumbai..."):
    df_raw = load_data()

# ----------------- #
#  PREPROCESSING    #
# ----------------- #
df = df_raw.copy()
# 2. Preprocessing: Handle missing values via interpolation/forward fill
df.ffill(inplace=True)
df.bfill(inplace=True)

# Resample to Daily mean
df_daily = df.resample('D').mean()

# Feature construction
df_daily['month'] = df_daily.index.month
df_daily['weekday'] = df_daily.index.weekday

# Overview Metrics
col_a, col_b, col_c = st.columns(3)
col_a.metric("Total Days Analyzed", len(df_daily))
col_b.metric("Latest PM2.5 Level", f"{df_daily['pm25'].iloc[-1]:.2f} µg/m³")
col_c.metric("Missing Values Imputed", int(df_raw.isna().sum().sum()))

st.divider()

# Create tabs for all sections
tabs = st.tabs([
    "📊 3. Exploratory Data Analysis", 
    "📈 4. Trend & Seasonality", 
    "🌊 5. Smoothing Methods", 
    "⚡ 6. Stationarity", 
    "🤖 7. Forecast (ARIMA/Prophet)", 
    "🔗 8. Multivariate (VAR)", 
    "🌳 9. Machine Learning (XGBoost)", 
    "🎯 10. Evaluation"
])

# ------------- TAB 3: EDA ------------- #
with tabs[0]:
    st.subheader("Time Series Analysis: PM2.5")
    st.write("Visualizing the raw PM2.5 values daily.")
    fig1 = px.line(df_daily, x=df_daily.index, y='pm25', title="Daily Average PM2.5 Concentration in Mumbai")
    fig1.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', hovermode='x unified')
    st.plotly_chart(fig1, use_container_width=True)
    
    st.subheader("Seasonal Distribution")
    fig2 = px.box(df_daily, x='month', y='pm25', title="Monthly PM2.5 Spread (Boxplots)", color='month')
    fig2.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig2, use_container_width=True)
    st.info("💡 **Pattern Identified:** Pollution levels strictly peak during Winter months (Nov-Feb) and dip during the Monsoons (Jun-Sep).")

# ------------- TAB 4: Trend & Seasonality ------------- #
with tabs[1]:
    st.subheader("Decomposition: Trend, Seasonal, Residual")
    res = seasonal_decompose(df_daily['pm25'], model='multiplicative', period=365)
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.line(res.trend, title="Trend Component").update_layout(template="plotly_dark"), use_container_width=True)
        st.plotly_chart(px.line(res.resid, title="Residual Component").update_layout(template="plotly_dark"), use_container_width=True)
    with col2:
        st.plotly_chart(px.line(res.seasonal, title="Seasonal Component (Yearly Cyclic Variation)").update_layout(template="plotly_dark"), use_container_width=True)
        
    st.subheader("ACF & PACF")
    st.write("Used to determine Moving Average (MA) and Auto-Regressive (AR) lags.")
    lag_acf = acf(df_daily['pm25'], nlags=40)
    lag_pacf = pacf(df_daily['pm25'], nlags=40)
    
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(px.bar(x=range(len(lag_acf)), y=lag_acf, title="Autocorrelation Function (ACF)").update_layout(template="plotly_dark"), use_container_width=True)
    with col4:
         st.plotly_chart(px.bar(x=range(len(lag_pacf)), y=lag_pacf, title="Partial Autocorrelation Function (PACF)").update_layout(template="plotly_dark"), use_container_width=True)

# ------------- TAB 5: Smoothing ------------- #
with tabs[2]:
    st.subheader("Statistical Smoothing Methods")
    st.write("Applying exponential smoothing techniques to the training set and evaluating 30 days ahead.")
    
    df_subset = df_daily.tail(365) # Using 1 year context for clearer UI
    train_s = df_subset.iloc[:-30]
    test_s = df_subset.iloc[-30:]
    
    ses = SimpleExpSmoothing(train_s['pm25']).fit(smoothing_level=0.3, optimized=False)
    holt = ExponentialSmoothing(train_s['pm25'], trend='add').fit(optimized=True)
    hw = ExponentialSmoothing(train_s['pm25'], trend='add', seasonal='add', seasonal_periods=7).fit(optimized=True)
    
    fig_smooth = go.Figure()
    fig_smooth.add_trace(go.Scatter(x=train_s.index[-60:], y=train_s['pm25'].iloc[-60:], name='Train (Last 60 Days)', line=dict(color='white')))
    fig_smooth.add_trace(go.Scatter(x=test_s.index, y=test_s['pm25'], name='Test Data (Actual)', line=dict(color='gray', dash='dash')))
    fig_smooth.add_trace(go.Scatter(x=test_s.index, y=ses.forecast(30), name='Simple Exp Smoothing'))
    fig_smooth.add_trace(go.Scatter(x=test_s.index, y=holt.forecast(30), name="Holt's Linear"))
    fig_smooth.add_trace(go.Scatter(x=test_s.index, y=hw.forecast(30), name="Holt-Winters"))
    
    fig_smooth.update_layout(template="plotly_dark", hovermode="x unified", title="Forecasts using Smoothing Methods")
    st.plotly_chart(fig_smooth, use_container_width=True)

# ------------- TAB 6: Stationarity ------------- #
with tabs[3]:
    st.subheader("Augmented Dickey-Fuller (ADF) Test")
    st.write("Testing if the statistical properties of the time series are constant over time.")
    
    result = adfuller(df_daily['pm25'])
    st.markdown(f"**ADF Statistic:** `{result[0]:.4f}`")
    st.markdown(f"**Critical p-value:** `{result[1]:.4e}`")
    
    if result[1] <= 0.05:
        st.success("✅ **Stationary!** p-value is <= 0.05. No differencing is strictly required for ARIMA.")
    else:
        st.warning("⚠️ **Non-Stationary!** p-value > 0.05. Applying first differencing.")
        df_diff = df_daily['pm25'].diff().dropna()
        res_diff = adfuller(df_diff)
        st.markdown(f"**After 1st Differencing** - ADF Stat: `{res_diff[0]:.4f}`, p-value: `{res_diff[1]:.4e}`")
        st.plotly_chart(px.line(df_diff, title="PM2.5 Returns (1st Differencing)").update_layout(template="plotly_dark"), use_container_width=True)

# ------------- Shared Train/Test Setup ------------- #
train = df_daily['pm25'].iloc[:-30]
test = df_daily['pm25'].iloc[-30:]

# ------------- TAB 7: ARIMA & Prophet ------------- #
with tabs[4]:
    st.subheader("Advanced Forecasting Models")
    
    st.markdown("### 1. Auto-ARIMA Model")
    with st.spinner("Fitting Auto-ARIMA..."):
        model_arima = auto_arima(train, seasonal=True, m=7, suppress_warnings=True, stepwise=True)
        arima_preds = model_arima.predict(n_periods=30)
        
    fig_arima = go.Figure()
    fig_arima.add_trace(go.Scatter(x=train.index[-90:], y=train.iloc[-90:], name='Train Dataset', line=dict(color='white')))
    fig_arima.add_trace(go.Scatter(x=test.index, y=test, name='Actual Test Values', line=dict(color='gray', dash='dash')))
    fig_arima.add_trace(go.Scatter(x=test.index, y=arima_preds.values, name='Auto-ARIMA Forecast', line=dict(color='#ff2b2b')))
    fig_arima.update_layout(template="plotly_dark", title=f"Auto-ARIMA {model_arima.order} Forecast")
    st.plotly_chart(fig_arima, use_container_width=True)

    st.markdown("### 2. Facebook Prophet Model")
    with st.spinner("Fitting Prophet..."):
        df_prophet = pd.DataFrame({'ds': train.index, 'y': train.values})
        m = Prophet(yearly_seasonality=True, daily_seasonality=False)
        m.fit(df_prophet)
        future = m.make_future_dataframe(periods=30)
        forecast = m.predict(future)
        prophet_preds = forecast['yhat'].iloc[-30:].values
        
    fig_prophet = go.Figure()
    fig_prophet.add_trace(go.Scatter(x=train.index[-90:], y=train.iloc[-90:], name='Train Dataset', line=dict(color='white')))
    fig_prophet.add_trace(go.Scatter(x=test.index, y=test, name='Actual Test Values', line=dict(color='gray', dash='dash')))
    fig_prophet.add_trace(go.Scatter(x=test.index, y=prophet_preds, name='Prophet Forecast', line=dict(color='#00b4d8')))
    fig_prophet.update_layout(template="plotly_dark", title="Prophet Forecast with Seasonality")
    st.plotly_chart(fig_prophet, use_container_width=True)

# ------------- TAB 8: VAR Model ------------- #
with tabs[5]:
    st.subheader("Multivariate Analysis (Vector Auto Regression)")
    st.write("Using multiple parameters: PM2.5, PM10, and NO2 simultaneously to forecast future values.")
    
    df_var = df_daily[['pm25', 'pm10', 'no2']].dropna()
    train_var = df_var.iloc[:-30]
    test_var = df_var.iloc[-30:]
    
    with st.spinner("Fitting VAR Model..."):
        # Differencing for VAR stationary
        train_var_diff = train_var.diff().dropna()
        model_var = VAR(train_var_diff)
        results = model_var.fit(maxlags=10, ic='aic')
        lag_order = results.k_ar
        
        preds_diff = results.forecast(train_var_diff.values[-lag_order:], steps=30)
        
        # Reverse differencing for PM25 specifically
        last_val = train_var['pm25'].iloc[-1]
        var_preds_pm25 = last_val + np.cumsum(preds_diff[:, 0]) # Index 0 is pm25
        
    st.success(f"Optimal Lag chosen by AIC: {lag_order}")
    fig_var = go.Figure()
    fig_var.add_trace(go.Scatter(x=test_var.index, y=test_var['pm25'], name="Actual PM2.5", line=dict(color='gray', dash='dash')))
    fig_var.add_trace(go.Scatter(x=test_var.index, y=var_preds_pm25, name="VAR Forecast PM2.5", line=dict(color='#2ca02c')))
    fig_var.update_layout(template="plotly_dark", title="Multivariate VAR Forecast (PM2.5)")
    st.plotly_chart(fig_var, use_container_width=True)

# ------------- TAB 9: Machine Learning ------------- #
with tabs[6]:
    st.subheader("XGBoost Regression with Lag Features")
    st.write("Turning Time Series into a Supervised ML problem by constructing Lagged predictors.")
    
    df_ml = df_daily[['pm25']].copy()
    # Create Lag Features (Last 7 Days)
    for i in range(1, 8):
        df_ml[f'lag_{i}'] = df_ml['pm25'].shift(i)
    df_ml.dropna(inplace=True)
    
    train_ml = df_ml.iloc[:-30]
    test_ml = df_ml.iloc[-30:]
    X_train, y_train = train_ml.drop('pm25', axis=1), train_ml['pm25']
    X_test, y_test = test_ml.drop('pm25', axis=1), test_ml['pm25']
    
    with st.spinner("Training XGBoost Regressor..."):
        xgb_model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.03, max_depth=4)
        xgb_model.fit(X_train, y_train)
        xgb_preds = xgb_model.predict(X_test)
        
    fig_xgb = go.Figure()
    fig_xgb.add_trace(go.Scatter(x=test_ml.index, y=y_test, name="Actual PM2.5", line=dict(color='gray', dash='dash')))
    fig_xgb.add_trace(go.Scatter(x=test_ml.index, y=xgb_preds, name="XGBoost Forecast", line=dict(color='#ff7f0e')))
    fig_xgb.update_layout(template="plotly_dark", title="XGBoost Forecast (30 Days)")
    st.plotly_chart(fig_xgb, use_container_width=True)
    
    st.subheader("Feature Importance")
    fig_imp = px.bar(x=X_train.columns, y=xgb_model.feature_importances_, title="Predictive Power of Lags", labels={'x': 'Lag Feature', 'y':'Importance Score'})
    fig_imp.update_layout(template="plotly_dark")
    st.plotly_chart(fig_imp, use_container_width=True)

# ------------- TAB 10: Evaluation ------------- #
with tabs[7]:
    st.subheader("Final Model Comparison")
    st.write("Evaluating all robust models using RMSE, MAE, and MAPE against the 30 day test set.")
    
    def get_metrics(y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100
        return rmse, mae, mape
        
    metrics = {
        "Auto-ARIMA": get_metrics(test, arima_preds.values),
        "Prophet": get_metrics(test, prophet_preds),
        "VAR (Multivariate)": get_metrics(test_var['pm25'], var_preds_pm25),
        "XGBoost": get_metrics(y_test, xgb_preds)
    }
    
    metrics_df = pd.DataFrame.from_dict(metrics, orient='index', columns=['RMSE', 'MAE', 'MAPE (%)'])
    st.table(metrics_df.style.highlight_min(axis=0, color='#238636'))
    
    st.markdown("""
    ### 📝 Real-World Insights
    1. **Seasonal Danger**: Mumbai's air quality steadily degrades starting November, likely driven by lower temperatures compressing pollutants and wind changes.
    2. **Model Efficacy**: Machine Learning algorithms such as **XGBoost** combined with autoregressive features (Lags) often adapt to anomalies faster than traditional ARIMA when forecasting non-standard jumps.
    3. **Multivariate Value**: The **VAR** model highlights that tracking co-pollutants (PM10 and NO2) can sometimes offer leading indicators for PM2.5 swings.
    """)
