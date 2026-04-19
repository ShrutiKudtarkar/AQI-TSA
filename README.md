# Mumbai AQI Forecasting - Time Series Analysis Project

A comprehensive mini project demonstrating end-to-end Time Series Analysis (TSA) on real-time Mumbai Air Quality Index (AQI) data.

## Overview
This application retrieves real-time public weather and air quality data (via the Open-Meteo API) and performs a complete time-series analysis lifecycle:
1. **Data Collection**: Open-Meteo API fetching PM2.5, PM10, and NO2 limits dynamically.
2. **Preprocessing**: Handling missing values, interpolations, and resampling data to a daily frequency.
3. **Exploratory Data Analysis (EDA)**: Understanding dataset cyclicality and seasonal trends via interactive Plotly charts.
4. **Trend & Seasonality**: Time Series decomposition and Autocorrelation analysis (ACF/PACF).
5. **Smoothing**: Simple Exponential, Holt's Linear, and Holt-Winters models.
6. **Stationarity**: Augmented Dickey-Fuller (ADF) tests and data differencing.
7. **Forecasting**: Advanced implementations of **Auto-ARIMA** and **Facebook Prophet**.
8. **Multivariate Analysis**: Using **Vector Auto-Regression (VAR)** to utilize PM10 and NO2 to predict PM2.5.
9. **Machine Learning**: Transforming the time series to a supervised ML problem to use **XGBoost Regressor** with extracted Lag features.
10. **Evaluation**: Clear metric comparison via RMSE, MAE, and MAPE.

## Requirements
Ensure you have `python3` installed. Then, create the virtual environment and install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the Project
Once dependencies are installed, you can launch the interactive Streamlit dashboard:

```bash
streamlit run app.py
```
This will open up a beautiful, fully functional dashboard in your browser.
