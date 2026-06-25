"""
Data loading and cleaning for DLR 2021 dataset.

Source columns (dlr_data_2021.xlsx):
    Time           – datetime index (hourly)
    Ta             – ambient temperature, °C
    Ts             – conductor surface temperature from DLR sensor, °C
    Wind velocity  – wind speed, m/s
    Wind direction – meteorological wind direction, degrees from North
    Load           – measured load current, A
    hour           – hour-of-day integer (HHMM format, e.g. 800 = 08:00)
    dlr            – DLR sensor ampacity, A

Source columns (dlrf_24hr_2021_hourly.xlsx):
    date           – datetime
    dlrf_24hr      – 24-hour forecast DLR ampacity, A
"""

import os
import pandas as pd
import numpy as np

_BASE = os.path.join(os.path.dirname(__file__), "..", "data")


def _data_path(name):
    return os.path.join(_BASE, name)


def load_dlr_data():
    """
    Load and clean dlr_data_2021.xlsx.
    Returns a DataFrame indexed by datetime with standardised column names.
    """
    path = _data_path("dlr_data_2021.xlsx")
    if not os.path.exists(path):
        # Fall back to project root
        path = os.path.join(os.path.dirname(__file__), "..", "dlr_data_2021.xlsx")

    df = pd.read_excel(path, parse_dates=["Time"])
    df = df.rename(columns={
        "Time":           "timestamp",
        "Ta":             "Ta",
        "Ts":             "Tc_sensor",
        "Wind velocity":  "Vw",
        "Wind direction": "wind_dir",
        "Load":           "I_load",
        "hour":           "hour_hhmm",
        "dlr":            "I_dlr_sensor",
    })

    df = df.set_index("timestamp").sort_index()

    # Forward-fill short gaps in weather data (≤ 3 consecutive hours)
    weather_cols = ["Ta", "Vw", "wind_dir", "Tc_sensor"]
    df[weather_cols] = df[weather_cols].ffill(limit=3)

    # Drop rows missing critical weather inputs needed for IEEE 738
    df = df.dropna(subset=["Ta", "Vw", "wind_dir"])

    # Clip physically impossible values
    df["Vw"]       = df["Vw"].clip(lower=0)
    df["wind_dir"] = df["wind_dir"].clip(0, 360)
    df["Ta"]       = df["Ta"].clip(-10, 60)

    # Season column (for scatter-plot colouring)
    month = df.index.month
    df["season"] = pd.cut(
        month,
        bins=[0, 3, 6, 9, 12],
        labels=["Jan-Mar", "Apr-Jun", "Jul-Sep", "Oct-Dec"],
        right=True,
    )

    # Heatwave flag (Ta ≥ 33 °C — upper decile for this dataset)
    df["heatwave"] = df["Ta"] >= 33.0

    return df


def load_hourly_forecast():
    """
    Load dlrf_24hr_2021_hourly.xlsx.
    Returns a DataFrame indexed by datetime with column I_dlr_forecast.
    """
    path = _data_path("dlrf_24hr_2021_hourly.xlsx")
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(__file__), "..", "dlrf_24hr_2021_hourly.xlsx")

    df = pd.read_excel(path, parse_dates=["date"])
    df = df.rename(columns={"date": "timestamp", "dlrf_24hr": "I_dlr_forecast"})
    df = df.set_index("timestamp").sort_index()
    return df


def load_combined():
    """
    Merge the main DLR data with the 24-hour forecast on the datetime index.
    Returns a single DataFrame with all columns.
    """
    main     = load_dlr_data()
    forecast = load_hourly_forecast()
    combined = main.join(forecast, how="left")
    return combined


if __name__ == "__main__":
    df = load_combined()
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head(3).to_string())
    print("\nNull counts:")
    print(df.isnull().sum())
