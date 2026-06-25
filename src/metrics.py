"""
DLR performance metrics: IEEE ampacity, SLR, margins, and NDC.
"""

import numpy as np
import pandas as pd
from src.ieee738 import (
    calculate_ampacity,
    slr_ampacity,
    clear_sky_solar,
    DEFAULT_CONDUCTOR,
)

VOLTAGE_KV = 132.0   # line voltage for NDC calculation (adjust to actual line)


def compute_dlr_ieee(df, conductor=None):
    """
    Add 'I_dlr_ieee' column: IEEE 738 ampacity calculated row-by-row from
    the actual weather observations (Ta, Vw, wind_dir) in df.
    """
    c = conductor or DEFAULT_CONDUCTOR
    solar = clear_sky_solar(df.index)

    I_ieee = calculate_ampacity(
        Vw=df["Vw"].values,
        wind_dir_deg=df["wind_dir"].values,
        Ta=df["Ta"].values,
        solar=solar,
        conductor=c,
    )
    df = df.copy()
    df["solar_estimated"] = solar
    df["I_dlr_ieee"] = np.round(I_ieee, 1)
    return df


def compute_slr(conductor=None):
    """Return the Static Line Rating (A) — a single constant."""
    return round(slr_ampacity(conductor), 1)


def compute_ampacity_margin(df, slr):
    """
    Add available capacity margin columns (A):
        margin_slr  = SLR − I_load       (headroom under static rating)
        margin_dlr  = I_dlr_ieee − I_load (headroom under dynamic rating)
    Negative values mean the rating is exceeded.
    """
    df = df.copy()
    df["margin_slr"] = slr - df["I_load"]
    df["margin_dlr"] = df["I_dlr_ieee"] - df["I_load"]
    return df


def compute_ndc(df, voltage_kv=VOLTAGE_KV, slr=None):
    """
    Network Delivery Capability (MW) for a 3-phase circuit:
        NDC = I * V * √3 / 1000

    Adds columns: ndc_load, ndc_slr_const, ndc_dlr_ieee.
    """
    df = df.copy()
    factor = voltage_kv * np.sqrt(3) / 1000   # kV → MW scaling

    df["ndc_load"]      = df["I_load"]    * factor
    df["ndc_dlr_ieee"]  = df["I_dlr_ieee"] * factor
    if slr is not None:
        df["ndc_slr_const"] = slr * factor
    return df


def heatwave_mask(df, Ta_threshold=33.0):
    """Boolean Series: True for heatwave hours (Ta ≥ threshold °C)."""
    return df["Ta"] >= Ta_threshold


def validation_stats(df):
    """
    Compute RMSE, MAE, R² between I_dlr_ieee and I_dlr_sensor.
    Requires both columns to be present. Drops NaN pairs.
    Returns a dict with the metrics.
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    valid = df[["I_dlr_ieee", "I_dlr_sensor"]].dropna()
    if len(valid) < 10:
        return {"RMSE": None, "MAE": None, "R2": None, "n": len(valid)}

    y_true = valid["I_dlr_sensor"].values
    y_pred = valid["I_dlr_ieee"].values

    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae   = float(mean_absolute_error(y_true, y_pred))
    r2    = float(r2_score(y_true, y_pred))
    bias  = float(np.mean(y_pred - y_true))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "Bias": bias, "n": len(valid)}


def build_full_dataset():
    """
    Convenience function: load data, compute IEEE ampacity, SLR, margins, NDC.
    Returns (df, slr_value).
    """
    from src.data_loader import load_combined
    df  = load_combined()
    df  = compute_dlr_ieee(df)
    slr = compute_slr()
    df  = compute_ampacity_margin(df, slr)
    df  = compute_ndc(df, slr=slr)
    return df, slr


if __name__ == "__main__":
    df, slr = build_full_dataset()
    print(f"SLR: {slr} A")
    print(f"IEEE DLR mean: {df['I_dlr_ieee'].mean():.0f} A")
    print(f"IEEE DLR min:  {df['I_dlr_ieee'].min():.0f} A")
    print(f"IEEE DLR max:  {df['I_dlr_ieee'].max():.0f} A")
    print()
    stats = validation_stats(df)
    print("Validation vs DLR sensor:")
    for k, v in stats.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    print()
    print("NDC sample:")
    print(df[["ndc_load", "ndc_dlr_ieee", "ndc_slr_const"]].describe().to_string())
