"""
IEEE Std 738-2012 Dynamic Line Rating (DLR) ampacity engine.

Conductor default represents a large ACSR-class conductor (~28.6 mm diameter)
calibrated to match the sensor ampacity range in the 2021 dataset (~1979 A mean).
All units are SI (metres, Watts, Amps, Kelvin/Celsius).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Default conductor parameters
# ---------------------------------------------------------------------------
DEFAULT_CONDUCTOR = {
    "D": 0.0286,          # outer diameter, m
    "epsilon": 0.8,       # emissivity (0–1)
    "alpha": 0.8,         # solar absorptivity (0–1)
    "R_low": 2.88e-5,     # AC resistance at T_low, Ω/m
    "R_high": 3.45e-5,    # AC resistance at T_high, Ω/m
    "T_low": 25.0,        # °C for R_low
    "T_high": 75.0,       # °C for R_high
    "Tc_max": 75.0,       # maximum allowed conductor temperature, °C
}

# SLR worst-case weather conditions (IEEE 738 §4)
SLR_CONDITIONS = {
    "Ta": 35.0,           # °C
    "Vw": 0.6,            # m/s
    "phi": 90.0,          # wind–conductor angle, degrees (perpendicular = worst case)
    "solar": 1000.0,      # W/m²
}

# Site constants (adjust to match the actual transmission line location)
LATITUDE_DEG = 3.15       # Kuala Lumpur area, degrees North
LINE_AZIMUTH_DEG = 45.0   # assumed line direction from North, degrees


# ---------------------------------------------------------------------------
# Air property helpers (valid 0–100 °C film temperature)
# ---------------------------------------------------------------------------

def _air_properties(Tf):
    """Return (rho, mu, Kf) at film temperature Tf (°C)."""
    T_K = Tf + 273.15
    rho = 1.2926 * (288.15 / T_K)                               # kg/m³ at sea level
    mu  = (1.458e-6 * T_K**1.5) / (T_K + 110.4)                # Pa·s (Sutherland)
    Kf  = 2.42e-2 + 7.2e-5 * Tf                                 # W/(m·K) linear approx
    return rho, mu, Kf


# ---------------------------------------------------------------------------
# Core IEEE 738 heat-transfer functions
# ---------------------------------------------------------------------------

def ac_resistance(Tc, conductor=None):
    """Linear interpolation of AC resistance at conductor temperature Tc (°C)."""
    c = conductor or DEFAULT_CONDUCTOR
    slope = (c["R_high"] - c["R_low"]) / (c["T_high"] - c["T_low"])
    return c["R_low"] + slope * (Tc - c["T_low"])


def _wind_angle_factor(phi_deg):
    """
    Wind direction correction factor Kangle (IEEE 738-2012 Eq. 4a).
    phi_deg is the angle between wind direction and conductor axis (0–90°).
    """
    phi = np.radians(np.clip(np.abs(phi_deg), 0, 90))
    return 1.194 - np.cos(phi) + 0.194 * np.cos(2 * phi) + 0.368 * np.sin(2 * phi)


def convective_heat_loss(Vw, wind_dir_deg, Ta, Tc, conductor=None):
    """
    Convective heat loss per unit length (W/m).
    Uses both forced-convection equations (3a, 3b) and natural convection;
    returns the maximum.

    Parameters
    ----------
    Vw          : wind speed, m/s (scalar or array)
    wind_dir_deg: meteorological wind direction, degrees from North (scalar/array)
    Ta          : ambient air temperature, °C
    Tc          : conductor temperature, °C
    """
    c = conductor or DEFAULT_CONDUCTOR
    D  = c["D"]
    dT = Tc - Ta
    Tf = (Tc + Ta) / 2.0

    rho, mu, Kf = _air_properties(Tf)

    # Reynold's number (avoid div-by-zero at Vw=0)
    Vw_safe = np.maximum(Vw, 1e-4)
    Re = rho * D * Vw_safe / mu

    # Forced convection (IEEE 738 Eq. 3a and 3b)
    Qc1 = (1.01 + 1.35 * Re**0.52) * Kf * dT
    Qc2 = 0.754 * Re**0.6 * Kf * dT
    Qc_forced = np.maximum(Qc1, Qc2)

    # Wind-conductor angle: phi = |wind_dir − line_azimuth|, mapped to [0, 90]
    phi = np.abs(wind_dir_deg - LINE_AZIMUTH_DEG) % 180
    phi = np.where(phi > 90, 180 - phi, phi)
    Kangle = _wind_angle_factor(phi)

    # Natural convection (IEEE 738 Eq. 5)
    Qcn = 0.0205 * rho**0.5 * D**0.75 * np.maximum(dT, 0)**1.25

    return np.maximum(Qc_forced * Kangle, Qcn)


def radiated_heat_loss(Tc, Ta, conductor=None):
    """
    Radiated heat loss per unit length (W/m).
    IEEE 738-2012 Eq. 6: Qr = 17.8 * D * ε * [(Tc/100+2.73)^4 − (Ta/100+2.73)^4]
    """
    c = conductor or DEFAULT_CONDUCTOR
    return (
        17.8 * c["D"] * c["epsilon"]
        * ((Tc / 100 + 2.73) ** 4 - (Ta / 100 + 2.73) ** 4)
    )


def clear_sky_solar(timestamps):
    """
    Estimate clear-sky global horizontal irradiance (W/m²) for each timestamp.
    Uses a simplified astronomical model (Beer's law, no diffuse).
    Returns 0 for nighttime hours.
    """
    import pandas as pd
    ts = pd.DatetimeIndex(timestamps)
    doy = ts.day_of_year.values.astype(float)
    hour_decimal = ts.hour + ts.minute / 60.0

    lat = np.radians(LATITUDE_DEG)
    # Solar declination (degrees → radians)
    decl = np.radians(23.45 * np.sin(np.radians(360 / 365 * (284 + doy))))
    # Hour angle (15°/hour relative to solar noon)
    omega = np.radians(15 * (hour_decimal - 12))
    # Solar altitude angle
    sin_Hc = (np.sin(lat) * np.sin(decl)
               + np.cos(lat) * np.cos(decl) * np.cos(omega))
    sin_Hc = np.clip(sin_Hc, 0, 1)          # 0 at night

    # Extraterrestrial irradiance with eccentricity correction
    Io = 1353 * (1 + 0.033 * np.cos(np.radians(360 * doy / 365)))
    # Beer's law clear-sky direct normal irradiance
    with np.errstate(divide="ignore", invalid="ignore"):
        Is = np.where(sin_Hc > 0.01, Io * (0.7 ** (1 / sin_Hc)) * sin_Hc, 0)

    return Is


def solar_heat_gain(solar_irradiance, conductor=None):
    """
    Solar heat gain per unit length (W/m).
    Assumes conductor perpendicular to sun (conservative upper bound).
    """
    c = conductor or DEFAULT_CONDUCTOR
    return c["alpha"] * solar_irradiance * c["D"]


def calculate_ampacity(Vw, wind_dir_deg, Ta, solar, conductor=None, Tc_max=None):
    """
    IEEE 738 dynamic ampacity (A) given real-time weather inputs.
    Solves the heat balance:  I = sqrt[(Qc + Qr - Qs) / R(Tc_max)]

    Parameters
    ----------
    Vw          : wind speed, m/s
    wind_dir_deg: wind direction, degrees
    Ta          : ambient temperature, °C
    solar       : solar irradiance, W/m²
    conductor   : conductor dict (defaults to DEFAULT_CONDUCTOR)
    Tc_max      : maximum conductor temperature, °C (defaults from conductor)

    Returns
    -------
    Ampacity in Amps (0 if heat balance is infeasible).
    """
    c  = conductor or DEFAULT_CONDUCTOR
    Tc = Tc_max if Tc_max is not None else c["Tc_max"]

    Qc = convective_heat_loss(Vw, wind_dir_deg, Ta, Tc, c)
    Qr = radiated_heat_loss(Tc, Ta, c)
    Qs = solar_heat_gain(solar, c)
    R  = ac_resistance(Tc, c)

    heat_balance = Qc + Qr - Qs
    return np.sqrt(np.maximum(heat_balance, 0) / R)


def slr_ampacity(conductor=None, conditions=None):
    """
    Static Line Rating (A) — IEEE 738 worst-case fixed-weather ampacity.
    Returns a single float (constant for the whole year).
    """
    c   = conductor or DEFAULT_CONDUCTOR
    cnd = conditions or SLR_CONDITIONS
    return float(calculate_ampacity(
        Vw=cnd["Vw"],
        wind_dir_deg=LINE_AZIMUTH_DEG + cnd["phi"],  # force perpendicular angle
        Ta=cnd["Ta"],
        solar=cnd["solar"],
        conductor=c,
        Tc_max=c["Tc_max"],
    ))


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    slr = slr_ampacity()
    print(f"SLR (IEEE 738 worst-case): {slr:.0f} A")

    # Typical conditions from 2021 dataset mean
    amp = calculate_ampacity(
        Vw=1.527, wind_dir_deg=147.0, Ta=26.7, solar=600.0
    )
    print(f"DLR (typical conditions):  {float(amp):.0f} A")
