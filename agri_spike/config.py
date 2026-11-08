"""Project configuration. Section numbers refer to the methodology document."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Region:
    name: str
    lat: float
    lon: float


# Sec 5.1 scope. Representative producing districts, one in each of three major
# producing states per crop; not ranked. Only Agra (top UP potato district, 2022-23)
# was confirmed from a source; district-level rankings are in the Ministry of
# Agriculture's Horticultural Statistics at a Glance (onion, potato) and DES data.
REGIONS: dict[str, tuple[Region, ...]] = {
    "onion": (
        Region("Nashik_MH", 20.00, 74.00),
        Region("Bagalkot_KA", 16.18, 75.70),
        Region("Indore_MP", 22.72, 75.86),
    ),
    "potato": (
        Region("Agra_UP", 27.18, 78.01),
        Region("Hooghly_WB", 22.90, 88.39),
        Region("Nalanda_BR", 25.20, 85.52),
    ),
    "rice": (
        Region("Bardhaman_WB", 23.23, 87.86),
        Region("Gorakhpur_UP", 26.76, 83.37),
        Region("Ludhiana_PB", 30.90, 75.85),
    ),
    "wheat": (
        Region("Meerut_UP", 28.98, 77.71),
        Region("Narmadapuram_MP", 22.75, 77.72),
        Region("Ludhiana_PB", 30.90, 75.85),
    ),
}
COMMODITIES = tuple(REGIONS)

# Exact commodity labels accepted from the price file. Deliberately exact, so
# "Onion Green", "Sweet Potato", "Wheat Atta" and "Rice Bran" stay out.
COMMODITY_LABELS = {c: {c} for c in COMMODITIES}

# Sec 7 regime risk: annotation only, never a model input. Checked in Nov 2026
# against the notification texts (via mirrors of the official notices).
POLICY_EVENTS = (
    ("2019-09-29", "onion", "Onion export ban"),                   # DGFT Notification 21/2015-20
    ("2020-09-14", "onion", "Onion export ban"),                   # DGFT Notification 31/2015-20
    ("2022-05-13", "wheat", "Wheat export ban"),                   # DGFT Notification 06/2015-20
    ("2023-07-20", "rice", "Non-basmati white rice export ban"),   # DGFT Notification 20/2023
    ("2023-08-19", "onion", "40% onion export duty"),              # Customs Notification 48/2023
    # News reports only; may be dated 7 Dec (issued late on 7 Dec). Confirm on the DGFT site.
    ("2023-12-08", "onion", "Onion export ban"),
)

NEWS_START = pd.Timestamp("2015-02-18")  # GDELT 2.0 start


@dataclass
class Config:
    horizons: tuple[int, ...] = (1, 2, 4)            # Sec 4.5
    start: pd.Timestamp = NEWS_START                 # Sec 5.1
    validation_year: int = 2023                      # Sec 5.4
    test_years: tuple[int, ...] = (2024, 2025)       # Sec 5.4
    holdout_year: int = 2026                         # Sec 5.1

    # Sec 5.3 spike labels
    label_rule: str = "either"                       # threshold | percentile | either
    spike_threshold: float = 0.15
    spike_percentile: float = 95.0
    sensitivity_rules: tuple[str, ...] = ("threshold", "percentile", "either")
    min_train_positives: int = 15                    # below this: fall back, then drop
    min_train_episodes: int = 3

    # Sec 5.4 preprocessing
    ffill_limit_weeks: int = 2

    # Sec 4.3 conformal layer
    calibration_weeks: int = 104
    conformal_decay: float = 0.995                   # weight per week of calibration age
    high_alert_level: float = 0.10                   # graded alert levels
    elevated_alert_level: float = 0.20
    coverage_levels: tuple[float, ...] = (0.80, 0.90, 0.95)

    # Sec 4.5 evaluation
    false_alarm_rate: float = 0.10
    bootstrap_samples: int = 300
    bootstrap_block_weeks: int = 8
    seed: int = 42

    # Agent layer cost control (Sec 6)
    llm_max_calls: int = 200

    extra: dict = field(default_factory=dict)
