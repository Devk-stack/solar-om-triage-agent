"""Generate a SYNTHETIC solar fleet dataset with injected, known faults.

All data here is simulated. Nothing is real plant data. Ground truth for the
injected faults is written to data/ground_truth.json so the agent can be graded.
"""
import json, pathlib
import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent
rng = np.random.default_rng(42)
DAYS = 90
dates = pd.date_range("2026-09-01", periods=DAYS, freq="D")

SITES = [
    ("TX-01", "Pecos, TX", 50.0), ("TX-02", "Abilene, TX", 35.0),
    ("TX-03", "Lubbock, TX", 60.0), ("AZ-01", "Casa Grande, AZ", 45.0),
    ("AZ-02", "Yuma, AZ", 30.0), ("NM-01", "Las Cruces, NM", 40.0),
    ("CA-01", "Kern, CA", 55.0), ("NV-01", "Boulder City, NV", 70.0),
    ("OK-01", "Altus, OK", 25.0), ("CO-01", "Pueblo, CO", 20.0),
    ("FL-01", "Polk, FL", 38.0), ("GA-01", "Albany, GA", 28.0),
]

# Injected faults: site -> (type, start_day, severity = fraction of output lost)
FAULTS = {
    "TX-02": ("inverter_outage", 62, 0.25),
    "AZ-01": ("soiling", 20, 0.12),
    "NV-01": ("string_fault", 45, 0.08),
    "FL-01": ("tracker_stuck", 70, 0.15),
}

rows = []
for sid, loc, mwac in SITES:
    base_irr = rng.uniform(5.2, 6.8)  # kWh/m2/day
    for i, d in enumerate(dates):
        irr = max(0.5, rng.normal(base_irr, 0.7))
        expected_mwh = mwac * irr * 0.82  # PR 0.82 -> MWh/day
        loss = 0.0
        if sid in FAULTS and i >= FAULTS[sid][1]:
            loss = FAULTS[sid][2]
            if FAULTS[sid][0] == "soiling":
                loss *= min(1.0, (i - FAULTS[sid][1]) / 40 + 0.4)
        actual = expected_mwh * (1 - loss) * rng.normal(1.0, 0.015)
        rows.append((sid, loc, mwac, d.date().isoformat(), round(irr, 3),
                     round(expected_mwh, 2), round(actual, 2)))

df = pd.DataFrame(rows, columns=["site_id", "location", "mw_ac", "date",
                                 "irradiance_kwh_m2", "expected_mwh", "actual_mwh"])
df.to_csv(OUT / "fleet_daily.csv", index=False)
truth = {k: {"fault": v[0], "start_date": dates[v[1]].date().isoformat(), "severity": v[2]}
         for k, v in FAULTS.items()}
(OUT / "ground_truth.json").write_text(json.dumps(truth, indent=2))
print(f"wrote {len(df)} rows for {len(SITES)} sites; faults at {sorted(truth)}")
