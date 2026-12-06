"""Deterministic tools the agent can call. No LLM logic lives here, so every
number the agent reports is traceable to code and data."""
import pathlib
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "fleet_daily.csv"
_df = None


def _load() -> pd.DataFrame:
    global _df
    if _df is None:
        _df = pd.read_csv(DATA, parse_dates=["date"])
        _df["pr_ratio"] = _df["actual_mwh"] / _df["expected_mwh"]
    return _df


def list_sites() -> list:
    d = _load().drop_duplicates("site_id")[["site_id", "location", "mw_ac"]]
    return d.to_dict("records")


def get_site_performance(site_id: str, days: int = 30) -> dict:
    d = _load()
    s = d[d.site_id == site_id].sort_values("date").tail(days)
    if s.empty:
        return {"error": f"unknown site {site_id}"}
    return {
        "site_id": site_id, "days": int(len(s)),
        "expected_mwh": round(float(s.expected_mwh.sum()), 1),
        "actual_mwh": round(float(s.actual_mwh.sum()), 1),
        "performance_ratio_vs_expected": round(float(s.actual_mwh.sum() / s.expected_mwh.sum()), 4),
        "first_date": s.date.min().date().isoformat(), "last_date": s.date.max().date().isoformat(),
    }


def find_underperformers(threshold: float = 0.95, days: int = 14) -> list:
    """Sites whose actual/expected over the last `days` falls below `threshold`."""
    out = []
    for site in _load().site_id.unique():
        p = get_site_performance(site, days)
        if p["performance_ratio_vs_expected"] < threshold:
            out.append(p)
    return sorted(out, key=lambda x: x["performance_ratio_vs_expected"])


def estimate_loss_start(site_id: str, window: int = 3, threshold: float = 0.95) -> dict:
    """First date after which a rolling `window`-day ratio stays below threshold."""
    s = _load()[_load().site_id == site_id].sort_values("date").reset_index(drop=True)
    roll = s.actual_mwh.rolling(window).sum() / s.expected_mwh.rolling(window).sum()
    below = roll < threshold
    for i in range(len(s)):
        if below.iloc[i:].all() and i >= window:
            return {"site_id": site_id, "loss_start_date": s.date[i - window + 1].date().isoformat()}
    return {"site_id": site_id, "loss_start_date": None}


def estimate_revenue_at_risk(site_id: str, days: int = 30, price_usd_per_mwh: float = 40.0) -> dict:
    p = get_site_performance(site_id, days)
    if "error" in p:
        return p
    lost = max(0.0, p["expected_mwh"] - p["actual_mwh"])
    return {"site_id": site_id, "days": days, "lost_mwh": round(lost, 1),
            "price_usd_per_mwh": price_usd_per_mwh, "revenue_at_risk_usd": round(lost * price_usd_per_mwh),
            "annualized_usd": round(lost * price_usd_per_mwh * 365 / days)}


def draft_work_order(site_id: str, suspected_cause: str, priority: str, actions: list) -> dict:
    if priority not in {"P1", "P2", "P3"}:
        return {"error": "priority must be P1, P2 or P3"}
    return {"work_order": {"site_id": site_id, "priority": priority,
                           "suspected_cause": suspected_cause, "actions": actions,
                           "status": "DRAFT - requires human approval"}}


REGISTRY = {f.__name__: f for f in (list_sites, get_site_performance, find_underperformers,
                                    estimate_loss_start, estimate_revenue_at_risk, draft_work_order)}

SCHEMAS = [
    {"name": "list_sites", "description": "List all sites with capacity.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_site_performance", "description": "Actual vs expected energy for one site over the last N days.",
     "input_schema": {"type": "object", "properties": {"site_id": {"type": "string"}, "days": {"type": "integer"}}, "required": ["site_id"]}},
    {"name": "find_underperformers", "description": "Sites below a performance-ratio threshold over the last N days.",
     "input_schema": {"type": "object", "properties": {"threshold": {"type": "number"}, "days": {"type": "integer"}}}},
    {"name": "estimate_loss_start", "description": "Estimate the date a site's output started falling below expected.",
     "input_schema": {"type": "object", "properties": {"site_id": {"type": "string"}}, "required": ["site_id"]}},
    {"name": "estimate_revenue_at_risk", "description": "Lost MWh and revenue for a site over the last N days.",
     "input_schema": {"type": "object", "properties": {"site_id": {"type": "string"}, "days": {"type": "integer"}, "price_usd_per_mwh": {"type": "number"}}, "required": ["site_id"]}},
    {"name": "draft_work_order", "description": "Draft (not dispatch) a maintenance work order. Always needs human approval.",
     "input_schema": {"type": "object", "properties": {"site_id": {"type": "string"}, "suspected_cause": {"type": "string"},
                      "priority": {"type": "string", "enum": ["P1", "P2", "P3"]}, "actions": {"type": "array", "items": {"type": "string"}}},
                      "required": ["site_id", "suspected_cause", "priority", "actions"]}},
]
