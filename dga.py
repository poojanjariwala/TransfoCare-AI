# OWNER: Henali
# Domain rules: Duval, IEC ratios, Health Index, trend, trust gate, input checks
# Rehearsal build made with AI help (Claude). Write fresh code at the finale.

"""Core rules: features, Duval Triangle 1, IEC 60599 ratios, Health Index, trend, actions."""
import numpy as np, pandas as pd

GASES = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]
CLASSES = ["PD", "D1", "D2", "T1/T2", "T3"]
NAMES = {"Normal": "No fault indicated", "PD": "Partial discharge", "D1": "Low-energy discharge",
         "D2": "High-energy arcing", "T1/T2": "Overheating below 700 C",
         "T3": "Overheating above 700 C", "DT": "Mixed thermal + discharge", "ND": "Not determined"}
# Upper limit (ppm) of conditions 1, 2, 3 after IEEE C57.104-2008. Verify against the standard.
LIMITS = {"H2": (100, 700, 1800), "CH4": (120, 400, 1000), "C2H6": (65, 100, 150),
          "C2H4": (50, 100, 200), "C2H2": (1, 9, 35)}
STATUS = ["Good", "Fair", "Poor", "Critical"]

def features(df):
    g = df[GASES].astype(float).clip(lower=0)
    total = g.sum(axis=1) + 1e-9
    x = pd.DataFrame(index=g.index)
    for c in GASES:
        x[f"log_{c}"] = np.log10(g[c] + 1)
        x[f"pct_{c}"] = g[c] / total
    for a, b in [("C2H2", "C2H4"), ("CH4", "H2"), ("C2H4", "C2H6")]:
        x[f"ratio_{a}/{b}"] = np.log10((g[a] + 1) / (g[b] + 1))
    return x

def duval(s):
    total = s["CH4"] + s["C2H4"] + s["C2H2"]
    if total <= 0:
        return "ND"
    m, e, a = (100 * s[k] / total for k in ("CH4", "C2H4", "C2H2"))
    if m >= 98: return "PD"
    if a < 4 and e < 50: return "T1/T2"
    if a < 15 and e >= 50: return "T3"
    if a >= 13 and e < 23: return "D1"
    if (a >= 13 and e < 40) or (a >= 29 and e >= 40): return "D2"
    return "DT"

def iec_ratio(s):
    if sum(s[g] for g in GASES) <= 0: return "ND"
    div = lambda a, b: s[a] / s[b] if s[b] > 0 else (np.inf if s[a] > 0 else 0)
    r1, r2, r3 = div("C2H2", "C2H4"), div("CH4", "H2"), div("C2H4", "C2H6")
    if r2 < 0.1 and r3 < 0.2: return "PD"
    if r1 > 1 and 0.1 <= r2 <= 0.5 and r3 > 1: return "D1"
    if 0.6 <= r1 <= 2.5 and 0.1 <= r2 <= 1 and r3 > 2: return "D2"
    if r1 < 0.2 and r2 > 1 and r3 > 4: return "T3"
    if r1 < 0.1 and r2 > 1 and r3 >= 1: return "T1/T2"
    if r2 > 1 and r3 < 1: return "T1/T2"
    return "ND"

def health(s):
    level, score = {}, {}
    for g, lim in LIMITS.items():
        level[g] = int(sum(s[g] > v for v in lim))
        score[g] = float(np.interp(s[g], [0, *lim, lim[-1] * 2, lim[-1] * 5], [100, 75, 50, 25, 10, 0]))
    worst = max(level.values())
    vals = list(score.values())
    blended = 0.55 * min(vals) + 0.45 * (sum(vals) / len(vals))
    return round(blended), STATUS[worst], level

def trend(hist):
    """Fast risers: (gas, ppm per 30 days). Fires from half the first limit, so it warns early.
    Both thresholds (10% per month, half the limit) are team defaults, not from a standard."""
    h = hist.sort_values("date")
    days = (h["date"] - h["date"].iloc[0]).dt.days.to_numpy(float)
    if len(h) < 2 or np.ptp(days) == 0:
        return []
    out = []
    for g in GASES:
        slope = np.polyfit(days, h[g].to_numpy(float), 1)[0] * 30
        if slope > 0.10 * max(h[g].mean(), 1) and h[g].iloc[-1] > 0.5 * LIMITS[g][0]:
            out.append((g, round(float(slope), 1)))
    return out

def weeks_to_critical(latest, rising):
    """Straight-line estimate of weeks until each rising gas crosses its critical limit (0 = already over)."""
    return {g: max(0.0, round((LIMITS[g][2] - latest[g]) / v * 30 / 7, 1)) for g, v in rising if v > 0}

def gate(ai, duval_zone):
    """Trust gate: answer automatically only when the AI and Duval agree."""
    return "AGREE" if ai == duval_zone else "REVIEW"

def action(status, fault, rising):
    """fault is None when the methods disagree, so no fault-specific advice is given."""
    text = {"Good": "Continue routine sampling (about every 12 months).",
            "Fair": "Resample within 3 months and watch the rising gases.",
            "Poor": "Resample within 1 month, plan an inspection and reduce load if possible.",
            "Critical": "Resample immediately and have an expert assess taking the unit out of service."}[status]
    if rising and status == "Good":
        text = "Resample within 3 months."
    text += {"PD": " Check moisture and insulation; consider a PD test.",
             "D1": " Check tap changer, bushings and loose connections.",
             "D2": " Possible arcing: treat as urgent, test winding resistance and insulation.",
             "T1/T2": " Check cooling system and loading.",
             "T3": " Check joints and contacts with winding resistance and thermography."}.get(fault, "")
    if rising:
        text += " Gas levels are rising: shorten the sampling interval."
    return text

def clean_history(df):
    """Validate an uploaded table. Returns a clean, sorted copy or raises ValueError."""
    names = ["transformer_id", "date", *GASES]
    df = df.rename(columns=lambda c: str(c).strip())
    df = df.rename(columns={c: n for c in df.columns for n in names if c.lower() == n.lower()})
    missing = [c for c in ["date", *GASES] if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if df.columns.duplicated().any():
        raise ValueError("A column appears twice.")
    df = df[[c for c in names if c in df.columns]].dropna(how="all").copy()
    if df.empty:
        raise ValueError("The file has no data rows.")
    if "transformer_id" not in df:
        df.insert(0, "transformer_id", "T1")
    if df["transformer_id"].isna().any():
        raise ValueError("Every row needs a transformer_id.")
    df["transformer_id"] = df["transformer_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="%Y-%m-%d")
    if df["date"].isna().any():
        raise ValueError("Every date must look like 2026-12-31.")
    for g in GASES:
        df[g] = pd.to_numeric(df[g], errors="coerce")
    values = df[GASES].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Every gas value must be a number, zero or higher.")
    if df.duplicated(["transformer_id", "date"]).any():
        raise ValueError("Use one row per transformer per date.")
    return df.sort_values(["transformer_id", "date"]).reset_index(drop=True)

def rank_fleet(df):
    """Most urgent transformer first: worst status, then rising gases, then lowest score."""
    rows = []
    for tid, h in df.groupby("transformer_id"):
        latest = h.iloc[-1][GASES].astype(float).to_dict()
        score, status, _ = health(latest)
        rising = trend(h)
        rows.append({"transformer_id": tid, "status": status, "health": score,
                     "rising": ", ".join(g for g, _ in rising) or "-", "last_sample": h["date"].iloc[-1].date()})
    out = pd.DataFrame(rows)
    out["_s"] = out["status"].map(STATUS.index)
    out["_r"] = out["rising"] != "-"
    return out.sort_values(["_s", "_r", "health"], ascending=[False, False, True]).drop(columns=["_s", "_r"]).reset_index(drop=True)
