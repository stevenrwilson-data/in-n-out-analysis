# innout_coverage.py
# Observation coverage by weekday and hour, before and after the October sessions.
# Run in the In-N-Out folder:  python innout_coverage.py
# Reads (never modifies): innout_log_2026.json (Aug 17 - Sep 6) and the four
# October export files listed below. Writes csv/coverage_by_weekday_hour.csv and
# images/observation_coverage_weekday_hour.png.
#
# Coverage uses the same window rules as burgers_clean.py: drive-thru windows break
# on gaps over 10 minutes between cars, counter windows on gaps over 20 minutes
# between orders; a timer start within 8 minutes before (or a timer end within 10
# minutes after) a window extends it. October timer pauses are removed.
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "srw-charts.mplstyle")

OCTOBER_FILES = [  # the last export of each October chain holds the whole chain
    "In_n_Out_log_2026-10-08_172811.json",
    "In_n_Out_log_2026-10-09_202921.json",
    "In_n_Out_log_2026-10-15_180350.json",
    "In_n_Out_log_2026-10-25_153637.json",
]

def load_events():
    rows = []
    combined = json.loads((HERE / "innout_log_2026.json").read_text(encoding="utf-8"))
    for i, s in enumerate(combined["sessions"]):
        if i == 3:  # Aug 19 development/test export, excluded as in burgers_clean.py
            continue
        ev = s["events"] if "events" in s else s["original"]["events"]
        for e in ev:
            rows.append({**e, "chain": f"aug-sep-{i}", "period": "Aug 17 – Sep 6"})
    for f in OCTOBER_FILES:
        for e in json.loads((HERE / "new-exports" / f).read_text(encoding="utf-8"))["events"]:
            rows.append({**e, "chain": f, "period": "Oct 6 – 17"})
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/Los_Angeles")
    return df

def windows(df, mode, kind, max_gap):
    out = []
    timers = df[df["kind"].isin(["timer_start", "timer_end"])].copy()
    timers["tm"] = timers["run_mode"].fillna(timers["mode"])
    for chain, ev in df[df["kind"] == kind].groupby("chain"):
        if kind == "order" and "counted" in ev:
            ev = ev[ev["counted"].fillna(1) > 0]
        t = ev["timestamp"].sort_values()
        seg = (t.diff().dt.total_seconds().div(60).fillna(np.inf) > max_gap).cumsum()
        tc = timers[(timers["chain"] == chain) & (timers["tm"] == mode)]
        starts = tc.loc[tc["kind"] == "timer_start", "timestamp"]
        ends = tc.loc[tc["kind"] == "timer_end", "timestamp"]
        for _, g in t.groupby(seg):
            a, b = g.min(), g.max()
            s = starts[starts <= a]
            if len(s) and (a - s.max()).total_seconds() / 60 <= 8:
                a = s.max()
            e = ends[ends >= b]
            if len(e) and (e.min() - b).total_seconds() / 60 <= 10:
                b = e.min()
            out.append((chain, a, b))
    return out

def pauses(df):
    p = []
    for chain, ev in df[df["kind"].isin(["timer_paused", "timer_resumed"])].sort_values("timestamp").groupby("chain"):
        open_at = None
        for r in ev.itertuples():
            if r.kind == "timer_paused":
                open_at = r.timestamp
            elif open_at is not None:
                p.append((open_at, r.timestamp)); open_at = None
    return p

def minus(wins, gaps):
    out = []
    for chain, a, b in wins:
        pieces = [(a, b)]
        for s, e in gaps:
            nxt = []
            for l, r in pieces:
                if e <= l or s >= r:
                    nxt.append((l, r))
                else:
                    if l < s: nxt.append((l, s))
                    if e < r: nxt.append((e, r))
            pieces = nxt
        out += [(chain, l, r) for l, r in pieces if r > l]
    return out

def hourly(wins, mode, period):
    rows = []
    for chain, a, b in wins:
        h = a.floor("h")
        while h < b:
            l, r = max(a, h), min(b, h + pd.Timedelta(hours=1))
            hr = h.hour if h.hour >= 10 else (h.hour + 24 if h.hour < 2 else None)
            if r > l and hr is not None:
                day = (h - pd.Timedelta(hours=2))
                rows.append({"period": period, "mode": mode, "operating_hour": hr,
                             "weekday": day.dayofweek, "minutes": (r - l).total_seconds() / 60})
            h += pd.Timedelta(hours=1)
    return rows

df = load_events()
gaps = pauses(df)
rows = []
for period, d in df.groupby("period"):
    for mode, kind, gap in [("drive_thru", "car", 10), ("counter", "order", 20)]:
        rows += hourly(minus(windows(d, mode, kind, gap), gaps), mode, period)
cov = pd.DataFrame(rows)
(HERE / "csv").mkdir(exist_ok=True)
table = cov.groupby(["period", "mode", "weekday", "operating_hour"])["minutes"].sum().reset_index()
table.to_csv(HERE / "csv" / "coverage_by_weekday_hour.csv", index=False)

print("Observed hours by period and channel:")
print(cov.groupby(["period", "mode"])["minutes"].sum().div(60).round(2))
print(f"Timer pauses removed: {len(gaps)} ({sum((e-s).total_seconds() for s,e in gaps)/60:.1f} min)")

# ---- chart: combined drive-thru + counter minutes, before vs after October ----
hours = list(range(10, 25))
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
def grid(sel):
    g = sel.groupby(["weekday", "operating_hour"])["minutes"].sum().unstack(fill_value=0)
    return g.reindex(index=range(7), columns=hours, fill_value=0)
first = grid(cov[cov["period"] == "Aug 17 – Sep 6"])
both = grid(cov)
vmax = both.to_numpy().max()
labels = ["10a","11a","12p","1p","2p","3p","4p","5p","6p","7p","8p","9p","10p","11p","12a"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#0B2A38")
for ax, g, title in [(axes[0], first, "Aug 17 – Sep 6"), (axes[1], both, "With Oct 6 – 17 added")]:
    m = np.ma.masked_equal(g.to_numpy(), 0)
    im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks(range(len(hours))); ax.set_xticklabels(labels)
    ax.set_yticks(range(7)); ax.set_yticklabels(days)
    ax.grid(False)
    ax.set_xticks(np.arange(-.5, len(hours)), minor=True); ax.set_yticks(np.arange(-.5, 7), minor=True)
    ax.grid(which="minor", color="#041F2C", linewidth=1.2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01)
cb.set_label("Observed minutes")
fig.suptitle("Observation Coverage by Weekday and Hour", color="#E0D68A", fontweight="bold")
(HERE / "images").mkdir(exist_ok=True)
fig.savefig(HERE / "images" / "observation_coverage_weekday_hour.png", dpi=200)
print("Saved images/observation_coverage_weekday_hour.png")
