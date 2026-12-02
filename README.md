# In-N-Out Business Data

What can drive-thru departures and counter pickup announcements reveal about throughput, order timing, customer waits and daily revenue at one Southern California In-N-Out?

**Full write-up:** https://srw-data-portfolio.pages.dev/projects/in-n-out-analysis.html

## Data

One observer used a custom web logger from August 17 through September 6 and October 6 through October 17, 2026. Order composition sampling continued through October 25. Across 29 operating days, the dataset includes 2,412 completed cars and 1,641 corrected counter orders. A 30-minute repeat rule removed 84 repeat announcements. Rate calculations excluded 14 observer pauses totaling 81.2 minutes and completions logged during those pauses.

## Methods

- Calculated completions per observed hour and compared channels during periods when both were visible. Hourly rates required at least 10 minutes of observation.
- Compared drive-thru completion intervals with an exponential timing model and tested how counter batching changed with the announcement grouping window.
- Measured waits by following individual cars from parking-lot entry to departure and counter customers from ordering to pickup.
- Estimated daily revenue from observed throughput and posted menu prices, with sensitivity analysis, bootstrap likelihoods for order size and a 10,000-day simulation.

## Key findings

- Across 29.8 hours of simultaneous observation, the drive-thru completed 26% more orders per observed hour than the counter.
- With a 10-second grouping window, 41.7% of counter orders were released in groups of two or more.
- Median recorded waits were 15.8 minutes for 18 drive-thru cars and 13.2 minutes for 13 counter customers.
- Assuming two #1 combos per order ($23.63), the store takes in about $32,900 per day. Across 10,000 simulated days the median was $35,817, and the assumption sat below 93% of them.

## Repository contents

- `burgers_clean.py` — cleans the August–September logs and produces the first-round analysis.
- `burgers_clean_r9.py` — combines both observation rounds and analyzes throughput, timing, waits and revenue.
- `innout_coverage.py` — observation coverage by weekday and hour.
- `fix_innout_charts_r1.py` — one-time chart-style fix for the first-round script.
- `new-exports/` — the four October log exports.
- `srw-charts.mplstyle` — chart style used by the scripts.
- `csv/` — analysis outputs; files prefixed `combined_` come from both rounds.
- `images/` — figures.

The raw August–September log (`innout_log_2026.json`) is not included in this repository.

## How to run

Use Python with NumPy, pandas, Matplotlib and SciPy. Place `innout_log_2026.json` beside `burgers_clean_r9.py`, keep `srw-charts.mplstyle` and the `new-exports/` folder in place, then run `python burgers_clean_r9.py` from the script directory.

## Limitations

- One observer studied one restaurant. Late-night and 10–11 AM coverage was thin.
- Without staffing records or kitchen timestamps, observed throughput cannot establish maximum capacity or whether drive-thru orders receive priority.
- Drive-thru waits exclude time spent queued on the street. Counter waits cover only customers the observer could follow through pickup.
