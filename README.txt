In-N-Out Part 1 r2 (Nov 18) — replaces innout-r1 (includes everything from r1)

1) In the In-N-Out code folder (next to burgers_clean.py):
   - fix_innout_charts_r1.py  (skip if you already ran it; it refuses a second run)
   - innout_coverage.py       (new; reads innout_log_2026.json + new-exports/, never modifies them)
   Make a folder named new-exports there and put the 15 October JSON files in it (unchanged).
   Run:  python fix_innout_charts_r1.py
         python burgers_clean.py
         python innout_coverage.py

2) Convert 5 PNGs from images/ to WebP, rename, put in data-web/images:
   counter_burst_sizes.png                 -> innout-counter-burst-sizes.webp
   observation_minutes_by_hour.png         -> innout-observed-minutes-by-hour.webp
   throughput_by_hour.png                  -> innout-throughput-by-hour.webp
   simultaneous_throughput_comparison.png  -> innout-drive-counter-same-periods.webp
   observation_coverage_weekday_hour.png   -> innout-coverage-weekday-hour.webp

3) projects/in-n-out-data-collection.html -> replaces data-web/projects/in-n-out-data-collection.html
   SHA-256: 7315f8501542806e859c31cd783e73924383b8f08412b24ff937b20df83efda4
   New section 10 "A Second Round of Observation" (+ TOC entry; old 10-12 renumbered 11-13),
   coverage heatmap, closing paragraph updated. r1 changes kept (4 charts, 3 boxes removed).

October numbers (checked): 15 exports = 4 cumulative chains, finals 10-08_172811, 10-09_202921,
10-15_180350, 10-25_153637; 2,555 events, no overlap with Aug-Sep; 1,027 cars, 678 announcements;
12 timer pauses (76.5 min) removed; weekday 12-5 PM observation 2.4 h -> +20.5 h;
table samples 11 -> +157; fries samples 31; counter customers marked 18, picked up 14.
Coverage script reproduces burgers_clean.py's Aug-Sep observed minutes within 0.5%.
No images included.
