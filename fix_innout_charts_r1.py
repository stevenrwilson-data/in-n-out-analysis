# fix_innout_charts_r1.py
# Run in the In-N-Out folder (next to burgers_clean.py):  python fix_innout_charts_r1.py
# Chart-only edits, no analysis changes:
#   1. Hourly charts stop at the last observed hour (drops the empty 1 AM slot).
#   2. Burst-size chart: whole-number x ticks, title case.
from pathlib import Path
import shutil

f = Path("burgers_clean.py")
s = f.read_text(encoding="utf-8")
if "# r1: trim empty hours" in s:
    raise SystemExit("Already patched. Nothing changed.")

edits = [
    ("bar_width = 0.38\n",
     "bar_width = 0.38\n"
     "# r1: trim empty hours from the hourly charts\n"
     "_observed = ((hourly_throughput['drive_minutes'] > 0) | (hourly_throughput['counter_minutes'] > 0)).to_numpy()\n"
     "last_observed_x = int(_observed.nonzero()[0].max())\n"),
    ("ax.set_title('Completed Orders per Observed Hour', fontfamily=SRW_FONT)\n",
     "ax.set_title('Completed Orders per Observed Hour', fontfamily=SRW_FONT)\n"
     "ax.set_xlim(-0.6, last_observed_x + 0.6)\n"),
    ("ax.set_title('Observed Minutes by Operating Hour', fontfamily=SRW_FONT)\n",
     "ax.set_title('Observed Minutes by Operating Hour', fontfamily=SRW_FONT)\n"
     "ax.set_xlim(-0.6, last_observed_x + 0.6)\n"),
    ("axes[0].set_title('Orders announced together', fontfamily=SRW_FONT)\n",
     "axes[0].set_title('Orders Announced Together', fontfamily=SRW_FONT)\n"
     "axes[0].set_xticks(announcement_summary['orders_in_announcement'])\n"),
    ("axes[1].set_title('Counter burst-size distributions', fontfamily=SRW_FONT)\n",
     "axes[1].set_title('Counter Burst-Size Distributions', fontfamily=SRW_FONT)\n"
     "axes[1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))\n"),
]
# These two lines appear once in each hourly chart (2 matches expected).
twice = [
    ("ax.set_xticks(x_positions)\n",
     "ax.set_xticks(x_positions[:last_observed_x + 1])\n"),
    ("ax.set_xticklabels(rate_labels, rotation=45, ha='right')\n",
     "ax.set_xticklabels(rate_labels[:last_observed_x + 1], rotation=45, ha='right')\n"),
]
for old, new in twice:
    n = s.count(old)
    if n != 2:
        raise SystemExit(f"Expected 2 matches, found {n}: {old.strip()[:60]}. Nothing changed.")
for old, new in edits:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"Expected 1 match, found {n}: {old.strip()[:60]}. Nothing changed.")
for old, new in edits + twice:
    s = s.replace(old, new)

shutil.copy2(f, "burgers_clean_before_r1.py")
f.write_text(s, encoding="utf-8")
print("Patched burgers_clean.py (9 edits). Backup: burgers_clean_before_r1.py")
