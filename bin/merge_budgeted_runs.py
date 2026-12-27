"""
Merge budgeted UQ runs made in chunks into one set of results.

A large experiment can be split into runs of run_budgeted_uq_experiments.py
that cover different macro-replication ids (--macro-rep-start) and share one
saved pilot (--pilot-dir). This script checks that the runs belong together,
combines their macro-replication rows, and rebuilds the summary CSV and the
post-hoc pilot check from all rows, as if they came from one run.

Example usage (from sparow/bin)
-----
python -m merge_budgeted_runs RUN_DIR_1 RUN_DIR_2 --out MERGED_DIR
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from sparow.conf_intervals.experiment_helpers import write_csv, write_debug_json
from sparow.conf_intervals.pyapprox_helpers import check_same_xhat, posthoc_pilot_check

# same summary function as the run script, so merged and single-run summaries are computed identically
from sparow.conf_intervals.macrorep_helpers import summarize_macrorep_rows

# settings that may differ between chunks: they only say which ids a chunk ran, and how
SETTINGS_ALLOWED_TO_DIFFER = {"macro_replications", "macro_rep_start", "workers", "pilot_dir"}

# list-valued columns, written by csv as str(list), which is also valid JSON
LIST_COLUMNS = ("acv_F_values", "acv_G_paired_values")


def parse_args():
    parser = argparse.ArgumentParser(description="Merge chunked budgeted UQ runs.")
    parser.add_argument("run_dirs", nargs="+", help="Run folders to merge.")
    parser.add_argument("--out", required=True, help="Folder for the merged CSVs and plots.")
    # file names default to the ones run_budgeted_uq_experiments.sh writes
    parser.add_argument("--macro-csv", default="budgeted_uq_macrorep.csv")
    parser.add_argument("--summary-csv", default="budgeted_uq_summary.csv")
    parser.add_argument("--debug-json", default="budgeted_uq_debug.json")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def parse_cell(text: str):
    """
    Convert one CSV cell back to the Python value the run wrote.

    write_csv stores str(value), and str() of a Python float reads back
    exactly, so the merged summary equals the one a single run would give.
    """
    # booleans first: "True"/"False" would otherwise stay strings
    if text in ("True", "False"):
        return text == "True"
    # int before float, so counts like m_paired stay integers
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    # anything else (e.g. lf_model_type, the list columns) stays text for now
    return text


def read_macro_rows(path: Path):
    """Read one run's macro-replication CSV into row dicts with their original types."""
    # newline="" lets csv handle the quoted list cells, which contain commas
    with open(path, newline="") as f:
        rows = [{key: parse_cell(value) for key, value in row.items()} for row in csv.DictReader(f)]
    # the paired gaps are needed as numbers, because posthoc_pilot_check pools them
    for row in rows:
        for column in LIST_COLUMNS:
            row[column] = json.loads(row[column])
    return rows


def check_runs_match(debug_by_dir):
    """
    Raise ValueError unless all runs used the same settings, pilot and xhat.

    Mixing runs with different models, budgets, pilots or candidate solutions
    would average results that answer different questions.
    """
    # every run is compared with the first; matching the first means matching each other
    first_dir, first = next(iter(debug_by_dir.items()))
    for run_dir, debug in debug_by_dir.items():
        # older debug JSONs don't store xhat, so it can't be checked
        if "xhat" not in debug:
            raise ValueError(
                f"{run_dir} has no xhat in its debug JSON; it was made before chunked runs were supported."
            )

        # same model, solver, seeds, n and budget lists, N_pilot, ...
        differences = [
            key
            for key in sorted(set(first["settings"]) | set(debug["settings"]))
            if key not in SETTINGS_ALLOWED_TO_DIFFER
            and first["settings"].get(key) != debug["settings"].get(key)
        ]
        if differences:
            raise ValueError(f"{run_dir} and {first_dir} differ in settings: {differences}.")

        # same pilot: compare its numbers rather than its path, so moved folders still merge
        pilot_numbers = lambda d: {
            n: (p["estimated_hf_cost"], p["estimated_lf_cost"], p["pilot_rho_hat"])
            for n, p in d["pilot_by_n"].items()
        }
        if pilot_numbers(debug) != pilot_numbers(first):
            raise ValueError(f"{run_dir} and {first_dir} used different pilots.")

        # same xhat, allowing floating-point noise
        check_same_xhat(first["xhat"], debug["xhat"])


def main():
    """Validate the runs, merge their rows, and write the merged CSVs and plots."""
    args = parse_args()
    run_dirs = [Path(d) for d in args.run_dirs]
    out_dir = Path(args.out)

    # check that the runs belong together before reading any results
    debug_by_dir = {}
    for run_dir in run_dirs:
        with open(run_dir / args.debug_json) as f:
            debug_by_dir[run_dir] = json.load(f)
    check_runs_match(debug_by_dir)

    rows, failed_rows, seen = [], [], {}
    for run_dir in run_dirs:
        # failures are listed only in the debug JSON; older runs have no list, so use an empty one
        run_failed = debug_by_dir[run_dir].get("failed_macro_reps", [])
        # failures are included, so the check below also catches a repeated id that failed
        for row in read_macro_rows(run_dir / args.macro_csv) + run_failed:
            key = (row["n"], row["budget"], row["macro_replication"])
            # the same id twice means the same batches twice: not independent replications
            if key in seen:
                raise ValueError(
                    f"Macro-replication (n, budget, id) = {key} is in both {seen[key]} and {run_dir}."
                )
            seen[key] = run_dir
            # failures have no results to average, so they are only counted (R_failed)
            (failed_rows if row.get("failed", False) else rows).append(row)
    # same row order as a single run, whatever order the folders were given in
    rows.sort(key=lambda r: (r["n"], r["budget_index"], r["macro_replication"]))

    # all runs' settings matched above, so the first run's stand for all of them
    first_settings = next(iter(debug_by_dir.values()))["settings"]

    out_dir.mkdir(parents=True, exist_ok=True)
    macro_csv = out_dir / args.macro_csv
    summary_csv = out_dir / args.summary_csv
    write_csv(rows, macro_csv)
    # recomputed from all rows: averages and variances can't be combined from per-run summaries
    write_csv(summarize_macrorep_rows(rows, failed_rows), summary_csv)
    # the check compares one shared pilot with all rows, so it needs a shared pilot
    if first_settings["reuse_pilot_across_macroreps"]:
        write_csv(posthoc_pilot_check(rows), out_dir / "posthoc_pilot_check.csv")

    # record where the merged rows came from, since the merged folder has no debug JSON of its own
    write_debug_json(
        {
            "merged_from": [str(d.resolve()) for d in run_dirs],
            "num_macro_rows": len(rows),
            "settings": first_settings,
            "xhat": next(iter(debug_by_dir.values()))["xhat"],
        },
        out_dir / "merge_info.json",
    )
    # show the failures too, so missing rows don't go unnoticed
    print(
        f"Merged {len(rows)} macro-replication rows from {len(run_dirs)} runs into {out_dir} "
        f"({len(failed_rows)} failed macro-replications)"
    )

    if not args.no_plots:
        # the plot script runs at import and reads its CSV path from argv, so run it as a script
        plot_script = Path(__file__).resolve().parent / "plot_budgeted_uq_results.py"
        subprocess.run([sys.executable, str(plot_script), str(summary_csv)], check=True)


if __name__ == "__main__":
    main()
