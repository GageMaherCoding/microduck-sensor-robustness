"""Summarize paired Microduck recovery results, including the fall tradeoffs."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import fmean


def means(rows: list[dict[str, str]], horizon: str) -> dict[str, float | int | str]:
    paired = [row for row in rows if int(row[f"paired_{horizon}_steps"]) > 0]
    values: dict[str, float | int | str] = {f"{horizon}_pairs": len(paired)}
    for population in ("", "stop_"):
        for direction in ("linear_m_s", "yaw_rad_s"):
            key = f"{population}{horizon}_{direction}"
            values[key] = round(fmean(float(row[key]) for row in paired), 6) if paired else ""
    return values


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str | int | float]]:
    def scenario(row):
        return row["seed"], row["onset_step"], row["gap_steps"]

    baseline = {scenario(row): row["fell"] == "True" for row in rows if row["arm"] == "request_stop"}
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        key = (*scenario(row), row["arm"])
        if key in seen:
            raise ValueError(f"Repeated trial for {key}.")
        seen.add(key)
        gap = int(row["gap_steps"])
        grouped[(gap, row["arm"])].append(row)
        if match := re.fullmatch(r"ppo_\d+_(clean|fault|combined)", row["arm"]):
            grouped[(gap, f"ppo_pooled_{match[1]}")].append(row)

    output = []
    for (gap, arm), cases in sorted(grouped.items()):
        outcomes = [(row["fell"] == "True", baseline[scenario(row)]) for row in cases]
        output.append({
            "gap_steps": gap,
            "arm": arm,
            "trials": len(cases),
            "falls": sum(fell for fell, _ in outcomes),
            "pre_gap_falls": sum(row["pre_gap_fall"] == "True" for row in cases),
            "falls_by_recovery": sum(row["fell_by_recovery"] == "True" for row in cases),
            "stop_falls": sum(fell for _, fell in outcomes),
            "falls_prevented_vs_stop": sum(stop and not trial for trial, stop in outcomes),
            "falls_introduced_vs_stop": sum(trial and not stop for trial, stop in outcomes),
            **means(cases, "gap"),
            **means(cases, "recovery"),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.trials.open(newline="", encoding="utf-8") as source:
        rows = summarize(list(csv.DictReader(source)))
    if not rows:
        parser.error("The input has no results.")
    with args.out.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
