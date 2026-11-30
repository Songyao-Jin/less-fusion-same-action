#!/usr/bin/env python
"""Aggregate a results.jsonl produced by inference_full_eval.py into a summary.

Reports:
  - Per-task success rate (grouped by task_config)
  - Per-config mean (equal-weight across tasks within that config)
  - Overall mean (equal-weight across all (task_config, task) subcategories)

Usage:
    python aggregate_eval_results.py path/to/results.jsonl [path/to/summary.json]
"""

import json
import sys
from pathlib import Path


def aggregate(results_jsonl: Path) -> dict:
    entries: list[dict] = []
    with open(results_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    # Entries without rollouts (crashed pairs written by older versions) must not enter the averages.
    skipped = [e for e in entries if e.get("error") or int(e.get("test_num", 0)) <= 0]
    if skipped:
        print(f"WARNING: {len(skipped)} entries without rollouts excluded from the averages", file=sys.stderr)
        entries = [e for e in entries if not (e.get("error") or int(e.get("test_num", 0)) <= 0)]

    # Group by task_config
    per_config: dict[str, list[dict]] = {}
    for e in entries:
        per_config.setdefault(e["task_config"], []).append(e)

    config_means: dict[str, float] = {}
    per_config_task_lists: dict[str, list[dict]] = {}
    for cfg, rows in per_config.items():
        rates = [r["success_rate"] for r in rows]
        config_means[cfg] = float(sum(rates) / len(rates)) if rates else 0.0
        per_config_task_lists[cfg] = [
            {
                "task_idx": r["task_idx"],
                "task_name": r["task_name"],
                "suc": r["suc"],
                "test_num": r["test_num"],
                "success_rate": r["success_rate"],
            }
            for r in sorted(rows, key=lambda x: x["task_idx"])
        ]

    all_rates = [e["success_rate"] for e in entries]
    overall_mean = float(sum(all_rates) / len(all_rates)) if all_rates else 0.0

    return {
        "num_entries": len(entries),
        "num_skipped": len(skipped),
        "config_means": config_means,
        "overall_mean": overall_mean,
        "per_config": per_config_task_lists,
    }


def print_table(summary: dict) -> None:
    print()
    print(f"{'config':<18} {'idx':>4} {'task_name':<30} {'suc/total':>12} {'rate':>8}")
    print("-" * 78)
    for cfg, rows in summary["per_config"].items():
        for r in rows:
            rate_str = f"{r['success_rate'] * 100:.1f}%"
            suc_str = f"{r['suc']}/{r['test_num']}"
            print(f"{cfg:<18} {r['task_idx']:>4} {r['task_name']:<30} {suc_str:>12} {rate_str:>8}")
        print("-" * 78)
    print()
    for cfg, m in summary["config_means"].items():
        print(f"  {cfg} mean: {m * 100:.2f}%")
    print(f"  overall mean: {summary['overall_mean'] * 100:.2f}%")
    print()


def aggregate_and_write(results_jsonl: Path, summary_path: Path) -> dict:
    summary = aggregate(results_jsonl)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print_table(summary)
    return summary


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    results_jsonl = Path(sys.argv[1])
    summary_path = (
        Path(sys.argv[2]) if len(sys.argv) >= 3 else results_jsonl.parent / "summary.json"
    )
    aggregate_and_write(results_jsonl, summary_path)
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
