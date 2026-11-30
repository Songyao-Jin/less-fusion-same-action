"""
Aggregate Motus eval_pool_v2 results.

Reads <run-dir>/results.jsonl (one line per (task_config, task_name) eval
result), groups by task_config, computes per-task success_rate as well as
per-config and overall mean. Writes:
  - <run-dir>/summary.json
  - prints a human-readable table to stdout

Usage:
  python aggregate_results.py --run-dir /path/to/eval_pool_v2_motus_TS_TAG/run
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    if not path.exists():
        return out
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    errored: List[Dict[str, Any]] = []
    for r in results:
        if "error" in r:
            errored.append(r)
            continue
        cfg = r.get("task_config")
        if cfg:
            by_config[cfg].append(r)

    per_config = {}
    all_rates = []
    for cfg, rs in by_config.items():
        rates = {r["task_name"]: r["success_rate"] for r in rs}
        mean = sum(rates.values()) / len(rates) if rates else 0.0
        per_config[cfg] = {
            "n_tasks": len(rs),
            "mean_success_rate": mean,
            "tasks": rates,
        }
        all_rates.extend(rates.values())

    overall = sum(all_rates) / len(all_rates) if all_rates else 0.0

    summary = {
        "per_config": per_config,
        "overall_mean_success_rate": overall,
        "n_total_tasks": len(all_rates),
        "n_errored": len(errored),
        "errored": [
            {"task_config": e.get("task_config"), "task_name": e.get("task_name"),
             "error": e.get("error")}
            for e in errored
        ],
    }
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print("")
    print("=" * 68)
    print("RESULTS SUMMARY")
    print("=" * 68)
    for cfg, data in summary["per_config"].items():
        n = data["n_tasks"]
        m = data["mean_success_rate"] * 100
        print(f"\n  [{cfg}]  n_tasks={n}   mean_success_rate={m:.2f}%")
        # Show per-task breakdown sorted by success
        items = sorted(data["tasks"].items(), key=lambda kv: kv[1], reverse=True)
        for name, sr in items:
            mark = "✓" if sr > 0 else ("·" if sr == 0 else "?")
            print(f"     {mark} {sr*100:6.2f}%  {name}")
    print("")
    print("-" * 68)
    print(f"  OVERALL mean success rate (n={summary['n_total_tasks']}):  "
          f"{summary['overall_mean_success_rate']*100:.2f}%")
    if summary["n_errored"] > 0:
        print(f"  ⚠️  {summary['n_errored']} errored tasks (skip-list):")
        for e in summary["errored"]:
            print(f"     {e['task_config']}:{e['task_name']}  →  {e['error']}")
    print("=" * 68)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Path to ...eval_pool_v2_motus_TS_TAG/run/")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    results_jsonl = run_dir / "results.jsonl"
    summary_json = run_dir / "summary.json"

    results = load_jsonl(results_jsonl)
    if not results:
        print(f"[aggregate] no records in {results_jsonl}; nothing to do")
        return 1

    summary = aggregate_results(results)

    # Write summary.json
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[aggregate] wrote {summary_json}")

    print_summary(summary)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
