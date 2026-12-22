"""Summarises the per-episode metrics recorded by the environment (`metrics.MetricsLogger`, JSON Lines): wins per team, duration and, per role, win rate, return and tasks.

Usage: uv run python scripts/summarize_metrics.py measurements/training/episodes.jsonl [--json]
"""

import argparse
import json

from amongus_rl.metrics import read_jsonl, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    s = summarize(read_jsonl(args.path))
    if args.json:
        print(json.dumps(s, indent=1, ensure_ascii=False))
        return
    print(f"{s['episodes']} episodes; steps on average {s.get('steps_mean', 0):.0f}; truncated {s.get('truncated', 0)}; winners {s.get('winners')}")
    for role, r in s.get("by_role", {}).items():
        tf = f"{r['tasks_frac_mean']:.2f}" if r["tasks_frac_mean"] is not None else "-"
        print(f"  {role:9} samples {r['samples']:4d}  win {r['win_rate'] * 100:5.1f}%  return {r['return_mean']:+.2f}  tasks {tf}  invalid {r['invalid_actions_mean']:.1f}  stuck {r['stuck_steps_mean']:.1f}  kills {r['kills_mean']:.2f}")


if __name__ == "__main__":
    main()
