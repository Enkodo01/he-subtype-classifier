"""Summarize runs trained with --test-fraction on different splits.

Reads the test_summary.json of each run directory, writes one JSON per split and a markdown
table with the mean and standard deviation over splits.

    python scripts/summarize_splits.py runs/split_seed* --out results/splits
"""

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run directories containing test_summary.json")
    p.add_argument("--out", default="results/splits")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in args.runs:
        summary = json.loads((Path(run) / "test_summary.json").read_text())
        (out / f"seed{summary['seed']}.json").write_text(json.dumps(summary, indent=2) + "\n")
        rows.append(summary)
    rows.sort(key=lambda r: r["seed"])

    lines = [
        "| Split seed | Best epoch | Validation macro-F1 | Test macro-F1 | Test accuracy |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['best_epoch']} | {r['val_macro_f1']:.3f} "
            f"| {r['test_macro_f1']:.3f} | {r['test_accuracy']:.3f} |"
        )

    def mean_std(key: str) -> str:
        values = [r[key] for r in rows]
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        return f"{statistics.mean(values):.3f} ± {std:.3f}"

    lines.append(
        f"| **mean ± std** | | {mean_std('val_macro_f1')} | **{mean_std('test_macro_f1')}** "
        f"| {mean_std('test_accuracy')} |"
    )
    table = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
