"""Plot training loss curve from a detectron2 metrics.json file.

Usage:
    uv run python tools/plot_loss.py output/progress1_run1
    uv run python tools/plot_loss.py output/progress1_run1 --out my_curve.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(metrics_path):
    rows = []
    with open(metrics_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="Path to OUTPUT_DIR (must contain metrics.json)")
    ap.add_argument("--out", default=None, help="Output PNG path (default: <run_dir>/loss_curve.png)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(f"metrics.json not found at {metrics_path}")

    out_path = Path(args.out) if args.out else run_dir / "loss_curve.png"

    rows = load_metrics(metrics_path)
    iters = [r["iteration"] for r in rows if "total_loss" in r]
    loss = [r["total_loss"] for r in rows if "total_loss" in r]
    if not iters:
        raise SystemExit("No rows with total_loss found in metrics.json")

    components = [
        "loss_cls_stage0",
        "loss_box_reg_stage0",
        "loss_mask",
        "loss_centernet_loc",
    ]

    fig, (ax_total, ax_comp) = plt.subplots(1, 2, figsize=(12, 4))

    ax_total.plot(iters, loss, color="tab:blue", linewidth=1.5)
    ax_total.set_xlabel("Iteration")
    ax_total.set_ylabel("Total loss")
    ax_total.set_title(f"Total training loss  (n={len(iters)} points)")
    ax_total.grid(alpha=0.3)

    for name in components:
        vals = [(r["iteration"], r[name]) for r in rows if name in r]
        if vals:
            xs, ys = zip(*vals)
            ax_comp.plot(xs, ys, label=name, linewidth=1.2)
    ax_comp.set_xlabel("Iteration")
    ax_comp.set_ylabel("Loss component")
    ax_comp.set_title("Loss components")
    ax_comp.legend(fontsize=8, loc="upper right")
    ax_comp.grid(alpha=0.3)

    fig.suptitle(f"BSGAL baseline training — {run_dir.name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved: {out_path}")
    print(f"Final iteration logged: {iters[-1]}")
    print(f"Final total_loss:       {loss[-1]:.4f}")
    print(f"Min  total_loss:        {min(loss):.4f}")


if __name__ == "__main__":
    main()
