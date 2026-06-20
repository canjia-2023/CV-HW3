"""Plot ACT training losses from LeRobot logs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_losses(log_path: Path) -> tuple[list[int], list[float]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    full = re.findall(r"step:(\d+[Kk]?).*?loss:([\d.]+)", text)
    if full:
        steps = [int(step.replace("K", "000").replace("k", "000")) for step, _ in full]
        losses = [float(loss) for _, loss in full]
    else:
        losses = [float(x) for x in re.findall(r"\bloss:([\d.]+)", text)]
        steps = [(i + 1) * 200 for i in range(len(losses))]

    filtered = [(s, l) for s, l in zip(steps, losses) if l > 0.01]
    if not filtered:
        raise RuntimeError(f"No valid loss values found in {log_path}")
    return [s for s, _ in filtered], [l for _, l in filtered]


def smooth(values: list[float], steps: list[int], factor: int = 50) -> tuple[list[int], np.ndarray]:
    window = max(len(values) // factor, 1)
    if window <= 1:
        return steps, np.asarray(values)
    kernel = np.ones(window) / window
    return steps[window - 1 :], np.convolve(values, kernel, mode="valid")


def plot_abc(log: Path, output: Path) -> None:
    steps, losses = parse_losses(log)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, losses, alpha=0.3, linewidth=0.5, color="darkorange")
    smooth_steps, smooth_losses = smooth(losses, steps)
    ax.plot(smooth_steps, smooth_losses, linewidth=1.7, color="tab:orange", label="A+B+C joint")
    ax.set_title(f"ACT Training Loss - CALVIN A+B+C (final={losses[-1]:.3f})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def plot_combined(baseline_log: Path, joint_log: Path, output: Path) -> None:
    base_steps, base_losses = parse_losses(baseline_log)
    joint_steps, joint_losses = parse_losses(joint_log)
    fig, ax = plt.subplots(figsize=(12, 5))
    for steps, losses, label, color in (
        (base_steps, base_losses, "Split B baseline", "steelblue"),
        (joint_steps, joint_losses, "Split A+B+C joint", "darkorange"),
    ):
        ax.plot(steps, losses, alpha=0.15, linewidth=0.5, color=color)
        smooth_steps, smooth_losses = smooth(losses, steps)
        ax.plot(smooth_steps, smooth_losses, linewidth=1.8, color=color, label=f"{label} (final={losses[-1]:.3f})")
    ax.set_title("ACT Training Loss - Baseline vs Joint Training")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ACT training loss curves.")
    parser.add_argument("--mode", choices=["abc", "combined"], required=True)
    parser.add_argument("--log", type=Path, help="Training log for --mode abc")
    parser.add_argument("--baseline-log", type=Path, help="Baseline log for --mode combined")
    parser.add_argument("--joint-log", type=Path, help="Joint-training log for --mode combined")
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/act_loss_curve.png"))
    args = parser.parse_args()

    if args.mode == "abc":
        if args.log is None:
            raise SystemExit("--log is required for --mode abc")
        plot_abc(args.log, args.output)
    else:
        if args.baseline_log is None or args.joint_log is None:
            raise SystemExit("--baseline-log and --joint-log are required for --mode combined")
        plot_combined(args.baseline_log, args.joint_log, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
