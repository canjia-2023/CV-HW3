"""Train ACT policy on CALVIN-LeRobot datasets.

Examples:
    python src/topic2/train_act_calvin.py --mode baseline
    python src/topic2/train_act_calvin.py --mode joint
    python src/topic2/train_act_calvin.py --mode joint --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DEFAULTS = {
    "baseline": {
        "dataset_repo_id": "calvin-lerobot-splitB",
        "dataset_root": Path("data/calvin_splitB"),
        "output_dir": Path("outputs/train/act_calvin_splitB"),
        "job_name": "act_calvin_splitB",
    },
    "joint": {
        "dataset_repo_id": "calvin-lerobot-splitABC",
        "dataset_root": Path("data/calvin_splitABC"),
        "output_dir": Path("outputs/train/act_calvin_splitABC"),
        "job_name": "act_calvin_splitABC",
    },
}

HPARAMS = {
    "dataset.use_imagenet_stats": False,
    "policy.type": "act",
    "policy.device": "cuda",
    "policy.chunk_size": 30,
    "policy.n_action_steps": 30,
    "policy.use_vae": True,
    "policy.dim_model": 512,
    "policy.n_encoder_layers": 4,
    "policy.n_decoder_layers": 1,
    "policy.vision_backbone": "resnet18",
    "policy.push_to_hub": False,
    "batch_size": 8,
    "steps": 200_000,
    "save_freq": 20_000,
    "log_freq": 200,
    "eval_freq": -1,
    "num_workers": 4,
    "seed": 1000,
    "save_checkpoint": True,
    "wandb.enable": False,
}


def latest_checkpoint(output_dir: Path) -> Path | None:
    ckpt_dir = output_dir / "checkpoints"
    if not ckpt_dir.exists():
        return None

    marker = ckpt_dir / "LAST_CHECKPOINT.json"
    if marker.exists():
        return ckpt_dir / json.loads(marker.read_text(encoding="utf-8"))["last"]

    last_link = ckpt_dir / "last"
    if last_link.is_symlink():
        return last_link.resolve()

    step_dirs = sorted(
        (p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    return step_dirs[-1] if step_dirs else None


def add_cli_arg(cmd: list[str], key: str, value: object) -> None:
    if isinstance(value, bool):
        value = "true" if value else "false"
    cmd.append(f"--{key}={value}")


def build_train_cmd(args: argparse.Namespace) -> list[str]:
    defaults = DEFAULTS[args.mode]
    dataset_root = args.dataset_root or defaults["dataset_root"]
    output_dir = args.output_dir or defaults["output_dir"]

    cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    if args.resume:
        checkpoint = latest_checkpoint(output_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint found under {output_dir / 'checkpoints'}")
        config_path = checkpoint / "training_state" / "train_config.json"
        if not config_path.exists():
            config_path = checkpoint / "train_config.json"
        return cmd + [f"--config_path={config_path}", "--resume"]

    config = dict(HPARAMS)
    config.update(
        {
            "dataset.repo_id": args.dataset_repo_id or defaults["dataset_repo_id"],
            "dataset.root": dataset_root,
            "output_dir": output_dir,
            "job_name": args.job_name or defaults["job_name"],
        }
    )

    for key in ("steps", "batch_size", "save_freq", "num_workers"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    if args.device:
        config["policy.device"] = args.device

    for key, value in config.items():
        add_cli_arg(cmd, key, value)
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ACT on CALVIN-LeRobot.")
    parser.add_argument("--mode", choices=sorted(DEFAULTS), default="joint")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--dataset-repo-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--job-name")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--save-freq", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd = build_train_cmd(args)
    print("Command:")
    print(" \\\n  ".join(str(x) for x in cmd))
    if args.dry_run:
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
