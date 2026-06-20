"""Zero-shot ACT evaluation on an unseen CALVIN environment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from safetensors.torch import load_file
from tqdm import tqdm


def load_policy(checkpoint_dir: Path, device: str) -> ACTPolicy:
    pretrained_dir = checkpoint_dir / "pretrained_model"
    config_path = pretrained_dir / "config.json"
    weights_path = pretrained_dir / "model.safetensors"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing weights: {weights_path}")

    config = PreTrainedConfig.from_pretrained(pretrained_dir)
    policy = ACTPolicy(config)
    policy.load_state_dict(load_file(str(weights_path)))
    policy.to(device)
    policy.eval()
    return policy


def evaluate(policy: ACTPolicy, dataset: LeRobotDataset, device: str) -> dict[str, float]:
    mse_values: list[float] = []
    l1_values: list[float] = []
    action_norms: list[float] = []

    action_key = "action"
    state_key = "observation.state"
    image_keys = dataset.meta.camera_keys

    for i in tqdm(range(len(dataset)), desc="Evaluating"):
        sample = dataset[i]
        state = sample[state_key].to(device).unsqueeze(0)
        images = {}
        for key in image_keys:
            image = sample[key].to(device)
            images[key] = image.unsqueeze(0) if image.dim() == 3 else image

        gt_action = sample[action_key].numpy()
        with torch.no_grad():
            batch = {state_key: state, **images}
            pred_action = policy.predict_action_chunk(batch)[0, 0].cpu().numpy()

        diff = pred_action - gt_action
        mse_values.append(float(np.mean(diff**2)))
        l1_values.append(float(np.mean(np.abs(diff))))
        action_norms.append(float(np.mean(gt_action**2)))

    mse = np.asarray(mse_values)
    l1 = np.asarray(l1_values)
    norms = np.asarray(action_norms)
    return {
        "mse_mean": float(mse.mean()),
        "mse_std": float(mse.std()),
        "l1_mean": float(l1.mean()),
        "l1_std": float(l1.std()),
        "relative_mse": float(mse.mean() / norms.mean()),
        "n_samples": float(len(dataset)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ACT on CALVIN split D.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/calvin_splitD_eval"))
    parser.add_argument("--dataset-repo-id", default="calvin-lerobot-splitD")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    policy = load_policy(args.checkpoint, args.device)
    results = evaluate(policy, dataset, args.device)
    print("Zero-shot evaluation results")
    for key, value in results.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
