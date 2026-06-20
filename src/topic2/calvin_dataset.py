"""Prepare, merge, and verify CALVIN datasets in LeRobot format.

The default source is the course helper dataset on HuggingFace:
xiaoma26/calvin-lerobot. All paths are explicit CLI arguments so this script
can run from a fresh clone without depending on local machine paths.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


DEFAULT_REPO_ID = "xiaoma26/calvin-lerobot"
FEATURE_RENAME = {
    "image": "observation.images.image",
    "wrist_image": "observation.images.wrist_image",
    "state": "observation.state",
    "actions": "action",
}


def prepare_split(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    args.data_root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo_id}/{args.split} -> {args.data_root}")
    snapshot_download(
        args.repo_id,
        repo_type="dataset",
        allow_patterns=f"{args.split}/**",
        local_dir=args.data_root,
    )

    split_dir = args.data_root / args.split
    if split_dir.exists():
        for name in ("meta", "data", "videos"):
            src = split_dir / name
            dst = args.data_root / name
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
        shutil.rmtree(split_dir)

    if not args.skip_convert:
        convert_v21_to_v30(args.data_root, args.repo_name)
        normalize_feature_names(args.data_root)

    if args.verify:
        verify_dataset(args.data_root, args.repo_name)


def convert_v21_to_v30(root: Path, repo_name: str) -> None:
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

    print(f"Converting {root} to LeRobot v3.0 format")
    convert_dataset(repo_id=repo_name, root=str(root), push_to_hub=False, force_conversion=True)


def normalize_feature_names(root: Path) -> None:
    """Rename old CALVIN columns to current LeRobot ACT feature names."""
    parquet_files = sorted((root / "data").glob("**/*.parquet"))
    for path in parquet_files:
        frame = pd.read_parquet(path)
        rename = {old: new for old, new in FEATURE_RENAME.items() if old in frame.columns}
        if rename:
            frame.rename(columns=rename).to_parquet(path, index=False)

    for meta_file in (root / "meta" / "info.json", root / "meta" / "stats.json"):
        if not meta_file.exists():
            continue
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        container = data.get("features", data)
        for old, new in FEATURE_RENAME.items():
            if old in container:
                container[new] = container.pop(old)
        meta_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_split_data(split_dir: Path) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in sorted((split_dir / "data").glob("chunk-*/*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"No parquet files found under {split_dir / 'data'}")
    return pd.concat(frames, ignore_index=True)


def read_tasks(split_dir: Path) -> dict[int, str]:
    tasks_parquet = split_dir / "meta" / "tasks.parquet"
    if tasks_parquet.exists():
        frame = pd.read_parquet(tasks_parquet)
        if "task" in frame.columns:
            return dict(zip(frame["task_index"], frame["task"]))
        return dict(zip(frame["task_index"], frame.index))
    return {}


def merge_splits(args: argparse.Namespace) -> None:
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "data" / "chunk-000").mkdir(parents=True)
    (args.out / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    all_frames: list[pd.DataFrame] = []
    task_to_index: dict[str, int] = {}
    next_episode = 0
    next_frame = 0

    for split_dir in args.inputs:
        frame = read_split_data(split_dir)
        tasks = read_tasks(split_dir)
        task_map: dict[int, int] = {}
        for old_index, task in tasks.items():
            if task not in task_to_index:
                task_to_index[task] = len(task_to_index)
            task_map[old_index] = task_to_index[task]
        if task_map and "task_index" in frame.columns:
            frame["task_index"] = frame["task_index"].map(task_map).fillna(0).astype("int64")

        episode_map = {
            old: next_episode + i
            for i, old in enumerate(sorted(frame["episode_index"].unique()))
        }
        frame["episode_index"] = frame["episode_index"].map(episode_map).astype("int64")
        frame = frame.sort_values("index").reset_index(drop=True)
        frame["index"] = range(next_frame, next_frame + len(frame))
        next_episode += len(episode_map)
        next_frame += len(frame)
        all_frames.append(frame)

    merged = pd.concat(all_frames, ignore_index=True).sort_values("index").reset_index(drop=True)
    chunk_size = args.chunk_size
    for file_index, start in enumerate(range(0, len(merged), chunk_size)):
        merged.iloc[start : start + chunk_size].to_parquet(
            args.out / "data" / "chunk-000" / f"file-{file_index:03d}.parquet",
            index=False,
        )

    tasks_frame = pd.DataFrame(
        [{"task_index": index, "task": task} for task, index in sorted(task_to_index.items(), key=lambda x: x[1])]
    )
    tasks_frame.to_parquet(args.out / "meta" / "tasks.parquet", index=False)

    first_info = json.loads((args.inputs[0] / "meta" / "info.json").read_text(encoding="utf-8"))
    info = dict(first_info)
    info.update(
        {
            "codebase_version": "v3.0",
            "total_episodes": int(next_episode),
            "total_frames": int(len(merged)),
            "total_tasks": int(len(task_to_index)),
            "chunks_size": int(chunk_size),
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "splits": {"train": f"0:{next_episode}"},
        }
    )
    (args.out / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    episodes = []
    tasks_by_index = {index: task for task, index in task_to_index.items()}
    for episode_index, episode_frame in merged.groupby("episode_index", sort=True):
        task_indices = sorted(int(x) for x in episode_frame["task_index"].unique())
        episodes.append(
            {
                "episode_index": int(episode_index),
                "data/chunk_index": 0,
                "data/file_index": int(episode_index) // chunk_size,
                "dataset_from_index": int(episode_frame["index"].min()),
                "dataset_to_index": int(episode_frame["index"].max()) + 1,
                "tasks": [tasks_by_index.get(i, "") for i in task_indices],
                "length": int(len(episode_frame)),
            }
        )
    pd.DataFrame(episodes).to_parquet(args.out / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)

    stats_src = args.inputs[0] / "meta" / "stats.json"
    if stats_src.exists():
        shutil.copy(stats_src, args.out / "meta" / "stats.json")
    print(f"Merged {len(args.inputs)} splits -> {args.out} ({next_episode} episodes, {len(merged)} frames)")


def verify_dataset(root: Path, repo_name: str) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_name, root=root)
    print(f"Dataset: {root}")
    print(f"episodes={dataset.num_episodes}, frames={dataset.num_frames}, fps={dataset.fps}")
    print(f"features={list(dataset.features.keys())}")
    sample = dataset[0]
    print(f"sample_keys={list(sample.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CALVIN-LeRobot data.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-split")
    p.add_argument("--split", required=True, help="splitA, splitB, splitC, or splitD")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--repo-name", default=None)
    p.add_argument("--skip-convert", action="store_true")
    p.add_argument("--verify", action="store_true")

    p = sub.add_parser("merge-splits")
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-size", type=int, default=1000)

    p = sub.add_parser("verify")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--repo-name", default="calvin-lerobot-local")

    args = parser.parse_args()
    if args.cmd == "prepare-split":
        args.repo_name = args.repo_name or f"calvin-lerobot-{args.split}"
        prepare_split(args)
    elif args.cmd == "merge-splits":
        merge_splits(args)
    elif args.cmd == "verify":
        verify_dataset(args.data_root, args.repo_name)


if __name__ == "__main__":
    main()
