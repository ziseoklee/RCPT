from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import torch
from cleanfid import fid

from image.dlsm_rcpt.compute_all_cleanfid import save_tensor


METHODS = ("anchor", "vcg", "rcpt", "direct_loo")


def sample_paths(seed_root: Path, method: str):
    for target_class in range(10):
        shard = "classes0_4" if target_class < 5 else "classes5_9"
        path = seed_root / shard / "samples" / f"class_{target_class}" / f"{method}.pt"
        if not path.exists():
            path = seed_root / "samples" / f"class_{target_class}" / f"{method}.pt"
        yield path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-root", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()

    rows = []
    with tempfile.TemporaryDirectory(prefix="corrected_cifar_fid_") as temporary:
        temporary = Path(temporary)
        for method in args.methods:
            folder = temporary / method
            count = 0
            for index, path in enumerate(sample_paths(args.seed_root, method)):
                value = torch.load(path, map_location="cpu", weights_only=True)
                count += save_tensor(value, folder, f"part{index:02d}")
            score = fid.compute_fid(
                str(folder), dataset_name="cifar10", dataset_res=32, dataset_split="test",
                mode="clean", device="cuda:0", num_workers=4, batch_size=64, verbose=False,
            )
            rows.append({"method": method, "generated_images": count, "clean_fid": float(score)})
    with (args.seed_root / "cleanfid.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
