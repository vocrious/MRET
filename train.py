"""Train the shared manuscript implementation on one dataset protocol."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_generation import EventDataset
from model import MRET
from trainer import fit

PROFILES = {"dvs128": 11, "dailyaction": 12, "sl_animals_3set": 19,
            "sl_animals_4set": 19, "thu": 50}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=280)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--swa-start", type=int, default=170)
    parser.add_argument("--step-us", type=int, default=1000)
    parser.add_argument("--offset-us", type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.step_us, args.swa_start) < 1:
        parser.error("batch size, epochs, SWA start and step must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    classes = PROFILES[args.profile]
    segmentation = dict(step_us=args.step_us, wavelet="sym4", level=2, percentile=85,
                        offset_us=args.offset_us, minimum=3500, maximum=7500)
    loaders = {}
    for split in ("train", "val", "test"):
        manifest = args.root / (split + ".csv")
        if split == "test" and not manifest.exists():
            continue
        dataset = EventDataset(args.root, manifest, classes, segmentation, training=split == "train")
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                    collate_fn=list, num_workers=0)
    used = set()
    for split, loader in loaders.items():
        paths = {(args.root / row["file"]).resolve() for row in loader.dataset.rows}
        if len(paths) != len(loader.dataset) or paths & used:
            parser.error("Duplicate samples within or across split manifests")
        used.update(paths)

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(dict(vars(args), classes=classes,
          segmentation=segmentation), default=str, indent=2))
    fit(MRET(classes), loaders, device, classes, args.epochs, args.swa_start, args.output)


if __name__ == "__main__":
    main()
