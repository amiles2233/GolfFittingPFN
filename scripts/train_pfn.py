"""Train a PFN from an experiment config's `training` section; writes runs/<name>/.

uv run python scripts/train_pfn.py configs/experiments/phase4_tier_s.yaml
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_s.yaml --no-context --steps 5000
"""

import argparse
from pathlib import Path

import yaml

from golfpfn.models.pfn.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--no-context", action="store_true", help="the no-context baseline")
    parser.add_argument("--steps", type=int, help="override the number of steps")
    parser.add_argument("--checkpoint-every", type=int, help="also save every this many steps")
    parser.add_argument("--name", help="run name; default the experiment's stem")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    experiment = args.experiment
    raw = yaml.safe_load(experiment.read_text())
    if args.no_context or args.steps or args.checkpoint_every:
        raw["training"]["no_context"] = args.no_context
        if args.steps:
            raw["training"]["steps"] = args.steps
        if args.checkpoint_every:
            raw["training"]["checkpoint_every"] = args.checkpoint_every
        name = args.name or experiment.stem + ("-nocontext" if args.no_context else "")
        experiment = Path("runs") / f".{name}.yaml"
        experiment.parent.mkdir(exist_ok=True)
        experiment.write_text(yaml.safe_dump(raw, sort_keys=False))
    else:
        name = args.name or experiment.stem
    run = train(experiment, name, args.overwrite)
    print(f"written to {run}")


if __name__ == "__main__":
    main()
