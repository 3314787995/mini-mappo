import argparse

from evaluate import evaluate_main
from train import train_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini-MAPPO entrypoint")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--config", type=str, default="configs/ippo.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "train":
        train_main(
            config_path=args.config,
            device_override=args.device,
            seed_override=args.seed,
            run_name_override=args.run_name,
        )
        return

    evaluate_main(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device_override=args.device,
        seed_override=args.seed,
        num_episodes_override=args.episodes,
        run_name_override=args.run_name,
    )


if __name__ == "__main__":
    main()
