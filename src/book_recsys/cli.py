import argparse
import os
from pathlib import Path

DEFAULT_DATA = Path("data")
DEFAULT_RUN = Path("runs/dcn-v2")


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Book recommendations with DCN V2")
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser("prepare", help="download, validate and split Goodbooks-10k")
    train = subcommands.add_parser("train", help="train and save DCN V2")
    evaluate = subcommands.add_parser("evaluate", help="score the held-out test set")
    recommend = subcommands.add_parser("recommend", help="recommend unseen books")
    for command in (prepare, train):
        command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        command.add_argument("--users", type=positive_int, default=2500)
        command.add_argument("--seed", type=nonnegative_int, default=42)
    for command in (train, evaluate, recommend):
        command.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    train.add_argument("--epochs", type=positive_int, default=16)
    train.add_argument("--batch-size", type=positive_int, default=512)
    recommend.add_argument("--user-id", type=positive_int)
    recommend.add_argument("--top-k", type=positive_int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        if args.command == "prepare":
            from book_recsys.data.inspect import prepare

            prepare(args.data_dir, args.users, args.seed)
        elif args.command == "train":
            from book_recsys.training.train import train

            train(args.data_dir, args.run_dir, args.users, args.seed, args.epochs, args.batch_size)
        elif args.command == "evaluate":
            from book_recsys.evaluation.evaluate import evaluate

            evaluate(args.run_dir)
        else:
            from book_recsys.serving.recommend import recommend

            recommend(args.run_dir, args.user_id, args.top_k)
    except (ValueError, OSError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
