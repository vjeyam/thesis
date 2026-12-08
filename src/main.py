import argparse
import subprocess
import sys


COMMANDS = {
    "e2a": (
        "src.experiments.run_paper_experiments",
        ["--experiment", "e2a", "--no-news-metadata"],
        "compare market, sentiment, and emotion inputs",
    ),
    "e2b": (
        "src.experiments.run_emotion_ablation",
        [],
        "run the leave-one-emotion-out study",
    ),
    "accuracy": (
        "src.experiments.summarize_test_accuracy",
        [],
        "build the accuracy table from saved predictions",
    ),
    "backtest": (
        "src.experiments.evaluate_backtest",
        [],
        "evaluate the trading rule from saved predictions",
    ),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run %(prog)s COMMAND --help for the options for that command.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (_, _, help_text) in COMMANDS.items():
        subparsers.add_parser(name, help=help_text, add_help=False)

    args = parser.parse_args(argv[:1])
    module, defaults, _ = COMMANDS[args.command]
    return subprocess.call([sys.executable, "-m", module, *defaults, *argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
