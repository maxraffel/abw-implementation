"""Run the collection CLI on a selected Colab GPU and export raw artifacts."""

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .transfer import digest, pack


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, required=True, help="New raw run directory on the runtime"
    )
    cli.add_argument(
        "--exports", type=Path, required=True,
        help="Directory for checkpoints, final archive, and checksums",
    )
    cli.add_argument(
        "--source-archive", type=Path, help="Source archive whose checksum identifies the executed code"
    )
    cli.add_argument("--checkpoint-seconds", type=float, default=120.0)
    cli.add_argument("--gpu", choices=("L4", "T4"), default="L4")
    cli.add_argument(
        "run_args",
        nargs=argparse.REMAINDER,
        help="Collection flags after --, such as --suite and --scheme",
    )
    args = cli.parse_args()
    import torch

    if not torch.cuda.is_available() or args.gpu not in torch.cuda.get_device_name():
        cli.error(f"This launcher requires an NVIDIA {args.gpu} runtime")
    root = Path(__file__).resolve().parents[2]
    run_args = args.run_args
    if run_args[:1] == ["--"]:
        run_args = run_args[1:]
    reserved = {"--output", "--checkpoint-dir", "--checkpoint-seconds", "--device"}
    if any(value.split("=")[0] in reserved for value in run_args):
        cli.error("Output, checkpoint, and device options belong to the launcher")
    output = args.output.resolve()
    exports = args.exports.resolve()
    if exports.is_relative_to(output) or output.exists():
        cli.error("Choose a new run directory and a separate export directory")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "src"), env.get("PYTHONPATH")))
    )
    if args.source_archive:
        env["BENCHMARK_SOURCE_ARCHIVE"] = str(args.source_archive.resolve())
        env["BENCHMARK_SOURCE_SHA256"] = digest(args.source_archive)
    executable = [sys.executable, "-m", "experiments.benchmarks.run"]
    cli_args = [*run_args, "--device", "cuda"]
    from .run import parser
    from .suites import resolve

    try:
        plan = resolve(parser().parse_args(["plan", *cli_args]))
    except (TypeError, ValueError) as exc:
        cli.error(str(exc))
    if (
        any(point["family"] == "prc" for point in plan["points"])
        and importlib.util.find_spec("prc_native") is None
    ):
        cli.error("PRC requires prc_native in this environment. Install ./native/prc before launching.")
    print(
        f"{args.gpu} benchmark suite {plan['suite']} with {len(plan['points'])} conditions",
        flush=True,
    )
    result = subprocess.run(
        [
            *executable,
            "run",
            *cli_args,
            "--output",
            str(output),
            "--checkpoint-dir",
            str(exports),
            "--checkpoint-seconds",
            str(args.checkpoint_seconds),
        ],
        cwd=root,
        env=env,
        check=False,
    )
    if (output / "manifest.json").is_file() and (output / "events.jsonl").is_file():
        pack(output, exports / (output.name + ".tar.gz"))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
