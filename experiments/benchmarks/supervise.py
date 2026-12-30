"""Run and collect a detached Colab benchmark without agent polling."""

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from uuid import uuid4

PREFIX = "BENCHMARK_STATUS="
ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def snapshot(destination):
    """Include source and prompt libraries, never local artifacts or credentials."""
    with tarfile.open(destination, "w:gz") as archive:
        for directory, suffixes in (("src", {".py", ".md"}), ("tests", {".py"}), ("experiments", {".py", ".json"}),
                                    ("native/prc", {".rs", ".toml", ".lock"})):
            for path in sorted((ROOT / directory).rglob("*")):
                relative = path.relative_to(ROOT)
                if (path.is_file() and path.suffix in suffixes
                        and not any(part in {"target", "__pycache__", ".venv"} for part in relative.parts)
                        and not any(parent.is_symlink() for parent in (path, *path.parents)
                                    if parent.is_relative_to(ROOT))):
                    archive.add(path, arcname=str(relative), recursive=False)
        for name in ("pyproject.toml", "README.md"):
            archive.add(ROOT / name, arcname=name, recursive=False)
    destination.chmod(0o600)


def worker(config_path):
    """Run on the VM, independently of the kernel execution connection."""
    config = json.loads(Path(config_path).read_text())
    base = Path(config["remote"])
    exports = Path(config["exports"])
    result = {"exit_code": 1, "stage": "setup"}
    with (base / "execution.log").open("w") as log:
        try:
            source = base / "source.tar.gz"
            if hashlib.sha256(source.read_bytes()).hexdigest() != config["source_sha256"]:
                raise ValueError("Source checksum mismatch")
            checkout = base / "checkout"
            checkout.mkdir()
            with tarfile.open(source) as archive:
                archive.extractall(checkout, filter="data")
            env = os.environ.copy()
            env["PYTHONPATH"] = str(checkout / "src")
            env["PATH"] = str(Path.home() / ".cargo/bin") + os.pathsep + env["PATH"]
            env.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
            def run(command):
                subprocess.run(command, cwd=checkout, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            gpu = config.get("gpu", "L4")
            run([sys.executable, "-c", f"import torch; assert torch.cuda.is_available() and {gpu!r} in torch.cuda.get_device_name(), 'NVIDIA {gpu} required'"])
            # A custom export root must already exist (e.g. mounted Drive).
            if config["persistent_exports"] and not exports.parent.is_dir():
                raise ValueError("Persistent export root is not mounted or does not exist")
            exports.mkdir(parents=True, exist_ok=False, mode=0o700)
            if config["setup"]:
                run(["bash", str(base / "setup.sh")])
            run([sys.executable, "-m", "pip", "install", ".[greenlist]", "accelerate>=0.34"])
            from_args = config["run_args"]
            # Let the existing plan parser decide which native dependencies are needed.
            plan_code = ("from experiments.benchmarks.run import parser; "
                         "from experiments.benchmarks.suites import resolve; "
                         "import sys; p=resolve(parser().parse_args(['plan', *sys.argv[1:]])); "
                         "sys.exit(10 if any(x['family']=='prc' for x in p['points']) else 0)")
            plan = subprocess.run([sys.executable, "-c", plan_code, *from_args],
                                  cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT)
            if plan.returncode == 10:
                run([sys.executable, "-m", "pip", "install", "./native/prc"])
            elif plan.returncode:
                raise subprocess.CalledProcessError(plan.returncode, "plan")
            result["stage"] = "benchmark"
            run([sys.executable, "-u", "-m", "experiments.benchmarks.colab",
                 "--output", str(base / "raw"), "--exports", str(exports),
                 "--gpu", gpu,
                 "--source-archive", str(source),
                 "--checkpoint-seconds", str(config["checkpoint_seconds"]), "--", *from_args])
            result["exit_code"] = 0
        except BaseException as exc:
            import traceback
            traceback.print_exc(file=log)
            result["error_type"] = type(exc).__name__
            if isinstance(exc, subprocess.CalledProcessError):
                result["exit_code"] = exc.returncode
        finally:
            # The log is closed before publishing completion to the collector.
            log.flush()
    try:
        if exports.is_dir():
            shutil.copyfile(base / "execution.log", exports / "execution.log")
            (exports / "execution.log").chmod(0o600)
            save(exports / "exit.json", result)
    except OSError as exc:
        result.update(exit_code=result["exit_code"] or 1, export_error=type(exc).__name__)
    save(base / "exit.json", result)


class Supervisor:
    def __init__(self, output):
        self.output = Path(output)
        self.state = json.loads((self.output / "supervisor.json").read_text())
        self.verified = set()

    def update(self, **fields):
        self.state.update(fields)
        save(self.output / "supervisor.json", self.state)

    def cli(self, command, *args, code=None):
        try:
            result = subprocess.run(
                ["colab", command, "-s", self.state["session"], *map(str, args)],
                input=code, text=True, capture_output=True, timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"colab {command}: {type(exc).__name__}") from None
        if result.returncode:
            # CLI failures can contain authenticated URLs; do not echo them.
            raise RuntimeError(f"colab {command} exited {result.returncode}; runtime retained")
        return result.stdout

    def execute(self, code):
        return self.cli("exec", "--timeout", "60", code=code)

    def inspect(self):
        base = self.state["remote"]
        exports = self.state["exports"]
        output = self.execute(f"""
import json
from pathlib import Path
base = Path({base!r})
exports = Path({exports!r})
files = sorted(p.name for p in exports.glob('*.tar.gz') if Path(str(p)+'.sha256').is_file())
terminal = json.loads((base/'exit.json').read_text()) if (base/'exit.json').is_file() else None
pid = int((base/'pid').read_text()) if (base/'pid').is_file() else None
alive = bool(pid and Path('/proc', str(pid)).exists())
if alive:
    alive = Path('/proc', str(pid), 'stat').read_text().split(') ', 1)[1][0] != 'Z'
logs = [name for name in ('execution.log', 'launcher.log') if (base/name).is_file()]
print({PREFIX!r} + json.dumps(dict(files=files, terminal=terminal, alive=alive, logs=logs)))
""")
        for line in output.splitlines():
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX):])
        raise RuntimeError("Colab returned no job status; runtime retained")

    def download(self, remote, local):
        temporary = local.with_name(local.name + ".part")
        self.cli("download", remote, temporary)
        temporary.chmod(0o600)
        temporary.replace(local)

    def collect(self, names):
        from .transfer import digest, unpack

        for name in names:
            if Path(name).name != name or not name.endswith(".tar.gz"):
                raise ValueError("Unexpected remote archive name")
            archive = self.output / "archives" / name
            bundle = self.output / "bundles" / name.removesuffix(".tar.gz")
            if name in self.verified:
                continue
            if name not in self.state["collected"] or not archive.is_file() or not bundle.is_dir():
                self.download(self.state["exports"] + "/" + name + ".sha256",
                              Path(str(archive) + ".sha256"))
                self.download(self.state["exports"] + "/" + name, archive)
            # Revalidate on reconnect, including extraction interrupted before state was saved.
            with tempfile.TemporaryDirectory(dir=self.output) as scratch:
                staging = Path(scratch) / "bundle"
                unpack(archive, staging)
                if bundle.exists():
                    expected = {p.relative_to(staging): digest(p) for p in staging.rglob("*") if p.is_file()}
                    actual = {p.relative_to(bundle): digest(p) for p in bundle.rglob("*") if p.is_file()}
                    if expected != actual:
                        raise ValueError(f"Local bundle differs from verified archive: {name}")
                else:
                    staging.rename(bundle)
            self.verified.add(name)
            self.update(collected=sorted(set(self.state["collected"]) | {name}))

    def finish(self, status):
        from .bundle import read_experiment, trial_outcomes

        for name in status["logs"]:
            self.download(self.state["remote"] + "/" + name, self.output / name)
        if status["terminal"] is not None:
            self.download(self.state["remote"] + "/exit.json", self.output / "exit.json")
        terminal = status["terminal"]
        success = False
        counts = {}
        final = self.output / "bundles" / "raw"
        if final.is_dir():
            manifest, events, truncated = read_experiment(final)
            outcomes = trial_outcomes(manifest["planned_ids"], events)
            counts = {kind: list(outcomes.values()).count(kind)
                      for kind in ("complete", "failed", "interrupted", "not_started")}
            success = (bool(terminal) and terminal["exit_code"] == 0
                       and not truncated and bool(events) and events[-1]["kind"] == "run_end"
                       and events[-1]["status"] == "complete"
                       and counts["complete"] == len(manifest["planned_ids"])
                       and manifest["source"]["snapshot_sha256"] == self.state["source_sha256"])
        if terminal and terminal["exit_code"] == 0 and not success:
            raise ValueError("Benchmark exited zero without verified completion")
        self.update(status="complete" if success else "failed" if terminal else "interrupted",
                    terminal=terminal, counts=counts, collection_error=None)
        if success and self.state["owns_session"] and not self.state["keep"]:
            self.cli("stop")
            self.update(runtime_stopped=True)
        return 0 if success else 1

    def watch(self):
        failures = 0
        while True:
            try:
                status = self.inspect()
                self.collect(status["files"])
                self.update(last_check=time.time(), connection_error=None)
                if status["terminal"] is not None or not status["alive"]:
                    return self.finish(status)
                failures = 0
            except RuntimeError as exc:
                failures += 1
                self.update(connection_error=str(exc))
                if failures >= 5:
                    raise
                time.sleep(self.state["poll_seconds"])
                continue
            time.sleep(self.state["poll_seconds"])


def start(args, cli):
    output = args.output.resolve()
    identifier = "benchmark-" + uuid4().hex[:12]
    remote = "/content/" + identifier
    run_args = args.run_args[1:] if args.run_args[:1] == ["--"] else args.run_args
    reserved = {"--output", "--checkpoint-dir", "--checkpoint-seconds", "--device", "--retry-from"}
    if any(value.split("=")[0] in reserved for value in run_args):
        cli.error("Output, checkpoint, device and recovery options belong to the supervisor")
    if args.exports and not args.exports.startswith("/"):
        cli.error("--exports must be an absolute remote path")
    if args.setup_script and not args.setup_script.is_file():
        cli.error("--setup-script must be an existing local file")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name in ("archives", "bundles"):
        (output / name).mkdir(mode=0o700)
    snapshot(output / "source.tar.gz")
    config = dict(session=args.session or identifier, remote=remote,
                  gpu=args.gpu,
                  exports=(args.exports.rstrip("/") + "/" + identifier if args.exports else remote + "/exports"),
                  persistent_exports=bool(args.exports), setup=bool(args.setup_script),
                  run_args=run_args, checkpoint_seconds=args.checkpoint_seconds,
                  source_sha256=hashlib.sha256((output / "source.tar.gz").read_bytes()).hexdigest(),
                  owns_session=not bool(args.session), keep=args.keep,
                  poll_seconds=args.poll_seconds, collected=[], status="preparing",
                  runtime_stopped=False)
    save(output / "supervisor.json", config)
    supervisor = Supervisor(output)
    if not args.session:
        supervisor.cli("new", "--gpu", args.gpu)
    supervisor.execute(f"from pathlib import Path; Path({remote!r}).mkdir(mode=0o700)")
    for local, name in ((output / "source.tar.gz", "source.tar.gz"),
                        (Path(__file__), "supervise.py"),
                        (output / "supervisor.json", "config.json")):
        supervisor.cli("upload", local, remote + "/" + name)
    if args.setup_script:
        shutil.copyfile(args.setup_script, output / "setup.sh")
        (output / "setup.sh").chmod(0o600)
        supervisor.cli("upload", output / "setup.sh", remote + "/setup.sh")
    supervisor.update(status="launching")
    supervisor.execute(f"""
import subprocess, sys
from pathlib import Path
base = Path({remote!r})
with (base/'launcher.log').open('w') as log:
    job = subprocess.Popen([sys.executable, str(base/'supervise.py'), 'worker', str(base/'config.json')],
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           start_new_session=True)
(base/'pid').write_text(str(job.pid))
""")
    supervisor.update(status="running")
    return supervisor


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
        return 0
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("start", help="Prepare, launch, and collect one GPU benchmark")
    launch.add_argument("--output", type=Path, required=True, help="New local collection directory")
    launch.add_argument("--session", help="Reuse an existing session; never stop it automatically")
    launch.add_argument("--gpu", choices=("L4", "T4"), default="L4")
    launch.add_argument("--exports", help="Existing persistent directory on the VM (e.g. mounted Drive)")
    launch.add_argument("--setup-script", type=Path, help="Optional remote bash setup before dependency installation")
    launch.add_argument("--checkpoint-seconds", type=float, default=120)
    launch.add_argument("--poll-seconds", type=float, default=120)
    launch.add_argument("--keep", action="store_true", help="Retain a newly allocated runtime after success")
    launch.add_argument("run_args", nargs=argparse.REMAINDER, help="Benchmark flags after --")
    watch = commands.add_parser("watch", help="Resume collection without launching another job")
    watch.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "start":
        for name in ("poll_seconds", "checkpoint_seconds"):
            value = getattr(args, name)
            if not math.isfinite(value) or value <= 0:
                cli.error(f"--{name.replace('_', '-')} must be finite and positive")
    supervisor = None
    try:
        supervisor = start(args, cli) if args.command == "start" else Supervisor(args.output)
        if supervisor.state.get("runtime_stopped"):
            return 0
        result = supervisor.watch()
        print(f"{supervisor.state['status']}: {supervisor.output / 'supervisor.json'}")
        return result
    except (Exception, KeyboardInterrupt) as exc:
        message = f"{type(exc).__name__}: {exc}" if not isinstance(exc, KeyboardInterrupt) else "Collector interrupted"
        if supervisor:
            supervisor.update(collection_error=message)
        print(message, file=sys.stderr)
        print(f"Resume collection: {shlex.join([sys.executable, '-m', 'experiments.benchmarks.supervise', 'watch', '--output', str(args.output.resolve())])}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
