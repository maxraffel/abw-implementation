"""Exercise unattended collection without allocating a Colab runtime."""

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.benchmarks.bundle import BundleWriter
from experiments.benchmarks.supervise import Supervisor, save, snapshot, start, worker
from experiments.benchmarks.transfer import digest, pack


class ColabSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.remote = self.root / "remote"
        self.remote.mkdir()
        self.exports = self.remote / "exports"
        self.exports.mkdir()
        self.output = self.root / "local"
        self.output.mkdir()
        for name in ("archives", "bundles"):
            (self.output / name).mkdir()
        save(self.output / "supervisor.json", dict(
            session="test-session", remote=str(self.remote), exports=str(self.exports),
            owns_session=True, keep=False, poll_seconds=1, collected=[],
            source_sha256="source-hash", runtime_stopped=False,
        ))
        (self.remote / "execution.log").write_text("benchmark log\n")
        (self.remote / "launcher.log").write_text("")
        self.calls = []
        self.supervisor = Supervisor(self.output)
        self.patcher = patch.object(self.supervisor, "cli", side_effect=self.fake_cli)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def fake_cli(self, command, *args, code=None):
        self.calls.append((command, args))
        if command == "download":
            shutil.copyfile(args[0], args[1])
            return ""
        if command == "exec":
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                exec(code, {})
            return "CLI banner\n" + stream.getvalue()
        if command == "stop":
            return ""
        raise AssertionError(command)

    def bundle(self, terminal="complete", complete=True):
        manifest = {"planned_ids": ["trial-a"], "source": {"snapshot_sha256": "source-hash"}}
        writer = BundleWriter(self.remote / "raw", manifest)
        writer.record("trial", trial_id="trial-a")
        if complete:
            writer.record("trial_complete", trial_id="trial-a")
        if terminal:
            writer.record("run_end", status=terminal)
        writer.stream.close()
        return self.remote / "raw"

    def terminal(self, code):
        save(self.remote / "exit.json", {"exit_code": code, "stage": "benchmark"})

    def test_success_collects_checkpoints_logs_and_final_before_stop(self):
        raw = self.bundle()
        pack(raw, self.exports / "checkpoint.tar.gz")
        pack(raw, self.exports / "raw.tar.gz")
        self.terminal(0)
        self.assertEqual(self.supervisor.watch(), 0)
        self.assertEqual(self.supervisor.state["counts"]["complete"], 1)
        self.assertTrue(self.supervisor.state["runtime_stopped"])
        self.assertEqual(self.calls[-1][0], "stop")
        self.assertEqual((self.output / "execution.log").read_text(), "benchmark log\n")
        self.assertTrue((self.output / "exit.json").is_file())
        self.assertTrue((self.output / "bundles/checkpoint/manifest.json").is_file())

    def test_nonzero_exit_preserves_partial_bundle_and_runtime(self):
        pack(self.bundle("failed", False), self.exports / "raw.tar.gz")
        self.terminal(7)
        self.assertEqual(self.supervisor.watch(), 1)
        self.assertEqual(self.supervisor.state["status"], "failed")
        self.assertNotIn("stop", [call[0] for call in self.calls])
        self.assertTrue((self.output / "bundles/raw/events.jsonl").is_file())

    def test_zero_exit_without_complete_bundle_never_stops(self):
        pack(self.bundle(None, False), self.exports / "raw.tar.gz")
        self.terminal(0)
        with self.assertRaisesRegex(ValueError, "verified completion"):
            self.supervisor.watch()
        self.assertNotIn("stop", [call[0] for call in self.calls])

    def test_corrupt_checkpoint_never_stops_or_certifies_collection(self):
        archive = self.exports / "checkpoint.tar.gz"
        pack(self.bundle(), archive)
        archive.write_bytes(b"broken transfer")
        self.terminal(0)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.supervisor.watch()
        self.assertEqual(self.supervisor.state["collected"], [])
        self.assertNotIn("stop", [call[0] for call in self.calls])

    def test_reconnect_revalidates_without_redownloading(self):
        pack(self.bundle(), self.exports / "raw.tar.gz")
        self.supervisor.collect(["raw.tar.gz"])
        resumed = Supervisor(self.output)
        with patch.object(resumed, "cli", side_effect=self.fake_cli):
            self.calls.clear()
            resumed.collect(["raw.tar.gz"])
            self.assertEqual(self.calls, [])
            # Simulate interruption after extraction but before saving state.
            resumed.update(collected=[])
            resumed.verified.clear()
            resumed.collect(["raw.tar.gz"])
        self.assertEqual(resumed.state["collected"], ["raw.tar.gz"])

    def test_reconnect_detects_modified_local_bundle(self):
        pack(self.bundle(), self.exports / "raw.tar.gz")
        self.supervisor.collect(["raw.tar.gz"])
        (self.output / "bundles/raw/events.jsonl").write_text("")
        resumed = Supervisor(self.output)
        with self.assertRaisesRegex(ValueError, "differs"):
            resumed.collect(["raw.tar.gz"])

    def test_reused_or_kept_runtime_is_not_stopped(self):
        pack(self.bundle(), self.exports / "raw.tar.gz")
        self.terminal(0)
        for changes in ({"owns_session": False}, {"owns_session": True, "keep": True}):
            self.supervisor.update(**changes)
            self.assertEqual(self.supervisor.watch(), 0)
        self.assertNotIn("stop", [call[0] for call in self.calls])

    def test_transient_disconnect_is_retried_without_relaunch(self):
        pack(self.bundle(), self.exports / "raw.tar.gz")
        self.terminal(0)
        inspect = self.supervisor.inspect
        with patch.object(self.supervisor, "inspect", side_effect=[RuntimeError("offline"), inspect()]), patch("experiments.benchmarks.supervise.time.sleep") as sleep:
            self.assertEqual(self.supervisor.watch(), 0)
        sleep.assert_called_once_with(1)
        self.assertNotIn("new", [call[0] for call in self.calls])

    def test_missing_worker_collects_launcher_log_and_reports_interruption(self):
        (self.remote / "execution.log").unlink()
        (self.remote / "launcher.log").write_text("could not start")
        self.assertEqual(self.supervisor.watch(), 1)
        self.assertEqual(self.supervisor.state["status"], "interrupted")
        self.assertEqual((self.output / "launcher.log").read_text(), "could not start")

    def test_live_worker_downloads_checkpoint_before_waiting_for_completion(self):
        pack(self.bundle(), self.exports / "checkpoint.tar.gz")
        def complete(_):
            self.assertTrue((self.output / "bundles/checkpoint/events.jsonl").is_file())
            pack(self.remote / "raw", self.exports / "raw.tar.gz")
            self.terminal(0)
        inspect = self.supervisor.inspect
        def status():
            result = inspect()
            result["alive"] = result["terminal"] is None
            return result
        with patch.object(self.supervisor, "inspect", side_effect=status), patch("experiments.benchmarks.supervise.time.sleep", side_effect=complete):
            self.assertEqual(self.supervisor.watch(), 0)

    def test_persistent_disconnect_is_bounded_and_preserves_runtime(self):
        with patch.object(self.supervisor, "inspect", side_effect=RuntimeError("offline")) as inspect, patch("experiments.benchmarks.supervise.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.supervisor.watch()
        self.assertEqual(inspect.call_count, 5)
        self.assertEqual(sleep.call_count, 4)
        self.assertEqual(self.calls, [])

    def test_source_snapshot_omits_artifacts_and_secrets(self):
        source = self.root / "source"
        (source / "src").mkdir(parents=True)
        (source / "src/code.py").write_text("x = 1")
        (source / "src/.env").write_text("secret")
        (source / "src/linked.py").symlink_to(source / "src/code.py")
        (source / "artifacts").mkdir()
        (source / "artifacts/secret.json").write_text("secret")
        for name in ("pyproject.toml", "README.md"):
            (source / name).write_text("")
        with patch("experiments.benchmarks.supervise.ROOT", source):
            snapshot(self.root / "source.tar.gz")
        with tarfile.open(self.root / "source.tar.gz") as archive:
            self.assertEqual(set(archive.getnames()), {"src/code.py", "pyproject.toml", "README.md"})

    def test_worker_preserves_setup_failure_evidence(self):
        archive = self.remote / "source.tar.gz"
        snapshot(archive)
        config = dict(remote=str(self.remote), exports=str(self.exports / "job"),
                      persistent_exports=True, setup=False, source_sha256=digest(archive))
        save(self.remote / "config.json", config)
        with patch("experiments.benchmarks.supervise.subprocess.run", side_effect=subprocess.CalledProcessError(9, "gpu-check")):
            worker(self.remote / "config.json")
        result = json.loads((self.remote / "exit.json").read_text())
        self.assertEqual(result["exit_code"], 9)
        self.assertEqual(result["stage"], "setup")
        self.assertIn("CalledProcessError", (self.remote / "execution.log").read_text())

    def test_worker_setup_and_collection_complete_through_supervisor(self):
        archive = self.remote / "source.tar.gz"
        snapshot(archive)
        signature = digest(archive)
        config = dict(remote=str(self.remote), exports=str(self.exports / "job"),
                      persistent_exports=True, setup=False, source_sha256=signature,
                      run_args=["--scheme", "synthid"], checkpoint_seconds=120)
        save(self.remote / "config.json", config)
        def remote_run(command, **_):
            if "experiments.benchmarks.colab" in command:
                raw = self.bundle()
                manifest = json.loads((raw / "manifest.json").read_text())
                manifest["source"]["snapshot_sha256"] = signature
                save(raw / "manifest.json", manifest)
                pack(raw, self.exports / "job/raw.tar.gz")
            return subprocess.CompletedProcess(command, 0)
        with patch("experiments.benchmarks.supervise.subprocess.run", side_effect=remote_run):
            worker(self.remote / "config.json")
        self.assertEqual(json.loads((self.exports / "job/exit.json").read_text())["exit_code"], 0)
        self.assertTrue((self.exports / "job/execution.log").is_file())
        self.supervisor.update(exports=str(self.exports / "job"), source_sha256=signature)
        self.assertEqual(self.supervisor.watch(), 0)
        self.assertTrue(self.supervisor.state["runtime_stopped"])

    def test_start_allocates_l4_and_launches_only_one_detached_worker(self):
        args = argparse.Namespace(output=self.root / "new", session=None, exports=None, gpu="L4",
                                  setup_script=None, run_args=["--", "--scheme", "synthid"],
                                  checkpoint_seconds=120, poll_seconds=120, keep=False)
        with patch.object(Supervisor, "cli", return_value="") as cli:
            result = start(args, argparse.ArgumentParser())
        calls = cli.call_args_list
        self.assertEqual(calls[0].args, ("new", "--gpu", "L4"))
        launches = [c for c in calls if "subprocess.Popen" in c.kwargs.get("code", "")]
        self.assertEqual(len(launches), 1)
        self.assertIn("start_new_session=True", launches[0].kwargs["code"])
        self.assertEqual(result.state["run_args"], ["--scheme", "synthid"])
        self.assertEqual(result.state["status"], "running")


if __name__ == "__main__":
    unittest.main()
