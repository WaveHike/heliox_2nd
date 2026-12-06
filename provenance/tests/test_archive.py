import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from provenance import git_info
from provenance.__main__ import launch
from provenance.storage import (
    capture,
    digest,
    file_hash,
    fingerprint,
    read,
    save,
    snapshot,
)
from provenance.verify import verify


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.folder = self.base / "capture"
        self.folder.mkdir()
        self.src = self.root / "app.py"
        self.src.write_text("print(1)\n")
        self.spec = dict(
            root=str(self.root),
            entry="app.py",
            sources=["app.py"],
            experiment_type="test",
            result_version="v1",
        )

    def go(self):
        return launch(self.spec, self.base / "runs")

    def test_git_states(self):
        def git(*args):
            subprocess.run(
                ["git", "-C", str(self.root), *args], capture_output=True, check=True
            )

        def status():
            git_info.collect(
                self.folder, self.root, {"files": {"app.py": {"origin": str(self.src)}}}
            )
            return read(self.folder / "git_state.json")

        self.assertIsNone(status()["repository"])
        git("init", "-q")
        self.assertIsNone(status()["commit"])
        git("add", "app.py")
        git(
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@localhost",
            "commit",
            "-qm",
            "fixture",
        )
        self.assertFalse(status()["dirty"])
        git("switch", "--detach", "-q")
        self.assertTrue(status()["detached"])
        self.src.write_text("print(2)")
        git("add", "app.py")
        self.src.write_text("print(3)")
        (self.root / "other.py").touch()
        (self.root / ".gitignore").write_text("ignored.py\n")
        (self.root / "ignored.py").touch()
        s = status()
        self.assertIn("app.py", s["staged"])
        self.assertIn("app.py", s["unstaged"])
        self.assertIn("other.py", read(self.folder / "git_untracked_files.json"))
        self.assertIn("+print(2)", (self.folder / "git_staged.patch").read_text())
        self.assertIn("+print(3)", (self.folder / "git_unstaged.patch").read_text())
        self.spec["sources"].append("ignored.py")
        self.assertIn("ignored.py", capture(self.folder, self.root, self.spec)["files"])

    def test_legacy_serialization(self):
        root = Path(__file__).resolve().parents[2] / "ASR_initial_assessment"
        spec = dict(sources=["benchmark/**/*.py", "config/metrics.py"], benchmark=True)
        m = capture(self.folder, root, spec)
        hashes = {
            k: v["sha256"]
            for k, v in m["files"].items()
            if k.startswith(("config/", "benchmark/"))
        }
        self.assertEqual(m["legacy"], fingerprint(hashes))
        self.assertNotEqual(
            m["legacy"],
            digest(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()),
        )
        self.assertEqual(
            snapshot(self.folder)["extended"],
            fingerprint({k: v["sha256"] for k, v in m["files"].items()}),
        )

    def test_capture_race(self):
        original = Path.read_bytes

        def racing(p):
            b = original(p)
            if p == self.src:
                p.write_bytes(b + b"!")
            return b

        with patch.object(Path, "read_bytes", racing), self.assertRaisesRegex(
            ValueError, "changed"
        ):
            capture(self.folder, self.root, self.spec)

    def test_tar_traversal(self):
        m = capture(self.folder, self.root, self.spec)
        arc = self.folder / "source_snapshot.tar.xz"
        with tarfile.open(arc, "w:xz") as tar:
            tar.addfile(tarfile.TarInfo("../escaped"))
        m["archive"] = file_hash(arc)
        save(self.folder / "source_manifest.json", m)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            snapshot(self.folder, self.base / "dest")
        self.assertFalse((self.base / "escaped").exists())

    def test_symlink_and_secret(self):
        path = self.root / "link.py"
        path.symlink_to(self.src)
        self.spec["sources"] = ["link.py"]
        with self.assertRaises(ValueError):
            capture(self.folder, self.root, self.spec)
        self.spec["sources"] = ["app.py"]
        self.src.write_text('api_key="' + "sensitivefixture" + '"')
        with self.assertRaisesRegex(ValueError, "credential"):
            capture(self.folder, self.root, self.spec)

    def test_resume_snapshot_and_dynamic_dependency(self):
        dep = self.base / "ignored.py"
        dep.write_text("value=12345")
        self.spec["dependencies"] = {"dependency.py": str(dep)}
        self.src.write_text(
            """import importlib,os
from pathlib import Path
if os.environ['PROVENANCE_RESUME']!='1': raise SystemExit(7)
(Path(os.environ['PROVENANCE_OUTPUT'])/'value').write_text(str(importlib.import_module('dependency').value))
"""
        )
        d, r = self.go()
        self.assertEqual(
            read(d / "provenance/execution.json")["attempts"][0]["exitcode"], 7
        )
        dep.write_text("value=0")
        self.src.write_text("raise SystemExit(4)")
        _, r = launch(self.spec, d.parent.parent, d)
        self.assertEqual(r["status"], "passed", r)
        self.assertEqual((d / "outputs/value").read_text(), "12345")
        with self.assertRaises(ValueError):
            launch(self.spec, d.parent.parent, d)
        another, _ = self.go()
        self.assertNotEqual(d, another)

    def test_asset_lineage_and_environment(self):
        a = self.base / "model"
        a.write_bytes(b"toy")
        self.spec["assets"] = [dict(asset_type="model", role="input", location=str(a))]
        parent, _ = self.go()
        self.spec.update(parent_execution_id=parent.name, parent_archive=str(parent))
        with patch.dict(os.environ, {"MY_SECRET_TOKEN": "fixture-private-value"}):
            d, r = self.go()
        self.assertEqual(r["status"], "passed", r)
        self.assertNotIn(
            "fixture-private-value", (d / "provenance/environment.json").read_text()
        )
        d2, r = self.go()
        self.assertNotEqual(d, d2)
        state = lambda x: read(x / "provenance/execution.json")
        self.assertEqual(state(d)["experiment_id"], state(d2)["experiment_id"])
        self.assertEqual(state(d)["parent_execution_id"], parent.name)
        a.write_bytes(b"changed")
        self.assertEqual(verify(d)["status"], "failed")
        a.unlink()
        self.assertEqual(verify(d)["status"], "unverified")

    def test_workspace_import_and_damage(self):
        self.src.write_text(
            "import runpy\nrunpy.run_path(" + repr(str(self.root / "dynamic.py")) + ")"
        )
        (self.root / "dynamic.py").write_text("x=1")
        d, r = self.go()
        self.assertEqual(r["status"], "failed", r)
        arc = d / "provenance/source_snapshot.tar.xz"
        arc.write_bytes(b"x")
        self.assertEqual(verify(d)["status"], "failed")
        arc.unlink()
        self.assertEqual(verify(d)["status"], "failed")

    def test_missing_worker_coverage(self):
        self.src.write_text(
            "import subprocess,sys\nsubprocess.run([sys.executable,'-S','-c','pass'], check=True)"
        )
        d, r = self.go()
        self.assertEqual(read(d / "provenance/execution.json")["status"], "completed")
        self.assertEqual(r["status"], "unverified", r)

    def test_partial_external_and_lineage(self):
        self.spec["assets"] = [
            dict(asset_type="remote", role="external", location="urn://example/fixed")
        ]
        d, r = self.go()
        self.assertEqual(r["status"], "unverified")
        self.src.write_text(
            "from provenance.runtime import asset\nasset('new','output',__file__,parents=['absent'])"
        )
        d, r = self.go()
        self.assertEqual(r["status"], "failed")
        self.assertTrue(any("lineage" in issue for issue in r["errors"]))

    def test_shell(self):
        (self.root / "toy.sh").write_text('echo value > "$PROVENANCE_OUTPUT/value"\n')
        self.spec.update(shell=True, entry="toy.sh", sources=["toy.sh"])
        d, r = self.go()
        self.assertEqual((d / "outputs/value").read_text(), "value\n")
        self.assertEqual(r["status"], "unverified")

    def test_changed_workspace_while_running(self):
        import threading
        import time

        gate = self.base / "gate"
        self.src.write_text(
            "import time\nfrom pathlib import Path\nwhile not Path("
            + repr(str(gate))
            + ").exists(): time.sleep(.01)\nimport helper\nassert helper.answer==41"
        )
        helper = self.root / "helper.py"
        helper.write_text("answer=41")
        self.spec["sources"].append("helper.py")

        def change():
            for _ in range(500):
                if list(self.base.glob("runs/*/*/provenance/processes/*.json")):
                    helper.write_text("answer=0")
                    break
                time.sleep(0.01)
            gate.touch()

        thread = threading.Thread(target=change)
        thread.start()
        d, r = self.go()
        thread.join()
        self.assertEqual(r["status"], "passed", r)
        self.assertEqual(helper.read_text(), "answer=0")
        self.assertEqual((d / "source/helper.py").read_text(), "answer=41")

    def test_incorrect_file_hash_and_result_tamper(self):
        d, r = self.go()
        self.assertEqual(r["status"], "passed")
        (d / "attempt-01.log").write_text("modified")
        self.assertIn("sealed artifact set or digest changed", verify(d)["errors"])
        p = d / "provenance"
        m = read(p / "source_manifest.json")
        m["files"]["app.py"]["sha256"] = "0" * 64
        save(p / "source_manifest.json", m)
        with self.assertRaisesRegex(ValueError, "source digest"):
            snapshot(p)

    def test_reject_credential_argument(self):
        self.spec["args"] = ["--token", "not-for-archive"]
        with self.assertRaisesRegex(ValueError, "credential"):
            self.go()
