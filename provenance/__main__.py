import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from . import environment, git_info, runtime
from .storage import (
    capture,
    fingerprint,
    guarded,
    now,
    read,
    relative,
    public_config,
    safe_text,
    save,
    snapshot,
)
from .verify import inventory, verify, read_seal, write_seal


def launch(spec, base, resume=None):
    version = spec["result_version"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", version):
        raise ValueError("invalid result_version")
    d = resume or base / version / uuid.uuid4().hex
    d = d.absolute()
    guarded(d)
    p = d / "provenance"
    if not resume:
        d.mkdir(mode=0o700, parents=True)
        p.mkdir()
        (p / "processes").mkdir()
        (d / "outputs").mkdir()
    with (d / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state = read(p / "execution.json")
            if (
                state["status"] not in ("failed", "interrupted", "running")
                or state["execution_id"] != d.name
                or fingerprint(spec) != state["config_sha256"]
            ):
                raise ValueError("execution cannot resume")
            if (p / "artifact_hashes.sha256").exists() and read_seal(
                p / "artifact_hashes.sha256"
            ) != inventory(d):
                raise ValueError("archive changed since last attempt")
            if state["status"] == "running":
                for pid in (state.get("pid"), state.get("child_pid")):
                    if pid and Path("/proc", str(pid)).exists():
                        raise ValueError("recorded process still present")
            m = snapshot(p)
            if state["extended"] != m["extended"]:
                raise ValueError("resume source identity")
        else:
            public_config(spec)
            safe_text(json.dumps(spec).encode())
            state = dict(
                schema_version=1,
                status="created",
                execution_id=d.name,
                result_version=version,
                parent_execution_id=spec.get("parent_execution_id"),
                experiment_type=spec["experiment_type"],
                config_sha256=fingerprint(spec),
                experiment_id=None,
                attempts=[],
            )
            save(p / "spec.json", spec)
        begin = time.monotonic()
        attempt = dict(
            start=now(),
            local_timezone=str(datetime.now().astimezone().tzinfo),
            pid=os.getpid(),
        )
        state["attempts"].append(attempt)
        state.update(status="running", pid=os.getpid(), child_pid=None)
        save(p / "execution.json", state)
        prev = os.environ.get("PROVENANCE_EXECUTION")
        os.environ["PROVENANCE_EXECUTION"] = str(d)
        child = None
        try:
            if not resume:
                root = Path(spec["root"]).resolve()
                m = capture(
                    p,
                    root,
                    spec,
                    lambda files: git_info.collect(p, root, {"files": files}),
                )
                environment.record(p)
                state["extended"] = m["extended"]
                state["experiment_id"] = fingerprint(
                    [
                        {
                            k: v
                            for k, v in spec.items()
                            if k
                            not in ("result_version", "parent_execution_id", "root")
                        },
                        m["extended"],
                    ]
                )
                save(p / "execution.json", state)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "provenance.independent",
                        str(p),
                        str(d / "source"),
                    ],
                    cwd=str(Path(__file__).resolve().parents[1]),
                    check=True,
                    env=dict(
                        os.environ,
                        PROVENANCE_EXECUTION="",
                        PYTHONDONTWRITEBYTECODE="1",
                        PYTHONPATH="",
                    ),
                )
                for asset in spec.get("assets", []):
                    runtime.asset(**asset)
            else:
                source = d / "source"
                from .storage import file_hash

                if any(f.is_symlink() for f in source.rglob("*")) or {
                    f.relative_to(source).as_posix(): file_hash(f)
                    for f in source.rglob("*")
                    if f.is_file()
                } != {k: v["sha256"] for k, v in m["files"].items()}:
                    raise ValueError("restored execution source differs")
            root = d / "source"
            if spec.get("benchmark"):
                cmd = [sys.executable, "-m", "provenance.benchmark_bridge"]
            else:
                entry = str(relative(spec["entry"]))
                if entry not in m["files"]:
                    raise ValueError("entry outside snapshot")
                cmd = (
                    (["/bin/bash"] if spec.get("shell") else [sys.executable])
                    + [str(root / entry)]
                    + spec.get("args", [])
                )
            allowed = (
                "PATH",
                "HOME",
                "LANG",
                "LC_ALL",
                "TZ",
                "LD_LIBRARY_PATH",
                "CONDA_PREFIX",
                "CONDA_DEFAULT_ENV",
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONHASHSEED",
                "TMPDIR",
            )
            env = dict(
                {k: os.environ[k] for k in allowed if k in os.environ},
                PROVENANCE_EXECUTION=str(d),
                PYTHONPATH=str(root),
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONNOUSERSITE="1",
                PROVENANCE_RESUME=str(int(bool(resume))),
                PROVENANCE_OUTPUT=str(d / "outputs"),
            )
            env.pop("PYTHONHOME", None)
            attempt.update(command=cmd, cwd=str(root))
            with (d / ("attempt-%02d.log" % len(state["attempts"]))).open("xb") as log:
                child = subprocess.Popen(
                    cmd,
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(lock.fileno(),),
                )
                state["child_pid"] = child.pid
                save(p / "execution.json", state)
                rc = child.wait()
            attempt["exitcode"] = rc
            if rc:
                raise RuntimeError("child exit " + str(rc))
            if spec.get("benchmark"):
                state["experiment_id"] = read(p / "benchmark_result.json")[
                    "experiment_id"
                ]
                from .verify import lines

                asset_path = p / "assets.jsonl"
                if asset_path.exists():
                    rows = lines(asset_path)
                    for row in rows:
                        row["experiment_id"] = state["experiment_id"]
                    asset_path.write_text(
                        "".join(
                            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                        )
                    )
            state["status"] = "completed"
        except BaseException as exc:
            if child and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()
            state["status"] = (
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            )
            attempt["reason"] = str(exc)
        finally:
            if prev is None:
                del os.environ["PROVENANCE_EXECUTION"]
            else:
                os.environ["PROVENANCE_EXECUTION"] = prev
            attempt.update(end=now(), seconds=time.monotonic() - begin)
            save(p / "execution.json", state)
        if resume and (p / "artifact_hashes.sha256").exists():
            (p / "artifact_hashes.sha256").rename(
                p / ("prior-seal-%d.json" % len(state["attempts"]))
            )
        runtime.lineage(p, state, spec)
        write_seal(p / "artifact_hashes.sha256", inventory(d))
        report = verify(d)
        save(p / "provenance_verification.json", report)
    return d, report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("spec", type=Path)
    run.add_argument("output", type=Path)
    for action in ("resume", "verify", "restore"):
        cmd = sub.add_parser(action)
        cmd.add_argument("execution", type=Path)
        if action == "restore":
            cmd.add_argument("destination", type=Path)
    prep = sub.add_parser("benchmark-spec")
    prep.add_argument("project", type=Path)
    prep.add_argument("model")
    prep.add_argument("version")
    prep.add_argument("data", type=Path)
    prep.add_argument("warmup", nargs=5, type=Path)
    diff = sub.add_parser("diff")
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    args = parser.parse_args()
    if args.action == "diff":
        left, right = [
            snapshot(d / "provenance")["files"] for d in (args.left, args.right)
        ]
        for name in sorted(set(left) | set(right)):
            old = left.get(name, {}).get("sha256")
            new = right.get(name, {}).get("sha256")
            if old != new:
                print(json.dumps(dict(path=name, old=old, new=new), ensure_ascii=False))
        return

    def interrupted(signum, frame):
        raise KeyboardInterrupt("signal " + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    if args.action == "benchmark-spec":
        from .benchmark_bridge import specification

        print(
            json.dumps(
                specification(
                    args.project, args.model, args.warmup, args.data, args.version
                ),
                indent=2,
            )
        )
        return
    if args.action == "restore":
        from .storage import file_hash

        folder = args.execution / "provenance"
        seal = read_seal(folder / "artifact_hashes.sha256")
        for name in ("source_manifest.json", "source_snapshot.tar.xz"):
            if file_hash(folder / name) != seal["provenance/" + name]:
                raise ValueError("snapshot differs from execution seal")
        snapshot(folder)
        snapshot(folder, args.destination.absolute())
        return
    if args.action == "verify":
        report = verify(args.execution.resolve())
    elif args.action == "resume":
        d = args.execution.resolve()
        d, report = launch(read(d / "provenance/spec.json"), d.parent.parent, d)
        print(d)
    else:
        spec = read(args.spec)
        spec["root"] = str((args.spec.resolve().parent / spec["root"]).resolve())
        d, report = launch(spec, args.output)
        print(d)
    print(json.dumps(report, ensure_ascii=False))
    sys.exit({"passed": 0, "failed": 1, "unverified": 2}[report["status"]])


if __name__ == "__main__":
    main()
