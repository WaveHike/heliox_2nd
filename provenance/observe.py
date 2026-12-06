"""Activated by the archived sitecustomize in each participating interpreter."""
import atexit
import os
import sys
import time
from pathlib import Path
from .storage import now, save


def start():
    folder = Path(os.environ["PROVENANCE_EXECUTION"]) / "provenance/processes"
    start_time = now()
    start_clock = time.monotonic()
    pid = os.getpid()
    info = dict(
        pid=pid,
        parent=os.getppid(),
        start=start_time,
        execution_id=folder.parents[1].name,
        interpreter=sys.executable,
        cwd=os.getcwd(),
    )
    path = folder / ("{}-{}.json".format(pid, time.time_ns()))
    save(path, info)
    paths = set()
    children = []

    def observe(event, args):
        if event == "subprocess.Popen":
            executable, argv, _, env = args
            name = os.path.basename(os.fsdecode(executable))
            # Record names and coverage, never raw command arguments.
            children.append(
                dict(
                    program=name,
                    python=name.startswith("python"),
                    disabled=any(x in ("-I", "-E", "-S") for x in argv)
                    if isinstance(argv, (list, tuple))
                    else True,
                    inherited=(
                        env is None
                        or (
                            env.get("PYTHONPATH") == os.environ.get("PYTHONPATH")
                            and env.get("PROVENANCE_EXECUTION")
                            == os.environ.get("PROVENANCE_EXECUTION")
                        )
                    ),
                )
            )
        if event == "os.fork":
            children.append(dict(program="fork", python=False))
        if event == "exec":
            filename = args[0].co_filename
            if filename and filename[0] != "<":
                paths.add(filename)

    sys.addaudithook(observe)

    def finish():
        origins = {
            name: str(module.__file__)
            for name, module in list(sys.modules.items())
            if getattr(module, "__file__", None)
        }
        info.update(
            end=now(),
            seconds=time.monotonic() - start_clock,
            modules=origins,
            executed=sorted(paths),
            children=children,
        )
        save(path, info)

    atexit.register(finish)
