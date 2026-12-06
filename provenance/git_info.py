import os
import subprocess
from pathlib import Path
from .storage import now, save, safe_text


def collect(folder, root, manifest):
    outcomes = {}

    def git(*args):
        r = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        outcomes[" ".join(args[:2])] = r.returncode
        return r.stdout if r.returncode == 0 else b""

    top = git("rev-parse", "--show-toplevel").decode().strip()
    head = git("rev-parse", "--verify", "HEAD").decode().strip() if top else ""
    branch = (
        git("symbolic-ref", "--short", "-q", "HEAD").decode().strip() if top else ""
    )
    state = dict(
        time=now(),
        repository=top or None,
        commit=head or None,
        branch=branch or None,
        detached=bool(head and not branch),
        commands=outcomes,
    )
    if top:
        root = Path(top)
        state["tree"] = git("rev-parse", "HEAD^{tree}").decode().strip() or None
        raw = git("status", "--porcelain=v1", "--no-renames", "-z", "-uall").split(
            b"\0"
        )
        entries = [(p[:2].decode(), os.fsdecode(p[3:])) for p in raw if p]
        state.update(
            dirty=bool(entries),
            staged=[p for xy, p in entries if xy[0] not in " ?"],
            unstaged=[p for xy, p in entries if xy[1] not in " ?"],
            submodules=git("submodule", "status", "--recursive").decode(),
        )
        save(
            folder / "git_untracked_files.json", [p for xy, p in entries if xy == "??"]
        )
        names = [
            str(Path(v["origin"]).relative_to(root))
            for v in manifest["files"].values()
            if root in Path(v["origin"]).parents
        ]
        for label, flags in [("staged", ["--cached"]), ("unstaged", [])]:
            # No binary input or secrets in patches. Omit unsafe diff as a whole.
            patch = (
                git(
                    "--literal-pathspecs",
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    *flags,
                    "--",
                    *names
                )
                if names
                else b""
            )
            try:
                safe_text(patch)
            except (ValueError, UnicodeError):
                patch = b""
                state[label + "_patch_omitted"] = "potential sensitive content"
            (folder / ("git_" + label + ".patch")).write_bytes(patch)
    save(folder / "git_state.json", state)
