import importlib.metadata as md
import json
import os
import platform
import sys
import sysconfig
from pathlib import Path
from urllib.parse import urlsplit
from .storage import save


def record(folder):
    packages = []
    for dist in md.distributions():
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        url = urlsplit(origin.get("url", ""))
        safe_origin = (
            (url.scheme + "://" + (url.hostname or "") + url.path)
            if url.scheme in ("https", "http", "file")
            else None
        )
        packages.append(
            dict(
                name=dist.metadata["Name"],
                version=dist.version,
                origin=safe_origin,
                installer=(dist.read_text("INSTALLER") or "").strip(),
                vcs=origin.get("vcs_info"),
                archive=origin.get("archive_info"),
                editable=origin.get("dir_info", {}).get("editable", False),
                location=str(dist.locate_file("")),
            )
        )
    conda = []
    for p in sorted((Path(sys.prefix) / "conda-meta").glob("*.json")):
        data = json.loads(p.read_bytes())
        conda.append({k: data.get(k) for k in ("name", "version", "build", "sha256")})
    save(
        folder / "environment.json",
        dict(
            python=sys.executable,
            version=sys.version,
            platform=platform.platform(),
            conda=os.environ.get("CONDA_DEFAULT_ENV"),
            packages=packages,
            conda_packages=conda,
            library_roots=sorted(
                {
                    sysconfig.get_path(k)
                    for k in ("stdlib", "platstdlib", "purelib", "platlib")
                }
            ),
            variables={
                k: os.environ[k]
                for k in (
                    "CUDA_VISIBLE_DEVICES",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "PYTHONHASHSEED",
                )
                if k in os.environ
            },
        ),
    )
