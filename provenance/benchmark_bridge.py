"""ASR only. No changes to runner or measured calls."""
import ast
import hashlib
import json
import os
from pathlib import Path


def legacy(root, captured):
    # Execute only the three original helper definitions, without importing CUDA libraries.
    namespace = dict(json=json, hashlib=hashlib)
    for name, names in [
        ("result_io", ["fingerprint", "json_bytes"]),
        ("runner", ["file_hash"]),
    ]:
        tree = ast.parse((root / "benchmark" / (name + ".py")).read_text())
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        exec(compile(tree, name, "exec"), namespace)
    sources = sorted((root / "benchmark").rglob("*.py")) + [root / "config/metrics.py"]
    hashes = {
        p.relative_to(root).as_posix(): namespace["file_hash"](p) for p in sources
    }
    if any(captured.get(k) != v for k, v in hashes.items()):
        raise ValueError("legacy capture differs from live files")
    return namespace["fingerprint"](hashes)


def main():
    from benchmark import runner
    from .runtime import directory
    from .storage import read
    import yaml

    d = directory()
    cfg = read(d / "provenance/spec.json")["benchmark"]
    root = Path.cwd()
    if cfg.get("fixture"):
        from tests.mock_experiment import fixture

        registry, warmup, manifest, data = fixture(d / "outputs/fixture", "cpu")
        kwargs = dict(synthetic=True, manifest=manifest)
        model = "mock"
    else:
        import sys

        if (
            cfg.get("python_executable")
            and Path(sys.executable).absolute()
            != Path(cfg["python_executable"]).absolute()
        ):
            raise ValueError("use the model registry interpreter")
        model = cfg["model_id"]
        registry = root / "config/model_registry.yaml"
        warmup = list(map(Path, cfg["warmup"]))
        data = Path(cfg["data_root"])
        kwargs = {}
        # A dynamic local code dependency is explicitly captured at this relative path.
        models = yaml.safe_load(registry.read_text())
        if models["models"][model].get("source_path"):
            source = root / "local_model_code"
            if not source.is_dir():
                raise ValueError("declare local_model_code dependency files")
            models["models"][model]["source_path"] = "local_model_code"
            registry = d / "outputs/effective_registry.yaml"
            registry.write_text(yaml.safe_dump(models))
    result = runner.run_experiment(
        model,
        registry,
        warmup,
        d / "outputs/results",
        data_root=data,
        config_version=d.parent.name,
        resume=os.environ.get("PROVENANCE_RESUME") == "1",
        **kwargs
    )
    from .storage import save

    summary = read(result / "summary.json")
    save(
        d / "provenance/benchmark_result.json",
        dict(path=str(result.relative_to(d)), experiment_id=summary["experiment_id"]),
    )
    if summary["status"] != (
        "memory_unavailable" if cfg.get("fixture") else "complete"
    ):
        raise RuntimeError("incomplete benchmark")


if __name__ == "__main__":
    main()


def specification(project, model_id, warmup, data_root, version):
    """Prepare an explicit source and input inventory for the chosen model."""
    import yaml
    from .storage import relative

    registry = yaml.safe_load((project / "config/model_registry.yaml").read_text())
    model = dict(registry.get("defaults", {}))
    model.update(registry["models"][model_id])
    if not model.get("enabled"):
        raise ValueError("disabled model")
    weight = Path(model["local_model_path"])
    assets = []

    def add(kind, path, sha=None):
        assets.append(
            dict(
                asset_type=kind,
                role="input",
                location=str(path.resolve()),
                expected_sha256=sha,
                version=model["revision"] if kind == "model" else None,
            )
        )

    if weight.is_file():
        add("model", weight, model.get("checkpoint_sha256"))
    else:
        for k, h in model["asset_sha256"].items():
            add("model", weight / relative(k), h)
    manifest = "manifests/heliox1_benchmark_v1"
    add("dataset_manifest", project / (manifest + ".jsonl"))
    for path in warmup:
        add("warmup", path)
    deps = {
        "local_model_code/" + k: str(Path(model["source_path"]) / relative(k))
        for k in model.get("source_sha256", {})
    }
    return dict(
        root=str(project.resolve()),
        result_version=version,
        experiment_type="asr_benchmark",
        benchmark=dict(
            model_id=model_id,
            python_executable=model.get("python_executable"),
            data_root=str(data_root.resolve()),
            warmup=[str(p.resolve()) for p in warmup],
        ),
        assets=assets,
        dependencies=deps,
        sources=[
            "benchmark/**/*.py",
            "config/*.py",
            "config/model_registry.yaml",
            "config/metrics_config.yaml",
            "scripts/build_manifest.py",
            manifest + ".jsonl",
            manifest + ".sha256",
            manifest + "_statistics.json",
        ],
    )
