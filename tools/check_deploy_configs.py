# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Static validator for deploy / residency YAML files.

Why this exists
---------------
The sync manual's L7 step is "run every production deploy config through the
field validator the engine actually uses". That validator needs a CUDA-capable
environment (it imports torch and vllm), so it cannot run on a laptop or in the
static part of a sync. This tool reproduces the *shape* of that check without
importing anything heavy:

* the allowed field names are read out of the dataclass declarations with
  :mod:`ast`, so they track the source instead of a copy;
* a stage key that is neither a ``StageDeployConfig`` field nor a recognized
  engine arg silently lands in ``engine_extras`` and is only rejected later, at
  engine construction — which is the "unknown field fails at startup" failure
  mode the manual warns about;
* ``model_runner: v1`` is a hard startup error since upstream #10365 removed
  ModelRunner V1, so a stale ``v1`` fails here instead of on the GPU box.

Usage
-----
    python3 tools/check_deploy_configs.py                 # ours, strict
    python3 tools/check_deploy_configs.py --strict-vendor # also fail on vllm_omni/deploy
    python3 tools/check_deploy_configs.py path/to/dir ...

Exit status is 0 when every checked file passes.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Stage keys the schema consumes itself instead of forwarding to engine args.
# Mirrors ``_STAGE_RESERVED_KEYS`` in vllm_omni/config/stage_config.py; kept as
# a literal because importing that module pulls in torch.
STAGE_RESERVED_KEYS = frozenset(
    {
        "async_chunk",
        "model_runner",
        "stage_id",
        "devices",
        "num_replicas",
        "env",
        "output_connectors",
        "input_connectors",
        "default_sampling_params",
        "default_pooling_params",
        "engine_extras",
        "engine_args",
        "runtime",
        "dit_load_aware",
    }
)

# Top-level keys consumed by the YAML loader before the dataclass is built.
# ``base_config`` triggers inheritance (stage_config.py::_load_deploy_yaml).
LOADER_KEYS = frozenset({"base_config"})

# Container keys whose *values* are free-form (connector names, per-stage
# overrides) and therefore not checked against a dataclass.
FREE_FORM_KEYS = frozenset({"connectors", "edges", "extras", "engine_extras", "engine_args", "runtime", "env"})


def dataclass_fields(path: Path, names: set[str]) -> dict[str, set[str]]:
    """Field names per dataclass, read from source without importing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in names:
            continue
        fields = {st.target.id for st in node.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)}
        if fields:
            out[node.name] = fields
    missing = names - set(out)
    if missing:
        raise SystemExit(f"{path}: cannot find dataclass field declarations for {sorted(missing)}")
    return out


def vllm_engine_args_fields() -> tuple[set[str], Path | None]:
    """Field names of vLLM's ``EngineArgs`` (which OmniEngineArgs inherits).

    ``parallel_config``, ``enable_prefix_caching``, ``dtype`` and friends live on
    the vLLM base class, so they are invisible to an AST walk of this repo. If a
    vLLM source tree is reachable we read it; otherwise stage-level key checking
    degrades to a warning instead of guessing.
    """
    try:
        import vllm  # noqa: PLC0415 - optional, only used when the env has it
    except Exception:  # noqa: BLE001
        return set(), None
    candidate = Path(vllm.__file__).parent / "engine" / "arg_utils.py"
    if not candidate.is_file():
        return set(), None
    try:
        fields = dataclass_fields(candidate, {"EngineArgs"})
    except SystemExit:
        return set(), None
    return fields.get("EngineArgs", set()), candidate


def load_schema() -> dict[str, set[str]]:
    stage = dataclass_fields(REPO_ROOT / "vllm_omni/config/stage_config.py", {"DeployConfig", "StageDeployConfig"})
    engine = dataclass_fields(REPO_ROOT / "vllm_omni/engine/arg_utils.py", {"OmniEngineArgs"})
    residency = dataclass_fields(
        REPO_ROOT / "vllm_omni/entrypoints/openai/residency_config.py",
        {"ResidencyDeployment", "ResidencyEngineSpec"},
    )
    inherited, source = vllm_engine_args_fields()
    return {
        "vllm_engine_args": inherited,
        "vllm_engine_args_source": source,
        "deploy": stage["DeployConfig"],
        "stage": stage["StageDeployConfig"],
        "engine_args": engine["OmniEngineArgs"],
        "residency": residency["ResidencyDeployment"],
        "residency_engine": residency["ResidencyEngineSpec"],
    }


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    @staticmethod
    def _label(path: Path) -> str:
        try:
            return str(path.relative_to(REPO_ROOT))
        except ValueError:
            return str(path)

    def error(self, path: Path, msg: str) -> None:
        self.errors.append(f"{self._label(path)}: {msg}")

    def warn(self, path: Path, msg: str) -> None:
        self.warnings.append(f"{self._label(path)}: {msg}")


def check_runner(rep: Report, path: Path, where: str, value: object) -> None:
    if value is None:
        return
    if value not in ("v1", "v2"):
        rep.error(path, f"{where}: model_runner must be 'v1' or 'v2', got {value!r}")
    elif value == "v1":
        rep.error(
            path,
            f"{where}: model_runner: v1 is a hard startup error since upstream #10365 removed "
            "ModelRunner V1 (config/stage_config.py::resolve_stage_model_runner); declare v2",
        )


def check_deploy(rep: Report, path: Path, doc: dict, schema: dict[str, set[str]]) -> None:
    unknown_top = sorted(set(doc) - schema["deploy"] - LOADER_KEYS)
    if unknown_top:
        rep.error(path, f"unknown top-level key(s) {unknown_top}; allowed: {sorted(schema['deploy'])}")

    check_runner(rep, path, "top-level", doc.get("model_runner"))

    stages = doc.get("stages")
    if not isinstance(stages, list) or not stages:
        rep.error(path, "no `stages` list")
        return

    inherited = schema["vllm_engine_args"]
    allowed_stage = schema["stage"] | STAGE_RESERVED_KEYS | schema["engine_args"] | inherited
    # Without vLLM's own EngineArgs we cannot tell an inherited engine arg from a
    # typo, so stage-level findings become warnings instead of false failures.
    strict_stage_keys = bool(inherited)
    seen_ids: list[object] = []
    for idx, stage in enumerate(stages):
        if not isinstance(stage, dict):
            rep.error(path, f"stages[{idx}] is not a mapping")
            continue
        if "stage_id" not in stage:
            rep.error(path, f"stages[{idx}] has no stage_id")
        else:
            seen_ids.append(stage["stage_id"])
        unknown = sorted(set(stage) - allowed_stage)
        if unknown:
            msg = (
                f"stage {stage.get('stage_id', idx)}: key(s) {unknown} are not StageDeployConfig fields, "
                "reserved keys, or a known engine arg — they would fall into engine_extras and are only "
                "rejected at engine construction"
            )
            (rep.error if strict_stage_keys else rep.warn)(path, msg)
        check_runner(rep, path, f"stage {stage.get('stage_id', idx)}", stage.get("model_runner"))
        for sub in ("engine_args", "runtime"):
            payload = stage.get(sub)
            if isinstance(payload, dict):
                unknown_sub = sorted(set(payload) - allowed_stage - {"devices", "num_replicas", "env"})
                if unknown_sub:
                    (rep.error if strict_stage_keys else rep.warn)(
                        path,
                        f"stage {stage.get('stage_id', idx)}.{sub}: unknown key(s) {unknown_sub}",
                    )
    dupes = sorted({str(x) for x in seen_ids if seen_ids.count(x) > 1})
    if dupes:
        rep.error(path, f"duplicate stage_id(s): {dupes}")

    platforms = doc.get("platforms")
    if isinstance(platforms, dict):
        for name, section in platforms.items():
            if not isinstance(section, dict):
                rep.error(path, f"platforms.{name} is not a mapping")
                continue
            unknown = sorted(set(section) - schema["deploy"] - {"stages", "overrides", "devices", "env", "connectors"})
            if unknown:
                rep.error(path, f"platforms.{name}: unknown key(s) {unknown}")
            if section.get("model_runner") == "v1":
                rep.error(path, f"platforms.{name}: model_runner: v1 is rejected by the engine")


def check_residency(rep: Report, path: Path, doc: dict, schema: dict[str, set[str]]) -> None:
    unknown = sorted(set(doc) - schema["residency"])
    if unknown:
        rep.error(path, f"unknown residency key(s) {unknown}; allowed: {sorted(schema['residency'])}")
    engines = doc.get("engines")
    if not isinstance(engines, list) or not engines:
        rep.error(path, "residency config has no `engines` list")
        return
    for idx, spec in enumerate(engines):
        if not isinstance(spec, dict):
            rep.error(path, f"engines[{idx}] is not a mapping")
            continue
        unknown = sorted(set(spec) - schema["residency_engine"])
        if unknown:
            rep.error(path, f"engines[{idx}]: unknown key(s) {unknown}")


def read_with_inheritance(path: Path, rep: Report, depth: int = 0) -> dict | None:
    """Load a deploy YAML, resolving a single ``base_config`` hop for checking."""
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report and continue
        rep.error(path, f"YAML parse failure: {exc}")
        return None
    if not isinstance(doc, dict):
        rep.error(path, "top level is not a mapping")
        return None
    base = doc.pop("base_config", None)
    if base is None:
        return doc
    if depth > 8:
        rep.error(path, "base_config chain deeper than 8")
        return doc
    base_path = (path.parent / str(base)).resolve()
    if not base_path.is_file():
        rep.error(path, f"base_config {base!r} does not resolve to a file")
        return doc
    inherited = read_with_inheritance(base_path, rep, depth + 1) or {}
    merged = dict(inherited)
    for key, value in doc.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            deep = dict(merged[key])
            deep.update(value)
            merged[key] = deep
        else:
            merged[key] = value
    return merged


def check_file(rep: Report, path: Path, schema: dict[str, set[str]]) -> None:
    doc = read_with_inheritance(path, rep)
    if doc is None:
        return
    if "engines" in doc:
        check_residency(rep, path, doc, schema)
    else:
        check_deploy(rep, path, doc, schema)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="files or directories (default: deploy-configs)")
    ap.add_argument(
        "--strict-vendor",
        action="store_true",
        help="also fail on vllm_omni/deploy (upstream-owned files; reported as warnings otherwise)",
    )
    args = ap.parse_args(argv)

    schema = load_schema()
    rep = Report()

    targets: list[Path] = []
    for raw in args.paths or ["deploy-configs"]:
        p = (REPO_ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
        if p.is_dir():
            targets.extend(sorted(p.rglob("*.yaml")) + sorted(p.rglob("*.yml")))
        elif p.is_file():
            targets.append(p)
        else:
            print(f"skip: {raw} does not exist", file=sys.stderr)

    vendor = sorted((REPO_ROOT / "vllm_omni/deploy").glob("*.yaml"))
    vendor_rep = Report()
    for path in vendor:
        check_file(vendor_rep, path, schema)

    for path in targets:
        check_file(rep, path, schema)

    for line in rep.warnings:
        print(f"WARN  {line}")
    for line in rep.errors:
        print(f"ERROR {line}")

    if args.strict_vendor:
        for line in vendor_rep.errors:
            print(f"ERROR {line} (vendor)")
        vendor_errors = vendor_rep.errors
    else:
        vendor_errors = []
        if vendor_rep.errors:
            print(
                f"NOTE  vllm_omni/deploy: {len(vendor_rep.errors)} finding(s) in upstream-owned configs; "
                "rerun with --strict-vendor to fail on them"
            )
            for line in vendor_rep.errors[:5]:
                print(f"      e.g. {line}")

    if not schema["vllm_engine_args"]:
        print(
            "NOTE  vLLM's EngineArgs schema is not reachable here, so stage-level key findings are "
            "warnings. Re-run inside the serving image for the strict form of this check."
        )
    checked = len(targets)
    failed = len(rep.errors) + len(vendor_errors)
    print(f"checked {checked} file(s); {failed} violation(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
