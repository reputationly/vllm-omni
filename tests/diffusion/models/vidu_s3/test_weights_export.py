# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only tests for Vidu S3 export validation.

The 2026-12-07 weight release spells the export precision ``gemm_backend``
instead of ``precision``, so ``validate_export`` accepts either spelling but
must reject exports that declare nothing, declare a non-string, or declare two
disagreeing values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vllm_omni.diffusion.models.vidu_s3.weights import validate_export

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _export_dir(
    root: Path,
    *,
    task: str,
    kind: str,
    config: dict,
    manifest_extra: dict,
) -> Path:
    directory = root / f"{task}-{kind}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"task": task, **config}))
    manifest = {"task": task, "kind": kind, "shards": ["model.safetensors"], **manifest_extra}
    (directory / "export_manifest.json").write_text(json.dumps(manifest))
    (directory / "model.safetensors").write_bytes(b"")
    return directory


@pytest.mark.parametrize(
    ("task", "kind", "precision"),
    [
        ("avatar", "mini", "int8"),
        ("editing", "mini", "int8"),
        ("avatar", "pro", "w4a8"),
        ("editing", "pro", "w4a8"),
        ("avatar", "refiner", "int8"),
        ("editing", "refiner", "int8"),
    ],
)
def test_gemm_backend_alias_is_accepted(tmp_path: Path, task: str, kind: str, precision: str) -> None:
    """The 2026-12-07 release writes only ``gemm_backend``; all six exports load."""
    directory = _export_dir(
        tmp_path,
        task=task,
        kind=kind,
        config={"gemm_backend": precision},
        manifest_extra={"gemm_backend": precision},
    )
    validate_export(directory, task, kind)


@pytest.mark.parametrize("task,kind", [("avatar", "mini"), ("editing", "pro"), ("avatar", "refiner")])
def test_precision_spelling_is_still_accepted(tmp_path: Path, task: str, kind: str) -> None:
    """Newer exports keep the ``precision`` spelling and behave as before."""
    precision = "w4a8" if kind == "pro" else "int8"
    directory = _export_dir(
        tmp_path,
        task=task,
        kind=kind,
        config={"precision": precision},
        manifest_extra={"precision": precision},
    )
    validate_export(directory, task, kind)


def test_missing_declaration_is_rejected(tmp_path: Path) -> None:
    directory = _export_dir(tmp_path, task="editing", kind="mini", config={}, manifest_extra={})
    with pytest.raises(ValueError, match="expected editing mini int8 weights"):
        validate_export(directory, "editing", "mini")


def test_non_string_declaration_is_rejected(tmp_path: Path) -> None:
    directory = _export_dir(
        tmp_path,
        task="editing",
        kind="mini",
        config={"precision": 8},
        manifest_extra={"gemm_backend": "int8"},
    )
    with pytest.raises(ValueError, match="expected editing mini int8 weights"):
        validate_export(directory, "editing", "mini")


@pytest.mark.parametrize("bad_value", [["int8"], {"precision": "int8"}, 8, True])
def test_non_scalar_declaration_is_rejected(tmp_path: Path, bad_value: object) -> None:
    """Unhashable or non-string declarations must fail validation, not raise TypeError."""
    directory = _export_dir(
        tmp_path,
        task="editing",
        kind="mini",
        config={"precision": bad_value},
        manifest_extra={"gemm_backend": "int8"},
    )
    with pytest.raises(ValueError, match="expected editing mini int8 weights"):
        validate_export(directory, "editing", "mini")


def test_conflicting_declarations_are_rejected(tmp_path: Path) -> None:
    directory = _export_dir(
        tmp_path,
        task="editing",
        kind="mini",
        config={"precision": "int8", "gemm_backend": "w4a8"},
        manifest_extra={"precision": "int8"},
    )
    with pytest.raises(ValueError, match="expected editing mini int8 weights"):
        validate_export(directory, "editing", "mini")


def test_wrong_precision_is_rejected(tmp_path: Path) -> None:
    directory = _export_dir(
        tmp_path,
        task="avatar",
        kind="pro",
        config={"gemm_backend": "int8"},
        manifest_extra={"gemm_backend": "int8"},
    )
    with pytest.raises(ValueError, match="expected avatar pro w4a8 weights"):
        validate_export(directory, "avatar", "pro")


def test_wrong_task_is_rejected(tmp_path: Path) -> None:
    directory = _export_dir(
        tmp_path,
        task="avatar",
        kind="mini",
        config={"gemm_backend": "int8"},
        manifest_extra={"gemm_backend": "int8"},
    )
    with pytest.raises(ValueError, match="expected editing mini int8 weights"):
        validate_export(directory, "editing", "mini")
