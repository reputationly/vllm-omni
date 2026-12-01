#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run the MiniMax-H3 gate/showcase cases against a HyperFlow partition, same conditions.

"Same conditions" means the case file supplies everything a Pika run used -- prompt,
seed, width, height, seconds, aspect ratio, shift. The single forced field is
``num_inference_steps=8``: the HyperFlow partition pins its distilled grid, so a request
carrying another count is rejected with 400 (the case files already say 8 for the
g*/s* groups; the x*/y* groups say 50 and are skipped rather than silently rewritten).

Task names are translated because the cases predate the serving contract:

    t2va            -> t2va
    i2v / flf2v     -> fl2va     (first keyframe, first+last keyframe)
    ref2va          -> ref2va    (needs the Ref2VA partition service)
    l2va            -> skipped   (last-frame-only anchoring is not a served task)

Output layout (all symlinks, so nothing is duplicated across NFS):

    <out>/index.json                       conditions + status + timings
    <out>/videos/<case>/<condition>.mp4    the real file, fetched from the container
    <out>/meta/<case>.json                 request body actually sent
    <out>/conditions/<condition>.mp4       symlink, named by condition
    <out>/conditions/<case>__pika-reference.mp4  symlink to the upstream showcase clip

Runs on the service node (it needs ``docker cp`` for the container's ``/tmp/storage``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CASES_DIR = Path("docs/h3-gate-cases")
SHOWCASE_DIR = Path("/nfs-models/wuhanjisuan894/h3_gate/assets/pika_showcase")
MEDIA_ROOT = Path("/nfs-output")

_TASK_MAP = {"t2va": "t2va", "i2v": "fl2va", "flf2v": "fl2va", "ref2va": "ref2va"}
_SKIP_TASKS = {"l2va"}


def _post(url: str, body: dict) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def _read_json_tolerant(path: Path) -> dict:
    """Some case files were authored on GBK Windows boxes; try UTF-8 then GBK.

    A hard UTF-8 read aborts the whole run on one stray byte, which is a silly way to
    lose an hour of generation.
    """
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(raw.decode(encoding))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise ValueError(f"cannot decode {path} as utf-8 or gb18030")


def _read_text_tolerant(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def load_cases(patterns: list[str], cases_dir: Path = CASES_DIR) -> list[dict]:
    """Case JSONs from the gate suite, plus the Pika showcase prompts (text-only)."""
    cases: list[dict] = []
    for path in sorted(cases_dir.glob("*.json")):
        # Skip the manifest and macOS AppleDouble siblings (``._foo.json``), which are
        # binary resource forks and would abort the run on a decode error.
        if path.name == "manifest.json" or path.name.startswith("._"):
            continue
        case = _read_json_tolerant(path)
        case.setdefault("id", path.stem)
        cases.append(case)

    # The showcase prompts are plain text; every one of them is a single-shot t2va prompt.
    for txt in sorted(SHOWCASE_DIR.glob("*.txt")):
        if txt.name.startswith("._"):
            continue
        cases.append(
            {
                "id": f"showcase_{txt.stem}",
                "prompt": _read_text_tolerant(txt),
                "width": 1344,
                "height": 756,
                "fps": 24,
                "seconds": "5",
                "num_inference_steps": 8,
                "seed": 42,
                "aspect_ratio": "16:9",
                "extra_params": {"task": "t2va", "flow_shift": 12, "audio_flow_shift": 3},
                "_reference_video": str(SHOWCASE_DIR / f"{txt.stem}.mp4"),
            }
        )

    if not patterns:
        return cases
    return [c for c in cases if any(p in c["id"] for p in patterns)]


_MEDIA_FIELDS = ("image_path", "video_path", "audio_path")


def stage_media(case: dict) -> dict[str, list[str]]:
    """Copy every reference under the served ``--allowed-local-media-path``.

    ref2va takes image / video / audio references through separate bucketed fields; a
    path outside the served root is a 400, so anything under ``/nfs-models`` is copied
    into ``/nfs-output`` first.
    """
    staged: dict[str, list[str]] = {}
    for field in _MEDIA_FIELDS:
        raw = case.get(field)
        if not raw:
            continue
        paths: list[str] = []
        for item in str(raw).split(","):
            item = item.strip()
            if not item:
                continue
            source = Path(item)
            if not source.is_file():
                raise FileNotFoundError(f"{case['id']}: {field} missing: {source}")
            if str(source).startswith(str(MEDIA_ROOT)):
                paths.append(str(source))
                continue
            target = MEDIA_ROOT / "hf-eval-media" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)
            paths.append(str(target))
        if paths:
            staged[field] = paths
    return staged


def build_body(case: dict, task: str, media: dict[str, list[str]], seed: int, steps: int | None = 8) -> dict:
    extra = dict(case.get("extra_params") or {})
    extra["task"] = task
    extra.setdefault("flow_shift", 12)
    extra.setdefault("audio_flow_shift", 3)
    extra.setdefault("aspect_ratio", case.get("aspect_ratio", "16:9"))
    body = {
        "prompt": case["prompt"],
        "width": int(case["width"]),
        "height": int(case["height"]),
        "fps": int(case.get("fps", 24)),
        "seconds": str(case["seconds"]),
        "seed": int(seed),
        "extra_params": extra,
    }
    if steps is not None:
        # None omits the field entirely, which is how a partition pins its own count (Pika: 6,
        # HyperFlow: 8). Passing a number the partition does not accept is a 400.
        body["num_inference_steps"] = int(steps)
    for field, paths in media.items():
        body[field] = ",".join(paths)
    return body


def condition_name(case: dict, task: str, seed: int, *, tag: str = "hyperflow8step") -> str:
    return f"{case['id']}__{task}__{tag}__{case['width']}x{case['height']}__{case['seconds']}s__seed{seed}.mp4"


def run_case(
    port: int,
    container: str,
    out: Path,
    case: dict,
    seed: int,
    timeout_s: int,
    steps: int | None = 8,
    tag: str = "hyperflow8step",
    poll_interval_s: float = 10.0,
) -> dict:
    raw_task = str((case.get("extra_params") or {}).get("task", "t2va")).lower()
    record = {"id": case["id"], "requested_task": raw_task, "seed": seed}

    if raw_task in _SKIP_TASKS:
        record["status"] = "skipped"
        record["reason"] = f"task {raw_task!r} is not a served task (last-frame-only anchoring)"
        return record
    task = _TASK_MAP.get(raw_task)
    if task is None:
        record["status"] = "skipped"
        record["reason"] = f"unknown task {raw_task!r}"
        return record

    media = stage_media(case)
    body = build_body(case, task, media, seed, steps)
    name = condition_name(case, task, seed, tag=tag)
    record.update({"task": task, "condition": name, "media": media or None})

    started = time.time()
    try:
        accepted = _post(f"http://127.0.0.1:{port}/v1/tasks/video/", body)
    except urllib.error.HTTPError as exc:  # 4xx carries the engine's reason in the body
        record.update({"status": "rejected", "error": exc.read().decode()[:400]})
        return record
    task_id = accepted.get("task_id")
    record["task_id"] = task_id

    status = "pending"
    # Phase-level attribution: the wall clock alone cannot tell "8 vs 6 steps" (denoise)
    # from "cold compile" (prepare). Poll finely enough to time the transitions.
    phases: dict[str, float] = {}
    last_phase = ""
    phase_started = started
    while time.time() - started < timeout_s:
        time.sleep(poll_interval_s)
        try:
            state = _get(f"http://127.0.0.1:{port}/v1/tasks/{task_id}/status")
        except urllib.error.HTTPError:
            continue
        phase = str(state.get("phase") or "")
        if phase != last_phase:
            now = time.time()
            if last_phase:
                phases[last_phase] = round(phases.get(last_phase, 0.0) + (now - phase_started), 1)
            phase_started, last_phase = now, phase
        status = str(state.get("status", ""))
        if status in ("completed", "failed"):
            record["phase"] = state.get("phase")
            if state.get("error"):
                record["error"] = str(state["error"])[:400]
            break
    finished = time.time()
    if last_phase:
        phases[last_phase] = round(phases.get(last_phase, 0.0) + (finished - phase_started), 1)
    record["wall_s"] = round(finished - started, 1)
    record["phases"] = phases
    record["status"] = status

    if status != "completed":
        return record

    destination = out / "videos" / case["id"] / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["docker", "cp", f"{container}:/tmp/storage/{task_id}.mp4", str(destination)],
        check=True,
        capture_output=True,
    )
    record["video"] = str(destination)
    record["bytes"] = destination.stat().st_size
    return record


def link_conditions(out: Path, records: list[dict]) -> None:
    """Symlink every artifact into one flat, condition-named directory."""
    links = out / "conditions"
    links.mkdir(parents=True, exist_ok=True)
    for record in records:
        video = record.get("video")
        if not video:
            continue
        target = links / Path(video).name
        if target.is_symlink() or target.exists():
            target.unlink()
        target.symlink_to(Path("..") / "videos" / record["id"] / Path(video).name)


def link_references(out: Path, cases: list[dict], records: list[dict]) -> None:
    """Put the upstream Pika showcase clip next to ours, so a reviewer sees both."""
    by_id = {r["id"]: r for r in records}
    links = out / "conditions"
    links.mkdir(parents=True, exist_ok=True)
    for case in cases:
        reference = case.get("_reference_video")
        if not reference or case["id"] not in by_id:
            continue
        source = Path(reference)
        if not source.is_file():
            continue
        target = links / f"{case['id']}__pika-reference.mp4"
        if target.is_symlink() or target.exists():
            target.unlink()
        target.symlink_to(source)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--container", required=True, help="service container name (for docker cp)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partition", choices=["fl2va", "ref2va"], required=True)
    parser.add_argument("--cases", nargs="*", default=[], help="substring filters on case id")
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=CASES_DIR,
        help="directory of case JSONs (default: docs/h3-gate-cases)",
    )
    parser.add_argument("--seeds", nargs="*", type=int, default=[42])
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument(
        "--steps",
        default="8",
        help='sigma/NFE count to request; "auto" omits the field so the partition pins its own',
    )
    parser.add_argument("--poll", type=float, default=10.0, help="status poll interval, seconds")
    parser.add_argument("--tag", default="hyperflow8step", help="appears in the condition filename")
    parser.add_argument("--only-runnable", action="store_true", help="print what would run, submit nothing")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases, args.cases_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for case in cases:
        raw_task = str((case.get("extra_params") or {}).get("task", "t2va")).lower()
        task = _TASK_MAP.get(raw_task)
        # A fl2va service cannot serve ref2va and vice versa; keep the split honest.
        wrong_partition = (args.partition == "ref2va" and task != "ref2va") or (
            args.partition == "fl2va" and task == "ref2va"
        )
        if wrong_partition:
            records.append(
                {"id": case["id"], "requested_task": raw_task, "status": "skipped", "reason": "wrong partition"}
            )
            continue
        for seed in args.seeds:
            if args.only_runnable:
                records.append({"id": case["id"], "requested_task": raw_task, "status": "would-run"})
                break
            print(f"[{case['id']} seed={seed}] submitting", flush=True)
            steps = None if str(args.steps).lower() == "auto" else int(args.steps)
            record = run_case(args.port, args.container, args.out, case, seed, args.timeout, steps=steps, tag=args.tag)
            record["partition"] = args.partition
            print(f"[{case['id']} seed={seed}] {record['status']} {record.get('wall_s', '')}s", flush=True)
            records.append(record)
            # The tag belongs in the name: the same case is generated once per variant
            # (hyperflow8step, pika6step, ...) and a shared name loses all but the last.
            (args.out / "meta").mkdir(parents=True, exist_ok=True)
            path = args.out / "meta" / f"{case['id']}__{args.tag}__seed{seed}.json"
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.only_runnable:
        link_conditions(args.out, records)
        link_references(args.out, cases, records)

    index = args.out / "index.json"
    previous = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []
    merged = {f"{r['id']}__{r.get('condition', r.get('tag', ''))}__seed{r.get('seed')}": r for r in previous}
    merged.update({f"{r['id']}__{r.get('condition', '')}__seed{r.get('seed')}": r for r in records})
    index.write_text(json.dumps(list(merged.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ok = sum(1 for r in records if r["status"] in ("completed", "would-run"))
    print(f"\nrecords={len(records)} ok={ok} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
