#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tidy a HyperFlow eval output tree: rebuild the index, link by condition, summarise.

The runners write ``videos/<case>/<condition>.mp4`` and ``meta/<case>__seed<n>.json``.
A run that is interrupted never reaches its own index/symlink step, and several nodes
writing into one NFS directory each see only their own records -- so the authoritative
reconciliation has to happen once, from the files on disk, afterwards.

Produces, under ``--out``:

    index.json                     every case + condition + status, sorted
    README.md                      human-readable table of conditions
    conditions/<condition>.mp4     symlink, flat list named by condition
    conditions/<case>__pika-reference.mp4  symlink to the upstream showcase clip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SHOWCASE_DIR = Path("/nfs-models/wuhanjisuan894/h3_gate/assets/pika_showcase")


def _read_json(path: Path) -> dict:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(raw.decode(encoding))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise ValueError(f"cannot decode {path}")


def collect(out: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted((out / "meta").glob("*.json")):
        try:
            record = _read_json(path)
        except ValueError as exc:
            print(f"  !! {exc}", file=sys.stderr)
            continue
        records.append(record)

    # A meta file can be lost (an interrupted run, or a variant whose meta name collided
    # before the tag was part of it). The video itself is the ground truth, so rebuild a
    # minimal record for anything on disk that no meta claims.
    known = {str(r.get("video")) for r in records if r.get("video")}
    for path in sorted((out / "videos").glob("*/*.mp4")):
        if str(path) in known:
            continue
        parts = path.stem.split("__")
        records.append(
            {
                "id": parts[0],
                "task": parts[1] if len(parts) > 1 else None,
                "condition": path.name,
                "seed": int(parts[-1].removeprefix("seed")) if parts[-1].startswith("seed") else None,
                "status": "completed",
                "video": str(path),
                "recovered_from_filename": True,
            }
        )

    # A record whose mp4 went missing must not be reported as completed.
    for record in records:
        if record.get("status") != "completed":
            continue
        video = record.get("video")
        if not video or not Path(video).is_file():
            record["status"] = "missing-artifact"
            record.pop("video", None)
    records.sort(key=lambda r: (r.get("id", ""), r.get("seed", 0)))
    return records


def link_conditions(out: Path, records: list[dict]) -> int:
    links = out / "conditions"
    links.mkdir(parents=True, exist_ok=True)
    made = 0
    for old in links.iterdir():
        if old.is_symlink():
            old.unlink()
    for record in records:
        video = record.get("video")
        if not video:
            continue
        source = Path(video)
        target = links / source.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(source)
            made += 1
    for reference in sorted(SHOWCASE_DIR.glob("*.mp4")):
        target = links / f"showcase_{reference.stem}__pika-reference.mp4"
        if not target.exists() and not target.is_symlink():
            target.symlink_to(reference)
            made += 1
    return made


def write_readme(out: Path, records: list[dict]) -> None:
    completed = [r for r in records if r.get("status") == "completed"]
    other = [r for r in records if r.get("status") != "completed"]
    lines = [
        "# HyperFlow 8-step eval — conditions",
        "",
        "Same conditions as the Pika / gate runs: each case's own prompt, seed, canvas and",
        "duration. The only forced field is `num_inference_steps=8` (the partition pins its",
        "distilled grid; other counts are rejected with 400).",
        "",
        f"Completed: **{len(completed)}**, other: {len(other)}.",
        "",
        "| case | task | canvas | dur | seed | wall | file |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in completed:
        name = Path(record["video"]).name
        lines.append(
            f"| {record['id']} | {record.get('task')} | "
            f"{record.get('condition', '').split('__')[3] if '__' in record.get('condition', '') else ''} | "
            f"{record.get('condition', '').split('__')[4] if '__' in record.get('condition', '') else ''} | "
            f"{record.get('seed')} | {record.get('wall_s')}s | `conditions/{name}` |"
        )
    if other:
        lines += ["", "## Not generated", "", "| case | status | reason |", "| --- | --- | --- |"]
        for record in other:
            reason = str(record.get("error") or record.get("reason") or "")[:160].replace("|", "/")
            lines.append(f"| {record['id']} | {record.get('status')} | {reason} |")
    lines += [
        "",
        "## Notes",
        "",
        "* `conditions/` is flat and symlinked by condition, so a reviewer can glob one directory.",
        "* `showcase_*__pika-reference.mp4` are **upstream Pika showcase clips**, not ours —",
        "  they sit next to our generations of the same prompt for side-by-side review.",
        "* `videos/` holds the real files; `meta/` holds the request body that produced each.",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    records = collect(args.out)
    made = link_conditions(args.out, records)
    write_readme(args.out, records)
    (args.out / "index.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    done = sum(1 for r in records if r.get("status") == "completed")
    print(f"records={len(records)} completed={done} symlinks={made} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
