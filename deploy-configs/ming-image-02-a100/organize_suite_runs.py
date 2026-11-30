# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import shutil
from pathlib import Path

S = Path("/nfs-models/wuhanjisuan894/ming02/suite")
RUNS = [
    (
        "01_ming-image_sp2-8step-tc0.4",
        "ming02",
        "Ming-Image-0.2-Design · 4卡 stage0 TP2 + stage1 Ulysses SP2 · 8步 · "
        "TeaCache rel_l1_thresh=0.4 · VAE tiling · 2048² · seed42",
    ),
    (
        "02_minimax-h3-image_maas",
        "h3img",
        "MiniMax-H3-Image · MaaS 托管 (maas.ovaijisuan.com) · size=2048x2048 · 同 32 条 prompt",
    ),
    (
        "03_ming-image_recommended_rerun",
        "reco",
        "Ming-Image-0.2-Design · 旧推荐档复跑（8步+TC+tile，与 01 逐字节相同；后发现有重影/多指）",
    ),
    (
        "04_ming-image_8step_noTC_notile",
        "notc",
        "Ming-Image-0.2-Design · 8步 · 无 TeaCache · 无 VAE tiling · 2048² · seed42",
    ),
    (
        "05_ming-image_12step_noTC_notile",
        "steps12",
        "Ming-Image-0.2-Design · **12 步（官方步数）** · 同一并行/无TC/无tiling 配置 · 2048² · seed42",
    ),
]
cases = json.load(open("/nfs-models/wuhanjisuan894/ming02/h3i_prompts.json"))
root = S / "runs"
if root.exists():
    shutil.rmtree(root)
root.mkdir(parents=True)

lines = [
    "# 32 例用例集 · 按运行次序存档",
    "",
    "每个目录里是用例名命名的 **软链**（指回 `../<prefix>_<case>.png` 原图，不占空间）。",
    "prompt 原文与人工检查项见 `../../h3i_prompts.json`（来自仓库 `bench/h3i-lora-kook/cases.py`）。",
    "",
]

for run_name, prefix, desc in RUNS:
    d = root / run_name
    d.mkdir()
    n = 0
    for case in sorted(cases):
        src = S / f"{prefix}_{case}.png"
        if not src.exists():
            continue
        os.symlink(os.path.relpath(src, d), d / f"{case}.png")
        n += 1
    tj = S / f"{prefix}_timings.json"
    if tj.exists():
        os.symlink(os.path.relpath(tj, d), d / "_timings.json")
    lines += [f"## {run_name}", "", f"- 张数：**{n}**", f"- 条件：{desc}", ""]
    print(f"{run_name:36s} {n:3d} 张")

# 分类索引（每类一行，列出该类的用例）
lines += ["## 用例分类", ""]
cats = {}
for c, v in cases.items():
    cats.setdefault(v["category"], []).append(c)
for cat, names in sorted(cats.items()):
    lines.append(f"- **{cat}**（{len(names)}）：" + "、".join(f"`{x}`" for x in sorted(names)))
lines += [
    "",
    "## 说明",
    "",
    "- 每个 run 目录里的 `_timings.json` 是逐例耗时（秒）。",
    "- `01` 与 `03` 是同一配置（含 TC）的两次运行，**32/32 张图 md5 完全相同**（确定性验证）。",
    "- ⚠️ `01`/`03` 那套含 TeaCache，已确诊有重影与多指问题（报告 §25）；**对外请用 `04`**。",
    "- `02` 是 H3-Image 对照组（不同模型，仅 prompt 相同）。",
    "- 分类拼图（每类一张横向对比）在 `../reco_sheet_<category>.png`。",
    "- 全量原图仍在 `../` 下，按前缀 `ming02_` / `h3img_` / `reco_` 命名，软链不会改动它们。",
]
(root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

total = sum(1 for _ in root.rglob("*.png"))
print(f"\n共 {total} 条软链，索引写到 {root / 'README.md'}")
