"""算当前还能放多少副本。

用法: python3 capacity.py <gpustack_api_key>

为什么需要这个脚本：GPUStack 对 GPU 按整卡记账（可信），对 RAM 一律记 2 GiB
（**不可信**，实际差 1~90 倍）。所以：
  - GPU 容量可以直接算，不用等 pending；
  - RAM 容量算不准，而且超了不会 pending，会直接把容器 OOM 崩掉。
本脚本同时给出两者，并对 RAM 给出按实际用量估的安全值。
"""

import json
import sys
import urllib.request

API = "http://127.0.0.1/v2"

# 实测的每副本 RAM 用量（GiB）。没有实测数据的按 8 GiB 保守估。
RAM_PER_REPLICA_GIB = {
    "minimax-h3-ref2va": 187,
    "minimax-h3-fl2va": 120,
    "minimax-h3-image": 60,
    "design-layer-2": 65,
    "design2": 55,
    "qwen-image-pro": 55,
    "relayvsr": 40,
    "tts3": 29,
    "tts2": 8,
}
DEFAULT_RAM_GIB = 8
# 单节点 RAM 留 15% 余量给系统和页缓存
RAM_SAFE_RATIO = 0.85


def get(key, path):
    req = urllib.request.Request(f"{API}/{path}", headers={"Authorization": f"Bearer {key}"})
    return json.load(urllib.request.urlopen(req))


def main():
    key = sys.argv[1]
    workers = get(key, "workers?page=1&perPage=100")["items"]
    models = [m for m in get(key, "models?page=1&perPage=300")["items"] if (m.get("replicas") or 0) > 0]

    used_gpus = 0
    for m in models:
        per = (m.get("gpu_selector") or {}).get("gpus_per_replica") or 1
        used_gpus += m["replicas"] * per

    nodes = []
    for w in workers:
        st = w.get("status") or {}
        devs = st.get("gpu_devices") or []
        free = sum(1 for g in devs if (g.get("memory") or {}).get("allocated", 0) == 0)
        mem = st.get("memory") or {}
        nodes.append(
            {
                "name": w["name"].replace("dev-gpustack-a100-00", "gpu"),
                "state": w.get("state"),
                "maint": bool((w.get("maintenance") or {}).get("enabled")),
                "total": len(devs),
                "free": free,
                "ram_total": (mem.get("total") or 0) / 2**30,
                "ram_used": (mem.get("used") or 0) / 2**30,
                "ram_alloc": (mem.get("allocated") or 0) / 2**30,
            }
        )

    sched = [n for n in nodes if n["state"] == "ready" and not n["maint"]]
    total_gpu = sum(n["total"] for n in sched)
    free_gpu = sum(n["free"] for n in sched)
    whole = sum(1 for n in sched if n["free"] >= 4)

    print("=" * 58)
    print("整体")
    print("=" * 58)
    print(f"  可调度节点      {len(sched)} 台 / 共 {len(nodes)} 台")
    print(f"  GPU            {total_gpu - free_gpu} 在用 / {free_gpu} 空闲 / {total_gpu} 共")
    print()

    print("=" * 58)
    print("① GPU 容量（精确，直接可信）")
    print("=" * 58)
    print(f"  4 卡副本     还能放 {whole} 个        （{whole} 台是 4 卡全空）")
    two = sum(n["free"] // 2 for n in sched)
    print(f"  2 卡副本     还能放 {two} 个")
    print(f"  1 卡副本     还能放 {free_gpu} 个     （每张空闲卡都能放 1 个）")
    print()
    print("  注：4 卡和 1/2 卡不能同时按上限开——放一个 4 卡副本会吃掉一整台。")
    print()

    print("=" * 58)
    print("② 宿主机 RAM（GPUStack 记账不准，下面是按实测估的安全值）")
    print("=" * 58)
    print(f"  {'节点':8s} {'已用RAM':>9s} {'总RAM':>8s} {'GPUStack记账':>12s} {'满载副本数':>10s}")
    warn = []
    for n in sorted(sched, key=lambda x: -(x["free"])):
        if n["free"] == 0:
            continue
        budget = n["ram_total"] * RAM_SAFE_RATIO - n["ram_used"]
        # 按最重的 1 卡模型（tts3 29G）和默认 8G 两档估
        by_light = max(0, int(budget // DEFAULT_RAM_GIB))
        by_heavy = max(0, int(budget // 29))
        print(
            f"  {n['name']:8s} {n['ram_used']:8.0f}G {n['ram_total']:7.0f}G "
            f"{n['ram_alloc']:11.0f}G  轻{by_light}/重{by_heavy}"
        )
        if n["ram_total"] - n["ram_used"] < 60:
            warn.append(n["name"])
    print()
    if warn:
        print(f"  ⚠️ RAM 余量偏紧（<60G）：{', '.join(warn)}")
        print("     往这些节点上放新副本前先确认模型实际内存，否则会 OOM 崩掉而不是 pending。")
    print("  「轻」=按 8G/副本估（小音频/审核类）；「重」=按 29G/副本估（tts3 级）。")


if __name__ == "__main__":
    main()
