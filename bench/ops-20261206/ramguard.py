"""宿主内存守卫：事前预检 + 事后归因。

背景：GPUStack 对模型 RAM 的记账 = max(VRAM估算×0.1, 2GiB)，而我们的
vLLM-Omni 模型 VRAM 估算恒为 0，所以永远只记 2 GiB。真实用量最高到 186 GiB。
后果是内存超了**不会 pending**，调度照常放行，容器起来加载权重时被内核 OOM 杀掉
—— 界面上表现为一直 starting 或反复重启，看不出真实原因。

用法（在管理节点上）：
  python3 ramguard.py scan                # 体检：全网找 OOM 并归因到模型
  python3 ramguard.py check <模型> <副本数>  # 预检：这次扩/缩容会不会打爆内存
"""

import json
import subprocess
import sys
import urllib.request

API = "http://127.0.0.1/v2"

# 每副本 RAM（GiB），**按热态取**，与模型 env 里的 GPUSTACK_MODEL_RAM_CLAIM 对齐。
#
# 为什么必须用热态：同一个模型，没服务过请求的副本和扛过请求的副本差 45% 以上。
# 实测 h3-ref2va：冷副本进程 RSS 119~121 GiB，服务过的是 174 GiB（+54 GiB，且不回落）。
# 调度器看的是"此刻还剩多少内存"，如果按冷态估，节点看着够用，第一次请求一来就 OOM
# —— 这正是"起来了一直 starting"的那种失败。
#
# 注意 docker stats 的数字比进程真实 RSS 高（差额是页缓存，可回收），
# 所以这里取进程 RSS，不用 docker stats。
RAM_GIB = {
    "minimax-h3-ref2va": 181,   # 热态进程 RSS 174
    "minimax-h3-fl2va": 189,    # 热态进程 RSS 172
    "minimax-h3-image": 13,
    "design-layer-2": 16,
    "design2": 70,
    "qwen-image-pro": 14,
    "relayvsr": 31,
    "tts3": 29,
    "tts2": 12,
}
DEFAULT_GIB = 8
SAFE = 0.85  # 单节点最多用到 85%，留系统和页缓存


def get(key, path):
    req = urllib.request.Request(f"{API}/{path}", headers={"Authorization": f"Bearer {key}"})
    return json.load(urllib.request.urlopen(req))


def ssh(host, cmd, timeout=20):
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", host, cmd],
            capture_output=True, text=True, timeout=timeout,
        )
        return r.stdout
    except Exception:
        return ""


def oom_lines(ip):
    """返回 [(多久以前, 被杀进程名, anon_rss_gib)]。

    dmesg 里的时间戳是「开机后秒数」，单独看不出来是新是旧；
    用 uptime 反推成「距今多久」，才知道这条是刚才发生的还是上周重启前的遗留。
    """
    up = ssh(ip, "cat /proc/uptime | awk '{print int($1)}'").strip()
    raw = ssh(ip, 'dmesg 2>/dev/null | grep -iE "Out of memory: Killed process"')
    out = []
    try:
        uptime = int(up)
    except ValueError:
        uptime = 0
    for line in raw.strip().split("\n"):
        if not line.strip():
            continue
        age = ""
        if line.startswith("[") and "]" in line:
            try:
                ts = float(line[1 : line.index("]")])
                sec = max(0, uptime - int(ts))
                if sec < 3600:
                    age = f"{sec // 60}分钟前"
                elif sec < 86400:
                    age = f"{sec // 3600}小时前"
                else:
                    age = f"{sec // 86400}天前"
            except ValueError:
                pass
        proc = "?"
        if "Killed process" in line:
            tail = line.split("Killed process")[-1].strip()
            parts = tail.split()
            if len(parts) >= 2:
                proc = f"{parts[0]} ({parts[1].strip(chr(40)+chr(41))})"
        rss = ""
        if "anon-rss:" in line:
            try:
                kb = int(line.split("anon-rss:")[1].split("kB")[0])
                rss = f" 常驻 {kb / 2**20:.0f}G"
            except ValueError:
                pass
        out.append((age, proc, rss))
    return out


def nodes_with_instances(key):
    """节点 -> [(模型名, 实例状态)]"""
    from collections import defaultdict

    out = defaultdict(list)
    for i in get(key, "model-instances?page=1&perPage=600")["items"]:
        wn = i.get("worker_name") or ""
        if not wn:
            continue
        out[wn.replace("dev-gpustack-a100-00", "gpu")].append((i["model_name"], i["state"]))
    return out


def cmd_scan(key):
    insts = nodes_with_instances(key)
    ip_by_short = {}
    for w in get(key, "workers?page=1&perPage=100")["items"]:
        short = w["name"].replace("dev-gpustack-a100-00", "gpu")
        if w.get("ip"):
            ip_by_short[short] = w["ip"]
    print(f"扫描 {len(ip_by_short)} 个节点的 OOM 记录…\n")
    hits = 0
    for host in sorted(ip_by_short):
        recs = oom_lines(ip_by_short[host])
        if not recs:
            continue
        hits += 1
        who = insts.get(host, [])
        who_s = ", ".join(f"{m}({s})" for m, s in who) or "（无实例）"
        print(f"== {host}  当前: {who_s}")
        for age, proc, rss in recs[-3:]:
            print(f"   ⚠️ {age or '时间未知':10s} 被杀: {proc}{rss}")
        print()
    if not hits:
        print("✅ 未发现 OOM 记录")
    else:
        print(f"共 {hits} 个节点有 OOM 记录。")
        print("判读：被杀的是 vLLM-Omni::Diff / VLLM::Worker / mooncake_client →")
        print("      该节点模型加载时把宿主内存吃满，不是 GPU 不足。")


def cmd_check(key, model_name, replicas):
    reps = int(replicas)
    workers = get(key, "workers?page=1&perPage=100")["items"]
    models = {m["name"]: m for m in get(key, "models?page=1&perPage=300")["items"]}
    m = models.get(model_name)
    if not m:
        print(f"没有模型 {model_name}")
        return 2
    per = (m.get("gpu_selector") or {}).get("gpus_per_replica") or 1
    need_gpu = reps * per
    need_ram = RAM_GIB.get(model_name, DEFAULT_GIB)

    cand = []
    for w in workers:
        if w.get("state") != "ready" or (w.get("maintenance") or {}).get("enabled"):
            continue
        st = w.get("status") or {}
        devs = st.get("gpu_devices") or []
        free = sum(1 for g in devs if (g.get("memory") or {}).get("allocated", 0) == 0)
        if free < per:
            continue
        mem = st.get("memory") or {}
        total = (mem.get("total") or 0) / 2**30
        used = (mem.get("used") or 0) / 2**30
        head = total * SAFE - used
        cand.append((w["name"].replace("dev-gpustack-a100-00", "gpu"), free, total, used, head))

    print(f"模型 {model_name}: 每副本 {per} 卡, 目标 {reps} 副本 = {need_gpu} 卡")
    print(f"每副本实测 RAM 约 {need_ram} GiB\n")
    ok = [c for c in cand if c[4] >= need_ram]
    bad = [c for c in cand if c[4] < need_ram]
    print(f"能容纳的节点: {len(ok)} 台 / 候选 {len(cand)} 台")
    for name, free, total, used, head in sorted(ok, key=lambda x: -x[4])[:reps]:
        print(f"   ✅ {name:8s} 空闲GPU={free} 内存余量={head:5.0f}G (需 {need_ram}G)")
    if bad:
        print("\n内存不足、若被调度过去会 OOM 的节点:")
        for name, free, total, used, head in sorted(bad, key=lambda x: -x[4])[:5]:
            print(f"   ❌ {name:8s} 空闲GPU={free} 内存余量={head:5.0f}G (需 {need_ram}G)")
    print()
    if len(ok) >= reps:
        print(f"✅ 预检通过：有 {len(ok)} 台节点能容纳这次扩容。")
        return 0
    print(f"❌ 预检不通过：只能找到 {len(ok)} 台，目标 {reps} 台。")
    print("   再多开就会落到内存不足的节点上 → 起来后 OOM 被杀，而且不会 pending。")
    return 1


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    key, action = sys.argv[1], sys.argv[2]
    if action == "scan":
        cmd_scan(key)
        return 0
    if action == "check" and len(sys.argv) >= 5:
        return cmd_check(key, sys.argv[3], sys.argv[4])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
