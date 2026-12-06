import json, sys, urllib.request
from collections import defaultdict
T=sys.argv[1]
def get(p):
    r=urllib.request.Request("http://127.0.0.1/v2/"+p,headers={"Authorization":f"Bearer {T}"})
    return json.load(urllib.request.urlopen(r))
models={m["name"]:m for m in get("models?page=1&perPage=300")["items"]}
insts=get("model-instances?page=1&perPage=500")["items"]
by=defaultdict(lambda: defaultdict(list))
for i in insts:
    by[i["model_name"]][i["worker_name"].replace("dev-gpustack-a100-00","gpu")].extend(i.get("gpu_indexes") or [])
print("%-22s %-5s %-6s %s" % ("模型","副本","per卡","每个副本的节点分布"))
bad=0
for name in sorted(by):
    m=models.get(name) or {}
    per=(m.get("gpu_selector") or {}).get("gpus_per_replica")
    if not per or per<2: continue
    detail=[]
    for node,idx in sorted(by[name].items()):
        detail.append(f"{node}×{len(idx)}")
    ok = all(len(idx)==per for idx in by[name].values())
    if not ok: bad+=1
    print("%-22s %-5s %-6s %s %s" % (name, m.get("replicas"), per, ", ".join(detail), "✅同机" if ok else "❌跨机"))
print("\n跨机副本数:", bad)
