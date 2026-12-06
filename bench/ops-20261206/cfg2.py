import json, sys, urllib.request
T=sys.argv[1]
r=urllib.request.Request("http://127.0.0.1/v2/models?page=1&perPage=300",headers={"Authorization":f"Bearer {T}"})
d=json.load(urllib.request.urlopen(r))
print("%-22s %-5s %-8s %-9s %-11s %s" % ("模型","副本","per副本","需要卡数","已绑卡数","状态"))
bad=0
for m in sorted(d["items"], key=lambda x:x["name"]):
    if not (m.get("replicas") or 0): continue
    gs=m.get("gpu_selector") or {}
    per=gs.get("gpus_per_replica"); ids=gs.get("gpu_ids") or []
    need=(m["replicas"] or 0)*(per or 0)
    flag="✅" if len(ids)==need else ("⚠️ 多绑 %d" % (len(ids)-need) if len(ids)>need else "❌ 少绑 %d" % (need-len(ids)))
    if len(ids)!=need: bad+=1
    print("%-22s %-5s %-8s %-9s %-11s %s" % (m["name"], m["replicas"], per, need, len(ids), flag))
print("\n需要清理的模型数:", bad, "/ 15")
