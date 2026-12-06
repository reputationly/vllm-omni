"""把在跑的模型从手动绑卡改为 auto 调度。用法：
   python3 /tmp/toauto.py <key> <--dry-run|--apply> [模型名...]
"""
import json, sys, urllib.request, urllib.error
T=sys.argv[1]; MODE=sys.argv[2]; ONLY=set(sys.argv[3:])
B="http://127.0.0.1/v2"
def call(m,p,body=None):
    data=json.dumps(body).encode() if body is not None else None
    r=urllib.request.Request(B+p,data=data,method=m,headers={"Authorization":f"Bearer {T}","Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(r) as x: return x.status,x.read().decode()
    except urllib.error.HTTPError as e: return e.code,e.read().decode()[:200]
_,body=call("GET","/models?page=1&perPage=300")
items=[m for m in json.loads(body)["items"] if (m.get("replicas") or 0)>0]
if ONLY:
    items=[m for m in items if m["name"] in ONLY]
for m in sorted(items,key=lambda x:x["name"]):
    gs=m.get("gpu_selector") or {}
    per=gs.get("gpus_per_replica"); ids=gs.get("gpu_ids") or []
    if not per:
        print(f"  ❌ {m['name']}: 缺 gpus_per_replica，跳过（不能盲改）"); continue
    new_gs={"gpu_ids":[], "gpus_per_replica": per}
    print(f"  {m['name']:22s} spread→auto  per={per}  ids {len(ids)}→0  replicas={m.get('replicas')}")
    if MODE=="--apply":
        m["placement_strategy"]="auto"; m["gpu_selector"]=new_gs
        st,resp=call("PUT",f"/models/{m['id']}",m)
        print(f"      PUT {st}" + ("" if st==200 else " | "+resp))
