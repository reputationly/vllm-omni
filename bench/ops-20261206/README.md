# 改 auto 调度用的运维脚本

| 脚本 | 用途 |
| --- | --- |
| `scan.sh <节点>` | 扫单个节点上的非 GPUStack 容器；输出 `<节点>|CLEAN` 或 `<节点>|容器列表` |
| `cfg2.py <key>` | 列出在跑模型的副本/每副本卡数/需要卡数/已绑卡数，标出多绑 |
| `toauto.py <key> --dry-run\|--apply [模型...]` | 把手动绑卡改成 auto；保留 `gpus_per_replica`，`gpu_ids` 清空 |
| `colo.py <key>` | 检查多卡副本是否同机（必须 `跨机副本数: 0`） |

## 执行前

```bash
seq 1 55 | xargs -P 12 -I{} ./scan.sh gpu{} | grep -v "|CLEAN"
```

**必须为空。**

## 全集群查占用

```bash
seq 1 55 | xargs -P 12 -I{} ./scan.sh gpu{} | sort
```
