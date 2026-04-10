# Accelerate FSDP/ZeRO 在 MUSA 上的问题报告

## 问题描述

### 发现的问题

当使用 accelerate 在 MUSA 设备上运行 FSDP 或 ZeRO 配置时，**分片功能没有被真正启用**。

### 根本原因

1. **Accelerate 配置解析逻辑问题**:
   - 在 `accelerate/commands/launch.py` 中，FSDP 的启用依赖于：
     ```python
     args.use_fsdp = defaults.distributed_type == DistributedType.FSDP
     ```
   - 但当检测到 MUSA 设备时，accelerate 将 `distributed_type` 转换为 `MULTI_MUSA`
   - 导致 `args.use_fsdp = False`，FSDP 插件没有被加载

2. **同样的问题影响 DeepSpeed (ZeRO)**:
   - `distributed_type` 从 `DEEPSPEED` 变成了 `MULTI_MUSA`
   - DeepSpeed 插件也没有被加载

### 证据

测试输出显示：
```
[Rank 0] Distributed type: MULTI_MUSA  (应该是 FSDP 或 DEEPSPEED)
[Rank 0] No FSDP plugin found          (应该有 FSDP 插件)
[Rank 0] No DeepSpeed plugin found     (应该有 DeepSpeed 插件)
```

所有配置（DDP、FSDP、ZeRO）的显存使用完全相同，证明了分片没有生效。

## 解决方案

### 方案 1: 直接使用 PyTorch FSDP (推荐)

绕过 accelerate，直接使用 PyTorch 原生 FSDP API：

```python
import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
import torch.distributed as dist

# 初始化分布式
dist.init_process_group(backend="mccl")  # MUSA 使用 mccl 后端

# 创建模型
model = MyModel()

# 用 FSDP 包装
model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # 完全分片
    device_id=torch.cuda.current_device(),
)

# 正常训练
optimizer = torch.optim.AdamW(model.parameters())
```

### 方案 2: 直接使用 DeepSpeed CLI

绕过 accelerate，直接使用 DeepSpeed：

```bash
deepspeed --num_gpus=4 train.py \
  --deepspeed_config ds_config.json
```

### 方案 3: 修改 Accelerate 源码 (需要 patch)

修改 accelerate 的配置解析逻辑，使其正确处理 MUSA 设备上的 FSDP/DeepSpeed。

需要修改的文件：
1. `accelerate/commands/launch.py` - 添加 MUSA 的 FSDP/DeepSpeed 支持
2. `accelerate/state.py` - 正确设置 distributed_type

## 测试结论

| 配置 | 状态 | 说明 |
|------|------|------|
| DDP (MULTI_MUSA) | ✅ 正常 | 标准 DDP 工作 |
| FSDP (通过 accelerate) | ❌ 未生效 | distributed_type 被转换为 MULTI_MUSA |
| ZeRO (通过 accelerate) | ❌ 未生效 | distributed_type 被转换为 MULTI_MUSA |
| PyTorch 原生 FSDP | ⚠️ 待测试 | 需要直接使用 torch.distributed.fsdp |
| DeepSpeed CLI | ⚠️ 待测试 | 需要绕过 accelerate |

## 建议的下一步

1. **短期方案**: 使用 PyTorch 原生 FSDP API 或 DeepSpeed CLI
2. **长期方案**: 向 HuggingFace accelerate 提交 issue/PR，添加 MUSA 的 FSDP/DeepSpeed 支持

---

*报告日期: 2026-03-11*
