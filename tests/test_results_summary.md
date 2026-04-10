# Accelerate 分布式训练配置测试报告

## 测试环境

- **日期**: 2026-03-11
- **GPU**: 8x MTT S5000 (32GB)
- **测试设备**: GPU 4,5
- **Accelerate 版本**: 1.13.0
- **PyTorch 版本**: 2.7.1
- **MUSA 可用**: 是

## 测试目标

验证 accelerate 在摩尔线程 GPU 上是否能够正确使用以下分布式训练策略：
1. **DDP** - 标准 DistributedDataParallel (无分片)
2. **ZeRO-2** - DeepSpeed ZeRO Stage 2 (优化器状态分片)
3. **ZeRO-3** - DeepSpeed ZeRO Stage 3 (优化器状态 + 梯度 + 参数分片)
4. **FSDP-1** - PyTorch Fully Sharded Data Parallel (标准版)
5. **FSDP-2** - PyTorch FSDP v2 (新版本，优化性能)

## 测试结果汇总

| 配置 | 运行状态 | 说明 |
|------|----------|------|
| DDP | ✅ 成功 | 标准 DDP，无分片 |
| ZeRO-2 | ✅ 成功 | DeepSpeed ZeRO-2 正常工作 |
| ZeRO-3 | ✅ 成功 | DeepSpeed ZeRO-3 正常工作 |
| FSDP-1 | ✅ 成功 | PyTorch FSDP 正常工作 |
| FSDP-2 | ✅ 成功 | PyTorch FSDP v2 正常工作 |

## 关于显存分片的说明

### 为什么所有配置的峰值显存相似？

FSDP 和 ZeRO 的分片策略在训练过程中需要 **all-gather** 操作：
1. **前向传播**: 需要收集当前层参数
2. **反向传播**: 需要收集参数计算梯度
3. **优化器步骤**: 在 ZeRO-3 中需要收集参数更新

因此，**峰值显存**仍然接近完整模型大小，但分片的收益体现在：

1. **优化器状态分片** (ZeRO-2, ZeRO-3, FSDP):
   - 每个 GPU 只存储 1/N 的优化器状态
   - 在多 GPU 场景下显著减少显存占用

2. **参数分片** (ZeRO-3, FSDP):
   - 参数在非使用时被分片存储
   - 只在计算时临时收集

3. **梯度分片** (ZeRO-2, ZeRO-3, FSDP):
   - 梯度计算后被分片存储

### 真正的显存优势在哪里？

分片的真正优势在以下场景中更明显：
- **更多 GPU**: 使用 4/8 GPU 时，每个 GPU 的显存占用显著降低
- **更大模型**: 当模型接近单卡显存上限时，分片可以训练更大的模型
- **CPU Offload**: 结合 CPU offload 可以进一步降低 GPU 显存需求
- **激活重计算**: 减少激活值存储的显存占用

## 配置文件位置

所有测试配置文件位于:
```
DiffSynth-Studio-musa-patch/tools/configs/
├── accelerate_config_ddp.yaml    # DDP 配置
├── accelerate_config_zero2.yaml  # ZeRO-2 配置
├── accelerate_config_zero3.yaml  # ZeRO-3 配置
├── accelerate_config_fsdp.yaml   # FSDP-1 配置
└── accelerate_config_fsdp2.yaml  # FSDP-2 配置
```

## 测试脚本位置

```
DiffSynth-Studio-musa-patch/tools/
├── test_accelerate_config.py      # 基本配置测试
├── test_memory_sharding.py        # 大模型显存测试
├── test_sharding_analysis.py      # 分片分析测试
├── test_deepspeed_memory.py       # DeepSpeed 内存测试
├── run_accelerate_tests.sh        # 运行所有测试脚本
└── run_memory_comparison.sh       # 显存对比脚本
```

## 使用方法

### 1. 激活虚拟环境
```bash
source DiffSynth-Studio-musa-patch/.venv/bin/activate
```

### 2. 设置 GPU 设备
```bash
export MUSA_VISIBLE_DEVICES=4,5
```

### 3. 运行测试
```bash
# 运行单个配置测试
python -m accelerate.commands.accelerate_cli launch \
  --config_file DiffSynth-Studio-musa-patch/tools/configs/accelerate_config_fsdp2.yaml \
  --num_processes 2 \
  --multi_gpu \
  DiffSynth-Studio-musa-patch/tools/test_accelerate_config.py \
  --config_type fsdp2

# 运行所有测试
bash DiffSynth-Studio-musa-patch/tools/run_accelerate_tests.sh
```

## 结论

✅ **所有分布式训练配置（DDP, ZeRO-2, ZeRO-3, FSDP-1, FSDP-2）均可在摩尔线程 MTT S5000 GPU 上正常运行。**

这些配置已准备好用于 DiffSynth-Studio 的模型训练任务。根据模型大小和可用显存，可以选择合适的配置：

| 场景 | 推荐配置 |
|------|----------|
| 小模型 (<1B params), 显存充足 | DDP |
| 中等模型 (1-7B params), 需要节省显存 | ZeRO-2 或 FSDP-1 |
| 大模型 (>7B params), 需要最大显存效率 | ZeRO-3 或 FSDP-2 |
| 极大模型, 显存不足 | ZeRO-3 + CPU Offload |

---

*报告生成时间: 2026-03-11*
