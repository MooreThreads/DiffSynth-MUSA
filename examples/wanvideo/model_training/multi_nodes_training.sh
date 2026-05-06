#!/bin/bash
# multi_nodes_training.sh — 多机分布式训练启动脚本
# 在主节点容器内执行: bash multi_nodes_training.sh
# Ctrl+C 会自动停止所有节点（本地 + 远程）的训练进程

set -e

# ============================================================
# 配置区（按需修改）
# ============================================================
SCRIPT_PATH="<WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/examples/wanvideo/model_training/full/Wan2.1-T2V-1.3B_disney.sh"
MASTER_PORT=58888
WORKDIR="<WORKSPACE>/DiffSynth-Studio"

# 节点列表: IP:SSH用户:SSH端口:容器名
# 第一行为主节点 (RANK=0)，直接在本地执行
# 其余行为远程节点，通过 SSH + docker exec 启动
NODES=(
  "<PRIMARY_NODE_IP>:::"
  "<REMOTE_NODE_IP>:<SSH_USER>:22:diffstudio-studio"
)

# ============================================================
# 以下无需修改
# ============================================================
NNODES=${#NODES[@]}
PIDS=()
REMOTE_INFOS=()

cleanup() {
  echo ""
  echo "🛑 收到中断信号，正在停止所有节点..."
  kill $(jobs -p) 2>/dev/null || true

  for info in "${REMOTE_INFOS[@]}"; do
    IFS=':' read -r ip user port container <<< "$info"
    echo "  清理远程节点 ${ip}..."
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 -p "${port}" "${user}@${ip}" \
      "docker exec ${container} bash -c 'pkill -f train.py'" 2>/dev/null || true
  done
  wait 2>/dev/null
  echo "✅ 所有节点已停止"
  exit 0
}
trap cleanup SIGINT SIGTERM

for i in "${!NODES[@]}"; do
  IFS=':' read -r ip user port container <<< "${NODES[$i]}"
  RANK=$i

  if [ $RANK -eq 0 ]; then
    # 主节点：本地直接执行
    echo "🚀 启动 Rank ${RANK} (本节点) ${ip}..."
    NNODES=${NNODES} NODE_RANK=${RANK} MASTER_ADDR=${ip} MASTER_PORT=${MASTER_PORT} \
      bash "${SCRIPT_PATH}" &
    PIDS+=($!)
  else
    # 远程节点：SSH -> docker exec
    echo "🚀 启动 Rank ${RANK} (远程) ${ip}..."
    ssh -o StrictHostKeyChecking=no -p "${port}" "${user}@${ip}" \
      "docker exec -w ${WORKDIR} ${container} bash -c 'NNODES=${NNODES} NODE_RANK=${RANK} MASTER_ADDR=${NODES[0]%%:*} MASTER_PORT=${MASTER_PORT} bash ${SCRIPT_PATH}'" &
    PIDS+=($!)
    REMOTE_INFOS+=("${ip}:${user}:${port}:${container}")
  fi
done

echo "⏳ 训练进行中... (Ctrl+C 停止所有节点)"
wait "${PIDS[@]}" 2>/dev/null
echo "✅ 所有节点训练完成"
