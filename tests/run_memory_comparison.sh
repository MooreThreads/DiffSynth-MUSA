#!/bin/bash
# Memory comparison test for accelerate FSDP/ZeRO configurations
# Tests memory usage across different distributed training strategies

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR"))"
CONFIGS_DIR="$SCRIPT_DIR/configs"
TEST_SCRIPT="$SCRIPT_DIR/test_memory_sharding.py"
RESULTS_DIR="$SCRIPT_DIR/memory_test_results"
GPU_DEVICES="4,5"
NUM_PROCESSES=2

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Activate venv
source "$PROJECT_ROOT/DiffSynth-Studio-musa-patch/.venv/bin/activate"

# Create results directory
mkdir -p "$RESULTS_DIR"

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}Accelerate Memory Sharding Comparison Test${NC}"
echo -e "${BLUE}============================================================${NC}"
echo "GPU Devices: $GPU_DEVICES"
echo "Number of Processes: $NUM_PROCESSES"
echo "Results Directory: $RESULTS_DIR"
echo ""

# Port counter
PORT_COUNTER=29600

# Configurations to test
declare -A CONFIGS=(
    ["DDP"]="accelerate_config_ddp.yaml"
    ["ZeRO-2"]="accelerate_config_zero2.yaml"
    ["ZeRO-3"]="accelerate_config_zero3.yaml"
    ["FSDP-1"]="accelerate_config_fsdp.yaml"
    ["FSDP-2"]="accelerate_config_fsdp2.yaml"
)

# Store results
declare -A RESULTS

for config_name in "${!CONFIGS[@]}"; do
    config_file="${CONFIGS[$config_name]}"
    full_config_path="$CONFIGS_DIR/$config_file"
    output_file="$RESULTS_DIR/${config_name// /_}_memory.txt"

    echo ""
    echo -e "${YELLOW}============================================================${NC}"
    echo -e "${YELLOW}Testing: $config_name${NC}"
    echo -e "${YELLOW}Config: $config_file${NC}"
    echo -e "${YELLOW}============================================================${NC}"

    export MUSA_VISIBLE_DEVICES=$GPU_DEVICES

    if python -m accelerate.commands.accelerate_cli launch \
        --config_file "$full_config_path" \
        --num_processes $NUM_PROCESSES \
        --multi_gpu \
        --main_process_port $PORT_COUNTER \
        "$TEST_SCRIPT" \
        --config_type "$config_name" \
        --num_steps 3 \
        2>&1 | tee "$output_file"; then
        echo -e "${GREEN}SUCCESS: $config_name test passed!${NC}"
        RESULTS["$config_name"]="PASSED"
    else
        echo -e "${RED}FAILED: $config_name test failed!${NC}"
        RESULTS["$config_name"]="FAILED"
    fi

    PORT_COUNTER=$((PORT_COUNTER + 1))
    echo ""
done

# Print summary
echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}TEST SUMMARY${NC}"
echo -e "${BLUE}============================================================${NC}"

for config_name in "${!CONFIGS[@]}"; do
    status="${RESULTS[$config_name]}"
    if [ "$status" == "PASSED" ]; then
        echo -e "  ${GREEN}✓${NC} $config_name: $status"
    else
        echo -e "  ${RED}✗${NC} $config_name: $status"
    fi
done

echo ""
echo "Detailed results saved in: $RESULTS_DIR"
echo ""
echo -e "${YELLOW}To compare memory usage, check the 'Peak during training' values in the output files.${NC}"
echo -e "${YELLOW}Lower peak memory with sharding (ZeRO-2, ZeRO-3, FSDP-1, FSDP-2) vs DDP indicates successful sharding.${NC}"
