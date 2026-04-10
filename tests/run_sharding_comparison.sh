#!/bin/bash
# Compare memory usage across different accelerate configurations
# This script runs tests and monitors GPU memory to verify sharding

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR"))"
RESULTS_DIR="$SCRIPT_DIR/memory_comparison_results"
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

# Clear previous results
rm -f "$RESULTS_DIR"/*.json
rm -f "$RESULTS_DIR"/*.txt

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}Accelerate Sharding Memory Comparison Test${NC}"
echo -e "${BLUE}============================================================${NC}"
echo "GPU Devices: $GPU_DEVICES"
echo "Num Processes: $NUM_PROCESSES"
echo "Results Dir: $RESULTS_DIR"
echo ""

# Model config for testing
MODEL_ARGS="--hidden_size 4096 --num_layers 8 --intermediate_size 16384 --batch_size 1 --num_steps 3"

# Port counter
PORT=30000

# Function to run test with memory monitoring
run_memory_test() {
    local config_name=$1
    local config_file=$2

    echo ""
    echo -e "${YELLOW}============================================================${NC}"
    echo -e "${YELLOW}Testing: $config_name${NC}"
    echo -e "${YELLOW}============================================================${NC}"

    export MUSA_VISIBLE_DEVICES=$GPU_DEVICES

    # Run the test
    python -m accelerate.commands.accelerate_cli launch \
        --config_file "$config_file" \
        --num_processes $NUM_PROCESSES \
        --multi_gpu \
        --main_process_port $PORT \
        "$SCRIPT_DIR/test_memory_monitor.py" \
        --config_type "$config_name" \
        --output_file "$RESULTS_DIR/${config_name}_rank.json" \
        $MODEL_ARGS \
        2>&1 | tee "$RESULTS_DIR/${config_name}_output.txt"

    PORT=$((PORT + 1))
    echo ""
}

# Run all configurations
echo -e "${BLUE}Running memory comparison tests...${NC}"
echo ""

run_memory_test "DDP" "$SCRIPT_DIR/configs/accelerate_config_ddp.yaml"
run_memory_test "ZeRO-2" "$SCRIPT_DIR/configs/accelerate_config_zero2.yaml"
run_memory_test "ZeRO-3" "$SCRIPT_DIR/configs/accelerate_config_zero3.yaml"
run_memory_test "FSDP-1" "$SCRIPT_DIR/configs/accelerate_config_fsdp.yaml"
run_memory_test "FSDP-2" "$SCRIPT_DIR/configs/accelerate_config_fsdp2.yaml"

# Generate comparison summary
echo ""
echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}MEMORY COMPARISON SUMMARY${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""

# Extract key metrics from each test
echo "| Config  | Peak Memory | Status |"
echo "|---------|-------------|--------|"

for config in DDP ZeRO-2 ZeRO-3 FSDP-1 FSDP-2; do
    output_file="$RESULTS_DIR/${config}_output.txt"
    if [ -f "$output_file" ]; then
        # Extract peak memory from output
        peak=$(grep "Peak during training:" "$output_file" | head -1 | grep -oP '\d+\.\d+' | head -1)
        status=$(grep "Status:" "$output_file" | tail -1 | sed 's/.*Status: //')
        if [ -n "$peak" ]; then
            printf "| %-7s | %10s GB | %s |\n" "$config" "$peak" "$status"
        else
            printf "| %-7s | %10s | N/A |\n" "$config" "N/A"
        fi
    fi
done

echo ""
echo -e "${YELLOW}Detailed results saved to: $RESULTS_DIR${NC}"
echo ""

# Print interpretation guide
echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}INTERPRETATION GUIDE${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""
echo "Expected memory behavior:"
echo "  DDP:     Full model + full optimizer states on each GPU"
echo "  ZeRO-2:  Full model + SHARDED optimizer states across GPUs"
echo "  ZeRO-3:  SHARDED model + SHARDED optimizer states"
echo "  FSDP-1:  Similar to ZeRO-3"
echo "  FSDP-2:  Similar to ZeRO-3 with improved performance"
echo ""
echo "If sharding is working correctly:"
echo "  - ZeRO-2/FSDP should use LESS memory than DDP (optimizer sharding)"
echo "  - ZeRO-3 should use EVEN LESS (full sharding)"
echo ""
echo "Note: Peak memory during training may still be similar due to"
echo "      parameter gathering during forward/backward passes."
echo "      Look at 'After prepare' memory for static memory comparison."
