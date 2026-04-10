#!/bin/bash
# Test script for accelerate FSDP/ZeRO configurations on Moore Threads GPU

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR"))"
CONFIGS_DIR="$SCRIPT_DIR/configs"
TEST_SCRIPT="$SCRIPT_DIR/test_accelerate_config.py"
RESULTS_FILE="$SCRIPT_DIR/test_results.txt"
NUM_PROCESSES=2

# Use GPU 4,5,6,7 as requested (these are less occupied)
GPU_DEVICES="4,5"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Activate virtual environment
echo "Activating virtual environment..."
source "$PROJECT_ROOT/DiffSynth-Studio-musa-patch/.venv/bin/activate"

# Clear results file
echo "Accelerate Configuration Test Results" > "$RESULTS_FILE"
echo "Date: $(date)" >> "$RESULTS_FILE"
echo "GPU Devices: $GPU_DEVICES" >> "$RESULTS_FILE"
echo "==========================================" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"

# Port counter for avoiding port conflicts
PORT_COUNTER=29500

# Function to run a test
run_test() {
    local config_name=$1
    local config_file=$2

    echo ""
    echo -e "${YELLOW}========================================${NC}"
    echo -e "${YELLOW}Testing: $config_name${NC}"
    echo -e "${YELLOW}========================================${NC}"

    echo "" >> "$RESULTS_FILE"
    echo "--- Testing: $config_name ---" >> "$RESULTS_FILE"

    # Run the test
    export MUSA_VISIBLE_DEVICES=$GPU_DEVICES
    if python -m accelerate.commands.accelerate_cli launch \
        --config_file "$config_file" \
        --num_processes $NUM_PROCESSES \
        --multi_gpu \
        --main_process_port $PORT_COUNTER \
        "$TEST_SCRIPT" \
        --config_type "$config_name" \
        --num_steps 5 \
        2>&1 | tee -a "$RESULTS_FILE"; then
        echo -e "${GREEN}SUCCESS: $config_name test passed!${NC}"
        echo "Result: PASSED" >> "$RESULTS_FILE"
        PORT_COUNTER=$((PORT_COUNTER + 1))
        return 0
    else
        echo -e "${RED}FAILED: $config_name test failed!${NC}"
        echo "Result: FAILED" >> "$RESULTS_FILE"
        PORT_COUNTER=$((PORT_COUNTER + 1))
        return 1
    fi
}

# Summary tracking
TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

# Test configurations
configs=(
    "zero2:$CONFIGS_DIR/accelerate_config_zero2.yaml"
    "zero3:$CONFIGS_DIR/accelerate_config_zero3.yaml"
    "fsdp1:$CONFIGS_DIR/accelerate_config_fsdp.yaml"
    "fsdp2:$CONFIGS_DIR/accelerate_config_fsdp2.yaml"
)

for config_entry in "${configs[@]}"; do
    IFS=':' read -r config_name config_file <<< "$config_entry"
    TOTAL_TESTS=$((TOTAL_TESTS + 1))

    if run_test "$config_name" "$config_file"; then
        PASSED_TESTS=$((PASSED_TESTS + 1))
    else
        FAILED_TESTS=$((FAILED_TESTS + 1))
    fi
done

# Print summary
echo ""
echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}TEST SUMMARY${NC}"
echo -e "${YELLOW}========================================${NC}"
echo "Total tests: $TOTAL_TESTS"
echo -e "Passed: ${GREEN}$PASSED_TESTS${NC}"
echo -e "Failed: ${RED}$FAILED_TESTS${NC}"
echo ""

# Write summary to results file
echo "" >> "$RESULTS_FILE"
echo "==========================================" >> "$RESULTS_FILE"
echo "SUMMARY" >> "$RESULTS_FILE"
echo "==========================================" >> "$RESULTS_FILE"
echo "Total tests: $TOTAL_TESTS" >> "$RESULTS_FILE"
echo "Passed: $PASSED_TESTS" >> "$RESULTS_FILE"
echo "Failed: $FAILED_TESTS" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"
echo "Results saved to: $RESULTS_FILE"

# Exit with appropriate code
if [ $FAILED_TESTS -gt 0 ]; then
    exit 1
else
    exit 0
fi
