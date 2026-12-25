#!/bin/bash
set -e

# Usage: ./run_pipeline_2.sh <config_knockout_train_test_FILENAME.yaml>
# Example: ./run_pipeline_2.sh config_knockout_train_test_batch2.yaml
#
# Differences from the original run_pipeline.sh (3 changes only):
#   1. step2_knockout calls run_step2_knockout_2.py (the is_gene_knockout
#      fix) instead of run_step2_knockout.py. step1 and step3 are unchanged.
#   2. The knockout config filename is a required argument -- not defaulted,
#      not auto-generated -- so you always explicitly choose which
#      output_dir this run writes to (Option B).
#   3. run_and_profile() accepts an optional 5th argument, forwarded to the
#      python script after the drug list. It's only used for step2, to pass
#      the config filename through; step1/step3 are called exactly as before.

if [ -z "$1" ]; then
    echo "ERROR: Missing required knockout config filename."
    echo "Usage: ./run_pipeline_2.sh <config_knockout_train_test_FILENAME.yaml>"
    exit 1
fi
CONFIG_FILENAME="$1"

# Activate Environment
eval "$(conda shell.bash hook)"
conda activate pige_atlas

# Resource Profiler function
monitor_resources() {
    local log_file=$1
    local pid=$2
    echo "Timestamp, CPU_%, RAM_MB, GPU_%, VRAM_MB" > "$log_file"

    while kill -0 "$pid" 2>/dev/null; do
        local cpu_ram=$(ps -p "$pid" -o %cpu,rss | tail -n 1)
        local cpu=$(echo $cpu_ram | awk '{print $1}')
        local ram_kb=$(echo $cpu_ram | awk '{print $2}')
        local ram_mb=$((ram_kb / 1024))

        local gpu_info=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')
        local gpu=$(echo $gpu_info | cut -d',' -f1)
        local vram=$(echo $gpu_info | cut -d',' -f2)

        echo "$(date +%H:%M:%S), ${cpu}%, ${ram_mb}MB, ${gpu}%, ${vram}MB" >> "$log_file"
        sleep 5
    done
}

# Python Execution and Timing wrapper
# extra_arg (5th, optional): forwarded to the python script after drug_list.
# Only step2 passes this -- step1/step3 are called with just the drug list,
# identical to the original run_pipeline.sh.
run_and_profile() {
    local step_name=$1
    local script_file=$2
    local drug_list=$3
    local log_dir=$4
    local extra_arg=$5

    echo "  -> Starting $step_name..."

    if [ -n "$extra_arg" ]; then
        python "$script_file" "$drug_list" "$extra_arg" > "${log_dir}/${step_name}.log" 2>&1 &
    else
        python "$script_file" "$drug_list" > "${log_dir}/${step_name}.log" 2>&1 &
    fi
    local py_pid=$!

    monitor_resources "${log_dir}/${step_name}_resources.csv" "$py_pid" &
    { time wait "$py_pid"; } 2> "${log_dir}/${step_name}_time.txt"
}

# ==========================================
# 1. READ TEXT FILE AND COMBINE DRUG NAMES
# ==========================================
if [ ! -f "drugs_list.txt" ]; then
    echo "ERROR: drugs_list.txt not found!"
    exit 1
fi

DRUGS_STRING=""
while IFS= read -r line || [ -n "$line" ]; do
    # Skip empty lines and comments
    [[ -z "$line" || "$line" == \#* ]] && continue
    # Append drug name and a comma
    DRUGS_STRING="${DRUGS_STRING}${line},"
done < "drugs_list.txt"

# Remove the trailing comma at the end of the string
DRUGS_STRING=${DRUGS_STRING%,}

if [ -z "$DRUGS_STRING" ]; then
    echo "ERROR: No valid drugs found in drugs_list.txt!"
    exit 1
fi

# ==========================================
# 2. RUN PIPELINE ONCE FOR THE ENTIRE BATCH
# ==========================================
echo "======================================================"
echo "▶ STARTING MULTI-DRUG PIPELINE"
echo "Drugs detected: $DRUGS_STRING"
echo "Knockout config: $CONFIG_FILENAME"
echo "======================================================"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="pipeline_logs/MultiDrugBatch_${TIMESTAMP}"
mkdir -p "$LOG_DIR"

run_and_profile "step1_train" "run_step1_train.py" "$DRUGS_STRING" "$LOG_DIR"
run_and_profile "step2_knockout" "run_step2_knockout_2.py" "$DRUGS_STRING" "$LOG_DIR" "$CONFIG_FILENAME"
run_and_profile "step3_graphs" "run_step3_graphs.py" "$DRUGS_STRING" "$LOG_DIR"

echo "======================================================"
echo "PIPELINE COMPLETE! Summaries generated."
echo "======================================================"
