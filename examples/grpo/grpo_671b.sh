export HCCL_IF_BASE_PORT=50223
export LD_PRELOAD=/home/y00943488/jemalloc_config/lib/libjemalloc.so.2
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../..:$PYTHONPATH
PROJECT_PATH=$SCRIPT_DIR/../..
python "$PROJECT_PATH"/cli/train_grpo.py --config-dir="$PROJECT_PATH"/configs --config-name=grpo_deepseek_r1_671b_A3_16nodes_get_eplb
#grpo_deepseek_r1_671b_A3_16nodes