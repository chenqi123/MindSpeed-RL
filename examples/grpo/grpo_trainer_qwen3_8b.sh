pkill -9 python
ray stop --force

DEFAULT_YAML="grpo_qwen3_8b_A3"
YAML=${1:-$DEFAULT_YAML}
echo "Use $YAML"

mkdir logs

python cli/train_grpo.py --config-name $YAML 2>&1 | tee logs/grpo_qwen3_8b.log