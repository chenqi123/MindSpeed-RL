export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1

python cli/rejection_sampling.py --config-name "batch_generate_vllm_qwen25_32b"
