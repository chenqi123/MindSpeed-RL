export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1

python cli/rejection_sampling.py --config-name "rejection_sampling_qwen25_32b"
