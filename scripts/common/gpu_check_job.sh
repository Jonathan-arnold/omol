# Body of scripts/<cluster>/gpu_check.sbatch, sourced after the cluster's env.sh with the train env.
echo "host $(hostname) ($OMOL_CLUSTER)"
nvidia-smi
which gcc cc 2>&1; gcc --version 2>&1 | head -1
python scripts/common/check_gpu.py
