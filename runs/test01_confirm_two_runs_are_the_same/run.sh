#!/bin/bash

#SBATCH --job-name=ocnspinup-test01
#SBATCH --nodes 1
#SBATCH --tasks 1
#SBATCH --partition=gpu
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --output=sbatch.64.%j.out
#SBATCH --mail-type=ALL,TIME_LIMIT
#SBATCH --time=24:00:00

set -euo pipefail

diff_dir=differentiable
orig_dir=original
orig_veros_lib=/home/tienyiao/projects_local/project_jax-esm/veros-original
diff_veros_lib="" # use default
nvidia-smi

echo "pwd: $(pwd)"
eval "$( /home/tienyiao/miniconda3/bin/conda shell.bash hook 2> /dev/null)"
conda activate jax


cmd_import=""
cmd_print=""
for libname in veros jem jcm ; do
    cmd_import="${cmd_import}import ${libname};"
    cmd_print="${cmd_print}print(f'Library ${libname} path: {${libname}.__file__:s}');"
done
cmd="${cmd_import}${cmd_print}"


export PYTHONHASHSEED=0

#export XLA_FLAGS="--xla_gpu_deterministic_ops=true"


sim_years=1000
simulation_days=$(( 360 * $sim_years ))
simulation_output_root=output

sim_name_diff=test01_differentiable_run_${sim_years}-years
sim_name_orig=test01_original_run_${sim_years}-years


echo "========== Differentiable Run =========="
export PYTHONPATH=$diff_veros_lib
echo "PYTHONPATH=$PYTHONPATH"
python3 -c "${cmd}"
time python3 $diff_dir/main.py                       \
    --total-simulation-days $simulation_days         \
    --simulation-output-root $simulation_output_root \
    --simulation-interval-days 360                   \
    --checkpoint-interval 100                        \
    --simulation-name $sim_name_diff

echo "========== Original Run =========="
export PYTHONPATH=$orig_veros_lib
echo "PYTHONPATH=$PYTHONPATH"
python3 -c "${cmd}"
time python3 $orig_dir/main.py                       \
    --total-simulation-days $simulation_days         \
    --checkpoint-interval-in-days 360                 \
    --simulation-output-root $simulation_output_root \
    --simulation-name $sim_name_orig


echo "========== Compare runs =========="
python3 plot_output.py \
    --simulation-differentiable $simulation_output_root/$sim_name_diff \
    --simulation-original       $simulation_output_root/$sim_name_orig 



