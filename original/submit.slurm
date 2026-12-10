#!/bin/bash
#

#SBATCH --qos=short
#SBATCH --job-name=spinup-veros-longrun
#SBATCH --nodes 1
#SBATCH --ntasks 16
#SBATCH --output=sbatch.64.%j.out
#SBATCH --mail-type=ALL,TIME_LIMIT
#SBATCH --time=24:00:00

echo "pwd: $(pwd)"
eval "$( /home/tienyiao/miniconda3/bin/conda shell.bash hook 2> /dev/null)"
conda activate jax

for libname in veros ; do
    python3 -c "import ${libname}; print(f'Library ${libname} path: {${libname}.__file__:s}')"
done


time python3 Example_run_Veros.py

