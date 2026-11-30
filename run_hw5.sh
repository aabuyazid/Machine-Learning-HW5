#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE
#SBATCH --get-user-env
#
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=hw5-nlp
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=8G
#SBATCH --output=hw5.out
#SBATCH --error=hw5.err
#
##OPTIONAL JOB SPECIFICATIONS
##SBATCH --mail-type=ALL
##SBATCH --mail-user=email_address
#
##First Executable Line
#
echo "Running HW5"
module load GCC/13.3.0 OpenMPI/5.0.3 PyTorch/2.9.1-CUDA-12.6.0
echo "Loaded modules"

source .venv/bin/activate
echo "Activated venv"

python3 hw5_ske.py

deactivate
