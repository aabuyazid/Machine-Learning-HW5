#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE
#SBATCH --get-user-env=L
#
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=hw5-nlp
#SBATCH --time=1:30:00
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
module load PyTorch/2.0.1-foss-2023a
module load scikit-learn/1.3.1-foss-2023a
module load Arrow/14.0.1-foss-2023a
module load NLTK/3.8.1-foss-2023a
echo "Loaded modules"

source .venv/bin/activate
echo "Activated venv"

python3 hw5_ske.py

deactivate
