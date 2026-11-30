#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE                #Do not propagate environment
#SBATCH --get-user-env=L             #Replicate login environment
#
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=hw5-nlp           #Set the job name
#SBATCH --time=1:30:00               #Set the wall clock limit
#SBATCH --nodes=1                    #Request 1 node
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=8          #Request 8 tasks/cores per node
#SBATCH --mem=8G                     #Request 8GB per node
#SBATCH --output=hw5.out             #Send stdout/err to "hw5.out"
#SBATCH --error=hw5.err
#
##OPTIONAL JOB SPECIFICATIONS
##SBATCH --mail-type=ALL              #Send email on all job events
##SBATCH --mail-user=email_address    #Send all emails to email_address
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
