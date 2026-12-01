#!/bin/bash
#SBATCH --job-name=cs4487_seg
#SBATCH --partition=coursework
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=train_%j.log

source ~/machine-learning/course-project/.venv/bin/activate
python3 model-training.py
