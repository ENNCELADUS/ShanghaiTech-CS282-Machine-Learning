# Experiment 1: DoRA (Weight-Decomposed Low-Rank Adaptation)

## Overview
This directory contains all files related to the first experiment focusing on DoRA implementation and comparison with LoRA methods.

## Directory Structure

### `checkpoints/`
Contains trained model checkpoints for different approaches:
- `4000-imdb/` - Base model checkpoints
- `4000-imdb-dora/` - DoRA fine-tuned model checkpoints  
- `4000-imdb-lora/` - LoRA fine-tuned model checkpoints

Each checkpoint directory contains:
- `checkpoint-313/` - Early training checkpoint
- `checkpoint-626/` - Mid training checkpoint  
- `checkpoint-939/` - Final training checkpoint
- `final` - Final model weights

### `results/`
- `dora_exp1_result.md` - Detailed results and analysis of experiment 1
- `model_comparison_results_rank8.json` - Quantitative comparison results (rank 8)

### `models/`
Directory for storing model configurations and additional model files.

## Experiment Details
This experiment compares the performance of:
1. **Base Model**: Standard fine-tuning approach
2. **DoRA**: Weight-Decomposed Low-Rank Adaptation method
3. **LoRA**: Low-Rank Adaptation baseline

The models were trained on the IMDB sentiment analysis dataset with 4000 samples.

## Key Results
- Detailed results can be found in `results/dora_exp1_result.md`
- Quantitative metrics are available in `results/model_comparison_results_rank8.json` 
- Visual comparisons are available in `../../results/plots/model_comparison_plots.png` 