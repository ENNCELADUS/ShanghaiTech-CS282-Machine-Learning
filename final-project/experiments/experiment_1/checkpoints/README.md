# Model Checkpoints Directory

This directory contains the trained model checkpoints for Experiment 1, but these files are **excluded from version control** due to their large size.

## Local Structure
When you run the experiments locally, this directory will contain:

```
checkpoints/
├── 4000-imdb/                    # Base model checkpoints
│   ├── checkpoint-313/           # Early training checkpoint
│   ├── checkpoint-626/           # Mid training checkpoint  
│   ├── checkpoint-939/           # Final training checkpoint
│   └── final                     # Final model weights (~255MB)
├── 4000-imdb-dora/               # DoRA fine-tuned model checkpoints
│   ├── checkpoint-313/
│   ├── checkpoint-626/
│   ├── checkpoint-939/
│   └── final                     # DoRA model weights (~256MB)
└── 4000-imdb-lora/               # LoRA fine-tuned model checkpoints
    ├── checkpoint-313/
    ├── checkpoint-626/
    ├── checkpoint-939/
    └── final                     # LoRA model weights (~256MB)
```

## File Types Excluded
The following file types are excluded from git via `.gitignore`:
- `**/final` - Final model weights
- `**/*.safetensors` - Model tensors
- `**/*.bin` - Binary model files
- `**/*.pt` - PyTorch checkpoint files
- `**/*.pth` - PyTorch model files

## How to Get the Models
1. **Run the experiments yourself**: Execute the training code in `code/dora.py`
2. **Download separately**: If available, download from external storage
3. **Use experiment results**: The analysis and metrics are available in `../results/`

## Total Size
When fully populated, this directory contains approximately **~800MB** of model files.

## Note
The model checkpoints are preserved locally on the machine where training was performed, but are not synced to the git repository to keep it lightweight and fast to clone. 