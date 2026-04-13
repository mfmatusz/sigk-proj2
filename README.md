# Exposure Synthesizer (SIGK Project 2)

## About the Project
This project is an **Exposure Synthesizer** developed for the SIGK course. The main goal is to use a neural network (PyTorch) to take a single standard LDR (Low Dynamic Range) image and generate two new exposures:
- Underexposed image (-2.7 EV)
- Overexposed image (+2.7 EV)

Using the original input image and the two generated images, the pipeline reconstructs a final **HDR (High Dynamic Range)** image using the Debevec algorithm (via OpenCV).

## Setup & Installation

It is recommended to use **Python 3.11**. You can set up the environment using [Anaconda](https://www.anaconda.com/) or Miniconda:

1. Create and activate a conda environment:
   ```bash
   conda create -n sigk-proj2 python=3.11 -y
   conda activate sigk-proj2
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Configuration
The project uses the **HDR-Eye** dataset. Ensure the dataset is extracted inside the `data/HDREye/` directory. The structure should look like this:
```text
data/HDREye/
└── images/
    ├── Bracketed_images/   # Training data (bracketed sets)
    ├── HDR/                # Ground truth HDR images for metrics
    └── LDR/                # Input LDR images
```

## How to Use

### 1. Training the Model
To start training the exposure synthesizer network, execute the training script. The dataset loader will automatically parse the EXIF metadata to pair correct exposures (0 EV, -2.7 EV, +2.7 EV).

```bash
python train.py --data_dir data/HDREye/images/Bracketed_images --epochs 10 --batch_size 4 --lr 1e-4 --loss l1
```

**Available training arguments:**
- `--data_dir` - Path to the training dataset containing bracketed sequences.
- `--val_dir` - Path to the validation dataset (set to empty to disable validation).
- `--epochs` - Total number of epochs to train (default: 10).
- `--batch_size` - Mini-batch size (default: 4).
- `--lr` - Learning rate for Adam optimizer (default: 1e-4).
- `--loss` - Loss function to use (`l1` or `mse`).
- `--eval_every` - Run validation every N epochs (default: 1).
- `--resume_from` - Path to an existing `.pth` checkpoint to resume training.
- `--save_path` / `--best_save_path` - Custom paths to save models.

### 2. Evaluation
To evaluate the trained model on the test set (images C40-C46) and calculate the required metrics (PSNR, LPIPS, and Dynamic Range of the generated HDR), run the evaluation script passing the required model path:

```bash
python evaluate.py --test_dir data/HDREye/images/Bracketed_images --model_path models/exposure_best.pth
```

**Available evaluation arguments:**
- `--test_dir` - Path to the test dataset.
- `--model_path` - **(Required)** Path to the trained model checkpoint (`.pth`).

### 3. Results
Running the evaluation will populate the `results/` folder:
- `results/images/` - Contains the generated underexposed/overexposed images, as well as the final tonemapped HDR results.
- `results/tables/` - Contains CSV tables comparing PSNR/LPIPS for LDRs, and the dynamic range comparison for the reconstructed HDRs versus original HDRs.
