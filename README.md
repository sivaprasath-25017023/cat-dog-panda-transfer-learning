# Cat, Dog, and Panda Classification

This notebook trains a three-class image classifier using a frozen ImageNet-pretrained ResNet18 and a 256-unit classification head. It trains for 10 epochs and saves the head with the highest validation accuracy. The notebook reports held-out test loss and accuracy and includes a confusion matrix, example predictions, and a function for classifying a new image.

## Dataset

The notebook downloads the public Kaggle dataset and preserves its original train, validation, and test assignments. Kaggle denied access to the assignment's suggested dataset. [Cat Dog Panda dataset](https://www.kaggle.com/datasets/anmtp2k4/cats-dogs-pandas)

## Run locally

Use Python 3.9 or newer. Python 3.11 was used for the saved run.

1. Create and activate a virtual environment.
2. For CUDA, check that `nvidia-smi` recognizes your NVIDIA GPU, then install matching CUDA-enabled versions of PyTorch and torchvision. For a driver compatible with CUDA 12.4, use the following command. [Official PyTorch installation guide](https://pytorch.org/get-started/locally/)

   ```bash
   python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
   ```

3. Install the remaining dependencies and start Jupyter.

   ```bash
   python -m pip install -r requirements.txt
   python -m notebook
   ```

4. Open [the workshop notebook](notebooks/cat_dog_panda_transfer_learning.ipynb) and run all cells. The first cell reports the PyTorch CUDA build and selected device. If CUDA is available, it verifies a GPU convolution. The code falls back to CPU when CUDA is unavailable.

## Run on Kaggle

1. Import the notebook and select a GPU in **Settings → Accelerator**.
2. Enable Internet access for the pretrained weights and dataset download. You can also attach the linked dataset to the notebook.
3. Use the preinstalled PyTorch and torchvision if CUDA works. Run all cells and check that the CUDA probe passes. The download cell tries the Kaggle CLI when present and can use the public Kaggle download endpoint.
4. The best classifier head is saved to `checkpoints/best_classifier.pt` under the notebook's working directory. Its frozen backbone uses torchvision's named ImageNet weights.

## Results

The notebook ran on an NVIDIA GeForce MX550 using PyTorch 2.5.1 with CUDA 12.4. The dataset contained 1,877 training, 920 validation, and 653 test images.

| Metric | Result |
| --- | --- |
| Best checkpoint epoch | 4 of 10 |
| Best validation accuracy | 98.91% |
| Held-out cross-entropy loss | 0.0216 |
| Held-out accuracy | 99.08% (647/653) |

The notebook includes the confusion matrix and sample predictions. [Download the trained classifier head](checkpoints/best_classifier.pt)
