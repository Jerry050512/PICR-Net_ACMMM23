# Instructions for Training and Testing

This document provides instructions on how to set up the environment, run the training script, and perform testing on the NEU-RSSDDS-AUG dataset.

## 1. Environment Setup

It is recommended to use a virtual environment to manage dependencies.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

## 2. Install Dependencies

Install the required Python libraries using pip. The necessary libraries are:
- `torch`
- `torchvision`
- `tensorboardX`
- `numpy`
- `Pillow`
- `opencv-python`
- `tqdm`
- `einops`
- `timm`

You can install them directly with the following command:

```bash
pip install torch torchvision tensorboardX numpy Pillow opencv-python tqdm einops timm
```

## 3. Dataset Structure

Ensure the NEU-RSSDDS-AUG dataset is structured as follows relative to the project root:

```
../datasets/
└── NEU-RSDDS-AUG/
    ├── Image_train/      (contains .bmp files)
    ├── Depth_train/      (contains .tiff files)
    ├── GT_train/         (contains .png files)
    ├── Image_test/       (contains .bmp files)
    └── Depth_test/       (contains .tiff files)
```

## 4. Training

To start the training process, run the `train.py` script from the root of the project directory:

```bash
python train.py
```

- **Logging**: The training and testing logs will be saved to `/hy-tmp/output/result.log`.
- **Checkpoints**: The model checkpoint will be saved to `/hy-tmp/output/checkpoint.pth` every 5 epochs, overwriting the previous version.

## 5. Testing

After training is complete and the `checkpoint.pth` file is generated, you can run the testing script:

```bash
python test.py
```

- **Predictions**: The output predictions will be saved as PNG files in the `/hy-tmp/output/predictions/` directory. The predictions will be resized to the original image dimensions.
- **Model**: The script will automatically load the trained model from `/hy-tmp/output/checkpoint.pth`.