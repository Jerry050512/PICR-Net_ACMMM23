"""
@Project: PICR_Net
@File: test.py
@Author: chen zhang
@Institution: Beijing JiaoTong University
"""

import cv2
import numpy as np
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image

from model.build_model import PICR_Net as PGNet
from setting.dataLoader import test_dataset
from setting.options import opt
from setting.utils import create_folder
import time

# Device setup
if torch.cuda.is_available():
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

print(f"Using device: {device}")

# model
print('load model...')
model = PGNet()
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print("Use multiple GPUs-", opt.gpu_id)
    model = torch.nn.DataParallel(model)
model.to(device)

# Check if the model file exists before loading
if not os.path.exists(opt.test_model):
    raise FileNotFoundError(f"Model file not found at {opt.test_model}")

model.load_state_dict(torch.load(opt.test_model, map_location=device))
model.eval()

# load data
image_root = opt.test_rgb_root
depth_root = opt.test_depth_root
test_loader = test_dataset(image_root, depth_root, None, opt.testsize)
save_path = create_folder(opt.smap_save)

cost_time = list()
for i in tqdm(range(test_loader.size), desc="Testing"):
    with torch.no_grad():
        image, depth, name, original_size = test_loader.load_data()
        name = name.split('/')[-1]
        # change extension to .png
        if name.endswith('.bmp'):
            name = name.replace('.bmp', '.png')

        image = image.to(device)
        depth = depth.to(device)

        start_time = time.perf_counter()
        prediction, sides = model(image, depth)
        cost_time.append(time.perf_counter() - start_time)

        pre = F.interpolate(prediction, size=original_size[::-1], mode='bilinear', align_corners=False)
        pre = pre.sigmoid().data.cpu().numpy().squeeze()
        pre = (pre - pre.min()) / (pre.max() - pre.min() + 1e-8)

        output_path = os.path.join(save_path, name)
        cv2.imwrite(output_path, pre * 255)

if len(cost_time) > 1:
    cost_time.pop(0) # remove the first measurement which can be slower
    print('Mean running time is: ', np.mean(cost_time))
    print("FPS is: ", (test_loader.size -1) / np.sum(cost_time))
else:
    print('Not enough images to calculate average time.')

print("Test Done!")
