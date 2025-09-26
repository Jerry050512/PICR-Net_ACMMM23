"""
@Project: PICR_Net
@File: train.py
@Author: chen zhang
@Institution: Beijing JiaoTong University
"""

import time
import os
import logging
from datetime import datetime


import torch
from tensorboardX import SummaryWriter
import torch.nn.functional as F
from setting.dataLoader import get_loader
from setting.utils import clip_gradient, adjust_lr
from setting.utils import create_folder, random_seed_setting
from setting.options import opt
from setting.loss import IOU, SSIM
from model.build_model import PICR_Net

random_seed_setting()

# Device setup
if torch.cuda.is_available():
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    device = torch.device('cuda')
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
else:
    device = torch.device('cpu')

print(f"Using device: {device}")

# Logs
save_path = create_folder(opt.save_path)
log_path = os.path.join(save_path, 'result.log')
logging.basicConfig(filename=log_path,
                    format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                    level=logging.INFO,
                    filemode='a',
                    datefmt='%Y-%m-%d %I:%M:%S %p')
logging.info(f'Config--epoch:{opt.epoch}; lr:{opt.lr}; batch_size:{opt.batchsize}; image_size:{opt.trainsize}')
writer = SummaryWriter(save_path + 'summary')

# load data
train_loader, train_num = get_loader(opt.rgb_root, opt.depth_root, opt.gt_root, opt.batchsize, opt.trainsize)
print(f'Loading data, including {train_num} training images.')
logging.info(f'Loading data, including {train_num} training images.')

# model
model = PICR_Net()
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print(f"Loading model, and using multiple GPUs - {opt.gpu_id}")
    model = torch.nn.DataParallel(model)
model.to(device)

n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
logging.info(f"number of params: {n_parameters}")

# The following block has been removed to prevent excessive file size issues.
# # check model size
# if not os.path.exists('module_size'):
#     os.makedirs('module_size')
# for name, module in model.named_children():
#     torch.save(module, 'module_size/' + '%s' % name + '.pth')

# optimizer
optimizer = torch.optim.Adam(model.parameters(), opt.lr)

# Loss function
bce_loss = torch.nn.BCELoss()
ssim_loss = SSIM(window_size=11, size_average=True)
iou_loss = IOU(size_average=True)


def loss_bce_ssim_iou(pred, target):
    bce_out = bce_loss(pred, target)
    ssim_out = 1 - ssim_loss(pred, target)
    iou_out = iou_loss(pred, target)
    loss = bce_out + ssim_out + iou_out

    return loss

# Restore training from checkpoints
if opt.load is not None:
    model.load_state_dict(torch.load(opt.load, map_location=device))
    print(f'Load model from [{opt.load}]')


# train function
def train(train_loader, model, optimizer, epoch, save_path):
    model.train()
    loss_all = 0
    iteration = len(train_loader)
    try:
        for i, (images, depths, gts) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            images = images.to(device)
            depths = depths.to(device)
            gts = gts.to(device)
            s, sides = model(images, depths)
            s = torch.sigmoid(s)
            gts_s1 = F.interpolate(gts, (7,7), mode='bilinear', align_corners=True)
            gts_s2 = F.interpolate(gts, (14, 14), mode='bilinear', align_corners=True)
            gts_s3 = F.interpolate(gts, (28, 28), mode='bilinear', align_corners=True)
            gts_s4 = F.interpolate(gts, (56, 56), mode='bilinear', align_corners=True)
            loss_s1 = loss_bce_ssim_iou(sides[0].sigmoid(), gts_s1)
            loss_s2 = loss_bce_ssim_iou(sides[1].sigmoid(), gts_s2)
            loss_s3 = loss_bce_ssim_iou(sides[2].sigmoid(), gts_s3)
            loss_s4 = loss_bce_ssim_iou(sides[3].sigmoid(), gts_s4)

            loss_side = loss_s4/2 + loss_s3/4 +loss_s2/8 +loss_s1/16
            loss_main = loss_bce_ssim_iou(s, gts)
            loss = loss_main + loss_side
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            loss_all += loss.detach()
            log_interval = iteration // 4
            if (log_interval > 0 and i % log_interval == 0) or i == iteration:
                print(f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], '
                      f'Step [{i:04d}/{iteration:04d}], Loss: {loss:.4f} Loss_main: {loss_main:.4f} Loss_side: {loss_side:.4f}')
                logging.info(f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], '
                             f'Step [{i:04d}/{iteration:04d}], Loss: {loss:.4f} Loss_main: {loss_main:.4f} Loss_side: {loss_side:.4f}')
        loss_avg = loss_all / iteration
        print(f'Epoch [{epoch:03d}/{opt.epoch:03d}]:Loss_train_avg={loss_avg:.4f}')
        logging.info(f'Epoch [{epoch:03d}/{opt.epoch:03d}], Loss_train_avg: {loss_avg:.4f}')
        writer.add_scalar('Loss-train-avg', loss_avg, global_step=epoch)

        if  (epoch % 5 == 0 or epoch == opt.epoch):
            checkpoint_path = os.path.join(save_path, 'checkpoint.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f'Checkpoint saved to {checkpoint_path} at epoch {epoch}')

    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        state = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict()
        }
        checkpoint_path = os.path.join(save_path, 'checkpoint.pth')
        torch.save(state, checkpoint_path)
        print('Save checkpoint successfully!')
        raise

if __name__ == '__main__':
    print("-------------------Config-------------------\n"
          f'epoch:\t\t{opt.epoch}\n'
          f'lr:\t\t{opt.lr}\n'
          f'batchsize:\t{opt.batchsize}\n'
          f'image_size:\t{opt.trainsize}\n'
          f'decay_epoch:\t{opt.decay_epoch}\n'
          f'decay_rate:\t{opt.decay_rate}\n'
          f'checkpoint:\t{opt.load}\n'
          "--------------------------------------------\n")
    print("Start train...")
    time_begin = time.time()
    for epoch in range(1, opt.epoch + 1):
        cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        writer.add_scalar('learning-rate', cur_lr, global_step=epoch)
        train(train_loader, model, optimizer, epoch, save_path)
        time_epoch = time.time()
        print(f"Time out:{time_epoch - time_begin:.2f}s\n")
        logging.info(f"Time out:{time_epoch - time_begin:.2f}s\n")