import torch

ckpt = torch.load('models/exposure_best.pth', map_location='cpu')
print(f"Epoch: {ckpt.get('epoch', 'unknown')}")
print(f"Best PSNR: {ckpt.get('best_val_psnr', 'unknown')}")
print(f"LR: {ckpt.get('lr', 'unknown')}")
print(f"Keys: {list(ckpt.keys())}")
