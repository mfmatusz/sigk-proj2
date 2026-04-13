import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.hdr_dataset import HDRDataset
from models.synthesizer import ExposureSynthesizer
from utils.device import get_device
import torch.nn as nn
from piq import psnr, ssim
import random, numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/train', help='Path to HDR training data')
    parser.add_argument('--val_dir', type=str, default='data/valid', help='Path to validation data (set empty to disable validation)')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--loss', type=str, default='l1', choices=['mse', 'l1'], help='Loss function to use (mse or l1)')
    parser.add_argument('--eval_every', type=int, default=1, help='Run validation every N epochs')
    parser.add_argument('--resume_from', type=str, default=None, help='Path to .pth checkpoint for continued training')
    parser.add_argument('--save_path', type=str, default=None, help='Path where checkpoint will be saved')
    parser.add_argument('--best_save_path', type=str, default=None, help='Path where best-validation checkpoint will be saved')
    return parser.parse_args()

def run_validation(model, val_loader, criterion, device):
    model.eval()
    val_loss_total = 0.0
    val_psnr_total = 0.0

    with torch.no_grad():
        for in_img, target_img in tqdm(val_loader, desc='Validation', leave=False):
            in_img, target_img = in_img.to(device), target_img.to(device)
            outputs = model(in_img)
            outputs = torch.clamp(outputs, 0.0, 1.0)

            loss = criterion(outputs, target_img)
            val_loss_total += loss.item()
            
            # evaluate PSNR on under and over combined
            val_psnr_total += psnr(outputs, target_img, data_range=1.0).item()

    num_batches = max(1, len(val_loader))
    return val_loss_total / num_batches, val_psnr_total / num_batches

def main():
    args = parse_args()
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = get_device()
    
    train_dataset = HDRDataset(root_dir=args.data_dir, use_random_crop=True, deterministic=False, max_size=1024)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader = None
    if args.val_dir.strip() != '':
        val_dataset = HDRDataset(
            root_dir=args.val_dir, 
            use_random_crop=False,
            deterministic=True,
            max_size=1024
        )
        if len(val_dataset) > 0:
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
            print(f"Validation enabled: {len(val_dataset)} samples from {args.val_dir}")
        else:
            print(f"Validation disabled: no images found in {args.val_dir}")
    
    model = ExposureSynthesizer(in_channels=3, out_channels=6).to(device)
        
    if args.loss.lower() == 'l1':
        criterion = nn.L1Loss()
    else:
        criterion = nn.MSELoss()
        
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    start_epoch = 1
    best_val_psnr = float('-inf')

    if args.resume_from is not None and os.path.exists(args.resume_from):
        checkpoint = torch.load(args.resume_from, map_location='cpu')

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'epoch' in checkpoint:
                start_epoch = int(checkpoint['epoch']) + 1
            if 'best_val_psnr' in checkpoint:
                best_val_psnr = float(checkpoint['best_val_psnr'])
            print(f"Resumed from checkpoint: {args.resume_from} (starting at epoch {start_epoch})")
        else:
            model.load_state_dict(checkpoint)
            print(f"Loaded model weights from: {args.resume_from} (optimizer starts fresh)")
    
    end_epoch = start_epoch + args.epochs - 1
    print(f"Starting training for {args.epochs} epochs (epoch range: {start_epoch}-{end_epoch})...")
    
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{end_epoch}")
        
        for batch_idx, (in_img, target_img) in enumerate(pbar):
            in_img, target_img = in_img.to(device), target_img.to(device)
            
            if in_img.sum() == 0:
                continue
                
            optimizer.zero_grad()
            outputs = model(in_img)
            
            loss = criterion(outputs, target_img)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        print(f"Average loss in Epoch {epoch}: {epoch_loss/(len(train_loader) or 1):.4f}")

        if val_loader is not None and args.eval_every > 0 and epoch % args.eval_every == 0:
            val_loss, val_psnr = run_validation(model, val_loader, criterion, device)
            print(
                f"Validation after epoch {epoch}: "
                f"loss={val_loss:.4f}, psnr={val_psnr:.4f}"
            )

            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                best_save_path = args.best_save_path if args.best_save_path is not None else "models/exposure_best.pth"
                os.makedirs(os.path.dirname(best_save_path), exist_ok=True)
                torch.save(
                    {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'lr': args.lr,
                        'best_val_psnr': best_val_psnr,
                    },
                    best_save_path,
                )
                print(f"New best checkpoint saved to {best_save_path} (PSNR={best_val_psnr:.4f})")

    save_path = args.save_path if args.save_path is not None else "models/exposure_model.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(
        {
            'epoch': end_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'lr': args.lr,
        },
        save_path,
    )
    print("Training complete. Model saved.")

if __name__ == '__main__':
    main()