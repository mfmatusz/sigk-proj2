import argparse
import os
import torch
import pickle
import cv2
import numpy as np
from datasets.hdr_dataset import HDRDataset
from models.synthesizer import ExposureSynthesizer
from utils.device import get_device
from tqdm import tqdm
from piq import psnr, ssim, LPIPS
import csv
from datetime import datetime
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, default='data/test', help='Path to HDR test data (e.g. EPFL C40-C46)')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model .pth')
    return parser.parse_args()

def _calculate_luminance(hdr_image):
    return (0.2126 * hdr_image[:, :, 0] +
            0.7152 * hdr_image[:, :, 1] +
            0.0722 * hdr_image[:, :, 2])

def _filter_pixels(luminance, epsilon):
    return luminance[luminance > epsilon]

def measure_ev_range(hdr_image, epsilon=1e-6) -> float:
    """Measures the dynamic range of an HDR image in EV."""
    valid_pixels = _filter_pixels(
        luminance=_calculate_luminance(hdr_image),
        epsilon=epsilon
    )
    if len(valid_pixels) == 0:
        return 0.0
    luminance_max = np.max(valid_pixels)
    luminance_min = np.min(valid_pixels)
    return np.log2(luminance_max / luminance_min)

def construct_hdr_debevec(images, times):
    """
    Constructs an HDR image from a list of RGB LDR images and corresponding exposure times.
    images: list of numpy arrays, type uint8, shape (H,W,3)
    times: list of float strings/numbers, exposure times in seconds
    """
    merge_debevec = cv2.createMergeDebevec()
    # cv2 needs dtype float32 array for times
    times_arr = np.array(times, dtype=np.float32)
    hdr = merge_debevec.process(images, times=times_arr)
    return hdr

def tone_map_reinhard(hdr_image):
    """Tone mapping with the Reinhard operator."""
    tonemap_operator = cv2.createTonemapReinhard(
        gamma=2.2,
        intensity=0.0,
        light_adapt=0.0,
        color_adapt=0.0
    )
    result = tonemap_operator.process(src=hdr_image)
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)

def infer_tiled(model, in_tensor_cpu, out_channels=6, tile_size=256, overlap=32, device=torch.device('cpu')):
    """
    Memory-safe tiled inference for high-resolution images.
    in_tensor_cpu: (1, C, H, W) on CPU.
    Returns prediction tensor on specified device with shape (1, out_channels, H, W).
    """
    _, _, h, w = in_tensor_cpu.shape
    stride = max(1, tile_size - overlap)

    pred_sum = torch.zeros((1, out_channels, h, w), dtype=torch.float32, device=device)
    pred_count = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)

    for y in range(0, h, stride):
        y1 = min(y + tile_size, h)
        y0 = max(0, y1 - tile_size)
        for x in range(0, w, stride):
            x1 = min(x + tile_size, w)
            x0 = max(0, x1 - tile_size)

            patch_cpu = in_tensor_cpu[:, :, y0:y1, x0:x1]
            patch = patch_cpu.to(device)
            patch_pred = model(patch).detach()

            pred_sum[:, :, y0:y1, x0:x1] += patch_pred
            pred_count[:, :, y0:y1, x0:x1] += 1.0

    return pred_sum / pred_count.clamp_min(1.0)

def main():
    args = parse_args()
    device = get_device()
    
    # Load model
    model = ExposureSynthesizer(in_channels=3, out_channels=6).to(device)
    try:
        checkpoint = torch.load(args.model_path, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.model_path, map_location='cpu')
    except pickle.UnpicklingError:
        print("weights_only=True failed for this checkpoint format. Falling back to weights_only=False for trusted local file.")
        checkpoint = torch.load(args.model_path, map_location='cpu', weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()
    runtime_fallback_to_cpu = False
    
    # Try to use the detected device (DirectML/GPU), but fallback to CPU if inference fails
    # For evaluation, use the original device from get_device()
    eval_device = device
    model = model.to(eval_device)
    model.eval()
    
    # Needs a dataset without random cropping for evaluation
    test_dataset = HDRDataset(root_dir=args.test_dir, use_random_crop=False, deterministic=True)
    
    lpips_fn = LPIPS().to(eval_device)
    lpips_fn.eval()
    
    results_tab1 = { 'under': {'psnr': [], 'lpips': []}, 'over': {'psnr': [], 'lpips': []} }
    results_tab2 = [] # name, original_dr, new_dr
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs('results/tables', exist_ok=True)
    os.makedirs('results/images', exist_ok=True)

    print("Evaluating over dataset...")
    with torch.no_grad():
        for i in tqdm(range(len(test_dataset))):
            if len(test_dataset.image_sets) == 0:
                print("No test images found. Using dummy evaluation.")
                dataset_has_data = False
                break
            
            print(f"\n[{i}] Loading sample {i}...", flush=True)
            paths = test_dataset.image_sets[i]
            img_name = os.path.basename(os.path.dirname(paths['input'])) # typically C40, C41...
            
            print(f"[{i}] Reading data for {img_name}...", flush=True)
            in_tensor, target_tensor = test_dataset[i]
            
            # Resize for faster evaluation (max 512 on longest side, aspect ratio preserved)
            if in_tensor.shape[-1] > 512 or in_tensor.shape[-2] > 512:
                import torch.nn.functional as F
                scale_h = 512 / max(in_tensor.shape[-2], in_tensor.shape[-1])
                new_h = int(in_tensor.shape[-2] * scale_h)
                new_w = int(in_tensor.shape[-1] * scale_h)
                in_tensor = F.interpolate(in_tensor.unsqueeze(0), size=(new_h, new_w), mode='bilinear', align_corners=False).squeeze(0)
                target_tensor = F.interpolate(target_tensor.unsqueeze(0), size=(new_h, new_w), mode='bilinear', align_corners=False).squeeze(0)
                print(f"[{i}] Resized to {(new_h, new_w)} for faster eval", flush=True)
            
            in_tensor = in_tensor.unsqueeze(0)
            target_tensor = target_tensor.unsqueeze(0)

            print(f"[{i}] Running inference for {img_name} (shape: {in_tensor.shape})...", flush=True)
            # Model inference
            try:
                in_device = in_tensor.to(eval_device)
                preds = model(in_device).detach()
                target_tensor = target_tensor.to(eval_device)
                print(f"[{i}] Inference OK", flush=True)
            except RuntimeError as exc:
                print(f"[{i}] Direct inference failed ({exc}). Falling back to CPU", flush=True)
                model = model.to(torch.device('cpu'))
                model.eval()
                lpips_fn = lpips_fn.to(torch.device('cpu'))
                eval_device = torch.device('cpu')
                in_device = in_tensor.to(eval_device)
                preds = model(in_device).detach()
                target_tensor = target_tensor.to(eval_device)

            preds = torch.clamp(preds, 0.0, 1.0)
            
            pred_under = preds[:, 0:3, :, :]
            pred_over = preds[:, 3:6, :, :]
            
            target_under = target_tensor[:, 0:3, :, :]
            target_over = target_tensor[:, 3:6, :, :]
            
            # Table 1: Metrics
            psnr_u = psnr(pred_under, target_under, data_range=1.0).item()
            psnr_o = psnr(pred_over, target_over, data_range=1.0).item()
            
            lp_u = lpips_fn(pred_under, target_under).item()
            lp_o = lpips_fn(pred_over, target_over).item()
            
            results_tab1['under']['psnr'].append(psnr_u)
            results_tab1['under']['lpips'].append(lp_u)
            results_tab1['over']['psnr'].append(psnr_o)
            results_tab1['over']['lpips'].append(lp_o)
            
            # Prepare images for HDR reconstruction
            def to_uint8(tensor):
                return (tensor.squeeze(0).permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)[:,:,::-1] # RGB -> BGR for cv2
            
            bgr_in = to_uint8(in_tensor)
            bgr_under = to_uint8(pred_under)
            bgr_over = to_uint8(pred_over)
            
            # EXIF
            exif = test_dataset._get_exif(paths['input'])
            base_time = exif.get('ExposureTime', 1/200)
            # Assuming EV differences are -2.7 and +2.7, we can compute actual exposure times 
            # EV = log2(f^2 / t) => shift of 2.7 means t changes by factor of 2^2.7
            t_under = base_time / (2 ** 2.7)
            t_over = base_time * (2 ** 2.7)
            
            times = [t_under, base_time, t_over]
            images = [bgr_under, bgr_in, bgr_over]
            t_bgr_under = to_uint8(target_under)
            t_bgr_over = to_uint8(target_over)
            
            # HDR Construct NEW
            hdr_new = construct_hdr_debevec(images, times)
            dr_new = measure_ev_range(hdr_new)
            
            # Need to get original HDR from the HDR images directory
            # img_name is eg. 'C40'. We want an absolute or relative path to data/HDREye/images/HDR/C40_HDR.hdr
            # Lets construct the path using the known structure
            base_data_dir = os.path.abspath(os.path.join(args.test_dir, "..")) # usually points to data/HDREye/images
            original_hdr_path = os.path.join(base_data_dir, "HDR", f"{img_name}_HDR.hdr")
            
            if os.path.exists(original_hdr_path):
                hdr_orig = cv2.imread(original_hdr_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
                dr_orig = measure_ev_range(hdr_orig)
            else:
                # If we don't have the original HDR exactly named, we'll try building it from target images just for comparison
                # or set 0.0
                hdr_orig = construct_hdr_debevec([t_bgr_under, bgr_in, t_bgr_over], times)
                dr_orig = measure_ev_range(hdr_orig)
            
            results_tab2.append((img_name, dr_orig, dr_new))
            
            print(f"[{i}] Saving visualization for {img_name}...", flush=True)
            # Save image montage using PIL with labels (faster, no GUI needed)
            try:
                from PIL import Image as PILImage
                from PIL import ImageDraw, ImageFont
                
                # Create horizontal montage: Input | Target Under | Pred Under
                vis_uint8 = np.hstack([
                    bgr_in[:,:,::-1],
                    to_uint8(target_under)[:,:,::-1],
                    bgr_under[:,:,::-1]
                ])
                
                img = PILImage.fromarray(vis_uint8)
                draw = ImageDraw.Draw(img)
                
                # Add labels at top of each column
                h, w = bgr_in.shape[:2]
                text_y = 10
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except:
                    font = ImageFont.load_default()
                
                # White text with black background for contrast
                labels = ["Input (0 EV)", "Target Under (-2.7 EV)", "Pred Under"]
                for idx, label in enumerate(labels):
                    x = idx * w + 15
                    draw.text((x, text_y), label, fill=(255, 255, 255), font=font)
                
                # Add image name at bottom
                draw.text((15, vis_uint8.shape[0] - 30), f"{img_name}", fill=(255, 255, 255), font=font)
                
                img.save(f"results/images/{img_name}_montage.png")
            except Exception as e:
                print(f"[{i}] Visualization save failed: {e}", flush=True)

    # Create CSV TAB 1
    tab1_path = f"results/tables/tab1_quality_{timestamp}.csv"
    with open(tab1_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Method', 'PSNR', 'LPIPS'])
        mu_psnr_u = np.mean(results_tab1['under']['psnr']) if results_tab1['under']['psnr'] else 0
        mu_lpips_u = np.mean(results_tab1['under']['lpips']) if results_tab1['under']['lpips'] else 0
        mu_psnr_o = np.mean(results_tab1['over']['psnr']) if results_tab1['over']['psnr'] else 0
        mu_lpips_o = np.mean(results_tab1['over']['lpips']) if results_tab1['over']['lpips'] else 0
        writer.writerow(['underexposed', f"{mu_psnr_u:.2f}", f"{mu_lpips_u:.3f}"])
        writer.writerow(['overexposed', f"{mu_psnr_o:.2f}", f"{mu_lpips_o:.3f}"])
        
    # Create CSV TAB 2
    tab2_path = f"results/tables/tab2_dynamic_range_{timestamp}.csv"
    with open(tab2_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Obraz', 'Dynamic Range Original', 'Dynamic Range New'])
        for row in results_tab2:
            writer.writerow([row[0], f"{row[1]:.2f}", f"{row[2]:.2f}"])
            
    print(f"Results saved to {tab1_path} and {tab2_path}")

if __name__ == '__main__':
    main()