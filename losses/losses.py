import torch
import torch.nn as nn
from piq import LPIPS

class PerceptualL1Loss(nn.Module):
    """
    Kombinacja L1 oraz LPIPS (Percepcji).
    L1 zapewnia dokładność piksel po pikselu.
    LPIPS zapewnia dopasowanie na poziomie cech percepcyjnych.
    """
    def __init__(self, lpips_weight=0.1, l1_weight=1.0, device='cpu'):
        super().__init__()
        self.lpips = LPIPS().to(device)
        self.lpips.eval()
        self.l1 = nn.L1Loss()
        self.lpips_weight = lpips_weight
        self.l1_weight = l1_weight
        
    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        # Oblicz LPIPS oddzielnie dla under i over, albo dla całego batcha. 
        # Z założenia tensor ma 6 kanałów. LPIPS bierze 3-kanałowe obrazy (RGB).
        
        pred_under = pred[:, 0:3, :, :]
        pred_over = pred[:, 3:6, :, :]
        target_under = target[:, 0:3, :, :]
        target_over = target[:, 3:6, :, :]
        
        loss_lpips_under = self.lpips(pred_under, target_under)
        loss_lpips_over = self.lpips(pred_over, target_over)
        
        loss_lpips = (loss_lpips_under + loss_lpips_over) / 2.0
        
        return self.l1_weight * loss_l1 + self.lpips_weight * loss_lpips