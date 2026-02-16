import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure

class VAELoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.ssim_loss = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        
    def cosine_loss(self, x, y):
        sim = F.cosine_similarity(x, y, dim=1)
        return 1 - sim.mean()
        
    def forward(self, s_feats, t_feats, recon, images):
        loss_cos = self.cosine_loss(s_feats, t_feats)
        loss_mse = self.mse_loss(recon, images)
        loss_ssim = 1 - self.ssim_loss(recon, images)
        
        total = loss_cos + loss_mse + loss_ssim
        
        return total, {
            "loss": total.item(),
            "cos": loss_cos.item(),
            "mse": loss_mse.item(),
            "ssim": loss_ssim.item()
        }
