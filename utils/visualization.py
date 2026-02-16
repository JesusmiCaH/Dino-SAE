import os
import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import make_grid

def denormalize(tensor, device):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    return torch.clamp(tensor * std + mean, 0, 1)

def plot_reconstruction(images, recon, step, output_dir, device):
    # Visualize 2 sets of 4 images (Total 8 samples)
    # Grid: 4 rows x 4 columns?
    # User: "2 4x4 grids... GT on the left and recon on the right"
    # Maybe 4 rows: GT, Recon, GT, Recon?
    # Or Left half GT (4x4?), Right half Recon (4x4?) -> 8x4 grid?
    # Let's interpret as:
    # A single image containing:
    # Left: 4x4 grid of Ground Truth
    # Right: 4x4 grid of Reconstruction
    # Total samples needed: 16.
    
    B = images.shape[0]
    n = min(16, B)
    if n < 16:
        # Pad or just use what we have? 
        # User explicitly asked for 4x4.
        pass
        
    images = denormalize(images[:n], device)
    recon = denormalize(recon[:n], device)
    
    # Make 4x4 grid for GT
    gt_grid = make_grid(images, nrow=4, padding=2)
    # Make 4x4 grid for Recon
    recon_grid = make_grid(recon, nrow=4, padding=2)
    
    # Create a white gap between grids
    # height matches grid height, width is arbitrary gap size (e.g., 20 pixels)
    gap_width = 20
    gap = torch.ones(3, gt_grid.shape[1], gap_width).to(device)
    
    # Combine side by side with gap
    # Grids are (C, H, W)
    combined = torch.cat([gt_grid, gap, recon_grid], dim=2) # Concat along Width
    
    plt.figure(figsize=(20, 10))
    plt.imshow(combined.permute(1, 2, 0).cpu().numpy())
    plt.axis('off')
    plt.title(f"Ground Truth (Left) vs Reconstruction (Right) | Step {step}")
    plt.savefig(os.path.join(output_dir, f"recon_vis_step_{step}.png"))
    plt.close()

def plot_loss_curve(history, step, output_dir):
    plt.figure(figsize=(12, 6))
    
    # Original curve (translucent)
    plt.plot(history, alpha=0.3, label='Raw Loss')
    
    # Denoised curve (Moving Average)
    window = max(5, min(len(history) // 10, 50))
    if len(history) >= window:
        smoothed = np.convolve(history, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(history)), smoothed, label='Smoothed', linewidth=2, color='blue')
        
    plt.title('Training Loss Curve')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    # Save to a fixed filename so it overwrites each time
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    plt.close()
