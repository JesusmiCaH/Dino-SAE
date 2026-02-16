import argparse
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.imagenet_loader import get_imagenet_dataset
from data.mit_loader import get_mit_dataset
from models.vae import VAE
from utils.losses import VAELoss
from utils.visualization import plot_reconstruction, plot_loss_curve

def parse_args():
    parser = argparse.ArgumentParser(description="Train VAE model")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--num-workers", type=int, default=8, help="Number of workers for data loading")
    parser.add_argument("--imagenet-path", type=str, default="/workspace/imagenet-mini", help="Path to ImageNet dataset")
    parser.add_argument("--mit-path", type=str, default="/workspace/mit_dataset", help="Path to MIT dataset")
    parser.add_argument("--teacher-checkpoints", type=str, default="dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", help="Path to teacher checkpoint")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=12, help="Number of epochs")
    parser.add_argument("--log-interval", type=int, default=500, help="Log interval (steps)")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--datasets", nargs="+", default=["mit", "imagenet"], choices=["mit", "imagenet"], help="List of datasets to use")
    parser.add_argument("--save-every", type=int, default=5, help="Save checkpoint every N epochs")
    return parser.parse_args()

def train_epoch(model, loader, optimizer, loss_fn, device, epoch, global_step, args, loss_history):
    model.train()
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    
    for images, _ in pbar:
        images = images.to(device)
        # Forward & Loss with Autocast (bf16)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            s_feats, t_feats, recon = model(images)        
            loss, loss_dict = loss_fn(s_feats, t_feats, recon, images)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        global_step += 1
        loss_history.append(loss.item())
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", cos=f"{loss_dict['cos']:.4f}", mse=f"{loss_dict['mse']:.4f}")
        
        if global_step % args.log_interval == 0:
            plot_loss_curve(loss_history, global_step, args.output_dir)
            plot_reconstruction(images, recon, global_step, args.output_dir, device)
            
    return global_step

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- Datasets ---
    loaders = []
    if "mit" in args.datasets:
        print(f"Loading MIT Dataset from {args.mit_path}...")
        mit_train = get_mit_dataset(args.mit_path, split='train')
        mit_loader = DataLoader(mit_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
        loaders.append(("MIT", mit_loader))
        
    if "imagenet" in args.datasets:
        print(f"Loading ImageNet from {args.imagenet_path}...")
        imagenet_train = get_imagenet_dataset(args.imagenet_path, split='train')
        imagenet_loader = DataLoader(imagenet_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
        loaders.append(("ImageNet", imagenet_loader))
        
    if not loaders:
        print("Error: No datasets selected!")
        return

    # --- Model ---
    print("Initializing VAE model...")
    if not os.path.exists(args.teacher_checkpoints):
        print(f"Warning: Teacher checkpoint not found at {args.teacher_checkpoints}. Initializing with random weights.")
        model = VAE(teacher_path=None).to(device)
    else:
        model = VAE(teacher_path=args.teacher_checkpoints).to(device)
    
    # --- Optimizer & Loss ---
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    loss_fn = VAELoss(device)
    
    # --- Training Loop ---
    global_step = 0
    loss_history = []
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        
        for name, loader in loaders:
            print(f"Training on {name}...")
            global_step = train_epoch(model, loader, optimizer, loss_fn, device, epoch, global_step, args, loss_history)
            
        if epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss_history[-1] if loss_history else None,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

    print("Training complete.")

if __name__ == "__main__":
    main()
