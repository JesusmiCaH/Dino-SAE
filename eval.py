import argparse
import torch
from torch.utils.data import DataLoader
from data.imagenet_loader import get_imagenet_dataset
from data.mit_loader import get_mit_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model with configured datasets")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers for data loading")
    parser.add_argument("--imagenet-path", type=str, default="/workspace/imagenet-mini", help="Path to ImageNet dataset")
    parser.add_argument("--mit-path", type=str, default="/workspace/mit_dataset", help="Path to MIT dataset")
    return parser.parse_args()

def main():
    args = parse_args()
    print(f"Initializing evaluation datasets with batch_size={args.batch_size}, num_workers={args.num_workers}...")
    
    # Load ImageNet
    print(f"Loading ImageNet from {args.imagenet_path}...")
    imagenet_val = get_imagenet_dataset(args.imagenet_path, split='val')
    print(f"ImageNet (Val) size: {len(imagenet_val)}")
    
    # Load MIT
    print(f"Loading MIT Dataset from {args.mit_path}...")
    mit_val = get_mit_dataset(args.mit_path, split='val')
    print(f"MIT (Val) size: {len(mit_val)}")
    
    # Create DataLoaders
    # Note: Using args.batch_size and args.num_workers
    
    imagenet_loader = DataLoader(
        imagenet_val, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers
    )
    mit_loader = DataLoader(
        mit_val, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers
    )
    
    # Verify ImageNet
    print("Verifying ImageNet loader...")
    for images, labels in imagenet_loader:
        print(f"ImageNet batch shape: {images.shape}")
        print(f"ImageNet labels shape: {labels.shape}")
        break
        
    # Verify MIT
    print("Verifying MIT loader...")
    for images, labels in mit_loader:
        print(f"MIT batch shape: {images.shape}")
        print(f"MIT labels shape: {labels.shape}")
        break
        
    print("Evaluation setup verification complete.")

if __name__ == "__main__":
    main()
