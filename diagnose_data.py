#!/usr/bin/env python3
"""
Diagnostic script to check training data quality
"""
import numpy as np
import cv2
import os
from PIL import Image

print("🔍 DIAGNOSING TRAINING DATA ISSUES")
print("=" * 50)

# Check classification data
print("\n📊 CLASSIFICATION DATA:")
if os.path.exists('data_compressed.npz'):
    data = np.load('data_compressed.npz')
    X, y = data['X'], data['y']
    print(f"Shape: X{X.shape}, y{y.shape}")
    print(f"Classes: {np.unique(y)} (0=no tumor, 1=tumor)")
    print(f"Distribution: no={np.sum(y==0)}, yes={np.sum(y==1)}")
    
    # Check a few tumor samples
    tumor_indices = np.where(y == 1)[0][:5]
    print(f"\nSample tumor images (class=1) pixel ranges:")
    for i, idx in enumerate(tumor_indices):
        img = X[idx]
        print(f"  Tumor {i+1}: min={img.min():.3f}, max={img.max():.3f}, mean={img.mean():.3f}")

print("\n🧠 SEGMENTATION DATA:")
if os.path.exists('X_seg.npy') and os.path.exists('Y_seg.npy'):
    X_seg = np.load('X_seg.npy')
    Y_seg = np.load('Y_seg.npy')
    print(f"Shape: X{X_seg.shape}, Y{Y_seg.shape}")
    
    # Check mask quality
    mask_stats = []
    for i in range(min(100, len(Y_seg))):
        mask = Y_seg[i, :, :, 0]
        non_zero_pixels = np.sum(mask > 0.1)
        mask_stats.append(non_zero_pixels)
    
    non_empty_masks = np.sum(np.array(mask_stats) > 100)
    print(f"Masks with significant tumor regions: {non_empty_masks}/100")
    print(f"Average tumor pixels per mask: {np.mean(mask_stats):.1f}")

print("\n🔬 DATASET DIRECTORY CHECK:")
if os.path.exists('brain_tumor_dataset'):
    for category in ['no', 'yes']:
        path = os.path.join('brain_tumor_dataset', category)
        if os.path.exists(path):
            files = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"  {category}: {len(files)} images")
            
            # Sample a few images
            for i, filename in enumerate(files[:3]):
                img_path = os.path.join(path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    print(f"    {filename}: {img.shape}, range {img.min()}-{img.max()}")

print("\n💡 RECOMMENDATIONS:")
print("1. Verify tumor images are bright/white regions")
print("2. Check if 'yes' folder actually contains tumor images")
print("3. Increase training epochs to 20-50")
print("4. Use data augmentation")
print("5. Check segmentation masks are properly aligned")
