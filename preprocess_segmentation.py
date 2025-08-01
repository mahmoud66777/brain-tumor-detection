import os, cv2
import numpy as np

data_dir = 'lgg-mri-segmentation/kaggle_3m'
IMG_SIZE = 256
X, Y = [], []

print("🔁 Starting segmentation preprocessing...")

# Loop through all subfolders like TCGA_CS_4941_19960909
for folder in os.listdir(data_dir):
    folder_path = os.path.join(data_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    for filename in os.listdir(folder_path):
        if filename.endswith('.tif') and not filename.endswith('_mask.tif'):
            image_path = os.path.join(folder_path, filename)
            mask_filename = filename.replace('.tif', '_mask.tif')
            mask_path = os.path.join(folder_path, mask_filename)

            if os.path.exists(mask_path):
                img = cv2.imread(image_path)
                msk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

                if img is not None and msk is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
                    msk = cv2.resize(msk, (IMG_SIZE, IMG_SIZE)) / 255.0

                    X.append(img)
                    Y.append(msk)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)[..., np.newaxis]  # Add channel dim for model

np.save("X_seg.npy", X)
np.save("Y_seg.npy", Y)

print(f"✅ Saved {len(X)} image-mask pairs as 'X_seg.npy' and 'Y_seg.npy'")
