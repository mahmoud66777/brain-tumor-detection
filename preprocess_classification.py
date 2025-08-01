import os, cv2
import numpy as np
from tqdm import tqdm

DATADIR = 'brain_tumor_dataset'
CATEGORIES = ['no', 'yes']
IMG_SIZE = 224

# Check if dataset directory exists
if not os.path.exists(DATADIR):
    print(f"❌ Error: Dataset directory '{DATADIR}' not found!")
    exit(1)

data = []
total_images = 0

# Count total images first
for category in CATEGORIES:
    path = os.path.join(DATADIR, category)
    if os.path.exists(path):
        total_images += len([f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

print(f"📊 Processing {total_images} images...")

# Process images with progress bar
processed = 0
failed = 0

for category in CATEGORIES:
    path = os.path.join(DATADIR, category)
    if not os.path.exists(path):
        print(f"⚠️  Warning: Category directory '{category}' not found!")
        continue
        
    class_num = CATEGORIES.index(category)
    category_count = 0
    
    for img in tqdm(os.listdir(path), desc=f"Processing {category}", leave=False):
        if not img.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
            
        try:
            img_path = os.path.join(path, img)
            img_array = cv2.imread(img_path)
            
            if img_array is not None:
                img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                data.append([img_resized, class_num])
                processed += 1
                category_count += 1
            else:
                failed += 1
                print(f"⚠️  Failed to read: {img}")
                
        except Exception as e:
            failed += 1
            print(f"⚠️  Error processing {img}: {e}")
    
    print(f"✅ {category}: {category_count} images processed")

if len(data) == 0:
    print("❌ No images were successfully processed!")
    exit(1)

print(f"🔄 Shuffling and normalizing {len(data)} images...")
np.random.shuffle(data)
X, y = zip(*data)
X = np.array(X) / 255.0
y = np.array(y)

print(f"💾 Saving data...")
np.save('data_X.npy', X)
np.save('data_y.npy', y)

print(f"✅ Classification data saved successfully!")
print(f"📈 Total processed: {processed} images")
print(f"❌ Failed: {failed} images")
print(f"📊 Class distribution: no={np.sum(y==0)}, yes={np.sum(y==1)}")
print(f"📁 Output files: data_X.npy ({X.shape}), data_y.npy ({y.shape})")
