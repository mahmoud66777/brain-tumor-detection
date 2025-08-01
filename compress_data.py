import numpy as np

X = np.load("data_X.npy")
y = np.load("data_y.npy")

np.savez("data_compressed.npz", X=X, y=y)
print("✅ Saved 'data_compressed.npz'")
