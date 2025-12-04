
import pandas as pd
from sklearn.datasets import fetch_lfw_pairs
print("mehdi")
# Load dataset
lfw = fetch_lfw_pairs(subset='train', resize=0.5)

# Get data shape
n_pairs, two_images, h, w = lfw.pairs.shape

# Flatten image pairs into single vectors
data = lfw.pairs.reshape(n_pairs, 2 * h * w)

# Create DataFrame
df = pd.DataFrame(data)
df['target'] = lfw.target  # 0=different, 1=same person

print("DataFrame shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())