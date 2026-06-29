"""
Run this script once to generate the land_cover_data.csv dataset.
Usage: python dataset/generate_dataset.py
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

classes = ['Urban', 'Forest', 'Water', 'Agriculture', 'Barren']
data = []

for cls in classes:
    n_samples = n // len(classes)
    if cls == 'Urban':
        rows = {
            'NDVI': np.random.normal(0.1, 0.05, n_samples),
            'NDWI': np.random.normal(-0.2, 0.05, n_samples),
            'NIR': np.random.normal(0.3, 0.05, n_samples),
            'Red': np.random.normal(0.4, 0.05, n_samples),
            'Green': np.random.normal(0.35, 0.05, n_samples),
            'Blue': np.random.normal(0.3, 0.05, n_samples),
            'SWIR': np.random.normal(0.5, 0.05, n_samples),
            'Elevation': np.random.normal(50, 20, n_samples),
            'Slope': np.random.normal(2, 1, n_samples),
            'class': [cls] * n_samples
        }
    elif cls == 'Forest':
        rows = {
            'NDVI': np.random.normal(0.8, 0.05, n_samples),
            'NDWI': np.random.normal(0.1, 0.05, n_samples),
            'NIR': np.random.normal(0.7, 0.05, n_samples),
            'Red': np.random.normal(0.1, 0.03, n_samples),
            'Green': np.random.normal(0.3, 0.05, n_samples),
            'Blue': np.random.normal(0.1, 0.03, n_samples),
            'SWIR': np.random.normal(0.2, 0.05, n_samples),
            'Elevation': np.random.normal(300, 100, n_samples),
            'Slope': np.random.normal(15, 5, n_samples),
            'class': [cls] * n_samples
        }
    elif cls == 'Water':
        rows = {
            'NDVI': np.random.normal(-0.3, 0.05, n_samples),
            'NDWI': np.random.normal(0.7, 0.05, n_samples),
            'NIR': np.random.normal(0.05, 0.02, n_samples),
            'Red': np.random.normal(0.05, 0.02, n_samples),
            'Green': np.random.normal(0.2, 0.05, n_samples),
            'Blue': np.random.normal(0.4, 0.05, n_samples),
            'SWIR': np.random.normal(0.02, 0.01, n_samples),
            'Elevation': np.random.normal(10, 5, n_samples),
            'Slope': np.random.normal(0.5, 0.2, n_samples),
            'class': [cls] * n_samples
        }
    elif cls == 'Agriculture':
        rows = {
            'NDVI': np.random.normal(0.5, 0.1, n_samples),
            'NDWI': np.random.normal(0.0, 0.05, n_samples),
            'NIR': np.random.normal(0.5, 0.05, n_samples),
            'Red': np.random.normal(0.15, 0.05, n_samples),
            'Green': np.random.normal(0.25, 0.05, n_samples),
            'Blue': np.random.normal(0.1, 0.03, n_samples),
            'SWIR': np.random.normal(0.3, 0.05, n_samples),
            'Elevation': np.random.normal(100, 30, n_samples),
            'Slope': np.random.normal(3, 1, n_samples),
            'class': [cls] * n_samples
        }
    else:  # Barren
        rows = {
            'NDVI': np.random.normal(0.05, 0.03, n_samples),
            'NDWI': np.random.normal(-0.4, 0.05, n_samples),
            'NIR': np.random.normal(0.2, 0.05, n_samples),
            'Red': np.random.normal(0.35, 0.05, n_samples),
            'Green': np.random.normal(0.3, 0.05, n_samples),
            'Blue': np.random.normal(0.25, 0.05, n_samples),
            'SWIR': np.random.normal(0.45, 0.05, n_samples),
            'Elevation': np.random.normal(200, 80, n_samples),
            'Slope': np.random.normal(10, 4, n_samples),
            'class': [cls] * n_samples
        }
    data.append(pd.DataFrame(rows))

df = pd.concat(data, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv('dataset/land_cover_data.csv', index=False)
print(f"Dataset created: {len(df)} rows, columns: {list(df.columns)}")
