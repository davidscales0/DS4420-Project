import pandas as pd
import numpy as np
import base64
from max_pool import max_pool
def load_xy(path):
    X, y = [], []
    for chunk in pd.read_csv(path, chunksize=50):
        for _, row in chunk.iterrows():
            img = np.frombuffer(base64.b64decode(row["matrix"]),
                                dtype=np.uint8).reshape(row["height"], row["width"])

            X.append(max_pool(img, 5).astype(np.float32).ravel() / 255.0)           
            y.append(row["state"])
    return np.stack(X), np.array(y)
