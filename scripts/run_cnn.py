from cnn import run_cnn
import base64
import os
import numpy as np
import pandas as pd

def run_cnn(in_paths, out_path):
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path, usecols=["image_name", "state"])
        done = set(zip(prev["image_name"], prev["state"]))

    count = 0
    for path in in_paths:
        for chunk in pd.read_csv(path, chunksize=50):   # 50 rows in memory at a time
            for _, row in chunk.iterrows():
                if (row["image_name"], row["state"]) in done:
                    continue
                X = np.frombuffer(base64.b64decode(row["matrix"]),
                                dtype=np.uint8).reshape(row["height"], row["width"])
                out = np.clip(run_cnn(X, kern), 0, 255).astype(np.uint8)
                pd.DataFrame([{
                    "image_name": row["image_name"],
                    "width": out.shape[1],
                    "height": out.shape[0],
                    "state": row["state"],
                    "matrix": base64.b64encode(out.tobytes()).decode("ascii"),
                }]).to_csv(out_path, mode="a",
                        header=not os.path.exists(out_path), index=False)
                count += 1
                print(f"{count} done ({row['image_name']})")