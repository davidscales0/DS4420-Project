import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
import base64
import os

# To download the data instead of using the Kaggle website:
#   import kagglehub
#   path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

def data_pull_clean(in_dir, out_dir, state, batch=50):
    # Writes to the CSV every `batch` images instead of holding every image in
    # memory at once (the original version could use 5+ GB and crash the kernel).
    # Safe to rerun: images already in the CSV are skipped.
    directory = Path(in_dir)
    done = set()
    if os.path.exists(out_dir):
        done = set(pd.read_csv(out_dir, usecols=["image_name"])["image_name"])

    filenames = sorted(f.name for f in directory.iterdir() if f.is_file())
    rows = []
    for filename in filenames:
        if filename == ".DS_Store" or filename in done:
            continue
        img = Image.open(directory / filename).convert("L")
        img = img.resize((800, 1200))
        matrix = np.array(img, dtype=np.uint8)
        rows.append({
            "image_name": filename,
            "width": matrix.shape[1],
            "height": matrix.shape[0],
            "state": state,
            "matrix": base64.b64encode(matrix.tobytes()).decode("ascii"),
        })
        print(f"{filename} done")
        if len(rows) == batch:
            pd.DataFrame(rows).to_csv(out_dir, mode="a", header=not os.path.exists(out_dir), index=False)
            rows = []
    if rows:
        pd.DataFrame(rows).to_csv(out_dir, mode="a", header=not os.path.exists(out_dir), index=False)
