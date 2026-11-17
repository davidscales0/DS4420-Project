import kagglehub
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
import base64

#uncomment to download data 
#path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

def data_pull_clean(in_dir, out_dir, state):
    directory = in_dir
    filenames = [f.name for f in directory.iterdir() if f.is_file()]

    df_full = pd.DataFrame()

    rows = []
    for filename in filenames:
        if filename == ".DS_Store":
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

    df_full = pd.DataFrame(rows)
    df_full.to_csv(out_dir, index=False)