import pandas as pd
import numpy as np
import base64
import matplotlib.pyplot as plt
from loading_x_y import load_xy

TRAIN_PATH = "data/Out/processed_data/df_train_convoluted.csv"
TEST_PATH = "data/Out/processed_data/df_test_convoluted.csv"
OUT = "data/Out"
POOL = 5
kern = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])



X_train, y_train, img_shape = load_xy(TRAIN_PATH)
X_test, y_test, _ = load_xy(TEST_PATH)

mean_normal = X_train[y_train == 0].mean(axis=0).reshape(img_shape) * 255
mean_pneu = X_train[y_train == 1].mean(axis=0).reshape(img_shape) * 255
diff = mean_pneu - mean_normal

fig, axes = plt.subplots(1, 4, figsize=(17, 4.5),
                         gridspec_kw={"width_ratios": [0.6, 1, 1, 1]})
ax = axes[0]
ax.imshow(kern, cmap="RdBu_r", vmin=-5, vmax=5)
for (i, j), v in np.ndenumerate(kern):
    ax.text(j, i, str(v), ha="center", va="center", fontsize=14, fontweight="bold")
ax.set_title("3×3 sharpening kernel"); ax.set_xticks([]); ax.set_yticks([])

vmax = max(mean_normal.max(), mean_pneu.max())
for ax, m, title in [(axes[1], mean_normal, f"Mean feature map: Normal (n={(y_train == 0).sum()})"),
                     (axes[2], mean_pneu, f"Mean feature map: Pneumonia (n={(y_train == 1).sum()})")]:
    ax.imshow(m, cmap="gray", vmin=0, vmax=vmax); ax.set_title(title); ax.axis("off")

lim = np.abs(diff).max()
im = axes[3].imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim)
axes[3].set_title("Pneumonia − Normal\n(red = stronger response in pneumonia)")
axes[3].axis("off")
fig.colorbar(im, ax=axes[3], fraction=0.046)
plt.tight_layout(); plt.savefig(f"{OUT}/cnn_mean_feature_maps.png", dpi=200); plt.show()
