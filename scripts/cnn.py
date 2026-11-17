import numpy as np
import pandas as pd

def run_cnn(X, W, stride=3):
    k, _ = W.shape
    p, r = X.shape

    q_h = (p - k) // stride + 1
    q_w = (r - k) // stride + 1
    G = np.zeros((q_h, q_w))

    for m in range(q_h):
        for n in range(q_w):
            submatrix = X[m*stride:m*stride+k, n*stride:n*stride+k]
            G[m, n] = np.sum(W * submatrix)
    
    return G