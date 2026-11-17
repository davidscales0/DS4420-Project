def max_pool(img, p):
    h, w = (img.shape[0] // p) * p, (img.shape[1] // p) * p
    return img[:h, :w].reshape(h // p, p, w // p, p).max(axis=(1, 3))
