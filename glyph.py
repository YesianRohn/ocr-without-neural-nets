"""Shared features for synthetic glyphs and segmented candidates."""
import numpy as np
import cv2

cv2.setNumThreads(1)

def unit(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=-1, keepdims=True))

def feature(ink, dense=False):
    """Use a finer grid for large alphabets containing more complex characters."""
    grid = 8 if dense else 6
    n = 4*grid
    h, w = ink.shape
    a = max(4, round(n * min(1, w / (.67*h if dense else .60*h)) ** .65))
    b = max(4, round(n * min(1, 1.13*h / w) ** .65))
    x, y = (5*grid-a)//2, (5*grid-b)//2
    tile = np.zeros((5*grid, 5*grid), 'f')
    tile[y:y+b, x:x+a] = cv2.resize(ink.astype('f'), (a, b), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(tile, (5, 5), .82)
    dx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    p, q = (dx+dy)*.707107, (dx-dy)*.707107
    grad = cv2.merge([dx, -dx, dy, -dy, p, -p, q, -q])
    edges = cv2.resize(np.maximum(grad, 0), (grid, grid), interpolation=cv2.INTER_AREA)
    density = cv2.resize(tile, (grid+4, grid+4), interpolation=cv2.INTER_AREA)
    return np.concatenate((.88*unit(np.sqrt(edges.ravel())), .47497*unit(density.ravel())))
