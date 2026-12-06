"""Select the same seeded mask component for preparation and inference."""
import cv2
import numpy as np
from PIL import Image

def seeded_component(mask, bbox):
    valid = np.asarray(mask.convert('L')) >= 128
    l, t, r, b = bbox
    if not (0 <= l < r <= mask.width and 0 <= t < b <= mask.height):
        raise ValueError('Seed outside mask')
    _, labels = cv2.connectedComponents(valid.astype(np.uint8), connectivity=8)
    votes = np.bincount(labels[t:b, l:r].ravel())
    votes[0] = 0
    if not votes.max():
        return Image.new('L', mask.size)
    return Image.fromarray(((labels == int(votes.argmax())) * 255).astype(np.uint8))
