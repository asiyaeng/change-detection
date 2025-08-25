import numpy as np
import cv2

def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tif', 'tiff'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image, apply_smoothing=True, kernel_size=3):
    processed = image.copy()
    if apply_smoothing:
        processed = cv2.GaussianBlur(processed, (kernel_size, kernel_size), 0)
    return processed
