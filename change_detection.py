import numpy as np
import cv2

def detect_changes(before_img, after_img, method="Image Differencing", threshold=0.15):
    threshold_value = int(threshold * 255)

    if len(before_img.shape) == 3:
        before_gray = cv2.cvtColor(before_img, cv2.COLOR_RGB2GRAY)
        after_gray = cv2.cvtColor(after_img, cv2.COLOR_RGB2GRAY)
    else:
        before_gray, after_gray = before_img.copy(), after_img.copy()

    if method == "Image Differencing":
        change_map = cv2.absdiff(before_gray, after_gray).astype(np.float32) / 255.0
        change_mask = cv2.threshold(cv2.absdiff(before_gray, after_gray), threshold_value, 255, cv2.THRESH_BINARY)[1]

    elif method == "Normalized Difference":
        epsilon = 1e-10
        sum_img = before_gray.astype(np.float32) + after_gray.astype(np.float32) + epsilon
        change_map = np.abs(before_gray.astype(np.float32) - after_gray.astype(np.float32)) / sum_img
        change_map = (change_map - change_map.min()) / (change_map.max() - change_map.min() + epsilon)
        change_mask = (change_map > threshold).astype(np.uint8) * 255

    elif method == "Change Vector Analysis (CVA)":
        if len(before_img.shape) == 3 and before_img.shape[2] >= 3:
            before_float = before_img.astype(np.float32) / 255.0
            after_float = after_img.astype(np.float32) / 255.0
            change_map = np.sqrt(np.sum((before_float - after_float) ** 2, axis=2)) / np.sqrt(3)
            change_mask = (change_map > threshold).astype(np.uint8) * 255
        else:
            change_map = cv2.absdiff(before_gray, after_gray).astype(np.float32) / 255.0
            change_mask = cv2.threshold(cv2.absdiff(before_gray, after_gray), threshold_value, 255, cv2.THRESH_BINARY)[1]

    # Clean mask
    kernel = np.ones((3, 3), np.uint8)
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel)
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)

    return change_mask, change_map
