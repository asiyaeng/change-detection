import numpy as np
import cv2
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
import time

def calculate_metrics(before_img, after_img, change_mask):
    start_time = time.time()
    metrics = {}

    metrics['total_pixels'] = change_mask.size
    metrics['changed_pixels'] = np.count_nonzero(change_mask)
    metrics['changed_percentage'] = (metrics['changed_pixels'] / metrics['total_pixels']) * 100

    if len(before_img.shape) == 3:
        before_gray = cv2.cvtColor(before_img, cv2.COLOR_RGB2GRAY)
        after_gray = cv2.cvtColor(after_img, cv2.COLOR_RGB2GRAY)
    else:
        before_gray, after_gray = before_img.copy(), after_img.copy()

    metrics['mean_abs_diff'] = np.mean(np.abs(before_gray.astype(np.float32) - after_gray.astype(np.float32)))

    try:
        metrics['psnr'] = peak_signal_noise_ratio(before_gray, after_gray)
    except:
        metrics['psnr'] = 0.0

    try:
        metrics['ssim'] = structural_similarity(before_gray, after_gray)
    except:
        metrics['ssim'] = 0.0

    hist1 = cv2.calcHist([before_gray], [0], None, [256], [0, 256])
    hist2 = cv2.calcHist([after_gray], [0], None, [256], [0, 256])
    hist1 = cv2.normalize(hist1, hist1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    hist2 = cv2.normalize(hist2, hist2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cum_hist1, cum_hist2 = np.cumsum(hist1), np.cumsum(hist2)
    metrics['emd'] = np.sum(np.abs(cum_hist1 - cum_hist2)) / 256

    metrics['processing_time'] = time.time() - start_time
    return metrics
