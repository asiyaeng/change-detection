import streamlit as st
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from change_detection import detect_changes
from metrics import calculate_metrics
from utils import preprocess_image, allowed_file

# Page config
st.set_page_config(
    page_title="Remote Sensing Change Detection",
    page_icon="🛰️",
    layout="wide"
)

# Title
st.title("AI-Driven Change Detection for Remote Sensing")
st.markdown("""
This application performs change detection between two remote sensing images (before and after).
Upload your images, select processing options, and visualize the detected changes.
""")

# Sidebar options
st.sidebar.header("Processing Options")

detection_method = st.sidebar.selectbox(
    "Change Detection Method", 
    ["Image Differencing", "Normalized Difference", "Change Vector Analysis (CVA)"]
)

threshold = st.sidebar.slider(
    "Change Detection Threshold", 
    min_value=0.0, max_value=1.0, value=0.15, step=0.01
)

apply_smoothing = st.sidebar.checkbox("Apply Smoothing", value=True)
smoothing_kernel = st.sidebar.slider("Smoothing Kernel Size", 1, 15, 3, 2)
if smoothing_kernel % 2 == 0:
    smoothing_kernel += 1

change_color = st.sidebar.color_picker("Change Highlight Color", "#FF0000")

# Upload images
col1, col2 = st.columns(2)

with col1:
    st.subheader("Before Image")
    before_file = st.file_uploader("Upload before image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    before_image = None
    if before_file is not None and allowed_file(before_file.name):
        before_image_pil = Image.open(before_file).convert('RGB')
        before_image = np.array(before_image_pil)
        st.image(before_image_pil, caption="Before Image", use_column_width=True)

with col2:
    st.subheader("After Image")
    after_file = st.file_uploader("Upload after image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    after_image = None
    if after_file is not None and allowed_file(after_file.name):
        after_image_pil = Image.open(after_file).convert('RGB')
        after_image = np.array(after_image_pil)
        st.image(after_image_pil, caption="After Image", use_column_width=True)

# Process button
if st.button("Detect Changes", disabled=(before_image is None or after_image is None)):
    if before_image is None or after_image is None:
        st.error("Please upload both before and after images.")
    elif before_image.shape != after_image.shape:
        st.error("Images must have the same dimensions.")
    else:
        with st.spinner("Processing images..."):
            before_processed = preprocess_image(before_image, apply_smoothing, smoothing_kernel)
            after_processed = preprocess_image(after_image, apply_smoothing, smoothing_kernel)

            change_mask, change_map = detect_changes(
                before_processed, after_processed,
                method=detection_method, threshold=threshold
            )

            metrics = calculate_metrics(before_processed, after_processed, change_mask)

            # Highlight changes
            highlighted_changes = after_image.copy()
            r, g, b = tuple(int(change_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
            for i in range(3):
                highlighted_changes[:,:,i][change_mask == 255] = [r,g,b][i]

            # Display results
            col1, col2, col3 = st.columns(3)
            col1.image(before_image, caption="Before Image", use_column_width=True)
            col2.image(after_image, caption="After Image", use_column_width=True)
            col3.image(highlighted_changes, caption="Detected Changes", use_column_width=True)

            # Change intensity map
            st.subheader("Change Intensity Map")
            fig, ax = plt.subplots(figsize=(10, 8))
            im = ax.imshow(change_map, cmap='viridis')
            ax.set_title('Change Intensity Map')
            fig.colorbar(im, ax=ax, label='Change Intensity')
            st.pyplot(fig)

            # Metrics
            st.subheader("Performance Metrics")
            c1, c2 = st.columns(2)
            c1.metric("Changed Pixels", f"{metrics['changed_pixels']} ({metrics['changed_percentage']:.2f}%)")
            c1.metric("Mean Abs Diff", f"{metrics['mean_abs_diff']:.4f}")
            c1.metric("PSNR", f"{metrics['psnr']:.2f} dB")

            c2.metric("SSIM", f"{metrics['ssim']:.4f}")
            c2.metric("Earth Mover's Distance", f"{metrics['emd']:.4f}")
            c2.metric("Processing Time", f"{metrics['processing_time']:.2f} sec")

            st.info(f"""
            **Change Detection Summary:**
            - Method: {detection_method}
            - Threshold: {threshold}
            - Smoothing: {"Applied" if apply_smoothing else "Not Applied"}
            - Total pixels: {metrics['total_pixels']}
            """)
