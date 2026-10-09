# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 08:50:07 2026

@author: chloe
"""

# -*- coding: utf-8 -*-
"""
approxpolydp (cnt,episilon)
Preprocessed Image Cell Isolation Pipeline (Direct Contour Extraction)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cv2
from skimage import io, filters, exposure
from skimage.util import img_as_float


# =====================================================================
# 1. CLEAN PRE-PROCESSING (GAUSSIAN BLUR)
# =====================================================================

def preprocess_single(image_input, sigma=1.0):
    if isinstance(image_input, (str, Path)):
        img = img_as_float(io.imread(image_input, as_gray=True))
    else:
        img = img_as_float(image_input)
        
    # Crop the microscope information bar
    img_cropped = img[:-300, :]
   
    # Apply Gaussian blur to reduce high-frequency noise smoothly
    img_smoothed = filters.gaussian(img_cropped, sigma=sigma)
    
    return img_smoothed


# =====================================================================
# 2. DIRECT CONTOUR ISOLATION
# =====================================================================

def process_and_isolate_contours(
    image_input,
    reference_path=None,
    sigma=1.0,
    show_plots=True
):
    """
    Applies clean smoothing, Otsu thresholding with inversion, detects 
    valid structural contours, and draws them directly onto the output mask.
    """
    # 1. Preprocess image
    img_ready = preprocess_single(image_input, sigma=sigma)
    
    if reference_path and Path(image_input) != Path(reference_path):
        ref_ready = preprocess_single(reference_path, sigma=sigma)
        img_ready = exposure.match_histograms(img_ready, ref_ready)

    # 2. Convert to 8-bit for OpenCV
    img_u8 = (img_ready * 255).astype(np.uint8)

    # 3. Otsu thresholding with inversion (displays black cell/cilia on white background)
    _, otsu_inverted = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 4. Invert polarity back temporarily so OpenCV detects the features correctly
    contours_ready = cv2.bitwise_not(otsu_inverted)

    # 5. Find contours and draw them directly (without convex hull)
    contours, _ = cv2.findContours(contours_ready, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    contour_mask = np.zeros_like(img_ready)
    if contours:
        # Filter out tiny specks, keeping valid cell structures and cilia
        valid_contours = [c for c in contours if cv2.contourArea(c) > 30]
        
        if valid_contours:
            # Draw the actual filtered contours directly as a filled mask
            cv2.drawContours(contour_mask, valid_contours, -1, 1, thickness=cv2.FILLED)

    # Setup plot stages for visual inspection
    if show_plots:
        stages = {
            "Clean Smoothed": img_ready,
            "Structural Outlines (Otsu)": otsu_inverted / 255.0,
            "Extracted Contours": contour_mask
        }
        n_steps = len(stages)
        fig, axes = plt.subplots(1, n_steps, figsize=(3.2 * n_steps, 3.2))
        for ax, (title, img_data) in zip(axes, stages.items()):
            ax.imshow(img_data, cmap='gray')
            ax.set_title(title, fontsize=8)
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    return contour_mask, int(np.sum(contour_mask == 1))


# =====================================================================
# 3. EXECUTION
# =====================================================================
if __name__ == "__main__":
    sample_image_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0046.tif"
    reference_image = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"
    
    if Path(sample_image_path).exists():
        cell_mask, fg_pixels = process_and_isolate_contours(
            image_input=sample_image_path,
            reference_path=reference_image,
            sigma=1.0,
            show_plots=True
        )
        print(f"Pipeline complete! Contour foreground pixels: {fg_pixels}")
    else:
        print(f"File not found at path: {sample_image_path}")