# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 08:50:07 2026

@author: chloe
"""

# -*- coding: utf-8 -*-
"""
approxpolydp (cnt, epsilon)
Preprocessed Image Cell Isolation Pipeline (High-Precision Cilia Polygon Approximation)

This script executes a direct computer vision contour tracking pipeline on biological 
SEM microscope images. It standardizes illumination via histogram matching, handles 
binarization using Otsu's thresholding, and constructs high-fidelity geometric 
polygon approximations to trace cellular surfaces and surface projections.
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
    """
    Handles image input acquisition, strips out lower microscope settings metadata, 
    and applies a Gaussian blur smoothing filter to reduce high-frequency scanner noise.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        File system path pointing to the tif image or an active array matrix.
    sigma : float, optional
        Standard deviation for the Gaussian filter kernel. Default is 1.0.

    Returns:
    --------
    numpy.ndarray
        A floating-point grayscale image array normalized to a [0.0, 1.0] intensity range.
    """
    # Load image data from disk if given a path, otherwise handle directly as array
    if isinstance(image_input, (str, Path)):
        img = img_as_float(io.imread(image_input, as_gray=True))
    else:
        img = img_as_float(image_input)
        
    # Crop out the lower 300 pixels containing microscope measurement bars/text
    img_cropped = img[:-300, :]
   
    # Apply Gaussian smoothing to soften high-frequency sensor noise safely
    img_smoothed = filters.gaussian(img_cropped, sigma=sigma)
    
    return img_smoothed


# =====================================================================
# 2. DIRECT CONTOUR ISOLATION WITH PRECISE APPROXPOLYDP
# =====================================================================

def process_and_isolate_contours(
    image_input,
    reference_path=None,
    sigma=1.0,
    epsilon_factor=0.0008,  # Fine-tuned small factor to capture cilia indentations
    show_plots=True
):
    """
    Applies clean smoothing, Otsu thresholding with inversion, detects 
    valid structural contours, and applies a high-fidelity approxPolyDP 
    to preserve fine crevices and cilia structures.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        Target sample image to process.
    reference_path : str or pathlib.Path, optional
        Path to a control reference image used for histogram matching. Default is None.
    sigma : float, optional
        Gaussian blur smoothing factor. Default is 1.0.
    epsilon_factor : float, optional
        Proportional accuracy multiplier for the Douglas-Peucker algorithm. Default is 0.0008.
    show_plots : bool, optional
        Whether to plot intermediate visual diagnostic steps via Matplotlib. Default is True.

    Returns:
    --------
    tuple (numpy.ndarray, int)
        - contour_mask: Binary matrix containing the filled polygon contour regions.
        - int: Pixel count of the total foreground area enclosed inside the mask.
    """
    # Step 1: Preprocess the input image to smooth and crop artifacts
    img_ready = preprocess_single(image_input, sigma=sigma)
    
    # Optional: Match image histograms against a control reference for batch consistency
    if reference_path and Path(image_input) != Path(reference_path):
        ref_ready = preprocess_single(reference_path, sigma=sigma)
        img_ready = exposure.match_histograms(img_ready, ref_ready)

    # Step 2: Scale floating-point intensity values into standard 8-bit unsigned integers [0, 255]
    img_u8 = (img_ready * 255).astype(np.uint8)

    # Step 3: Apply Otsu's automatic thresholding combined with binary inversion 
    # (isolates dark cell structures onto a bright background)
    _, otsu_inverted = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Step 4: Re-invert polarity temporarily so OpenCV contour tracing functions detect external boundaries properly
    contours_ready = cv2.bitwise_not(otsu_inverted)

    # Step 5: Extract external boundaries and apply precise Douglas-Peucker polygon approximation
    contours, _ = cv2.findContours(contours_ready, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    contour_mask = np.zeros_like(img_ready)
    approx_contours = []
    
    if contours:
        # Filter out tiny pixel noise specks while preserving valid cellular formations (> 30 pixels area)
        valid_contours = [c for c in contours if cv2.contourArea(c) > 30]
        
        for c in valid_contours:
            # Measure geometric contour perimeter to compute dynamic Douglas-Peucker epsilon
            perimeter = cv2.arcLength(c, True)
            epsilon = epsilon_factor * perimeter
            
            # Run cv2.approxPolyDP with closed=True to maintain rigid vertex geometry angles
            approx = cv2.approxPolyDP(c, epsilon, True)
            approx_contours.append(approx)
        
        if approx_contours:
            # Draw the simplified polygon outlines as a solid filled binary mask region
            cv2.drawContours(contour_mask, approx_contours, -1, 1, thickness=cv2.FILLED)

    # Render troubleshooting visual inspection stages using Matplotlib subplots
    if show_plots:
        stages = {
            "Clean Smoothed": img_ready,
            "Structural Outlines (Otsu)": otsu_inverted / 255.0,
            "Precise PolyDP Cilia Contours": contour_mask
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
# 3. EXECUTION BLOCK
# =====================================================================
if __name__ == "__main__":
    # Define file storage directory paths for sample and control files
    sample_image_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0046.tif"
    reference_image = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"
    
    # Confirm file validity before initiating batch processing routines
    if Path(sample_image_path).exists():
        cell_mask, fg_pixels = process_and_isolate_contours(
            image_input=sample_image_path,
            reference_path=reference_image,
            sigma=1.0,
            epsilon_factor=0.00008,  # Fine epsilon factor to balance vertex smoothness and structural depth
            show_plots=True
        )
        print(f"Pipeline complete! Contour foreground pixels: {fg_pixels}")
    else:
        print(f"File not found at path: {sample_image_path}")