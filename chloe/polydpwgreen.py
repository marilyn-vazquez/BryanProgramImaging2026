# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 08:50:07 2026

@author: chloe
"""

# -*- coding: utf-8 -*-
"""
approxpolydp (cnt, epsilon)
Pure OpenCV/Skimage Cilia Extraction & PolyDP Outline Pipeline

This script implements an automated computer vision pipeline designed for scanning 
electron microscopy (SEM) or biological cell images to isolate fine, hair-like 
cilia structures from the main cell body, generate precise vector polygon 
approximations using the Douglas-Peucker algorithm (cv2.approxPolyDP), and 
quantify foreground pixel footprints.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cv2
from skimage import io, filters, exposure
from skimage.util import img_as_float


# =====================================================================
# 1. CLEAN PRE-PROCESSING & CILIA BRIGHTENING
# =====================================================================

def preprocess_single(image_input, sigma=1.0):
    """
    Preprocesses a raw microscope image by handling format types, cropping metadata bars, 
    smoothing noise via Gaussian filtering, and normalizing intensity.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        The file path to the target image or an already loaded image array.
    sigma : float, optional
        The standard deviation for the Gaussian kernel used in smoothing. Default is 1.0.

    Returns:
    --------
    numpy.ndarray
        A floating-point grayscale image array with normalized intensity and enhanced contrast.
    """
    # Load image from disk if path provided, or cast directly to float array if matrix
    if isinstance(image_input, (str, Path)):
        img = img_as_float(io.imread(image_input, as_gray=True))
    else:
        img = img_as_float(image_input)
        
    # Crop out the lower 300 pixels containing microscope settings/metadata bars
    img_cropped = img[:-300, :]
   
    # Apply a Gaussian filter to suppress high-frequency acquisition noise while preserving edges
    img_smoothed = filters.gaussian(img_cropped, sigma=sigma)
    
    # Enhance local contrast by stretching intensity range between 2nd and 98th percentiles
    p2, p98 = np.percentile(img_smoothed, (2, 98))
    img_enhanced = exposure.rescale_intensity(img_smoothed, in_range=(p2, p98))
    
    return img_enhanced


# =====================================================================
# 2. MORPHOLOGICAL CELL BODY REMOVAL & POLYGON APPROXIMATION
# =====================================================================

def process_and_isolate_contours(
    image_input,
    reference_path=None,
    sigma=1.0,
    epsilon_factor=0.0008,  
    show_plots=True
):
    """
    Executes the primary image processing pipeline:
      1. Normalizes and optionally matches histograms against a reference image.
      2. Thresholds image data using Otsu's method.
      3. Applies morphological openings and dilations to isolate thin cilia from the thick cell body.
      4. Tracks features and applies Douglas-Peucker polygon approximation (approxPolyDP).
      5. Plots stages and compiles a quantitative binary mask.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        Target sample image to analyze.
    reference_path : str or pathlib.Path, optional
        Path to a reference image for histogram matching standardization. Default is None.
    sigma : float, optional
        Gaussian blur smoothing factor. Default is 1.0.
    epsilon_factor : float, optional
        Approximation accuracy factor proportional to contour perimeter for approxPolyDP. Default is 0.0008.
    show_plots : bool, optional
        If True, displays matplotlib plots of the processing stages. Default is True.

    Returns:
    --------
    tuple (numpy.ndarray, int)
        - contour_mask: Binary matrix containing the final vectorized outline mask.
        - int: Total count of active foreground pixels belonging to the outlines.
    """
    # Step 1: Preprocess the primary input image
    img_ready = preprocess_single(image_input, sigma=sigma)
    
    # Optional: Match histograms with a designated reference control image for consistency
    if reference_path and Path(image_input) != Path(reference_path):
        ref_ready = preprocess_single(reference_path, sigma=sigma)
        img_ready = exposure.match_histograms(img_ready, ref_ready)

    # Step 2: Scale floating-point image ([0.0, 1.0]) to 8-bit integer format ([0, 255]) for OpenCV compatibility
    img_u8 = (img_ready * 255).astype(np.uint8)

    # Step 3: Compute Otsu's thresholding with pixel inversion to highlight cellular structures against backgrounds
    _, otsu_inverted = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours_ready = cv2.bitwise_not(otsu_inverted)

    # Step 4: Separate the bulky cell body from fine cilia using Morphological Opening
    # An elliptical structuring element (25x25) erosion-then-dilation removes thin extensions, keeping only the bulk mass
    body_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    cell_body_mask = cv2.morphologyEx(contours_ready, cv2.MORPH_OPEN, body_kernel)

    # Dilate the isolated body mask slightly to wipe out anchor boundary bases and surface artifacts
    dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cell_body_dilated = cv2.dilate(cell_body_mask, dilation_kernel, iterations=1)

    # Subtract the dilated body mass from total structures to isolate just the protruding cilia
    cilia_only_binary = cv2.subtract(contours_ready, cell_body_dilated)

    # Step 5: Extract external contours from the isolated cilia binary map
    contours, _ = cv2.findContours(cilia_only_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    approx_contours = []
    if contours:
        # Filter out micro-noise particles by setting a minimum area threshold (> 10 pixels)
        valid_contours = [c for c in contours if cv2.contourArea(c) > 10]
        for c in valid_contours:
            # Calculate arc length (perimeter) for Douglas-Peucker epsilon scaling
            perimeter = cv2.arcLength(c, True)
            epsilon = epsilon_factor * perimeter
            # Simplify contour geometry into polygon vertices using cv2.approxPolyDP
            approx = cv2.approxPolyDP(c, epsilon, True)
            approx_contours.append(approx)

    # Step 6: Initialize a blank black RGB canvas to draw vivid green overlays strictly on isolated cilia
    overlay_img = np.zeros((*img_u8.shape, 3), dtype=np.uint8)
    
    if approx_contours:
        # Draw high-visibility green vector outlines (RGB: 0, 255, 0; thickness: 2 pixels)
        cv2.drawContours(overlay_img, approx_contours, -1, (0, 255, 0), thickness=2)

    # Render intermediate stages using Matplotlib for visual quality control
    if show_plots:
        stages = {
            "Brightened & Smoothed": img_ready,
            "Isolated Cilia Map": cilia_only_binary / 255.0,
            "Green Outlines on Isolated Cilia": overlay_img
        }
        n_steps = len(stages)
        fig, axes = plt.subplots(1, n_steps, figsize=(3.2 * n_steps, 3.2))
        for ax, (title, img_data) in zip(axes, stages.items()):
            # Handle color maps (RGB matrices vs single-channel grayscale maps)
            cmap = None if "Outlines" in title or len(img_data.shape) == 3 else 'gray'
            ax.imshow(img_data, cmap=cmap)
            ax.set_title(title, fontsize=8)
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    # Create a final structural binary coordinate mask matching the vectorized outlines
    contour_mask = np.zeros_like(img_ready)
    if approx_contours:
        cv2.drawContours(contour_mask, approx_contours, -1, 1, thickness=2)

    return contour_mask, int(np.sum(contour_mask > 0))


# =====================================================================
# 3. EXECUTION BLOCK
# =====================================================================
if __name__ == "__main__":
    # Define file system paths for the target sample image and reference baseline image
    sample_image_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0046.tif"
    reference_image = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"
    
    # Verify file existence before running the pipeline execution
    if Path(sample_image_path).exists():
        cell_mask, fg_pixels = process_and_isolate_contours(
            image_input=sample_image_path,
            reference_path=reference_image,
            sigma=1.0,
            epsilon_factor=0.0008,  
            show_plots=True
        )
        print(f"Pipeline complete! Outline foreground pixels: {fg_pixels}")
    else:
        print(f"File not found at path: {sample_image_path}")