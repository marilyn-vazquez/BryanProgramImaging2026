# -*- coding: utf-8 -*-
"""
Preprocessed Image Cilia Isolation Pipeline (Condensed & Documented)

This script implements an automated, streamlined computer vision pipeline 
designed for scanning electron microscopy (SEM) and biological cell imagery. 
It performs image loading, metadata cropping, Gaussian smoothing, CLAHE 
local contrast enhancement, optional reference histogram matching, 
large-scale background subtraction, and threshold binarization to isolate 
delicate cilia structures.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from skimage import io, exposure, filters
from skimage.util import img_as_float


def preprocess_single(img_input, sigma=0.5, clip_limit=0.015):
    """
    Loads, crops, smooths, and enhances local contrast of a microscopy image.

    Parameters:
    -----------
    img_input : str, pathlib.Path, or numpy.ndarray
        File system path to the target image or an already loaded image array.
    sigma : float, optional
        Standard deviation for the Gaussian smoothing kernel. Default is 0.5.
    clip_limit : float, optional
        Contrast clipping threshold limit for CLAHE equalization. Default is 0.015.

    Returns:
    --------
    numpy.ndarray
        A floating-point grayscale image array processed with CLAHE local contrast.
    """
    # Load image as float if path is given, otherwise use array matrix directly; crop scale bar/metadata (bottom 296 pixels)
    img = img_as_float(io.imread(img_input, as_gray=True) if isinstance(img_input, (str, Path)) else img_input)
    
    # Apply Gaussian smoothing to suppress sensor noise, followed by CLAHE for fine edge definition
    smoothed = filters.gaussian(img[:-296, :], sigma=sigma)
    return exposure.equalize_adapthist(smoothed, kernel_size=256, clip_limit=clip_limit)


def process_and_isolate_cilia(image_input, reference_path=None, threshold=0.30, sigma=0.5, clip_limit=0.015, show_plots=True):
    """
    Preprocesses the input image, standardizes illumination via histogram matching, 
    removes large-scale background gradients using heavy blur subtraction, and 
    binarizes the remaining features to isolate cilia.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        The sample image to be processed.
    reference_path : str or pathlib.Path, optional
        Path to a control reference image used for histogram matching standardization. Default is None.
    threshold : float, optional
        Intensity cutoff value for separating cilia features from background. Default is 0.30.
    sigma : float, optional
        Gaussian noise filtering factor. Default is 0.5.
    clip_limit : float, optional
        CLAHE contrast limit. Default is 0.015.
    show_plots : bool, optional
        Whether to render and display diagnostic comparison plots via Matplotlib. Default is True.

    Returns:
    --------
    tuple (numpy.ndarray, int)
        - binary_cilia: Binary matrix tracking isolated cilia features (1.0 for foreground, 0.0 for background).
        - int: Total count of active foreground pixels identified.
    """
    # Step 1: Preprocess the primary sample image
    img_ready = preprocess_single(image_input, sigma, clip_limit)
    
    # Step 2: Standardize illumination profile by matching histograms with a control reference if provided
    if reference_path and Path(reference_path).exists():
        img_ready = exposure.match_histograms(img_ready, preprocess_single(reference_path, sigma, clip_limit))

    # Step 3: Estimate and subtract low-frequency background gradients via heavy Gaussian blur (sigma=15)
    detail_map = img_ready - filters.gaussian(img_ready, sigma=15)

    # Step 4: Convert detail map to a clean binary matrix using pure thresholding
    binary_cilia = np.where(detail_map > threshold, 1.0, 0.0)
    
    # Count total active foreground pixels representing cilia structures
    fg_pixels = int(np.sum(binary_cilia))

    # Step 5: Render troubleshooting side-by-side diagnostic plots using Matplotlib
    if show_plots:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        
        # Left Panel: Clean Smoothed Image
        axes[0].imshow(img_ready, cmap="gray")
        axes[0].set_title("Clean Smoothed", fontsize=10)
        
        # Right Panel: Pure Thresholded Cilia Binary Map
        axes[1].imshow(binary_cilia, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Pure Thresholded Binary", fontsize=10)
        
        for ax in axes: 
            ax.axis("off")
            
        plt.tight_layout()
        plt.show()

    return binary_cilia, fg_pixels


# =====================================================================
# EXECUTION BLOCK
# =====================================================================

if __name__ == "__main__":
    # Define file system paths for the target sample image and control reference image
    sample_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0046.tif"
    ref_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"

    # Confirm file existence prior to executing the processing routine
    if Path(sample_path).exists():
        mask, pixels = process_and_isolate_cilia(
            sample_path, 
            reference_path=ref_path, 
            threshold=0.30
        )
        print(f"Cilia isolation complete! Isolated cilia pixels: {pixels}")
    else:
        print(f"File not found at path: {sample_path}")