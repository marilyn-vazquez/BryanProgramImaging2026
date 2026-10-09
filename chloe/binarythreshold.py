# -*- coding: utf-8 -*-
"""
Preprocessed & Thresholded Microscopy Pipeline (No Contour Isolation)

This script loads a microscopy or SEM cell image, crops metadata bars, 
applies Gaussian smoothing, standardizes illumination via histogram matching, 
and produces a pure binary mask using a manual threshold function.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from skimage import io, filters, exposure
from skimage.util import img_as_float


# =====================================================================
# 1. CLEAN PRE-PROCESSING (GAUSSIAN BLUR)
# =====================================================================

def preprocess_single(image_input, sigma=1.0):
    """
    Loads, crops the metadata info bar, and applies Gaussian smoothing to a microscopy image.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        File system path to the target image or an already loaded image array matrix.
    sigma : float, optional
        Standard deviation for the Gaussian filter smoothing kernel. Default is 1.0.

    Returns:
    --------
    numpy.ndarray
        A floating-point grayscale image array normalized to a [0.0, 1.0] intensity range.
    """
    if isinstance(image_input, (str, Path)):
        img = img_as_float(io.imread(image_input, as_gray=True))
    else:
        img = img_as_float(image_input)
        
    # Crop out the lower 300 pixels containing microscope measurement bars and text
    img_cropped = img[:-300, :]
   
    # Apply a Gaussian filter to suppress high-frequency sensor noise safely
    img_smoothed = filters.gaussian(img_cropped, sigma=sigma)
    
    return img_smoothed


# =====================================================================
# 2. THRESHOLD & PIPELINE EXECUTION
# =====================================================================

def biImg_by_threshold_greater(img, threshold):
    """
    Converts a floating-point grayscale image into a binary matrix using a manual threshold. 
    Pixels strictly greater than the threshold become 1.0 (white); all others become 0.0 (black).

    Parameters:
    -----------
    img : numpy.ndarray
        Input floating-point image matrix.
    threshold : float
        Intensity cutoff value separating foreground features from background.

    Returns:
    --------
    numpy.ndarray
        A binary matrix containing explicit 1.0 and 0.0 values.
    """
    output_img = np.zeros_like(img)
    output_img[img > threshold] = 1.0
    return output_img


def process_and_threshold(
    image_input,
    reference_path=None,
    threshold=0.5,
    sigma=1.0,
    show_plots=True
):
    """
    Preprocesses the image, standardizes illumination via histogram matching, applies manual 
    threshold binarization, and returns the binary threshold map.

    Parameters:
    -----------
    image_input : str, pathlib.Path, or numpy.ndarray
        The sample image to be processed.
    reference_path : str or pathlib.Path, optional
        Path to a control reference image used for histogram matching standardization. Default is None.
    threshold : float, optional
        Intensity cutoff value for binarization. Default is 0.5.
    sigma : float, optional
        Gaussian smoothing noise parameter. Default is 1.0.
    show_plots : bool, optional
        Whether to generate and display diagnostic comparison plots via Matplotlib. Default is True.

    Returns:
    --------
    tuple (numpy.ndarray, int)
        - binary_mask: Binary matrix of thresholded pixels.
        - int: Total count of active foreground pixels.
    """
    # Step 1: Preprocess the primary sample image
    img_ready = preprocess_single(image_input, sigma=sigma)
    
    # Optional: Match histograms against a designated control reference image for batch consistency
    if reference_path and Path(image_input) != Path(reference_path):
        ref_ready = preprocess_single(reference_path, sigma=sigma)
        img_ready = exposure.match_histograms(img_ready, ref_ready)

    # Step 2: Apply the manual threshold function to convert the image into a binary matrix
    binary_mask = biImg_by_threshold_greater(img_ready, threshold=threshold)

    # Step 3: Render two-stage diagnostic plots (Clean Smoothed & Thresholded Binary)
    if show_plots:
        stages = {
            "Clean Smoothed": img_ready,
            "Thresholded Binary": binary_mask
        }
        n_steps = len(stages)
        fig, axes = plt.subplots(1, n_steps, figsize=(3.8 * n_steps, 3.8))
        for ax, (title, img_data) in zip(axes, stages.items()):
            ax.imshow(img_data, cmap='gray')
            ax.set_title(title, fontsize=10)
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    return binary_mask, int(np.sum(binary_mask == 1))


# =====================================================================
# 3. EXECUTION BLOCK
# =====================================================================
if __name__ == "__main__":
    # Define file storage paths for the sample image and control reference image on the local filesystem
    sample_image_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0046.tif"
    reference_image = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"
    
    # Confirm file validity before initiating the analysis routine
    if Path(sample_image_path).exists():
        binary_mask, fg_pixels = process_and_threshold(
            image_input=sample_image_path,
            reference_path=reference_image,
            threshold=0.5,
            sigma=1.0,
            show_plots=True
        )
        print(f"Pipeline complete! Thresholded foreground pixels: {fg_pixels}")
    else:
        print(f"File not found at path: {sample_image_path}")