# -*- coding: utf-8 -*-
"""
Preprocessed Image Cilia/Cell Isolation Pipeline (Background Closing Method)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cv2
from skimage import io, exposure, filters
from skimage.util import img_as_float
import numba as nb


# =====================================================================
# 1. PRE-PROCESSING FUNCTIONS
# =====================================================================

def preprocess_single(image_input, sigma=0.5, clip_limit=0.015):
    """
    Preprocess a single microscopy image: convert to float, crop 
    the info bar, smooth with Gaussian blur, and apply CLAHE.
    """
    if isinstance(image_input, (str, Path)):
        img = img_as_float(io.imread(image_input, as_gray=True))
    else:
        img = img_as_float(image_input)
        
    # Crop the microscope information bar
    img_cropped = img[:-300, :]
   
    # Apply gaussian blur to reduce noise
    img_smoothed = filters.gaussian(img_cropped, sigma=sigma)
   
    # Apply CLAHE to enhance local contrast
    img_clahe = exposure.equalize_adapthist(img_smoothed, kernel_size=256, clip_limit=clip_limit)
    
    return img_clahe


# =====================================================================
# 2. HELPER & MORPHOLOGY FUNCTIONS
# =====================================================================

def biImg_by_threshold_greater(img, threshold):
    output_img = np.zeros_like(img)
    output_img[img > threshold] = 1.0
    return output_img

@nb.jit()
def erosion(input_np_array, input_list_of_points, minimal_pixel_value=0):
    array_shape = np.shape(input_np_array)
    output_array = np.zeros(array_shape)
    for row in range(array_shape[0]):
        for column in range(array_shape[1]):
            if input_np_array[row, column] == minimal_pixel_value:
                output_array[row, column] = minimal_pixel_value
                continue
            relevant_pixel_values = []
            for point_number in range(len(input_list_of_points)):
                sr = row - input_list_of_points[point_number][1]
                sc = column + input_list_of_points[point_number][0]
                if 0 <= sr < array_shape[0] and 0 <= sc < array_shape[1]:
                    relevant_pixel_values.append(input_np_array[sr, sc])
            output_array[row, column] = min(relevant_pixel_values) if relevant_pixel_values else minimal_pixel_value
    return output_array

@nb.jit()
def dilation(input_np_array, input_list_of_points, maximal_pixel_value=1):
    array_shape = np.shape(input_np_array)
    output_array = np.zeros(array_shape)
    for row in range(array_shape[0]):
        for column in range(array_shape[1]):
            if input_np_array[row, column] == maximal_pixel_value:
                output_array[row, column] = maximal_pixel_value
                continue
            relevant_pixel_values = []
            for point_number in range(len(input_list_of_points)):
                sr = row + input_list_of_points[point_number][1]
                sc = column - input_list_of_points[point_number][0]
                if 0 <= sr < array_shape[0] and 0 <= sc < array_shape[1]:
                    relevant_pixel_values.append(input_np_array[sr, sc])
            output_array[row, column] = max(relevant_pixel_values) if relevant_pixel_values else maximal_pixel_value
    return output_array

def closing(input_np_array, kernel):
    return erosion(dilation(input_np_array, kernel), kernel)

@nb.jit()
def get_rectangle_coordinates(arr):
    shape = np.shape(arr)
    out = []
    or_row, or_col = int(shape[0] / 2), int(shape[1] / 2)
    for r in range(shape[0]):
        for c in range(shape[1]):
            out.append(np.array([or_col - c, or_row - r]))
    return out

def get_square_kernel(size):
    return get_rectangle_coordinates(np.zeros((size, size)))


# =====================================================================
# 3. ISOLATION FUNCTION WITH BACKGROUND CLOSING
# =====================================================================

def process_and_isolate_cell(
    image_input,
    reference_path=None,
    threshold=0.5,
    closing_kernel_size=11,
    sigma=0.5,
    clip_limit=0.015,
    show_plots=True
):
    """
    Applies the full preprocessing pipeline (blur, CLAHE, optional histogram matching)
    followed by background-inverted closing to isolate the cell body.
    """
    # 1. Preprocess image
    img_ready = preprocess_single(image_input, sigma=sigma, clip_limit=clip_limit)
    
    if reference_path and Path(image_input) != Path(reference_path):
        ref_ready = preprocess_single(reference_path, sigma=sigma, clip_limit=clip_limit)
        img_ready = exposure.match_histograms(img_ready, ref_ready)

    stages = {"Preprocessed (CLAHE + Crop)": img_ready}

    # 2. Threshold
    binary_mask = biImg_by_threshold_greater(img_ready, threshold=threshold)
    stages["Thresholded Binary"] = binary_mask

    # 3. Invert binary mask so background becomes 1 and structures become 0
    inverted_background = 1.0 - binary_mask
    stages["Inverted Background"] = inverted_background

    # 4. Apply closing on the background
    kernel = get_square_kernel(size=closing_kernel_size)
    closed_background = closing(inverted_background, kernel)
    stages["Closed Background"] = closed_background

    # 5. Invert back to locate the solid structural envelope
    reinverted_mask = 1.0 - closed_background
    stages["Re-Inverted Mask"] = reinverted_mask

    # 6. Find Contours on the re-inverted layout
    mask_u8 = (reinverted_mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    body_mask = np.zeros_like(img_ready)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(body_mask, [largest_contour], -1, 1, thickness=cv2.FILLED)
    
    stages["Final Isolated Cell Body"] = body_mask

    if show_plots:
        n_steps = len(stages)
        fig, axes = plt.subplots(1, n_steps, figsize=(2.8 * n_steps, 3.5))
        for ax, (title, img_data) in zip(axes, stages.items()):
            ax.imshow(img_data, cmap='gray')
            ax.set_title(title, fontsize=8)
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    return body_mask, int(np.sum(body_mask == 1))


# =====================================================================
# 4. EXECUTION
# =====================================================================
if __name__ == "__main__":
    sample_image_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0046.tif"
    reference_image = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"
    
    if Path(sample_image_path).exists():
        cell_mask, fg_pixels = process_and_isolate_cell(
            image_input=sample_image_path,
            reference_path=reference_image,
            threshold=0.5,             # Adjust if needed after CLAHE scaling
            closing_kernel_size=11,
            sigma=0.5,
            clip_limit=0.015,
            show_plots=True
        )
        print(f"Pipeline executed successfully! Isolated cell pixels: {fg_pixels}")
    else:
        print(f"File not found at path: {sample_image_path}")