# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 15:17:07 2026

@author: chloe
"""

# -*- coding: utf-8 -*-
"""
Preprocessed Image Cilia Isolation Pipeline & Gated Directional Gabor Filter Bank

Processes two separate folders (Control vs. Microgravity) inside a parent directory,
swaps the group labels to correct the inverted folder labeling, computes per-image statistics, 
generates box plots where each point represents an image average, and saves individual Gabor 
filter pictures and a master summary dataframe table.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from skimage import exposure, filters, io
from skimage.filters import gabor
from skimage.util import img_as_float


def compute_biological_gabor_parameters(
    target_width_um=0.25, target_length_um=7.5, pixel_scale_um_per_px=0.05
):
    """Computes biologically-tuned Gabor parameters with a safety floor for gamma."""
    lambd = target_width_um / pixel_scale_um_per_px
    sigma = max(lambd * 0.8, 2.0)

    width_px = target_width_um / pixel_scale_um_per_px
    length_px = target_length_um / pixel_scale_um_per_px
    raw_gamma = width_px / length_px
    gamma = max(raw_gamma, 0.15)  # Prevents convolution shape crashes

    print(
        f"\n--- Biologically-Tuned Gabor Parameters (Scale: {pixel_scale_um_per_px} µm/px) ---"
    )
    print(f"Calculated Wavelength (lambd) : {lambd:.2f} pixels")
    print(f"Calculated Sigma (sigma)      : {sigma:.2f} pixels")
    print(f"Calculated Elongation (gamma) : {gamma:.4f}")
    print(
        "-----------------------------------------------------------------------------\n"
    )

    return {"lambd": float(lambd), "sigma": float(sigma), "gamma": float(gamma)}


def preprocess_single(img_input, sigma=0.5, clip_limit=0.015):
    """Loads, crops, smooths, and enhances local contrast of a microscopy image."""
    raw_img = (
        io.imread(img_input, as_gray=True)
        if isinstance(img_input, (str, Path))
        else img_input
    )
    img_float = img_as_float(raw_img)

    # Crop out the SEM metadata and scale bar region located at the bottom (last 296 pixels)
    cropped_img = img_float[:-296, :]

    # Apply light Gaussian smoothing to suppress high-frequency sensor noise
    smoothed = filters.gaussian(cropped_img, sigma=sigma)

    # Enhance local contrast using Adaptive Histogram Equalization (CLAHE)
    return exposure.equalize_adapthist(
        smoothed, kernel_size=256, clip_limit=clip_limit
    )


def extract_gabor_summary_layer(
    image_input, reference_path=None, lambd=16.0, sigma=5.0, gamma=0.2
):
    """Applies Gabor filter bank, computes active-pixel summary layer & statistics."""
    img_ready = preprocess_single(image_input, sigma=0.5, clip_limit=0.015)
    if reference_path and Path(reference_path).exists():
        ref_ready = preprocess_single(reference_path, sigma=0.5, clip_limit=0.015)
        img_ready = exposure.match_histograms(img_ready, ref_ready)

    frequency = 1.0 / lambd
    sigma_x = sigma
    sigma_y = sigma / gamma

    angles = np.linspace(0, np.pi, 16, endpoint=False)
    responses = []

    for theta in angles:
        g_real, g_imag = gabor(
            img_ready,
            frequency=frequency,
            theta=theta,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
        )
        g_response = np.abs(g_real) + np.abs(g_imag)
        g_response = exposure.rescale_intensity(g_response, out_range=(0, 1))
        g_response[g_response < 0.45] = 0
        responses.append(g_response)

    stacked_responses = np.stack(responses, axis=0)
    summary_layer = np.max(stacked_responses, axis=0)

    # Compute summary statistics ONLY on active (non-zero) cilia pixels
    flat_pixels = summary_layer.ravel()
    active_pixels = flat_pixels[flat_pixels > 0]

    if len(active_pixels) > 0:
        stat_min = float(np.min(active_pixels))
        stat_max = float(np.max(active_pixels))
        stat_mean = float(np.mean(active_pixels))
        stat_std = float(np.std(active_pixels, ddof=1)) if len(active_pixels) > 1 else 0.0
        stat_median = float(np.median(active_pixels))
        q75, q25 = np.percentile(active_pixels, [75, 25])
        stat_iqr = float(q75 - q25)
    else:
        stat_min = stat_max = stat_mean = stat_std = stat_median = stat_iqr = 0.0

    return {
        "summary_layer": summary_layer,
        "min": stat_min,
        "max": stat_max,
        "mean": stat_mean,
        "std": stat_std,
        "median": stat_median,
        "iqr": stat_iqr,
    }


def process_split_folders(
    base_dir, 
    ref_path, 
    bio_params, 
    output_dir
):
    """Scans separate subfolders and applies swapped labels (Control folder -> Microgravity, Microgravity folder -> Control Gravity)."""
    base_path = Path(base_dir)
    out_dir = Path(output_dir)
    image_records = []

    # Define path mappings where folder names are mapped to their true corrected experimental labels
    folder_mapping = {
        "Control": "Microgravity",        # Folder named 'Control' actually contains Microgravity images
        "Microgravity": "Control Gravity" # Folder named 'Microgravity' actually contains Control images
    }

    for subfolder_name, corrected_label in folder_mapping.items():
        subfolder_path = base_path / subfolder_name
        if not subfolder_path.exists():
            print(f"Warning: Expected subfolder not found: {subfolder_path}")
            continue

        image_files = list(subfolder_path.glob("*.tif")) + list(subfolder_path.glob("*.tiff"))
        print(f"\nScanning folder '{subfolder_name}' -> Assigning label: '{corrected_label}' ({len(image_files)} images found)")

        group_out_dir = out_dir / corrected_label
        group_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in image_files:
            # Extract Gabor metrics and feature image
            results = extract_gabor_summary_layer(
                img_path,
                reference_path=ref_path,
                lambd=bio_params["lambd"],
                sigma=bio_params["sigma"],
                gamma=bio_params["gamma"],
            )

            # Save absolute value picture from Gabor filter for this specific image
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(results["summary_layer"], cmap="gray")
            ax.set_title(f"{corrected_label} - {img_path.stem}", fontsize=10)
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(group_out_dir / f"{img_path.stem}_gabor_summary.png", dpi=300)
            plt.close(fig)

            # Append row corresponding to this specific image
            image_records.append({
                "image_id": img_path.name,
                "class": corrected_label,
                "mean": results["mean"],
                "median": results["median"],
                "sd": results["std"],
                "min": results["min"],
                "max": results["max"],
                "iqr": results["iqr"]
            })

    return pd.DataFrame(image_records)


def compare_experimental_groups(df_combined, label1="Control Gravity", label2="Microgravity"):
    """Performs Welch's t-test on image-level means and renders comparative box plots and distributions."""
    print(f"\n=====================================================================")
    print(f" STATISTICAL COMPARISON (IMAGE-LEVEL): {label1} vs {label2}")
    print(f"=====================================================================")

    group1_means = df_combined[df_combined["class"] == label1]["mean"].values
    group2_means = df_combined[df_combined["class"] == label2]["mean"].values

    if len(group1_means) == 0 or len(group2_means) == 0:
        print("Error: One or both groups contain no data samples. Check your folder structure.")
        return

    t_stat, p_val = stats.ttest_ind(
        group1_means, group2_means, equal_var=False
    )

    print(
        f"[{label1}] Image Count: {len(group1_means)} | Mean of Means: {np.mean(group1_means):.4f} | Std: {np.std(group1_means, ddof=1):.4f}"
    )
    print(
        f"[{label2}] Image Count: {len(group2_means)} | Mean of Means: {np.mean(group2_means):.4f} | Std: {np.std(group2_means, ddof=1):.4f}"
    )
    print(f"Welch's t-test Statistic : {t_stat:.4f}")
    print(f"p-value                  : {p_val:.4e}")
    if p_val < 0.05:
        print(
            "Result: Statistically significant difference detected between groups (p < 0.05)."
        )
    else:
        print(
            "Result: No statistically significant difference detected (p >= 0.05)."
        )
    print(f"=====================================================================\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Box plot where each point represents the average for an image
    bp = axes[0].boxplot(
        [group1_means, group2_means],
        patch_artist=True,
        boxprops=dict(facecolor="lightblue", color="black"),
        medianprops=dict(color="red", linewidth=2),
    )
    
    # Overlay individual image data points onto the box plot
    for i, data in enumerate([group1_means, group2_means], start=1):
        x = np.random.normal(i, 0.04, size=len(data))
        axes[0].plot(x, data, 'ko', alpha=0.6, markersize=5)

    axes[0].set_xticklabels([label1, label2])
    axes[0].set_title("Per-Image Mean Intensity Comparison (Box Plot)", fontsize=11)
    axes[0].set_ylabel("Mean Gabor Response Intensity (per image)", fontsize=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].hist(
        group1_means,
        bins=min(15, len(group1_means)),
        density=True,
        alpha=0.5,
        label=label1,
        color="blue",
    )
    axes[1].hist(
        group2_means,
        bins=min(15, len(group2_means)),
        density=True,
        alpha=0.5,
        label=label2,
        color="orange",
    )
    axes[1].set_title("Distribution of Image-Level Mean Intensities", fontsize=11)
    axes[1].set_xlabel("Mean Intensity", fontsize=10)
    axes[1].set_ylabel("Density", fontsize=10)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


# =====================================================================
# EXECUTION BLOCK
# =====================================================================

if __name__ == "__main__":
    bio_params = compute_biological_gabor_parameters(
        target_width_um=0.25, target_length_um=7.5, pixel_scale_um_per_px=0.05
    )

    # Point to the parent directory containing the split subfolders (Control / Microgravity)
    images_base_dir = r"C:\Users\chloe\Downloads\IMGFORCODE2"
    ref_path = r"C:\Users\chloe\Images\control_stub1_3-2-26_0004.tif"
    output_results_dir = r"C:\Users\chloe\Images\Pipeline_Output"

    control_label = "Control Gravity"
    microg_label = "Microgravity"

    # Process files from split subfolders with inverted label mapping
    df_combined = pd.DataFrame()
    if Path(images_base_dir).exists():
        df_combined = process_split_folders(
            base_dir=images_base_dir,
            ref_path=ref_path,
            bio_params=bio_params,
            output_dir=output_results_dir
        )
    else:
        print(f"Base images folder not found at path: {images_base_dir}")

    # Save and evaluate if data was successfully parsed
    if not df_combined.empty:
        csv_output_path = Path(output_results_dir) / "cilia_gabor_image_summary_table.csv"
        Path(output_results_dir).mkdir(parents=True, exist_ok=True)
        df_combined.to_csv(csv_output_path, index=False)
        print(f"\nSuccessfully saved summary dataframe table to: {csv_output_path}")

        compare_experimental_groups(
            df_combined,
            label1=control_label,
            label2=microg_label,
        )
    else:
        print("\nNo matching image files found or table is empty. Verify your folder path.")