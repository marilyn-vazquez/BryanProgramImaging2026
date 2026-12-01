# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 20:56:17 2026

@author: chloe

Control Gravity Cilia Gabor Pipeline with Runtime Profiling Table.
Reads images from the 'Microgravity' subfolder (since folder labels are swapped),
computes Gabor summary layers and active-pixel statistics, assigns label 'Control',
saves outputs, and records step-level and per-image runtimes to CSV tables.
"""

from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import exposure, filters, io
from skimage.filters import gabor
from skimage.util import img_as_float


class RuntimeTracker:
    """Tracks step-level and per-image execution times and exports a summary table."""

    def __init__(self):
        self.step_records = []
        self.image_records = []

    def record_step(self, step_name, elapsed_sec, scope="pipeline", image_id=None, group=None):
        self.step_records.append({
            "scope": scope,
            "step_name": step_name,
            "group": group if group is not None else "N/A",
            "image_id": image_id if image_id is not None else "N/A",
            "elapsed_sec": float(elapsed_sec),
        })

    def record_image_total(self, image_id, group, total_sec, step_breakdown):
        row = {
            "image_id": image_id,
            "group": group,
            "total_image_sec": float(total_sec),
        }
        row.update({f"{k}_sec": float(v) for k, v in step_breakdown.items()})
        self.image_records.append(row)

    def build_summary_dataframe(self):
        df_steps = pd.DataFrame(self.step_records)
        if df_steps.empty:
            return pd.DataFrame(
                columns=[
                    "scope",
                    "step_name",
                    "calls",
                    "total_sec",
                    "avg_sec",
                    "min_sec",
                    "max_sec",
                    "pct_of_tracked_time",
                ]
            )

        summary = (
            df_steps.groupby(["scope", "step_name"], as_index=False)["elapsed_sec"]
            .agg(
                calls="count",
                total_sec="sum",
                avg_sec="mean",
                min_sec="min",
                max_sec="max",
            )
            .sort_values(by="total_sec", ascending=False)
            .reset_index(drop=True)
        )

        total_all = summary["total_sec"].sum()
        summary["pct_of_tracked_time"] = (
            (summary["total_sec"] / total_all * 100.0) if total_all > 0 else 0.0
        )
        return summary

    def save_tables(self, output_dir, prefix="control_gravity"):
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary_df = self.build_summary_dataframe()
        summary_csv = out_path / f"runtime_summary_table_{prefix}.csv"
        summary_df.to_csv(summary_csv, index=False)

        raw_steps_csv = out_path / f"runtime_step_log_{prefix}.csv"
        pd.DataFrame(self.step_records).to_csv(raw_steps_csv, index=False)

        per_img_csv = out_path / f"runtime_per_image_{prefix}.csv"
        pd.DataFrame(self.image_records).to_csv(per_img_csv, index=False)

        return summary_csv, summary_df


def compute_biological_gabor_parameters(
    target_width_um=0.25, target_length_um=7.5, pixel_scale_um_per_px=0.05
):
    """Computes biologically-tuned Gabor parameters with a safety floor for gamma."""
    lambd = target_width_um / pixel_scale_um_per_px
    sigma = max(lambd * 0.8, 2.0)

    width_px = target_width_um / pixel_scale_um_per_px
    length_px = target_length_um / pixel_scale_um_per_px
    raw_gamma = width_px / length_px
    gamma = max(raw_gamma, 0.15)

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


def preprocess_single_timed(
    img_input,
    tracker,
    group_label,
    image_id="reference",
    sigma=0.5,
    clip_limit=0.015,
):
    """Loads, crops, smooths, and CLAHE-enhances an image while timing each substep."""
    t0 = time.perf_counter()
    raw_img = (
        io.imread(img_input, as_gray=True)
        if isinstance(img_input, (str, Path))
        else img_input
    )
    img_float = img_as_float(raw_img)
    cropped_img = img_float[:-296, :]
    t1 = time.perf_counter()
    tracker.record_step(
        "load_and_crop", t1 - t0, scope="per_image", image_id=image_id, group=group_label
    )

    t2 = time.perf_counter()
    smoothed = filters.gaussian(cropped_img, sigma=sigma)
    t3 = time.perf_counter()
    tracker.record_step(
        "gaussian_smoothing",
        t3 - t2,
        scope="per_image",
        image_id=image_id,
        group=group_label,
    )

    t4 = time.perf_counter()
    clahe_img = exposure.equalize_adapthist(
        smoothed, kernel_size=256, clip_limit=clip_limit
    )
    t5 = time.perf_counter()
    tracker.record_step(
        "clahe_contrast", t5 - t4, scope="per_image", image_id=image_id, group=group_label
    )

    return clahe_img, {
        "load_and_crop": t1 - t0,
        "gaussian_smoothing": t3 - t2,
        "clahe_contrast": t5 - t4,
    }


def extract_gabor_summary_layer_timed(
    image_input,
    tracker,
    group_label,
    ref_ready=None,
    lambd=16.0,
    sigma=5.0,
    gamma=0.2,
):
    """Applies Gabor filter bank, computes active-pixel summary layer & stats, and logs timings."""
    img_id = Path(image_input).name if isinstance(image_input, (str, Path)) else "array_img"
    img_start = time.perf_counter()

    img_ready, timings = preprocess_single_timed(
        image_input,
        tracker=tracker,
        group_label=group_label,
        image_id=img_id,
        sigma=0.5,
        clip_limit=0.015,
    )

    t0 = time.perf_counter()
    if ref_ready is not None:
        img_ready = exposure.match_histograms(img_ready, ref_ready)
    t1 = time.perf_counter()
    timings["histogram_matching"] = t1 - t0
    tracker.record_step(
        "histogram_matching",
        t1 - t0,
        scope="per_image",
        image_id=img_id,
        group=group_label,
    )

    t2 = time.perf_counter()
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
    t3 = time.perf_counter()
    timings["gabor_filter_bank"] = t3 - t2
    tracker.record_step(
        "gabor_filter_bank",
        t3 - t2,
        scope="per_image",
        image_id=img_id,
        group=group_label,
    )

    t4 = time.perf_counter()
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
    t5 = time.perf_counter()
    timings["active_pixel_statistics"] = t5 - t4
    tracker.record_step(
        "active_pixel_statistics",
        t5 - t4,
        scope="per_image",
        image_id=img_id,
        group=group_label,
    )

    total_img_time = time.perf_counter() - img_start
    tracker.record_image_total(img_id, group_label, total_img_time, timings)

    return {
        "summary_layer": summary_layer,
        "min": stat_min,
        "max": stat_max,
        "mean": stat_mean,
        "std": stat_std,
        "median": stat_median,
        "iqr": stat_iqr,
        "timings": timings,
    }


def run_class_pipeline(
    base_dir,
    ref_path,
    bio_params,
    output_dir,
    tracker,
    source_subfolder_name=r"Microgravity\Microgravity",
    assigned_label="Control",
):
    """
    Reads images from `base_dir / source_subfolder_name`, runs Gabor feature extraction,
    and assigns `assigned_label` to outputs and records.
    """
    source_path = Path(base_dir) / source_subfolder_name
    out_dir = Path(output_dir) / assigned_label
    out_dir.mkdir(parents=True, exist_ok=True)

    if not source_path.exists():
        print(f"Error: Expected source subfolder not found: {source_path}")
        return pd.DataFrame()

    t_ref_start = time.perf_counter()
    ref_ready = None
    if ref_path and Path(ref_path).exists():
        ref_ready, _ = preprocess_single_timed(
            ref_path,
            tracker=tracker,
            group_label=assigned_label,
            image_id=Path(ref_path).name,
            sigma=0.5,
            clip_limit=0.015,
        )
    tracker.record_step(
        "prepare_reference_image",
        time.perf_counter() - t_ref_start,
        scope="pipeline",
        group=assigned_label,
    )

    image_files = sorted(
        list(source_path.glob("*.tif")) + list(source_path.glob("*.tiff"))
    )
    print(
        f"[{assigned_label.upper()} RUN] Reading from folder '{source_path}' -> "
        f"Assigned Label: '{assigned_label}' ({len(image_files)} images found)"
    )

    records = []
    for img_path in image_files:
        results = extract_gabor_summary_layer_timed(
            img_path,
            tracker=tracker,
            group_label=assigned_label,
            ref_ready=ref_ready,
            lambd=bio_params["lambd"],
            sigma=bio_params["sigma"],
            gamma=bio_params["gamma"],
        )

        t_plot_start = time.perf_counter()
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(results["summary_layer"], cmap="gray")
        ax.set_title(f"{assigned_label} - {img_path.stem}", fontsize=10)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{img_path.stem}_gabor_summary.png", dpi=300)
        plt.close(fig)
        plot_elapsed = time.perf_counter() - t_plot_start
        tracker.record_step(
            "save_gabor_png",
            plot_elapsed,
            scope="per_image",
            image_id=img_path.name,
            group=assigned_label,
        )

        records.append({
            "image_id": img_path.name,
            "source_folder": str(source_path),
            "class": assigned_label,
            "mean": results["mean"],
            "median": results["median"],
            "sd": results["std"],
            "min": results["min"],
            "max": results["max"],
            "iqr": results["iqr"],
            "image_runtime_sec": tracker.image_records[-1]["total_image_sec"],
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    run_start = time.perf_counter()
    tracker = RuntimeTracker()

    images_base_dir = Path(r"C:\Users\chloe.jamieson\Downloads\IMGFORCODE2\IMGFORCODE2")
    ref_path = images_base_dir / "control_stub1_3-2-26_0004.tif"
    output_results_dir = images_base_dir / "Pipeline_Output"

    source_subfolder_name = r"Microgravity\Microgravity"
    assigned_label = "Control"

    t_param_start = time.perf_counter()
    bio_params = compute_biological_gabor_parameters(
        target_width_um=0.25, target_length_um=7.5, pixel_scale_um_per_px=0.05
    )
    tracker.record_step(
        "compute_gabor_parameters",
        time.perf_counter() - t_param_start,
        scope="pipeline",
        group=assigned_label,
    )

    df_control = run_class_pipeline(
        base_dir=images_base_dir,
        ref_path=ref_path,
        bio_params=bio_params,
        output_dir=output_results_dir,
        tracker=tracker,
        source_subfolder_name=source_subfolder_name,
        assigned_label=assigned_label,
    )

    t_csv_start = time.perf_counter()
    output_results_dir.mkdir(parents=True, exist_ok=True)
    if not df_control.empty:
        data_csv = output_results_dir / "cilia_gabor_summary_control_from_microgravity.csv"
        df_control.to_csv(data_csv, index=False)
        print(f"Saved Control feature table to: {data_csv}")
    else:
        print("No images processed; feature CSV not created.")

    tracker.record_step(
        "save_group_feature_csv",
        time.perf_counter() - t_csv_start,
        scope="pipeline",
        group=assigned_label,
    )
    tracker.record_step(
        "full_script_wall_time",
        time.perf_counter() - run_start,
        scope="pipeline",
        group=assigned_label,
    )

    runtime_csv_path, runtime_summary_df = tracker.save_tables(
        output_dir=output_results_dir, prefix="control_from_microgravity"
    )
    print(f"Saved Control runtime table to: {runtime_csv_path}\n")
    print(runtime_summary_df.to_string(index=False))
