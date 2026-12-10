# -*- coding: utf-8 -*-
"""
LineFormer Streamlit App
Chart line data extraction using LineFormer.
Automatic axis detection using ChartDete + OCR.
Output compatible with StarryDigitizer and WebPlotDigitizer formats.
"""

from __future__ import annotations

import sys
import os

# Project root is parent of src/
_src_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_src_dir)

# Add ChartDete submodule to path FIRST (highest priority for custom mmdet models)
sys.path.insert(0, os.path.join(_project_root, 'submodules', 'chartdete'))

# Add lineformer submodule to path
sys.path.insert(0, os.path.join(_project_root, 'submodules', 'lineformer'))

# Import mmdet (uses ChartDete's mmdet which includes custom models like
# CascadeRoIHead_LGF). Wrapped in try/except so the app still boots on
# machines without torch+mmcv-full (e.g. starryai: no GPU, Streamlit-only
# deploy). LineFormer / ChartDete / Scatter tabs then short-circuit via
# _load_models() returning (None, None) and warn the user instead of
# crashing on boot. The "📄 Paper → wpd-auto" tab does not need mmdet.
try:
    import mmdet  # noqa: F401
    from mmdet.models.roi_heads.cascade_roi_head_LGF import CascadeRoIHead_LGF  # noqa: F401
    _MMDET_AVAILABLE = True
    _MMDET_ERROR = None
except Exception as _mmdet_e:  # noqa: BLE001
    _MMDET_AVAILABLE = False
    _MMDET_ERROR = str(_mmdet_e)

# Add src to path for local imports
sys.path.insert(0, _src_dir)

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import hashlib
import copy
import json
import io
import base64
import zipfile
import tarfile
from datetime import datetime

try:
    import plotly.graph_objects as go
    from streamlit_plotly_events import plotly_events
    PLOTLY_EVENTS_AVAILABLE = True
except Exception:  # noqa: BLE001
    PLOTLY_EVENTS_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="FigHarvest",
    page_icon="🌾",
    layout="wide"
)


@st.cache_resource
def load_lineformer_model():
    """Load LineFormer model (cached)."""
    import infer

    # Model weights in models/, config in submodules/lineformer/
    CKPT = os.path.join(_project_root, "models", "iter_3000.pth")
    CONFIG = os.path.join(_project_root, "submodules", "lineformer", "lineformer_swin_t_config.py")
    DEVICE = "cpu"

    infer.load_model(CONFIG, CKPT, DEVICE)
    return infer


@st.cache_resource
def load_chartdete_model():
    """Load ChartDete model for axis detection (cached)."""
    import chartdete_infer
    chartdete_infer.load_chartdete_model(device='cpu')
    return chartdete_infer


def detect_axis_calibration(chartdete_module, img):
    """
    Detect chart elements and extract axis calibration using ChartDete + OCR.

    Returns:
        axis_config: dict with calibration data or None
        detections: raw detection results
        ocr_results: OCR results for labels
    """
    # Run ChartDete detection
    detections = chartdete_module.detect_chart_elements(img, score_thr=0.3)

    # Get axis info with OCR
    axis_info = chartdete_module.get_axis_info(detections, img=img, with_ocr=True)

    calibration = axis_info.get('calibration')
    ocr_results = axis_info.get('ocr_results', {})

    if calibration is None:
        return None, detections, ocr_results

    # Convert calibration to axis_config format
    # For x-axis: use xlabel center positions (x pixel, fixed y at label position)
    # For y-axis: use ylabel center positions (fixed x at label position, y pixel)
    axis_config = None

    has_x = 'x1_pixel' in calibration and 'x2_pixel' in calibration
    has_y = 'y1_pixel' in calibration and 'y2_pixel' in calibration

    if has_x and has_y:
        # Get plot_area to determine y position for x-axis calibration points
        plot_area = axis_info.get('plot_area')

        if plot_area:
            # x calibration: use bottom of plot area for y
            x_calib_y = plot_area[3]  # y2 of plot_area (bottom)
            # y calibration: use left of plot area for x
            y_calib_x = plot_area[0]  # x1 of plot_area (left)
        else:
            # Fallback: use image dimensions
            x_calib_y = img.shape[0] * 0.9
            y_calib_x = img.shape[1] * 0.1

        # Note: In calibration from OCR:
        #   y1_pixel/y1_value = top label (higher Y pixel, but could be higher or lower value)
        #   y2_pixel/y2_value = bottom label (lower Y pixel)
        # In StarryDigitizer/WPD format:
        #   y1 = bottom point (lower Y pixel = higher on screen)
        #   y2 = top point (higher Y pixel = lower on screen)
        # So we swap y1 and y2 from OCR calibration

        axis_config = {
            # X axis calibration points (at bottom of chart)
            "x1_px": calibration['x1_pixel'],
            "x1_py": x_calib_y,
            "x1_val": calibration['x1_value'],
            "x2_px": calibration['x2_pixel'],
            "x2_py": x_calib_y,
            "x2_val": calibration['x2_value'],
            # Y axis calibration points (at left of chart)
            # y1 = bottom (higher pixel Y), y2 = top (lower pixel Y)
            "y1_px": y_calib_x,
            "y1_py": calibration['y2_pixel'],  # bottom label
            "y1_val": calibration['y2_value'],
            "y2_px": y_calib_x,
            "y2_py": calibration['y1_pixel'],  # top label
            "y2_val": calibration['y1_value'],
            "xIsLogScale": False,
            "yIsLogScale": False,
        }

    return axis_config, detections, ocr_results


def downsample_points(points, mode, fixed_step, max_points):
    """Downsample points based on mode."""
    if len(points) <= 1:
        return points

    if mode == "none":
        return points
    elif mode == "fixed":
        return points[::fixed_step]
    elif mode == "max_points":
        if len(points) <= max_points:
            return points
        step = max(1, len(points) // max_points)
        return points[::step]

    return points


def sort_data_series(data_series, sort_mode):
    """Sort data series based on the specified mode."""
    if sort_mode == "original" or len(data_series) == 0:
        return data_series

    if sort_mode == "mean_y_desc":
        # Sort by mean Y descending (higher Y value = lower on screen in image coords)
        # For chart interpretation: lower Y pixel = higher value, so desc means high→low value
        return sorted(data_series, key=lambda s: np.mean([pt[1] for pt in s["points"]]))
    elif sort_mode == "mean_y_asc":
        # Sort by mean Y ascending
        return sorted(data_series, key=lambda s: np.mean([pt[1] for pt in s["points"]]), reverse=True)

    return data_series


def extract_lines(infer_module, img, downsample_mode, fixed_step, max_points,
                  mask_extend_px=0):
    """Extract line data from image.

    mask_extend_px: horizontally dilate each line mask by this many pixels
      before extracting the centerline. LineFormer masks often stop a few
      pixels short of a curve's true endpoints, which after axis calibration
      shows up as "the first data point is at X=305 instead of 300". A small
      horizontal dilation (~3–10 px) recovers those edge pixels without
      merging separate lines vertically.
    """
    # return_masks=True lets us bypass the fixed centerline extraction inside
    # LineFormer and apply optional mask dilation before recomputing it.
    _, inst_masks = infer_module.get_dataseries(
        img, to_clean=False, return_masks=True,
    )

    data_series = []
    for line_mask in inst_masks:
        if line_mask is None:
            continue
        if mask_extend_px > 0:
            # Horizontal-only kernel: expands the mask left/right by
            # `mask_extend_px` on each side without bleeding vertically.
            kernel = np.ones((1, 2 * int(mask_extend_px) + 1), np.uint8)
            line_mask = cv2.dilate(line_mask.astype(np.uint8), kernel)
        ys, xs = np.nonzero(line_mask)
        if len(xs) == 0:
            continue
        x_to_ys = {}
        for x, y in zip(xs, ys):
            x_to_ys.setdefault(int(x), []).append(int(y))
        sorted_xs = sorted(x_to_ys.keys())
        all_points = [[x, int(np.median(x_to_ys[x]))] for x in sorted_xs]
        points = downsample_points(
            all_points, downsample_mode, fixed_step, max_points,
        )
        data_series.append({"points": points})

    return data_series, inst_masks


def _pixel_to_data(px, py, axis_config):
    """Convert image pixel coords to data-space (x, y) using the calibration."""
    if not axis_config:
        return px, py
    x1p, x2p = float(axis_config['x1_px']), float(axis_config['x2_px'])
    y1p, y2p = float(axis_config['y1_py']), float(axis_config['y2_py'])
    x1v, x2v = float(axis_config['x1_val']), float(axis_config['x2_val'])
    y1v, y2v = float(axis_config['y1_val']), float(axis_config['y2_val'])
    dx_px = (x2p - x1p) or 1.0
    dy_px = (y2p - y1p) or 1.0
    x = x1v + (float(px) - x1p) * (x2v - x1v) / dx_px
    y = y1v + (float(py) - y1p) * (y2v - y1v) / dy_px
    return x, y


def _data_to_pixel(x, y, axis_config):
    """Inverse of _pixel_to_data — data-space (x, y) → image pixel coords."""
    if not axis_config:
        return float(x), float(y)
    x1p, x2p = float(axis_config['x1_px']), float(axis_config['x2_px'])
    y1p, y2p = float(axis_config['y1_py']), float(axis_config['y2_py'])
    x1v, x2v = float(axis_config['x1_val']), float(axis_config['x2_val'])
    y1v, y2v = float(axis_config['y1_val']), float(axis_config['y2_val'])
    dx_v = (x2v - x1v) or 1.0
    dy_v = (y2v - y1v) or 1.0
    px = x1p + (float(x) - x1v) * (x2p - x1p) / dx_v
    py = y1p + (float(y) - y1v) * (y2p - y1p) / dy_v
    return px, py


def resample_curves_by_x_grid(data_series, axis_config, x_step):
    """Replace each curve's points with values on a fixed X-data-space grid.

    Grid X values are aligned to multiples of `x_step` (e.g. 250, 300, 350 …
    for step=50), clipped to the curve's own X range, and Y values are
    linearly interpolated. Output points are converted back to pixel coords
    so the rest of the pipeline (display, XY table, StarryDigitizer export)
    keeps working unchanged.
    """
    if not axis_config or x_step <= 0:
        return data_series
    out = []
    for s in data_series:
        pts_px = s.get("points") or []
        if len(pts_px) < 2:
            out.append(s)
            continue
        # Curve in data space, sorted by X.
        pts_data = [_pixel_to_data(px, py, axis_config) for px, py in pts_px]
        pts_data.sort(key=lambda p: p[0])
        xs = np.array([p[0] for p in pts_data], dtype=float)
        ys = np.array([p[1] for p in pts_data], dtype=float)
        # Grid: first multiple of x_step ≥ min(xs), last multiple ≤ max(xs).
        # The -1e-9 / +1e-9 guards float noise so 300.0000001 ceils to 300
        # (not 350) and 399.9999999 floors to 400 (not 350).
        x_min_grid = np.ceil(xs.min() / x_step - 1e-9) * x_step
        x_max_grid = np.floor(xs.max() / x_step + 1e-9) * x_step
        if x_max_grid < x_min_grid:
            out.append(s)
            continue
        n = int(round((x_max_grid - x_min_grid) / x_step)) + 1
        xg = np.linspace(x_min_grid, x_max_grid, n)
        yg = np.interp(xg, xs, ys)
        # Store fractional pixel coords so the XY table (which does
        # pixel → data via _pixel_to_data) recovers the exact grid X
        # values instead of 298.9 / 349.7 after integer rounding.
        # draw_points_on_image casts to int on its own for cv2.drawMarker.
        new_points = []
        for xi, yi in zip(xg, yg):
            px, py = _data_to_pixel(float(xi), float(yi), axis_config)
            new_points.append([float(px), float(py)])
        new_s = dict(s)
        new_s["points"] = new_points
        out.append(new_s)
    return out


def draw_points_on_image(img, data_series, axis_config=None,
                         show_calibration=True, show_calibration_values=False,
                         show_line_numbers=False, highlight_idx=None,
                         line_indices=None, total_lines=None):
    """Draw extracted points on the image.

    line_indices: optional list mapping each entry of data_series back to its
      original line number (so filtering to one line keeps its color/number).
    total_lines: original series count, used to pick colors consistently.
    highlight_idx: if set, drawn line is emphasized (larger markers).
    """
    import line_utils

    result_img = img.copy()
    n = total_lines if total_lines is not None else len(data_series)
    palette = list(line_utils.get_distinct_colors(max(1, n)))
    markers = [
        cv2.MARKER_CROSS,
        cv2.MARKER_DIAMOND,
        cv2.MARKER_SQUARE,
        cv2.MARKER_TRIANGLE_UP,
        cv2.MARKER_TRIANGLE_DOWN,
        cv2.MARKER_STAR,
    ]

    for local_idx, series in enumerate(data_series):
        orig_idx = line_indices[local_idx] if line_indices is not None else local_idx
        color = palette[orig_idx % len(palette)]
        marker = markers[orig_idx % len(markers)]
        emph = (highlight_idx is not None and orig_idx == highlight_idx)
        size = 14 if emph else 8
        thick = 3 if emph else 2

        for pt in series["points"]:
            x, y = int(pt[0]), int(pt[1])
            cv2.drawMarker(result_img, (x, y), color, marker,
                           markerSize=size, thickness=thick)

        # Number label near the first point of the line.
        if show_line_numbers and series["points"]:
            fx, fy = int(series["points"][0][0]), int(series["points"][0][1])
            label = str(orig_idx + 1)
            H, W = result_img.shape[:2]
            fscale = max(0.5, min(W, H) / 1400.0)
            (tw, th), _bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                            fscale, 2)
            lx = max(2, min(W - tw - 2, fx + 6))
            ly = max(th + 2, min(H - 2, fy - 6))
            cv2.rectangle(result_img, (lx - 2, ly - th - 2),
                          (lx + tw + 2, ly + 2), (255, 255, 255), -1)
            cv2.rectangle(result_img, (lx - 2, ly - th - 2),
                          (lx + tw + 2, ly + 2), (0, 0, 0), 1)
            cv2.putText(result_img, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, fscale, color, 2, cv2.LINE_AA)

    # Draw axis calibration points if available
    if axis_config is not None and show_calibration:
        H, W = result_img.shape[:2]
        # Scale visual weight with image size but never so thin that dashes
        # disappear at web-display resolution.
        s = max(0.5, min(W, H) / 1200.0)
        calib_color = (255, 0, 255)
        outline_color = (0, 0, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45 * s
        line_thick = max(2, int(round(2 * s)))    # axis dashes: keep visible
        text_thick = max(1, int(round(1.2 * s)))  # text remains lighter
        marker_r_outer = max(7, int(round(9 * s)))
        marker_r_inner = max(5, int(round(7 * s)))
        cross_arm = max(3, int(round(4 * s)))
        label_pad = max(2, int(round(3 * s)))

        def draw_text_with_bg(img, text, pos, color):
            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, text_thick)
            x, y = pos
            x = max(label_pad, min(W - text_w - label_pad, x))
            y = max(text_h + label_pad, min(H - baseline - label_pad, y))
            cv2.rectangle(img, (x - label_pad, y - text_h - label_pad),
                          (x + text_w + label_pad, y + baseline + label_pad),
                          (255, 255, 255), -1)
            cv2.rectangle(img, (x - label_pad, y - text_h - label_pad),
                          (x + text_w + label_pad, y + baseline + label_pad),
                          outline_color, 1)
            cv2.putText(img, text, (x, y), font, font_scale, color, text_thick, cv2.LINE_AA)

        def draw_calib_point(img, x, y, color, label, side):
            # Marker only — the value labels obscure the printed tick numbers
            # in the corners of typical scientific plots. Turn on
            # show_calibration_values if you need them burned into the image.
            cv2.circle(img, (x, y), marker_r_outer, outline_color, 2)
            cv2.circle(img, (x, y), marker_r_inner, color, -1)
            cv2.line(img, (x - cross_arm, y), (x + cross_arm, y), outline_color, 2)
            cv2.line(img, (x, y - cross_arm), (x, y + cross_arm), outline_color, 2)
            if not show_calibration_values:
                return
            (tw, th), _bl = cv2.getTextSize(label, font, font_scale, text_thick)
            gap = max(6, int(round(8 * s)))
            if side == "left":
                lx = max(label_pad, x - marker_r_outer - gap - tw)
                ly = y + th // 2
            elif side == "right":
                lx = min(W - tw - label_pad, x + marker_r_outer + gap)
                ly = y + th // 2
            elif side == "above":
                lx = x - tw // 2
                ly = max(th + label_pad, y - marker_r_outer - gap)
            else:  # below
                lx = x - tw // 2
                ly = min(H - _bl - label_pad, y + marker_r_outer + gap + th)
            draw_text_with_bg(img, label, (lx, ly), color)

        x1_x, x1_y = int(axis_config['x1_px']), int(axis_config['x1_py'])
        x2_x, x2_y = int(axis_config['x2_px']), int(axis_config['x2_py'])
        y1_x, y1_y = int(axis_config['y1_px']), int(axis_config['y1_py'])
        y2_x, y2_y = int(axis_config['y2_px']), int(axis_config['y2_py'])

        # Dashed calibration axes — kept visible at any scale.
        dash_length = max(8, int(round(10 * s)))
        gap_length = max(4, int(round(5 * s)))
        for (ax1, ay1, ax2, ay2) in [(x1_x, x1_y, x2_x, x2_y),
                                     (y1_x, y1_y, y2_x, y2_y)]:
            dx, dy = ax2 - ax1, ay2 - ay1
            dist = max(1, int(np.sqrt(dx * dx + dy * dy)))
            for i in range(0, dist, dash_length + gap_length):
                sx = int(ax1 + dx * i / dist)
                sy = int(ay1 + dy * i / dist)
                ei = min(i + dash_length, dist)
                ex = int(ax1 + dx * ei / dist)
                ey = int(ay1 + dy * ei / dist)
                cv2.line(result_img, (sx, sy), (ex, ey), calib_color, line_thick)

        # Compact labels (drop the "X1="/"Y1=" prefix — the position tells you which)
        def _fmt(v):
            try:
                fv = float(v)
                return f"{fv:g}"
            except (TypeError, ValueError):
                return str(v)
        draw_calib_point(result_img, x1_x, x1_y, calib_color,
                         _fmt(axis_config['x1_val']), "below")
        draw_calib_point(result_img, x2_x, x2_y, calib_color,
                         _fmt(axis_config['x2_val']), "below")
        draw_calib_point(result_img, y1_x, y1_y, calib_color,
                         _fmt(axis_config['y1_val']), "left")
        draw_calib_point(result_img, y2_x, y2_y, calib_color,
                         _fmt(axis_config['y2_val']), "left")

    return result_img


def convert_to_starry_digitizer_format(data_series, img_shape, axis_config=None):
    """
    Convert LineFormer output to StarryDigitizer project.json format.

    axis_config: dict with x1, x2, y1, y2 pixel coordinates and values
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    # Default axis set (user needs to calibrate in StarryDigitizer)
    if axis_config is None:
        # Use image corners as default
        axis_set = {
            "id": 1,
            "name": "XY Axes 1",
            "x1": {
                "name": "x1",
                "value": 0,
                "coord": {"xPx": 0, "yPx": float(img_shape[0])}
            },
            "x2": {
                "name": "x2",
                "value": 100,
                "coord": {"xPx": float(img_shape[1]), "yPx": float(img_shape[0])}
            },
            "y1": {
                "name": "y1",
                "value": 0,
                "coord": {"xPx": 0, "yPx": float(img_shape[0])}
            },
            "y2": {
                "name": "y2",
                "value": 100,
                "coord": {"xPx": 0, "yPx": 0}
            },
            "xIsLogScale": False,
            "yIsLogScale": False,
            "considerGraphTilt": False,
            "pointMode": 0,
            "isVisible": True
        }
    else:
        axis_set = {
            "id": 1,
            "name": "XY Axes 1",
            "x1": {
                "name": "x1",
                "value": axis_config["x1_val"],
                "coord": {"xPx": axis_config["x1_px"], "yPx": axis_config["x1_py"]}
            },
            "x2": {
                "name": "x2",
                "value": axis_config["x2_val"],
                "coord": {"xPx": axis_config["x2_px"], "yPx": axis_config["x2_py"]}
            },
            "y1": {
                "name": "y1",
                "value": axis_config["y1_val"],
                "coord": {"xPx": axis_config["y1_px"], "yPx": axis_config["y1_py"]}
            },
            "y2": {
                "name": "y2",
                "value": axis_config["y2_val"],
                "coord": {"xPx": axis_config["y2_px"], "yPx": axis_config["y2_py"]}
            },
            "xIsLogScale": axis_config.get("xIsLogScale", False),
            "yIsLogScale": axis_config.get("yIsLogScale", False),
            "considerGraphTilt": False,
            "pointMode": 0,
            "isVisible": True
        }

    # Convert datasets
    datasets = []

    # Add empty dataset 1 (StarryDigitizer convention)
    datasets.append({
        "id": 1,
        "name": "dataset 1",
        "axisSetId": 1,
        "points": [],
        "visiblePointIds": [],
        "manuallyAddedPointIds": []
    })

    # Add extracted lines
    for idx, series in enumerate(data_series):
        points = []
        visible_ids = []
        for pt_idx, pt in enumerate(series["points"]):
            pt_id = pt_idx + 1
            points.append({
                "id": pt_id,
                "xPx": float(pt[0]),
                "yPx": float(pt[1])
            })
            visible_ids.append(pt_id)

        datasets.append({
            "id": idx + 2,  # Start from 2 (1 is empty dataset)
            "name": f"Line {idx + 1}",
            "axisSetId": 1,
            "points": points,
            "visiblePointIds": visible_ids,
            "manuallyAddedPointIds": []
        })

    project = {
        "version": "1.11.2",
        "timestamp": timestamp,
        "axisSets": [axis_set],
        "activeAxisSetId": 1,
        "datasets": datasets,
        "activeDatasetId": len(datasets),
        "canvasHandler": {
            "scale": 1.0,
            "manualMode": 0
        }
    }

    return project


def create_starry_digitizer_zip(img, project_json):
    """
    Create a ZIP file containing image.png and project.json
    for StarryDigitizer import.
    """
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Add image.png
        _, img_encoded = cv2.imencode('.png', img)
        zf.writestr('image.png', img_encoded.tobytes())

        # Add project.json
        json_str = json.dumps(project_json, indent=2, ensure_ascii=False)
        zf.writestr('project.json', json_str.encode('utf-8'))

    zip_buffer.seek(0)
    return zip_buffer


def convert_to_wpd_format(data_series, img_shape, axis_config=None):
    """
    Convert LineFormer output to WebPlotDigitizer JSON format.

    This format can be loaded in WebPlotDigitizer after loading the image.
    """
    # Default calibration points (user needs to recalibrate in WPD)
    if axis_config is None:
        calibration_points = [
            {"px": 0.0, "py": float(img_shape[0]), "dx": "0", "dy": "0", "dz": None},
            {"px": float(img_shape[1]), "py": float(img_shape[0]), "dx": "100", "dy": "0", "dz": None},
            {"px": 0.0, "py": float(img_shape[0]), "dx": "0", "dy": "0", "dz": None},
            {"px": 0.0, "py": 0.0, "dx": "0", "dy": "100", "dz": None}
        ]
        is_log_x = False
        is_log_y = False
    else:
        calibration_points = [
            {"px": axis_config["x1_px"], "py": axis_config["x1_py"],
             "dx": str(axis_config["x1_val"]), "dy": str(axis_config["y1_val"]), "dz": None},
            {"px": axis_config["x2_px"], "py": axis_config["x2_py"],
             "dx": str(axis_config["x2_val"]), "dy": str(axis_config["y1_val"]), "dz": None},
            {"px": axis_config["y1_px"], "py": axis_config["y1_py"],
             "dx": str(axis_config["x1_val"]), "dy": str(axis_config["y1_val"]), "dz": None},
            {"px": axis_config["y2_px"], "py": axis_config["y2_py"],
             "dx": str(axis_config["x1_val"]), "dy": str(axis_config["y2_val"]), "dz": None}
        ]
        is_log_x = axis_config.get("xIsLogScale", False)
        is_log_y = axis_config.get("yIsLogScale", False)

    axes_coll = [{
        "name": "XY",
        "type": "XYAxes",
        "isLogX": is_log_x,
        "isLogY": is_log_y,
        "noRotation": False,
        "calibrationPoints": calibration_points
    }]

    # Convert datasets
    dataset_coll = []

    # Add empty default dataset (WPD convention)
    dataset_coll.append({
        "name": "Default Dataset",
        "axesName": "XY",
        "colorRGB": [200, 0, 0, 255],
        "metadataKeys": [],
        "data": [],
        "autoDetectionData": None
    })

    # Add extracted lines
    for idx, series in enumerate(data_series):
        data_points = []
        for pt in series["points"]:
            # WPD format: x, y are pixel coords, value is [realX, realY] (null if not calibrated)
            data_points.append({
                "x": float(pt[0]),
                "y": float(pt[1]),
                "value": None  # Will be calculated by WPD after calibration
            })

        dataset_coll.append({
            "name": f"Dataset {idx + 1}",
            "axesName": "XY",
            "colorRGB": [200, 0, 0, 255],
            "metadataKeys": [],
            "data": data_points,
            "autoDetectionData": None
        })

    wpd_json = {
        "version": [4, 2],
        "axesColl": axes_coll,
        "datasetColl": dataset_coll,
        "measurementColl": []
    }

    return wpd_json


def create_wpd_tar(img, wpd_json, project_name="project"):
    """
    Create a TAR file for WebPlotDigitizer import.

    WPD expects TAR structure:
      projectName/
      projectName/info.json
      projectName/wpd.json
      projectName/image.png
    """
    import time
    tar_buffer = io.BytesIO()
    mtime = time.time()

    with tarfile.open(fileobj=tar_buffer, mode='w') as tf:
        # Add project folder
        folder_info = tarfile.TarInfo(name=f'{project_name}/')
        folder_info.type = tarfile.DIRTYPE
        folder_info.mtime = mtime
        tf.addfile(folder_info)

        # Add info.json
        info_json = {
            "version": [4, 0],
            "json": "wpd.json",
            "images": ["image.png"]
        }
        info_bytes = json.dumps(info_json, ensure_ascii=False).encode('utf-8')
        info_tarinfo = tarfile.TarInfo(name=f'{project_name}/info.json')
        info_tarinfo.size = len(info_bytes)
        info_tarinfo.mtime = mtime
        tf.addfile(info_tarinfo, io.BytesIO(info_bytes))

        # Add wpd.json
        wpd_bytes = json.dumps(wpd_json, ensure_ascii=False).encode('utf-8')
        wpd_tarinfo = tarfile.TarInfo(name=f'{project_name}/wpd.json')
        wpd_tarinfo.size = len(wpd_bytes)
        wpd_tarinfo.mtime = mtime
        tf.addfile(wpd_tarinfo, io.BytesIO(wpd_bytes))

        # Add image.png
        _, img_encoded = cv2.imencode('.png', img)
        img_bytes = img_encoded.tobytes()
        img_tarinfo = tarfile.TarInfo(name=f'{project_name}/image.png')
        img_tarinfo.size = len(img_bytes)
        img_tarinfo.mtime = mtime
        tf.addfile(img_tarinfo, io.BytesIO(img_bytes))

    tar_buffer.seek(0)
    return tar_buffer


def _render_user_sidebar():
    """Per-user session name. On a shared starryai deployment this is the
    discriminator between everyone's local DB and their wpd-auto work:
    each name maps to its own ~/.ald_data_<slug>.duckdb and is also sent
    as the X-WPD-User header when registering projects with wpd-auto.
    The name is self-declared (label, not auth) — same contract as
    wpd-auto's own "sign in". It does not grant any permission.
    """
    import re as _re_u
    st.sidebar.header("👤 ユーザー")
    st.sidebar.caption(
        "wpd-auto の Signed-in-as と合わせてください。"
        "同じ名前で立ち上げた人は同じローカル DB を共有します。"
    )
    _default = (st.session_state.get("_ald_user")
                or os.environ.get("ALD_USER")
                or os.environ.get("USER")
                or "atsumitanaka")
    name = st.sidebar.text_input(
        "セッションユーザー名", value=_default,
        key="_ald_user_input",
        help="英数 / _ / - のみ。DB ファイル名に使われます。",
    )
    # Sanitize: anything that's not safe for a filename slug falls back
    # to a dash. Keep it short so ls -la is readable.
    slug = _re_u.sub(r"[^A-Za-z0-9_\-]+", "-", (name or "guest").strip())[:40]
    slug = slug.strip("-") or "guest"
    st.session_state["_ald_user"] = slug
    st.sidebar.caption(
        f"DB: `~/Documents/FigHarvest/{slug}.duckdb`"
    )


def _current_user() -> str:
    return st.session_state.get("_ald_user", "guest")


# Keep DBs under ~/Documents/FigHarvest/ so Finder shows them without
# having to toggle hidden files. Per-user filename inside the folder,
# one DB per self-declared user.
ALD_DB_DIR = os.path.expanduser("~/Documents/FigHarvest")


def _user_db_path() -> str:
    """Per-user DuckDB file at ~/Documents/FigHarvest/<slug>.duckdb.
    The folder is created on first access so no manual setup is needed.
    Shared starryai deployment uses one file per self-declared user
    there; local personal use gets its own file in the same folder."""
    os.makedirs(ALD_DB_DIR, exist_ok=True)
    return os.path.join(ALD_DB_DIR, f"{_current_user()}.duckdb")


def _render_ai_sidebar():
    """Render AI provider / API key / model selector in the sidebar.

    Keys live ONLY in the current browser session (st.session_state) and in
    OS environment variables read at startup. We deliberately do NOT persist
    them to disk, because Streamlit's default server binding exposes the
    same key to every browser that connects — the previous ~/.ald_*_api_key
    files meant one user's key would be auto-loaded for anyone else who
    opened the sidebar. With this change, each browser session enters its
    own key (or inherits it from GEMINI_API_KEY / ANTHROPIC_API_KEY env
    vars set by the server operator) and no state crosses between users.
    """
    _env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    _env_claude = os.environ.get("ANTHROPIC_API_KEY", "").strip()

    st.sidebar.header("🤖 AI 自動抽出")
    st.sidebar.caption(
        "🔐 キーはこのブラウザセッションのみ保持（別ブラウザには共有されません）。"
        "起動時に `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` の環境変数も読みます。"
    )
    provider = st.sidebar.radio(
        "プロバイダ", options=["Gemini", "Claude"], index=1,
        horizontal=True, key="sb_ai_provider",
    )

    if provider == "Gemini":
        api_key = st.sidebar.text_input(
            "Gemini API キー", type="password",
            placeholder=("AIzaSy..." if not _env_gemini
                          else "(env GEMINI_API_KEY 設定済)"),
            key="sb_gemini_key",
            help="空欄のときは env var GEMINI_API_KEY にフォールバック。"
                 "disk には保存しません。",
        )
        if not api_key:
            api_key = _env_gemini
        @st.cache_data(ttl=3600, show_spinner=False)
        def _list_gemini_models(key):
            import requests as _rql
            try:
                r = _rql.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    params={"key": key}, timeout=15,
                )
                r.raise_for_status()
                out = []
                for m in r.json().get("models", []):
                    if "generateContent" in m.get("supportedGenerationMethods", []):
                        out.append(m["name"].replace("models/", ""))
                return sorted(out)
            except Exception:
                return []
        live = _list_gemini_models(api_key) if api_key else []
        live = sorted(live, key=lambda n: (0 if "flash" in n else (1 if "pro" in n else 2), n))
        if not live:
            live = ["gemini-3.8-flash"]
        model = st.sidebar.selectbox(
            "モデル", options=live, index=0, key="sb_gemini_model",
        )
    else:  # Claude
        api_key = st.sidebar.text_input(
            "Claude API キー", type="password",
            placeholder=("sk-ant-..." if not _env_claude
                          else "(env ANTHROPIC_API_KEY 設定済)"),
            key="sb_claude_key",
            help="空欄のときは env var ANTHROPIC_API_KEY にフォールバック。"
                 "disk には保存しません。",
        )
        if not api_key:
            api_key = _env_claude
        model = st.sidebar.selectbox(
            "モデル",
            options=["claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-7"],
            index=2, key="sb_claude_model",
        )

    st.session_state["_ai_provider"] = provider
    st.session_state["_ai_key"] = api_key
    st.session_state["_ai_model"] = model


def _render_sidebar():
    """Render sidebar settings shared across all tabs; return a config dict."""
    _render_user_sidebar()
    st.sidebar.divider()
    _render_ai_sidebar()
    st.sidebar.divider()

    # wpd-auto backend selector. The iframe URL (where the user does the
    # manual review) and the API URL (where Step 2 extract/calibrate +
    # Step 4 pull hit /api/v1/*) are tracked separately, since the
    # frontend-only Harvest local server (localhost:8090) has no backend —
    # splitting them lets you develop UI tweaks locally while still hitting
    # the full NIMS backend for the actual digitize work.
    st.sidebar.header("🔗 wpd-auto バックエンド")
    _NIMS = "http://starryai.nims.go.jp/wpd-auto/"
    _LOCAL = "http://localhost:8090/"
    _WPD_MODES = {
        "NIMS production (全部 NIMS)":
            (_NIMS, _NIMS),
        "Harvest UI + NIMS API (推奨: UI 開発)":
            (_LOCAL, _NIMS),
        "Harvest local (全部ローカル — 要 backend)":
            (_LOCAL, _LOCAL),
        "Custom…": ("custom", "custom"),
    }
    _mode = st.sidebar.selectbox(
        "モード",
        options=list(_WPD_MODES.keys()),
        index=0,
        key="_wpd_auto_mode",
        help="iframe = 画面に出す wpd-auto、API = /api/v1 の呼び先。"
             "Harvest local は `cd ~/Documents/wpd-auto-figharvest/frontend "
             "&& python3 -m http.server 8090 -d dist` を前提。全部ローカル "
             "は wpd-auto backend も自分で立てる必要があります。",
    )
    if _mode == "Custom…":
        _iframe = st.sidebar.text_input(
            "iframe URL",
            value=st.session_state.get("_wpd_auto_iframe_custom", _LOCAL),
            key="_wpd_auto_iframe_custom",
        )
        _api = st.sidebar.text_input(
            "API URL (末尾 / は含む、/api/v1 は不要)",
            value=st.session_state.get("_wpd_auto_api_custom", _NIMS),
            key="_wpd_auto_api_custom",
        )
    else:
        _iframe, _api = _WPD_MODES[_mode]
    st.session_state["_wpd_auto_iframe"] = _iframe
    st.session_state["_wpd_auto_api"] = _api
    st.sidebar.caption(
        f"iframe: `{_iframe}`  \n"
        f"API: `{_api}`"
    )

    st.sidebar.divider()
    st.sidebar.header("Settings")
    show_visualization = st.sidebar.checkbox("Show visualization", value=True)

    st.sidebar.subheader("Axis Detection")
    auto_axis = st.sidebar.checkbox(
        "Auto-detect axis (ChartDete + OCR)", value=True,
        help="Automatically detect axis labels and calibration",
    )
    show_calibration = st.sidebar.checkbox(
        "Show calibration overlay on chart", value=True,
        help="Draws the four calibration points + dashed axes on the result "
             "image so you can see where the auto-detection landed.",
    )
    show_calibration_values = st.sidebar.checkbox(
        "Burn calibration values into image", value=False,
        help="Also writes the detected values (e.g. '3.0', '1200') next to "
             "each marker. Off by default because the values are already "
             "printed on the axis — turn ON to include them in the exported "
             "visualization.",
        disabled=not show_calibration,
    )

    st.sidebar.subheader("Line Sorting")
    sort_mode = st.sidebar.selectbox(
        "Sort by",
        options=["original", "mean_y_desc", "mean_y_asc"],
        format_func=lambda x: {
            "original": "Original (Detection Order)",
            "mean_y_desc": "Mean Y (High → Low)",
            "mean_y_asc": "Mean Y (Low → High)",
        }[x],
    )

    st.sidebar.subheader("Downsampling")
    downsample_mode = st.sidebar.selectbox(
        "Mode", options=["max_points", "fixed", "none"], index=0,
        help="max_points: Limit points per line, fixed: Every N points, none: All points",
    )
    if downsample_mode == "fixed":
        fixed_step = st.sidebar.slider("Fixed step (every N points)", 1, 50, 10)
        max_points = 50
    elif downsample_mode == "max_points":
        max_points = st.sidebar.slider("Max points per line", 10, 200, 50)
        fixed_step = 10
    else:
        fixed_step, max_points = 10, 50

    # Extend-mask / X-grid step are per-image controls, rendered inline in
    # the Curves section (near the Resample button) so their effect on
    # extraction and resampling is visible right next to the action.

    return dict(
        show_visualization=show_visualization,
        auto_axis=auto_axis,
        show_calibration=show_calibration,
        show_calibration_values=show_calibration_values,
        sort_mode=sort_mode,
        downsample_mode=downsample_mode,
        fixed_step=fixed_step,
        max_points=max_points,
    )


def _load_models(config):
    """Load LineFormer (required) + ChartDete (optional); return both.

    Non-fatal on missing weights so the 🧠 Models tab stays reachable and the
    user can download from within the app instead of hitting a hard stop.
    """
    infer_module = None
    with st.spinner("Loading LineFormer model..."):
        try:
            infer_module = load_lineformer_model()
            st.sidebar.success("LineFormer loaded!")
        except FileNotFoundError as e:
            st.sidebar.error("LineFormer weights not found — see 🧠 Models.")
            st.sidebar.caption(str(e))
        except Exception as e:  # noqa: BLE001
            st.sidebar.error("LineFormer load failed — see 🧠 Models.")
            st.sidebar.caption(str(e))

    chartdete_module = None
    if config["auto_axis"]:
        with st.spinner("Loading ChartDete model..."):
            try:
                chartdete_module = load_chartdete_model()
                st.sidebar.success("ChartDete loaded!")
            except Exception as e:
                st.sidebar.warning(f"ChartDete not available: {e}")
                config["auto_axis"] = False
    return infer_module, chartdete_module


def _get_input_image(key_prefix="single"):
    """Render file uploader + paste button; return (bgr ndarray, name) or (None, None)."""
    upload_col, paste_col = st.columns([3, 1])
    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload a chart image (or paste from clipboard →)",
            type=["png", "jpg", "jpeg", "bmp", "tiff"],
            key=f"{key_prefix}_uploader",
        )
    with paste_col:
        st.write("")
        try:
            from streamlit_paste_button import paste_image_button
            paste_result = paste_image_button(
                label="📋 Paste (Cmd+V)",
                key=f"{key_prefix}_paste",
                errors="ignore",
            )
        except Exception as _paste_err:  # noqa: BLE001
            paste_result = None
            st.caption(f"Paste unavailable: {_paste_err}")

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img, uploaded_file.name
    if paste_result is not None and paste_result.image_data is not None:
        pil_img = paste_result.image_data
        img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return img, f"clipboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    return None, None


def _render_visual_editor(img, edited_series, axis_config, selected_idx,
                          ss_key, img_key, palette):
    """Interactive point editor built on streamlit-drawable-canvas.

    Fabric.js canvas over the chart image supports clicks on empty space
    (unlike plotly_events which only fires on data points) AND lets users
    drag existing points to move them.
    """
    try:
        from streamlit_drawable_canvas import st_canvas
        from PIL import Image as PILImage
    except Exception as e:  # noqa: BLE001
        st.info(f"Visual editor needs streamlit-drawable-canvas: {e}")
        return

    H, W = img.shape[:2]
    pts_saved = edited_series[selected_idx]["points"]
    pending_key = f"vis_pending_{img_key}_{selected_idx}"
    ver_key = f"vis_ver_{img_key}_{selected_idx}"
    stack_key = f"vis_undo_stack_{img_key}_{selected_idx}"

    # Pending edits live in session_state as an authoritative list, so mode
    # switches (which re-mount the canvas) preserve them. `pts` is what the
    # canvas / view mode actually displays: pending if any, else last-saved.
    pending_state = st.session_state.get(pending_key)
    pts = ([list(p) for p in pending_state] if pending_state is not None
           else [list(p) for p in pts_saved])
    has_pending = (pending_state is not None
                   and [list(p) for p in pending_state] !=
                       [list(p) for p in pts_saved])

    # BGR palette -> RGB tuple -> css.
    r, g, b = palette[selected_idx % len(palette)][::-1]
    line_css = f"rgb({r},{g},{b})"

    st.markdown(
        f"**Visual editor** — Line **{selected_idx + 1}** "
        f"({len(pts)} pts). Choose a mode and click / drag on the chart."
    )
    mode_col, radius_col, undo_col = st.columns([3, 1, 1])
    with mode_col:
        mode = st.radio(
            "Mode",
            ["👁 View only",
             "➕ Add point (click empty space)",
             "🖐 Move points (drag existing)",
             "❌ Delete nearest (click near a point)"],
            horizontal=True, key=f"vismode_{img_key}_{selected_idx}",
        )
    with radius_col:
        r_pt = st.slider("Point radius", 3, 20, 8,
                         key=f"visr_{img_key}_{selected_idx}")
    with undo_col:
        st.write("")
        if st.button("↩︎ Undo",
                     key=f"vis_undo_{img_key}_{selected_idx}",
                     disabled=not st.session_state.get(stack_key)):
            if st.session_state.get(stack_key):
                prev = st.session_state[stack_key].pop()
                st.session_state[ss_key][selected_idx]["points"] = prev
                st.session_state.pop(pending_key, None)
                st.session_state[ver_key] = st.session_state.get(ver_key, 0) + 1
                st.rerun()

    # Fit canvas to viewport width while preserving image aspect.
    canvas_h = 520
    canvas_w = int(round(canvas_h * W / H))
    scale = canvas_h / H  # canvas pixels per image pixel

    def to_canvas(px, py):
        return px * scale, py * scale

    def to_image(cx, cy):
        return cx / scale, cy / scale

    is_view = mode.startswith("👁")
    is_move = mode.startswith("🖐")
    is_add = mode.startswith("➕")
    is_delete = mode.startswith("❌")

    def _render_save_discard():
        """Save commits pending → ss_key; Discard drops pending and re-mounts.

        Re-reads session_state so the button state / badge reflect any
        pending mutations that happened *after* the outer scope captured
        `pending_state` — i.e. within this same rerun.
        """
        ps = st.session_state.get(pending_key)
        hp = (ps is not None
              and [list(p) for p in ps] != [list(p) for p in pts_saved])

        if hp:
            delta = len(ps) - len(pts_saved)
            if delta > 0:
                st.info(f"⏳ Pending: **+{delta}** point(s).")
            elif delta < 0:
                st.info(f"⏳ Pending: **{delta}** point(s).")
            else:
                st.info("⏳ Pending: point positions changed.")

        sc, dc, _ = st.columns([1, 1, 3])
        with sc:
            if st.button("💾 Save",
                         key=f"vis_save_{img_key}_{selected_idx}",
                         disabled=not hp,
                         type="primary"):
                st.session_state.setdefault(stack_key, [])
                st.session_state[stack_key].append(copy.deepcopy(pts_saved))
                if len(st.session_state[stack_key]) > 20:
                    st.session_state[stack_key] = \
                        st.session_state[stack_key][-20:]
                st.session_state[ss_key][selected_idx]["points"] = ps
                st.session_state.pop(pending_key, None)
                rev_key = f"rev_{img_key}"
                st.session_state[rev_key] = (
                    st.session_state.get(rev_key, 0) + 1
                )
                st.session_state[ver_key] = (
                    st.session_state.get(ver_key, 0) + 1
                )
                st.rerun()
        with dc:
            if st.button("↩︎ Discard",
                         key=f"vis_discard_{img_key}_{selected_idx}",
                         disabled=not hp):
                st.session_state.pop(pending_key, None)
                st.session_state[ver_key] = (
                    st.session_state.get(ver_key, 0) + 1
                )
                st.rerun()

    # ---- View mode: render a static image with points drawn on it. No
    # canvas at all so nothing can be accidentally dragged. ----
    if is_view:
        static = img.copy()
        color_bgr = tuple(int(c) for c in palette[selected_idx % len(palette)])
        for (px, py) in pts:
            cv2.circle(static, (int(px), int(py)), r_pt, color_bgr, -1)
            cv2.circle(static, (int(px), int(py)), r_pt, (0, 0, 0), 1)
        st.image(cv2.cvtColor(static, cv2.COLOR_BGR2RGB),
                 use_container_width=True)
        _render_save_discard()
        return

    # Pre-populate the canvas with the current points as fabric.js circles.
    # Movement is only enabled in Move mode; Add/Delete keep the initial
    # objects fully locked so a stray drag can't reshape the line.
    can_drag = is_move
    initial_objects = []
    for i, (px, py) in enumerate(pts):
        cx, cy = to_canvas(px, py)
        initial_objects.append({
            "type": "circle",
            "originX": "center", "originY": "center",
            "left": cx, "top": cy,
            "radius": r_pt,
            "fill": line_css,
            "stroke": "#000000",
            "strokeWidth": 1,
            "selectable": can_drag,
            "evented": can_drag,
            "hoverCursor": "move" if can_drag else "default",
            "hasControls": False,
            "hasBorders": can_drag,
            "lockRotation": True,
            "lockScalingX": True, "lockScalingY": True,
            "lockMovementX": not can_drag,
            "lockMovementY": not can_drag,
        })

    if is_add or is_delete:
        drawing_mode = "point"
    else:  # move
        drawing_mode = "transform"

    # Resize the background to exact canvas dims — same fix as the axis
    # picker: a natural-size PIL image is cropped, not scaled, and the
    # data-URL load race sometimes leaves the canvas blank.
    # Cache the resized PIL in session_state, keyed by (img hash, canvas dims),
    # so its Python object identity is stable across reruns. Building a fresh
    # PIL every render was making streamlit-drawable-canvas re-decode the
    # data URL on every st.rerun() after a Delete click, and the race left
    # the fabric.js canvas with markers but no background image.
    bg_cache_key = f"vis_bg_{img_key}_{canvas_w}x{canvas_h}"
    if bg_cache_key not in st.session_state:
        _tmp = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "RGB")
        st.session_state[bg_cache_key] = _tmp.resize(
            (canvas_w, canvas_h), PILImage.LANCZOS)
    pil_bg = st.session_state[bg_cache_key]
    # update_streamlit=True everywhere: with False the canvas keeps its
    # dragged state client-side but never reports it to Streamlit, so
    # Save moves saw the stale initial positions and reported "no change".
    # The flicker that motivated False before was caused by our own
    # unconditional st.rerun() — with the auto-save-without-rerun path
    # below, drags now stick without a full re-mount.
    # ver bumps on any canvas-detected change and on Save/Discard, so the
    # canvas re-mounts with the fresh initial_drawing (pending or saved) and
    # fabric.js drops its stale click-cursor circles. Add/Delete share the
    # same drawing_mode ("point"), so switching between them keeps the same
    # canvas key — that lets the *client-side* pending clicks accumulate
    # visually. Only the Move ↔ non-Move transition needs a re-mount because
    # drawing_mode changes; pending is preserved via initial_drawing.
    ver = st.session_state.get(ver_key, 0)
    # Per-mode tag forces a re-mount on Add↔Delete↔Move switches so cursors
    # from the previous mode don't leak into the next mode's compute.
    mode_tag = mode[:2]
    canvas_key = f"vis_canvas_{img_key}_{selected_idx}_{mode_tag}_v{ver}"

    # Remember which point list the canvas was mounted with. Within one
    # mount (no key change), the canvas retains its objects and appends new
    # cursors on each click, so pending must be recomputed against the
    # *base* — not against the (already-updated) session_state pending, or
    # the offset math treats prior clicks as new ones and cascades.
    base_key = f"vis_base_{img_key}_{selected_idx}"
    last_key_key = f"vis_last_key_{img_key}_{selected_idx}"
    if st.session_state.get(last_key_key) != canvas_key:
        st.session_state[base_key] = [list(p) for p in pts]
        st.session_state[last_key_key] = canvas_key
    canvas_base = st.session_state.get(base_key, [list(p) for p in pts])
    # Delete cursors get a red fill so users can tell them apart from Add
    # markers — otherwise both modes drop identical dots in the curve color.
    if is_delete:
        cursor_fill = "rgba(220,0,0,0.55)"
        cursor_stroke = "rgba(140,0,0,1)"
    else:
        cursor_fill = line_css
        cursor_stroke = line_css
    result = st_canvas(
        fill_color=cursor_fill,
        stroke_color=cursor_stroke,
        stroke_width=1,
        background_image=pil_bg,
        update_streamlit=True,
        height=canvas_h,
        width=canvas_w,
        drawing_mode=drawing_mode,
        initial_drawing={"version": "4.4.0", "objects": initial_objects},
        display_toolbar=False,
        point_display_radius=r_pt,
        key=canvas_key,
    )

    if is_add:
        st.caption("➕ Click empty space to add points. "
                   "Press **💾 Save** when done.")
    elif is_delete:
        st.caption("❌ Click near a point to mark it for removal — a red "
                   "dot appears where you clicked. Press **💾 Save** to "
                   "commit the deletions.")
    elif is_move:
        st.caption("🖐 Drag any point to reposition it. "
                   "Press **💾 Save** when done.")
    st.caption("Mode switches keep pending edits. Curve switch discards them.")

    if not result or not result.json_data:
        _render_save_discard()
        return
    objects = result.json_data.get("objects", []) or []

    # Extract circle centres in image coords.
    canvas_pts = []
    for obj in objects:
        t = obj.get("type")
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        radius = float(obj.get("radius", r_pt))
        origin_x = obj.get("originX", "left")
        origin_y = obj.get("originY", "top")
        # Fabric "point" produces a circle with originX/Y = "center".
        if origin_x != "center":
            cx = left + radius
        else:
            cx = left
        if origin_y != "center":
            cy = top + radius
        else:
            cy = top
        if t in ("circle",):
            px, py = to_image(cx, cy)
            canvas_pts.append([px, py])

    # Recompute pending from (canvas_base + all accumulated cursors) — never
    # from `pts` (which reflects prior pending and would double-count). This
    # keeps within-mode clicks correct without re-mounting the canvas.
    new_pending = None
    if is_add:
        if len(canvas_pts) > len(canvas_base):
            new_ones = canvas_pts[len(canvas_base):]
            merged = list(canvas_base) + [
                [int(round(p[0])), int(round(p[1]))] for p in new_ones
            ]
            merged.sort(key=lambda p: p[0])
            new_pending = merged
    elif is_delete:
        if len(canvas_pts) > len(canvas_base) and canvas_base:
            new_ones = canvas_pts[len(canvas_base):]
            surviving = [list(p) for p in canvas_base]
            for click in new_ones:
                if not surviving:
                    break
                arr = np.array(surviving, dtype=float)
                d2 = (arr[:, 0] - click[0]) ** 2 + (arr[:, 1] - click[1]) ** 2
                idx_del = int(np.argmin(d2))
                del surviving[idx_del]
            new_pending = [[int(round(p[0])), int(round(p[1]))]
                           for p in surviving]
    elif is_move:
        if len(canvas_pts) == len(canvas_base):
            moved = [[int(round(p[0])), int(round(p[1]))] for p in canvas_pts]
            moved.sort(key=lambda p: p[0])
            if moved != [list(x) for x in canvas_base]:
                new_pending = moved

    if new_pending is not None and new_pending != [list(p) for p in pts_saved]:
        # Silent update — no ver bump, no explicit st.rerun(). The canvas
        # event already triggered a rerun, so on this same rerun the Save
        # button and pending badge (which re-read session_state) reflect
        # the new count without a canvas re-mount.
        st.session_state[pending_key] = new_pending
    elif (new_pending is not None
          and new_pending == [list(p) for p in pts_saved]
          and pending_state is not None):
        # User canceled all pending edits (e.g. added then deleted the same
        # point). Drop pending so has_pending goes false.
        st.session_state.pop(pending_key, None)

    _render_save_discard()


def _render_axis_picker(img, axis_config, ax_key, img_key, detections,
                        ocr_results, W_img=None, H_img=None,
                        rev_key=None, rev=0, chartdete_module=None):
    """Visual calibration picker: drag the four X1/X2/Y1/Y2 markers on the
    input image to their true tick positions, then click Save.

    Keeps X1/X2 y-values coupled (both live on the X-axis line at the bottom of
    the plot) and Y1/Y2 x-values coupled (both live on the Y-axis line at the
    left), matching how detect_axis_calibration builds the config.
    """
    try:
        from streamlit_drawable_canvas import st_canvas
        from PIL import Image as PILImage
    except Exception as e:  # noqa: BLE001
        st.info(f"Visual axis picker needs streamlit-drawable-canvas: {e}")
        return

    H, W = img.shape[:2]
    # Canvas + controls sit side-by-side (LEFT: chart / RIGHT: value inputs).
    # 50/50 split matches the "Input Image | Extraction Result" row above,
    # so the "Drag markers" heading and the "Data values" heading (and the
    # Extraction Result panel) all share the same vertical dividing line.
    canvas_h = 380
    canvas_w = int(round(canvas_h * W / H))
    scale = canvas_h / H

    def to_canvas(px, py):
        return px * scale, py * scale

    def to_image(cx, cy):
        return cx / scale, cy / scale

    canvas_col, ctrl_col = st.columns(2)

    # Order in initial_objects is preserved by fabric.js — we rely on that to
    # map indices back to X1, X2, Y1, Y2.
    calib_points = [
        ("X1", axis_config["x1_px"], axis_config["x1_py"], "#e74c3c"),
        ("X2", axis_config["x2_px"], axis_config["x2_py"], "#e74c3c"),
        ("Y1", axis_config["y1_px"], axis_config["y1_py"], "#3498db"),
        ("Y2", axis_config["y2_px"], axis_config["y2_py"], "#3498db"),
    ]
    initial_objects = []
    for label, px, py, color in calib_points:
        cx, cy = to_canvas(float(px), float(py))
        initial_objects.append({
            "type": "circle",
            "originX": "center", "originY": "center",
            "left": cx, "top": cy,
            "radius": 12,
            "fill": color,
            "stroke": "#000000", "strokeWidth": 2,
            "selectable": True,
            "hasControls": False,
            "hasBorders": True,
            "lockRotation": True, "lockScalingX": True, "lockScalingY": True,
        })

    # Pre-resize the background to exactly the canvas dimensions AND cache
    # it in session_state so its Python object identity is stable across
    # reruns. Building a fresh PIL each render was forcing streamlit-drawable-
    # canvas to re-decode the data URL every time; combined with a rerun (e.g.
    # a Delete click), the frontend sometimes ended up with markers but no
    # background image — a race between fabric.js mount and image decode.
    bg_cache_key = f"axpick_bg_{img_key}_{canvas_w}x{canvas_h}"
    if bg_cache_key not in st.session_state:
        _tmp = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "RGB")
        st.session_state[bg_cache_key] = _tmp.resize(
            (canvas_w, canvas_h), PILImage.LANCZOS)
    pil_bg = st.session_state[bg_cache_key]

    canvas_key = f"axis_pick_{img_key}"
    with canvas_col:
        st.markdown("### 🎯 Drag calibration markers on chart")
        st.caption(
            "Drag each dot to the tick it represents, then enter the "
            "corresponding value on the right and press **Save**."
        )
        try:
            result = st_canvas(
                fill_color="#e74c3c",
                stroke_color="#000000",
                stroke_width=2,
                background_image=pil_bg,
                update_streamlit=True,
                height=canvas_h, width=canvas_w,
                drawing_mode="transform",
                initial_drawing={"version": "4.4.0", "objects": initial_objects},
                display_toolbar=False,
                key=canvas_key,
            )
        except Exception as e:  # noqa: BLE001
            st.error(f"Canvas failed to render: {e}")
            result = None

        st.caption(
            "🔴 Red = X-axis (drag to left tick, then right tick). "
            "🔵 Blue = Y-axis (drag to bottom tick, then top tick)."
        )

    with ctrl_col:
        st.markdown("**Data values at each marker:**")
        # 2x2 grid: X row on top (X1 | X2), Y row on bottom (Y1 | Y2).
        vr1_c1, vr1_c2 = st.columns(2)
        with vr1_c1:
            v_x1 = st.number_input(
                "🔴 X1 value (left tick)",
                value=float(axis_config["x1_val"]),
                key=f"axpick_x1v_{img_key}", format="%.6g",
            )
        with vr1_c2:
            v_x2 = st.number_input(
                "🔴 X2 value (right tick)",
                value=float(axis_config["x2_val"]),
                key=f"axpick_x2v_{img_key}", format="%.6g",
            )
        vr2_c1, vr2_c2 = st.columns(2)
        with vr2_c1:
            v_y1 = st.number_input(
                "🔵 Y1 value (bottom tick)",
                value=float(axis_config["y1_val"]),
                key=f"axpick_y1v_{img_key}", format="%.6g",
            )
        with vr2_c2:
            v_y2 = st.number_input(
                "🔵 Y2 value (top tick)",
                value=float(axis_config["y2_val"]),
                key=f"axpick_y2v_{img_key}", format="%.6g",
            )

        # Live position readout (compact) — collapsed by default because
        # values above are usually enough.
        if result and result.json_data:
            objs = result.json_data.get("objects", []) or []
            if len(objs) >= 4:
                cur_positions = []
                for i in range(4):
                    obj = objs[i]
                    left = float(obj.get("left", 0))
                    top = float(obj.get("top", 0))
                    ox = obj.get("originX", "left")
                    oy = obj.get("originY", "top")
                    radius = float(obj.get("radius", 0))
                    cx = left if ox == "center" else (left + radius)
                    cy = top if oy == "center" else (top + radius)
                    ix, iy = to_image(cx, cy)
                    data_x, data_y = _pixel_to_data(ix, iy, axis_config)
                    cur_positions.append((ix, iy, data_x, data_y))
                _label = ["🔴 X1", "🔴 X2", "🔵 Y1", "🔵 Y2"]
                with st.expander("Current marker positions", expanded=False):
                    for i, (ix, iy, dx, dy) in enumerate(cur_positions):
                        st.caption(
                            f"{_label[i]}: px `({ix:.0f}, {iy:.0f})` → "
                            f"X≈`{dx:.3g}`, Y≈`{dy:.3g}`"
                        )

        if st.button("💾 Save positions + values",
                     key=f"axpick_save_{img_key}", type="primary",
                     use_container_width=True):
            if result and result.json_data:
                objs = result.json_data.get("objects", []) or []
                # Extract centres in image coords.
                new_px = []
                for obj in objs:
                    left = float(obj.get("left", 0))
                    top = float(obj.get("top", 0))
                    ox = obj.get("originX", "left")
                    oy = obj.get("originY", "top")
                    radius = float(obj.get("radius", 0))
                    cx = left if ox == "center" else (left + radius)
                    cy = top if oy == "center" else (top + radius)
                    ix, iy = to_image(cx, cy)
                    new_px.append((ix, iy))
                if len(new_px) >= 4:
                    x1_px, x1_py = new_px[0]
                    x2_px, x2_py = new_px[1]
                    y1_px, y1_py = new_px[2]
                    y2_px, y2_py = new_px[3]
                    new_axis = dict(axis_config)
                    new_axis.update({
                        # X calibration line runs along the bottom — its
                        # y-values should share the y position of Y1
                        # (the bottom-left corner).
                        "x1_px": x1_px, "x2_px": x2_px,
                        "x1_py": y1_py, "x2_py": y1_py,
                        # Y calibration line runs along the left — both
                        # endpoints share the x of X1 (bottom-left).
                        "y1_px": x1_px, "y2_px": x1_px,
                        "y1_py": y1_py, "y2_py": y2_py,
                        # Values from the four typed fields — no more
                        # "dragged to 250 but still labeled 200" mismatch.
                        "x1_val": v_x1, "x2_val": v_x2,
                        "y1_val": v_y1, "y2_val": v_y2,
                    })
                    st.session_state[ax_key] = (new_axis, detections, ocr_results)
                    st.session_state["_show_values_after_apply"] = True
                    # Bump rev so downstream widgets refresh.
                    for k in list(st.session_state):
                        if k.startswith(f"rev_{img_key}"):
                            st.session_state[k] += 1
                    st.rerun()

        # ---- Numeric pixel edit (formerly a separate expander below) ----
        # Consolidated here so the whole calibration section lives in one
        # 2-column block. Value inputs above (axpick_* keys) are the
        # single source of truth for data-space values; this block only
        # adds pixel positions + log-scale + a typed-pixel Apply button.
        if W_img is not None and H_img is not None and rev_key is not None:
            st.markdown("---")
            st.markdown("**🔢 Numeric pixel edit**")
            st.caption(
                "Type exact pixel positions or toggle log scale, then "
                "press **Apply**. Values above are reused as-is."
            )
            pr1_c1, pr1_c2 = st.columns(2)
            with pr1_c1:
                nx1p = st.number_input(
                    "X1 pixel (from left)", min_value=0, max_value=W_img,
                    value=int(round(float(axis_config["x1_px"]))),
                    key=f"ax_x1p_{img_key}",
                )
            with pr1_c2:
                nx2p = st.number_input(
                    "X2 pixel (from left)", min_value=0, max_value=W_img,
                    value=int(round(float(axis_config["x2_px"]))),
                    key=f"ax_x2p_{img_key}",
                )
            pr2_c1, pr2_c2 = st.columns(2)
            with pr2_c1:
                ny1p = st.number_input(
                    "Y1 pixel (from top)", min_value=0, max_value=H_img,
                    value=int(round(float(axis_config["y1_py"]))),
                    key=f"ax_y1p_{img_key}",
                )
            with pr2_c2:
                ny2p = st.number_input(
                    "Y2 pixel (from top)", min_value=0, max_value=H_img,
                    value=int(round(float(axis_config["y2_py"]))),
                    key=f"ax_y2p_{img_key}",
                )
            log_c1, log_c2 = st.columns(2)
            with log_c1:
                nxlog = st.checkbox(
                    "X is log scale",
                    value=bool(axis_config.get("xIsLogScale", False)),
                    key=f"ax_xlog_{img_key}",
                )
            with log_c2:
                nylog = st.checkbox(
                    "Y is log scale",
                    value=bool(axis_config.get("yIsLogScale", False)),
                    key=f"ax_ylog_{img_key}",
                )

            st.caption(
                f"Pending — X: `{v_x1:g}` @ px `{nx1p}` → "
                f"`{v_x2:g}` @ px `{nx2p}` · "
                f"Y: `{v_y1:g}` @ py `{ny1p}` → "
                f"`{v_y2:g}` @ py `{ny2p}` · "
                f"log X={'on' if nxlog else 'off'}, "
                f"Y={'on' if nylog else 'off'}"
            )

            apply_c, redetect_c = st.columns(2)
            with apply_c:
                if st.button("💾 Apply", key=f"ax_apply_{img_key}",
                             use_container_width=True):
                    new_axis = dict(axis_config)
                    new_axis.update({
                        "x1_val": v_x1, "x2_val": v_x2,
                        "y1_val": v_y1, "y2_val": v_y2,
                        "x1_px": float(nx1p), "x2_px": float(nx2p),
                        "x1_py": float(ny1p), "x2_py": float(ny1p),
                        "y1_px": float(nx1p), "y2_px": float(nx1p),
                        "y1_py": float(ny1p), "y2_py": float(ny2p),
                        "xIsLogScale": bool(nxlog),
                        "yIsLogScale": bool(nylog),
                    })
                    st.session_state[ax_key] = (
                        new_axis, detections, ocr_results)
                    st.session_state["_show_values_after_apply"] = True
                    st.session_state[rev_key] = rev + 1
                    st.rerun()
            with redetect_c:
                if st.button("↩︎ Re-detect", key=f"ax_redetect_{img_key}",
                             disabled=chartdete_module is None,
                             use_container_width=True):
                    st.session_state.pop(ax_key, None)
                    st.rerun()

            if ocr_results:
                ocr_text = []
                if 'xlabels' in ocr_results:
                    x_vals = [f"{l['value']}" for l in ocr_results['xlabels']
                              if l['value'] is not None]
                    ocr_text.append(f"X: [{', '.join(x_vals)}]")
                if 'ylabels' in ocr_results:
                    y_vals = [f"{l['value']}" for l in ocr_results['ylabels']
                              if l['value'] is not None]
                    ocr_text.append(f"Y: [{', '.join(y_vals)}]")
                st.caption("OCR ticks — " + ' | '.join(ocr_text))


def _render_single_image_pipeline(img, name, infer_module, chartdete_module, config):
    """Existing single-image workflow, refactored to accept a preloaded image."""
    show_visualization = config["show_visualization"]
    auto_axis = config["auto_axis"]
    sort_mode = config["sort_mode"]
    downsample_mode = config["downsample_mode"]
    fixed_step = config["fixed_step"]
    max_points = config["max_points"]

    status_placeholder = st.empty()
    if name.startswith("clipboard_"):
        status_placeholder.success(f"Pasted from clipboard ({img.shape[1]}x{img.shape[0]})")

    if True:

        # Initialize axis detection variables
        axis_config = None
        detections = None
        ocr_results = None

        # Display columns - show input image immediately
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Input Image")
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Size: {img.shape[1]} x {img.shape[0]} pixels")

        with col2:
            # Create placeholders for dynamic updates
            st.subheader("Extraction Result")
            viz_placeholder = st.empty()
            summary_placeholder = st.empty()
            caption_placeholder = st.empty()

        st.divider()

        # Placeholder for axis calibration results (outside columns)
        axis_placeholder = st.empty()

        # ---- Session-state per image: preserve extraction + user edits ----
        img_bytes_key = hashlib.md5(img.tobytes()).hexdigest()[:12]
        ss_key = f"series_{img_bytes_key}"
        ax_key = f"axis_{img_bytes_key}"
        rev_key = f"rev_{img_bytes_key}"
        # Per-image extraction / resampling params. Rendered as widgets
        # down in the Curves section, but read here so extraction (which
        # runs before Curves) uses the latest value from the previous rerun.
        mask_ext_key = f"mask_ext_{img_bytes_key}"
        grid_step_key = f"x_grid_{img_bytes_key}"
        mask_extend_px = int(st.session_state.get(mask_ext_key, 0))
        x_step_val = float(st.session_state.get(grid_step_key, 0.0) or 0.0)
        # Raw extraction cache keyed by (image, extraction params). This is the
        # important fix — LineFormer inference used to fire on every rerun,
        # even when nothing had changed, so every canvas click / Apply / mode
        # switch re-ran a 5-15 s pipeline and the Extraction Result appeared to
        # "blink" as the spinner and result alternated.
        raw_key = (f"raw_{img_bytes_key}_{downsample_mode}_"
                   f"{fixed_step}_{max_points}_{sort_mode}_"
                   f"ext{mask_extend_px}")

        if raw_key not in st.session_state:
            # First time we've seen this image (or a params change) — run the
            # pipeline once and cache the sorted series.
            with status_placeholder.container():
                with st.spinner("⏳ Extracting lines (LineFormer)…"):
                    data_series, _raw_lines = extract_lines(
                        infer_module, img, downsample_mode, fixed_step,
                        max_points, mask_extend_px=mask_extend_px,
                    )
                    data_series = sort_data_series(data_series, sort_mode)
            st.session_state[raw_key] = data_series
        data_series = st.session_state[raw_key]

        # A monotonically increasing revision the visual editor / axis editor
        # bump whenever they write to session_state — so widgets whose data is
        # driven from outside (data_editor especially, which caches per-key
        # user edits) can be forced to re-instantiate with fresh data.
        if ss_key not in st.session_state:
            st.session_state[ss_key] = copy.deepcopy(data_series)
        if rev_key not in st.session_state:
            st.session_state[rev_key] = 0
        edited_series = st.session_state[ss_key]
        rev = st.session_state[rev_key]

        # NOTE: no initial viz render here — we wait until after axis detection
        # so viz_placeholder is written exactly once per rerun, with the final
        # axis_config baked in. The double-render was overwriting Applied
        # calibration edits back to the auto-detected (or None) state.

        # Show line summary
        total_points = sum(len(s['points']) for s in edited_series)
        line_pts = [len(s['points']) for s in edited_series]
        summary_placeholder.success(f"**{len(edited_series)} lines** detected ({total_points} points total)")
        caption_placeholder.caption(f"Points per line: {', '.join(map(str, line_pts))}")

        # Step 2: Run axis detection (slower, OCR-heavy) - with spinner
        if auto_axis and chartdete_module is not None:
            if ax_key not in st.session_state:
                with status_placeholder.container():
                    with st.spinner("🔍 Detecting axis labels (ChartDete + OCR)..."):
                        axis_config, detections, ocr_results = detect_axis_calibration(
                            chartdete_module, img
                        )
                st.session_state[ax_key] = (axis_config, detections, ocr_results)
            axis_config, detections, ocr_results = st.session_state[ax_key]
            status_placeholder.empty()
        else:
            status_placeholder.empty()

        # ---- Axis calibration: editable ----
        H_img, W_img = img.shape[:2]
        # Seed a manual calibration if auto-detection failed / was disabled.
        if axis_config is None and ax_key not in st.session_state:
            axis_config = {
                "x1_px": W_img * 0.10, "x1_py": H_img * 0.90, "x1_val": 0.0,
                "x2_px": W_img * 0.90, "x2_py": H_img * 0.90, "x2_val": 1.0,
                "y1_px": W_img * 0.10, "y1_py": H_img * 0.90, "y1_val": 0.0,
                "y2_px": W_img * 0.10, "y2_py": H_img * 0.10, "y2_val": 1.0,
                "xIsLogScale": False, "yIsLogScale": False,
            }
            st.session_state[ax_key] = (axis_config, None, None)

        if axis_config is not None:
            with axis_placeholder.container():
                # All calibration UI (drag markers, value inputs, pixel edit,
                # apply/re-detect, OCR reference) is now consolidated inside
                # _render_axis_picker's 2-column layout.
                _render_axis_picker(
                    img, axis_config, ax_key,
                    img_bytes_key, detections, ocr_results,
                    W_img=W_img, H_img=H_img, rev_key=rev_key, rev=rev,
                    chartdete_module=chartdete_module,
                )
        elif auto_axis:
            axis_placeholder.warning(
                "Could not auto-detect axis calibration. Enable manual "
                "calibration below or turn OFF **Auto-detect axis** in the "
                "sidebar to enter it by hand.")

        # ---- ✦ Claude assistance ----
        api_key = (st.session_state.get("vlm_api_key", "")
                   or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        with st.expander("✦ Claude assistance (axis names, legend labels)",
                         expanded=False):
            if not api_key:
                st.caption("Set ANTHROPIC_API_KEY in the Claude + KMDS tab "
                           "(or as an env var) to unlock these buttons.")
            axis_props_key = f"axis_props_{img_bytes_key}"
            legend_key = f"legend_names_{img_bytes_key}"
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✦ Read axis names + units",
                             disabled=not api_key,
                             key=f"vlm_axes_{img_bytes_key}"):
                    with st.spinner("Claude reading axis properties…"):
                        try:
                            from vlm_verifier import VLMVerifier
                            v = VLMVerifier(api_key=api_key)
                            props = v.read_axis_properties(img)
                            st.session_state[axis_props_key] = props
                        except Exception as e:
                            st.error(f"Claude axis read failed: {e}")
                if axis_props_key in st.session_state:
                    st.write(st.session_state[axis_props_key])
            with c2:
                if st.button("✦ Label curves from legend",
                             disabled=not api_key,
                             key=f"vlm_legend_{img_bytes_key}"):
                    with st.spinner("Claude matching curves to legend entries…"):
                        try:
                            from vlm_verifier import VLMVerifier
                            v = VLMVerifier(api_key=api_key)
                            names = v.label_lines_by_legend(img, edited_series)
                            st.session_state[legend_key] = names
                        except Exception as e:
                            st.error(f"Claude legend labeling failed: {e}")
                if legend_key in st.session_state:
                    for i, nm in enumerate(st.session_state[legend_key]):
                        st.write(f"Line {i+1}: **{nm}**")

        # ---- (Curves section was here — moved below Edit Points so the
        # primary editing surface (SD embed) comes first. Keep rendering
        # the Curves content later; the top viz_placeholder is still
        # populated by draw_points_on_image inside that block.)
        legend_names = st.session_state.get(f"legend_names_{img_bytes_key}", [])
        options = ["all"] + list(range(len(edited_series)))

        def _curve_label(opt):
            if opt == "all":
                return "All curves"
            i = opt
            nm = (legend_names[i] if i < len(legend_names) and legend_names[i]
                  else None)
            base = f"Line {i+1}" + (f" — {nm}" if nm else "")
            return f"{base}  ({len(edited_series[i]['points'])} pts)"

        # ---- Build project data (needed by SD embed + exports) ----
        # Must run BEFORE Edit Points below. The user's manual tweaks in
        # the Curves section further down flow back here via session_state
        # on the next rerun.
        project_json = convert_to_starry_digitizer_format(
            edited_series, img.shape, axis_config
        )
        wpd_json = convert_to_wpd_format(
            edited_series, img.shape, axis_config
        )
        zip_buffer = create_starry_digitizer_zip(img, project_json)
        base_name = os.path.splitext(name)[0]
        tar_buffer = create_wpd_tar(img, wpd_json, project_name=base_name)
        timestamp_str = datetime.now().strftime('%Y%m%d-%H%M%S')
        zip_filename = f"sd-{timestamp_str}.zip"
        tar_filename = f"wpd-{timestamp_str}.tar"

        # Pre-compute the highlighted result image (viz_placeholder is still
        # at the top — Curves selection updates it even though the Curves
        # section itself now renders below Edit Points).
        show_vals = (config.get("show_calibration_values", False)
                     or st.session_state.get("_show_values_after_apply", False))
        if show_visualization:
            result_img = draw_points_on_image(
                img, edited_series, axis_config,
                show_calibration=config.get("show_calibration", True),
                show_calibration_values=show_vals,
                show_line_numbers=True,
                highlight_idx=None,
                line_indices=list(range(len(edited_series))),
                total_lines=len(edited_series),
            )
            viz_placeholder.image(
                cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

        st.divider()

        # ---- Embedded StarryDigitizer with auto-loaded project ----
        # Primary editing surface.
        st.subheader("Edit points")
        import streamlit.components.v1 as components
        import base64
        zip_b64 = base64.b64encode(zip_buffer.getvalue()).decode('ascii')
        # Fork with postMessage bridge:
        # https://github.com/atsumitanaka/starry-digitizer
        embed_html = f"""
<style>
  #sd-frame {{ width:100%; height:680px; border:0; }}
  #sd-status {{ font: 12px/1.3 sans-serif; color:#555; margin:2px 0 6px;
    padding: 4px 8px; background:#f5f5f5; border-radius:4px; }}
</style>
<div id="sd-status">⏳ Loading StarryDigitizer…</div>
<iframe id="sd-frame"
        src="https://starry-digitizer.vercel.app/"
        allow="clipboard-read; clipboard-write"></iframe>
<script>
(function() {{
  const ZIP_B64 = "{zip_b64}";
  const frame = document.getElementById('sd-frame');
  const status = document.getElementById('sd-status');

  let loaded = false;
  let attempts = 0;

  function sendProject(trigger) {{
    if (loaded) return;
    attempts += 1;
    status.textContent = `📤 Sending project (attempt ${{attempts}}, via ${{trigger}})…`;
    try {{
      frame.contentWindow.postMessage(
        {{ type: 'load-project', zipBase64: ZIP_B64 }},
        '*'
      );
    }} catch (e) {{
      status.textContent = '❌ postMessage failed: ' + e.message;
    }}
  }}

  window.addEventListener('message', (event) => {{
    if (!event.data || typeof event.data !== 'object') return;
    if (event.data.type === 'starrydigitizer-ready') {{
      sendProject('ready');
    }} else if (event.data.type === 'starrydigitizer-loaded') {{
      loaded = true;
      status.textContent = '✅ Project loaded — edit in the panel below.';
    }} else if (event.data.type === 'starrydigitizer-error') {{
      status.textContent = '❌ ' + (event.data.message || 'Load failed');
    }}
  }});

  // Multiple triggers so at least one lands:
  // 1) iframe.onload — fires when the SD document finishes loading
  frame.addEventListener('load', () => {{
    setTimeout(() => sendProject('onload'), 1200);
  }});
  // 2) Blind retries in case ready / onload were missed entirely
  setTimeout(() => sendProject('retry-3s'), 3000);
  setTimeout(() => sendProject('retry-7s'), 7000);
  setTimeout(() => {{
    if (!loaded) status.textContent =
      '⚠️ No load confirmation after 10s. Try refreshing or drag the ZIP manually.';
  }}, 10000);
}})();
</script>
"""
        components.html(embed_html, height=740)

        # ---- Alternative editor: wpd-auto on starryai (NIMS intranet) ----
        # wpd-auto sends X-Frame-Options:DENY, so a local Chrome extension
        # at ~/Documents/strip-xfo-starryai/ strips that header for this
        # host (install once via chrome://extensions → Load unpacked).
        # Without the extension the iframe stays blank; the TAR download
        # + new-tab link below still work.
        st.markdown("**Alternative editor — wpd-auto (NIMS):**")
        st.download_button(
            label="📊 Download WPD TAR",
            data=tar_buffer.getvalue(),
            file_name=tar_filename,
            mime="application/x-tar",
            help="Load this in wpd-auto: File → Load Project → drag the TAR.",
            key=f"wpd_tar_dl_edit_{img_bytes_key}",
            use_container_width=True,
        )
        _wpd_src = _wpd_auto_base()
        _wpd_bust = st.session_state.get("_wpd_iframe_bust", 0)
        if st.button("🔄 wpd-auto iframe を再読み込み",
                     key="wpd_iframe_reload_1"):
            st.session_state["_wpd_iframe_bust"] = _wpd_bust + 1
            st.rerun()
        _wpd_src_busted = (f"{_wpd_src}?_={_wpd_bust}"
                           if _wpd_bust else _wpd_src)
        components.html(
            f"""
<style>
  #wpda-frame {{ width:100%; height:720px; border:1px solid #ddd; border-radius:4px; }}
  #wpda-fallback {{ font: 12px/1.3 sans-serif; color:#555; margin:4px 0;
    padding: 4px 8px; background:#fff8dc; border-radius:4px; }}
</style>
<div id="wpda-fallback">
  Blank frame? Install the local Chrome extension at
  <code>~/Documents/strip-xfo-starryai/</code>
  (chrome://extensions → Developer mode → Load unpacked),
  then reload. Or use the new-tab link below.
</div>
<iframe id="wpda-frame"
        src="{_wpd_src_busted}"
        allow="clipboard-read; clipboard-write"></iframe>
""",
            height=780,
        )
        st.link_button(
            "🔗 Open wpd-auto in a new tab",
            _wpd_src,
            help="Fallback if the embedded frame above is blocked.",
            use_container_width=True,
        )
        st.caption(
            "Workflow: Download TAR → File → Load Project in the frame above "
            "(or in the new tab) → drag the TAR. "
            f"現在の wpd-auto バックエンド: `{_wpd_src}`"
        )

        st.divider()

        # ---- CSV quick export (kept close to the editor for convenience) ----
        csv_lines = ["line,x,y"]
        for li, s in enumerate(edited_series, 1):
            for p in s["points"]:
                if axis_config is not None:
                    x, y = _pixel_to_data(p[0], p[1], axis_config)
                else:
                    x, y = float(p[0]), float(p[1])
                csv_lines.append(f"{li},{x:.6g},{y:.6g}")
        csv_bytes = "\n".join(csv_lines).encode("utf-8")
        st.download_button(
            label=f"⬇️ Combined CSV (all {len(edited_series)} lines, "
                  f"{'data' if axis_config else 'pixel'} coords)",
            data=csv_bytes,
            file_name=f"{base_name}_curves.csv",
            mime="text/csv",
            key=f"csv_dl_{img_bytes_key}",
        )

        st.divider()

        # ---- Verify / tweak (formerly the "Curves" section) ----
        # Controls row: X-grid step, Extend-mask, Resample, Reset — all
        # live right next to the Resample button so the related settings
        # and the action are discovered together.
        can_resample = x_step_val > 0 and axis_config is not None
        ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1, 1, 1.4, 1])
        with ctrl_c1:
            st.number_input(
                "X grid step (data-space, 0=off)",
                min_value=0.0, step=1.0, format="%.6g",
                value=x_step_val,
                key=grid_step_key,
                help="Resample X values to multiples of this step after "
                     "axis calibration. 0 disables.",
            )
        with ctrl_c2:
            st.slider(
                "Extend mask (px)",
                min_value=0, max_value=20, value=mask_extend_px,
                key=mask_ext_key,
                help="Horizontally dilate each LineFormer mask by N "
                     "pixels before extraction. Recovers edge points "
                     "that the model dropped. 3-5 is a good start.",
            )
        with ctrl_c3:
            if st.button(
                    f"🔁 Resample to X grid"
                    + (f" (step={x_step_val:g})" if x_step_val > 0 else ""),
                    key=f"resample_x_{img_bytes_key}",
                    disabled=not can_resample,
                    help=("Replace each curve's points with values on "
                          "X = k · step (interpolated Y). Needs a step > 0 "
                          "and a valid axis calibration."),
                    use_container_width=True):
                st.session_state[ss_key] = resample_curves_by_x_grid(
                    edited_series, axis_config, x_step_val)
                st.session_state[rev_key] = rev + 1
                st.rerun()
        with ctrl_c4:
            if st.button("↩︎ Reset all lines",
                         key=f"reset_all_{img_bytes_key}",
                         use_container_width=True,
                         help="Restore every line to the raw auto-detected "
                              "extraction."):
                st.session_state[ss_key] = copy.deepcopy(data_series)
                for k in list(st.session_state):
                    if k.startswith(f"delline_arm_{img_bytes_key}"):
                        st.session_state.pop(k, None)
                st.rerun()

        sel = st.selectbox(
            "Isolate / edit a single line (optional)",
            options, index=0,
            format_func=_curve_label,
            key=f"curve_sel_{img_bytes_key}",
            help="Pick a single line to isolate it in the top chart and "
                 "edit its X/Y points below.",
        )

        if sel != "all":
            idx = int(sel)
            # Repaint top viz with just the selected line highlighted.
            if show_visualization:
                hl_img = draw_points_on_image(
                    img, [edited_series[idx]], axis_config,
                    show_calibration=config.get("show_calibration", True),
                    show_calibration_values=show_vals,
                    show_line_numbers=True,
                    highlight_idx=idx,
                    line_indices=[idx],
                    total_lines=len(edited_series),
                )
                viz_placeholder.image(
                    cv2.cvtColor(hl_img, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

            pts_px = edited_series[idx]["points"]
            if axis_config is not None:
                rows = [_pixel_to_data(p[0], p[1], axis_config) for p in pts_px]
                cols_ = ("X", "Y")
                cal_note = "data-space (calibrated)"
            else:
                rows = [(float(p[0]), float(p[1])) for p in pts_px]
                cols_ = ("X_px", "Y_px")
                cal_note = "pixel coords (no calibration)"
            df = pd.DataFrame(rows, columns=cols_)

            table_col, actions_col = st.columns([3, 2])
            with table_col:
                st.caption(
                    f"Line {idx+1} — {len(rows)} pts · {cal_note}. "
                    "Edit cells, add rows at the bottom, or check + Delete "
                    "to remove."
                )
                edited_df = st.data_editor(
                    df, num_rows="dynamic", use_container_width=True,
                    key=(f"editor_{img_bytes_key}_{idx}_r"
                         f"{st.session_state.get(rev_key, rev)}"),
                    column_config={c: st.column_config.NumberColumn(
                        c, format="%.6g") for c in cols_},
                )
                new_pts = []
                for row in edited_df.itertuples(index=False):
                    try:
                        x, y = float(row[0]), float(row[1])
                    except (TypeError, ValueError):
                        continue
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    if axis_config is not None:
                        px, py = _data_to_pixel(x, y, axis_config)
                    else:
                        px, py = x, y
                    new_pts.append([float(px), float(py)])

                if len(new_pts) != len(pts_px):
                    st.info(
                        f"Pending: {len(new_pts)} points (was {len(pts_px)}). "
                        "Press **Apply edits**."
                    )

            with actions_col:
                st.markdown("**Actions**")
                if st.button("💾 Apply edits",
                             key=f"apply_{img_bytes_key}_{idx}",
                             type="primary",
                             use_container_width=True):
                    st.session_state[ss_key][idx]["points"] = new_pts
                    st.rerun()
                if st.button("↩︎ Reset this line",
                             key=f"reset_{img_bytes_key}_{idx}",
                             help="Restore this line's auto-detected points.",
                             use_container_width=True):
                    st.session_state[ss_key][idx]["points"] = copy.deepcopy(
                        data_series[idx]["points"])
                    st.rerun()

                arm_key = f"delline_arm_{img_bytes_key}_{idx}"
                if st.session_state.get(arm_key):
                    if st.button(f"⚠️ Confirm delete Line {idx+1}",
                                 key=f"del_confirm_{img_bytes_key}_{idx}",
                                 use_container_width=True):
                        del st.session_state[ss_key][idx]
                        st.session_state.pop(arm_key, None)
                        sel_key = f"curve_sel_{img_bytes_key}"
                        st.session_state.pop(sel_key, None)
                        st.session_state[rev_key] = rev + 1
                        st.rerun()
                    if st.button("Cancel",
                                 key=f"del_cancel_{img_bytes_key}_{idx}",
                                 use_container_width=True):
                        st.session_state.pop(arm_key, None)
                        st.rerun()
                else:
                    if st.button(f"🗑 Delete entire Line {idx+1}",
                                 key=f"del_line_{img_bytes_key}_{idx}",
                                 help="Remove this line from the extraction.",
                                 use_container_width=True):
                        st.session_state[arm_key] = True
                        st.rerun()

        st.divider()

        # ---- Everything else lives inside a single collapsed section so it
        # stays out of the way. ----
        with st.expander("📁 Other exports & previews", expanded=False):
            col_dl1, col_dl2, col_dl3 = st.columns(3)

            with col_dl1:
                st.download_button(
                    label="📦 StarryDigitizer (.zip)",
                    data=zip_buffer.getvalue(),
                    file_name=zip_filename,
                    mime="application/zip",
                    help="Backup of the current extraction — the same "
                         "ZIP that is auto-loaded into the embedded "
                         "editor above.",
                )

            with col_dl2:
                st.download_button(
                    label="📊 WebPlotDigitizer (.tar)",
                    data=tar_buffer.getvalue(),
                    file_name=tar_filename,
                    mime="application/x-tar",
                    help="TAR with project folder structure"
                )

            with col_dl3:
                if show_visualization:
                    _, buffer = cv2.imencode('.png', result_img)
                    st.download_button(
                        label="🖼️ Visualization (.png)",
                        data=buffer.tobytes(),
                        file_name=f"{base_name}_result.png",
                        mime="image/png"
                    )

            st.caption(
                "WebPlotDigitizer alternative: Download TAR → Open "
                "[WPD](https://apps.automeris.io/wpd4/) → File → Load "
                "Project (.tar)"
            )

            # Nested expanders aren't allowed in Streamlit — use tabs
            # so the two JSON previews still coexist inside this section.
            prev_sd_tab, prev_wpd_tab = st.tabs([
                "project.json (StarryDigitizer)",
                "wpd.json (WebPlotDigitizer)",
            ])
            with prev_sd_tab:
                json_str = json.dumps(project_json, indent=2,
                                      ensure_ascii=False)
                if len(json_str) > 5000:
                    st.code(json_str[:5000] + "\n... (truncated)",
                            language="json")
                else:
                    st.code(json_str, language="json")
            with prev_wpd_tab:
                wpd_preview = json.dumps(wpd_json, indent=2,
                                         ensure_ascii=False)
                if len(wpd_preview) > 5000:
                    st.code(wpd_preview[:5000] + "\n... (truncated)",
                            language="json")
                else:
                    st.code(wpd_preview, language="json")


def single_image_tab(infer_module, chartdete_module, config):
    """Tab 1: single chart image → line extraction (the original workflow)."""
    if infer_module is None:
        st.warning("⚠️ LineFormer weights are missing. Open the 🧠 Models tab "
                   "and download them first.")
        return
    st.markdown("Upload a chart image (or paste from the clipboard) to extract line data.")
    img, name = _get_input_image(key_prefix="single")
    if img is not None:
        _render_single_image_pipeline(img, name, infer_module, chartdete_module, config)


def pdf_gallery_tab(infer_module, chartdete_module, config):
    """Tab 2: upload a PDF, gallery-select figures, digitize per figure."""
    if infer_module is None:
        st.warning("⚠️ LineFormer weights are missing. Open the 🧠 Models tab "
                   "and download them first.")
        return
    st.markdown("Upload a paper PDF — every chart figure is detected and shown as a gallery.")
    try:
        import pdf_figures  # noqa: F401
    except Exception as e:
        st.error(f"PDF support unavailable: {e}")
        return

    pdf_file = st.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader")
    if pdf_file is None:
        st.info("Waiting for a PDF…")
        return

    if ("pdf_bytes" not in st.session_state
            or st.session_state.get("pdf_name") != pdf_file.name):
        st.session_state["pdf_bytes"] = pdf_file.getvalue()
        st.session_state["pdf_name"] = pdf_file.name
        st.session_state.pop("pdf_figures_cache", None)

    if "pdf_figures_cache" not in st.session_state:
        with st.spinner("Extracting figures from PDF…"):
            import tempfile, pdf_figures as pf
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(st.session_state["pdf_bytes"])
                pdf_path = tmp.name
            try:
                figs = list(pf.extract_figures(pdf_path))
                st.session_state["pdf_figures_cache"] = figs
            except Exception as e:
                st.error(f"Failed to extract figures: {e}")
                return

    figs = st.session_state["pdf_figures_cache"]
    if not figs:
        st.warning("No chart figures were detected in this PDF.")
        return

    st.success(f"Detected {len(figs)} figure(s).")
    cols = st.columns(4)
    for i, (fig_bgr, meta) in enumerate(figs):
        with cols[i % 4]:
            st.image(cv2.cvtColor(fig_bgr, cv2.COLOR_BGR2RGB),
                     caption=f"#{i+1} p.{meta.get('page','?')}",
                     use_container_width=True)
            if st.button(f"Digitize #{i+1}", key=f"pdf_fig_btn_{i}"):
                st.session_state["pdf_selected_idx"] = i

    sel = st.session_state.get("pdf_selected_idx")
    if sel is not None and 0 <= sel < len(figs):
        st.divider()
        st.subheader(f"Figure #{sel+1}")
        fig_bgr, fig_meta = figs[sel]
        base = f"{os.path.splitext(st.session_state['pdf_name'])[0]}_fig{sel+1}.png"
        _render_single_image_pipeline(fig_bgr, base, infer_module, chartdete_module, config)


def paper_to_wpda_tab(config):
    """Paper PDF → figure gallery → optional ROI → wpd-auto handoff.

    No LineFormer / no ChartDete: the figure image (or a cropped ROI) is
    handed to wpd-auto (starryai) where the user does axis calibration and
    point picking. One tab replaces the Single-Image + PDF-Gallery pair for
    the wpd-auto-centric workflow.
    """
    _wpd_base = _wpd_auto_base()
    st.markdown(
        "論文 PDF をドロップ → 自動で抽出された図を選ぶ → "
        "そのまま or マウスドラッグで切り出して → "
        f"[wpd-auto]({_wpd_base}) に送ります。"
    )

    try:
        import pdf_figures as _pf  # noqa: F401
    except Exception as e:
        st.error(f"PDF support unavailable: {e}")
        return

    ss = st.session_state
    k_bytes, k_name = "paper_wpda_pdf_bytes", "paper_wpda_pdf_name"
    k_figs, k_sel = "paper_wpda_figs", "paper_wpda_sel"
    k_mode = "paper_wpda_mode_extract"
    pdf_file = st.file_uploader(
        "論文 PDF", type=["pdf"], key="paper_wpda_pdf",
        help="Claude + KMDS タブでアップ済ならそれが自動で使われます",
    )
    if pdf_file is not None:
        if ss.get(k_name) != pdf_file.name:
            ss[k_bytes] = pdf_file.getvalue()
            ss[k_name] = pdf_file.name
            ss.pop(k_figs, None)
            ss.pop(k_sel, None)
    if not ss.get(k_bytes):
        st.info("PDF をここにドロップしてください。")
        return
    # Invalidate figure cache when PDF changes.
    if ss.get("_paper_wpda_prev_name") != ss.get(k_name):
        ss["_paper_wpda_prev_name"] = ss.get(k_name)
        ss.pop(k_figs, None)
        ss.pop(k_sel, None)

    extract_mode = st.radio(
        "図の抽出方式",
        options=["埋め込み画像", "ページ全体", "DocLayout",
                 "MinerU (サブパネル分割、推奨)"],
        horizontal=True, key=k_mode, index=3,
        help="MinerU: sd3 と同じ PP-DocLayoutV2、composite 図をサブパネルに分割 "
             "(ローカル、無料、別 venv で動作)",
    )
    if ss.get("_paper_wpda_last_mode") != extract_mode:
        ss["_paper_wpda_last_mode"] = extract_mode
        ss.pop(k_figs, None)
        ss.pop(k_sel, None)

    if k_figs not in ss:
        import tempfile
        with st.spinner(f"図を抽出中… (mode={extract_mode})"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(ss[k_bytes])
                pdf_path = tmp.name
            try:
                if extract_mode == "埋め込み画像":
                    import pdf_figures as pf
                    ss[k_figs] = list(pf.extract_figures(pdf_path))
                elif extract_mode.startswith("DocLayout"):
                    import pdf_figures as pf
                    if not pf.doclayout_available():
                        st.error("DocLayout-YOLO が入っていません。")
                        return
                    ss[k_figs] = list(pf.extract_figures_via_doclayout(
                        pdf_path, dpi=200, conf=0.20,
                        classes=("figure",),
                    ))
                elif extract_mode.startswith("MinerU"):
                    import pdf_figures as pf
                    if not pf.mineru_subprocess_available():
                        st.error("MinerU runner がセットアップされていません。"
                                 "src/mineru_runner/.venv を作成してください。")
                        return
                    ss[k_figs] = list(pf.extract_figures_via_mineru_subprocess(
                        pdf_path, dpi=200, conf=0.45, verbose=True,
                    ))
                else:  # ページ全体
                    import fitz as _fitz
                    zoom = 180 / 72.0
                    mat = _fitz.Matrix(zoom, zoom)
                    page_figs = []
                    doc = _fitz.open(pdf_path)
                    for pi, page in enumerate(doc, 1):
                        pix = page.get_pixmap(matrix=mat, alpha=False)
                        arr = np.frombuffer(pix.samples, dtype=np.uint8
                                            ).reshape(pix.height, pix.width, pix.n)
                        if pix.n == 3:
                            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                        elif pix.n == 4:
                            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                        page_figs.append((arr, {"page": pi, "mode": "page"}))
                    doc.close()
                    ss[k_figs] = page_figs
            except Exception as e:
                st.error(f"Figure extraction failed: {e}")
                return

    figs = ss[k_figs]
    if not figs:
        st.warning("この PDF から図を抽出できませんでした。")
        return

    st.success(f"{len(figs)} 枚の図を検出。ボタンで選択/解除。")

    captions = [f"#{i+1} (p.{m.get('page','?')})" for i, (_, m) in enumerate(figs)]
    k_multi = "paper_wpda_multi_sel"
    if k_multi not in ss:
        ss[k_multi] = []

    import base64 as _b64g
    CELL_H = 160  # fixed image area height — keeps all cells aligned

    n_cols = min(6, len(figs))
    img_cols = st.columns(n_cols)
    for i, (fig_bgr, meta) in enumerate(figs):
        with img_cols[i % n_cols]:
            h, w = fig_bgr.shape[:2]
            tw = 240
            if w > tw:
                scale = tw / w
                thumb = cv2.resize(fig_bgr, (tw, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            else:
                thumb = fig_bgr
            ok, buf = cv2.imencode(".png", thumb)
            if not ok:
                continue
            b64 = _b64g.b64encode(buf.tobytes()).decode("ascii")
            is_sel = i in ss[k_multi]
            border = ("3px solid #ff4b4b" if is_sel
                      else "1px solid #e0e0e0")
            bg = "#fff5f5" if is_sel else "#fff"
            # Fixed-height box with image centered via flex
            st.markdown(
                f'<div style="border:{border}; background:{bg}; '
                f'padding:4px; border-radius:6px; margin-bottom:4px; '
                f'height:{CELL_H + 20}px; display:flex; '
                f'flex-direction:column; align-items:center; '
                f'justify-content:space-between; box-sizing:border-box;">'
                f'<div style="width:100%; height:{CELL_H}px; display:flex; '
                f'align-items:center; justify-content:center; overflow:hidden;">'
                f'<img src="data:image/png;base64,{b64}" '
                f'style="max-width:100%; max-height:100%; object-fit:contain; '
                f'display:block;" />'
                f'</div>'
                f'<div style="font-size:11px; color:#555; text-align:center; '
                f'margin-top:2px;">{captions[i]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            btn_label = "✓ 選択中" if is_sel else "選択"
            btn_type = "primary" if is_sel else "secondary"
            if st.button(btn_label, key=f"paper_wpda_sel_{i}",
                         use_container_width=True, type=btn_type):
                if is_sel:
                    ss[k_multi].remove(i)
                else:
                    ss[k_multi].append(i)
                st.rerun()

    multi_sel = ss[k_multi]

    select_all_col, clear_col, _spacer = st.columns([1, 1, 4])
    with select_all_col:
        if st.button("すべて選択", use_container_width=True,
                     key="paper_wpda_sel_all"):
            ss[k_multi] = list(range(len(figs)))
            st.rerun()
    with clear_col:
        if st.button("選択解除", use_container_width=True,
                     key="paper_wpda_sel_clear"):
            ss[k_multi] = []
            st.rerun()

    st.divider()
    # ── Step 2: Auto digitize + create works in wpd-auto ──
    st.subheader("2. Auto digitize → wpd-auto へ登録")
    # Prefill from the sidebar session user so the wpd-auto X-WPD-User
    # header and the local DB file both use the same identity. The user
    # can still override it here (e.g. to post to wpd-auto under a
    # different name without switching DBs).
    user_col, btn_col = st.columns([1, 3])
    with user_col:
        batch_user = st.text_input(
            "wpd-auto user",
            value=_current_user(),
            key="paper_wpda_batch_user",
            help="サイドバー「👤 ユーザー」と合わせておくのが推奨。"
                 "ここだけ変えると wpd-auto 上では別名で、"
                 "ローカル DB は元のユーザー名のままになります。",
        )
    with btn_col:
        st.write("")
        run_btn = st.button(
            f"🤖 {len(multi_sel)} 件を Auto digitize → wpd-auto 作成",
            disabled=not multi_sel, type="primary",
            use_container_width=True, key="paper_wpda_auto_batch",
            help="各図を extract + calibrate → キャリブ+点付き wpd-auto work として "
                 "作成。下の iframe で確認・手動修正、最後に全件取り込み CSV。",
        )
    extract_method = st.radio(
        "抽出エンジン",
        options=["markernet", "linenet", "lineformer", "barnet"],
        format_func=lambda m: {
            "markernet":  "MarkerNet（散布 / 点マーカー）",
            "linenet":    "LineNet（線グラフ・24時間）",
            "lineformer": "LineFormer（線グラフ・09–17時）",
            "barnet":     "BarNet（縦棒グラフ）",
        }[m],
        horizontal=True, index=0, key="paper_wpda_extract_method",
        help="wpd-auto 0.3.0 で選べる 4 系統の auto digitize エンジン。"
             "図の種類で選択。",
    )
    with st.expander("詳細設定 (エンジン別閾値)"):
        th_col, grp_col = st.columns(2)
        with th_col:
            mn_threshold = st.slider(
                "Peak / Line threshold",
                min_value=0.05, max_value=0.9, value=0.25, step=0.05,
                key="paper_wpda_mn_threshold",
                help="MarkerNet/BarNet はピーク閾値、LineFormer/LineNet は線スコア閾値。"
                     "低いほど検出感度↑、誤検出↑。",
            )
        with grp_col:
            mn_group = st.slider(
                "Series grouping distance (markernet 専用)",
                min_value=0.1, max_value=1.0, value=0.5, step=0.05,
                key="paper_wpda_mn_group",
                help="MarkerNet のみ使用。同じ系列と見なす許容距離。",
            )
        sample_interval = st.slider(
            "Line sample step px (linenet / lineformer 専用)",
            min_value=1, max_value=50, value=10, step=1,
            key="paper_wpda_sample_interval",
            help="LineNet / LineFormer で曲線を何 px おきにサンプリングするか。",
        )

    if run_btn and multi_sel:
        import requests as _rqa, uuid as _uuid, hashlib as _hash, json as _jwa
        api_base = _wpd_auto_api_base()
        col_base = f"{api_base}/collect"
        h_user = {"X-WPD-User": batch_user or "atsumitanaka"}
        # Fetch the live wpd-auto version/build/commit from /healthz so the
        # telemetry sent with each project record is attributed to the
        # actually-deployed frontend (otherwise the backend sees stale
        # app_build / app_commit from an older client). Falls back to the
        # last-known production values if the fetch fails.
        app_version = "0.3.0"
        app_build = 82
        app_commit = "379acbd0c0c276bf44ffeb4ae3a240116ab6be67"
        try:
            _hz = _rqa.get(_wpd_auto_api_root() + "healthz",
                            timeout=5).json()
            _app = _hz.get("app") or {}
            app_version = _app.get("version", app_version)
            app_build = _app.get("build", app_build)
            app_commit = _app.get("commit", app_commit)
            st.caption(
                f"wpd-auto 動作版: {app_version} · build {app_build} "
                f"· {app_commit[:8]}"
            )
        except Exception as _e:
            st.caption(
                f"wpd-auto /healthz 取得失敗 → 既定値を使用 "
                f"({app_version} · build {app_build}): {type(_e).__name__}"
            )
        palette = [[200,0,0,255],[0,150,0,255],[0,100,200,255],[200,100,0,255],
                   [150,0,200,255],[0,150,150,255],[180,180,0,255],[100,50,150,255]]
        prog = st.progress(0.0, text=f"処理中 (0/{len(multi_sel)})")
        pids = []
        errs = []
        # Shape → legend label map, built from the first figure(s) that have a
        # visible legend. Later figures without legend inherit these labels.
        shape_label_map = {}

        # Load KMDS sample_markers once, grouped per fig (positional index).
        import json as _jkm
        import ald_db as _ald_r
        _kmds_reg = {}
        _kr_reg = ss.get("paper_claudeproj_json_text", "") or ""
        if _kr_reg.strip():
            try:
                _kmds_reg = _jkm.loads(_kr_reg)
            except Exception:
                _kmds_reg = {}
        _figs_reg = _ald_r._find_figures(_kmds_reg) if _kmds_reg else []
        _name_map_reg = {}
        if _kmds_reg:
            _pub_reg = _kmds_reg.get("metadata", {}).get("publication",
                                                         _kmds_reg)
            for sm in _pub_reg.get("samples") or []:
                if isinstance(sm, dict):
                    _sid = str(sm.get("sample local id")
                               or sm.get("sample_local_id") or "")
                    if _sid:
                        _name_map_reg[_sid] = sm.get("name") or _sid

        def _collect_markers_from_graphs(graphs):
            """Merge sample_markers across a list of graphs; first-non-empty wins."""
            acc = {}
            for g in graphs or []:
                if not isinstance(g, dict):
                    continue
                for m in g.get("sample_markers") or []:
                    if not isinstance(m, dict):
                        continue
                    sid = str(m.get("sample local id") or "")
                    if not sid:
                        continue
                    cur = acc.setdefault(sid, {})
                    for k_src, k_dst in (("color", "color_hex"),
                                         ("shape", "shape"),
                                         ("line_style", "line_style")):
                        if not cur.get(k_dst) and m.get(k_src):
                            cur[k_dst] = m.get(k_src)
            return acc

        # Paper-wide marker pool: union across ALL figures. Used as fallback
        # when a specific sub-panel has no legend of its own (common when a
        # composite figure's shared legend lives in only one sub-panel).
        _paper_marker_pool = {}
        for _f in _figs_reg or []:
            if isinstance(_f, dict):
                for sid, meta in _collect_markers_from_graphs(
                        _f.get("graphs") or []).items():
                    cur = _paper_marker_pool.setdefault(sid, {})
                    for k in ("color_hex", "shape", "line_style"):
                        if not cur.get(k) and meta.get(k):
                            cur[k] = meta.get(k)

        def _markers_for_fig(fig_1based: int):
            """Return list of {sid, name, color_hex, shape, line_style}.
            Fig-specific markers first; falls back to the paper-wide pool
            when this fig has none of its own (shared-legend composite)."""
            idx = int(fig_1based) - 1
            acc = {}
            if 0 <= idx < len(_figs_reg) and isinstance(_figs_reg[idx], dict):
                acc = _collect_markers_from_graphs(
                    _figs_reg[idx].get("graphs") or [])
            if not acc:
                acc = _paper_marker_pool
            return [{"sid": sid,
                     "name": _name_map_reg.get(sid, sid),
                     "color_hex": meta.get("color_hex"),
                     "shape": meta.get("shape"),
                     "line_style": meta.get("line_style")}
                    for sid, meta in acc.items()]

        def _hex_to_rgb_r(h):
            if not h:
                return None
            s = str(h).strip().lstrip("#")
            if len(s) != 6:
                return None
            try:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except ValueError:
                return None

        _SHAPE_ALIASES = {
            "triangle": ("triangle_up", "triangle_down",
                         "triangle_left", "triangle_right",
                         "open_triangle_up", "open_triangle_down"),
            "circle": ("circle", "open_circle", "dot"),
            "square": ("square", "open_square"),
            "diamond": ("diamond", "open_diamond"),
            "star": ("star",),
            "cross": ("cross", "x"),
            "plus": ("plus",),
        }

        def _shape_matches(wpd_shape: str, kmds_shape: str) -> bool:
            if not wpd_shape or not kmds_shape:
                return False
            w = wpd_shape.lower()
            k = kmds_shape.lower()
            if w == k:
                return True
            return k in _SHAPE_ALIASES.get(w, ())

        def _best_kmds_match(wpd_shape, wpd_rgb, markers,
                             color_thresh: float = 90.0):
            """Pick the KMDS sample closest to the extracted series. Prefers
            shape+color match; falls back to color-only within threshold."""
            if not markers:
                return None
            scored = []
            for m in markers:
                k_rgb = _hex_to_rgb_r(m.get("color_hex"))
                d_color = None
                if wpd_rgb and k_rgb:
                    d_color = ((wpd_rgb[0]-k_rgb[0])**2
                               + (wpd_rgb[1]-k_rgb[1])**2
                               + (wpd_rgb[2]-k_rgb[2])**2) ** 0.5
                shape_ok = _shape_matches(wpd_shape, m.get("shape") or "")
                scored.append((m, d_color, shape_ok))
            # Prefer shape-matched with best color
            shape_hits = [(m, d) for (m, d, ok) in scored
                          if ok and d is not None and d <= color_thresh]
            if shape_hits:
                shape_hits.sort(key=lambda t: t[1])
                return shape_hits[0][0]
            # Fallback: color-only within threshold
            color_hits = [(m, d) for (m, d, _ok) in scored
                          if d is not None and d <= color_thresh]
            if color_hits:
                color_hits.sort(key=lambda t: t[1])
                return color_hits[0][0]
            return None

        for i, fig_idx in enumerate(multi_sel, 1):
            fig_bgr, meta = figs[fig_idx]
            ok, buf = cv2.imencode(".png", fig_bgr)
            if not ok:
                errs.append((fig_idx, "encode fail"))
                continue
            blob = buf.tobytes()
            try:
                prog.progress((i - 0.7) / len(multi_sel),
                              text=f"図 {i}/{len(multi_sel)}: calibrate")
                rc = _rqa.post(f"{api_base}/calibrate",
                               headers={**h_user, "Content-Type":"image/png"},
                               data=blob, timeout=120)
                cal = rc.json() if rc.status_code == 200 else None
                prog.progress((i - 0.4) / len(multi_sel),
                              text=f"図 {i}/{len(multi_sel)}: extract")
                # Build per-method query string. The three Line/Bar engines
                # ignore series_threshold; markernet ignores interval. Legend-
                # naming is on by default server-side for the engines that
                # support it.
                if extract_method == "markernet":
                    _qs = (f"method=markernet&threshold={mn_threshold}"
                           f"&series_threshold={mn_group}&legend=1")
                elif extract_method == "linenet":
                    _qs = (f"method=linenet&threshold={mn_threshold}"
                           f"&interval={sample_interval}&legend=1")
                elif extract_method == "lineformer":
                    _qs = (f"method=lineformer&threshold={mn_threshold}"
                           f"&interval={sample_interval}")
                else:  # barnet
                    _qs = f"method=barnet&threshold={mn_threshold}"
                re_ = _rqa.post(
                    f"{api_base}/extract?{_qs}",
                    headers={**h_user, "Content-Type":"image/png"},
                    data=blob, timeout=180,
                )
                if re_.status_code != 200:
                    errs.append((fig_idx, f"extract HTTP {re_.status_code}"))
                    continue
                ex = re_.json()
                # Pull axes from calibrate
                ax_x = ax_y = None
                frames = (cal or {}).get("frames") if cal else []
                if frames:
                    axes = frames[0].get("axes", {})
                    ax_x = axes.get("x") if axes.get("x",{}).get("status")=="ok" else None
                    ax_y = axes.get("y") if axes.get("y",{}).get("status")=="ok" else None

                # Build axesColl from ticks
                axesColl = []
                if ax_x and ax_y and ax_x.get("ticks") and ax_y.get("ticks"):
                    xt = ax_x["ticks"]; yt = ax_y["ticks"]
                    if len(xt) >= 2 and len(yt) >= 2:
                        xs = [xt[0], xt[-1]]; ys = [yt[0], yt[-1]]
                        axesColl = [{
                            "name":"XY","type":"XYAxes",
                            "isLogX":False,"isLogY":False,"noRotation":False,
                            "calibrationPoints":[
                                {"px":xs[0]["x"],"py":xs[0]["y"],
                                 "dx":str(xs[0]["value"]),"dy":"0","dz":None},
                                {"px":xs[1]["x"],"py":xs[1]["y"],
                                 "dx":str(xs[1]["value"]),"dy":"0","dz":None},
                                {"px":ys[0]["x"],"py":ys[0]["y"],
                                 "dx":"0","dy":str(ys[0]["value"]),"dz":None},
                                {"px":ys[1]["x"],"py":ys[1]["y"],
                                 "dx":"0","dy":str(ys[1]["value"]),"dz":None},
                            ],
                        }]

                # --- Color sampling: returns (bucket_key, rgb_or_None) ---
                import numpy as _np
                def _sample_series_color(points):
                    if not points:
                        return "none", None
                    H, W = fig_bgr.shape[:2]
                    samples = []
                    step = max(1, len(points) // 25)
                    for px, py in points[::step]:
                        xi = int(round(px)); yi = int(round(py))
                        if 0 <= xi < W and 0 <= yi < H:
                            samples.append(fig_bgr[yi, xi].astype(int))
                    if not samples:
                        return "none", None
                    med = _np.median(_np.array(samples), axis=0).astype(int)
                    b, g, r = int(med[0]), int(med[1]), int(med[2])
                    if min(r, g, b) > 220:
                        return "any", None
                    bucket = f"#{r//32}{g//32}{b//32}"
                    return bucket, (r, g, b)

                series_meta = []
                for s in ex.get("series", []):
                    shape = (s.get("label") or "").strip().lower()
                    color_key, rgb = _sample_series_color(s.get("points", []))
                    series_meta.append((shape, color_key, rgb, s))

                # Record legend labels keyed by (shape, color) so triangle-red
                # and triangle-green keep separate identities.
                LEG_CONF_MIN = 0.5
                for shape, color_key, _rgb, s in series_meta:
                    lab = (s.get("legend_label") or "").strip()
                    conf = s.get("legend_confidence") or 0.0
                    if shape and lab and conf >= LEG_CONF_MIN:
                        shape_label_map.setdefault((shape, color_key), lab)

                # KMDS sample_markers for THIS fig (positional: fig_1based)
                _fig_markers = _markers_for_fig(fig_idx + 1)
                _n_markers = sum(1 for m in _fig_markers if m.get("color_hex"))
                st.caption(
                    f"  fig #{fig_idx + 1}: KMDS sample_markers "
                    f"{_n_markers}/{len(_fig_markers)} 件 "
                    f"(色付き / 合計; 0 なら色マッチは効きません)"
                )

                # Build datasetColl from extracted points
                datasetColl = []
                for si, (shape, color_key, rgb, s) in enumerate(series_meta):
                    pts = s.get("points", [])
                    data_pts = []
                    for px, py in pts:
                        if ax_x and ax_y:
                            try:
                                xv = (px - ax_x["intercept"]) / ax_x["slope"]
                                yv = (py - ax_y["intercept"]) / ax_y["slope"]
                            except Exception:
                                xv, yv = px, py
                        else:
                            xv, yv = px, py
                        data_pts.append({"x":px, "y":py, "value":[xv, yv]})
                    # Resolve series name:
                    #   1. own legend_label (confident)
                    #   2. (shape, color) match from global map
                    #   3. (shape, any) match (color info failed)
                    #   4. KMDS sample_markers match by shape+color ← NEW
                    #   5. fall back to raw shape name
                    own_lab = (s.get("legend_label") or "").strip()
                    conf = s.get("legend_confidence") or 0.0
                    kmds_hit = _best_kmds_match(shape, rgb, _fig_markers)
                    if own_lab and conf >= LEG_CONF_MIN:
                        series_name = own_lab
                    elif (shape, color_key) in shape_label_map:
                        series_name = shape_label_map[(shape, color_key)]
                    elif (shape, "any") in shape_label_map:
                        series_name = shape_label_map[(shape, "any")]
                    elif kmds_hit:
                        series_name = kmds_hit["name"]
                    else:
                        # Try partial: any color key for this shape
                        candidates = [v for (sh, _ck), v
                                      in shape_label_map.items()
                                      if sh == shape]
                        if len(candidates) == 1:
                            series_name = candidates[0]
                        else:
                            series_name = (s.get("label") or f"series {si+1}")
                            if color_key and color_key not in ("none","any"):
                                series_name = f"{series_name} {color_key}"
                    # Use the actual sampled series colour so wpd-auto's
                    # Datasets list swatch matches the chart marker colour.
                    if rgb:
                        color_rgb = [rgb[0], rgb[1], rgb[2], 255]
                    else:
                        color_rgb = palette[si % len(palette)]
                    datasetColl.append({
                        "name": series_name,
                        # Always point at "XY" so that if auto-calibration
                        # failed and the user later calibrates by hand in
                        # wpd-auto, the dataset becomes live immediately
                        # (otherwise the Dataset panel shows "Axes: None"
                        # and View Data stays empty).
                        "axesName": "XY",
                        "colorRGB": color_rgb,
                        "metadataKeys": [],
                        "data": data_pts,
                        "autoDetectionData": None,
                    })

                # Merge datasets that resolved to the same name (markernet
                # sometimes returns duplicate series — open+filled markers, or
                # sub-panel bleed). Keep first-seen order and colour.
                merged = {}
                merge_order = []
                for ds in datasetColl:
                    nm = ds["name"]
                    if nm in merged:
                        # Sort then de-dupe nearby points to avoid pile-up
                        existing = merged[nm]["data"]
                        existing.extend(ds["data"])
                    else:
                        merged[nm] = ds
                        merge_order.append(nm)
                # Within each merged dataset, dedupe near-identical points
                for nm in merge_order:
                    pts = merged[nm]["data"]
                    pts.sort(key=lambda p: (p.get("x", 0), p.get("y", 0)))
                    kept = []
                    for p in pts:
                        if not kept:
                            kept.append(p); continue
                        last = kept[-1]
                        if (abs(p["x"] - last["x"]) < 1.5 and
                                abs(p["y"] - last["y"]) < 1.5):
                            continue  # drop near-duplicate pixel point
                        kept.append(p)
                    merged[nm]["data"] = kept
                datasetColl = [merged[nm] for nm in merge_order]

                # Upload image + create project with data
                sha = _hash.sha256(blob).hexdigest()
                cid = str(_uuid.uuid4()); sid = str(_uuid.uuid4())
                pid = str(_uuid.uuid4())
                name = (f"{ss.get(k_name,'paper').replace('.pdf','')}"
                        f"_fig{fig_idx+1}_p{meta.get('page','?')}.png")
                r_img = _rqa.put(
                    f"{col_base}/images/{sha}?client_id={cid}&session_id={sid}",
                    headers={**h_user, "Content-Type":"image/png"},
                    data=blob, timeout=60,
                )
                if r_img.status_code != 200:
                    errs.append((fig_idx, f"image HTTP {r_img.status_code}"))
                    continue
                body = {
                    "client_id":cid, "session_id":sid,
                    "app_commit":app_commit, "app_version":app_version,
                    "app_build":app_build, "t":0, "seq":i, "project_id":pid,
                    "wpd_json": _jwa.dumps({
                        "version":[4,2], "axesColl":axesColl,
                        "datasetColl":datasetColl, "measurementColl":[],
                    }),
                    "data":{
                        "reason":"ald-auto-batch",
                        "files":[{"index":0,"name":name,"type":"image/png",
                                  "size":len(blob),"sha256":sha}],
                        "view":{"file_index":0},
                        "viewport":{"w":1200,"h":900},
                        "datasets":[], "drafts":[], "candidates":[], "starrydata":[],
                    },
                }
                r_proj = _rqa.post(f"{col_base}/project",
                    headers={**h_user, "Content-Type":"application/json"},
                    data=_jwa.dumps(body), timeout=30)
                if r_proj.status_code != 200:
                    errs.append((fig_idx, f"project HTTP {r_proj.status_code}"))
                    continue
                pids.append({"fig": fig_idx, "page": meta.get("page"),
                             "project_id": pid,
                             "series_count": len(datasetColl),
                             "point_count": sum(len(d["data"]) for d in datasetColl),
                             "calibrated": bool(axesColl)})
            except Exception as e:
                errs.append((fig_idx, f"{type(e).__name__}: {e}"))
            prog.progress(i / len(multi_sel),
                          text=f"完了 ({i}/{len(multi_sel)})")

        ss["paper_wpda_pids"] = pids
        prog.progress(1.0, text="全件完了")
        if pids:
            st.success(
                f"✅ {len(pids)} 件を wpd-auto に作成 "
                f"(キャリブ成功: {sum(1 for p in pids if p['calibrated'])})。"
                " 下の iframe の **My work** → 各作品を開いて確認/修正。"
            )
        if errs:
            with st.expander(f"⚠️ {len(errs)} 件失敗"):
                for i, msg in errs:
                    st.caption(f"#{i+1}: {msg}")

    st.divider()
    # ── Step 3: wpd-auto iframe for review/manual fix ──
    st.subheader("3. wpd-auto で確認・手動修正")
    import streamlit.components.v1 as components
    _wpd_src3 = _wpd_auto_base()
    _wpd_bust3 = st.session_state.get("_wpd_iframe_bust", 0)
    if st.button("🔄 wpd-auto iframe を再読み込み",
                 key="wpd_iframe_reload_3",
                 help="iframe 内の wpd-auto 側を強制再読込します (ブラウザ "
                      "キャッシュをバイパスするため src にクエリ付加)。"):
        st.session_state["_wpd_iframe_bust"] = _wpd_bust3 + 1
        st.rerun()
    _wpd_src3_busted = (f"{_wpd_src3}?_={_wpd_bust3}"
                        if _wpd_bust3 else _wpd_src3)
    components.html(
        f"""
<style>
  #wpda-frame {{ width:100%; height:820px; border:1px solid #ddd;
    border-radius:4px; }}
</style>
<iframe id="wpda-frame"
        src="{_wpd_src3_busted}"
        allow="clipboard-read; clipboard-write"></iframe>
""",
        height=840,
    )
    st.caption(f"iframe src: `{_wpd_src3_busted}` (サイドバーで切替可)")

    st.divider()
    # ── Unit info from the current KMDS, shown BEFORE pulling data so the
    # user can confirm which physical unit each axis is in. The actual SI
    # conversion happens after Step 4 using axis['SI conversion'] formulas.
    _kr_pre = ss.get("paper_claudeproj_json_text", "") or ""
    if _kr_pre.strip():
        try:
            import json as _ju_pre
            _kmds_pre = _ju_pre.loads(_kr_pre)
            _render_unit_sources_table(
                _kmds_pre, title_suffix=" (論文内の単位を一度に確認)")
        except Exception as e:
            st.caption(f"unit_sources 表示失敗: {type(e).__name__}: {e}")
    else:
        st.caption(
            "ℹ️ Claude+KMDS タブで KMDS を抽出しておくと、"
            "ここに各 graph の軸ラベル / キャプション / 本文の "
            "unit が並んで表示されます。"
        )

    st.divider()
    # ── Step 4: Pull all results & export ──
    st.subheader("4. 結果を一括取り込み")
    pids_list = ss.get("paper_wpda_pids", [])
    if not pids_list:
        st.info("先に Step 2 で wpd-auto に登録してください。")
    else:
        fig_labels = ", ".join(f"fig#{p['fig']+1}" for p in pids_list[:10])
        more = "..." if len(pids_list) > 10 else ""
        st.caption(f"登録済み: {len(pids_list)} 件 ({fig_labels}{more})")
        if st.button(
            f"🔄 {len(pids_list)} 件から XY データを取り込み",
            type="primary", use_container_width=True,
            key="paper_wpda_pull_all",
        ):
            import requests as _rqp, json as _jp, pandas as _pdp
            api_base = _wpd_auto_api_base()
            h_user = {"X-WPD-User": batch_user or "atsumitanaka"}

            # --- Build KMDS sample_name → sample_id lookup (if KMDS exists) ---
            kmds_name_to_id = {}
            kmds_raw = ss.get("paper_claudeproj_json_text", "") or ""
            kmds_debug = []

            def _norm_name(s):
                """Normalize a sample name for matching: lowercase + strip all
                whitespace so 'x = 0' and 'x=0' match."""
                return "".join(str(s or "").lower().split())

            def _find_samples(node, out, depth=0):
                """Recursively find 'samples' arrays anywhere in the JSON."""
                if depth > 8 or node is None:
                    return
                if isinstance(node, dict):
                    for k, v in node.items():
                        if isinstance(k, str) and k.lower() == "samples" \
                                and isinstance(v, list):
                            out.extend(v)
                        _find_samples(v, out, depth + 1)
                elif isinstance(node, list):
                    for v in node:
                        _find_samples(v, out, depth + 1)

            if not kmds_raw.strip():
                kmds_debug.append(
                    "KMDS JSON が未抽出 (Claude+KMDS タブで 🚀 抽出開始 → sample_id 紐付け有効化)"
                )
            else:
                try:
                    kmds_data = _jp.loads(kmds_raw)
                    samples_all = []
                    _find_samples(kmds_data, samples_all)
                    for sm in samples_all:
                        if not isinstance(sm, dict):
                            continue
                        nm = str(sm.get("name") or "").strip()
                        sid = (sm.get("sample local id")
                               or sm.get("sample_local_id")
                               or sm.get("id"))
                        if nm and sid:
                            # Keyed by normalized name; first-wins on collision
                            kmds_name_to_id.setdefault(_norm_name(nm),
                                                       (str(sid), nm))
                    if not samples_all:
                        kmds_debug.append(
                            f"KMDS に samples[] が見つかりません "
                            f"(top keys: {list(kmds_data.keys())[:10]})"
                        )
                    elif not kmds_name_to_id:
                        example = samples_all[0] if samples_all else {}
                        kmds_debug.append(
                            "samples はあるが name+id が取れない。例の keys: "
                            + ", ".join(sorted(example.keys())[:12])
                        )
                    else:
                        preview = [(orig, sid) for (sid, orig)
                                   in list(kmds_name_to_id.values())[:6]]
                        kmds_debug.append(
                            f"KMDS 一致候補 ({len(kmds_name_to_id)} 件): "
                            + ", ".join(f"{n}→{i}" for n, i in preview)
                            + (" ..." if len(kmds_name_to_id) > 6 else "")
                        )
                except Exception as e:
                    kmds_debug.append(f"KMDS JSON パース失敗: {e}")
            for msg in kmds_debug:
                st.caption("ℹ️ " + msg)

            prog2 = st.progress(0.0, text="取り込み中…")
            rows = []
            series_meta = {}  # {fig_1based: {label: {"color_hex": "#rrggbb"}}}
            def _rgb_to_hex(rgb_tuple):
                try:
                    r, g, b = (int(round(float(c))) for c in rgb_tuple[:3])
                    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
                    return f"#{r:02x}{g:02x}{b:02x}"
                except Exception:
                    return None
            for i, p in enumerate(pids_list, 1):
                try:
                    r = _rqp.get(
                        f"{api_base}/collect/works/{p['project_id']}",
                        headers=h_user, timeout=30,
                    )
                    if r.status_code != 200:
                        continue
                    wpd_str = r.json().get("wpd_json", "")
                    if not wpd_str:
                        continue
                    proj = _jp.loads(wpd_str)
                    fig_1 = p["fig"] + 1
                    for ds in proj.get("datasetColl", []):
                        label = ds.get("name", "unnamed")
                        match = kmds_name_to_id.get(_norm_name(label))
                        sid = match[0] if match else ""
                        # Extract color from wpd-auto (several possible fields)
                        color_hex = None
                        for src in (ds.get("colorRGB"),
                                    (ds.get("autoDetectionData") or {}).get("fgColor"),
                                    (ds.get("autoDetectionData") or {}).get("color"),
                                    ds.get("color")):
                            if src:
                                color_hex = _rgb_to_hex(src)
                                if color_hex:
                                    break
                        series_meta.setdefault(fig_1, {})[label] = {
                            "color_hex": color_hex,
                        }
                        for pt in ds.get("data", []):
                            v = pt.get("value") or []
                            if len(v) >= 2:
                                rows.append({
                                    "fig": fig_1,
                                    "page": p.get("page"),
                                    "sample_id": sid,
                                    "sample_name": label,
                                    "x": float(v[0]), "y": float(v[1]),
                                })
                except Exception:
                    pass
                prog2.progress(i / len(pids_list),
                               text=f"{i}/{len(pids_list)}")
            ss["paper_wpda_series_meta"] = series_meta
            prog2.progress(1.0, text="完了")
            if rows:
                df_all = _pdp.DataFrame(rows)
                # Coerce x/y to numeric so sort_values uses natural order
                # (lexical sort put "10" before "2" on string-typed columns).
                df_all["x"] = _pdp.to_numeric(df_all["x"], errors="coerce")
                df_all["y"] = _pdp.to_numeric(df_all["y"], errors="coerce")
                df_all = (df_all.dropna(subset=["x", "y"])
                                .sort_values(["fig", "sample_name", "x"])
                                .reset_index(drop=True))
                ss["paper_wpda_pulled_df"] = df_all
                unlinked = (df_all["sample_id"] == "").sum()
                st.success(
                    f"✅ {len(df_all)} 点 / "
                    f"{df_all['sample_name'].nunique()} 系列 / "
                    f"{df_all['fig'].nunique()} 図を取り込み "
                    f"(KMDS 紐付け: {len(df_all)-unlinked}/{len(df_all)} 点)"
                )
            else:
                st.warning("点が取れませんでした。wpd-auto で保存済みか確認してください。")

        # Show pulled data if present — per-fig view (table left, chart right)
        if "paper_wpda_pulled_df" in ss:
            df_all = ss["paper_wpda_pulled_df"]
            st.download_button(
                "⬇️ CSV ダウンロード (全件 long format)",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name="wpda_batch_pulled.csv",
                mime="text/csv",
                key="paper_wpda_pulled_dl",
                use_container_width=True,
            )
            st.markdown("**figごとに表示:**")
            fig_ids = sorted(df_all["fig"].unique())
            sel_fig_pulled = st.selectbox(
                "fig を選択",
                options=fig_ids,
                format_func=lambda n: f"#{n}",
                key="paper_wpda_pulled_fig_pick",
            )
            sub_df = df_all[df_all["fig"] == sel_fig_pulled].reset_index(drop=True)
            tbl_col, chart_col = st.columns([1, 2])
            with tbl_col:
                st.caption(
                    f"#{sel_fig_pulled}: "
                    f"{sub_df['sample_name'].nunique()} 系列 / "
                    f"{len(sub_df)} 点"
                )
                st.dataframe(
                    sub_df[["sample_id", "sample_name", "x", "y"]],
                    use_container_width=True, hide_index=True, height=440,
                )
                st.download_button(
                    f"⬇ #{sel_fig_pulled} の CSV",
                    data=sub_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"wpda_fig{sel_fig_pulled}.csv",
                    mime="text/csv",
                    key=f"paper_wpda_pulled_dl_{sel_fig_pulled}",
                    use_container_width=True,
                )
            with chart_col:
                try:
                    import plotly.express as _px
                    figp = _px.line(sub_df, x="x", y="y",
                                    color="sample_name",
                                    markers=True)
                    figp.update_layout(
                        margin=dict(l=0, r=0, t=10, b=0),
                        legend=dict(orientation="h", y=-0.2),
                        height=460,
                    )
                    st.plotly_chart(figp, use_container_width=True)
                except Exception:
                    st.line_chart(
                        sub_df.pivot_table(index="x",
                                           columns="sample_name",
                                           values="y"),
                        use_container_width=True, height=460,
                    )

            # ── 4.1 シリーズに KMDS サンプルを割り当て ──
            # wpd-auto の label (OCR 由来) が信用できないとき、キャプション /
            # KMDS 由来の sample 情報から正しい sample_local_id を人間が選び、
            # df_all の sample_id を上書き。選択は session に保存して再 pull
            # しても覚えている。
            st.divider()
            st.subheader("4.1 シリーズに KMDS サンプルを割り当て")
            st.caption(
                "wpd-auto の label (OCR) が間違っていた場合に手動で割り当て。"
                "凡例がパネル外にあって検出できなかったときや、"
                "OCR 文字化けのときに使ってください。"
            )
            import json as _ja41
            _kmds_a = {}
            _kra = ss.get("paper_claudeproj_json_text", "") or ""
            if _kra.strip():
                try:
                    _kmds_a = _ja41.loads(_kra)
                except Exception:
                    _kmds_a = {}

            # Build helpers
            import ald_db as _ald_a
            _figs_a = _ald_a._find_figures(_kmds_a)

            # Resolve top-level sample names
            _pub_a = _kmds_a.get("metadata", {}).get("publication",
                                                      _kmds_a) if _kmds_a else {}
            _name_map_a = {}
            for sm in _pub_a.get("samples") or []:
                if isinstance(sm, dict):
                    sid = str(sm.get("sample local id")
                              or sm.get("sample_local_id")
                              or sm.get("id") or "")
                    _name_map_a[sid] = sm.get("name") or sid

            def _collect_markers_41(graphs):
                acc = {}
                for g in graphs or []:
                    if not isinstance(g, dict):
                        continue
                    for m in g.get("sample_markers") or []:
                        if not isinstance(m, dict):
                            continue
                        sid = str(m.get("sample local id") or "")
                        if not sid:
                            continue
                        cur = acc.setdefault(sid, {})
                        for k_src, k_dst in (("color", "color"),
                                             ("shape", "shape"),
                                             ("line_style", "line_style")):
                            if not cur.get(k_dst) and m.get(k_src):
                                cur[k_dst] = m.get(k_src)
                return acc

            # Paper-wide marker pool for fallback (shared-legend composites)
            _paper_pool_41 = {}
            for _f in _figs_a or []:
                if isinstance(_f, dict):
                    for sid, meta in _collect_markers_41(
                            _f.get("graphs") or []).items():
                        cur = _paper_pool_41.setdefault(sid, {})
                        for k in ("color", "shape", "line_style"):
                            if not cur.get(k) and meta.get(k):
                                cur[k] = meta.get(k)

            def _samples_for_fig(fig_1based: int):
                """Return list of {"sid":..., "name":..., "color":..., ...}
                Fig-specific samples+markers first; falls back to paper-wide
                marker pool (sid set from the fig's graph.samples[])."""
                idx = int(fig_1based) - 1
                if 0 <= idx < len(_figs_a) and isinstance(_figs_a[idx], dict):
                    fig = _figs_a[idx]
                    sids = set()
                    for g in fig.get("graphs") or []:
                        if not isinstance(g, dict):
                            continue
                        for s in g.get("samples") or []:
                            if isinstance(s, dict):
                                sids.add(str(s.get("sample local id")
                                             or s.get("sample_local_id") or s))
                            else:
                                sids.add(str(s))
                    markers = _collect_markers_41(fig.get("graphs") or [])
                    if not markers:
                        markers = _paper_pool_41
                    # If sids empty too (incomplete KMDS), use marker pool sids
                    if not sids:
                        sids = set(markers.keys()) or set(_name_map_a.keys())
                    out = []
                    for sid in sorted(sids):
                        mk = markers.get(sid, {})
                        out.append({
                            "sid": sid,
                            "name": _name_map_a.get(sid, sid),
                            "color": mk.get("color"),
                            "shape": mk.get("shape"),
                            "line_style": mk.get("line_style"),
                        })
                    return out
                # Fallback: all samples in KMDS, use paper-wide marker pool
                out = []
                for sid, nm in _name_map_a.items():
                    mk = _paper_pool_41.get(sid, {})
                    out.append({"sid": sid, "name": nm,
                                "color": mk.get("color"),
                                "shape": mk.get("shape"),
                                "line_style": mk.get("line_style")})
                return out

            def _norm(s: str) -> str:
                return "".join(c.lower() for c in str(s or "") if c.isalnum())

            def _hex_to_rgb(h):
                if not h:
                    return None
                s = str(h).strip().lstrip("#")
                if len(s) != 6:
                    return None
                try:
                    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
                except ValueError:
                    return None

            def _color_dist(a_hex, b_hex):
                a, b = _hex_to_rgb(a_hex), _hex_to_rgb(b_hex)
                if a is None or b is None:
                    return None
                return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5

            def _best_color_match(target_hex, samples):
                """Return (sid, dist) of the KMDS sample whose marker color
                is closest to target_hex, or (None, None) if nothing available."""
                best_sid, best_d = None, None
                for s in samples:
                    d = _color_dist(target_hex, s.get("color"))
                    if d is None:
                        continue
                    if best_d is None or d < best_d:
                        best_d, best_sid = d, s["sid"]
                return best_sid, best_d

            series_meta = ss.get("paper_wpda_series_meta", {})

            # Session store: {fig: {wpd_label: sid or ""}}
            overrides = ss.setdefault("paper_wpda_series_overrides", {})

            # UI: one expander per fig
            for fno in fig_ids:
                fig_slice = df_all[df_all["fig"] == fno]
                labels = sorted(fig_slice["sample_name"].unique().tolist())
                samples = _samples_for_fig(fno)
                opt_pairs = [("", "— 未割り当て (orphan になる) —")] \
                    + [(s["sid"], f'{s["sid"]}: {s["name"]}') for s in samples]
                opt_vals = [v for v, _ in opt_pairs]

                with st.expander(
                    f"fig #{fno} — {len(labels)} 系列 / "
                    f"KMDS sample {len(samples)} 件",
                    expanded=False,
                ):
                    if not samples:
                        st.caption(
                            "KMDS にこの fig の samples 情報がありません。"
                            "Claude+KMDS タブで抽出してからやり直してください。"
                        )
                        continue
                    fig_overrides = overrides.setdefault(int(fno), {})
                    fig_meta = series_meta.get(int(fno), {})
                    # Show KMDS sample marker reference first
                    kmds_markers = [s for s in samples if s.get("color")]
                    if kmds_markers:
                        sw_cols = st.columns(len(kmds_markers))
                        for col, s in zip(sw_cols, kmds_markers):
                            with col:
                                st.markdown(
                                    f"<div style='display:flex;align-items:center;gap:6px'>"
                                    f"<span style='display:inline-block;width:16px;"
                                    f"height:16px;border:1px solid #888;"
                                    f"border-radius:2px;background:{s['color']}'></span>"
                                    f"<code>{s['sid']}</code> {s['name']}"
                                    f" <small>{s.get('shape') or ''}</small>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                    else:
                        st.caption(
                            "⚠ KMDS に `sample_markers` が無い → 色マッチ自動化不可。"
                            " 名前マッチで最良推定、残りは手動選択。"
                        )
                    for lbl in labels:
                        current_sid = fig_slice[
                            fig_slice["sample_name"] == lbl]["sample_id"].iloc[0]
                        wpd_color = (fig_meta.get(lbl) or {}).get("color_hex")
                        default = fig_overrides.get(lbl, current_sid or "")
                        auto_reason = None
                        if default not in opt_vals:
                            # Priority 1: color match (wpd-auto color vs KMDS marker color)
                            if wpd_color:
                                best_sid, best_d = _best_color_match(
                                    wpd_color, samples)
                                if best_sid and best_d is not None and best_d < 80:
                                    default = best_sid
                                    auto_reason = f"色一致 (RGB距離 {best_d:.1f})"
                            # Priority 2: name substring match
                            if default not in opt_vals or not default:
                                norm_lbl = _norm(lbl)
                                for s in samples:
                                    nm = _norm(s["name"])
                                    if nm and (nm in norm_lbl or norm_lbl in nm):
                                        default = s["sid"]
                                        auto_reason = "名前一致"
                                        break
                            if default not in opt_vals:
                                default = ""
                        try:
                            idx = opt_vals.index(default)
                        except ValueError:
                            idx = 0
                        n_pts = int((fig_slice["sample_name"] == lbl).sum())

                        swatch = (
                            f"<span style='display:inline-block;width:14px;"
                            f"height:14px;border:1px solid #888;border-radius:2px;"
                            f"background:{wpd_color};vertical-align:middle;'></span>"
                        ) if wpd_color else ""
                        hint = f" — {auto_reason}" if auto_reason else ""
                        st.markdown(
                            f"🏷 {swatch} `{lbl}` ({n_pts} 点, wpd色: "
                            f"<code>{wpd_color or '?'}</code>){hint}",
                            unsafe_allow_html=True,
                        )
                        picked = st.selectbox(
                            "→ KMDS sample",
                            options=opt_vals,
                            index=idx,
                            format_func=lambda v, pairs=dict(opt_pairs): pairs[v],
                            key=f"paper_wpda_assign_{fno}_{lbl}",
                            label_visibility="collapsed",
                        )
                        fig_overrides[lbl] = picked

            # Apply button
            if st.button(
                "🔄 割り当てを df_all に反映",
                key="paper_wpda_apply_overrides",
                use_container_width=True,
                type="primary",
            ):
                df_updated = df_all.copy()
                touched = 0
                for fno, mp in overrides.items():
                    for lbl, sid in mp.items():
                        mask = ((df_updated["fig"] == int(fno))
                                & (df_updated["sample_name"] == lbl))
                        if mask.any():
                            df_updated.loc[mask, "sample_id"] = sid
                            touched += int(mask.sum())
                ss["paper_wpda_pulled_df"] = df_updated
                st.success(
                    f"✅ {touched} 点の sample_id を上書きしました。"
                    " ↑ の表示も更新されます。"
                )
                st.rerun()

            # ── DB ingest: write paper + samples + measurements to local DB ──
            st.divider()
            st.subheader("📥 ローカル DB に蓄積")
            kmds_present = bool(ss.get("paper_claudeproj_json_text", "").strip())
            if not kmds_present:
                st.caption("⚠️ Claude+KMDS タブで抽出済 JSON が無いと "
                           "paper/samples 情報が入りません (曲線だけなら orphan "
                           "sample として登録)")
            replace_ex = st.checkbox(
                "🧹 この論文の既存 measurements を全削除してから入れる（推奨）",
                key="paper_wpda_ingest_replace_ex", value=True,
                help="投入前に同じ論文の古い measurements / curve_points を "
                     "まとめて削除します（KMDS や series_label が変わって "
                     "sample_local_id が変化しても orphan が残らない）。"
                     "手修正済み (edited_by_user=TRUE) の行は保護されます。",
            )
            mark_fixed = st.checkbox(
                "✅ wpd-auto で手修正済み → fix 完了としてマーク（再抽出から保護）",
                key="paper_wpda_ingest_mark_fixed", value=True,
                help="wpd-auto 上で軸合わせ・点の追加削除・位置修正を行った後に "
                     "投入する際にチェック。入れた measurement 全てに "
                     "edited_by_user=TRUE が立ち、以後の再投入ではこの論文を "
                     "再度流しても上書きされません。"
                     "（新規抽出で未修正のまま入れるときだけ OFF に）",
            )
            force_ow = st.checkbox(
                "🔓 手修正済みの measurement も上書きする",
                key="paper_wpda_ingest_force_ow", value=False,
                help="データブラウザで点を編集した measurement は、"
                     "既定では再投入時に保護されてスキップされます。"
                     "このチェックを入れると保護を無視して再投入結果で上書きし、"
                     "全削除モードでは手修正行も削除対象になります。",
            )
            if st.button(
                "📥 この論文のデータを DB に投入",
                key="paper_wpda_ingest_db", type="primary",
                use_container_width=True,
            ):
                try:
                    import ald_db
                    import json as _jdb
                    conn = ald_db.connect(_user_db_path())
                    kmds = {}
                    kr = ss.get("paper_claudeproj_json_text", "") or ""
                    if kr.strip():
                        try:
                            kmds = _jdb.loads(kr)
                        except Exception:
                            pass

                    # Encode each detected figure as PNG and key by 1-based
                    # fig number so df_all["fig"] (1-based) matches.
                    fig_images = {}
                    for i, (fig_bgr, _meta) in enumerate(
                            ss.get("paper_wpda_figs", []) or []):
                        try:
                            ok, buf = cv2.imencode(".png", fig_bgr)
                            if ok:
                                fig_images[i + 1] = buf.tobytes()
                        except Exception:
                            pass

                    result = ald_db.ingest(
                        conn, kmds, df_all,
                        fig_images=fig_images,
                        force_overwrite=force_ow,
                        replace_existing=replace_ex,
                        mark_edited=mark_fixed,
                    )
                    conn.close()
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        if result.get("wiped_measurements"):
                            st.info(
                                f"🧹 既存 {result['wiped_measurements']} "
                                f"measurements / {result['wiped_points']} "
                                "points を削除してから投入しました"
                                + (f"（🔒 {result['wipe_preserved_locked']} "
                                   "件の手修正行は保護）"
                                   if result['wipe_preserved_locked'] else "")
                            )
                        st.success(
                            f"✅ DOI: {result['doi']} / "
                            f"samples: +{result['this_samples']} / "
                            f"measurements: +{result['this_measurements']} / "
                            f"points: +{result['this_points']}"
                        )
                        if result.get("skipped_locked"):
                            st.warning(
                                f"🔒 手修正済みのため {result['skipped_locked']} "
                                f"件の measurement を保護しました "
                                "(上のチェックで強制上書き可)"
                            )
                        st.caption(
                            f"累計: papers {result['total_papers']:,} / "
                            f"samples {result['total_samples']:,} / "
                            f"points {result['total_points']:,}"
                        )
                except Exception as e:
                    st.error(f"DB 投入失敗: {type(e).__name__}: {e}")

            # ── Step 4.5: SI unit conversion (SD2-compatible via Pint) ──
            # Starrydata は Pint の to_base_units() で SI 基本単位に統一して
            # DB に入っている。df_all は論文内の単位のままなので、
            # Section 5 の重ね描きが意味を持つよう KMDS の
            # `axis.unit` を Pint に食わせて同じ SI 基本単位系に変換する。
            # Pint がパースできない / `arb. u.` 等は fallback として生値維持。
            st.divider()
            st.subheader("4.5 SI 単位系に変換 (Starrydata 対照用)")
            import json as _jsi
            _kmds_si = {}
            _krsi = ss.get("paper_claudeproj_json_text", "") or ""
            if _krsi.strip():
                try:
                    _kmds_si = _jsi.loads(_krsi)
                except Exception:
                    _kmds_si = {}
            unit_map = _axis_units_from_kmds(_kmds_si) if _kmds_si else {}

            import pandas as _pdsi
            df_si = df_all.copy()
            df_si["x"] = _pdsi.to_numeric(df_si["x"], errors="coerce")
            df_si["y"] = _pdsi.to_numeric(df_si["y"], errors="coerce")
            df_si["x_si"] = df_si["x"]
            df_si["y_si"] = df_si["y"]
            df_si["unit_x_raw"] = None
            df_si["unit_y_raw"] = None
            df_si["unit_x_si"] = None
            df_si["unit_y_si"] = None

            conv_rows = []
            conv_errors = []
            for fno in sorted(df_si["fig"].unique()):
                rec = unit_map.get(int(fno), {}) or {}
                ux_raw = rec.get("x")
                uy_raw = rec.get("y")
                mask = df_si["fig"] == fno

                # X axis
                if ux_raw is not None:
                    _vals_x = df_si.loc[mask, "x"].tolist()
                    _out_x, _si_x, _err_x = [], None, None
                    for v in _vals_x:
                        vs, us, err = _to_si(v, ux_raw)
                        _out_x.append(vs)
                        if _si_x is None and us is not None:
                            _si_x = us
                        if _err_x is None and err is not None:
                            _err_x = err
                    df_si.loc[mask, "x_si"] = _out_x
                    df_si.loc[mask, "unit_x_raw"] = ux_raw
                    df_si.loc[mask, "unit_x_si"] = _si_x
                    if _err_x:
                        conv_errors.append(
                            f"fig #{fno} x ({ux_raw!r}): {_err_x}"
                        )
                # Y axis
                if uy_raw is not None:
                    _vals_y = df_si.loc[mask, "y"].tolist()
                    _out_y, _si_y, _err_y = [], None, None
                    for v in _vals_y:
                        vs, us, err = _to_si(v, uy_raw)
                        _out_y.append(vs)
                        if _si_y is None and us is not None:
                            _si_y = us
                        if _err_y is None and err is not None:
                            _err_y = err
                    df_si.loc[mask, "y_si"] = _out_y
                    df_si.loc[mask, "unit_y_raw"] = uy_raw
                    df_si.loc[mask, "unit_y_si"] = _si_y
                    if _err_y:
                        conv_errors.append(
                            f"fig #{fno} y ({uy_raw!r}): {_err_y}"
                        )

                conv_rows.append({
                    "fig": fno,
                    "unit_x (raw)": ux_raw or "",
                    "unit_x (SI base)":
                        df_si.loc[mask, "unit_x_si"].dropna().iloc[0]
                        if mask.any() and df_si.loc[mask, "unit_x_si"]
                        .notna().any() else "",
                    "unit_y (raw)": uy_raw or "",
                    "unit_y (SI base)":
                        df_si.loc[mask, "unit_y_si"].dropna().iloc[0]
                        if mask.any() and df_si.loc[mask, "unit_y_si"]
                        .notna().any() else "",
                })

            if conv_rows:
                st.caption(
                    "Pint `to_base_units()` で SI 基本単位に統一 "
                    "(SD2 physics_pint.py と同じ)。生値と SI 値を並列保持。"
                )
                st.dataframe(_pdsi.DataFrame(conv_rows),
                             use_container_width=True, hide_index=True,
                             height=min(260, 40 + 35 * len(conv_rows)))
            else:
                st.info(
                    "KMDS に axes[] の unit が無いので変換はスキップされ、"
                    "df_si は df_all と同じ値のままです "
                    "(Section 5 の重ね描きは単位ミスマッチのリスクあり)"
                )

            if conv_errors:
                with st.expander(f"⚠️ {len(conv_errors)} 件の変換エラー"):
                    for msg in conv_errors:
                        st.caption(msg)

            ss["paper_wpda_pulled_df_si"] = df_si

            # Preview (first 15 rows)
            st.caption("SI 変換後 df_si (先頭 15 行)")
            st.dataframe(
                df_si[["fig", "sample_name",
                       "x", "unit_x_raw", "x_si", "unit_x_si",
                       "y", "unit_y_raw", "y_si", "unit_y_si"]].head(15),
                use_container_width=True, hide_index=True, height=260,
            )
            st.download_button(
                "⬇ SI 変換後 CSV",
                data=df_si.to_csv(index=False).encode("utf-8"),
                file_name="wpda_all_si.csv",
                mime="text/csv",
                key="paper_wpda_dl_si_csv",
                use_container_width=True,
            )

            # ── Step 5: Overlay on Starrydata corpus ──
            st.divider()
            st.subheader("5. Starrydata 対照 (文献比較)")
            st.caption(
                "Starrydata 公開データセット (GitHub release) を下に敷いて、"
                "今回抽出したデータが全体の中でどこに位置するか確認。"
                "プロジェクトを複数選べば束ねて描画します。"
            )
            ALL_PROJECTS = [
                "ThermoelectricMaterials",
                "OrganicThermoelectricMaterials",
                "BatteryMaterials",
                "HighThermalConductivityMaterials",
                "DielectricMaterials",
                "CondensedMatter",
                "GeneralDB",
            ]
            sd_projs = st.multiselect(
                "Starrydata プロジェクト (複数可)",
                options=ALL_PROJECTS,
                default=ss.get("paper_wpda_sd_projs",
                               ["ThermoelectricMaterials",
                                "HighThermalConductivityMaterials"]),
                key="paper_wpda_sd_projs",
            )
            missing = [p for p in sd_projs if f"_sd_curves_{p}" not in ss]
            cached = [p for p in sd_projs if f"_sd_curves_{p}" in ss]
            if cached:
                st.caption("✅ キャッシュ済: " + ", ".join(cached))
            sd_fetch = st.button(
                (f"📥 未取得 {len(missing)} 件をダウンロード"
                 if missing else "✓ 全て取得済み"),
                key="paper_wpda_sd_fetch",
                use_container_width=True,
                disabled=not missing,
            )
            if sd_fetch and missing:
                import requests as _rqs, gzip as _gz, io as _io
                import pandas as _pds
                for proj in missing:
                    url = (f"https://github.com/starrydata/starrydata_datasets/"
                           f"releases/latest/download/{proj}_curves.csv.gz")
                    with st.spinner(f"{proj}_curves.csv.gz 取得中…"):
                        try:
                            r = _rqs.get(url, timeout=180)
                            r.raise_for_status()
                            df_tmp = _pds.read_csv(_io.BytesIO(
                                _gz.decompress(r.content)))
                            ss[f"_sd_curves_{proj}"] = df_tmp
                            st.success(f"✅ {proj}: {len(df_tmp):,} カーブ")
                        except Exception as e:
                            st.error(f"{proj} 取得失敗: {e}")

            loaded = [p for p in sd_projs if f"_sd_curves_{p}" in ss]
            if loaded:
                import pandas as _pds
                import numpy as _npx
                import ast as _ast
                df_parts = []
                for proj in loaded:
                    dfp = ss[f"_sd_curves_{proj}"].copy()
                    dfp["_project"] = proj
                    df_parts.append(dfp)
                df_sd = _pds.concat(df_parts, ignore_index=True)
                st.caption(
                    f"合算: {len(loaded)} プロジェクト / "
                    f"{len(df_sd):,} カーブ"
                )
                # Property-pair selector: driven by the USER'S own data
                # (resolved from KMDS per fig) so that the overlay axes
                # always match the background axes. Falls back to the
                # Starrydata corpus pairs if KMDS resolution yields none.
                import ald_db as _ald
                import json as _jsd
                _kmds_section5 = {}
                _kr_s5 = ss.get("paper_claudeproj_json_text", "") or ""
                if _kr_s5.strip():
                    try:
                        _kmds_section5 = _jsd.loads(_kr_s5)
                    except Exception:
                        _kmds_section5 = {}
                _kmds_figures = _ald._find_figures(_kmds_section5)

                def _pair_for_fig(fig_1based: int):
                    px, ux, py, uy, _, _ = _ald._resolve_axes(
                        _kmds_figures, int(fig_1based), "", "")
                    return (px, ux, py, uy)

                fig_pairs = {}  # fig_num -> (prop_x, unit_x, prop_y, unit_y)
                for f in sorted(df_all["fig"].unique()):
                    pr = _pair_for_fig(int(f))
                    if pr[0] and pr[2]:
                        fig_pairs[int(f)] = pr

                my_pairs = sorted(set(fig_pairs.values()))
                if my_pairs:
                    pair_opts = [
                        f"{px} ({ux or '—'}) vs {py} ({uy or '—'})  "
                        f"— あなたの fig: "
                        + ", ".join(f"#{k}" for k, v in fig_pairs.items()
                                    if v == (px, ux, py, uy))
                        for (px, ux, py, uy) in my_pairs
                    ]
                    pick_my = st.selectbox(
                        "対照するプロパティペア（あなたの KMDS 由来）",
                        options=list(range(len(pair_opts))),
                        format_func=lambda i: pair_opts[i],
                        key="paper_wpda_sd_pair_mine",
                    )
                    sel_px, sel_ux, sel_py, sel_uy = my_pairs[pick_my]
                    # Pseudo-row so the rest of the section can keep using
                    # sel.prop_x / sel.unit_x / etc.
                    import types
                    sel = types.SimpleNamespace(
                        prop_x=sel_px, unit_x=sel_ux,
                        prop_y=sel_py, unit_y=sel_uy,
                    )
                else:
                    st.warning(
                        "KMDS から prop_x/prop_y が解決できませんでした "
                        "(KMDS 無し or axes 情報欠落)。Starrydata 全ペアから "
                        "手動選択します — その場合、軸と重ねデータの物理量が "
                        "食い違う可能性があります。"
                    )
                    prop_pairs = (df_sd[["prop_x", "prop_y", "unit_x", "unit_y"]]
                                  .drop_duplicates()
                                  .sort_values(["prop_x", "prop_y"])
                                  .reset_index(drop=True))
                    pair_opts = [
                        f"{r.prop_x} ({r.unit_x}) vs {r.prop_y} ({r.unit_y})"
                        for r in prop_pairs.itertuples()
                    ]
                    pick = st.selectbox(
                        "対照するプロパティペア（Starrydata 側）",
                        options=list(range(len(pair_opts))),
                        format_func=lambda i: pair_opts[i],
                        key="paper_wpda_sd_pair",
                    )
                    sel = prop_pairs.iloc[pick]

                sub = df_sd[
                    (df_sd["prop_x"] == sel.prop_x)
                    & (df_sd["prop_y"] == sel.prop_y)
                ]
                proj_breakdown = (sub.groupby("_project").size()
                                    .sort_values(ascending=False))
                st.caption(
                    f"既存カーブ: {len(sub):,} 本 "
                    f"({sub['DOI'].nunique():,} 論文) / 内訳: "
                    + ", ".join(f"{p}:{n}" for p, n in proj_breakdown.items())
                )
                # Parse all existing curves into long-format (sampled)
                max_curves = st.slider(
                    "描画するカーブ数の上限 (多いほど重い)",
                    min_value=500, max_value=20000, value=5000, step=500,
                    key="paper_wpda_sd_max_curves",
                )
                if len(sub) > max_curves:
                    sub = sub.sample(max_curves, random_state=0)
                    st.caption(f"⚠️ 多すぎるのでランダム {max_curves:,} 本に間引き")
                def _parse_arr(v):
                    try:
                        return _npx.array(_ast.literal_eval(v), dtype=float)
                    except (ValueError, SyntaxError, TypeError):
                        return None
                bg_rows = []
                for _, row in sub.iterrows():
                    xs = _parse_arr(row["x"])
                    ys = _parse_arr(row["y"])
                    if xs is None or ys is None:
                        continue
                    if len(xs) != len(ys) or len(xs) == 0:
                        continue
                    for xv, yv in zip(xs, ys):
                        bg_rows.append((row.get("composition", ""),
                                        float(xv), float(yv),
                                        str(row.get("DOI", ""))[:20]))
                bg_df = _pds.DataFrame(bg_rows,
                                       columns=["composition", "x", "y", "doi"])

                # Current session overlay: keep only the figs whose KMDS-
                # resolved pair matches the selected one (so we never plot
                # XRD on a thermoelectric axis). Group by (fig, sample_name)
                # so same-labeled series in different figs don't connect
                # into one zigzag line.
                # Use the SI-converted dataframe built in Step 4.5 so the
                # overlay matches Starrydata's SI axes.
                df_for_overlay = ss.get("paper_wpda_pulled_df_si", df_all)
                matching_figs = [f for f, pr in fig_pairs.items()
                                 if pr == (sel.prop_x, sel.unit_x,
                                           sel.prop_y, sel.unit_y)] \
                                 if fig_pairs else list(
                                     df_for_overlay["fig"].unique())
                overlay = df_for_overlay[
                    df_for_overlay["fig"].isin(matching_figs)
                ].copy()
                # Prefer SI columns when present, fall back to raw values.
                if "x_si" in overlay.columns:
                    overlay["x"] = overlay["x_si"].where(
                        overlay["x_si"].notna(), overlay["x"])
                if "y_si" in overlay.columns:
                    overlay["y"] = overlay["y_si"].where(
                        overlay["y_si"].notna(), overlay["y"])

                try:
                    import plotly.graph_objects as _go
                    fig_cmp = _go.Figure()
                    # Thin grey trace of background (all points, single trace)
                    fig_cmp.add_trace(_go.Scattergl(
                        x=bg_df["x"], y=bg_df["y"],
                        mode="markers",
                        marker=dict(size=3, color="rgba(100,100,100,0.25)"),
                        name=f"Starrydata ({len(bg_df):,} 点)",
                        hovertext=bg_df["composition"]
                                    + "<br>" + bg_df["doi"],
                        hoverinfo="x+y+text",
                    ))
                    if overlay.empty:
                        st.info(
                            "このプロパティペアに対応する今回の fig がありません。"
                            "別のペアを選んでください。"
                        )
                    # Overlay: one trace per (fig, sample_name)
                    for (fno, sn), sub2 in overlay.groupby(
                            ["fig", "sample_name"]):
                        fig_cmp.add_trace(_go.Scatter(
                            x=sub2["x"], y=sub2["y"],
                            mode="markers+lines",
                            marker=dict(size=8, line=dict(width=1, color="#000")),
                            name=f"今回 fig#{fno}: {sn}",
                        ))
                    fig_cmp.update_layout(
                        xaxis_title=f"{sel.prop_x} ({sel.unit_x})",
                        yaxis_title=f"{sel.prop_y} ({sel.unit_y})",
                        legend=dict(orientation="h", y=-0.2),
                        margin=dict(l=0, r=0, t=10, b=0),
                        height=550,
                    )
                    st.plotly_chart(fig_cmp, use_container_width=True)
                except Exception as e:
                    st.error(f"plot 失敗: {e}")

                # Log-axis options
                log_col1, log_col2 = st.columns(2)
                with log_col1:
                    st.caption("対数軸にしたい場合は plotly 右上 → zoom 変更")
                with log_col2:
                    # Nearest-neighbor stats in current data region
                    if not overlay.empty and not bg_df.empty:
                        xr = (overlay["x"].min(), overlay["x"].max())
                        yr = (overlay["y"].min(), overlay["y"].max())
                        nearby = bg_df[
                            (bg_df["x"] >= xr[0]) & (bg_df["x"] <= xr[1])
                            & (bg_df["y"] >= yr[0]) & (bg_df["y"] <= yr[1])
                        ]
                        n_papers = nearby["doi"].nunique()
                        st.caption(
                            f"今回のデータ範囲内の既存点: {len(nearby):,} "
                            f"({n_papers} 論文由来)"
                        )


_PINT_REGISTRY = None

# SD2 (physics_pint.py) treats CGS electromagnetic units via fixed
# factors to SI (A/m and T), whereas Pint's built-ins reduce them to
# CGS-Gaussian base units (kg^0.5 / m^0.5 / s) via to_base_units().
# Intercept these units BEFORE Pint sees them.
_MANUAL_CGS_EM = {
    "Oe":      (79.5774715, "ampere / meter"),
    "oersted": (79.5774715, "ampere / meter"),
    "kOe":     (79577.4715, "ampere / meter"),
    "G":       (1e-4,       "tesla"),
    "gauss":   (1e-4,       "tesla"),
    "kG":      (0.1,        "tesla"),
}

# Non-physical "units" that we treat as dimensionless (passthrough).
_DIMLESS_LITERALS = {
    "", "-", "—", "–", "a.u.", "a. u.", "arb. u.", "arb.u.", "arb u",
    "arb.", "arb", "arbitrary units", "arbitrary unit", "au",
}


def _get_pint_registry():
    """Lazily build a UnitRegistry with custom `emu`. Oe/G overrides are
    handled by _MANUAL_CGS_EM pre-check since Pint's registry doesn't
    accept in-place unit redefinition."""
    global _PINT_REGISTRY
    if _PINT_REGISTRY is not None:
        return _PINT_REGISTRY
    import pint as _pint
    reg = _pint.UnitRegistry()
    try:
        reg.define("emu = 1e-3 * ampere * meter**2 = _emu")
    except Exception:
        pass
    _PINT_REGISTRY = reg
    return reg


def _normalize_kmds_unit(unit: str | None) -> str | None:
    """Translate KMDS TeX notation ('mu V K^{-1}') into Pint-parseable
    form ('uV * K**-1'). Returns None if input is None, 'dimensionless'
    for blank / `-` / arb. u., 'percent' for `%`."""
    if unit is None:
        return None
    import re as _re_u
    s = str(unit).strip()
    if s.lower() in _DIMLESS_LITERALS:
        return "dimensionless"
    if s == "%":
        return "percent"
    # TeX whitespace macros
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    # TeX exponents: K^{-1} → K**-1 ; K^2 → K**2
    s = _re_u.sub(r"\^\{\s*([-+]?\d+)\s*\}", r"**\1", s)
    s = _re_u.sub(r"\^\s*([-+]?\d+)", r"**\1", s)
    # LaTeX macros
    s = _re_u.sub(r"\\mu\b", "u", s)
    s = _re_u.sub(r"\\Omega\b", "ohm", s)
    s = _re_u.sub(r"\\degree\s*C?\b", "degC", s)
    # Order matters: Omega → ohm BEFORE mu-prefix collapse so
    # "mu Omega cm" → "mu ohm cm" → "uohm * cm".
    s = _re_u.sub(r"\bOmega\b", "ohm", s)
    # Prefix attachment: `mu <Letter>` → `u<Letter>` (micro-prefix)
    s = _re_u.sub(r"\bmu\s+(?=[A-Za-z])", "u", s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = _re_u.sub(r"\s+", " ", s).strip()
    # Space between unit tokens → multiplication, respecting '/' separators
    parts = [p.strip() for p in s.split("/")]
    for i, p in enumerate(parts):
        tokens = [t for t in p.split(" ") if t]
        parts[i] = " * ".join(tokens)
    return " / ".join(parts)


def _to_si(value: float, unit: str | None) -> tuple:
    """Convert a scalar `value` in the given KMDS-style `unit` into SI base
    units via Pint's `to_base_units()`. Returns (value_si, unit_si_str,
    error_or_None)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value, None, "non-numeric value"
    if unit is None:
        return v, None, None
    raw = str(unit).strip()
    if raw.lower() in _DIMLESS_LITERALS:
        return v, "dimensionless", None
    if raw in _MANUAL_CGS_EM:
        factor, si_u = _MANUAL_CGS_EM[raw]
        reg = _get_pint_registry()
        q = reg.Quantity(v * factor, si_u).to_base_units()
        return float(q.magnitude), str(q.units), None
    norm = _normalize_kmds_unit(unit)
    if norm is None:
        return v, None, None
    reg = _get_pint_registry()
    try:
        q = reg.Quantity(v, norm).to_base_units()
    except Exception as e:
        return v, None, f"{type(e).__name__}: {e}"
    return float(q.magnitude), str(q.units), None


def _axis_units_from_kmds(kmds: dict) -> dict:
    """Return {fig_number_1based: {"x": unit_str, "y": unit_str}}.
    Prefers `axis.unit` (human-decided), falls back to the three
    unit_sources entries in axis_label → caption → body order. Fig
    numbering mirrors _resolve_axes's positional fallback."""
    import ald_db as _ald_c
    out = {}
    figs = _ald_c._find_figures(kmds or {})
    for i, fig in enumerate(figs, start=1):
        if not isinstance(fig, dict):
            continue
        graphs = fig.get("graphs") or []
        if not graphs or not isinstance(graphs[0], dict):
            continue
        g = graphs[0]
        rec = {"x": None, "y": None}
        for a in g.get("axes") or []:
            if not isinstance(a, dict):
                continue
            kind = str(a.get("axis") or "").lower()
            if kind not in ("x", "y"):
                continue
            us = a.get("unit_sources") or {}
            rec[kind] = (a.get("unit")
                         or us.get("axis_label")
                         or us.get("caption")
                         or us.get("body"))
        out[i] = rec
    return out


def _render_unit_sources_table(kmds: dict, title_suffix: str = "") -> None:
    """Show a per-fig / per-axis table of the 3 unit sources
    (axis_label, caption, body) extracted from KMDS.

    Reads `metadata.publication.figures[].graphs[].axes[]` (via the generic
    walker in ald_db._find_figures) so the layout stays robust across the
    old nested and the new flat KMDS schemas.
    """
    import ald_db as _ald_u
    import pandas as _pd_u
    figures = _ald_u._find_figures(kmds or {})
    if not figures:
        st.caption("KMDS に figures[] が無いので unit 情報を出せません。")
        return

    def _q_term(q):
        if isinstance(q, dict):
            return q.get("term") or q.get("name") or str(q)
        return q or ""

    def _pick_axis(axes, prefix: str):
        """Return (property, unit_resolved, us_axis, us_caption, us_body)
        for the first axis whose kind starts with `prefix` (e.g. 'x', 'y').
        Secondary axes are ignored for the main pair display."""
        for a in axes or []:
            if not isinstance(a, dict):
                continue
            kind = str(a.get("axis") or "").lower()
            if kind == prefix:
                us = a.get("unit_sources") or {}
                return (
                    _q_term(a.get("quantity")),
                    a.get("unit") or "",
                    us.get("axis_label") or "",
                    us.get("caption") or "",
                    us.get("body") or "",
                )
        return ("", "", "", "", "")

    rows = []
    for fi, fig in enumerate(figures, start=1):
        if not isinstance(fig, dict):
            continue
        fid = fig.get("figure local id") or f"#{fi}"
        for gi, g in enumerate(fig.get("graphs") or [], start=1):
            if not isinstance(g, dict):
                continue
            gid = g.get("graph local id") or f"g{gi}"
            axes = g.get("axes") or []
            (px, ux, xla, xca, xbo) = _pick_axis(axes, "x")
            (py, uy, yla, yca, ybo) = _pick_axis(axes, "y")
            rows.append({
                "fig": fid,
                "graph": gid,
                "property x": px,
                "property y": py,
                "unit x (決定)": ux,
                "axis_label x": xla,
                "caption x": xca,
                "body x": xbo,
                "unit y (決定)": uy,
                "axis_label y": yla,
                "caption y": yca,
                "body y": ybo,
            })

    if not rows:
        st.caption("KMDS に axes[] が見つかりません。")
        return

    df_u = _pd_u.DataFrame(rows)

    # Flag rows where the 3 sources disagree for either axis (ignoring blanks).
    def _disagree_axis(r, pre):
        vals = [v for v in (r[f"axis_label {pre}"], r[f"caption {pre}"],
                             r[f"body {pre}"]) if v]
        return len(set(vals)) > 1
    df_u["⚠ 食違い x"] = df_u.apply(lambda r: _disagree_axis(r, "x"), axis=1)
    df_u["⚠ 食違い y"] = df_u.apply(lambda r: _disagree_axis(r, "y"), axis=1)

    st.markdown(f"#### 📏 グラフごとの unit 情報{title_suffix}")
    st.caption(
        "KMDS の `axis.unit_sources` から転記。食い違い (⚠) がある行は "
        "人間が本文を見て `unit` を確定してください。"
    )
    st.dataframe(df_u, use_container_width=True, hide_index=True, height=260)

    # ── Legend marker inspection (graph.sample_markers) ──
    marker_rows = []
    for fi, fig in enumerate(figures, start=1):
        if not isinstance(fig, dict):
            continue
        fid = fig.get("figure local id") or f"#{fi}"
        for gi, g in enumerate(fig.get("graphs") or [], start=1):
            if not isinstance(g, dict):
                continue
            gid = g.get("graph local id") or f"g{gi}"
            samp_markers = g.get("sample_markers") or []
            if not samp_markers:
                marker_rows.append({
                    "fig": fid, "graph": gid,
                    "sample": "(未抽出)",
                    "color": "", "shape": "", "line_style": "",
                })
                continue
            for m in samp_markers:
                if not isinstance(m, dict):
                    continue
                marker_rows.append({
                    "fig": fid, "graph": gid,
                    "sample": m.get("sample local id") or "",
                    "color": m.get("color") or "",
                    "shape": m.get("shape") or "",
                    "line_style": m.get("line_style") or "",
                })
    st.markdown("#### 🎨 グラフごとの凡例マーカー (sample_markers)")
    st.caption(
        "KMDS `graph.sample_markers[]` から転記。空欄が多い場合は再抽出 "
        "or プロンプト強化を検討。wpd-auto 登録時の自動サンプル割当に使われる。"
    )
    df_m = _pd_u.DataFrame(marker_rows)
    # Render color column as a colored swatch via HTML (non-interactive table)
    def _fmt_color_html(c):
        if not c:
            return ""
        return (f"<span style='display:inline-block;width:14px;height:14px;"
                f"border:1px solid #888;border-radius:2px;"
                f"background:{c};vertical-align:middle;margin-right:4px'>"
                f"</span><code>{c}</code>")
    if not df_m.empty:
        df_m["color"] = df_m["color"].map(_fmt_color_html)
        st.markdown(
            df_m.to_html(escape=False, index=False),
            unsafe_allow_html=True,
        )


_WPD_AUTO_DEFAULT = "http://starryai.nims.go.jp/wpd-auto/"


def _ensure_trailing_slash(u: str) -> str:
    return u if u.endswith("/") else u + "/"


def _wpd_auto_base() -> str:
    """Alias for _wpd_auto_iframe_base — kept so older call sites don't
    need to change in one pass. Prefer the explicit `_wpd_auto_iframe_base`
    or `_wpd_auto_api_root` below going forward."""
    return _wpd_auto_iframe_base()


def _wpd_auto_iframe_base() -> str:
    """URL for the review iframe (what the user sees). Defaults to NIMS
    production when the sidebar hasn't been rendered yet."""
    return _ensure_trailing_slash(
        st.session_state.get("_wpd_auto_iframe", _WPD_AUTO_DEFAULT))


def _wpd_auto_api_root() -> str:
    """URL for /api/v1/* and /healthz (where extract/calibrate/pull hit).
    Separate from the iframe base so you can run the UI locally against a
    remote backend during UI development."""
    return _ensure_trailing_slash(
        st.session_state.get("_wpd_auto_api", _WPD_AUTO_DEFAULT))


def _wpd_auto_api_base() -> str:
    """{_wpd_auto_api_root()}api/v1 — the prefix every /extract,
    /calibrate, /collect call lives under."""
    return _wpd_auto_api_root() + "api/v1"


def _cleanup_orphans_for_paper(conn, paper_doi: str) -> dict:
    """Delete orphan-* measurement rows that have a non-orphan twin at
    the same (fig, series_label). curve_points are cascaded by hand since
    there's no FK. Rows with edited_by_user=TRUE are preserved regardless.
    Returns {"deleted_measurements": N, "deleted_points": N}.
    """
    # Find orphan rows that have a non-orphan equivalent (same fig, same
    # series_label, different sample_local_id, not itself orphan).
    orphan_rows = conn.execute("""
        SELECT m1.sample_local_id, m1.fig, m1.series_label
        FROM measurements m1
        WHERE m1.paper_doi = ?
          AND m1.sample_local_id LIKE 'orphan-%'
          AND COALESCE(m1.edited_by_user, FALSE) = FALSE
          AND EXISTS (
            SELECT 1 FROM measurements m2
            WHERE m2.paper_doi = m1.paper_doi
              AND m2.fig = m1.fig
              AND m2.series_label = m1.series_label
              AND m2.sample_local_id NOT LIKE 'orphan-%'
          )
    """, (paper_doi,)).fetchall()

    n_pts = 0
    n_meas = 0
    for sid, fig, label in orphan_rows:
        pts = conn.execute("""
            SELECT COUNT(*) FROM curve_points
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label)).fetchone()[0]
        conn.execute("""
            DELETE FROM curve_points
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label))
        conn.execute("""
            DELETE FROM measurements
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label))
        n_pts += pts
        n_meas += 1

    # Also delete orphan samples with no remaining measurements.
    conn.execute("""
        DELETE FROM samples
        WHERE paper_doi = ? AND sample_local_id LIKE 'orphan-%'
          AND NOT EXISTS (
            SELECT 1 FROM measurements m
            WHERE m.paper_doi = samples.paper_doi
              AND m.sample_local_id = samples.sample_local_id
          )
    """, (paper_doi,))

    return {"deleted_measurements": n_meas, "deleted_points": n_pts}


def _build_sd_zip_for_fig(conn, paper_doi: str, fig: int) -> tuple[bytes, dict]:
    """Package all curve_points of one (paper, fig) into a StarryDigitizer
    project.zip. Returns (zip_bytes, meta).

    - Dataset name = "{sample_local_id}::{series_label}" so the round-trip
      back to DB keys works.
    - Axis calibration is synthesized from data bounds mapped to image
      corners; re-saved axes are honored on re-upload.
    - If no figure_image is stored, a blank 1000x800 PNG is used so the
      StarryDigitizer canvas still renders.
    """
    import io as _io
    import json as _j
    import zipfile as _zf
    import datetime as _dt

    pts_df = conn.execute("""
        SELECT sample_local_id, series_label, point_order, x, y
        FROM curve_points
        WHERE paper_doi = ? AND fig = ?
        ORDER BY sample_local_id, series_label, point_order
    """, (paper_doi, int(fig))).fetchdf()
    if pts_df.empty:
        raise ValueError(f"no curve_points for fig #{fig}")

    img_row = conn.execute("""
        SELECT figure_image FROM measurements
        WHERE paper_doi = ? AND fig = ? AND figure_image IS NOT NULL
        LIMIT 1
    """, (paper_doi, int(fig))).fetchone()
    img_bytes = img_row[0] if img_row else None
    if img_bytes:
        import numpy as _np
        arr = _np.frombuffer(img_bytes, dtype=_np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        png_bytes = img_bytes
    else:
        H, W = 800, 1000
        import numpy as _np
        img = (_np.ones((H, W, 3), dtype=_np.uint8) * 255)
        ok, buf = cv2.imencode(".png", img)
        png_bytes = buf.tobytes() if ok else b""

    # Axis: map data min/max (with 10% margin) to image corners.
    xs = pts_df["x"].astype(float)
    ys = pts_df["y"].astype(float)
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    xr = (xmax - xmin) or 1.0
    yr = (ymax - ymin) or 1.0
    xmin -= 0.1 * xr; xmax += 0.1 * xr
    ymin -= 0.1 * yr; ymax += 0.1 * yr

    def _to_px(x: float, y: float) -> tuple[float, float]:
        xPx = (x - xmin) / (xmax - xmin) * W
        yPx = H - (y - ymin) / (ymax - ymin) * H
        return xPx, yPx

    axis_set = {
        "id": 1, "name": "XY Axes 1",
        "x1": {"name": "x1", "value": xmin,
               "coord": {"xPx": 0.0, "yPx": float(H)}},
        "x2": {"name": "x2", "value": xmax,
               "coord": {"xPx": float(W), "yPx": float(H)}},
        "y1": {"name": "y1", "value": ymin,
               "coord": {"xPx": 0.0, "yPx": float(H)}},
        "y2": {"name": "y2", "value": ymax,
               "coord": {"xPx": 0.0, "yPx": 0.0}},
        "xIsLogScale": False, "yIsLogScale": False,
        "considerGraphTilt": False, "pointMode": 0, "isVisible": True,
    }

    datasets = [{
        "id": 1, "name": "dataset 1", "axisSetId": 1,
        "points": [], "visiblePointIds": [], "manuallyAddedPointIds": [],
    }]
    groups = pts_df.groupby(["sample_local_id", "series_label"], sort=False)
    for ds_idx, ((sid, label), grp) in enumerate(groups, start=2):
        pts = []
        vis = []
        for pt_idx, row in enumerate(grp.itertuples(), start=1):
            xPx, yPx = _to_px(float(row.x), float(row.y))
            pts.append({"id": pt_idx, "xPx": xPx, "yPx": yPx})
            vis.append(pt_idx)
        datasets.append({
            "id": ds_idx,
            "name": f"{sid}::{label}",
            "axisSetId": 1,
            "points": pts,
            "visiblePointIds": vis,
            "manuallyAddedPointIds": [],
        })

    ts = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    project = {
        "version": "1.11.2", "timestamp": ts,
        "axisSets": [axis_set], "activeAxisSetId": 1,
        "datasets": datasets, "activeDatasetId": len(datasets),
        "canvasHandler": {"scale": 1.0, "manualMode": 0},
    }

    buf = _io.BytesIO()
    with _zf.ZipFile(buf, "w", _zf.ZIP_DEFLATED) as zf:
        zf.writestr("image.png", png_bytes)
        zf.writestr("project.json",
                    _j.dumps(project, indent=2, ensure_ascii=False).encode("utf-8"))
    buf.seek(0)
    return buf.getvalue(), {"n_series": len(datasets) - 1, "n_points": len(pts_df)}


def _apply_sd_zip_to_db(conn, paper_doi: str, fig: int, zip_bytes: bytes) -> dict:
    """Read a StarryDigitizer project.zip exported from the browser and
    write the edited points back to curve_points. Updates `edited_by_user`
    on every measurement row that was touched.
    """
    import io as _io
    import json as _j
    import zipfile as _zf

    with _zf.ZipFile(_io.BytesIO(zip_bytes)) as zf:
        with zf.open("project.json") as f:
            project = _j.loads(f.read().decode("utf-8"))

    axis_sets = project.get("axisSets") or []
    if not axis_sets:
        raise ValueError("project.json has no axisSets")
    ax = axis_sets[0]
    x1_px, x1_py = ax["x1"]["coord"]["xPx"], ax["x1"]["coord"]["yPx"]
    x2_px, x2_py = ax["x2"]["coord"]["xPx"], ax["x2"]["coord"]["yPx"]
    y1_px, y1_py = ax["y1"]["coord"]["xPx"], ax["y1"]["coord"]["yPx"]
    y2_px, y2_py = ax["y2"]["coord"]["xPx"], ax["y2"]["coord"]["yPx"]
    x1v, x2v = float(ax["x1"]["value"]), float(ax["x2"]["value"])
    y1v, y2v = float(ax["y1"]["value"]), float(ax["y2"]["value"])

    # Our ZIPs use axis-aligned corners, so the 1-D linear maps along the
    # x and y pixel axes are sufficient. (Tilted calibrations from the
    # user would need a 2x2 inverse; we only read the diagonal case.)
    dx_px = (x2_px - x1_px) or 1.0
    dy_px = (y2_py - y1_py) or 1.0

    def _from_px(xPx: float, yPx: float) -> tuple[float, float]:
        tx = (xPx - x1_px) / dx_px
        ty = (yPx - y1_py) / dy_px
        return x1v + tx * (x2v - x1v), y1v + ty * (y2v - y1v)

    touched_keys = []
    total_pts = 0
    for ds in project.get("datasets") or []:
        name = str(ds.get("name") or "")
        if name == "dataset 1" or "::" not in name:
            continue
        sid, _, label = name.partition("::")
        pts = ds.get("points") or []
        conn.execute("""
            DELETE FROM curve_points
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label))
        # Sort by data-space x so point_order is monotonic; StarryDigitizer
        # otherwise returns points in drag order.
        data_pts = []
        for p in pts:
            x_val, y_val = _from_px(float(p["xPx"]), float(p["yPx"]))
            data_pts.append((x_val, y_val))
        data_pts.sort(key=lambda p: p[0])
        for i, (x_val, y_val) in enumerate(data_pts):
            conn.execute("""
                INSERT INTO curve_points
                  (paper_doi, sample_local_id, fig, series_label,
                   point_order, x, y)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (paper_doi, sid, int(fig), label, i, x_val, y_val))
        conn.execute("""
            UPDATE measurements
            SET n_points = ?, edited_by_user = TRUE, ingested_at = now()
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (len(data_pts), paper_doi, sid, int(fig), label))
        touched_keys.append((sid, label))
        total_pts += len(data_pts)

    return {"series_updated": len(touched_keys), "points_written": total_pts}


def data_browser_tab():
    """📊 Local accumulator browser — papers / samples / cross-paper plot."""
    st.subheader("📊 データブラウザ (蓄積された論文)")
    st.caption(f"DB: `{_user_db_path()}` (サイドバーでユーザー切替可)")
    import ald_db, pandas as _pd, json as _jb
    try:
        conn = ald_db.connect(_user_db_path())
    except Exception as e:
        st.error(f"DB 接続失敗: {e}")
        return

    try:
        papers_df = conn.execute("""
            SELECT doi, title, journal, year, ingested_at,
                   (SELECT COUNT(*) FROM samples WHERE paper_doi = p.doi) AS n_samples,
                   (SELECT COUNT(*) FROM curve_points WHERE paper_doi = p.doi) AS n_points
            FROM papers p
            ORDER BY ingested_at DESC
        """).fetchdf()
    except Exception as e:
        st.error(f"papers 取得失敗: {e}")
        conn.close()
        return

    if papers_df.empty:
        st.info("まだ論文が投入されていません。Paper → wpd-auto タブの "
                "**📥 この論文のデータを DB に投入** ボタンから追加してください。")
        conn.close()
        return

    # Summary
    c1, c2, c3 = st.columns(3)
    c1.metric("論文", f"{len(papers_df):,}")
    c2.metric("sample", int(papers_df["n_samples"].sum()))
    c3.metric("データ点", int(papers_df["n_points"].sum()))

    st.markdown("### 論文一覧")
    st.dataframe(papers_df, use_container_width=True, hide_index=True,
                 height=240)

    st.markdown("### 論文を選択して詳細")
    paper_pick = st.selectbox(
        "DOI",
        options=papers_df["doi"].tolist(),
        format_func=lambda d: (
            f"{d} — {papers_df[papers_df['doi']==d]['title'].iloc[0][:60]}"
        ),
        key="db_browser_paper_pick",
    )
    if paper_pick:
        # Orphan cleanup: delete orphan-* rows that have a non-orphan twin
        # at the same (fig, series_label). Protected rows are preserved.
        orph_count = conn.execute("""
            SELECT COUNT(*) FROM measurements m1
            WHERE m1.paper_doi = ?
              AND m1.sample_local_id LIKE 'orphan-%'
              AND COALESCE(m1.edited_by_user, FALSE) = FALSE
              AND EXISTS (
                SELECT 1 FROM measurements m2
                WHERE m2.paper_doi = m1.paper_doi
                  AND m2.fig = m1.fig AND m2.series_label = m1.series_label
                  AND m2.sample_local_id NOT LIKE 'orphan-%'
              )
        """, (paper_pick,)).fetchone()[0]
        if orph_count > 0:
            cc1, cc2 = st.columns([3, 1])
            cc1.warning(
                f"⚠️ 非 orphan と重複している orphan-* measurement が "
                f"**{orph_count}** 件あります（過去に KMDS 無しで投入した残骸）。"
            )
            if cc2.button(
                f"🧹 orphan {orph_count} 件を掃除",
                key=f"db_cleanup_orphans_{paper_pick}",
                use_container_width=True,
            ):
                try:
                    summary = _cleanup_orphans_for_paper(conn, paper_pick)
                    st.success(
                        f"✅ {summary['deleted_measurements']} measurements / "
                        f"{summary['deleted_points']} points を削除しました"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"掃除失敗: {type(e).__name__}: {e}")

        samples_df = conn.execute("""
            SELECT sample_local_id, name, mixing_type, description
            FROM samples WHERE paper_doi = ?
        """, (paper_pick,)).fetchdf()
        meas_df = conn.execute("""
            SELECT fig, sample_local_id, series_label,
                   prop_x, unit_x, prop_y, unit_y, n_points, edited_by_user
            FROM measurements WHERE paper_doi = ?
            ORDER BY fig, series_label
        """, (paper_pick,)).fetchdf()
        tcol, scol = st.columns(2)
        with tcol:
            st.caption(f"Samples ({len(samples_df)})")
            st.dataframe(samples_df, use_container_width=True,
                         hide_index=True, height=240)
        with scol:
            st.caption(f"Measurements ({len(meas_df)})")
            st.dataframe(meas_df, use_container_width=True,
                         hide_index=True, height=240)

        # Unit sources per graph (from the stored KMDS JSON)
        src_json_row = conn.execute(
            "SELECT source_json FROM papers WHERE doi = ?",
            (paper_pick,)).fetchone()
        if src_json_row and src_json_row[0]:
            try:
                _kmds_browser = _jb.loads(src_json_row[0])
                _render_unit_sources_table(_kmds_browser)
            except Exception as e:
                st.caption(f"unit_sources 読込失敗: {type(e).__name__}: {e}")

        # Per-paper curve plot
        pts_df = conn.execute("""
            SELECT fig, sample_local_id, series_label, x, y
            FROM curve_points WHERE paper_doi = ?
            ORDER BY fig, series_label, point_order
        """, (paper_pick,)).fetchdf()
        if not pts_df.empty:
            fig_opts = sorted(pts_df["fig"].unique().tolist())
            fig_pick = st.selectbox(
                "fig を選択してプロット",
                options=fig_opts,
                format_func=lambda n: f"#{n}",
                key="db_browser_fig_pick",
            )
            sub = pts_df[pts_df["fig"] == fig_pick]
            try:
                import plotly.express as _px
                figp = _px.line(sub, x="x", y="y",
                                color="series_label", markers=True)
                figp.update_layout(
                    margin=dict(l=0, r=0, t=10, b=0),
                    legend=dict(orientation="h", y=-0.2),
                    height=450,
                )
                st.plotly_chart(figp, use_container_width=True)
            except Exception:
                pass

            # ── Point editing via StarryDigitizer (new-tab workflow) ──
            st.markdown("#### 🖊️ 点を編集")
            st.caption(
                "1. 下のボタンで ZIP をダウンロード → "
                "2. [StarryDigitizer](https://starry-digitizer.vercel.app/) "
                "を新タブで開き、左サイドバーの **Project 横の 📁 アイコン** "
                "をクリックして ZIP を選択（※ページ背景へのドラッグは画像扱い "
                "になるので NG）→ 3. 点を編集 → **💾 Save** アイコンで ZIP "
                "をダウンロード → 4. ダウンロードされた ZIP を下のアップローダに投入"
            )
            try:
                zbytes, zmeta = _build_sd_zip_for_fig(conn, paper_pick, fig_pick)
                ec1, ec2 = st.columns([1, 1])
                with ec1:
                    st.download_button(
                        f"⬇️ fig #{fig_pick} 編集用 ZIP",
                        data=zbytes,
                        file_name=f"edit_fig{fig_pick}_{paper_pick.replace('/','_')}.zip",
                        mime="application/zip",
                        key=f"db_browser_edit_dl_{paper_pick}_{fig_pick}",
                        use_container_width=True,
                    )
                    st.caption(
                        f"{zmeta['n_series']} 系列 / {zmeta['n_points']} 点 "
                        "(軸は data 範囲→画像 corners の自動マップ)"
                    )
                with ec2:
                    st.link_button(
                        "🔗 StarryDigitizer を開く",
                        "https://starry-digitizer.vercel.app/",
                        use_container_width=True,
                    )
            except Exception as e:
                st.error(f"編集用 ZIP の生成に失敗: {type(e).__name__}: {e}")

            up_key = f"db_browser_edit_up_{paper_pick}_{fig_pick}"
            uploaded = st.file_uploader(
                "⬆️ 編集済み ZIP を取り込む",
                type=["zip"],
                key=up_key,
                help="StarryDigitizer で保存した ZIP をドロップすると、"
                     "選択中の fig の curve_points が上書きされ、"
                     "手修正済み (edited_by_user) としてマークされます。",
            )
            if uploaded is not None:
                # Only process once per upload; use a session-state marker.
                marker_key = f"{up_key}_processed"
                if st.session_state.get(marker_key) != uploaded.file_id:
                    try:
                        summary = _apply_sd_zip_to_db(
                            conn, paper_pick, int(fig_pick),
                            uploaded.getvalue(),
                        )
                        st.success(
                            f"✅ {summary['series_updated']} 系列 / "
                            f"{summary['points_written']} 点を上書き保存しました "
                            "(🔒 手修正済みとしてマーク)"
                        )
                        st.session_state[marker_key] = uploaded.file_id
                    except Exception as e:
                        st.error(f"取り込み失敗: {type(e).__name__}: {e}")

    st.divider()
    st.markdown("### 横断プロット (プロパティペア別)")
    pair_df = conn.execute("""
        SELECT prop_x, unit_x, prop_y, unit_y, COUNT(*) AS n_series
        FROM measurements
        WHERE prop_x IS NOT NULL AND prop_y IS NOT NULL
        GROUP BY prop_x, unit_x, prop_y, unit_y
        ORDER BY n_series DESC
    """).fetchdf()
    if pair_df.empty:
        st.caption("prop_x / prop_y が入った measurement がまだ無い "
                   "(KMDS に axes 情報が無い論文のみ)")
    else:
        pair_labels = [
            f"{r.prop_x} [{r.unit_x or '—'}] vs "
            f"{r.prop_y} [{r.unit_y or '—'}] ({r.n_series})"
            for r in pair_df.itertuples()
        ]
        pick = st.selectbox(
            "プロパティペア", options=list(range(len(pair_labels))),
            format_func=lambda i: pair_labels[i], key="db_browser_pair_pick",
        )
        row = pair_df.iloc[pick]
        pts = conn.execute("""
            SELECT m.paper_doi, m.sample_local_id, m.fig, m.series_label,
                   cp.x, cp.y
            FROM measurements m
            JOIN curve_points cp USING (paper_doi, sample_local_id,
                                        fig, series_label)
            WHERE m.prop_x = ? AND (m.unit_x IS NULL OR m.unit_x = ?)
              AND m.prop_y = ? AND (m.unit_y IS NULL OR m.unit_y = ?)
            ORDER BY m.paper_doi, m.fig, m.series_label, cp.point_order
        """, (row.prop_x, row.unit_x, row.prop_y, row.unit_y)).fetchdf()
        if pts.empty:
            st.caption("点がありません。")
        else:
            try:
                import plotly.graph_objects as _go
                figx = _go.Figure()
                for (doi, fig_no, label), grp in pts.groupby(
                        ["paper_doi", "fig", "series_label"]):
                    figx.add_trace(_go.Scatter(
                        x=grp["x"], y=grp["y"],
                        mode="lines+markers",
                        name=f"{doi[:18]}.../fig{fig_no}/{label}"[:50],
                        marker=dict(size=4),
                        line=dict(width=1),
                    ))
                figx.update_layout(
                    xaxis_title=f"{row.prop_x} [{row.unit_x or '—'}]",
                    yaxis_title=f"{row.prop_y} [{row.unit_y or '—'}]",
                    height=550,
                    margin=dict(l=0, r=0, t=10, b=0),
                    showlegend=(pts['paper_doi'].nunique() <= 20),
                )
                st.plotly_chart(figx, use_container_width=True)
                st.caption(
                    f"{pts['paper_doi'].nunique()} 論文 / "
                    f"{len(pts):,} 点"
                )
            except Exception as e:
                st.error(f"plot 失敗: {e}")

    conn.close()


def _json_dumps_bytes(obj):
    import json as _j
    return _j.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


def _ai_kmds_extraction_section(ss):
    """AI → KMDS JSON extraction + local-LLM extraction UI.

    Shared between tabs so KMDS extraction is independent of chart
    digitization. Uses `paper_wpda_pdf_bytes` / `paper_wpda_pdf_name` keys
    so a PDF uploaded in Paper → wpd-auto is auto-reused here.
    """
    k_bytes, k_name = "paper_wpda_pdf_bytes", "paper_wpda_pdf_name"
    pdf_bytes_ai = ss.get(k_bytes, b"")
    pdf_name_ai = ss.get(k_name, "paper.pdf")

    st.subheader("AI で自動抽出")
    provider = ss.get("_ai_provider", "Gemini")
    api_key = ss.get("_ai_key", "")
    model = ss.get("_ai_model", "")
    st.caption(
        f"現在の設定: **{provider}** / `{model or '(未選択)'}`  "
        "— 変更はサイドバーの **🤖 AI 自動抽出** セクションから"
    )
    if not pdf_bytes_ai:
        st.info("↓ 下で PDF をアップロード (または Paper → wpd-auto タブで "
                "アップ済なら自動で読込)")
    btn_disabled = not (api_key and pdf_bytes_ai and model)

    if st.button(
        f"🚀 {provider} で抽出開始", key="paper_ai_run",
        type="primary", use_container_width=True, disabled=btn_disabled,
    ):
        try:
            import base64 as _b64g
            import requests as _rq
            import time as _tg
            import json as _jg

            schema_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "publication_extension_v15.2.5_nullable.json",
            )
            prompt_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "extraction_prompt.md",
            )
            prompt_body = ""
            if os.path.exists(prompt_path):
                with open(prompt_path) as f:
                    prompt_body = f.read()
            schema_body = ""
            if os.path.exists(schema_path):
                with open(schema_path) as f:
                    raw_schema = _jg.load(f)
                def _slim(node):
                    # Keep "description" so critical instructions (title must
                    # be extracted, sample name prefers legend label etc.)
                    # reach the model. Only drop verbose metadata.
                    DROP = {"$comment", "default", "readOnly", "writeOnly",
                            "markdownDescription"}
                    if isinstance(node, dict):
                        return {k: _slim(v) for k, v in node.items()
                                if k not in DROP and not k.startswith("x-")}
                    if isinstance(node, list):
                        return [_slim(x) for x in node]
                    return node
                schema_body = _jg.dumps(_slim(raw_schema),
                                        ensure_ascii=False, separators=(",", ":"))

            full_prompt = (
                "Extract the attached paper PDF into KMDS JSON conforming "
                "to the schema below.\n\n"
                "--- RULES ---\n" + (prompt_body or "Record only values "
                "explicitly stated in the paper. Use null for unknowns.") +
                "\n\n--- KMDS SCHEMA ---\n" + schema_body +
                "\n\n--- OUTPUT ---\nReturn ONLY the KMDS JSON object. "
                "No markdown fences, no prose."
            )

            t0 = _tg.time()
            prog = st.progress(0.0, text=f"{provider} にリクエスト準備中…")
            raw_out = ""

            if provider == "Gemini":
                UP_BASE = "https://generativelanguage.googleapis.com"
                prog.progress(0.1, text="PDF を Gemini Files API に送信中…")
                up_r = _rq.post(
                    f"{UP_BASE}/upload/v1beta/files?key={api_key}",
                    headers={
                        "X-Goog-Upload-Protocol": "resumable",
                        "X-Goog-Upload-Command": "start",
                        "X-Goog-Upload-Header-Content-Length": str(len(pdf_bytes_ai)),
                        "X-Goog-Upload-Header-Content-Type": "application/pdf",
                        "Content-Type": "application/json",
                    },
                    json={"file": {"display_name": pdf_name_ai}}, timeout=60,
                )
                if up_r.status_code != 200:
                    raise RuntimeError(f"Upload init HTTP {up_r.status_code}: {up_r.text[:400]}")
                upload_url = up_r.headers.get("X-Goog-Upload-URL")
                if not upload_url:
                    raise RuntimeError(f"Upload URL missing. Headers: {dict(up_r.headers)}")
                put_r = _rq.post(
                    upload_url,
                    headers={
                        "Content-Length": str(len(pdf_bytes_ai)),
                        "X-Goog-Upload-Offset": "0",
                        "X-Goog-Upload-Command": "upload, finalize",
                    },
                    data=pdf_bytes_ai, timeout=300,
                )
                if put_r.status_code != 200:
                    raise RuntimeError(f"Upload HTTP {put_r.status_code}: {put_r.text[:400]}")
                file_uri = put_r.json()["file"]["uri"]

                prog.progress(0.4, text=f"{model} で抽出中… (PDF {len(pdf_bytes_ai)/1024:.0f}KB)")
                url = (f"https://generativelanguage.googleapis.com/v1beta/"
                       f"models/{model}:generateContent?key={api_key}")
                body = {
                    "contents": [{"parts": [
                        {"file_data": {"mime_type": "application/pdf",
                                       "file_uri": file_uri}},
                        {"text": full_prompt},
                    ]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.1,
                    },
                }
                r = None
                for attempt in range(4):
                    r = _rq.post(url, json=body, timeout=600)
                    if r.status_code != 503:
                        break
                    wait = 15 * (2 ** attempt)
                    prog.progress(0.4,
                        text=f"モデル過負荷 (503)、{wait}s 待って再試行 (attempt {attempt+1}/4)…")
                    _tg.sleep(wait)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                try:
                    raw_out = data["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError):
                    raise RuntimeError(f"予期しないレスポンス: {str(data)[:500]}")

            else:  # Claude
                prog.progress(0.3, text=f"{model} で抽出中… (PDF {len(pdf_bytes_ai)/1024:.0f}KB)")
                pdf_b64 = _b64g.b64encode(pdf_bytes_ai).decode("ascii")
                url = "https://api.anthropic.com/v1/messages"
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                body = {
                    "model": model,
                    "max_tokens": 16000,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "document",
                             "source": {"type": "base64",
                                        "media_type": "application/pdf",
                                        "data": pdf_b64}},
                            {"type": "text", "text": full_prompt},
                        ],
                    }],
                }
                r = None
                for attempt in range(3):
                    r = _rq.post(url, headers=headers, json=body, timeout=600)
                    if r.status_code not in (429, 503, 529):
                        break
                    wait = 20 * (2 ** attempt)
                    prog.progress(0.3,
                        text=f"レート/過負荷 ({r.status_code})、{wait}s 待って再試行…")
                    _tg.sleep(wait)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                try:
                    raw_out = data["content"][0]["text"]
                except (KeyError, IndexError):
                    raise RuntimeError(f"予期しないレスポンス: {str(data)[:500]}")

            elapsed_ai = _tg.time() - t0
            prog.progress(1.0, text=f"完了 ({elapsed_ai:.1f}s)")
            ss["paper_ai_raw"] = raw_out
            ss["paper_ai_elapsed"] = elapsed_ai
            ss["paper_ai_provider_used"] = provider
            ss["paper_ai_model_used"] = model
        except Exception as e:
            st.error(f"失敗: {type(e).__name__}: {e}")

    if "paper_ai_raw" in ss:
        st.success(
            f"{ss.get('paper_ai_provider_used','?')} / "
            f"{ss.get('paper_ai_model_used','?')} 抽出完了 "
            f"(所要 {ss.get('paper_ai_elapsed', 0):.1f}s)"
        )

    # Textarea (editable) + validation + section tabs — unchanged behaviour.
    kmds_json_text = st.text_area(
        "抽出結果 JSON (Gemini / Claude / 貼付どれでも)",
        value=ss.get("paper_ai_raw", ""),
        height=200,
        key="paper_claudeproj_json_text",
        placeholder='{\n  "metadata": {...},\n  "materials": [...]\n}',
    )
    if kmds_json_text.strip():
        import json as _j
        parsed_kmds = None
        try:
            parsed_kmds = _j.loads(kmds_json_text)
        except Exception as e:
            st.error(f"JSON パース失敗: {e}")
        if parsed_kmds is not None:
            st.download_button(
                "⬇️ JSON をダウンロード",
                data=_j.dumps(parsed_kmds, ensure_ascii=False, indent=2
                              ).encode("utf-8"),
                file_name="kmds.json",
                mime="application/json",
                key="paper_claudeproj_dl",
            )


def scatter_tab(config):
    """Tab 3: scatter chart — detect markers directly (no line tracing)."""
    st.markdown("Upload a scatter chart — markers are detected directly (LineFormer is skipped).")
    try:
        import marker_extractor  # noqa: F401
    except Exception as e:
        st.error(f"Marker extractor unavailable: {e}")
        return

    img, name = _get_input_image(key_prefix="scatter")
    if img is None:
        return

    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Input: {name}",
             use_container_width=True)
    with st.spinner("Detecting scatter markers…"):
        try:
            from marker_extractor import MarkerExtractor
            extractor = MarkerExtractor(img)
            result = extractor.extract()
        except Exception as e:
            st.error(f"Marker detection failed: {e}")
            return

    # MarkerExtractor.extract() returns a dict; adapt to the {points:[]} shape
    # that draw_points_on_image expects.
    series = []
    if isinstance(result, dict) and "series" in result:
        for s in result["series"]:
            pts = s.get("points") or s.get("markers") or []
            series.append({"points": [[int(p[0]), int(p[1])] for p in pts]})
    elif isinstance(result, list):
        series = [{"points": [[int(p[0]), int(p[1])] for p in s]} for s in result if s]

    if not series:
        st.warning("No markers detected. (MarkerExtractor returned an empty/unknown shape — "
                   f"type={type(result).__name__})")
        with st.expander("Raw result"):
            st.write(result)
        return
    total = sum(len(s["points"]) for s in series)
    st.success(f"Detected {len(series)} series, {total} points total.")
    if config["show_visualization"]:
        result_img = draw_points_on_image(img, series, None)
        st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), use_container_width=True)


def starrydata_tab():
    """Tab 4: produce an export JSON for Starrydata2/3.

    The browser-side "Push to Starrydata2" button used to invoke
    tools/starrydata_upload.py directly with the server operator's own
    ~/.sd2_token, which meant anyone who could reach this Streamlit page
    could post to Starrydata2 under the operator's name with no login.
    That button has been removed; this tab now only builds the export
    JSON and the user runs the upload CLI themselves (with their own
    token) outside the shared app. Same for Starrydata3.
    """
    st.markdown(
        "Produce an **export JSON** that you can then push to Starrydata2 "
        "(NIMS staging/production) **from your own machine** using your "
        "own API token."
    )
    st.warning(
        "🔒 共有サーバー上では投稿ボタンは**無効**です。この画面では "
        "export JSON を組み立てるだけ。実際の送信は各自の Mac で "
        "`tools/starrydata_upload.py` を CLI 実行してください "
        "(各人の ~/.sd2_token / $SD2_TOKEN を使用)。"
    )

    with st.expander("Starrydata2 (NIMS internal API) — CLI 手順", expanded=True):
        st.markdown(
            "1. 下のアップローダから export.json を選ぶ → 下に手順表示  \n"
            "2. 自分の Mac にその JSON をダウンロード  \n"
            "3. `~/.sd2_token` に自分の API トークンを置く (chmod 600)  \n"
            "4. 下に表示されるコマンドを自分のターミナルで実行"
        )
        base = st.text_input(
            "Base URL",
            value="https://starrydata-stg.nims.go.jp",
            key="sd2_base",
            help="CLI にそのまま渡される引数。staging なら -stg、本番なら無印。",
        )
        export_json = st.file_uploader(
            "Export JSON (tools/build_export_from_kmds の出力)",
            type=["json"], key="sd2_export",
        )
        commit = st.checkbox(
            "Commit (uncheck: dry-run)", value=False, key="sd2_commit",
            help="チェック無しなら CLI 側で DRY-RUN モード。",
        )

        st.divider()
        if export_json is not None:
            st.success(f"✅ `{export_json.name}` 読み込み済 ({len(export_json.getvalue())} bytes)")
            st.download_button(
                "⬇ export.json をダウンロード",
                data=export_json.getvalue(),
                file_name=export_json.name,
                mime="application/json",
                key="sd2_export_dl",
                use_container_width=True,
            )
            _flag = " --commit" if commit else ""
            st.code(
                f"# ① ~/.sd2_token に自分の API トークンを置く\n"
                f"# ② 以下を実行:\n"
                f"python tools/starrydata_upload.py \\\n"
                f"  ~/Downloads/{export_json.name} \\\n"
                f"  --base {base}{_flag}",
                language="bash",
            )
        else:
            st.info("👆 export JSON を選ぶと、ここに手順が表示されます。")

        st.caption(
            "ℹ️ 共有サーバー運用時のポリシー: "
            "API トークン保護・監査性のため、この UI からは投稿しません。"
            "ローカル個人運用 (`--server.address 127.0.0.1`) なら "
            "過去の投稿機能を復活させる専用コマンドが別途必要です。"
        )

    with st.expander("Starrydata3 (local KMDS)"):
        try:
            import starrydata3_client  # noqa: F401
            st.write("Client module available.")
        except Exception as e:
            st.warning(f"Starrydata3 client not available: {e}")
        st.caption(
            "Starrydata3 投稿も同じ理由でこの UI からは無効。"
            "将来的に user 認証を実装後に再有効化予定。"
        )


# -----------------------------------------------------------------------------
# Model registry + GitHub Release download / update check
# -----------------------------------------------------------------------------
MODELS_DIR = os.path.join(_project_root, "models")
# Canonical cache is the macOS "Application Support" folder — the models/
# directory in the repo holds symlinks into it, so downloads land in one place
# even when the same weights are reused by other tools (e.g. the packaged .app).
MODELS_CACHE_DIR = os.path.expanduser(
    "~/Library/Application Support/AutoLineDigitizer/models"
)
MODEL_REGISTRY = {
    "lineformer_general": {
        "name": "LineFormer (general)",
        "role": "Line extraction",
        "filename": "iter_3000.pth",
        "required": True,
        "github_repo": "adityaaa-IIT-BHU/AutoLineDigitizer",
        "release_tag": "models",
    },
    "chartdete": {
        "name": "ChartDete",
        "role": "Axis detection",
        "filename": "checkpoint.pth",
        "required": True,
        "github_repo": "adityaaa-IIT-BHU/AutoLineDigitizer",
        "release_tag": "models",
    },
    "lineformer_battery_finetuned": {
        "name": "LineFormer (battery finetuned)",
        "role": "Line extraction — optimised for battery charge curves",
        "filename": "lineformer_battery_finetuned.pth",
        "required": False,
        "github_repo": "adityaaa-IIT-BHU/AutoLineDigitizer",
        "release_tag": "models",
    },
    "lineformer_battery_realistic": {
        "name": "LineFormer (battery realistic)",
        "role": "Line extraction — battery variant",
        "filename": "lineformer_battery_realistic.pth",
        "required": False,
        "github_repo": "adityaaa-IIT-BHU/AutoLineDigitizer",
        "release_tag": "models",
    },
    "lineformer_general_alt": {
        "name": "LineFormer (general, alt)",
        "role": "Line extraction — general v2 variant",
        "filename": "lineformer_general.pth",
        "required": False,
        "github_repo": "adityaaa-IIT-BHU/AutoLineDigitizer",
        "release_tag": "models",
    },
    "lineformer_200k": {
        "name": "LineFormer (200k iterations)",
        "role": "Line extraction — 200k iter checkpoint",
        "filename": "lf_200k_iter9500.pth",
        "required": False,
        "github_repo": "adityaaa-IIT-BHU/AutoLineDigitizer",
        "release_tag": "models",
    },
}


def _model_local_path(model_key):
    m = MODEL_REGISTRY[model_key]
    return os.path.join(MODELS_CACHE_DIR, m["filename"])


def _model_local_info(model_key):
    p = _model_local_path(model_key)
    if not os.path.exists(p):
        return {"present": False}
    st_ = os.stat(p)
    return {
        "present": True,
        "path": p,
        "size": st_.st_size,
        "mtime": datetime.fromtimestamp(st_.st_mtime),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_release_info(repo, tag):
    """Query GitHub Releases API and cache for 30 min.

    Unauthenticated calls are rate-limited to 60/hour per IP — we cache to
    stay well under that. Returns (info, error_str)."""
    import urllib.request
    api = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(
        api,
        headers={"Accept": "application/vnd.github+json",
                 "User-Agent": "AutoLineDigitizer-webapp"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
        assets = {a["name"]: a for a in data.get("assets", [])}
        return {
            "name": data.get("name", tag),
            "tag": data.get("tag_name", tag),
            "published_at": data.get("published_at"),
            "html_url": data.get("html_url", ""),
            "assets": assets,
        }, None
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def _fmt_mb(n_bytes):
    return f"{n_bytes / (1024*1024):.1f} MB"


def _download_with_progress(url, dest_path, progress_bar, status_text):
    """Streaming download with periodic st.progress updates."""
    import urllib.request
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    req = urllib.request.Request(
        url, headers={"User-Agent": "AutoLineDigitizer-webapp"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        chunk = 1024 * 512  # 512 KB
        with open(tmp_path, "wb") as f:
            while True:
                data = r.read(chunk)
                if not data:
                    break
                f.write(data)
                got += len(data)
                if total:
                    progress_bar.progress(min(1.0, got / total))
                    status_text.text(
                        f"Downloading {_fmt_mb(got)} / {_fmt_mb(total)} "
                        f"({100 * got / total:.1f}%)"
                    )
                else:
                    status_text.text(f"Downloading {_fmt_mb(got)}…")
    os.replace(tmp_path, dest_path)
    # Keep a symlink inside <repo>/models/ so app.py finds it via the fixed path.
    os.makedirs(MODELS_DIR, exist_ok=True)
    link_path = os.path.join(MODELS_DIR, os.path.basename(dest_path))
    if os.path.islink(link_path) or os.path.exists(link_path):
        try:
            os.remove(link_path)
        except IsADirectoryError:
            pass
    try:
        os.symlink(dest_path, link_path)
    except OSError:
        pass  # link creation is best-effort; app.py still finds the cache path


def _iter_missing_required_models():
    for key, m in MODEL_REGISTRY.items():
        if m["required"] and not _model_local_info(key)["present"]:
            yield key, m


def _iter_updates_available():
    """Yield model_key, local_info, remote_asset for models where sizes differ
    (proxy for 'a newer weights file has been published upstream')."""
    seen_releases = {}
    for key, m in MODEL_REGISTRY.items():
        local = _model_local_info(key)
        if not local["present"]:
            continue
        cache_key = (m["github_repo"], m["release_tag"])
        if cache_key not in seen_releases:
            info, _err = _fetch_release_info(*cache_key)
            seen_releases[cache_key] = info
        info = seen_releases[cache_key]
        if not info:
            continue
        asset = info["assets"].get(m["filename"])
        if not asset:
            continue
        remote_size = int(asset.get("size", 0))
        if remote_size and remote_size != local["size"]:
            yield key, local, asset, info


def models_tab():
    """Tab 6: model registry — show local vs upstream, notify updates, download."""
    st.markdown("Manage the ML weights AutoLineDigitizer uses. Weights are "
                "cached under `~/Library/Application Support/AutoLineDigitizer/"
                "models/` and symlinked into the repo's `models/` folder.")

    if st.button("↻ Refresh upstream info", key="mdl_refresh"):
        _fetch_release_info.clear()
        st.rerun()

    # Group by upstream release so we only call the API once per release.
    seen_releases = {}
    for key, m in MODEL_REGISTRY.items():
        rel_key = (m["github_repo"], m["release_tag"])
        seen_releases.setdefault(rel_key, None)
    for rel_key in list(seen_releases):
        info, err = _fetch_release_info(*rel_key)
        seen_releases[rel_key] = (info, err)

    for key, m in MODEL_REGISTRY.items():
        local = _model_local_info(key)
        info, err = seen_releases[(m["github_repo"], m["release_tag"])]
        asset = info["assets"].get(m["filename"]) if info else None

        with st.container(border=True):
            hdr_col, action_col = st.columns([4, 1])
            with hdr_col:
                badge = "🔴 required" if m["required"] else "⚪ optional"
                st.markdown(f"### {m['name']} · {badge}")
                st.caption(f"{m['role']} — `{m['filename']}`")

            # Local status
            if local["present"]:
                st.markdown(
                    f"**Local:** ✅ present · {_fmt_mb(local['size'])} · "
                    f"downloaded {local['mtime'].strftime('%Y-%m-%d %H:%M')}"
                )
            else:
                st.markdown("**Local:** ❌ not installed")

            # Upstream status
            if err:
                st.warning(f"Upstream check failed: {err}")
            elif not info:
                st.caption("Upstream info unavailable.")
            elif not asset:
                st.caption(
                    f"Upstream release '{info['name']}' has no asset called "
                    f"`{m['filename']}` — you may need a manual URL."
                )
            else:
                pub = asset.get("updated_at", info.get("published_at", ""))
                pub_short = (pub or "")[:10]
                st.markdown(
                    f"**Upstream:** [{info['name']}]({info['html_url']}) · "
                    f"{_fmt_mb(int(asset.get('size', 0)))} · "
                    f"published {pub_short}"
                )

                # Update / install decision
                if not local["present"]:
                    status = "❌ Not installed — click Download."
                elif int(asset.get("size", 0)) == local["size"]:
                    status = "✅ Up to date."
                else:
                    status = ("⚠️ **Newer version available upstream** "
                              f"(remote {_fmt_mb(int(asset.get('size', 0)))}, "
                              f"local {_fmt_mb(local['size'])}).")
                st.markdown(status)

            with action_col:
                label = ("⬇ Re-download" if local["present"]
                         else "⬇ Download")
                if st.button(label, key=f"mdl_dl_{key}",
                             disabled=(asset is None),
                             type="primary" if not local["present"] else "secondary"):
                    dest = _model_local_path(key)
                    prog = st.progress(0.0)
                    stat = st.empty()
                    try:
                        _download_with_progress(asset["browser_download_url"],
                                                dest, prog, stat)
                        stat.success(f"Downloaded {m['filename']}.")
                        # Invalidate cached model loaders so a fresh weight is picked up.
                        try:
                            load_lineformer_model.clear()
                            load_chartdete_model.clear()
                        except Exception:
                            pass
                        st.rerun()
                    except Exception as e:
                        stat.error(f"Download failed: {e}")

    st.divider()
    st.caption(
        "**Cache size:** " + _fmt_mb(sum(
            _model_local_info(k)["size"]
            for k in MODEL_REGISTRY if _model_local_info(k)["present"]
        )) + f" total across {sum(1 for k in MODEL_REGISTRY if _model_local_info(k)['present'])} file(s)."
    )
    if st.button("🗑 Purge all cached models (frees disk)", key="mdl_purge"):
        removed = []
        for k, m in MODEL_REGISTRY.items():
            p = _model_local_path(k)
            if os.path.exists(p):
                try:
                    os.remove(p)
                    removed.append(m["filename"])
                except Exception as e:
                    st.error(f"Failed to remove {p}: {e}")
        # Also remove dangling symlinks in repo models/.
        for name in os.listdir(MODELS_DIR):
            if name.endswith(".pth"):
                try:
                    os.remove(os.path.join(MODELS_DIR, name))
                except Exception:
                    pass
        try:
            load_lineformer_model.clear()
            load_chartdete_model.clear()
        except Exception:
            pass
        if removed:
            st.success(f"Removed: {', '.join(removed)}")
            st.rerun()


def _render_update_banner():
    """Small header banner: notify if required models are missing or upstream
    has newer weights. Runs on every rerun but the GitHub call is cached."""
    missing = list(_iter_missing_required_models())
    if missing:
        names = ", ".join(m["name"] for _, m in missing)
        st.error(
            f"⚠️ Missing required model(s): **{names}**. "
            "Open the 🧠 Models tab to download."
        )
        return

    try:
        updates = list(_iter_updates_available())
    except Exception:
        updates = []
    if updates:
        names = ", ".join(MODEL_REGISTRY[k]["name"] for k, *_ in updates)
        st.info(
            f"🆕 A newer version is available for: **{names}**. "
            "Open the 🧠 Models tab to update."
        )


def _kmds_author_name(a):
    if isinstance(a, str):
        return a
    if isinstance(a, dict):
        for k in ("name", "full_name", "fullName", "author", "label",
                  "author_name", "display_name"):
            v = a.get(k)
            if isinstance(v, str) and v.strip():
                return v
        given = (a.get("given_name") or a.get("given") or a.get("first_name")
                 or a.get("first"))
        family = (a.get("family_name") or a.get("family") or a.get("last_name")
                  or a.get("surname") or a.get("last"))
        joined = " ".join(x for x in [given, family] if isinstance(x, str) and x)
        if joined:
            return joined
        # Last resort: pick any string value from the dict (except affiliations)
        for k, v in a.items():
            if (isinstance(v, str) and v.strip()
                    and "affil" not in str(k).lower()
                    and "email" not in str(k).lower()
                    and "orcid" not in str(k).lower()):
                return v
        return "—"
    return str(a)


def _kmds_scalar(x, default="—"):
    """Extract a display string from a scalar or a nested object (take .name/.title)."""
    if x is None or x == "":
        return default
    if isinstance(x, (str, int, float)):
        return str(x)
    if isinstance(x, dict):
        for k in ("name", "title", "value", "label"):
            v = x.get(k)
            if isinstance(v, (str, int, float)) and str(v).strip():
                return str(v)
        return default
    if isinstance(x, list):
        return ", ".join(_kmds_scalar(e, "") for e in x if e) or default
    return str(x)


def _kmds_find(obj, keys, max_depth=6):
    """Recursively search for any of the given keys in a nested dict/list.

    Returns the first non-empty value found. `keys` are case-insensitive
    and matched against both exact-key and substring (lowercased).
    """
    keys_l = [k.lower() for k in keys]

    def _walk(node, depth):
        if depth > max_depth or node is None:
            return None
        if isinstance(node, dict):
            # Exact key match first
            for k_target in keys_l:
                for k, v in node.items():
                    if isinstance(k, str) and k.lower() == k_target:
                        if v not in (None, "", [], {}):
                            return v
            # Then recursive
            for v in node.values():
                r = _walk(v, depth + 1)
                if r is not None:
                    return r
        elif isinstance(node, list):
            for v in node:
                r = _walk(v, depth + 1)
                if r is not None:
                    return r
        return None
    return _walk(obj, 0)


def _kmds_review_header_html(full_data: dict) -> str:
    # Recursive search handles schema variations where fields are nested
    # under metadata.publication, metadata.paper, system.paper, etc.
    title = _kmds_scalar(
        _kmds_find(full_data, ["title", "paper_title", "article_title"])
        or _kmds_find(full_data, ["data name", "data_name"])
        or "", ""
    ) or "(no title)"
    authors_raw = _kmds_find(full_data, ["authors", "author_list", "contributors"]) or []
    if not isinstance(authors_raw, list):
        authors_raw = [authors_raw]
    author_names = [_kmds_author_name(a) for a in authors_raw]
    authors_str = " · ".join(a for a in author_names if a and a != "—") or "—"
    doi = _kmds_scalar(_kmds_find(full_data, ["doi"]))
    journal = _kmds_scalar(_kmds_find(full_data, ["journal", "journal_name", "publication_venue"]))
    year = _kmds_scalar(_kmds_find(full_data, ["year", "publication_year", "pub_year"]))
    volume = _kmds_scalar(_kmds_find(full_data, ["volume", "vol"]))
    pages = _kmds_scalar(
        _kmds_find(full_data, ["article_number", "article_no", "pages", "page"])
    )
    def _last_name(n):
        parts = n.replace(",", " ").split()
        return parts[-1].upper() if parts else "—"
    first_author = (_last_name(author_names[0])
                    if author_names and author_names[0] not in ("—", "")
                    else "—")
    others = " ET AL." if len([a for a in author_names if a and a != "—"]) > 1 else ""
    short_journal = str(journal)[:16].upper()
    return f"""
<div class="kmds-review-header">
  <div class="kmds-review-topline">
    <span class="kmds-review-dot red"></span>
    <span class="kmds-review-dot amber"></span>
    <span class="kmds-review-crumb">KMDS · PAPER RECORD</span>
    <span class="kmds-review-right">{first_author}{others} · {year} · {short_journal} · {volume}</span>
  </div>
  <div class="kmds-review-title">{title}</div>
  <div class="kmds-review-authors">{authors_str or "—"}</div>
  <div class="kmds-review-metarow">
    <span><b>DOI</b> {doi}</span>
    <span><b>Vol</b> {volume}</span>
    <span><b>Art</b> {pages}</span>
    <span><b>Journal</b> {journal}</span>
    <span><b>Pub</b> {year}</span>
  </div>
</div>
"""


def _kmds_review_css():
    return """
<style>
.kmds-review-header {
  background: linear-gradient(135deg, #0f1e3c 0%, #1a2850 100%);
  color: #f5f5f5; padding: 24px 28px; border-radius: 6px;
  margin: 8px 0 16px; font-family: Georgia, 'Noto Serif JP', serif;
}
.kmds-review-topline { display: flex; align-items: center; gap: 10px;
  font: 11px/1.3 'Menlo', monospace; color: #c8c8c8; letter-spacing: 1px;
  text-transform: uppercase; margin-bottom: 18px; }
.kmds-review-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.kmds-review-dot.red { background: #ff5f57; }
.kmds-review-dot.amber { background: #febc2e; }
.kmds-review-crumb { }
.kmds-review-right { margin-left: auto; }
.kmds-review-title { font-size: 2.1em; line-height: 1.2; font-weight: 700;
  margin: 0 0 12px; max-width: 70%; }
.kmds-review-authors { font-style: italic; color: #d0d0d0;
  margin-bottom: 14px; font-size: 1.05em; }
.kmds-review-metarow { display: flex; flex-wrap: wrap; gap: 18px;
  font: 12px/1.3 'Menlo', monospace; color: #c0c0c0; }
.kmds-review-metarow b { color: #8aaedc; font-weight: 500; margin-right: 4px; }
.kmds-review-sidecard { background: #0f1e3c; color: #f5f5f5;
  padding: 16px 18px; border-radius: 4px; margin-bottom: 10px;
  font-family: Georgia, 'Noto Serif JP', serif; }
.kmds-review-sidelabel { font: 10px/1.3 'Menlo', monospace;
  color: #8aaedc; letter-spacing: 1px; text-transform: uppercase;
  margin-bottom: 6px; }
.kmds-review-sidebig { font-size: 1.4em; font-weight: 700; }
</style>
"""



_KMDS_VIEWER_HTML_CACHE = None


def _wrap_for_kmds_viewer(data: dict) -> dict:
    """If the JSON is the new publication_extension schema (top-level DOI/title),
    wrap it so the KMDS viewer (which expects data.metadata.publication.X)
    can render it."""
    if not isinstance(data, dict):
        return data
    # Already KMDS-style? leave untouched
    if data.get("metadata") and isinstance(data["metadata"], dict) \
            and data["metadata"].get("publication"):
        return data
    # Heuristic: new schema has top-level DOI / title
    if "DOI" in data or "title" in data or "authors" in data:
        # Synthesize materials[] by deduplicating sample.components across all
        # samples (publication_extension has no top-level materials array).
        materials = list(data.get("materials") or [])
        if not materials:
            seen = {}
            order = []
            for sm in (data.get("samples") or []):
                if not isinstance(sm, dict):
                    continue
                for c in (sm.get("components") or []):
                    if not isinstance(c, dict):
                        continue
                    key = str(c.get("name") or "").strip()
                    if not key:
                        continue
                    if key not in seen:
                        seen[key] = {
                            "id": f"m-{len(order)+1:03d}",
                            "name": c.get("name"),
                            "description": c.get("description"),
                            "role": c.get("role"),
                            "references": c.get("references"),
                            "used_in_samples": [],
                        }
                        order.append(key)
                    sid = sm.get("sample local id") or sm.get("name")
                    if sid:
                        seen[key]["used_in_samples"].append(sid)
            materials = [seen[k] for k in order]
        return {
            "metadata": {
                "data name": (data.get("title") or "")[:80] or None,
                "data classification": None,
                "data generation date": None,
                "data source": data.get("DOI"),
                "contributor": None,
                "keywords": data.get("author keywords") or data.get("keywords"),
                "embargo": None,
                "rights": None,
                "publication": data,
            },
            "materials": materials,
            "system": data.get("system"),
        }
    return data


def _kmds_review_render(data: dict):
    """Embed the standalone KMDS Paper Record Viewer with injected data."""
    import streamlit.components.v1 as components
    import json as _j
    global _KMDS_VIEWER_HTML_CACHE
    viewer_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "kmds_viewer.html",
    )
    if not os.path.exists(viewer_path):
        st.error(f"KMDS viewer HTML not found at {viewer_path}")
        return
    # Re-read every time so edits to kmds_viewer.html are picked up live.
    with open(viewer_path, encoding="utf-8") as f:
        html = f.read()

    data = _wrap_for_kmds_viewer(data)
    data_json = _j.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    inject = (
        "<script>\n"
        "window.KMDS_DATA = " + data_json + ";\n"
        "window.addEventListener('DOMContentLoaded', () => {\n"
        "  try { validateAndRender(window.KMDS_DATA); } catch (e) {\n"
        "    const b = document.getElementById('errorBox');\n"
        "    if (b) { b.textContent = 'Auto-render failed: ' + e.message;\n"
        "             b.classList.add('show'); }\n"
        "  }\n"
        "});\n"
        "</script>\n</body>"
    )
    html = html.replace("</body>", inject, 1)
    components.html(html, height=1600, scrolling=True)


def vlm_kmds_tab():
    """Claude + KMDS: PDF upload → AI extraction → Starrydata-like review."""
    ss = st.session_state

    # --- PDF uploader (shared via session_state with Paper → wpd-auto tab) ---
    pdf_file = st.file_uploader(
        "論文 PDF", type=["pdf"], key="vlm_kmds_pdf_upload",
        help="Paper → wpd-auto タブでアップ済ならそれが自動で使われます",
    )
    if pdf_file is not None:
        ss["paper_wpda_pdf_bytes"] = pdf_file.getvalue()
        ss["paper_wpda_pdf_name"] = pdf_file.name
    pdf_name = ss.get("paper_wpda_pdf_name")
    if pdf_name:
        st.caption(f"現在の PDF: `{pdf_name}`")

    # --- AI extraction section ---
    _ai_kmds_extraction_section(ss)

    st.divider()

    # --- 3. Paper review (Starrydata-style) ---
    st.subheader("📄 論文レビュー (KMDS)")
    raw_json = ss.get("paper_claudeproj_json_text", "") or ""
    data = None
    if raw_json.strip():
        try:
            data = json.loads(raw_json)
        except Exception as e:
            st.warning(f"JSON パース失敗: {e}")
    rec_upload = st.file_uploader(
        "または KMDS JSON をアップロード", type=["json"],
        key="kmds_review_upload",
    )
    if rec_upload is not None:
        try:
            data = json.loads(rec_upload.read().decode("utf-8"))
        except Exception as e:
            st.error(f"JSON パース失敗: {e}")
    if data is not None:
        # Allow manual title override (AI often fills data name instead of title).
        pub = (data.get("metadata") or {}).get("publication") or {}
        current_title = pub.get("title") or ""
        title_override = st.text_input(
            "タイトル上書き (AI が取れなかった場合ここに貼付)",
            value=current_title,
            key="kmds_title_override",
            help="空だと data name フォールバック。正式タイトルを入れると "
                 "Overview ヘッダーに反映されます。",
        )
        if title_override and title_override != current_title:
            data.setdefault("metadata", {}).setdefault("publication", {})
            data["metadata"]["publication"]["title"] = title_override
        _kmds_review_render(data)
    else:
        st.info("上の「🚀 AI で抽出開始」を押すと、ここに Starrydata 風の "
                "レビュー画面が出ます。")

    st.divider()
    st.markdown("Claude-assisted curation and KMDS canonical-term matching.")

    # --- Anthropic API key ---
    # Session-only input (never prefilled from env in the display field so a
    # key set by the server operator doesn't auto-populate for other users
    # who open this page). Env ANTHROPIC_API_KEY is still read as a
    # fallback at call time.
    env_key = os.environ.get("ANTHROPIC_API_KEY", "")
    st.text_input(
        "ANTHROPIC_API_KEY (session only)",
        type="password", key="vlm_api_key",
        placeholder=("sk-ant-..." if not env_key
                      else "(env ANTHROPIC_API_KEY detected; leave blank to use it)"),
        help="This text input lives in your browser session only and is "
             "NOT written to disk. If left blank, the server's env var "
             "ANTHROPIC_API_KEY is used instead at call time.",
    )
    active_key = (st.session_state.get("vlm_api_key") or env_key).strip()
    st.caption(("🟢 Key is active — Claude buttons in other tabs are enabled."
                if active_key else
                "⚪ No key set — Claude buttons remain disabled."))

    st.divider()

    # --- KMDS vocabulary matcher ---
    st.subheader("KMDS vocabulary lookup")
    try:
        import kmds_vocab
        vocab_ok = kmds_vocab.available()
    except Exception as e:
        st.error(f"kmds_vocab unavailable: {e}")
        vocab_ok = False

    if vocab_ok:
        q = st.text_input("Look up a property name",
                          placeholder="e.g. Seebeck coefficient, "
                                      "Discharge capacity, Voltage",
                          key="kmds_vocab_query")
        if q.strip():
            match = kmds_vocab.match(q.strip())
            if match:
                is_ext = kmds_vocab.is_extension(match)
                unit = kmds_vocab.unit_of(match) or "—"
                icon = "🔵 extension" if is_ext else "✅ official"
                st.success(f"**{match}** ({icon}) · default unit: `{unit}`")
            else:
                st.warning(f"'{q}' is not in the KMDS vocabulary. "
                           "It would be created as an extension term on first use.")
    else:
        st.info("KMDS vocabulary not loaded (ncmrd_schema_tanaka.json missing?).")

    st.divider()

    # --- KMDS record viewer ---
    st.subheader("KMDS record viewer / editor")
    st.caption("Upload a `<paper>_kmds/paper.json` (or any KMDS record JSON) "
               "to inspect and edit as a flat table. Save the edited JSON back "
               "with the download button.")
    rec_file = st.file_uploader("Upload paper.json", type=["json"],
                                key="kmds_rec_upload")
    if rec_file is not None:
        try:
            record = json.loads(rec_file.read().decode("utf-8"))
        except Exception as e:
            st.error(f"Failed to parse JSON: {e}")
            return
        try:
            from kmds_editor import flatten_record, apply_text_edits
            rows = flatten_record(record)
            df = pd.DataFrame(
                [{"path": ".".join(str(x) for x in r["path"]),
                  "value": r.get("text_value", "")}
                 for r in rows]
            )
            edited = st.data_editor(
                df, use_container_width=True, num_rows="fixed",
                key="kmds_rec_editor",
                column_config={"path": st.column_config.TextColumn(disabled=True)},
            )
            if st.button("Apply edits → Download updated JSON",
                         key="kmds_apply"):
                try:
                    new_record = copy.deepcopy(record)
                    edit_rows = []
                    for r, (_, row) in zip(rows, edited.iterrows()):
                        edit_rows.append({**r, "text_value": row["value"]})
                    apply_text_edits(new_record, edit_rows)
                    st.download_button(
                        "⬇️ Download updated paper.json",
                        data=json.dumps(new_record, indent=2,
                                        ensure_ascii=False).encode("utf-8"),
                        file_name=f"edited_{rec_file.name}",
                        mime="application/json",
                        key="kmds_dl",
                    )
                    st.success("Edits applied. Click the download button above.")
                except Exception as e:
                    st.error(f"apply_text_edits failed: {e}")
        except Exception as e:
            st.error(f"kmds_editor failed: {e}")

    st.divider()

    # --- Extract KMDS from PDF (heavy — uses Claude Sonnet) ---
    with st.expander("Extract a fresh KMDS record from a PDF (heavy — uses Claude)"):
        st.caption("Runs kmds_parallel.extract_kmds_parallel() on the uploaded "
                   "PDF: bibliography, samples, measurements, all parallel Claude "
                   "calls. Requires ANTHROPIC_API_KEY and a few minutes.")
        pdf_up = st.file_uploader("PDF", type=["pdf"], key="kmds_extract_pdf")
        if pdf_up is not None and active_key:
            if st.button("Extract KMDS (this will take 1-3 min)",
                         key="kmds_run"):
                try:
                    import tempfile, kmds_parallel
                    with tempfile.NamedTemporaryFile(suffix=".pdf",
                                                    delete=False) as tmp:
                        tmp.write(pdf_up.getvalue()); pdf_path = tmp.name
                    with tempfile.TemporaryDirectory() as out_dir:
                        with st.spinner("Claude parallel extraction…"):
                            os.environ["ANTHROPIC_API_KEY"] = active_key
                            rec = kmds_parallel.extract_kmds_parallel(
                                pdf_path, output_dir=out_dir,
                            )
                        st.success("Extraction done.")
                        st.download_button(
                            "⬇️ Download paper.json",
                            data=json.dumps(rec, indent=2,
                                            ensure_ascii=False).encode("utf-8"),
                            file_name=f"{os.path.splitext(pdf_up.name)[0]}_kmds.json",
                            mime="application/json",
                        )
                        with st.expander("Preview record"):
                            st.json(rec)
                except Exception as e:
                    st.error(f"KMDS extraction failed: {e}")

    with st.expander("Backend module status"):
        for m in ("vlm_verifier", "kmds_parallel", "kmds_editor",
                  "kmds_vocab"):
            try:
                __import__(m); st.write(f"✅ `{m}`")
            except Exception as e:
                st.write(f"❌ `{m}`: {e}")


def main():
    # Full-width layout + zero horizontal scroll. Streamlit's default
    # .block-container has a max-width of ~46rem even with layout="wide"
    # in some builds, and various child elements (data_editor, wide code
    # blocks, oversized images) still push past the viewport unless we
    # clamp them explicitly.
    st.markdown("""
    <style>
      /* Hide Streamlit's built-in header (Deploy button, 3-dot menu, "Running"
         badge). Their fixed slot on the right was the reason the page could
         still slide sideways even after overflow-x: hidden — Streamlit
         reserves horizontal space for them regardless of layout=wide. */
      header[data-testid="stHeader"] {display: none !important;}
      [data-testid="stToolbar"]      {display: none !important;}
      [data-testid="stDecoration"]   {display: none !important;}
      [data-testid="stStatusWidget"] {display: none !important;}
      #MainMenu {visibility: hidden !important;}
      footer   {visibility: hidden !important;}

      html, body {overflow-x: hidden !important; width: 100% !important;}
      * {max-width: 100%;}
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"] {
        overflow-x: hidden !important;
        max-width: 100vw !important;
      }
      .main .block-container,
      section.main > div.block-container {
        max-width: 100% !important;
        width: 100% !important;
        padding: 0.6rem 1rem !important;
      }
      /* Full width for the main content area next to the sidebar. */
      section[data-testid="stSidebar"] + section {width: 100% !important;}
      [data-testid="stSidebar"] {min-width: 240px; max-width: 280px;}

      /* Image: fit inside its column both ways. */
      /* Image: obey BOTH max-width (column) AND max-height (viewport) so
         landscape charts shrink to fit without ever being clipped. Do NOT
         force width:100% — that overrides the natural aspect and cuts the
         axis ticks off along one edge. */
      [data-testid="stImage"] img,
      [data-testid="stImage"] > img,
      div[data-testid="stImage"] img {
        max-width: 100% !important;
        max-height: 38vh !important;
        width: auto !important;
        height: auto !important;
        margin: 0 auto !important;
        display: block !important;
        object-fit: contain !important;
      }
      /* Data editor: cap height so it doesn't push everything below it
         off-screen; a scrollbar appears inside the table instead. */
      [data-testid="stDataEditor"] > div {
        max-height: 42vh !important;
        overflow-y: auto !important;
      }
      /* Column must be allowed to shrink below its content (default
         min-width:auto blocks that) but NOT clip children — clipping
         was what removed the calibration markers near the image edge. */
      [data-testid="stColumn"], [data-testid="column"] {
        min-width: 0 !important;
        max-width: 100% !important;
      }
      [data-testid="stHorizontalBlock"] {
        max-width: 100% !important;
        flex-wrap: wrap;
      }

      /* Long JSON lines were the other source of horizontal scroll. */
      pre, code {white-space: pre-wrap !important; word-break: break-word;}

      /* Data editor / dataframe: keep inside the column width. */
      [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        max-width: 100% !important;
        overflow-x: auto;  /* scroll INSIDE the table, not the whole page */
      }

      div[data-testid="stExpander"] summary {padding: 0.25rem 0.5rem;}
      h1 {font-size: 1.4rem !important; margin: 0.2rem 0 0.3rem 0 !important;}
      h2 {font-size: 1.15rem !important; margin: 0.6rem 0 0.4rem !important;}
      h3 {font-size: 1rem !important;    margin: 0.5rem 0 0.3rem !important;}
      .stMarkdown p {margin-bottom: 0.3rem;}
      [data-testid="stDownloadButton"] button {white-space: nowrap;}

      /* Section separators: st.divider() gets a thicker, more visible
         rule with breathing room on both sides so major sections
         (Curves / Edit points / Downloads) don't visually collide. */
      hr, [data-testid="stDivider"] hr {
        border: 0 !important;
        border-top: 2px solid #d0d4dc !important;
        margin: 1.4rem 0 !important;
      }
      /* Extra padding around subheaders (st.subheader) so each block
         reads as its own thing, not a run-on list. */
      h2 + div, h3 + div {padding-top: 0.15rem;}
      [data-testid="stSubheader"] {
        padding-top: 0.6rem !important;
        margin-bottom: 0.4rem !important;
      }
      /* Expanders as sections — give them a bit more air. */
      div[data-testid="stExpander"] {
        margin: 0.6rem 0 !important;
      }
    </style>
    """, unsafe_allow_html=True)

    st.title("🌾 FigHarvest")
    st.caption("Harvest material-science paper figures into KMDS + a local "
               "DuckDB, unify units to SI via Pint, and overlay on the "
               "public [Starrydata](https://github.com/starrydata) corpus.")

    # Header-level notice for missing or outdated weights — checked before the
    # sidebar loads models so users see the ⚠️ before Streamlit tries to import
    # a checkpoint that doesn't exist yet.
    _render_update_banner()

    config = _render_sidebar()
    infer_module, chartdete_module = _load_models(config)

    (tab_vlm, tab_paper, tab_browser, tab_pdf, tab_scatter, tab_sd,
     tab_models) = st.tabs([
        "✨ Claude + KMDS",
        "📄 Paper → wpd-auto",
        "📊 データブラウザ",
        "📄 PDF Gallery",
        "⚫ Scatter",
        "☁️ Starrydata",
        "🧠 Models",
    ])
    with tab_vlm:
        vlm_kmds_tab()
    with tab_paper:
        paper_to_wpda_tab(config)
    with tab_browser:
        data_browser_tab()
    with tab_pdf:
        pdf_gallery_tab(infer_module, chartdete_module, config)
    with tab_scatter:
        scatter_tab(config)
    with tab_sd:
        starrydata_tab()
    with tab_models:
        models_tab()


if __name__ == "__main__":
    main()
