"""Evaluation metrics, identical in definition to the proposed method's.

The MRE / SD / SDR / max computation matches the main model's evaluation, so
baseline numbers are directly comparable to the proposed method's numbers:

  * predicted coords are in network/resize space (W=resize_w, H=resize_h);
  * they are scaled back to ORIGINAL pixels by (ratio_w, ratio_h);
  * Euclidean error is converted to mm via PIXEL_TO_MM;
  * MRE = mean over images of the per-image mean landmark error;
  * SD  = std over per-image mean errors;
  * SDR@t = percentage of *per-landmark* errors <= t mm (t in 2,2.5,3,4);
  * max = max over per-image mean errors.

Source of the definition: main model src/train.py:compute_metrics / evaluate
(shared across all methods per the revision's fair-comparison requirement).
"""

import numpy as np

SDR_THRESHOLDS = (2.0, 2.5, 3.0, 4.0)


def per_landmark_error_mm(coords_px, gt_orig_x, gt_orig_y, ratio_w, ratio_h,
                          pixel_to_mm):
    """coords_px: (N,2) resize-space pixels. Returns (N,) per-landmark error (mm)."""
    px_x = coords_px[:, 0] * ratio_w
    px_y = coords_px[:, 1] * ratio_h
    err = np.sqrt((px_x - gt_orig_x) ** 2 + (px_y - gt_orig_y) ** 2) * pixel_to_mm
    return err


def sdr(all_landmark_errs, thresholds=SDR_THRESHOLDS):
    arr = np.asarray(all_landmark_errs)
    return {str(t): float((arr <= t).mean() * 100.0) for t in thresholds}


def summarize(per_image_mean_errs, all_landmark_errs, thresholds=SDR_THRESHOLDS):
    """Aggregate into the reporting schema used in final_metrics.json.

    per_image_mean_errs: list/array of per-image mean landmark error (mm)
    all_landmark_errs:   flattened per-landmark errors across all images (mm)
    """
    pim = np.asarray(per_image_mean_errs, dtype=float)
    ala = np.asarray(all_landmark_errs, dtype=float)
    return {
        "mre": float(np.mean(pim)),
        "sd": float(np.std(pim)),
        "sdr": sdr(ala, thresholds),
        "max": float(np.max(pim)),
    }


class ErrorAccumulator:
    """Collects per-image errors during a pass over a split, for both the
    summary metrics and the per_image_errors_<split>.csv dump."""

    def __init__(self, pixel_to_mm, thresholds=SDR_THRESHOLDS):
        self.pixel_to_mm = pixel_to_mm
        self.thresholds = thresholds
        self.names = []
        self.per_image_mean = []      # (num_images,)
        self.per_landmark = []        # list of (N,) arrays, one per image

    def add(self, name, coords_px, gt_orig_x, gt_orig_y, ratio_w, ratio_h):
        err = per_landmark_error_mm(coords_px, gt_orig_x, gt_orig_y,
                                    ratio_w, ratio_h, self.pixel_to_mm)
        self.names.append(name)
        self.per_image_mean.append(float(err.mean()))
        self.per_landmark.append(err)

    def summary(self):
        all_landmark = np.concatenate(self.per_landmark) if self.per_landmark \
            else np.array([])
        return summarize(self.per_image_mean, all_landmark, self.thresholds)

    def per_image_rows(self):
        """Yield dict rows for the per-image CSV: name, mean_mre, lm0..lmN-1."""
        rows = []
        for name, mean_e, errs in zip(self.names, self.per_image_mean,
                                      self.per_landmark):
            row = {"image": name, "mean_mre_mm": mean_e}
            for i, e in enumerate(errs):
                row[f"lm{i}"] = float(e)
            rows.append(row)
        return rows
