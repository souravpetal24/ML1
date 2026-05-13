"""
landmark_utils.py
-----------------
Shared utilities for loading the dataset and normalizing MediaPipe hand
landmarks. Used by both the training script and the real-time recognizer
so the input distribution is identical in both contexts.
"""

import numpy as np
import pandas as pd

# The 21 MediaPipe hand landmark names, in the order MediaPipe returns them.
LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

# Column names in the same order as MediaPipe's output.
FEATURE_COLS = [f"{name}_{c}" for name in LANDMARK_NAMES for c in ("x", "y", "z")]
assert len(FEATURE_COLS) == 63


def load_dataset(path: str):
    """Load a training/testing xlsx file.

    Returns
    -------
    X : ndarray of shape (n_samples, 63) — raw landmark coordinates
    y : ndarray of shape (n_samples,)    — class labels as strings
    """
    df = pd.read_excel(path)
    # Labels are strings for alphabet ("A"..."Z") and ints for numbers (1...9).
    # Cast everything to string for a uniform label space.
    y = df["CHARACTER"].astype(str).str.strip().str.rstrip(".0").values
    # Re-strip .0 if pandas read e.g. 1.0 -> "1.0"
    y = np.array([s.split(".")[0] if s.replace(".", "").isdigit() else s for s in y])
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    return X, y


def normalize_landmarks(landmarks_xyz: np.ndarray) -> np.ndarray:
    """Make landmark coordinates translation- and scale-invariant.

    Works on a single sample of shape (63,) OR a batch of shape (N, 63).

    Steps:
      1. Reshape to (..., 21, 3).
      2. Subtract the wrist (landmark 0) so the wrist is at the origin.
      3. Divide by the max Euclidean distance from the wrist so the hand
         fits inside a unit sphere regardless of how close to the camera
         it is.
      4. Flatten back to (..., 63).

    This is critical: the raw MediaPipe x/y are normalized to the image
    dimensions, so a hand at the top-left of the frame produces very
    different numbers from the same gesture at the bottom-right. After
    normalization, only the shape of the hand matters.
    """
    single = landmarks_xyz.ndim == 1
    pts = landmarks_xyz.reshape(-1, 21, 3).astype(np.float32)

    # Translate: wrist -> origin
    wrist = pts[:, 0:1, :]            # shape (N, 1, 3)
    pts = pts - wrist

    # Scale: divide by max distance from the (now-origin) wrist
    dists = np.linalg.norm(pts, axis=2)         # (N, 21)
    scale = dists.max(axis=1, keepdims=True)    # (N, 1)
    scale = np.where(scale < 1e-6, 1.0, scale)  # avoid div-by-zero
    pts = pts / scale[:, :, None]

    out = pts.reshape(-1, 63)
    return out[0] if single else out
