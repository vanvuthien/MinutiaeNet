"""Utility functions for lightweight fingerprint analysis used by the demo UI.

The original MinutiaeNet project expects Tensorflow/Keras models to be
available for inference.  Shipping those large dependencies is outside the
scope of this small demo application, therefore :func:`analyze_image` provides
an inexpensive, CPU friendly approximation that still yields useful visual
artefacts for the UI.  The function keeps the public surface tiny so that a
future implementation can swap in the real MinutiaeNet pipeline without
requiring UI changes.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class Minutia:
    """Representation of a minutia point.

    Attributes
    ----------
    x, y:
        Pixel coordinates in the analysed image (origin in the top-left
        corner).
    orientation:
        Ridge orientation in radians in image coordinates.  The value is kept
        in the range ``[0, \pi)``.
    score:
        Relative quality score in the range ``[0.0, 1.0]``.  This is useful for
        colouring or filtering in the UI.  The lightweight implementation uses
        the Shi-Tomasi corner response normalised to the detected maxima.
    """

    x: float
    y: float
    orientation: float
    score: float = 1.0


@dataclass
class AnalysisResult:
    """Container for all artefacts produced by :func:`analyze_image`."""

    image: np.ndarray
    mask: np.ndarray
    orientation: np.ndarray
    minutiae: List[Minutia]


DEFAULT_MODEL_FILENAMES: Sequence[str] = ("CoarseNet.h5", "FineNet.h5")


class MissingWeightsError(RuntimeError):
    """Raised when mandatory weights are not available on disk."""


def _check_weights(weights_dir: Optional[Path]) -> None:
    if weights_dir is None:
        return

    missing: List[str] = []
    for filename in DEFAULT_MODEL_FILENAMES:
        if not (weights_dir / filename).exists():
            missing.append(filename)

    if missing:
        raise MissingWeightsError(
            "Missing model weight files: {}".format(
                ", ".join(sorted(missing))
            )
        )


def _normalise_img(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    if image.max() > image.min():
        image = (image - image.min()) / (image.max() - image.min())
    else:
        image.fill(0.0)
    return image


def _compute_mask(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (11, 11), 0)
    _, thresh = cv2.threshold(blurred, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(thresh.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return mask.astype(np.uint8)


def _compute_orientation(image: np.ndarray) -> np.ndarray:
    img_f = image.astype(np.float32)
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=5)
    denom = gx * gx - gy * gy
    denom[denom == 0] = 1e-5
    orientation = 0.5 * np.arctan2(2.0 * gx * gy, denom)
    orientation = np.mod(orientation, math.pi)
    return orientation


def _detect_minutiae(image: np.ndarray, mask: np.ndarray, orientation: np.ndarray) -> List[Minutia]:
    if np.count_nonzero(mask) == 0:
        return []

    mask_uint8 = (mask * 255).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(
        image,
        maxCorners=150,
        qualityLevel=0.01,
        minDistance=8,
        mask=mask_uint8,
        useHarrisDetector=False,
    )
    if corners is None:
        return []

    responses = corners.reshape(-1, 2)
    minutiae: List[Minutia] = []
    for point in responses:
        x, y = float(point[0]), float(point[1])
        ori = float(orientation[int(round(y)), int(round(x))])
        minutiae.append(Minutia(x=x, y=y, orientation=ori))

    if minutiae:
        # Estimate scores using the Harris response as a proxy.
        harris = cv2.cornerHarris(image, blockSize=3, ksize=3, k=0.04)
        harris_norm = _normalise_img(np.maximum(harris, 0.0))
        scored: List[Minutia] = []
        for minutia in minutiae:
            score = float(harris_norm[int(round(minutia.y)), int(round(minutia.x))])
            scored.append(Minutia(minutia.x, minutia.y, minutia.orientation, score))
        minutiae = scored

    minutiae.sort(key=lambda m: m.score, reverse=True)
    return minutiae


def analyze_image(image_path: str, weights_dir: Optional[str] = None) -> AnalysisResult:
    """Analyse ``image_path`` and return lightweight artefacts.

    Parameters
    ----------
    image_path:
        Path to the fingerprint image to analyse.
    weights_dir:
        Optional path pointing to the directory that contains the original
        MinutiaeNet weights.  When provided we make sure that all mandatory
        files exist and raise :class:`MissingWeightsError` otherwise.  The
        lightweight fall-back does not rely on the files but the explicit check
        makes the error handling logic inside the UI deterministic.
    """

    LOGGER.info("Starting analysis for %s", image_path)

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError("Image does not exist: {}".format(path))

    if not path.is_file():
        raise ValueError("Path does not point to a file: {}".format(path))

    if weights_dir:
        _check_weights(Path(weights_dir))

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Cannot read image as grayscale: {}".format(path))

    mask = _compute_mask(image)
    LOGGER.debug("Mask computed: %d foreground pixels", int(np.count_nonzero(mask)))

    orientation = _compute_orientation(image)
    LOGGER.debug("Orientation map range: %.3f .. %.3f", orientation.min(), orientation.max())

    minutiae = _detect_minutiae(image, mask, orientation)
    LOGGER.info("Detected %d minutiae candidates", len(minutiae))

    return AnalysisResult(image=image, mask=mask, orientation=orientation, minutiae=minutiae)
