"""Required course evaluation entry point (see Final Instructions.pdf, pages 10-12).

Wire this function up to your chosen final trained Strategy + checkpoint before
submission. Signature, input format, and return type/shape/dtype must not change.
"""
import numpy as np


def predict_gps(image: np.ndarray) -> np.ndarray:
    """
    Predict GPS latitude and longitude from a single RGB image.

    Args:
        image: np.ndarray of shape (H, W, 3), RGB channel order, dtype uint8, range [0, 255].

    Returns:
        np.ndarray of shape (2,), dtype np.float32: np.array([latitude, longitude], dtype=np.float32).
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected RGB uint8 np.ndarray of shape (H, W, 3).")
    if image.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, got {image.dtype}.")

    # TODO (final submission): lazily load your trained strategy checkpoint once
    # and return `strategy.predict_image(image, device)` (validated as float32 (2,)).
    raise NotImplementedError("predict_gps() is a skeleton stub; wire up a trained Strategy on your branch.")
