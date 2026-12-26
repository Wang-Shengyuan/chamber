"""Camera-frame helpers shared by world adapters (numpy / OpenCV imported lazily)."""

from typing import Any

from chamber.sdk.png import encode_png


def frame_png(frame: Any) -> bytes:
    """PNG bytes of an `H x W x C` uint8 frame (anything with `.shape` and `.tobytes()`)."""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    channels = int(frame.shape[2]) if len(frame.shape) == 3 else 1
    return encode_png(width, height, frame.tobytes(), channels)


def resize_frame(frame: Any, hw: tuple[int, int]) -> Any:
    """`H x W x 3` uint8 -> `hw` (area resampling with OpenCV, else nearest neighbour)."""
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(frame)[..., :3]).astype(np.uint8, copy=False)
    height, width = hw
    if arr.shape[:2] == (height, width):
        return arr
    try:
        import cv2

        return cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
    except ImportError:
        rows = (np.arange(height) * arr.shape[0] // height).clip(0, arr.shape[0] - 1)
        cols = (np.arange(width) * arr.shape[1] // width).clip(0, arr.shape[1] - 1)
        return np.ascontiguousarray(arr[rows][:, cols])


__all__ = ["frame_png", "resize_frame"]
