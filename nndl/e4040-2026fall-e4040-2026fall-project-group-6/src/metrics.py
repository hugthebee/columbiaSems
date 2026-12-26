import math

import numpy as np
from skimage.draw import polygon


def _rectangle(corners):
    points = np.asarray(corners, dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite (x, y) corners.")
    return points


def _angle(points):
    dx, dy = points[1] - points[0]
    return math.atan2(-dy, dx)


def rectangle_iou(prediction, target):
    #IoU
    prediction, target = map(_rectangle, (prediction, target))
    origin = np.floor(np.minimum(prediction.min(axis=0), target.min(axis=0)))
    upper = np.ceil(np.maximum(prediction.max(axis=0), target.max(axis=0)))
    columns, rows = (upper - origin + 1).astype(int)
    shape = (rows, columns)
    pred_x, pred_y = (prediction - origin).T
    target_x, target_y = (target - origin).T
    pred_rows, pred_cols = polygon(pred_y, pred_x, shape)
    target_rows, target_cols = polygon(target_y, target_x, shape)

    mask = np.zeros(shape, dtype=np.uint8)
    mask[pred_rows, pred_cols] = 1
    mask[target_rows, target_cols] += 1
    union = np.count_nonzero(mask)
    return np.count_nonzero(mask == 2) / union if union else 0.0


def grasp_matches(prediction, targets):
    if prediction is None:
        return False

    prediction = _rectangle(prediction)
    predicted_angle = _angle(prediction)
    for corners in targets:
        target = _rectangle(corners)
        angle_error = abs(math.remainder(predicted_angle - _angle(target), math.pi))
        angle_limit = math.pi / 6
        if (
            angle_error < angle_limit
            and not math.isclose(angle_error, angle_limit, rel_tol=0, abs_tol=1e-12)
            and rectangle_iou(prediction, target) > 0.25
        ):
            return True
    return False
