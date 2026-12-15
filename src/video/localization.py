
import cv2
import numpy as np


def frame_corners(width, height):

    return np.array([

        [0, 0],

        [width - 1, 0],

        [width - 1, height - 1],

        [0, height - 1]

    ], dtype=np.float32)


def homography_from_polygon(
    polygon,
    width,
    height
):

    source = frame_corners(width, height)

    destination = np.asarray(
        polygon,
        dtype=np.float32
    ).reshape(4, 2)

    H = cv2.getPerspectiveTransform(
        source,
        destination
    )

    return H


def project_frame_polygon(
    H,
    width,
    height
):

    corners = frame_corners(
        width,
        height
    )

    polygon = cv2.perspectiveTransform(
        corners[None],
        H
    )[0]

    return polygon


def valid_polygon(polygon):

    polygon = np.asarray(
        polygon,
        dtype=np.float32
    )

    if polygon.shape != (4, 2):
        return False

    if not np.isfinite(polygon).all():
        return False

    if not cv2.isContourConvex(polygon):
        return False

    if abs(cv2.contourArea(polygon)) < 1:
        return False

    return True


def polygon_iou(predicted, ground_truth):

    if not valid_polygon(predicted):
        return 0.0

    if not valid_polygon(ground_truth):
        return 0.0

    predicted = cv2.convexHull(
        np.asarray(predicted, dtype=np.float32)
    )

    ground_truth = cv2.convexHull(
        np.asarray(ground_truth, dtype=np.float32)
    )

    area_pred = abs(
        cv2.contourArea(predicted)
    )

    area_gt = abs(
        cv2.contourArea(ground_truth)
    )

    intersection, _ = cv2.intersectConvexConvex(
        predicted,
        ground_truth
    )

    union = area_pred + area_gt - intersection

    if union <= 0:
        return 0.0

    return float(
        np.clip(intersection / union, 0, 1)
    )


def corner_error(predicted, ground_truth):

    predicted = np.asarray(
        predicted,
        dtype=np.float32
    ).reshape(4, 2)

    ground_truth = np.asarray(
        ground_truth,
        dtype=np.float32
    ).reshape(4, 2)

    distances = np.linalg.norm(
        predicted - ground_truth,
        axis=1
    )

    return float(distances.mean())


def draw_polygon(
    painting,
    polygon,
    color=(0, 255, 0),
    thickness=4
):

    output = painting.copy()

    if polygon is None:
        return output

    if not valid_polygon(polygon):
        return output

    points = np.rint(
        polygon
    ).astype(np.int32)

    cv2.polylines(
        output,
        [points],
        True,
        color,
        thickness
    )

    return output
