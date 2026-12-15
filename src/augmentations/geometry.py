"""Extracted unchanged from 02_query_generation.ipynb; BGR uint8 images."""
import cv2
import numpy as np

# Original notebook cell 55 (zero-based)
GEOMETRIC_CONFIG = {

    "train": {
        "perspective_angles": [0, 15, 30, 45],
        "rotation_angles": [0, 10, 20, 30]
    },

    "validation": {
        "perspective_angles": [0, 12, 25, 35],
        "rotation_angles": [0, 8, 18, 28]
    },

    "test": {
        "perspective_angles": [0, 20, 40],
        "rotation_angles": [0, 15, 25, 35]
    }
}

# Original notebook cell 55 (zero-based)
PERSPECTIVE_AXES = ["yaw", "pitch"]

# Original notebook cell 55 (zero-based)
FOCAL_LENGTH_RATIO = 1.5

# Original notebook cell 56 (zero-based)
def rotation_matrix_3d(
    yaw=0.0,
    pitch=0.0,
    roll=0.0
):

    yaw = np.deg2rad(yaw)
    pitch = np.deg2rad(pitch)
    roll = np.deg2rad(roll)

    # Rotation around X axis
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch), np.cos(pitch)]
    ], dtype=np.float64)

    # Rotation around Y axis
    Ry = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ], dtype=np.float64)

    # Rotation around Z axis
    Rz = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1]
    ], dtype=np.float64)

    return Rz @ Ry @ Rx

# Original notebook cell 57 (zero-based)
def project_image_corners(
    image,
    yaw=0.0,
    pitch=0.0,
    roll=0.0,
    focal_ratio=1.5
):

    h, w = image.shape[:2]

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    focal_length = focal_ratio * max(h, w)

    # Original 2D image corners
    src_points = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)

    # Convert to centered 3D plane
    points_3d = np.array([
        [-cx, -cy, 0],
        [ cx, -cy, 0],
        [ cx,  cy, 0],
        [-cx,  cy, 0]
    ], dtype=np.float64)

    R = rotation_matrix_3d(
        yaw=yaw,
        pitch=pitch,
        roll=roll
    )

    rotated = (R @ points_3d.T).T

    # Position plane in front of camera
    rotated[:, 2] += focal_length

    if np.any(rotated[:, 2] <= 0):
        raise ValueError("Invalid camera projection")

    # Pinhole camera projection
    projected_x = (
        focal_length * rotated[:, 0]
        / rotated[:, 2] + cx
    )

    projected_y = (
        focal_length * rotated[:, 1]
        / rotated[:, 2] + cy
    )

    dst_points = np.column_stack([
        projected_x,
        projected_y
    ]).astype(np.float32)

    return src_points, dst_points

# Original notebook cell 58 (zero-based)
def apply_perspective(
    image,
    yaw=0.0,
    pitch=0.0,
    roll=0.0,
    focal_ratio=1.5
):

    h, w = image.shape[:2]

    src, dst = project_image_corners(
        image,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        focal_ratio=focal_ratio
    )

    # Bounding box of projected image
    min_xy = np.floor(dst.min(axis=0))
    max_xy = np.ceil(dst.max(axis=0))

    output_w = int(max_xy[0] - min_xy[0] + 1)
    output_h = int(max_xy[1] - min_xy[1] + 1)

    # Translate projected corners into output canvas
    dst_shifted = (
        dst - min_xy
    ).astype(np.float32)

    # Compute homography
    H = cv2.getPerspectiveTransform(
        src,
        dst_shifted
    )

    # Warp image
    warped = cv2.warpPerspective(
        image,
        H,
        (output_w, output_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    # Generate validity mask
    original_mask = np.full(
        (h, w),
        255,
        dtype=np.uint8
    )

    valid_mask = cv2.warpPerspective(
        original_mask,
        H,
        (output_w, output_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    metadata = {
        "augmentation": "perspective",
        "yaw": float(yaw),
        "pitch": float(pitch),
        "roll": float(roll),
        "focal_ratio": float(focal_ratio),
        "original_width": w,
        "original_height": h,
        "output_width": output_w,
        "output_height": output_h,
        "valid_area_ratio": float(
            np.mean(valid_mask > 0)
        ),
        "homography": H.tolist()
    }

    return warped, valid_mask, metadata

# Original notebook cell 61 (zero-based)
def apply_rotation(image, angle=0.0):

    h, w = image.shape[:2]

    center = (
        (w - 1) / 2.0,
        (h - 1) / 2.0
    )

    M = cv2.getRotationMatrix2D(
        center,
        angle,
        scale=1.0
    )

    # Transform corners to find output bounds
    corners = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float64)

    transformed = cv2.transform(
        corners[None, :, :],
        M
    )[0]

    min_xy = np.floor(transformed.min(axis=0))
    max_xy = np.ceil(transformed.max(axis=0))

    new_w = int(max_xy[0] - min_xy[0] + 1)
    new_h = int(max_xy[1] - min_xy[1] + 1)

    # Translate to avoid cutting image corners
    M[:, 2] -= min_xy

    rotated = cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    mask = cv2.warpAffine(
        np.full((h, w), 255, dtype=np.uint8),
        M,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    metadata = {
        "augmentation": "rotation",
        "angle": float(angle),
        "original_width": w,
        "original_height": h,
        "output_width": new_w,
        "output_height": new_h,
        "valid_area_ratio": float(
            np.mean(mask > 0)
        ),
        "affine_matrix": M.tolist()
    }

    return rotated, mask, metadata

# Original notebook cell 63 (zero-based)
GEOMETRIC_TYPES = [
    "perspective_yaw",
    "perspective_pitch",
    "rotation"
]

# Original notebook cell 64 (zero-based)
def apply_geometry(
    image,
    augmentation,
    angle,
    split,
    rng,
    random_direction=True
):

    config = GEOMETRIC_CONFIG[split]

    if augmentation == "rotation":
        allowed_angles = config["rotation_angles"]

    elif augmentation in [
        "perspective_yaw",
        "perspective_pitch"
    ]:
        allowed_angles = config["perspective_angles"]

    else:
        raise ValueError(
            f"Unknown augmentation: {augmentation}"
        )

    if abs(angle) not in allowed_angles:
        raise ValueError(
            f"Angle {angle} not allowed for {split}"
        )

    signed_angle = float(angle)

    if random_direction and angle != 0:

        direction = int(rng.choice([-1, 1]))

        signed_angle = abs(angle) * direction

    if augmentation == "perspective_yaw":

        result, mask, metadata = apply_perspective(
            image,
            yaw=signed_angle
        )

    elif augmentation == "perspective_pitch":

        result, mask, metadata = apply_perspective(
            image,
            pitch=signed_angle
        )

    else:

        result, mask, metadata = apply_rotation(
            image,
            angle=signed_angle
        )

    metadata.update({
        "augmentation": augmentation,
        "split": split,
        "requested_angle": float(angle),
        "applied_angle": signed_angle
    })

    return result, mask, metadata
