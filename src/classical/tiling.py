from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:

    object_id: int
    tile_id: str

    scale: float

    x: int
    y: int

    width: int
    height: int


def sliding_positions(length, window, stride):

    if window > length:
        return []

    positions = list(
        range(0, length - window + 1, stride)
    )

    last_position = length - window

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def generate_tiles(
    image,
    object_id,
    scales=(0.15, 0.25, 0.40),
    overlap=0.50,
    min_tile_size=32
):

    if not 0 <= overlap < 1:
        raise ValueError("Invalid overlap")

    height, width = image.shape[:2]

    min_side = min(height, width)

    if min_side < min_tile_size:
        return

    used_sizes = set()

    for scale in scales:

        tile_size = max(
            min_tile_size,
            round(min_side * scale)
        )

        tile_size = min(tile_size, min_side)

        if tile_size in used_sizes:
            continue

        used_sizes.add(tile_size)

        stride = max(
            1,
            round(tile_size * (1 - overlap))
        )

        x_positions = sliding_positions(
            width, tile_size, stride
        )

        y_positions = sliding_positions(
            height, tile_size, stride
        )

        for y in y_positions:
            for x in x_positions:

                tile_image = image[
                    y:y + tile_size,
                    x:x + tile_size
                ]

                tile = Tile(
                    object_id=int(object_id),
                    tile_id=(
                        f"{object_id}_{tile_size}_{x}_{y}"
                    ),
                    scale=float(scale),
                    x=x,
                    y=y,
                    width=tile_size,
                    height=tile_size
                )

                yield tile_image, tile