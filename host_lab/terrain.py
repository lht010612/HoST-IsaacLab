"""The original HoST platform/ramp height fields, without Isaac Gym utilities."""

import numpy as np


def height_field(variant, cfg, rng):
    """Return the same tiled height samples and origins as terrain_single.py.

    Platforms use the original 4 m by 6 m raised rectangle. Slopes and walls use
    the original half-tile ramp, capped at one metre. Difficulty is sampled once
    per tile, not once per reset.
    """
    nx = int(cfg.terrain_length / cfg.horizontal_scale)
    ny = int(cfg.terrain_width / cfg.horizontal_scale)
    border = int(cfg.border_size / cfg.horizontal_scale)
    heights = np.zeros((cfg.num_rows * nx + 2 * border, cfg.num_cols * ny + 2 * border), dtype=np.int16)
    origins = np.zeros((cfg.num_rows, cfg.num_cols, 3), dtype=np.float32)
    for row in range(cfg.num_rows):
        for col in range(cfg.num_cols):
            difficulty = float(rng.choice(cfg.difficulty))
            tile = np.zeros((nx, ny), dtype=np.int16)
            if variant == "platform":
                height = int(20 + difficulty * 80)
                tile[nx // 2 - 20:nx // 2 + 20, ny // 2 - 30:ny // 2 + 30] = height
            else:
                x = nx // 2 - np.arange(nx // 2)
                maximum = int(difficulty * cfg.horizontal_scale / cfg.vertical_scale * nx)
                tile[:nx // 2] = np.clip(maximum * x[:, None] / nx, 0, 200).astype(np.int16)
            x0, y0 = border + row * nx, border + col * ny
            heights[x0:x0 + nx, y0:y0 + ny] = tile
            sx = int(1 / cfg.horizontal_scale)
            z = tile[nx // 2 - sx:nx // 2 + sx, ny // 2 - sx:ny // 2 + sx].max() * cfg.vertical_scale
            origins[row, col] = ((row + 0.5) * cfg.terrain_length, (col + 0.5) * cfg.terrain_width, z)
    return heights, origins
