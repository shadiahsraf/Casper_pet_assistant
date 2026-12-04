"""Sprite background removal and pixel-art utilities for Casper."""

from __future__ import annotations

import shutil
from collections import deque
from pathlib import Path

from PIL import Image


def is_near_magenta(r: int, g: int, b: int, a: int) -> bool:
    """Return True if an RGBA pixel is transparent or near-magenta background."""
    if a == 0:
        return True
    return r >= 140 and b >= 140 and (min(r, b) - g) >= 50


def remove_magenta_background(image: Image.Image) -> Image.Image:
    """Remove solid/near-magenta background via edge flood-fill, clean fringe, and trim."""
    rgba = image.convert("RGBA")
    width, height = rgba.size
    if width == 0 or height == 0:
        return rgba

    pixels = rgba.load()
    visited = [[False] * width for _ in range(height)]
    queue: deque[tuple[int, int]] = deque()

    def _enqueue_if_bg(x: int, y: int) -> None:
        if 0 <= x < width and 0 <= y < height and not visited[y][x]:
            if is_near_magenta(*pixels[x, y]):
                visited[y][x] = True
                queue.append((x, y))

    for x in range(width):
        _enqueue_if_bg(x, 0)
        _enqueue_if_bg(x, height - 1)
    for y in range(height):
        _enqueue_if_bg(0, y)
        _enqueue_if_bg(width - 1, y)

    while queue:
        cx, cy = queue.popleft()
        pixels[cx, cy] = (0, 0, 0, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            _enqueue_if_bg(nx, ny)

    # Subtle fringe cleanup on edge pixels bordering cleared background
    for y in range(height):
        for x in range(width):
            if visited[y][x]:
                continue
            r, g, b, a = pixels[x, y]
            if a == 0:
                continue
            has_bg_neighbor = any(
                0 <= nx < width and 0 <= ny < height and visited[ny][nx]
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            )
            if has_bg_neighbor:
                magenta_excess = min(r, b) - g
                if magenta_excess >= 35:
                    pixels[x, y] = (0, 0, 0, 0)
                elif magenta_excess >= 15:
                    # Despill magenta tint on anti-aliased edge
                    new_r = min(r, g + 10)
                    new_b = min(b, g + 10)
                    pixels[x, y] = (new_r, g, new_b, max(0, a // 2))

    bbox = rgba.getbbox()
    if bbox is not None:
        rgba = rgba.crop(bbox)
    return rgba


def process_avatar_directory(avatar_dir: Path) -> list[Path]:
    """Back up original sprites to avatar_dir/raw/ and save cleaned RGBA PNGs."""
    raw_dir = avatar_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed: list[Path] = []

    for png_path in sorted(avatar_dir.glob("*.png")):
        raw_path = raw_dir / png_path.name
        if not raw_path.exists():
            shutil.copy2(png_path, raw_path)

        with Image.open(raw_path) as src:
            cleaned = remove_magenta_background(src)
            cleaned.save(png_path, format="PNG")
        processed.append(png_path)

    return processed
