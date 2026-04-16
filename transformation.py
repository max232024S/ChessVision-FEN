from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Point = Tuple[float, float]
SquareInfo = Dict[str, Any]


def load_annotation_data(json_path: str) -> Dict[str, Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def order_board_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """
    Return corners ordered as:
    [bottom_left, bottom_right, top_right, top_left]

    Assumes image coordinates with origin at top-left and positive y downward.
    """
    if len(points) != 4:
        raise ValueError(f"Expected 4 board corner points, got {len(points)}")

    pts = np.asarray(points, dtype=np.float64)
    y_sorted = pts[np.argsort(pts[:, 1])]

    top_two = y_sorted[:2]
    bottom_two = y_sorted[2:]

    top_left = top_two[np.argmin(top_two[:, 0])]
    top_right = top_two[np.argmax(top_two[:, 0])]
    bottom_left = bottom_two[np.argmin(bottom_two[:, 0])]
    bottom_right = bottom_two[np.argmax(bottom_two[:, 0])]

    return np.array([bottom_left, bottom_right, top_right, top_left], dtype=np.float64)


def find_board_polygon(data: Dict[str, Any]) -> np.ndarray:
    for box in data.get("boxes", []):
        if box.get("label") == "board_edges" and box.get("type") == "polygon":
            return order_board_corners(box["points"])
    raise ValueError("Could not find a 'board_edges' " \
    "polygon in annotation data")


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Solve H such that dst ~ H * src for planar homogeneous coordinates.

    src and dst are arrays of shape (4, 2).
    """
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("solve_homography expects src and dst with shape (4, 2)")

    a_rows = []
    b_vals = []
    for (u, v), (x, y) in zip(src, dst):
        a_rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v])
        a_rows.append([0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v])
        b_vals.append(x)
        b_vals.append(y)

    a = np.asarray(a_rows, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    h = np.linalg.solve(a, b)
    h = np.append(h, 1.0)
    return h.reshape(3, 3)


def project_point(H: np.ndarray, u: float, v: float) -> Point:
    p = np.array([u, v, 1.0], dtype=np.float64)
    q = H @ p
    q /= q[2]
    return float(q[0]), float(q[1])


def square_name_from_indices(col: int, row: int) -> str:
    """
    Dataset-specific naming convention from the user:
    - bottom-left is a8
    - bottom-right is a1
    - top-left is h8
    - top-right is h1

    Therefore:
    - moving left -> right changes rank 8 -> 1
    - moving bottom -> top changes file a -> h
    """
    file_letter = chr(ord("a") + row)
    rank_number = 8 - col
    return f"{file_letter}{rank_number}"


def build_square_map(board_corners: np.ndarray) -> Dict[str, SquareInfo]:
    board_plane = np.array(
        [
            [0.0, 0.0],  # bottom-left
            [8.0, 0.0],  # bottom-right
            [8.0, 8.0],  # top-right
            [0.0, 8.0],  # top-left
        ],
        dtype=np.float64,
    )

    H = solve_homography(board_plane, board_corners)

    grid: List[List[Point]] = []
    for row in range(9):
        row_points: List[Point] = []
        for col in range(9):
            row_points.append(project_point(H, col, row))
        grid.append(row_points)

    squares: Dict[str, SquareInfo] = {}
    for row in range(8):
        for col in range(8):
            name = square_name_from_indices(col, row)
            corners = [
                grid[row][col],
                grid[row][col + 1],
                grid[row + 1][col + 1],
                grid[row + 1][col],
            ]
            center = project_point(H, col + 0.5, row + 0.5)
            squares[name] = {
                "name": name,
                "col": col,
                "row": row,
                "corners": corners,  # [bottom-left, bottom-right, top-right, top-left]
                "center": center,
            }

    return squares


def polygon_area(poly: Sequence[Point]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def format_points(points: Sequence[Point]) -> str:
    rounded = [[round(x, 2), round(y, 2)] for x, y in points]
    return str(rounded)


def print_square_areas(squares: Dict[str, SquareInfo]) -> None:
    print("Predicted square polygons:")
    print()
    for row in range(8):
        for col in range(8):
            name = square_name_from_indices(col, row)
            square = squares[name]
            area = polygon_area(square["corners"])
            print(
                f"{name}: {format_points(square['corners'])} "
                f"center={[round(square['center'][0], 2), round(square['center'][1], 2)]} "
                f"area={area:.2f}"
            )
        print()


def draw_prediction_overlay(
    image_path: str,
    squares: Dict[str, SquareInfo],
    output_path: str,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 40)
    except OSError:
        ont = ImageFont.load_default()

    width, height = image.size
    center_radius = max(6, min(width, height) // 200)
    corner_radius = max(4, center_radius // 2)
    text_offset = max(10, center_radius + 2)

    for square_name, square in squares.items():
        cx, cy = square["center"]
        draw.ellipse(
            [
                (cx - center_radius, cy - center_radius),
                (cx + center_radius, cy + center_radius),
            ],
            fill=(255, 0, 0),
            outline=(255, 255, 255),
            width=1,
        )
        draw.text((cx + text_offset, cy - text_offset), square_name, fill=(255, 255, 0), font=font)

        for px, py in square["corners"]:
            draw.ellipse(
                [
                    (px - corner_radius, py - corner_radius),
                    (px + corner_radius, py + corner_radius),
                ],
                fill=(0, 255, 255),
                outline=(0, 0, 0),
                width=1,
            )

    image.save(output_path, quality=95)


def default_output_path(image_path: str) -> str:
    directory = os.path.dirname(image_path)
    base = os.path.basename(image_path)
    return os.path.join(directory, f"predicted_{base}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Project the 64 chessboard squares from annotation_data.json, "
            "print their polygons, and save an overlay image."
        )
    )
    parser.add_argument("annotation_json", help="Path to annotation_data.json")
    parser.add_argument("image_filename", help="Path to the source image file")
    parser.add_argument(
        "--output",
        help="Optional output path for the overlay image. Defaults to predicted_<image_filename>.jpg",
        default=None,
    )
    args = parser.parse_args()

    data = load_annotation_data(args.annotation_json)
    board_corners = find_board_polygon(data)
    squares = build_square_map(board_corners)

    print("Ordered board corners [bottom_left, bottom_right, top_right, top_left]:")
    print(format_points(board_corners.tolist()))
    print()

    print_square_areas(squares)

    output_path = args.output or default_output_path(args.image_filename)
    draw_prediction_overlay(args.image_filename, squares, output_path)
    print(f"Saved overlay image to: {output_path}")


if __name__ == "__main__":
    main()
