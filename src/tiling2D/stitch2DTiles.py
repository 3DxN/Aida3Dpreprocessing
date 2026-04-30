# SPDX-License-Identifier: MIT

"""Stitch generated HnE, CD8 and gH2AX tiles and export them as DZI."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np
import tifffile
from PIL import Image


@dataclass(frozen=True)
class TileRecord:
    col: int
    row: int
    x: int
    y: int
    tiff_stem: str


DEFAULT_MESH_FILE_PATTERN = "${data.tilesUrl}/tile__H0${data.H}_V0${data.V}.tif__.gltf"
DEFAULT_FEATURE_FILE_PATTERN = "${data.tilesUrl}/tile__H0${data.H}_V0${data.V}.tif__gh2ax.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read generated HnE, CD8 and gH2AX tile images, stitch them according "
            "to tileArrangement.json, and export each stitched image as Deep Zoom."
        )
    )
    parser.add_argument("tileArrangementFile", type=Path, help="Path to tileArrangement.json")
    parser.add_argument("outputDirectory", type=Path, help="Directory where DZI output is written")
    parser.add_argument("--hne-dir", type=Path, required=True, help="Directory with generated HnE tile images")
    parser.add_argument(
        "--signal-dir",
        type=Path,
        help="Directory containing generated CD8 and gH2AX TIFF stacks",
    )
    parser.add_argument("--cd8-dir", type=Path, help="Directory containing generated CD8 TIFF stacks")
    parser.add_argument("--gh2ax-dir", type=Path, help="Directory containing generated gH2AX TIFF stacks")
    parser.add_argument(
        "--hne-pattern",
        default="pseudoHnE_COL_{col}_ROW_{row}.tif",
        help="Filename pattern for HnE tiles",
    )
    parser.add_argument(
        "--cd8-pattern",
        default="{tiff_stem}_cd8.tif",
        help="Filename pattern for CD8 tiles",
    )
    parser.add_argument(
        "--gh2ax-pattern",
        default="{tiff_stem}_gh2ax.tif",
        help="Filename pattern for gH2AX tiles",
    )
    parser.add_argument(
        "--z-mode",
        choices=("selected", "middle", "index", "max"),
        default="selected",
        help="How to turn 3D CD8/gH2AX stacks into 2D images",
    )
    parser.add_argument(
        "--z-index",
        type=int,
        default=None,
        help="Z index used when --z-mode=index",
    )
    parser.add_argument(
        "--dzi-tile-size",
        type=int,
        default=256,
        help="Tile size used for Deep Zoom output",
    )
    parser.add_argument(
        "--gap-size",
        type=int,
        default=25,
        help="Gap in pixels added between tile rows/columns and before the top/left edge",
    )
    parser.add_argument(
        "--save-stitched-webp",
        action="store_true",
        help="Also save stitched RGB previews as WebP files next to the DZI output",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Path to write the 2D layout/viewer JSON config file",
    )
    parser.add_argument(
        "--tiles-url",
        default="image-tiles",
        help="Value written to the JSON `tiles` field",
    )
    parser.add_argument(
        "--mesh-file-pattern",
        default=DEFAULT_MESH_FILE_PATTERN,
        help="Value written to JSON `fileNamePattern3D.meshFile`",
    )
    parser.add_argument(
        "--feature-file-pattern",
        default=DEFAULT_FEATURE_FILE_PATTERN,
        help="Value written to JSON `fileNamePattern3D.featureFile`",
    )
    return parser.parse_args()


def ensure_dir(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {path}")
    return path


def load_tile_records(tile_arrangement_file: Path) -> tuple[list[TileRecord], int | None]:
    with tile_arrangement_file.open("r", encoding="utf-8") as infile:
        tile_data = json.load(infile)

    tile_indices = tile_data.get("tileIndices_COL-ROW", [])
    tile_displacements = tile_data.get("tileDisplacementsInVoxelUnits", [])
    tiff_files = tile_data.get("tiff3DFilesForSegmentation", [])

    if not tile_indices or not tile_displacements:
        raise ValueError(
            "tileArrangement.json must contain tileIndices_COL-ROW and "
            "tileDisplacementsInVoxelUnits."
        )

    if len(tile_indices) != len(tile_displacements):
        raise ValueError("Tile indices and tile displacements have different lengths.")

    records: list[TileRecord] = []
    for idx, (tile_index, displacement) in enumerate(zip(tile_indices, tile_displacements)):
        col, row = int(tile_index[0]), int(tile_index[1])
        x, y = int(displacement[0]), int(displacement[1])
        tiff_stem = Path(tiff_files[idx]).stem if idx < len(tiff_files) else f"tile__H{col:03d}_V{row:03d}"
        records.append(TileRecord(col=col, row=row, x=x, y=y, tiff_stem=tiff_stem))

    selected_z = None
    selected_substack = tile_data.get("selectedSubstackPixelCoordinates")
    if isinstance(selected_substack, list) and len(selected_substack) >= 2:
        selected_z = int(selected_substack[1])

    return records, selected_z


def render_path(pattern: str, record: TileRecord) -> str:
    return pattern.format(
        col=record.col,
        row=record.row,
        tiff_stem=record.tiff_stem,
    )


def infer_tile_size_from_source(tile_dir: Path, filename_pattern: str, records: Iterable[TileRecord]) -> tuple[int, int]:
    sorted_records = sorted(records, key=lambda record: (record.col, record.row))
    if not sorted_records:
        raise ValueError("At least one tile record is required to infer tile size.")

    first_tile_path = tile_dir / render_path(filename_pattern, sorted_records[0])
    tile_shape = tifffile.imread(first_tile_path).shape
    if len(tile_shape) < 2:
        raise ValueError(f"Could not infer tile size from tile image {first_tile_path}.")
    return int(tile_shape[1]), int(tile_shape[0])


def to_rgba_hne(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = np.repeat(image[..., np.newaxis], 3, axis=2)
    elif image.ndim == 3 and image.shape[2] == 4:
        return image.astype(np.uint8, copy=False)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HnE tile to be 2D grayscale, RGB or RGBA, got {image.shape}.")

    rgba = np.empty((image.shape[0], image.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = image.astype(np.uint8, copy=False)
    rgba[..., 3] = 255
    return rgba


def select_plane(stack: np.ndarray, z_mode: str, selected_z: int | None, z_index: int | None) -> np.ndarray:
    if stack.ndim == 2:
        return stack
    if stack.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D TIFF, got array with shape {stack.shape}.")

    if z_mode == "max":
        return np.max(stack, axis=0)

    if z_mode == "middle":
        index = stack.shape[0] // 2
    elif z_mode == "index":
        if z_index is None:
            raise ValueError("--z-index must be provided when --z-mode=index.")
        index = z_index
    else:
        index = selected_z if selected_z is not None else stack.shape[0] // 2

    index = max(0, min(int(index), stack.shape[0] - 1))
    return stack[index]


def to_rgba_mask(image: np.ndarray, rgb_color: tuple[int, int, int]) -> np.ndarray:
    mask = image > 0
    rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
    for channel_idx, value in enumerate(rgb_color):
        rgba[..., channel_idx] = np.where(mask, value, 0).astype(np.uint8)
    rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    return rgba


def composite_rgba(canvas: np.ndarray, tile_rgba: np.ndarray, top: int, left: int) -> None:
    height, width = tile_rgba.shape[:2]
    target = canvas[top : top + height, left : left + width]

    if np.all(tile_rgba[..., 3] == 255):
        target[...] = tile_rgba
        return

    write_mask = tile_rgba[..., 3] > 0
    target[write_mask] = tile_rgba[write_mask]


def stitch_tiles(
    records: Iterable[TileRecord],
    tile_dir: Path,
    filename_pattern: str,
    loader,
    background_rgba: tuple[int, int, int, int],
    gap_size: int,
) -> np.ndarray:
    loaded_tiles: list[tuple[TileRecord, np.ndarray]] = []

    for record in records:
        tile_path = tile_dir / render_path(filename_pattern, record)
        if not tile_path.exists():
            raise FileNotFoundError(f"Tile image not found: {tile_path}")

        tile_image = loader(tile_path)
        loaded_tiles.append((record, tile_image))
        print(f"Loaded {tile_path} with shape {tile_image.shape}")

    column_bounds: dict[int, list[int]] = {}
    row_bounds: dict[int, list[int]] = {}
    for record, tile_image in loaded_tiles:
        tile_height, tile_width = tile_image.shape[:2]

        if record.col not in column_bounds:
            column_bounds[record.col] = [record.x, record.x + tile_width]
        else:
            column_bounds[record.col][0] = min(column_bounds[record.col][0], record.x)
            column_bounds[record.col][1] = max(column_bounds[record.col][1], record.x + tile_width)

        if record.row not in row_bounds:
            row_bounds[record.row] = [record.y, record.y + tile_height]
        else:
            row_bounds[record.row][0] = min(row_bounds[record.row][0], record.y)
            row_bounds[record.row][1] = max(row_bounds[record.row][1], record.y + tile_height)

    column_starts: dict[int, int] = {}
    current_left = gap_size
    for col in sorted(column_bounds):
        column_starts[col] = current_left
        col_min_x, col_max_x = column_bounds[col]
        current_left += (col_max_x - col_min_x) + gap_size

    row_starts: dict[int, int] = {}
    current_top = gap_size
    for row in sorted(row_bounds):
        row_starts[row] = current_top
        row_min_y, row_max_y = row_bounds[row]
        current_top += (row_max_y - row_min_y) + gap_size

    placements: list[tuple[np.ndarray, int, int]] = []
    canvas_width = 0
    canvas_height = 0
    for record, tile_image in loaded_tiles:
        tile_height, tile_width = tile_image.shape[:2]
        left = column_starts[record.col] + (record.x - column_bounds[record.col][0])
        top = row_starts[record.row] + (record.y - row_bounds[record.row][0])
        canvas_width = max(canvas_width, left + tile_width)
        canvas_height = max(canvas_height, top + tile_height)
        placements.append((tile_image, top, left))

    canvas = np.empty((canvas_height, canvas_width, 4), dtype=np.uint8)
    canvas[...] = np.array(background_rgba, dtype=np.uint8)

    for tile_image, top, left in placements:
        composite_rgba(canvas, tile_image, top=top, left=left)

    return canvas


def downsample_pyramid(image: Image.Image, resample: int) -> list[Image.Image]:
    levels = [image]
    current = image
    while current.width > 1 or current.height > 1:
        next_width = max(1, math.ceil(current.width / 2))
        next_height = max(1, math.ceil(current.height / 2))
        current = current.resize((next_width, next_height), resample=resample)
        levels.append(current)
    levels.reverse()
    return levels


def write_dzi(image_rgba: np.ndarray, output_stem: Path, tile_size: int, resample: int) -> None:
    output_dzi = output_stem.with_suffix(".dzi")
    output_tiles_dir = output_stem.parent / f"{output_stem.name}_files"
    if output_dzi.exists():
        output_dzi.unlink()
    if output_tiles_dir.exists():
        shutil.rmtree(output_tiles_dir)

    image = Image.fromarray(np.ascontiguousarray(image_rgba), mode="RGBA")
    pyramid = downsample_pyramid(image, resample=resample)
    output_tiles_dir.mkdir(parents=True, exist_ok=True)

    for level_idx, level_image in enumerate(pyramid):
        level_dir = output_tiles_dir / str(level_idx)
        level_dir.mkdir(parents=True, exist_ok=True)

        for top in range(0, level_image.height, tile_size):
            for left in range(0, level_image.width, tile_size):
                tile = level_image.crop(
                    (left, top, min(left + tile_size, level_image.width), min(top + tile_size, level_image.height))
                )
                tile.save(level_dir / f"{left // tile_size}_{top // tile_size}.png")

    image_xml = ET.Element(
        "Image",
        TileSize=str(tile_size),
        Overlap="0",
        Format="png",
        xmlns="http://schemas.microsoft.com/deepzoom/2008",
    )
    ET.SubElement(image_xml, "Size", Width=str(image.width), Height=str(image.height))
    ET.ElementTree(image_xml).write(output_dzi, encoding="utf-8", xml_declaration=True)


def rgba_to_rgb(image_rgba: np.ndarray, background_rgb: tuple[int, int, int]) -> np.ndarray:
    alpha = image_rgba[..., 3:4].astype(np.float32) / 255.0
    foreground = image_rgba[..., :3].astype(np.float32)
    background = np.array(background_rgb, dtype=np.float32).reshape((1, 1, 3))
    rgb = foreground * alpha + background * (1.0 - alpha)
    return np.rint(rgb).astype(np.uint8)


def write_webp_preview(
    image_rgba: np.ndarray,
    output_path: Path,
    background_rgb: tuple[int, int, int] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if background_rgb is None:
            image = Image.fromarray(np.ascontiguousarray(image_rgba), mode="RGBA")
        else:
            rgb_image = np.ascontiguousarray(rgba_to_rgb(image_rgba, background_rgb))
            image = Image.fromarray(rgb_image, mode="RGB")
        image.save(output_path, format="WEBP", lossless=True, method=6)
    except Exception as exc:
        raise RuntimeError(f"Pillow failed while writing {output_path}: {exc}") from exc


def write_layout_json(
    output_path: Path,
    images: list[str],
    tiles_url: str,
    gutter: int,
    tile_size: int,
    mesh_file_pattern: str,
    feature_file_pattern: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    layout_config = {
        "images": images,
        "tiles": tiles_url,
        "layout2D": {
            "gutter": gutter,
            "tileSize": tile_size,
            "overlap": 0,
        },
        "fileNamePattern3D": {
            "meshFile": mesh_file_pattern,
            "featureFile": feature_file_pattern,
        },
    }
    with output_path.open("w", encoding="utf-8") as outfile:
        json.dump(layout_config, outfile, indent=2)


def main() -> None:
    args = parse_args()

    if args.z_mode == "index" and args.z_index is None:
        raise ValueError("--z-index is required when --z-mode=index.")

    hne_dir = ensure_dir(args.hne_dir, "HnE tile directory")
    signal_dir = args.signal_dir
    cd8_dir = args.cd8_dir or signal_dir
    gh2ax_dir = args.gh2ax_dir or signal_dir

    if cd8_dir is None or gh2ax_dir is None:
        raise ValueError(
            "Provide --signal-dir or both --cd8-dir and --gh2ax-dir so CD8 and gH2AX inputs can be found."
        )

    cd8_dir = ensure_dir(cd8_dir, "CD8 tile directory")
    gh2ax_dir = ensure_dir(gh2ax_dir, "gH2AX tile directory")

    tile_arrangement_file = args.tileArrangementFile
    if not tile_arrangement_file.exists():
        raise FileNotFoundError(f"tileArrangement.json does not exist: {tile_arrangement_file}")

    output_dir = args.outputDirectory
    output_dir.mkdir(parents=True, exist_ok=True)

    records, selected_z = load_tile_records(tile_arrangement_file)
    print(f"Loaded {len(records)} tile records from {tile_arrangement_file}")
    if selected_z is not None:
        print(f"Using selected z coordinate from metadata: {selected_z}")
    tile_width, tile_height = infer_tile_size_from_source(hne_dir, args.hne_pattern, records)
    if tile_width != tile_height:
        print(f"Warning: inferred non-square tile size {tile_width}x{tile_height}; JSON uses width {tile_width}.")

    hne_image = stitch_tiles(
        records=records,
        tile_dir=hne_dir,
        filename_pattern=args.hne_pattern,
        loader=lambda path: to_rgba_hne(tifffile.imread(path)),
        background_rgba=(255, 255, 255, 255),
        gap_size=args.gap_size,
    )

    cd8_image = stitch_tiles(
        records=records,
        tile_dir=cd8_dir,
        filename_pattern=args.cd8_pattern,
        loader=lambda path: to_rgba_mask(
            select_plane(tifffile.imread(path), args.z_mode, selected_z, args.z_index),
            rgb_color=(255, 0, 0),
        ),
        background_rgba=(0, 0, 0, 0),
        gap_size=args.gap_size,
    )

    gh2ax_image = stitch_tiles(
        records=records,
        tile_dir=gh2ax_dir,
        filename_pattern=args.gh2ax_pattern,
        loader=lambda path: to_rgba_mask(
            select_plane(tifffile.imread(path), args.z_mode, selected_z, args.z_index),
            rgb_color=(255, 255, 0),
        ),
        background_rgba=(0, 0, 0, 0),
        gap_size=args.gap_size,
    )

    if args.save_stitched_webp:
        write_webp_preview(hne_image, output_dir / "hne_stitched.webp", background_rgb=(255, 255, 255))
        write_webp_preview(cd8_image, output_dir / "cd8_stitched.webp")
        write_webp_preview(gh2ax_image, output_dir / "gh2ax_stitched.webp")

    write_dzi(hne_image, output_dir / "hne", tile_size=args.dzi_tile_size, resample=Image.Resampling.BILINEAR)
    write_dzi(cd8_image, output_dir / "cd8", tile_size=args.dzi_tile_size, resample=Image.Resampling.NEAREST)
    write_dzi(gh2ax_image, output_dir / "gh2ax", tile_size=args.dzi_tile_size, resample=Image.Resampling.NEAREST)

    json_output = args.json_output if args.json_output is not None else output_dir.parent / "stitchedTiles.json"
    image_dir_name = output_dir.name
    write_layout_json(
        output_path=json_output,
        images=[
            f"{image_dir_name}/hne.dzi",
            f"{image_dir_name}/cd8.dzi",
            f"{image_dir_name}/gh2ax.dzi",
        ],
        tiles_url=args.tiles_url,
        gutter=args.gap_size,
        tile_size=tile_width,
        mesh_file_pattern=args.mesh_file_pattern,
        feature_file_pattern=args.feature_file_pattern,
    )

    print(f"Wrote DZI output to {output_dir}")
    print(f"Wrote layout JSON to {json_output}")


if __name__ == "__main__":
    main()
