
# SPDX-License-Identifier: MIT

# Scanning CD8 and gammaH2aX blocks (3D) to get z-layer with maximum surface across both. Used for visualisation in AIDA-3D. Corresponding H&E layers will be extracted at this z-layer.

"""
Read 2D layout from tileArrangements.json file, extract corresponding 2D slices from the 3D stacks for CD8 and gammaH2aX, and stitch them together with the H&E tiles to create composite images for visualisation in AIDA-3D.
Script to run for each image output (e.g., HnE, CD8, gammaH2aX) separately, using the same geometry (z-layer, tile size, gaps) for stitching HnE, CD8 and gammaH2aX.

Input required from tileArrangements.json file:
- File paths for the 2D tiles (H&E, CD8, gammaH2aX) and their arrangement in the grid (row, column)
- Tile size (width, height)
- Gap size between tiles (if any)
- Z-layer to extract from the 3D stacks for CD8 and gammaH2aX (if applicable)

Assumption: 3D images from which 2D slices are extracted may be sub-sampled in z, so the z-layer index may not correspond to the same physical depth across different tiles. 
The script will need to handle this appropriately, possibly by using metadata from the tileArrangements.json file to determine the correct z-layer for each tile.

Geometry (z-layer, tile size, gaps) used for stitching HnE is used for CD8 and gammaH2aX as well, so that the same z-layer is extracted across all channels for a given tile. 
The script will need to ensure that the correct z-layer is extracted for each tile based on the geometry specified in the tileArrangements.json file. 
"""

from pathlib import Path
from glob import glob
import tifffile
import argparse
import numpy as np

inputPath = Path('..')/'..'/'extracted'

EXTRACTED_Z_LAYER=128
AIDA_TILE_SIZE=302
TILE_SIZE=682
AIDA_GAP_SIZE=25  # This may not be required
AIDA_GAP_SIZE_PRE_SCALE =int( 1.0 * TILE_SIZE / AIDA_TILE_SIZE * AIDA_GAP_SIZE )

GAP = AIDA_GAP_SIZE_PRE_SCALE # *0 # may use negative numbers to reduce overlap for stitching (one wins)

MAX_COL=3
MAX_ROW=3

IMG_WIDTH_STITCHED = MAX_COL * (TILE_SIZE + GAP) - GAP
IMG_HEIGHT_STITCHED = MAX_ROW * (TILE_SIZE + GAP) - GAP


def targetTileArea(col, row):
    """Calculate the pixel coordinates for the target tile area in the stitched image based on the column and row indices."""
    c_start, c_end, r_start, r_end  = col*(TILE_SIZE+GAP)+GAP, (col+1)*(TILE_SIZE+GAP), row*(TILE_SIZE+GAP)+GAP, (row+1)*(TILE_SIZE+GAP)
    return c_start, c_end, r_start, r_end


def main():

    parser = argparse.ArgumentParser(description='Generate assembled 2D tiles with gaps for visualisation in AIDA-3D.')
    
    parser.add_argument('tileArrangementsFile', metavar='tileFileInput', type=argparse.FileType('r'), 
            help = 'Tile layout file.'    )

    parser.add_argument('imageSourcePath', metavar='imageSource', type=argparse.FileType('r'), 
            help = 'Image source path and filename pattern')
    parser.add_argument('outputDirectory', metavar='outputDirectory', type=argparse.FileType('r'), 
            help = 'Directory to write generated 2D data to')

    args = parser.parse_args()



    # File name format: 
    # tile__H000_V000.tif_CELLPOSE-LABELS_cp_masks_cd8.tif     
    # tile__H002_V000.tif_CELLPOSE-LABELS_cp_masks_gh2ax.tif

    stitched_hne = 255 * np.ones((IMG_HEIGHT_STITCHED+GAP,IMG_HEIGHT_STITCHED+GAP,4),dtype=np.uint8) 
    for row in range(0,MAX_ROW):
        for col in range(0,MAX_COL):
            hne_slice = tifffile.imread(f'pseudoHnE_COL_{col}_ROW_{row}.tif')
            print(row, col, hne_slice.shape)
            c_start, c_end, r_start, r_end  = targetTileArea(col, row)
            stitched_hne[c_start:c_end,r_start:r_end,0:3] = hne_slice
            stitched_hne[:,:,3] =255 #Alpha channel
    tifffile.imwrite('stitched_hne.tif', stitched_hne)

    stitched_cd8 = np.zeros((IMG_HEIGHT_STITCHED+GAP,IMG_HEIGHT_STITCHED+GAP,4),dtype=np.uint8) 
    for row in range(0,MAX_ROW):
        for col in range(0,MAX_COL):
            cd8_slice = tifffile.imread(f'{inputPath}/tile__H00{row}_V00{col}.tif_CELLPOSE-LABELS_cp_masks_cd8.tif')[EXTRACTED_Z_LAYER]
            print(row, col, cd8_slice.shape)
            c_start, c_end, r_start, r_end  = targetTileArea(col, row)
            stitched_cd8[c_start:c_end,r_start:r_end,0] = 255*(cd8_slice > 0) #red
            stitched_cd8[c_start:c_end,r_start:r_end,3] = 255*(cd8_slice>0) # alpha
    tifffile.imwrite('stitched_cd8.tif', stitched_cd8)

    stitched_gH2aX = np.zeros((IMG_HEIGHT_STITCHED+GAP,IMG_HEIGHT_STITCHED+GAP,4),dtype=np.uint8)
    for row in range(0,MAX_ROW):
        for col in range(0,MAX_COL):
            gH2aX_slice = tifffile.imread(f'{inputPath}/tile__H00{row}_V00{col}.tif_CELLPOSE-LABELS_cp_masks_gh2ax.tif')[EXTRACTED_Z_LAYER]        
            print(row, col, gH2aX_slice.shape)
            c_start, c_end, r_start, r_end  = targetTileArea(col, row)
            stitched_gH2aX[c_start:c_end,r_start:r_end,1] = 255*(gH2aX_slice > 0) # green
            stitched_gH2aX[c_start:c_end,r_start:r_end,0] = 255*(gH2aX_slice > 0) # red
            stitched_gH2aX[c_start:c_end,r_start:r_end,3] = 255*(gH2aX_slice>0) # alpha
    tifffile.imwrite('stitched_gH2aX.tif', stitched_gH2aX)

if __name__ == "__main__":
    main()