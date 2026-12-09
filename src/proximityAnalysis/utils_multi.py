from radiomics.glcm import RadiomicsGLCM as glcm
import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage.morphology import binary_dilation, binary_erosion
from scipy.spatial.distance import cdist
import numpy as np
from config import *
from tqdm import tqdm
from skimage.measure import regionprops, label


def get_bounding_boxes(image):
	props = regionprops(image)
	bboxes = {}
	for prop in props:
        # prop.bbox = (min_row, min_col, max_row, max_col) for 2‑D
        # 3D result: (min_z, min_row, min_col, max_z, max_row, max_col)
		bboxes[prop.label] = prop.bbox
	return bboxes

# gateway functions to compute features for roi using in parallel
def numbers_of_neighbors_within_radius(lbl, gh2ax_segmentation, cd8_segmentation, radii):
    if lbl == 0:
        return None
    n = get_neighbors(lbl, gh2ax_segmentation, cd8_segmentation, radius=radii)
    return lbl, [len(i) for i in n]

def find_neighbors(lbl, segmentation_masked):
    neighbors = get_neighbors(lbl, segmentation_masked)
    return lbl, neighbors

def compute_features_for_roi(img, roi, lbl):
    props = get_features(img, roi).flatten()
    return lbl, props

def process_gH2AX(segmentation_masked_chunk, labels_chunk, threshold):
    results = []
    for lbl in labels_chunk:
        roi = segmentation_masked_chunk == lbl
        if np.count_nonzero(roi) < threshold:
            results.append((lbl, roi))
        else:
            results.append((lbl, None))
    return results
   
# compute glcm features
def get_features(img, roi):
    # To prevent memory errors caused by high dynamic range, this section
    # normalizes the image intensities using the Z-score method. The statistics
    # (mean and standard deviation) are calculated *only* from the voxels
    # within the provided Region of Interest (ROI) to ensure that the
    # normalization is relevant to the tissue being analyzed.

    roi_voxels = img[roi > 0]

    # This check prevents errors if the ROI is unexpectedly empty.
    if roi_voxels.size > 0:
        mean_roi = np.mean(roi_voxels)
        std_roi = np.std(roi_voxels)
    else:
        mean_roi = 0
        std_roi = 1.0 # Avoid division by zero in the unlikely case of an empty ROI

    # We check if std_roi is close to zero to avoid division by zero errors,
    # which can happen if the ROI contains voxels of a single intensity value.
    if std_roi > 1e-6:
        img = (img - mean_roi) / std_roi
    else:
        img = img - mean_roi
    
    print(f"DEBUG: Image normalized using ROI mean={mean_roi:.2f}, std={std_roi:.2f}")

    img = sitk.GetImageFromArray(img, isVector=True)
    roi = sitk.GetImageFromArray(roi.astype(int), isVector=True)
    g = glcm(inputImage=img, inputMask=roi, distances=[1,3,5,7], dirs=[1,2,3,4,5,6,7,8], normed=False, bins=256)
    g.enableAllFeatures()
    try:
        g.execute()
    except:
        props=[0,0,0,0,0,0]
    else:
        props = [g.getAutocorrelationFeatureValue(), g.getClusterProminenceFeatureValue(), g.getContrastFeatureValue(), g.getCorrelationFeatureValue(), g.getJointEnergyFeatureValue(), g.getIdFeatureValue()]
    return np.array(props)

# create circular neighborhood(s) centered on the specified cell (lbl)
def get_neighbors(lbl, img, img2=None, radius=[64]):
	roi = img==lbl

	zc,yc,xc = ndimage.measurements.center_of_mass(roi)

	z,y,x = np.mgrid[0:img.shape[0]:1, 0:img.shape[1]:1, 0:img.shape[2]:1]

	neighbors = []
	for r in radius:
		mask = np.sqrt((z - zc)**2 + (y - yc)**2 + (x - xc)**2)
		mask[mask > r] = 0
		mask[mask > 0] = 1

		neighborhood = (img if img2 is None else img2)*mask
		if img2 is None:
			neighborhood[neighborhood==lbl] = 0

		neighbors.append(np.unique(neighborhood))

	return neighbors

"""
Instead of defining neighborhood criterium by distance from centroid of label in image 1 to any point of label in image 2 (function `get_neighbors`):
May replace this by working with centroids of labels in two images (initially) - and correct by, e.g., diameter of labels if necessary (likely it is not).
Note: Search restricted to segmentation labels actually identified as corresponding to, e.g., CD8 or GH2AX
"""
def get_neighbors_by_centroids(im1, im2, radius=[64]):


	regions1 = regionprops(label(im1)) 
	regions2 = regionprops(label(im2))


	pairwise_distances = {}

	for r1 in regions1:
		id1 = r1.label
		coords1 = r1.coords  # (N1, 2) array of (row, col)

		pairwise_distances[id1] = {}

		for r2 in regions2:
			id2 = r2.label
			coords2 = r2.coords  # (N2, 2)

			# Compute all pairwise distances between pixels of the two regions
			d = cdist(coords1, coords2)  # shape (N1, N2)

			# Shortest distance between the two regions
			min_dist = d.min()

			pairwise_distances[id1][id2] = min_dist

	print("PAIRWISE DISTANCES")
	for id1, row in pairwise_distances.items(): 
		for id2, dist in row.items(): 
			print(f"Region {id1} (img1) → Region {id2} (img2): {dist:.2f} pixels")







def get_cd8_segmentation_by_dilation(segmentation, cd8_mask):
	cd8_nuclei_segmentation = segmentation.copy()
	labelIDs = np.unique(segmentation)
	print(f'CD8 analysis with segmentation label image. Number of segments: {len(labelIDs)-1}')
	# INPUT: semantic segmentation label map, CD8 mask (thresholded CD8 image)
	retainedLabels = []	
	
	props = regionprops(segmentation)
	bboxes = {}
	for prop in props:
        # prop.bbox = (min_row, min_col, max_row, max_col) for 2‑D
        # 3D result: (min_z, min_row, min_col, max_z, max_row, max_col)
		bboxes[prop.label] = prop.bbox

	for lbl in labelIDs[1:]: # Value 0 corresponds to background label (by convention)
		# Crop segmentation by bounding box, then extend for dilation
		DL = 3
		
		bbox = bboxes[lbl]
		dilated_bbox = (bbox[0]-DL,bbox[1]-DL,bbox[2]-DL,bbox[3]+DL,bbox[4]+DL,bbox[5]+DL)
		xmin,ymin,zmin,xmax,ymax,zmax=dilated_bbox

		# Crop at margins, no padding
		xmin,ymin,zmin = max(0,xmin), max(0,ymin), max(0,zmin)
		segmentationImgDim= segmentation.shape
		xmax,ymax,zmax = min(segmentationImgDim[0],zmax),min(segmentationImgDim[1],ymax),min(segmentationImgDim[2],zmax)
	
		segmentation_crop_with_margin =  segmentation[xmin:xmax,ymin:ymax,zmin:zmax]
		cd8_mask_crop_with_margins = cd8_mask[xmin:xmax,ymin:ymax,zmin:zmax]

		roi = segmentation_crop_with_margin==lbl
		
		if segmentation_crop_with_margin.size == 0:
			pass
		roi_dilated = binary_dilation(roi, iterations=3)
		roi_eroded = binary_erosion(roi, iterations=3)
		roi_boundary = np.logical_xor(roi_dilated,roi_eroded)
		cd8_roi = cd8_mask_crop_with_margins*roi_boundary
		roi_boundary_count = np.count_nonzero(roi_boundary)
		if roi_boundary_count == 0: # avoid div0
			continue 
		overlap = np.count_nonzero(cd8_roi)/roi_boundary_count
		if overlap > cd8_dapi_box_overlap_threshold:
			print(f"Label retained: {lbl}")
			retainedLabels.append(lbl)
	
	# Generate segmentation label image where only `retainedLabels` values are present		
	mask = np.isin(segmentation, retainedLabels)
	cd8_nuclei_segmentation = np.full_like(segmentation, fill_value=0)
	cd8_nuclei_segmentation[mask] = segmentation[mask]

	return cd8_nuclei_segmentation


def pseudo_class_to_histogram_neighbors(pseudo_labels, cellids, neighbors, n_classes=None, normalize=False):
	if not n_classes:
		n_classes = len(np.unique(pseudo_labels))

	histogram = np.zeros((len(cellids),n_classes))

	neighbor_indices = {}
	for i in range(len(cellids)):
		neighbor_indices['_'.join(cellids[i])] = i

	for idx,cellid in enumerate(cellids):
		for neighbor in neighbors[idx]:
			if neighbor == 0:
				continue
			n_idx = neighbor_indices[cellid[0] + '_' + cellid[1] + '_' + str(neighbor)]
			histogram[idx,pseudo_labels[n_idx]] += 1

	return histogram

def pseudo_class_to_heatmap(pseudo_labels, cellids, neighbors, n_classes=None, normalize=False):
	if not n_classes:
		n_classes = len(np.unique(pseudo_labels))
	heatmap = np.zeros((n_classes,n_classes))

	neighbor_indices = {}
	for i in range(len(cellids)):
		neighbor_indices['_'.join(cellids[i])] = i

	for idx,cellid in enumerate(cellids):
		for neighbor in neighbors[idx]:
			if neighbor == 0:
				continue
			n_idx = neighbor_indices[cellid[0] + '_' + cellid[1] + '_' + str(neighbor)]
			heatmap[pseudo_labels[n_idx],pseudo_labels[idx]] += 1

	heatmap /= heatmap.sum()

	return heatmap
