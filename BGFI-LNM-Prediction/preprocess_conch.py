"""Extract patches or patch features at different magnifications using CONCH model.

Modified from original preprocess.py to use CONCH instead of ResNet50.
"""

import os
import sys

# ===============================================================
# Add the project root to Python path
# Assumes this script is located under the project directory
current_dir = os.path.dirname(os.path.abspath(__file__))  # script directory
project_root = os.path.dirname(current_dir)  # project root directory
sys.path.append(project_root)
# ===============================================================

# ===============================================================
# Optional OpenSlide DLL directory for Windows users.
# Set the environment variable OPENSLIDE_DLL_PATH if OpenSlide DLLs
# are not discoverable from the system PATH.
openslide_dll_path = os.environ.get("OPENSLIDE_DLL_PATH", "")
if hasattr(os, 'add_dll_directory') and openslide_dll_path and os.path.exists(openslide_dll_path):
    os.add_dll_directory(openslide_dll_path)
# ===============================================================

import argparse
import gc
import glob
from pathlib import Path
from math import ceil, floor
from collections import OrderedDict

import openslide  # import after adding DLL directory
import numpy as np
import cv2
import pandas as pd
import h5py
import torch
from PIL import Image
from conch.open_clip_custom import create_model_from_pretrained

# Optional dependency: histocartography is used for Gaussian tissue masking in
# CAMELYON16/CRC. If it's not installed, we keep the script importable and raise
# a clear error only when that dataset path is used.
try:
    from histocartography.preprocessing import GaussianTissueMask  # type: ignore
except Exception:  # pragma: no cover
    GaussianTissueMask = None
from zoommil.utils.preprocessing import MaskedGridPatchExtractor
from zoommil.utils.preprocessing import pad_image_with_factor, get_image_at, get_tissue_mask


def generate_robust_tissue_mask(image_rgb):
    """\
    Robust tissue detection based on HSV saturation and Otsu thresholding.
    This mask removes most white background and small artifacts.
    """
    # 1. Convert to a NumPy array if the input is a PIL image
    img_arr = np.array(image_rgb)
    if img_arr.dtype != np.uint8:
        img_arr = img_arr.astype(np.uint8)

    # 2. Convert to HSV color space
    hsv = cv2.cvtColor(img_arr, cv2.COLOR_RGB2HSV)

    # 3. Extract the saturation channel; tissue is more saturated than white background
    s_channel = hsv[:, :, 1]

    # 4. Apply Otsu adaptive thresholding
    _, mask = cv2.threshold(s_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5. Morphological cleanup to remove small artifacts and fill tissue gaps
    kernel_close = np.ones((7, 7), np.uint8)  # close small gaps
    kernel_open = np.ones((5, 5), np.uint8)   # remove small artifacts

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    # Normalize to a float32 binary mask
    return (mask > 0).astype(np.float32)


class MaskedGridCONCHFeatureExtractor:
    """
    CONCH-based feature extractor for grid patches with tissue masking.
    Replaces the original ResNet50-based MaskedGridDeepFeatureExtractor.
    """
    
    def __init__(self, patch_size=224, tissue_thresh=0.1, downsample_factor=1, 
                 batch_size=16, num_workers=4, seed=1, hf_auth_token=None):
        """
        Initialize CONCH feature extractor.
        
        Args:
            patch_size: Size of patches to extract features from
            tissue_thresh: Threshold for tissue detection
            downsample_factor: Downsampling factor for processing
            batch_size: Batch size for feature extraction
            num_workers: Number of workers for data loading
            seed: Random seed
            hf_auth_token: Hugging Face authentication token for CONCH
        """
        self.patch_size = patch_size
        self.tissue_thresh = tissue_thresh
        self.downsample_factor = downsample_factor
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        
        # Set device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load CONCH model
        print("Loading CONCH model...")
        try:
            self.model, self.preprocess = create_model_from_pretrained(
                'CONCH_ViT-B-16',
                "hf_hub:MahmoodLab/conch",
                hf_auth_token=hf_auth_token
            )
            self.model.to(self.device)
            self.model.eval()
            print(f"CONCH model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Failed to load CONCH model: {e}")
            raise e
    
    def process(self, image, tissue_mask):
        """
        Extract CONCH features from image patches using tissue mask.
        
        Args:
            image: Input image (numpy array)
            tissue_mask: Binary tissue mask
            
        Returns:
            indices: Dictionary of valid patch coordinates
            features: Dictionary of extracted features
        """
        # Get image dimensions
        h, w = image.shape[:2]
        
        # Calculate number of patches
        n_patches_h = h // self.patch_size
        n_patches_w = w // self.patch_size
        
        indices = OrderedDict()
        features = OrderedDict()
        
        # Process patches in batches
        batch_patches = []
        batch_coords = []
        
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                # Extract patch coordinates
                y_start = i * self.patch_size
                y_end = y_start + self.patch_size
                x_start = j * self.patch_size
                x_end = x_start + self.patch_size
                
                # Check if patch has enough tissue
                patch_mask = tissue_mask[y_start:y_end, x_start:x_end]
                tissue_ratio = np.mean(patch_mask)
                
                if tissue_ratio >= self.tissue_thresh:
                    # Extract image patch
                    patch = image[y_start:y_end, x_start:x_end]
                    
                    # Convert to PIL Image for CONCH preprocessing
                    if len(patch.shape) == 3:
                        patch_pil = Image.fromarray(patch.astype(np.uint8))
                    else:
                        # Convert grayscale to RGB
                        patch_pil = Image.fromarray(patch.astype(np.uint8)).convert('RGB')
                    
                    batch_patches.append(patch_pil)
                    batch_coords.append((i, j))
                    indices[(i, j)] = (True,)  # Mark as valid
                    
                    # Process batch when full
                    if len(batch_patches) >= self.batch_size:
                        batch_features = self._extract_batch_features(batch_patches)
                        for k, coord in enumerate(batch_coords):
                            features[coord] = batch_features[k]
                        
                        batch_patches = []
                        batch_coords = []
        
        # Process remaining patches
        if batch_patches:
            batch_features = self._extract_batch_features(batch_patches)
            for k, coord in enumerate(batch_coords):
                features[coord] = batch_features[k]
        
        return indices, features
    
    def _extract_batch_features(self, patch_batch):
        """
        Extract CONCH features from a batch of patches.
        
        Args:
            patch_batch: List of PIL Image patches
            
        Returns:
            List of feature vectors
        """
        batch_features = []
        
        with torch.inference_mode():
            for patch_pil in patch_batch:
                # Preprocess patch
                processed_patch = self.preprocess(patch_pil).unsqueeze(0).to(self.device)
                
                # Extract features using CONCH
                feature_vector = self.model.encode_image(
                    processed_patch, 
                    proj_contrast=False, 
                    normalize=True  # use normalized CONCH image features
                )
                
                batch_features.append(feature_vector.cpu().numpy().flatten())
        
        return batch_features


def run(out_path, in_path, mode, dataset, patch_size, hf_auth_token=None):

    # tissue mask and magnifications
    if dataset == 'CAMELYON16':
        tissue_threshold = 0.1
        magnifications = [10.0, 20.0]
        if GaussianTissueMask is None:
            raise ImportError(
                'Missing optional dependency "histocartography" required for CAMELYON16 tissue masking. '
                'Install it or use dataset=BRIGHT (RobustOtsu mask).'
            )
        mask_generator = GaussianTissueMask(sigma=20, kernel_size=100, downsampling_factor=8)
        file_ext = ".svs"
    elif dataset == 'CRC':
        tissue_threshold = 0.5
        magnifications = [5.0, 10.0, 20.0]
        if GaussianTissueMask is None:
            raise ImportError(
                'Missing optional dependency "histocartography" required for CRC tissue masking. '
                'Install it or use dataset=BRIGHT (RobustOtsu mask).'
            )
        mask_generator = GaussianTissueMask(sigma=10, kernel_size=7, downsampling_factor=4)
        file_ext = ".tif"
    elif dataset == 'BRIGHT':
        # Tissue threshold for BRIGHT preprocessing
        # Require at least half of the low-magnification region to contain tissue
        tissue_threshold = 0.5
        magnifications = [1.25, 2.5, 5.0, 10.0]
        mask_generator = "RobustOtsu"  # custom mask generator flag
        file_ext = ".svs"
    else:
        raise ValueError(f'Preprocessing for dataset "{dataset}" not implemented!')

    # get extractor
    if mode == 'features':
        extractor = MaskedGridCONCHFeatureExtractor(
            patch_size=patch_size,
            tissue_thresh=tissue_threshold,
            downsample_factor=1,
            batch_size=8,  # Reduced batch size for CONCH
            num_workers=4,
            seed=1,
            hf_auth_token=hf_auth_token
        )
    elif mode == 'patches':
        extractor = MaskedGridPatchExtractor(patch_size=patch_size, tissue_thresh=tissue_threshold)
    else:
        raise ValueError(f'Invalid mode "{mode}"!')

    if not os.path.exists(out_path):
        os.makedirs(out_path)

    # ================= Locate target files =================
    file_paths = []
    print(f"Searching for {file_ext} files in {in_path}...")

    if not os.path.exists(in_path):
        print(f"Error: input folder not found: {in_path}")
        return

    # Search only the current directory level
    for file in os.listdir(in_path):
        if file.endswith(file_ext) and not file.startswith('._'):  # ignore macOS hidden files
            full_path = os.path.join(in_path, file)
            file_paths.append(full_path)

    if len(file_paths) == 0:
        print(f"Error: no {file_ext} files found in {in_path}. Please check the path or file extension.")
        return
    else:
        print(f"Found {len(file_paths)} files. Starting processing...")
    # =========================================================

    # extract patches or patch features for each image
    for fp in file_paths:
        filename = Path(fp).stem
        
        # =========== Safe resume and corrupted-file cleanup ===========
        expected_h5_path = os.path.join(out_path, f'{filename}.h5')
        if os.path.exists(expected_h5_path):
            is_valid = False
            try:
                # Open the H5 file in read-only mode to check whether it is complete
                with h5py.File(expected_h5_path, 'r') as hf:
                    # Check whether features at the highest magnification have been written
                    # In this pipeline, 10.0x is written last; its presence indicates completion
                    if '10.0x_patches' in hf.keys():
                        is_valid = True
            except Exception:
                pass  # treat unreadable files as corrupted
                
            if is_valid:
                print(f'[Skip] Complete file already exists: {filename}.h5')
                continue
            else:
                print(f'[Reset] Incomplete or corrupted feature file found: {filename}.h5. Re-extracting...')
                try:
                    os.remove(expected_h5_path) # remove corrupted file before reopening in append mode
                except Exception as e:
                    print(f"Unable to delete corrupted file. Please check manually: {e}")
        # ====================================================================
        
        print(f'Open {fp}...')
        image = openslide.OpenSlide(fp)

        if mode == "features":
            print('Extract CONCH features...')
            valid_features = extract_features(image, extractor, mask_generator, magnifications, patch_size)

            print('Save as .h5 file...')
            for mag_key in valid_features.keys():
                coords_per_mag = []
                for key, val in valid_features[mag_key].items():
                    coords_per_mag.append(np.array([int(x) for x in key.split('_')]))
                feat_matrix = pd.DataFrame(valid_features[mag_key], columns=valid_features[mag_key].keys())
                feat_matrix = feat_matrix.to_numpy().transpose(-1, -2)
                with h5py.File(os.path.join(out_path, f'{filename}.h5'), 'a') as hf:
                    hf.create_dataset(f'{mag_key}_patches', data=feat_matrix)
                    hf.create_dataset(f'{mag_key}_coords', data=np.array(coords_per_mag))
                del feat_matrix
            del valid_features, image

        else:
            print('Extract patches...')
            valid_patches = extract_patches(image, extractor, mask_generator, magnifications, patch_size)

            print('Save as .h5 file...')
            for mag_key in valid_patches.keys():
                coords_per_mag = []
                patches_per_mag = []
                for key, val in valid_patches[mag_key].items():
                    patches_per_mag.append(val)
                    coords_per_mag.append(np.array([int(x) for x in key.split('_')]))
                with h5py.File(os.path.join(out_path, f'{filename}.h5'), 'a') as hf:
                    hf.create_dataset(mag_key + '_patches', data=np.array(patches_per_mag))  # dim = N x 3 x patch_size x patch_size 
                    hf.create_dataset(mag_key + '_coords', data=np.array(coords_per_mag))
                del patches_per_mag
                del coords_per_mag
            del valid_patches, image
        gc.collect()
            

def extract_features(image, extractor, mask_generator, magnifications, patch_size):

    # sort magnifications from lowest to highest
    magnifications.sort()
    features_all_mags = [[] for i in range(len(magnifications))]

    # assert that all factors between magnifications are 2
    assert set([magnifications[i+1]/magnifications[i] for i in range(len(magnifications)-1)]) == {2}

    # get image at the highest requested magnification
    high_mag_img = get_image_at(image, magnifications[-1])

    # pad such that image size is divisible by a multiple of the patch size
    high_mag_img = pad_image_with_factor(high_mag_img, patch_size=patch_size, factor=2**(len(magnifications)-1))
    high_mag_size = high_mag_img.shape

    # extract features at high magnification
    mask = np.ones(high_mag_img.shape[:-1])
    _, features = extractor.process(high_mag_img, mask)
    features_all_mags[-1] = features
    del high_mag_img, mask, features

    # extract features of the image at all other magnifications
    low_index = None
    for i_mag, mag in enumerate(magnifications[:-1]):
        # read image at given magnification and pad accordingly
        k = int(magnifications[-1] // mag)
        image_at_mag = get_image_at(image, mag)
        size = image_at_mag.shape
        top_pad = floor((high_mag_size[0]/k - size[0])/2)
        bottom_pad = ceil((high_mag_size[0]/k - size[0])/2)
        left_pad = floor((high_mag_size[1]/k - size[1])/2)
        right_pad = ceil((high_mag_size[1]/k - size[1])/2)
        image_at_mag = np.pad(image_at_mag, ((top_pad, bottom_pad), (left_pad, right_pad), (0,0)),
                                mode='constant', constant_values=255)

        if i_mag == 0:
            if mask_generator == "RobustOtsu":
                print('Get tissue mask using Robust Otsu...', flush=True)
                # Use the custom robust tissue mask function
                mask = generate_robust_tissue_mask(image_at_mag)
            else:
                print('Get tissue mask...', flush=True)
                mask = get_tissue_mask(image_at_mag, mask_generator)
        else:
            # all the patches are artifically set to valid and removed later based on low mag mask
            mask = np.ones(image_at_mag.shape[:-1])
        
        # extract all features
        print('Extract CONCH features...', flush=True)
        index, features = extractor.process(image_at_mag, mask)

        # if no patch contains more tissue than the threshold, use all patches
        if not any([is_valid[0] for coords, is_valid in index.items()]):
            print('Mask too restrictive, extracting all patches...', flush=True)
            index, features = extractor.process(image_at_mag, np.ones(mask.shape))

        del image_at_mag, mask
        if i_mag == 0:
            low_index = index
        features_all_mags[i_mag] = features
        del features

    # loop over valid patches at lowest magnifcation and recursively get all sub-patch features from higher magnifications
    valid_features = OrderedDict({f'{m}x': OrderedDict() for m in magnifications})
    for coords, is_valid in low_index.items():
        idx_h, idx_w = coords
        prefix = f'{idx_h}_{idx_w}'
        if is_valid[0]:
            valid_features[f'{magnifications[0]}x'][prefix] = np.array(features_all_mags[0][coords])
            valid_features = get_valid_features(valid_features, features_all_mags, 1, magnifications, idx_h, idx_w, prefix)
    return valid_features


def extract_patches(image, extractor, mask_generator, magnifications, patch_size):

    # sort requested magnifications from lowest to highest
    magnifications.sort()

    # assert that all factors between magnifications are 2
    assert set([magnifications[i+1]/magnifications[i] for i in range(len(magnifications)-1)]) == {2}

    # get image at the highest requested magnification
    high_mag_img = get_image_at(image, magnifications[-1])

    # pad such that image size is divisible by a multiple of the patch size
    high_mag_img = pad_image_with_factor(high_mag_img, patch_size=patch_size, factor=2**(len(magnifications)-1))
    high_mag_size = high_mag_img.shape

    # extract patches of the image at all magnifications
    patches_all_mags = []
    indices_all_mags = []
    for i_mag, mag in enumerate(magnifications):
        if i_mag == len(magnifications)-1:
            # highest magnification image has already been extracted
            image_at_mag = high_mag_img
        else:
            # read image at given magnification and pad accordingly
            k = int(magnifications[-1] // mag)
            image_at_mag = get_image_at(image, mag)
            size = image_at_mag.shape           
            top_pad = floor((high_mag_size[0]/k - size[0])/2)
            bottom_pad = ceil((high_mag_size[0]/k - size[0])/2)
            left_pad = floor((high_mag_size[1]/k - size[1])/2)
            right_pad = ceil((high_mag_size[1]/k - size[1])/2)
            image_at_mag = np.pad(image_at_mag, ((top_pad, bottom_pad), (left_pad, right_pad), (0,0)),
                                  mode='constant', constant_values=255)

        if i_mag == 0:
            mask = get_tissue_mask(image_at_mag, mask_generator)
        else:
            # all the patches are artifically set to valid and removed later based on low mag mask.
            mask = np.ones(image_at_mag.shape[:-1])
    
        # extract all patches and indices 
        patches, indices = extractor.process(image_at_mag, mask)  # provide mask only at lowest magnification...

        # if no patch contains more tissue than the threshold, use all patches
        if len(indices) == 0:
            print('Mask too restrictive, extracting all patches...')
            patches, indices = extractor.process(image_at_mag, np.ones(mask.shape))

        patches_all_mags.append(patches)
        indices_all_mags.append(indices)
        del image_at_mag, mask
        del patches
    del high_mag_img

    # loop over valid patches at lowest magnifcation and recursively get all sub-patch patches from higher magnifications
    valid_patches = OrderedDict({f'{m}x': OrderedDict() for m in magnifications})
    for coords, patch in zip(indices_all_mags[0], patches_all_mags[0]):
        idx_h, idx_w = coords.split('_')
        idx_h = int(idx_h)
        idx_w = int(idx_w)
        prefix = coords
        valid_patches[f'{magnifications[0]}x'][prefix] = np.array(patch)
        if len(magnifications) > 1:
            valid_patches = get_valid_patches(valid_patches, patches_all_mags, indices_all_mags, 1, magnifications, idx_h, idx_w, prefix)
    
    return valid_patches


def get_valid_features(valid_features, all_features, i_mag, magnifications, idx_h, idx_w, prefix):
    """
    Recursively get all sub-patch features from higher magnifications.
    """

    mag_key = f'{magnifications[i_mag]}x'
    valid_features[mag_key][prefix + '_0_0'] = np.array(all_features[i_mag][(idx_h*2, idx_w*2)])
    valid_features[mag_key][prefix + '_1_0'] = np.array(all_features[i_mag][(idx_h*2+1, idx_w*2)])
    valid_features[mag_key][prefix + '_0_1'] = np.array(all_features[i_mag][(idx_h*2, idx_w*2+1)])
    valid_features[mag_key][prefix + '_1_1'] = np.array(all_features[i_mag][(idx_h*2+1, idx_w*2+1)])
    
    if i_mag != len(magnifications)-1:
        valid_features = get_valid_features(valid_features, all_features, i_mag+1, magnifications, idx_h*2, idx_w*2, prefix + '_0_0')
        valid_features = get_valid_features(valid_features, all_features, i_mag+1, magnifications, idx_h*2+1, idx_w*2, prefix + '_1_0')
        valid_features = get_valid_features(valid_features, all_features, i_mag+1, magnifications, idx_h*2, idx_w*2+1, prefix + '_0_1')
        valid_features = get_valid_features(valid_features, all_features, i_mag+1, magnifications, idx_h*2+1, idx_w*2+1, prefix + '_1_1')

    return valid_features


def get_valid_patches(valid_patches, all_patches, all_coords, i_mag, magnifications, idx_h, idx_w, prefix):
    """
    Recursively get all sub-patches from higher magnifications.
    """

    mag_key = f'{magnifications[i_mag]}x'

    idx = np.where(all_coords[i_mag] == (str(idx_h*2) + '_' + str(idx_w*2)))
    valid_patches[mag_key][prefix + '_0_0'] = np.squeeze(np.array(all_patches[i_mag][idx]))
    idx = np.where(all_coords[i_mag] == (str(idx_h*2+1) + '_' + str(idx_w*2))) 
    valid_patches[mag_key][prefix + '_1_0'] = np.squeeze(np.array(all_patches[i_mag][idx]))
    idx = np.where(all_coords[i_mag] == (str(idx_h*2) + '_' + str(idx_w*2+1)))
    valid_patches[mag_key][prefix + '_0_1'] = np.squeeze(np.array(all_patches[i_mag][idx]))
    idx = np.where(all_coords[i_mag] == (str(idx_h*2+1) + '_' + str(idx_w*2+1)))
    valid_patches[mag_key][prefix + '_1_1'] = np.squeeze(np.array(all_patches[i_mag][idx]))

    if i_mag != len(magnifications)-1:
        valid_patches = get_valid_patches(valid_patches, all_patches, all_coords, i_mag+1, magnifications, idx_h*2, idx_w*2, prefix + '_0_0')
        valid_patches = get_valid_patches(valid_patches, all_patches, all_coords, i_mag+1, magnifications, idx_h*2+1, idx_w*2, prefix + '_1_0')
        valid_patches = get_valid_patches(valid_patches, all_patches, all_coords, i_mag+1, magnifications, idx_h*2, idx_w*2+1, prefix + '_0_1')
        valid_patches = get_valid_patches(valid_patches, all_patches, all_coords, i_mag+1, magnifications, idx_h*2+1, idx_w*2+1, prefix + '_1_1')

    return valid_patches


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Configurations for Patch Feature Extraction using CONCH')
    # Output directory for extracted features
    parser.add_argument('--out_path', default='./features')
    # Input directory containing WSI files
    parser.add_argument('--in_path', default='./slides', help='path to whole-slide images')
    parser.add_argument('--mode', choices=['features', 'patches'], default='features',
                        help='extraction mode ("features" or "patches")')
    parser.add_argument('--dataset', choices=['BRIGHT', 'CAMELYON16', 'CRC'], default='BRIGHT',
                        help='dataset name ("BRIGHT", "CAMELYON16", or "CRC")')
    parser.add_argument('--patch_size', type=int, default=224, help='patch size (default: 224)')
    parser.add_argument('--hf_auth_token', type=str, default=None, 
                        help='Hugging Face authentication token for CONCH model')
    args = parser.parse_args()

    run(out_path=args.out_path,
        in_path=args.in_path,
        mode=args.mode,
        dataset=args.dataset,
        patch_size=args.patch_size,
        hf_auth_token=args.hf_auth_token)
    print('Done!')