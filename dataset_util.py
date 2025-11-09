# dataset_utils.py
import numpy as np
import imageio
from pathlib import Path
import cv2

def imread_any(path):
    """Helper function to read any image type and return a float32 numpy array."""
    ext = Path(path).suffix.lower()
    try:
        if ext in (".hdr", ".exr"):
            im = imageio.v2.imread(path)
            im = np.asarray(im, dtype=np.float32)
        else:
            # Use OpenCV for standard image formats
            im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if im is None: raise IOError(f"cv2 failed to read {path}")
            if im.dtype == np.uint8: im = im.astype(np.float32) / 255.0
            elif im.dtype == np.uint16: im = im.astype(np.float32) / 65535.0
            if im.ndim == 3 and im.shape[2] == 3: im = im[..., ::-1] # BGR to RGB
        
        # Ensure 3 channels for grayscale images
        if im.ndim == 2: im = np.stack([im, im, im], axis=-1)
        # Drop alpha channel if present
        if im.shape[2] == 4: im = im[..., :3]
        return im
    except Exception as e:
        print(f"ERROR reading {path}: {e}")
        return None

def ldr_to_hdr_est(img, expo, gamma=2.2):
    """Converts an LDR image to a pseudo-HDR linear representation."""
    return np.clip(img, 0.0, 1.0)**gamma / (expo + 1e-8)

def load_instance(inst_path: Path):
    """
    Loads all source LDRs and the GT image from a given instance path.
    This function is tailored to the `.../scene/instance/{source, output}` structure.
    
    Returns:
        inputs_np (np.array): Stacked input images of shape (K, 6, H, W).
        gt_np (np.array): Ground truth image of shape (3, H, W).
        source_dir (Path): Path to the source images folder.
        gt_path (Path): Path to the ground truth image file.
    """
    source_dir = inst_path / "source"
    output_dir = inst_path / "output"

    if not source_dir.exists() or not output_dir.exists():
        raise FileNotFoundError(f"Instance {inst_path} must contain 'source' and 'output' folders.")

    ldr_paths = sorted([p for p in source_dir.iterdir() if p.is_file()])
    gt_paths = sorted([p for p in output_dir.iterdir() if p.is_file()])

    if not ldr_paths or not gt_paths:
        raise FileNotFoundError(f"Source or output images missing in {inst_path}.")

    ldrs = [imread_any(p) for p in ldr_paths]
    gt = imread_any(gt_paths[0])

    # Calculate pseudo-exposures from mean luminance
    means = np.array([(0.2126*im[...,0] + 0.7152*im[...,1] + 0.0722*im[...,2]).mean() for im in ldrs])
    expos = means / (means.min() + 1e-8)

    # Create the 6-channel input for each LDR
    inputs_list = []
    for ldr, expo in zip(ldrs, expos):
        pre_hdr = ldr_to_hdr_est(ldr, expo)
        # Concatenate along the channel axis (H, W, 3) + (H, W, 3) -> (H, W, 6)
        combined = np.concatenate([pre_hdr, ldr], axis=2)
        # Transpose to PyTorch's expected (C, H, W) format
        inputs_list.append(combined.transpose(2, 0, 1))

    # Stack all K inputs into a single numpy array
    inputs_np = np.stack(inputs_list, axis=0).astype(np.float32)
    gt_np = gt.transpose(2, 0, 1).astype(np.float32)

    return inputs_np, gt_np, source_dir, gt_paths[0]