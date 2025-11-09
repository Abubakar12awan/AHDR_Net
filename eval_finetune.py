# evaluate_finetuned.py
# A dedicated script to evaluate the fine-tuned AHDRNet model on a test/validation set.

import os
import argparse
import cv2
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import shutil

import torch
from torchvision.utils import save_image

# Import third-party metrics
import lpips
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Import the model architecture from the existing model.py file
from model import AHDR

# --- A. HELPER FUNCTIONS (Adapted from training script) ---
GAMMA = 2.2
PROXY_EXPOSURE_TIMES = [0.25, 1.0, 4.0] # Darkest, Middle, Brightest

def select_and_preprocess_for_eval(source_dir: Path):
    """
    Loads LDRs from a source directory, selects the 3 best by brightness,
    and preprocesses them into 6-channel tensors for the model.
    """
    ldr_files = sorted([p for p in source_dir.iterdir() if p.is_file()])
    if len(ldr_files) < 3:
        raise ValueError(f"Not enough LDR images in {source_dir}. Found {len(ldr_files)}, need at least 3.")

    images_with_brightness = []
    for f in ldr_files:
        gray_img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray_img is not None:
            images_with_brightness.append({'path': f, 'brightness': np.mean(gray_img)})
    
    images_with_brightness.sort(key=lambda x: x['brightness'])
    
    selected_paths = [
        images_with_brightness[0]['path'],
        images_with_brightness[len(images_with_brightness) // 2]['path'],
        images_with_brightness[-1]['path']
    ]
    
    model_inputs = []
    for i, path in enumerate(selected_paths):
        ldr_img_bgr = cv2.imread(str(path))
        if ldr_img_bgr is None: raise IOError(f"Could not read image {path}")
        ldr_img = cv2.cvtColor(ldr_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        
        exposure = PROXY_EXPOSURE_TIMES[i]
        hdr_from_ldr = np.power(ldr_img, GAMMA) / exposure
        six_ch_input = np.concatenate((ldr_img, hdr_from_ldr), axis=2)
        model_inputs.append(torch.from_numpy(six_ch_input.transpose(2, 0, 1)).float())
        
    return model_inputs, selected_paths

def tensor_to_numpy(tensor):
    """Converts a single image tensor to a numpy array for metrics."""
    return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

# --- B. MAIN EVALUATION SCRIPT ---

def main(args):
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")
    
    # Initialize LPIPS metric
    lpips_fn = lpips.LPIPS(net='alex').to(device)

    # --- Load Model ---
    # The AHDR model's arguments are not needed for inference if loading a state_dict,
    # but we pass them with defaults for correct initialization.
    model_args = argparse.Namespace(nDenselayer=6, growthRate=32, nFeat=64, nChannel=6)
    model = AHDR(model_args).to(device)

    print(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    # Handle both normal and DataParallel-saved models
    state_dict = checkpoint.get('state_dict', checkpoint)
    # Remove 'module.' prefix if it exists
    state_dict_cleaned = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict_cleaned)
    model.eval()
    print("Model loaded successfully.")

    # --- Discover and Process Evaluation Data ---
    input_root = Path(args.dataset_dir)
    scenes = sorted([p for p in input_root.iterdir() if p.is_dir()])
    
    all_metrics = []
    
    for scene_dir in tqdm(scenes, desc="Evaluating Scenes"):
        for instance_dir in sorted(scene_dir.iterdir()):
            source_dir = instance_dir / "source"
            output_dir = instance_dir / "output"
            if not (source_dir.exists() and output_dir.exists()):
                continue

            instance_name = f"{scene_dir.name}_{instance_dir.name}"
            result_dir = output_root / instance_name
            result_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                # 1. Load and preprocess inputs
                (i1, i2, i3), source_paths = select_and_preprocess_for_eval(source_dir)
                i1, i2, i3 = i1.unsqueeze(0).to(device), i2.unsqueeze(0).to(device), i3.unsqueeze(0).to(device)

                # 2. Load Ground Truth
                gt_path = next(output_dir.iterdir())
                gt_img_bgr = cv2.imread(str(gt_path))
                gt_img = cv2.cvtColor(gt_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                gt_tensor = torch.from_numpy(gt_img.transpose(2, 0, 1)).unsqueeze(0).to(device)
                
                # 3. Run Inference
                with torch.no_grad():
                    prediction = torch.clamp(model(i1, i2, i3), 0, 1)

                # 4. Save Outputs
                # Copy source images and ground truth for easy comparison
                result_source_dir = result_dir / "source_images"
                result_source_dir.mkdir(exist_ok=True)
                for src_p in source_paths: shutil.copy(src_p, result_source_dir)
                shutil.copy(gt_path, result_dir / "ground_truth.png")
                
                # Save prediction
                save_image(prediction, result_dir / "prediction.png")
                
                # 5. Calculate Metrics
                pred_np = tensor_to_numpy(prediction)
                gt_np = tensor_to_numpy(gt_tensor)
                
                psnr_val = psnr(gt_np, pred_np, data_range=1.0)
                ssim_val = ssim(gt_np, pred_np, channel_axis=2, data_range=1.0)
                lpips_val = lpips_fn(prediction, gt_tensor).item()
                
                # 6. Save Metrics to TXT and store for CSV
                with open(result_dir / "metrics.txt", 'w') as f:
                    f.write(f"Instance: {instance_name}\n")
                    f.write(f"PSNR: {psnr_val:.4f}\n")
                    f.write(f"SSIM: {ssim_val:.4f}\n")
                    f.write(f"LPIPS: {lpips_val:.4f}\n")
                
                all_metrics.append({
                    'instance': instance_name,
                    'psnr': psnr_val,
                    'ssim': ssim_val,
                    'lpips': lpips_val
                })

            except Exception as e:
                print(f"\nERROR processing {instance_dir}. Skipping. Reason: {e}")
    
    # --- Save Summary CSV ---
    if all_metrics:
        summary_df = pd.DataFrame(all_metrics)
        # Calculate and add averages
        averages = summary_df.mean(numeric_only=True).to_frame('average').T
        summary_df = pd.concat([summary_df, averages], ignore_index=True)
        summary_df.to_csv(output_root / "evaluation_summary.csv", index=False)
        
        print("\n--- Evaluation Summary ---")
        print(summary_df.to_string())
    
    print(f"\nEvaluation complete. All results saved in: {output_root}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a fine-tuned AHDRNet model.')
    
    parser.add_argument('--dataset_dir', type=str, required=True, help='Path to the validation or test set (e.g., /workspace/dataset_split/valid)')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save all evaluation results')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the fine-tuned model checkpoint (e.g., ./finetuning_run_01/checkpoints/best_model.pth)')
    
    args = parser.parse_args()
    main(args)