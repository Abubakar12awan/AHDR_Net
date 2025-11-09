# # finetune_and_track_ahdr.py
# # A comprehensive script for fine-tuning AHDRNet with detailed tracking,
# # visualization, and evaluation, tailored for custom datasets.

# import os
# import argparse
# import cv2
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from tqdm import tqdm

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import Dataset, DataLoader
# from torchvision.utils import save_image

# # Import third-party metrics
# import lpips
# from skimage.metrics import peak_signal_noise_ratio as psnr
# from skimage.metrics import structural_similarity as ssim

# # Import the model architecture
# from model import AHDR

# # --- A. CONFIGURATION & HEURISTICS ---
# GAMMA = 2.2
# # We will ASSIGN these proxy exposures to the 3 images we select based on brightness.
# PROXY_EXPOSURE_TIMES = [0.25, 1.0, 4.0] # Corresponds to Darkest, Middle, Brightest

# # --- B. CUSTOM PYTORCH DATASET (Handles your data structure) ---
# class HDRFlexibleDataset(Dataset):
#     def __init__(self, root_dir):
#         super(HDRFlexibleDataset, self).__init__()
#         self.root_dir = root_dir
#         self.image_groups = self._find_image_groups()
#         if not self.image_groups:
#             raise FileNotFoundError(f"No valid image groups found in {root_dir}. Check directory structure.")
#         print(f"Found {len(self.image_groups)} valid image groups in {root_dir}.")

#     def _find_image_groups(self):
#         groups = []
#         for scene_id in sorted(os.listdir(self.root_dir)):
#             scene_path = os.path.join(self.root_dir, scene_id)
#             if not os.path.isdir(scene_path): continue
#             for image_group_id in sorted(os.listdir(scene_path)):
#                 img_path = os.path.join(scene_path, image_group_id)
#                 source = os.path.join(img_path, 'source')
#                 output = os.path.join(img_path, 'output')
#                 if os.path.isdir(source) and os.path.isdir(output) and len(os.listdir(source)) >= 3:
#                     groups.append({'source_path': source, 'output_path': output, 'name': f"{scene_id}_{image_group_id}"})
#         return groups

#     def __len__(self):
#         return len(self.image_groups)

#     def _select_and_preprocess(self, source_path):
#         """Selects 3 LDRs by brightness and preprocesses them for the model."""
#         ldr_files = sorted([os.path.join(source_path, f) for f in os.listdir(source_path)])
#         images_with_brightness = []
#         for f in ldr_files:
#             gray_img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
#             if gray_img is not None:
#                 images_with_brightness.append({'path': f, 'brightness': np.mean(gray_img)})
        
#         images_with_brightness.sort(key=lambda x: x['brightness'])
        
#         selected_paths = [
#             images_with_brightness[0]['path'],
#             images_with_brightness[len(images_with_brightness) // 2]['path'],
#             images_with_brightness[-1]['path']
#         ]
        
#         model_inputs, display_inputs = [], []
#         for i, path in enumerate(selected_paths):
#             ldr_img_bgr = cv2.imread(path)
#             ldr_img = cv2.cvtColor(ldr_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
#             display_inputs.append(ldr_img)
            
#             exposure = PROXY_EXPOSURE_TIMES[i]
#             hdr_from_ldr = np.power(ldr_img, GAMMA) / exposure
#             six_ch_input = np.concatenate((ldr_img, hdr_from_ldr), axis=2)
#             model_inputs.append(six_ch_input)
#         return model_inputs, display_inputs

#     def __getitem__(self, index):
#         group = self.image_groups[index]
#         try:
#             model_inputs, display_inputs = self._select_and_preprocess(group['source_path'])
#             output_fname = os.listdir(group['output_path'])[0]
#             gt_img_bgr = cv2.imread(os.path.join(group['output_path'], output_fname))
#             gt_img = cv2.cvtColor(gt_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

#             tensors = [torch.from_numpy(img.transpose(2, 0, 1)).float() for img in model_inputs]
#             display_tensors = [torch.from_numpy(img.transpose(2, 0, 1)).float() for img in display_inputs]
#             target_tensor = torch.from_numpy(gt_img.transpose(2, 0, 1)).float()

#             return tensors[0], tensors[1], tensors[2], target_tensor, display_tensors, group['name']
#         except Exception as e:
#             print(f"Warning: Corrupt or invalid sample at {group['source_path']}, skipping. Error: {e}")
#             return self.__getitem__((index + 1) % len(self))

# # --- C. METRICS & VISUALIZATION ---

# def tensor_to_numpy(tensor):
#     """Convert a Torch tensor to a NumPy image for metric calculation."""
#     return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

# def plot_curves(log_file, output_dir):
#     """Reads the log file and plots metric curves."""
#     df = pd.read_csv(log_file)
#     if len(df) < 1: return # Don't plot if no data
#     plt.style.use('seaborn-v0_8-darkgrid')
    
#     fig, axes = plt.subplots(2, 2, figsize=(18, 12))
#     fig.suptitle('Training and Validation Metrics', fontsize=16)

#     axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train Loss', marker='o', linestyle='--')
#     axes[0, 0].plot(df['epoch'], df['val_loss'], label='Validation Loss', marker='o')
#     axes[0, 0].set_title('Loss vs. Epoch')
#     axes[0, 0].set_xlabel('Epoch')
#     axes[0, 0].set_ylabel('Loss (L1 on µ-law)')
#     axes[0, 0].legend()

#     axes[0, 1].plot(df['epoch'], df['avg_val_psnr'], label='Validation PSNR', marker='o', color='g')
#     axes[0, 1].set_title('Validation PSNR vs. Epoch')
#     axes[0, 1].set_xlabel('Epoch')
#     axes[0, 1].set_ylabel('PSNR (dB)')
#     axes[0, 1].legend()

#     axes[1, 0].plot(df['epoch'], df['avg_val_ssim'], label='Validation SSIM', marker='o', color='r')
#     axes[1, 0].set_title('Validation SSIM vs. Epoch')
#     axes[1, 0].set_xlabel('Epoch')
#     axes[1, 0].set_ylabel('SSIM')
#     axes[1, 0].legend()

#     axes[1, 1].plot(df['epoch'], df['avg_val_lpips'], label='Validation LPIPS', marker='o', color='purple')
#     axes[1, 1].set_title('Validation LPIPS vs. Epoch')
#     axes[1, 1].set_xlabel('Epoch')
#     axes[1, 1].set_ylabel('LPIPS (Lower is Better)')
#     axes[1, 1].legend()

#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     plt.savefig(os.path.join(output_dir, 'training_curves.png'))
#     plt.close()

# def save_validation_previews(epoch, model, dataloader, device, output_dir, num_previews, lpips_fn):
#     """Saves visual previews and metric scores for a subset of validation data."""
#     preview_dir = os.path.join(output_dir, 'validation_previews')
#     os.makedirs(preview_dir, exist_ok=True)
    
#     model.eval()
#     with torch.no_grad():
#         for i, (i1, i2, i3, target, display_inputs, name) in enumerate(dataloader):
#             if i >= num_previews: break
            
#             i1, i2, i3, target = i1.to(device), i2.to(device), i3.to(device), target.to(device)
#             prediction = torch.clamp(model(i1, i2, i3), 0, 1)

#             pred_np = tensor_to_numpy(prediction)
#             gt_np = tensor_to_numpy(target)
            
#             psnr_val = psnr(gt_np, pred_np, data_range=1.0)
#             ssim_val = ssim(gt_np, pred_np, channel_axis=2, data_range=1.0)
#             lpips_val = lpips_fn(prediction, target).item()

#             scene_name = name[0]
#             with open(os.path.join(preview_dir, f"epoch_{epoch+1:03d}_{scene_name}_scores.txt"), 'w') as f:
#                 f.write(f"Scene: {scene_name}\nEpoch: {epoch+1}\n")
#                 f.write(f"PSNR: {psnr_val:.4f}\nSSIM: {ssim_val:.4f}\nLPIPS: {lpips_val:.4f}\n")

#             # ######################## THE FIX IS HERE ###########################
#             # Ensure all tensors are on the CPU before concatenation for saving.
#             comparison_strip = torch.cat([
#                 display_inputs[0].squeeze(0).cpu(),
#                 display_inputs[1].squeeze(0).cpu(),
#                 display_inputs[2].squeeze(0).cpu(),
#                 prediction.squeeze(0).cpu(),
#                 target.squeeze(0).cpu()
#             ], dim=2)
#             # ####################################################################
#             save_image(comparison_strip, os.path.join(preview_dir, f"epoch_{epoch+1:03d}_{scene_name}.jpg"))

# # --- D. CORE TRAINING SCRIPT ---

# def save_checkpoint(epoch, model, optimizer, loss, is_best, checkpoint_dir):
#     """Saves model checkpoints."""
#     os.makedirs(checkpoint_dir, exist_ok=True)
#     state = {'epoch': epoch + 1, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'loss': loss}
#     latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
#     torch.save(state, latest_path)
#     if is_best:
#         best_path = os.path.join(checkpoint_dir, 'best_model.pth')
#         torch.save(state, best_path)
#         print(f"-> Validation loss improved. Saved new best model to {best_path}")

# def mu_law_transform(tensor, mu=5000.0):
#     """Applies µ-law transform, used in the loss function."""
#     return torch.log(1 + mu * tensor) / np.log(1 + mu)

# def main(args):
#     # Setup
#     os.makedirs(args.output_dir, exist_ok=True)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")
    
#     lpips_fn = lpips.LPIPS(net='alex').to(device)

#     # Data
#     train_dataset = HDRFlexibleDataset(root_dir=os.path.join(args.dataset_dir, 'train'))
#     valid_dataset = HDRFlexibleDataset(root_dir=os.path.join(args.dataset_dir, 'valid'))
#     train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
#     valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=4)

#     # Model, Optimizer, Loss
#     model = AHDR(args).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=args.lr)
#     criterion = nn.L1Loss()

#     # Logging
#     log_file = os.path.join(args.output_dir, 'training_log.csv')
    
#     # Load and Resume Logic
#     start_epoch, best_val_loss = 0, float('inf')
#     if args.resume_from and os.path.exists(args.resume_from):
#         print(f"Resuming from checkpoint: {args.resume_from}")
#         checkpoint = torch.load(args.resume_from, map_location=device)
#         model.load_state_dict(checkpoint['state_dict'])
#         optimizer.load_state_dict(checkpoint['optimizer'])
#         start_epoch = checkpoint['epoch']
#         best_val_loss = checkpoint.get('loss', float('inf'))
#     elif os.path.exists(args.pretrained_model):
#         print(f"Starting fine-tuning from pretrained model: {args.pretrained_model}")
#         model.load_state_dict(torch.load(args.pretrained_model, map_location=device))
#         # Create new log file when starting a new run
#         log_df = pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'avg_val_psnr', 'avg_val_ssim', 'avg_val_lpips'])
#         log_df.to_csv(log_file, index=False)
#     else:
#         print("WARNING: No pretrained model or checkpoint found. Starting training from scratch.")
#         # Create new log file
#         log_df = pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'avg_val_psnr', 'avg_val_ssim', 'avg_val_lpips'])
#         log_df.to_csv(log_file, index=False)

#     # --- MAIN TRAINING LOOP ---
#     for epoch in range(start_epoch, args.epochs):
#         model.train()
#         total_train_loss = 0
#         pbar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{args.epochs}")
#         for i1, i2, i3, target, _, _ in pbar:
#             i1, i2, i3, target = i1.to(device), i2.to(device), i3.to(device), target.to(device)
#             optimizer.zero_grad()
#             output = model(i1, i2, i3)
#             loss = criterion(mu_law_transform(output), mu_law_transform(target))
#             loss.backward()
#             optimizer.step()
#             total_train_loss += loss.item()
#             pbar.set_postfix({'loss': f'{loss.item():.4f}'})

#         model.eval()
#         total_val_loss, total_psnr, total_ssim, total_lpips = 0, 0, 0, 0
#         with torch.no_grad():
#             for i1, i2, i3, target, _, _ in tqdm(valid_loader, desc=f"Validate Epoch {epoch+1}"):
#                 pred = torch.clamp(model(i1.to(device), i2.to(device), i3.to(device)), 0, 1)
#                 target = target.to(device)
                
#                 total_val_loss += criterion(mu_law_transform(pred), mu_law_transform(target)).item()
#                 total_lpips += lpips_fn(pred, target).item()
                
#                 pred_np = tensor_to_numpy(pred)
#                 gt_np = tensor_to_numpy(target)
#                 total_psnr += psnr(gt_np, pred_np, data_range=1.0)
#                 total_ssim += ssim(gt_np, pred_np, channel_axis=2, data_range=1.0)

#         # Calculate and print averages
#         avg_train_loss = total_train_loss / len(train_loader)
#         avg_val_loss = total_val_loss / len(valid_loader)
#         avg_psnr = total_psnr / len(valid_loader)
#         avg_ssim = total_ssim / len(valid_loader)
#         avg_lpips = total_lpips / len(valid_loader)
#         print(f"EPOCH {epoch+1} SUMMARY: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val PSNR: {avg_psnr:.4f} | Val SSIM: {avg_ssim:.4f} | Val LPIPS: {avg_lpips:.4f}")

#         # Log, Plot, and Save
#         new_log = pd.DataFrame([{'epoch': epoch+1, 'train_loss': avg_train_loss, 'val_loss': avg_val_loss, 'avg_val_psnr': avg_psnr, 'avg_val_ssim': avg_ssim, 'avg_val_lpips': avg_lpips}])
#         new_log.to_csv(log_file, mode='a', header=False, index=False)
#         plot_curves(log_file, args.output_dir)
        
#         is_best = avg_val_loss < best_val_loss
#         if is_best: best_val_loss = avg_val_loss
#         save_checkpoint(epoch, model, optimizer, avg_val_loss, is_best, os.path.join(args.output_dir, 'checkpoints'))
        
#         save_validation_previews(epoch, model, valid_loader, device, args.output_dir, args.num_val_previews, lpips_fn)

#     print("--- Training finished successfully! ---")

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description='AHDRNet Advanced Fine-tuning with Tracking')
    
#     # --- REQUIRED ARGUMENTS ---
#     parser.add_argument('--dataset_dir', type=str, required=True, help='Path to the dataset root directory (e.g., /workspace/dataset_split)')
#     parser.add_argument('--output_dir', type=str, required=True, help='Directory to save all outputs (logs, plots, checkpoints)')
    
#     # --- OPTIONAL PATHS ---
#     parser.add_argument('--pretrained_model', type=str, default='./trained-model/ahdr_model.pt', help='Path to the official pretrained model for starting fine-tuning')
#     parser.add_argument('--resume_from', type=str, default=None, help='Path to a checkpoint file to resume training from (e.g., ./outputs/checkpoints/checkpoint_latest.pth)')
    
#     # --- TRAINING HYPERPARAMETERS ---
#     parser.add_argument('--epochs', type=int, default=100, help='Total number of epochs to train')
#     parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
#     parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate for fine-tuning')
    
#     # --- VISUALIZATION ---
#     parser.add_argument('--num_val_previews', type=int, default=5, help='Number of validation image previews to save after each epoch')
    
#     # --- MODEL PARAMETERS (Defaults from paper, do not change) ---
#     parser.add_argument('--nDenselayer', type=int, default=6)
#     parser.add_argument('--growthRate', type=int, default=32)
#     parser.add_argument('--nFeat', type=int, default=64)
#     parser.add_argument('--nChannel', type=int, default=6)
    
#     args = parser.parse_args()
#     main(args)




# finetune_with_augmentation.py (Version 3 - Robust Validation Previews)
# Final script with fixes for inconsistent sizes and validation preview generation.

import os
import argparse
import cv2
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image

# Import third-party metrics
import lpips
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Import the model architecture
from model import AHDR

# --- A. CONFIGURATION & HEURISTICS ---
GAMMA = 2.2
PROXY_EXPOSURE_TIMES = [0.25, 1.0, 4.0] # Darkest, Middle, Brightest
# You can change this to 256, 384, or 512
TRAIN_IMG_SIZE = 512 # Define a fixed image size for training

# --- B. CUSTOM PYTORCH DATASET ---
class HDRFlexibleDataset(Dataset):
    def __init__(self, root_dir, is_train=True, img_size=256):
        super(HDRFlexibleDataset, self).__init__()
        self.root_dir = root_dir
        self.is_train = is_train
        self.img_size = img_size
        self.image_groups = self._find_image_groups()
        if not self.image_groups:
            raise FileNotFoundError(f"No valid image groups in {root_dir}")
        print(f"Found {len(self.image_groups)} valid image groups in {root_dir}.")

    def _find_image_groups(self):
        groups = []
        for scene_id in sorted(os.listdir(self.root_dir)):
            scene_path = os.path.join(self.root_dir, scene_id)
            if not os.path.isdir(scene_path): continue
            for image_group_id in sorted(os.listdir(scene_path)):
                img_path = os.path.join(scene_path, image_group_id)
                source = os.path.join(img_path, 'source')
                output = os.path.join(img_path, 'output')
                if os.path.isdir(source) and os.path.isdir(output) and len(os.listdir(source)) >= 3:
                    groups.append({'source_path': source, 'output_path': output, 'name': f"{scene_id}_{image_group_id}"})
        return groups

    def __len__(self):
        return len(self.image_groups)

    def _select_and_preprocess(self, source_path):
        ldr_files = sorted([os.path.join(source_path, f) for f in os.listdir(source_path)])
        images_with_brightness = []
        for f in ldr_files:
            gray_img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if gray_img is not None:
                images_with_brightness.append({'path': f, 'brightness': np.mean(gray_img)})
        images_with_brightness.sort(key=lambda x: x['brightness'])
        selected_paths = [images_with_brightness[0]['path'], images_with_brightness[len(images_with_brightness) // 2]['path'], images_with_brightness[-1]['path']]
        
        model_inputs, display_inputs = [], []
        for i, path in enumerate(selected_paths):
            ldr_img_bgr = cv2.imread(path)
            if ldr_img_bgr is None: raise IOError(f"Could not read image {path}")
            ldr_img = cv2.cvtColor(ldr_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            display_inputs.append(ldr_img)
            exposure = PROXY_EXPOSURE_TIMES[i]
            hdr_from_ldr = np.power(ldr_img, GAMMA) / exposure
            six_ch_input = np.concatenate((ldr_img, hdr_from_ldr), axis=2)
            model_inputs.append(six_ch_input)
        return model_inputs, display_inputs

    def __getitem__(self, index):
        group = self.image_groups[index]
        try:
            model_inputs_np, display_inputs_np = self._select_and_preprocess(group['source_path'])
            output_fname = os.listdir(group['output_path'])[0]
            gt_img_bgr = cv2.imread(os.path.join(group['output_path'], output_fname))
            if gt_img_bgr is None: raise IOError(f"Could not read GT image in {group['output_path']}")
            gt_img_np = cv2.cvtColor(gt_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            all_to_resize = model_inputs_np + display_inputs_np + [gt_img_np]
            resized_images = []
            for img in all_to_resize:
                interp = cv2.INTER_AREA if img.shape[0] > self.img_size else cv2.INTER_LINEAR
                resized_images.append(cv2.resize(img, (self.img_size, self.img_size), interpolation=interp))
            
            model_inputs_np, display_inputs_np, gt_img_np = resized_images[:3], resized_images[3:6], resized_images[6]

            if self.is_train:
                all_to_aug = model_inputs_np + display_inputs_np + [gt_img_np]
                if random.random() < 0.5: all_to_aug = [cv2.flip(img, 1) for img in all_to_aug]
                if random.random() < 0.5: all_to_aug = [cv2.flip(img, 0) for img in all_to_aug]
                rot_k = random.randint(0, 3)
                if rot_k > 0: all_to_aug = [cv2.rotate(img, rot_k - 1) for img in all_to_aug]
                model_inputs_np, display_inputs_np, gt_img_np = all_to_aug[:3], all_to_aug[3:6], all_to_aug[6]

            tensors = [torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() for img in model_inputs_np]
            display_tensors = [torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() for img in display_inputs_np]
            target_tensor = torch.from_numpy(np.ascontiguousarray(gt_img_np.transpose(2, 0, 1))).float()

            return tensors[0], tensors[1], tensors[2], target_tensor, display_tensors, group['name']
        except Exception as e:
            print(f"Warning: Corrupt or invalid sample at {group['source_path']}, skipping. Error: {e}")
            return self.__getitem__((index + 1) % len(self))

# --- C. METRICS & VISUALIZATION ---
def tensor_to_numpy(tensor):
    return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

def plot_curves(log_file, output_dir):
    df = pd.read_csv(log_file)
    if len(df) < 1: return
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(2, 2, figsize=(18, 12)); fig.suptitle('Training and Validation Metrics', fontsize=16)
    axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train Loss', marker='o', linestyle='--'); axes[0, 0].plot(df['epoch'], df['val_loss'], label='Validation Loss', marker='o')
    axes[0, 0].set_title('Loss vs. Epoch'); axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss (L1 on µ-law)'); axes[0, 0].legend()
    axes[0, 1].plot(df['epoch'], df['avg_val_psnr'], label='Validation PSNR', marker='o', color='g')
    axes[0, 1].set_title('Validation PSNR vs. Epoch'); axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('PSNR (dB)'); axes[0, 1].legend()
    axes[1, 0].plot(df['epoch'], df['avg_val_ssim'], label='Validation SSIM', marker='o', color='r')
    axes[1, 0].set_title('Validation SSIM vs. Epoch'); axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('SSIM'); axes[1, 0].legend()
    axes[1, 1].plot(df['epoch'], df['avg_val_lpips'], label='Validation LPIPS', marker='o', color='purple')
    axes[1, 1].set_title('Validation LPIPS vs. Epoch'); axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('LPIPS (Lower is Better)'); axes[1, 1].legend()
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.savefig(os.path.join(output_dir, 'training_curves.png')); plt.close()

# --- D. CORE TRAINING SCRIPT ---
def save_checkpoint(epoch, model, optimizer, loss, is_best, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    state = {'epoch': epoch + 1, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'loss': loss}
    latest_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(state, latest_path)
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(state, best_path)
        print(f"-> Validation loss improved. Saved new best model to {best_path}")

def mu_law_transform(tensor, mu=5000.0):
    return torch.log(1 + mu * tensor) / np.log(1 + mu)

def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    lpips_fn = lpips.LPIPS(net='alex').to(device)
    
    train_dataset = HDRFlexibleDataset(root_dir=os.path.join(args.dataset_dir, 'train'), is_train=True, img_size=args.img_size)
    valid_dataset = HDRFlexibleDataset(root_dir=os.path.join(args.dataset_dir, 'valid'), is_train=False, img_size=args.img_size)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=4)
    
    model = AHDR(args).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    
    log_file = os.path.join(args.output_dir, 'training_log.csv')
    start_epoch, best_val_loss = 0, float('inf')
    
    if args.resume_from and os.path.exists(args.resume_from):
        print(f"Resuming from checkpoint: {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=device); model.load_state_dict(checkpoint['state_dict']); optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']; best_val_loss = checkpoint.get('loss', float('inf'))
    elif os.path.exists(args.pretrained_model):
        print(f"Starting fine-tuning from pretrained model: {args.pretrained_model}")
        model.load_state_dict(torch.load(args.pretrained_model, map_location=device))
        pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'avg_val_psnr', 'avg_val_ssim', 'avg_val_lpips']).to_csv(log_file, index=False)
    else:
        print("WARNING: Starting training from scratch.")
        pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'avg_val_psnr', 'avg_val_ssim', 'avg_val_lpips']).to_csv(log_file, index=False)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_train_loss = 0
        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{args.epochs}")
        for i1, i2, i3, target, _, _ in pbar:
            i1, i2, i3, target = i1.to(device), i2.to(device), i3.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(i1, i2, i3)
            loss = criterion(mu_law_transform(output), mu_law_transform(target))
            loss.backward(); optimizer.step()
            total_train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # --- Simplified Validation and Preview Loop ---
        model.eval()
        total_val_loss, total_psnr, total_ssim, total_lpips = 0, 0, 0, 0
        with torch.no_grad():
            for i, (i1, i2, i3, target, display_inputs, name) in enumerate(tqdm(valid_loader, desc=f"Validate Epoch {epoch+1}")):
                i1, i2, i3, target = i1.to(device), i2.to(device), i3.to(device), target.to(device)
                pred = torch.clamp(model(i1, i2, i3), 0, 1)
                
                total_val_loss += criterion(mu_law_transform(pred), mu_law_transform(target)).item()
                total_lpips += lpips_fn(pred, target).item()
                
                pred_np, gt_np = tensor_to_numpy(pred), tensor_to_numpy(target)
                total_psnr += psnr(gt_np, pred_np, data_range=1.0)
                total_ssim += ssim(gt_np, pred_np, channel_axis=2, data_range=1.0)

                # Save previews for the first few images
                if i < args.num_val_previews:
                    preview_dir = os.path.join(args.output_dir, 'validation_previews'); os.makedirs(preview_dir, exist_ok=True)
                    scene_name = name[0]
                    with open(os.path.join(preview_dir, f"epoch_{epoch+1:03d}_{scene_name}_scores.txt"), 'w') as f:
                        f.write(f"Scene: {scene_name}\nEpoch: {epoch+1}\nPSNR: {psnr(gt_np, pred_np, data_range=1.0):.4f}\nSSIM: {ssim(gt_np, pred_np, channel_axis=2, data_range=1.0):.4f}\nLPIPS: {lpips_fn(pred, target).item():.4f}\n")
                    
                    comparison_strip = torch.cat([display_inputs[0].squeeze(0).cpu(), display_inputs[1].squeeze(0).cpu(), display_inputs[2].squeeze(0).cpu(), pred.squeeze(0).cpu(), target.squeeze(0).cpu()], dim=2)
                    save_image(comparison_strip, os.path.join(preview_dir, f"epoch_{epoch+1:03d}_{scene_name}.jpg"))
        
        # Calculate and print averages
        avg_train_loss = total_train_loss / len(train_loader); avg_val_loss = total_val_loss / len(valid_loader)
        avg_psnr = total_psnr / len(valid_loader); avg_ssim = total_ssim / len(valid_loader); avg_lpips = total_lpips / len(valid_loader)
        print(f"EPOCH {epoch+1} SUMMARY: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val PSNR: {avg_psnr:.4f} | Val SSIM: {avg_ssim:.4f} | Val LPIPS: {avg_lpips:.4f}")
        
        # Log, Plot, and Save Checkpoint
        new_log = pd.DataFrame([{'epoch': epoch+1, 'train_loss': avg_train_loss, 'val_loss': avg_val_loss, 'avg_val_psnr': avg_psnr, 'avg_val_ssim': avg_ssim, 'avg_val_lpips': avg_lpips}])
        new_log.to_csv(log_file, mode='a', header=False, index=False)
        plot_curves(log_file, args.output_dir)
        is_best = avg_val_loss < best_val_loss
        if is_best: best_val_loss = avg_val_loss
        save_checkpoint(epoch, model, optimizer, avg_val_loss, is_best, os.path.join(args.output_dir, 'checkpoints'))
        
    print("--- Training finished successfully! ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AHDRNet Advanced Fine-tuning with Augmentation and Tracking')
    parser.add_argument('--dataset_dir', type=str, required=True, help='Path to dataset root')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save all outputs')
    parser.add_argument('--pretrained_model', type=str, default='./trained-model/ahdr_model.pt')
    parser.add_argument('--resume_from', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--num_val_previews', type=int, default=5)
    parser.add_argument('--img_size', type=int, default=512, help='The fixed square size to resize all images to')
    parser.add_argument('--nDenselayer', type=int, default=6); parser.add_argument('--growthRate', type=int, default=32)
    parser.add_argument('--nFeat', type=int, default=64); parser.add_argument('--nChannel', type=int, default=6)
    args = parser.parse_args()
    main(args)

