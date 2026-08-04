"""
Preprocess all datasets to unified format:
  - Resample to 1mm isotropic (if needed)
  - Crop/pad to uniform size
  - Z-score intensity normalization
  - Multi-channel stacking
  - Save as float16 .nii.gz

Handles: BraTS 2023, FeTS 2022, MSD Task03 Liver, MSD Task07 Pancreas

Usage:
    python data/preprocess.py --dataset brats2023
    python data/preprocess.py --dataset fets2022
    python data/preprocess.py --dataset msd_liver
    python data/preprocess.py --dataset msd_pancreas
    python data/preprocess.py --all
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from tqdm import tqdm
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────
TARGET_SPACING = (1.0, 1.0, 1.0)   # mm
TARGET_SHAPE = (240, 240, 155)     # voxels (NIfTI convention: X, Y, Z)
DATA_ROOT = Path(r"D:\liuf\data")
OUTPUT_ROOT = Path(r"D:\liuf\data\processed")
DTYPE = np.float32  # NIfTI doesn't support float16

os.makedirs(OUTPUT_ROOT, exist_ok=True)


def load_nifti_volume(img_path):
    """Load NIfTI volume, return (array in XYZ, affine)."""
    img = nib.load(str(img_path))
    data = img.get_fdata().astype(np.float32)
    return data, img.affine, img.header.get_zooms()


def resample_to_target(volume, orig_spacing, target_spacing=TARGET_SPACING, is_label=False):
    """Resample volume to target spacing using SimpleITK.
    Input/Output in (X, Y, Z) NIfTI convention.
    """
    if np.allclose(orig_spacing, target_spacing, atol=0.1):
        return volume
    
    # NIfTI (X,Y,Z) → SimpleITK (Z,Y,X)
    vol_sitk = np.transpose(volume, (2, 1, 0)).copy()
    sitk_img = sitk.GetImageFromArray(vol_sitk)
    sitk_img.SetSpacing([float(s) for s in orig_spacing[::-1]])  # (Z,Y,X)
    
    orig_size = sitk_img.GetSize()
    tgt_sp = target_spacing[::-1]  # (Z,Y,X)
    
    new_size = [int(round(osz * osp / tsp))
                for osz, osp, tsp in zip(orig_size, orig_spacing[::-1], tgt_sp)]
    
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(tgt_sp)
    resampler.SetOutputOrigin(sitk_img.GetOrigin())
    resampler.SetOutputDirection(sitk_img.GetDirection())
    resampler.SetInterpolator(
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    )
    
    result = sitk.GetArrayFromImage(resampler.Execute(sitk_img))
    # SimpleITK (Z,Y,X) → NIfTI (X,Y,Z)
    result = np.transpose(result, (2, 1, 0))
    return result.astype(np.int16 if is_label else np.float32)


def crop_or_pad(volume, target_shape=TARGET_SHAPE):
    """Center crop or pad to target shape (XYZ NIfTI convention)."""
    current = np.array(volume.shape)
    target = np.array(target_shape)
    
    result = np.zeros(target_shape, dtype=volume.dtype)
    
    # Compute source crop and destination paste regions
    crop_start = np.maximum(0, (current - target) // 2)
    crop_end = crop_start + np.minimum(current, target)
    paste_start = np.maximum(0, (target - current) // 2)
    
    # All in XYZ
    slices_src = tuple(slice(int(s), int(e)) for s, e in zip(crop_start, crop_end))
    slices_dst = tuple(slice(int(p), int(p + (e - c)))
                       for p, (c, e) in zip(paste_start, zip(crop_start, crop_end)))
    
    result[slices_dst] = volume[slices_src]
    return result


def normalize_intensity(image):
    """Z-score normalize per image (non-zero voxels only)."""
    mask = image > 0
    if mask.sum() == 0:
        return image
    mean = image[mask].mean()
    std = image[mask].std()
    if std == 0:
        return image
    image[mask] = (image[mask] - mean) / std
    return image


# ═══════════════════════════════════════════════════════
#  BraTS 2023
# ═══════════════════════════════════════════════════════

def preprocess_brats2023():
    """BraTS 2023: 4 modalities → stacked 4-channel image, 3-class label.
    
    Directory structure:
      training/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/
        BraTS-GLI-XXXXX-XXX/
          BraTS-GLI-XXXXX-XXX-t1n.nii.gz  (T1 native)
          BraTS-GLI-XXXXX-XXX-t1c.nii.gz  (T1 contrast-enhanced)
          BraTS-GLI-XXXXX-XXX-t2f.nii.gz  (T2 FLAIR)
          BraTS-GLI-XXXXX-XXX-t2w.nii.gz  (T2 weighted)
          BraTS-GLI-XXXXX-XXX-seg.nii.gz  (segmentation)
    """
    src = DATA_ROOT / "brats2023" / "training" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    dst = OUTPUT_ROOT / "brats2023"
    os.makedirs(dst / "images", exist_ok=True)
    os.makedirs(dst / "labels", exist_ok=True)
    
    case_dirs = sorted([d for d in src.iterdir() if d.is_dir()])
    print(f"[BraTS 2023] Found {len(case_dirs)} case directories")
    
    for case_dir in tqdm(case_dirs, desc="BraTS 2023"):
        case_id = case_dir.name
        
        # Load and resample all 4 modalities
        channels = []
        for suffix in ["t1n", "t1c", "t2f", "t2w"]:
            files = list(case_dir.glob(f"*-{suffix}.nii.gz"))
            if files:
                vol, _, spacing = load_nifti_volume(files[0])
                vol = resample_to_target(vol, spacing, is_label=False)
                vol = crop_or_pad(vol)
                vol = normalize_intensity(vol)
                channels.append(vol)
            else:
                print(f"  WARN: {case_dir.name} missing {suffix}")
                channels.append(np.zeros(TARGET_SHAPE, dtype=np.float32))
        
        # Stack: (C, X, Y, Z) → (4, 240, 240, 155)
        image = np.stack(channels, axis=0).astype(DTYPE)
        nib.save(
            nib.Nifti1Image(image, np.eye(4)),
            str(dst / "images" / f"{case_dir.name}.nii.gz")
        )
        
        # Label: -seg.nii.gz
        seg_files = list(case_dir.glob("*-seg.nii.gz"))
        if seg_files:
            label, _, spacing = load_nifti_volume(seg_files[0])
            label = resample_to_target(label, spacing, is_label=True)
            label = crop_or_pad(label)
            nib.save(
                nib.Nifti1Image(label.astype(np.int16), np.eye(4)),
                str(dst / "labels" / f"{case_dir.name}.nii.gz")
            )
    
    print(f"[BraTS 2023] Done: {len(case_dirs)} cases")


# ═══════════════════════════════════════════════════════
#  FeTS 2022
# ═══════════════════════════════════════════════════════

def preprocess_fets2022():
    """FeTS 2022: Same format as BraTS, plus site mapping."""
    src = DATA_ROOT / "fets2022" / "MICCAI_FeTS2022_TrainingData"
    dst = OUTPUT_ROOT / "fets2022"
    os.makedirs(dst / "images", exist_ok=True)
    os.makedirs(dst / "labels", exist_ok=True)
    
    # Load site mapping from partitioning CSV
    partition_file = src / "partitioning_1.csv"
    site_map = {}
    if partition_file.exists():
        with open(partition_file) as f:
            next(f)
            for line in f:
                parts = line.strip().split(",")
                subject_id = parts[0]
                partition = int(parts[1])
                site_map[subject_id] = partition
    
    case_dirs = sorted([d for d in src.iterdir() if d.is_dir() and d.name.startswith("FeTS")])
    print(f"[FeTS 2022] Found {len(case_dirs)} cases, {len(set(site_map.values()))} sites")
    
    for case_dir in tqdm(case_dirs, desc="FeTS 2022"):
        case_id = case_dir.name
        
        channels = []
        for suffix in ["flair", "t1", "t1ce", "t2"]:
            files = list(case_dir.glob(f"*{suffix}*.nii.gz"))
            if files:
                vol, _, spacing = load_nifti_volume(files[0])
                vol = resample_to_target(vol, spacing, is_label=False)
                vol = crop_or_pad(vol)
                vol = normalize_intensity(vol)
                channels.append(vol)
            else:
                print(f"  WARN: {case_id} missing {suffix}")
                channels.append(np.zeros(TARGET_SHAPE, dtype=np.float32))
        
        image = np.stack(channels, axis=0).astype(DTYPE)
        nib.save(
            nib.Nifti1Image(image, np.eye(4)),
            str(dst / "images" / f"{case_id}.nii.gz")
        )
        
        seg_files = list(case_dir.glob("*seg*.nii.gz"))
        if seg_files:
            label, _, spacing = load_nifti_volume(seg_files[0])
            label = resample_to_target(label, spacing, is_label=True)
            label = crop_or_pad(label)
            nib.save(
                nib.Nifti1Image(label.astype(np.int16), np.eye(4)),
                str(dst / "labels" / f"{case_id}.nii.gz")
            )
    
    # Save site map
    with open(dst / "site_map.json", "w") as f:
        json.dump(site_map, f)
    print(f"[FeTS 2022] Done: {len(case_dirs)} cases, site_map saved")


# ═══════════════════════════════════════════════════════
#  MSD Task (CT)
# ═══════════════════════════════════════════════════════

def preprocess_msd(task_name, output_name):
    """MSD CT data: single channel, different label format."""
    src = DATA_ROOT / "msd" / task_name / task_name
    dst = OUTPUT_ROOT / output_name
    os.makedirs(dst / "images", exist_ok=True)
    os.makedirs(dst / "labels", exist_ok=True)
    
    img_dir = src / "imagesTr"
    lbl_dir = src / "labelsTr"
    
    if not img_dir.exists():
        print(f"[{output_name}] imagesTr not found at {img_dir}")
        return
    
    # Get case IDs
    case_ids = sorted(set(
        f.name.split(".")[0].split("_")[0] + "_" + f.name.split(".")[0].split("_")[1]
        for f in img_dir.glob("*.nii.gz")
        if not f.name.startswith("._")  # skip macOS resource fork
        if f.name.endswith(".nii.gz")
    ))
    # Actually simpler: list unique filenames
    img_files = sorted([f for f in img_dir.glob("*.nii.gz") if not f.name.startswith("._")])
    print(f"[{output_name}] Found {len(img_files)} images")
    
    for img_file in tqdm(img_files, desc=output_name):
        case_name = img_file.name.replace(".nii.gz", "")
        
        # Image: single channel CT
        vol, _, spacing = load_nifti_volume(img_file)
        vol = resample_to_target(vol, spacing, is_label=False)
        vol = crop_or_pad(vol)
        vol = normalize_intensity(vol)
        image = np.expand_dims(vol, axis=0).astype(DTYPE)  # (1, X, Y, Z)
        nib.save(
            nib.Nifti1Image(image, np.eye(4)),
            str(dst / "images" / f"{case_name}.nii.gz")
        )
        
        # Label
        lbl_file = lbl_dir / f"{case_name}.nii.gz"
        if lbl_file.exists():
            label, _, spacing = load_nifti_volume(lbl_file)
            label = resample_to_target(label, spacing, is_label=True)
            label = crop_or_pad(label)
            nib.save(
                nib.Nifti1Image(label.astype(np.int16), np.eye(4)),
                str(dst / "labels" / f"{case_name}.nii.gz")
            )
    
    print(f"[{output_name}] Done: {len(img_files)} cases")


# ═══════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="brats2023",
                        choices=["brats2023", "fets2022", "msd_liver", "msd_pancreas"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    
    if args.all or args.dataset == "brats2023":
        preprocess_brats2023()
    if args.all or args.dataset == "fets2022":
        preprocess_fets2022()
    if args.all or args.dataset == "msd_liver":
        preprocess_msd("Task03_Liver", "msd_liver")
    if args.all or args.dataset == "msd_pancreas":
        preprocess_msd("Task07_Pancreas", "msd_pancreas")
    
    print("\n[DONE] Preprocessing complete.")
