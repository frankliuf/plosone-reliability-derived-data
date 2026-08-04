"""
PyTorch Dataset for preprocessed BraTS/FeTS/MSD data.

Provides:
  - BraTSDataset: 4-channel MRI, 3-class labels (merged from BraTS sub-regions)
  - FeTSDataset: same format + site_id per case
  - MSDDataset: 1-channel CT (tiled to 3-channel), binary/multi-class labels

Label merging (BraTS convention):
  Original: 0=BG, 1=NCR+NET(necrotic core), 2=ED(peritumoral edema), 4=ET(enhancing tumor)
  Merged:   0=BG, 1=WT(whole tumor: 1+2+4), 2=TC(tumor core: 1+4), 3=ET(enhancing: 4)
"""
import json, os, random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
from pathlib import Path


def load_nifti_array(path, dtype):
    """Load NIfTI data directly to the target dtype without a float64 copy."""
    return np.asarray(nib.load(str(path)).dataobj, dtype=dtype)

# ── BraTS label mapping ───────────────────────────────
# ET = label 4, NCR/NET = label 1, ED = label 2
# WT = 1+2+4, TC = 1+4, ET = 4
def brats_label_merge(label):
    """Merge original BraTS labels to WT/TC/ET. (used in preprocessing only)"""
    wt = (label > 0).astype(np.int16)
    tc = ((label == 1) | (label == 4)).astype(np.int16)
    et = (label == 4).astype(np.int16)
    return np.stack([wt, tc, et], axis=0)


def brats_label_to_class(label_3ch):
    """Convert 3-channel (WT, TC, ET) to single-channel class indices [0-3].
    Hierarchy: ET(3) > TC(2) > WT(1) > BG(0).
    """
    wt, tc, et = label_3ch[0] > 0, label_3ch[1] > 0, label_3ch[2] > 0
    out = np.zeros(label_3ch.shape[1:], dtype=np.int64)
    out[wt] = 1
    out[tc] = 2
    out[et] = 3
    return out


def fets_label_to_class(label):
    """Convert FeTS raw label (0=BG, 1=ET, 2=NCR, 4=ED) to BraTS class indices.

    FeTS 2022 uses DIFFERENT label encoding than BraTS 2023:
      FeTS:  0=BG, 1=ET, 2=NCR, 4=ED
      BraTS: 0=BG, 1=NCR/NE, 2=ED, 4=ET

    We merge into: 0=BG, 1=WT(any tumor), 2=TC(ET+NCR), 3=ET.
    """
    out = np.zeros_like(label, dtype=np.int64)
    # WT = any tumor region
    out[label > 0] = 1
    # TC = ET(1) + NCR(2)
    out[(label == 1) | (label == 2)] = 2
    # ET = enhancing tumor (FeTS label 1)
    out[label == 1] = 3
    return out


class BraTSDataset(Dataset):
    """BraTS 2023 preprocessed dataset."""
    def __init__(self, data_root, split="train", split_ratio=0.8, seed=42):
        self.root = Path(data_root) / "brats2023"
        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        
        all_cases = sorted([f.name for f in self.img_dir.glob("*.nii.gz")])
        random.seed(seed)
        random.shuffle(all_cases)
        n_train = int(len(all_cases) * split_ratio)
        
        self.cases = all_cases[:n_train] if split == "train" else all_cases[n_train:]
    
    def __len__(self):
        return len(self.cases)
    
    def __getitem__(self, idx):
        case_id = self.cases[idx]
        
        image = load_nifti_array(self.img_dir / case_id, np.float32)
        image = torch.from_numpy(image)  # (4, D, H, W)
        
        label = load_nifti_array(self.lbl_dir / case_id, np.int16)
        # Handle both formats: 3D class indices or 4D multi-channel
        if label.ndim == 3:
            label = label.astype(np.int64)  # (D, H, W) class indices
        else:
            label = brats_label_to_class(label.astype(np.int16))  # (3,D,H,W) → (D,H,W)
        label = torch.from_numpy(label).long().unsqueeze(0)  # (1, D, H, W)
        
        return {"image": image, "label": label, "case_id": case_id}


class FeTSDataset(Dataset):
    """FeTS 2022 preprocessed dataset with site information."""
    def __init__(self, data_root, sites=None):
        self.root = Path(data_root) / "fets2022"
        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        
        # Load site map
        with open(self.root / "site_map.json", encoding='utf-8') as f:
            self.site_map = json.load(f)
        
        all_cases = sorted([f.name for f in self.img_dir.glob("*.nii.gz")])
        
        # Filter by sites if specified
        if sites is not None:
            self.cases = [c for c in all_cases if self.site_map.get(c.replace('.nii.gz','')) in sites]
        else:
            self.cases = all_cases
        
        self.sites = list(set(self.site_map.get(c.replace('.nii.gz',''), -1) for c in self.cases))
    
    def __len__(self):
        return len(self.cases)
    
    def __getitem__(self, idx):
        case_id = self.cases[idx]
        # site_map keys use stem (no .nii.gz); strip extension for lookup
        case_stem = case_id.replace('.nii.gz', '')
        site_id = self.site_map.get(case_stem, -1)
        
        image = load_nifti_array(self.img_dir / case_id, np.float32)
        image = torch.from_numpy(image)
        
        label = load_nifti_array(self.lbl_dir / case_id, np.int16)
        # FeTS uses DIFFERENT label encoding: 0=BG,1=ET,2=NCR,4=ED
        # Must remap to BraTS convention: 0=BG,1=WT,2=TC,3=ET
        if label.ndim == 3:
            label = fets_label_to_class(label.astype(np.int64))
        else:
            label = brats_label_to_class(label.astype(np.int16))
        label = torch.from_numpy(label).long().unsqueeze(0)
        
        return {
            "image": image, "label": label,
            "case_id": case_id, "site_id": site_id
        }


class MSDDataset(Dataset):
    """MSD CT dataset (Task03 Liver or Task07 Pancreas)."""
    def __init__(self, data_root, task="msd_liver"):
        self.root = Path(data_root) / task
        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        
        self.cases = sorted([f.name for f in self.img_dir.glob("*.nii.gz")])
    
    def __len__(self):
        return len(self.cases)
    
    def __getitem__(self, idx):
        case_id = self.cases[idx]
        
        image = load_nifti_array(self.img_dir / case_id, np.float32)
        # Single channel CT -> tile to 3-channel (for UNet compatibility)
        # or keep single and handle in model
        image = torch.from_numpy(image)  # (1, D, H, W)
        
        label_path = self.lbl_dir / case_id
        if label_path.exists():
            label = load_nifti_array(label_path, np.int16)
            label = torch.from_numpy(label).long()
        else:
            label = torch.zeros(image.shape[1:], dtype=torch.long)
        
        return {"image": image, "label": label, "case_id": case_id}


# ── Domain split utilities ─────────────────────────────
def validate_fets_labels(data_root, max_cases: int = 5):
    """
    🚨 FeTS 标签编码验证函数

    检查前 N 个 case 的标签 unique values，确保是 [0,1,2,4] (FeTS raw)
    而非 [0,1,2,3] (BraTS merged)。

    如果发现意外标签编码，抛出 RuntimeError 并打印诊断信息。
    每次首次使用 FeTS 数据时必须调用。
    """
    import nibabel as nib
    root = Path(data_root) / "fets2022" / "labels"
    cases = sorted(root.glob("*.nii.gz"))[:max_cases]

    all_unique = set()
    for case in cases:
        lbl = nib.load(str(case)).get_fdata()
        unique = set(np.unique(lbl).astype(int).tolist())
        all_unique |= unique

    expected_fets = {0, 1, 2, 4}  # FeTS raw encoding
    if not all_unique.issubset(expected_fets):
        raise RuntimeError(
            f"[ERR]  FeTS label encoding mismatch!\n"
            f"   Found unique values: {all_unique}\n"
            f"   Expected subset of: {expected_fets}\n"
            f"   If values are {{0,1,2,3}}, labels were already merged (BraTS encoding).\n"
            f"   Check preprocessing pipeline — fets_label_to_class() may have been\n"
            f"   applied twice, or preprocessing used wrong encoding.\n"
            f"   此坑已导致一次完整的 DG 评估结果作废。"
        )

    print(f"  [OK] FeTS labels validated: {all_unique} subset of {expected_fets}")
    return all_unique


def get_fets_loso_splits(data_root):
    """Generate Leave-One-Site-Out splits for FeTS 2022.
    Returns list of (train_sites, test_site) tuples.
    """
    with open(Path(data_root) / "fets2022" / "site_map.json", encoding='utf-8') as f:
        site_map = json.load(f)
    
    all_sites = sorted(set(site_map.values()))
    splits = []
    for test_site in all_sites:
        train_sites = [s for s in all_sites if s != test_site]
        splits.append((train_sites, test_site))
    return splits
