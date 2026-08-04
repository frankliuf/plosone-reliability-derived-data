"""
Domain generalization experiment runner.

Generates FeTS Leave-One-Site-Out splits and MSD cross-dataset configs.

Usage:
    python data/split_dg.py                              # uses env DATA_ROOT or default
    python data/split_dg.py --data-root C:/liuf/data/processed
"""
import json, os, argparse
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(Path(__file__).parent.parent / "data" / "processed")))


def generate_fets_splits():
    """Generate 23 Leave-One-Site-Out experiment configs for FeTS 2022."""
    site_map_file = DATA_ROOT / "fets2022" / "site_map.json"
    with open(site_map_file, encoding='utf-8') as f:
        site_map = json.load(f)
    
    all_sites = sorted(set(site_map.values()))
    print(f"FeTS 2022: {len(all_sites)} sites found")
    
    splits = []
    for test_site in all_sites:
        train_sites = [s for s in all_sites if s != test_site]
        # Count cases
        test_cases = [c for c, s in site_map.items() if s == test_site]
        splits.append({
            "test_site": test_site,
            "train_sites": train_sites,
            "num_test_cases": len(test_cases),
            "num_train_cases": len(site_map) - len(test_cases),
        })
        print(f"  Site {test_site:2d}: {len(test_cases):4d} test cases, {len(train_sites):2d} train sites")
    
    # Save
    output_file = DATA_ROOT / "fets2022" / "loso_splits.json"
    with open(output_file, "w", encoding='utf-8') as f:
        json.dump(splits, f, indent=2)
    print(f"Saved {len(splits)} splits to {output_file}")
    return splits


def generate_msd_config():
    """Generate cross-dataset test config for MSD."""
    config = {
        "msd_liver": {
            "source": "brats2023",
            "target": "msd_liver",
            "num_cases": len(list((DATA_ROOT / "msd_liver" / "images").glob("*.nii.gz"))),
            "modality": "CT",
            "channels": 1,
            "note": "Stress Test: MRI-trained model on CT liver data"
        },
        "msd_pancreas": {
            "source": "brats2023",
            "target": "msd_pancreas",
            "num_cases": len(list((DATA_ROOT / "msd_pancreas" / "images").glob("*.nii.gz"))),
            "modality": "CT",
            "channels": 1,
            "note": "Stress Test: additional cross-organ validation"
        }
    }
    
    output_file = DATA_ROOT / "msd_cross_dataset.json"
    with open(output_file, "w", encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    print(f"MSD cross-dataset config saved to {output_file}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=None,
                        help="Override DATA_ROOT (also via env DATA_ROOT)")
    args = parser.parse_args()
    if args.data_root:
        DATA_ROOT = Path(args.data_root)
        print(f"DATA_ROOT: {DATA_ROOT}")
    generate_fets_splits()
    generate_msd_config()
    print("\n[DONE] Domain splits ready.")
