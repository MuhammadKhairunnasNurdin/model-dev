import random
import shutil
from pathlib import Path


def adjust_train_val_split(data_root, target_train_ratio=0.70, target_val_ratio=0.15, seed=42):
    random.seed(seed)

    splits = ['train', 'val', 'test']
    counts = {}
    for split in splits:
        img_dir = data_root / split / 'images'
        counts[split] = len(list(img_dir.glob('*.*'))) if img_dir.exists() else 0

    total = sum(counts.values())
    print(f"Current splits: train={counts['train']}, val={counts['val']}, test={counts['test']} (total={total})")

    # Target counts
    target_train = int(total * target_train_ratio)
    target_val = int(total * target_val_ratio)

    print(f"Target splits: train={target_train}, val={target_val}, test={counts['test']}")

    # How many to move from val to train
    to_move = counts['val'] - target_val
    if to_move <= 0:
        print("No adjustment needed (val already <= target).")
        return

    # Get list of all current val files (image + label)
    val_img_dir = data_root / 'val' / 'images'
    val_lab_dir = data_root / 'val' / 'labels'
    train_img_dir = data_root / 'train' / 'images'
    train_lab_dir = data_root / 'train' / 'labels'

    # Collect valid pairs (image + existing label)
    pairs = []
    for img_path in val_img_dir.iterdir():
        if img_path.is_file():
            stem = img_path.stem
            label_path = val_lab_dir / f"{stem}.txt"
            if label_path.exists():
                pairs.append((img_path, label_path))

    # Randomly select 'to_move' pairs
    random.shuffle(pairs)
    selected = pairs[:to_move]

    # Move them
    for img_path, lab_path in selected:
        shutil.move(str(img_path), str(train_img_dir / img_path.name))
        shutil.move(str(lab_path), str(train_lab_dir / lab_path.name))

    # Final counts
    new_train = len(list(train_img_dir.glob('*.*')))
    new_val = len(list(val_img_dir.glob('*.*')))
    print(f"New splits: train={new_train}, val={new_val}, test={counts['test']}")


# Run the adjustment
data_root = Path("E:/dataset_river_waste/combined-prep_dataset")
adjust_train_val_split(data_root, target_train_ratio=0.80, target_val_ratio=0.1)