import os
import shutil
import random
from pathlib import Path
from typing import Tuple, List

def create_directory_structure(output_dir: str) -> None:
    """Create the required directory structure for train/val/test splits."""
    split_dirs = ['train', 'val', 'test']

    for split in split_dirs:
        Path(output_dir, split, 'images').mkdir(parents=True, exist_ok=True)
        Path(output_dir, split, 'labels').mkdir(parents=True, exist_ok=True)

    print(f"✓ Directory structure created in: {output_dir}")


def get_file_pairs(images_dir: str, labels_dir: str) -> List[Tuple[str, str]]:
    """
    Get pairs of image and label files.
    Returns list of tuples: [(image_path, label_path), ...]
    """
    image_files = set()
    label_files = set()

    # Get all image files
    if os.path.exists(images_dir):
        for file in os.listdir(images_dir):
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                image_files.add(file)

    # Get all label files
    if os.path.exists(labels_dir):
        for file in os.listdir(labels_dir):
            if file.lower().endswith('.txt'):
                label_files.add(file)

    # Create pairs - match by filename (without extension for images)
    file_pairs = []
    for img_file in image_files:
        img_name = os.path.splitext(img_file)[0]
        label_file = f"{img_name}.txt"

        if label_file in label_files:
            file_pairs.append((img_file, label_file))
        else:
            print(f"⚠ Warning: No matching label for image: {img_file}")

    print(f"✓ Found {len(file_pairs)} image-label pairs")
    return file_pairs


def split_data(file_pairs: List[Tuple[str, str]],
               train_ratio: float = 0.7,
               val_ratio: float = 0.2,
               test_ratio: float = 0.1,
               random_seed: int = 42) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Split file pairs into train, val, and test sets.
    Default split: 70% train, 20% val, 10% test
    """
    random.seed(random_seed)
    shuffled_pairs = file_pairs.copy()
    random.shuffle(shuffled_pairs)

    total = len(shuffled_pairs)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_pairs = shuffled_pairs[:train_count]
    val_pairs = shuffled_pairs[train_count:train_count + val_count]
    test_pairs = shuffled_pairs[train_count + val_count:]

    print(f"✓ Data split:")
    print(f"  - Train: {len(train_pairs)} pairs ({len(train_pairs)/total*100:.1f}%)")
    print(f"  - Val:   {len(val_pairs)} pairs ({len(val_pairs)/total*100:.1f}%)")
    print(f"  - Test:  {len(test_pairs)} pairs ({len(test_pairs)/total*100:.1f}%)")

    return train_pairs, val_pairs, test_pairs


def copy_files(file_pairs: List[Tuple[str, str]],
               source_images_dir: str,
               source_labels_dir: str,
               dest_images_dir: str,
               dest_labels_dir: str) -> None:
    """
    Copy image and label files to destination directories.
    """
    for img_file, label_file in file_pairs:
        src_img = os.path.join(source_images_dir, img_file)
        src_label = os.path.join(source_labels_dir, label_file)

        dst_img = os.path.join(dest_images_dir, img_file)
        dst_label = os.path.join(dest_labels_dir, label_file)

        if os.path.exists(src_img):
            shutil.copy2(src_img, dst_img)
        if os.path.exists(src_label):
            shutil.copy2(src_label, dst_label)


def split_dataset(source_dir: str, output_dir: str,
                  train_ratio: float = 0.7,
                  val_ratio: float = 0.2,
                  test_ratio: float = 0.1,
                  random_seed: int = 42) -> None:
    """
    Main function to split dataset into train/val/test folders.

    Args:
        source_dir: Path to raw data folder (should contain 'images' and 'labels' folders)
        output_dir: Path where train/val/test folders will be created
        train_ratio: Proportion for training set (default: 0.7)
        val_ratio: Proportion for validation set (default: 0.2)
        test_ratio: Proportion for test set (default: 0.1)
        random_seed: Random seed for reproducibility (default: 42)

    Example:
        split_dataset('close-up_raw', 'output_folder')
    """

    # Validate paths
    source_images_dir = os.path.join(source_dir, 'images')
    source_labels_dir = os.path.join(source_dir, 'labels')

    if not os.path.exists(source_images_dir):
        raise FileNotFoundError(f"Images directory not found: {source_images_dir}")
    if not os.path.exists(source_labels_dir):
        raise FileNotFoundError(f"Labels directory not found: {source_labels_dir}")

    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0 (got {train_ratio + val_ratio + test_ratio})")

    print(f"\n{'='*60}")
    print(f"Splitting dataset: {source_dir}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")

    # Create output directory structure
    create_directory_structure(output_dir)

    # Get file pairs
    file_pairs = get_file_pairs(source_images_dir, source_labels_dir)

    if not file_pairs:
        raise ValueError("No image-label pairs found!")

    # Split data
    train_pairs, val_pairs, test_pairs = split_data(
        file_pairs,
        train_ratio,
        val_ratio,
        test_ratio,
        random_seed
    )

    # Copy files to respective folders
    print("\n✓ Copying files...")

    copy_files(
        train_pairs,
        source_images_dir, source_labels_dir,
        os.path.join(output_dir, 'train', 'images'),
        os.path.join(output_dir, 'train', 'labels')
    )

    copy_files(
        val_pairs,
        source_images_dir, source_labels_dir,
        os.path.join(output_dir, 'val', 'images'),
        os.path.join(output_dir, 'val', 'labels')
    )

    copy_files(
        test_pairs,
        source_images_dir, source_labels_dir,
        os.path.join(output_dir, 'test', 'images'),
        os.path.join(output_dir, 'test', 'labels')
    )

    print("\n" + "="*60)
    print("✓ Dataset split completed successfully!")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Example usage
    # Split close-up_raw dataset
    split_dataset(
        # source_dir='close-up_raw',
        # output_dir='close-up_dataset'
        # source_dir='distance-shot_raw',
        # output_dir='distance-shot_dataset',
        # source_dir='../golden-hour_data',
        # output_dir='golden-hour-ori_split'
        source_dir='../data_modification/normal_light_aug/',
        output_dir='../splitted_data/close-up_aug',
    )

    # Uncomment below to split distance-shot_raw dataset
    # split_dataset(
    #     source_dir='distance-shot_raw',
    #     output_dir='distance-shot_split'
    # )

