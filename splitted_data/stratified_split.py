import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path


# Lakukan strata sesuai aturan
def get_strata(img_path):
    name = img_path.stem
    if "low-light" in name:
        return "distance_low"
    elif "golden-hours" in name:
        return "close_golden"
    elif "-train" in name or "normal" in name:
        return "close_normal"
    else:
        return "distance_normal"  # data grogol (drone river data) + data distance yang lain

def stratified_split_from_single_folder(
    input_root,
    output_root,
    train_ratio=0.75,
    val_ratio=0.15,
    test_ratio=0.10,
    random_state=42,
    copy_files=False      # False = move files, True = copy files
):
    """
    Split dataset from a single folder (images/ and labels/) into
    train/val/test using stratified sampling based on filename patterns.
    """
    # Validate ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    input_root = Path(input_root)
    img_dir = input_root / "images"
    lbl_dir = input_root / "labels"

    if not img_dir.exists():
        raise FileNotFoundError(f"Images folder not found: {img_dir}")
    if not lbl_dir.exists():
        raise FileNotFoundError(f"Labels folder not found: {lbl_dir}")

    # Collect all images
    all_images = []
    for f in img_dir.iterdir():
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            all_images.append(f)

    print(f"Total images found: {len(all_images)}")

    # Create DataFrame with strata
    df = pd.DataFrame({"img_path": all_images})
    df["strata"] = df["img_path"].apply(get_strata)

    print("\nStrata distribution before split:")
    print(df["strata"].value_counts())

    # First split: train vs temp
    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_ratio), stratify=df["strata"], random_state=random_state
    )

    # Second split: val vs test from temp
    val_prop = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_prop), stratify=temp_df["strata"], random_state=random_state
    )

    print(f"\nTrain: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")

    # Create output directories
    output_root = Path(output_root)
    for split in ["train", "val", "test"]:
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)

    # Helper to move or copy files
    def transfer_files(file_list, target_split):
        target_img_dir = output_root / target_split / "images"
        target_lbl_dir = output_root / target_split / "labels"
        for img_path in file_list:
            # Transfer image
            src_img = img_path
            dst_img = target_img_dir / src_img.name
            if copy_files:
                shutil.copy2(str(src_img), str(dst_img))
            else:
                shutil.move(str(src_img), str(dst_img))

            # Transfer corresponding label (same name, .txt extension)
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if lbl_path.exists():
                dst_lbl = target_lbl_dir / lbl_path.name
                if copy_files:
                    shutil.copy2(str(lbl_path), str(dst_lbl))
                else:
                    shutil.move(str(lbl_path), str(dst_lbl))
            else:
                print(f"Warning: Label not found for {img_path.name}")

    transfer_files(train_df["img_path"].tolist(), "train")
    transfer_files(val_df["img_path"].tolist(),   "val")
    transfer_files(test_df["img_path"].tolist(),  "test")

    print(f"\nStratified split completed. Output directory: {output_root}")

    return train_df, val_df, test_df

# Example usage:
if __name__ == "__main__":
    stratified_split_from_single_folder(
        input_root="../data_modification/combined-prep_dataset_V3",        # contains images/ and labels/
        output_root="E:/dataset_river_waste/combined-prep-stratified_dataset",      # will create train/val/test inside
        train_ratio=0.75,
        val_ratio=0.15,
        test_ratio=0.10,
        random_state=42,
        copy_files=True   # set to True if you want to keep original files
    )

    import pandas as pd
    from pathlib import Path

    dataset_path = Path("E:/dataset_river_waste/combined-prep-stratified_dataset")


    # Untuk menyimpan hasil
    results = []

    # Loop setiap split
    for split in ["train", "val", "test"]:
        img_dir = dataset_path / split / "images"
        if not img_dir.exists():
            print(f"Folder {split} tidak ditemukan di {dataset_path}")
            continue

        # Kumpulkan strata dari semua gambar
        strata_list = []
        for img_file in img_dir.iterdir():
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                strata_list.append(get_strata(img_file))

        # Hitung frekuensi
        from collections import Counter

        counter = Counter(strata_list)
        total = len(strata_list)

        # Simpan ke results
        for strata, count in counter.items():
            results.append({
                "Split": split,
                "Kategori": strata,
                "Jumlah": count,
                "Persentase (%)": round(count / total * 100, 2)
            })
        # Tambahkan baris total
        results.append({
            "Split": split,
            "Kategori": "TOTAL",
            "Jumlah": total,
            "Persentase (%)": 100.0
        })

    # Buat DataFrame dan tampilkan
    df_result = pd.DataFrame(results)
    print("\n=== DISTRIBUSI KATEGORI PER SPLIT ===\n")
    for split in ["train", "val", "test"]:
        subset = df_result[df_result["Split"] == split]
        print(f"\n{split.upper()} set:")
        print(subset.to_string(index=False))
        print("-" * 50)