import json
import shutil
from pathlib import Path

annotation_path = Path("data/annotations.json")
preview_folder = Path("data/preview")
backup_path = Path("data/annotations_backup.json")

# Read existing COCO annotations
with open(annotation_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Get manually selected images
valid_files = {
    p.name for p in preview_folder.glob("*.jpg")
}

if not valid_files:
    raise RuntimeError("No images found in preview folder.")

# Backup original annotations
if not backup_path.exists():
    shutil.copy2(annotation_path, backup_path)

old_image_count = len(data["images"])
old_annotation_count = len(data["annotations"])

# Keep only selected images
data["images"] = [
    img for img in data["images"]
    if Path(img["file_name"]).name in valid_files
]

valid_ids = {img["id"] for img in data["images"]}

# Remove rejected image annotations
data["annotations"] = [
    ann for ann in data["annotations"]
    if ann["image_id"] in valid_ids
]

if not data["images"] or not data["annotations"]:
    raise RuntimeError("No matching images or annotations found.")

# Save cleaned COCO dataset
with open(annotation_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)

# Validate cleaned dataset
from pycocotools.coco import COCO

COCO(str(annotation_path))

print("\nDataset Cleaning Completed!")
print("Original Images:", old_image_count)
print("Remaining Images:", len(data["images"]))
print("Removed Images:", old_image_count - len(data["images"]))
print("Original Annotations:", old_annotation_count)
print("Remaining Annotations:", len(data["annotations"]))
print("COCO Validation Successful!")
print("Output:", annotation_path)
print("Backup:", backup_path)