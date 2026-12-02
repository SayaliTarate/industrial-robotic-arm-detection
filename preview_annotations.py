import cv2
import json
from pathlib import Path

ROOT = Path("data")
IMAGES = ROOT / "images"
OUTPUT = ROOT / "preview"
ANNOTATIONS = ROOT / "annotations.json"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(ANNOTATIONS, "r", encoding="utf-8") as file:
    coco = json.load(file)

for image_info in coco["images"]:

    image_path = IMAGES / image_info["file_name"]

    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to read:", image_path)
        continue

    count = 0

    for annotation in coco["annotations"]:

        if annotation["image_id"] != image_info["id"]:
            continue

        x, y, w, h = map(int, annotation["bbox"])

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            "Robotic Arm",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        count += 1

    output_path = OUTPUT / image_info["file_name"]

    cv2.imwrite(str(output_path), image)

    print(f"Preview saved: {image_info['file_name']} | Objects: {count}")

print("\nPreview Generation Completed!")
print("Output Folder:", OUTPUT)