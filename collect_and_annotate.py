import argparse
import hashlib
import io
import json
import time
import inspect
import os
import math

from collections import deque
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

import torch

from torchvision.ops import nms
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


ROOT = Path("data")
IMAGES = ROOT / "images"
REJECTED = ROOT / "rejected"
SOURCES = ROOT / "sources.json"

USER_AGENT = (
    "RobotArmDatasetCollector/1.0 "
    "(Educational project; contact: "
    + os.environ.get("WIKIMEDIA_CONTACT", "")
    + ")"
)

API = "https://commons.wikimedia.org/w/api.php"

CATEGORIES = [
    "Category:Welding robots",
    "Category:Industrial robots",
    "Category:KUKA robots",
    "Category:ABB robots",
    "Category:FANUC robots",
    "Category:Robot arms"
]

PROMPT = "articulated robotic arm."
TEXT_THRESHOLD = 0.35
BOX_THRESHOLD = 0.45


# ============================================================
# 1. Safe HTTP Request
# ============================================================

def safe_request(request, url, params=None):

    for attempt in range(3):

        response = request.get(
            url,
            params=params,
            timeout=60000
        )

        if response.ok:
            return response

        status = response.status

        retry = response.headers.get(
            "retry-after",
            ""
        )

        response.dispose()

        if status not in (429, 500, 502, 503, 504):
            raise RuntimeError(f"HTTP {status}")

        if attempt == 2:
            raise RuntimeError(
                f"HTTP {status}: retry later"
            )

        delay = (
            max(60, int(retry))
            if retry.isdigit()
            else 120
        )

        print(
            f"HTTP {status}: waiting {delay} seconds",
            flush=True
        )

        time.sleep(delay)


# ============================================================
# 2. Wikimedia API Query
# ============================================================

def api_query(request, params):

    response = safe_request(
        request,
        API,
        params
    )

    try:
        payload = response.json()

    finally:
        response.dispose()

    if "error" in payload:
        raise RuntimeError(payload["error"])

    return payload


# ============================================================
# 3. Source Metadata
# ============================================================

def load_sources():

    if SOURCES.exists():

        return json.loads(
            SOURCES.read_text(encoding="utf-8")
        )

    return {}


def save_sources(sources):

    SOURCES.write_text(
        json.dumps(
            sources,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


# ============================================================
# 4. Automated Image Collection
# ============================================================

def collect(limit):

    IMAGES.mkdir(
        parents=True,
        exist_ok=True
    )

    sources = load_sources()

    def count():
        return len(list(IMAGES.glob("*.jpg")))

    if count() >= limit:

        print("Required images already collected.")
        return

    known_urls = {
        v.get("url", "").split("?")[0]
        for v in sources.values()
    }

    queue = deque(
        (category, 0)
        for category in CATEGORIES
    )

    visited = set()

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=True
        )

        context = browser.new_context(
            user_agent=USER_AGENT
        )

        try:

            while queue and count() < limit:

                category, depth = queue.popleft()

                if category in visited:
                    continue

                visited.add(category)

                print(
                    "Searching:",
                    category,
                    flush=True
                )

                continuation = {}

                while count() < limit:

                    payload = api_query(
                        context.request,
                        {
                            "action": "query",
                            "generator": "categorymembers",
                            "gcmtitle": category,
                            "gcmnamespace": 6,
                            "gcmtype": "file",
                            "gcmlimit": 20,
                            "prop": "imageinfo",
                            "iiprop": "url|size|mime|extmetadata",
                            "format": "json",
                            **continuation
                        }
                    )

                    pages = payload.get(
                        "query", {}
                    ).get("pages", {})

                    for item in pages.values():

                        if count() >= limit:
                            break

                        infos = item.get(
                            "imageinfo", []
                        )

                        if not infos:
                            continue

                        info = infos[0]

                        url = info.get("url", "")

                        title = item.get(
                            "title", ""
                        ).lower()

                        if (
                            not url
                            or url.split("?")[0] in known_urls
                        ):
                            continue

                        if any(
                            word in title
                            for word in (
                                "diagram",
                                "drawing",
                                "logo",
                                "schematic",
                                "agv",
                                "robot dog",
                                "carousel"
                            )
                        ):
                            continue

                        if info.get("mime") not in (
                            "image/jpeg",
                            "image/png",
                            "image/webp"
                        ):
                            continue

                        if min(
                            info.get("width", 0),
                            info.get("height", 0)
                        ) < 480:
                            continue

                        time.sleep(3)

                        response = safe_request(
                            context.request,
                            url
                        )

                        try:
                            content = response.body()

                        finally:
                            response.dispose()

                        try:

                            with Image.open(
                                io.BytesIO(content)
                            ) as original:

                                image = original.convert("RGB")

                            name = hashlib.sha256(
                                image.tobytes()
                            ).hexdigest()[:24] + ".jpg"

                            if (
                                name in sources
                                or (IMAGES / name).exists()
                            ):
                                continue

                            image.save(
                                IMAGES / name,
                                quality=92
                            )

                            sources[name] = {
                                "url": url,
                                "page": info.get("descriptionurl"),
                                "metadata": info.get("extmetadata", {}),
                                "category": category
                            }

                            known_urls.add(
                                url.split("?")[0]
                            )

                            save_sources(sources)

                            print(
                                f"Collected {count()}/{limit}: {name}",
                                flush=True
                            )

                        except (OSError, ValueError) as exc:

                            print("Skipped:", exc)

                    if "continue" not in payload:
                        break

                    continuation = payload["continue"]

                    time.sleep(5)

                if depth < 2 and count() < limit:

                    continuation = {}

                    while True:

                        payload = api_query(
                            context.request,
                            {
                                "action": "query",
                                "list": "categorymembers",
                                "cmtitle": category,
                                "cmtype": "subcat",
                                "cmlimit": 50,
                                "format": "json",
                                **continuation
                            }
                        )

                        for sub in payload.get(
                            "query", {}
                        ).get("categorymembers", []):

                            name = sub["title"]

                            if name not in visited:

                                queue.append(
                                    (name, depth + 1)
                                )

                        if "continue" not in payload:
                            break

                        continuation = payload["continue"]

                        time.sleep(3)

        finally:

            context.close()
            browser.close()

    print(
        "Total Images Collected:",
        count()
    )

    if count() < limit:

        raise RuntimeError(
            "Not enough images collected. "
            "More source categories are required."
        )


# ============================================================
# 5. Grounding DINO Zero-Shot Annotation
# ============================================================

def annotate():

    paths = sorted(IMAGES.glob("*.jpg"))

    if not paths:
        raise RuntimeError("No images available.")

    REJECTED.mkdir(
        parents=True,
        exist_ok=True
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Using Device:", device)
    print("Detection Prompt:", PROMPT)
    print("Text Threshold:", TEXT_THRESHOLD)
    print("Box Threshold:", BOX_THRESHOLD)

    model_id = "IDEA-Research/grounding-dino-tiny"

    processor = AutoProcessor.from_pretrained(
        model_id
    )

    model = (
        AutoModelForZeroShotObjectDetection
        .from_pretrained(model_id)
        .to(device)
        .eval()
    )

    coco = {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "robotic_arm",
                "supercategory": "machine"
            }
        ]
    }

    method = (
        processor.post_process_grounded_object_detection
    )

    key = (
        "box_threshold"
        if "box_threshold" in inspect.signature(method).parameters
        else "threshold"
    )

    for index, path in enumerate(paths, 1):

        with Image.open(path) as original:

            image = original.convert("RGB")

        w, h = image.size

        inputs = processor(
            images=image,
            text=PROMPT,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():

            outputs = model(**inputs)

        result = method(
            outputs,
            inputs.input_ids,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(h, w)],
            **{key: BOX_THRESHOLD}
        )[0]

        boxes = result["boxes"].cpu()

        scores = result["scores"].cpu()

        if len(boxes):

            keep = nms(
                boxes,
                scores,
                0.5
            )

            boxes = boxes[keep]
            scores = scores[keep]

        valid = []

        for box, score in zip(
            boxes.tolist(),
            scores.tolist()
        ):

            x, y, x2, y2 = box

            x, y = max(0, x), max(0, y)

            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x or y2 <= y:
                continue

            valid.append(
                (x, y, x2-x, y2-y, score)
            )

        if not valid:

            path.replace(
                REJECTED / path.name
            )

            print(
                f"Rejected {index}/{len(paths)}: No detection",
                flush=True
            )

            continue

        image_id = len(coco["images"]) + 1

        coco["images"].append({
            "id": image_id,
            "file_name": path.name,
            "width": w,
            "height": h
        })

        for x, y, bw, bh, score in valid:

            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x, y, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
                "score": score
            })

        print(
            f"Annotated {index}/{len(paths)} | Objects: {len(valid)}",
            flush=True
        )

    validate(coco)

    (ROOT / "annotations.json").write_text(
        json.dumps(coco, indent=2),
        encoding="utf-8"
    )

    print(
        "Images with detections:",
        len(coco["images"])
    )

    print(
        "Total Annotations:",
        len(coco["annotations"])
    )

    print("Manual verification required.")


# ============================================================
# 6. COCO JSON Schema and Geometry Validation
# ============================================================

def validate(coco):

    from jsonschema import validate as validate_schema
    from pycocotools.coco import COCO

    integer = {
        "type": "integer",
        "minimum": 1
    }

    def record(fields):

        return {
            "type": "object",
            "required": list(fields),
            "properties": fields
        }

    schema = record({

        "images": {
            "type": "array",
            "items": record({
                "id": integer,
                "file_name": {
                    "type": "string",
                    "minLength": 1
                },
                "width": integer,
                "height": integer
            })
        },

        "categories": {
            "type": "array",
            "minItems": 1,
            "items": record({
                "id": integer,
                "name": {
                    "type": "string",
                    "minLength": 1
                }
            })
        },

        "annotations": {
            "type": "array",
            "items": record({
                "id": integer,
                "image_id": integer,
                "category_id": integer,
                "bbox": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {
                        "type": "number"
                    }
                },
                "area": {
                    "type": "number",
                    "exclusiveMinimum": 0
                },
                "iscrowd": {
                    "enum": [0, 1]
                }
            })
        }
    })

    validate_schema(coco, schema)

    images = {
        i["id"]: i
        for i in coco["images"]
    }

    categories = {
        c["id"]
        for c in coco["categories"]
    }

    for key in (
        "images",
        "categories",
        "annotations"
    ):

        if len({
            r["id"]
            for r in coco[key]
        }) != len(coco[key]):

            raise ValueError(
                f"Duplicate IDs in {key}"
            )

    for annotation in coco["annotations"]:

        if (
            annotation["image_id"] not in images
            or annotation["category_id"] not in categories
        ):

            raise ValueError(
                "Invalid COCO reference"
            )

        image = images[annotation["image_id"]]

        x, y, w, h = annotation["bbox"]

        finite = all(
            math.isfinite(v)
            for v in (
                x, y, w, h,
                annotation["area"]
            )
        )

        geometry_valid = (
            x >= 0
            and y >= 0
            and w > 0
            and h > 0
            and x + w <= image["width"] + 1e-5
            and y + h <= image["height"] + 1e-5
            and math.isclose(
                annotation["area"],
                w * h,
                rel_tol=1e-8,
                abs_tol=1e-4
            )
        )

        if not finite or not geometry_valid:

            raise ValueError(
                f"Invalid geometry: annotation {annotation['id']}"
            )

    api = COCO()

    api.dataset = coco

    api.createIndex()

    print(
        "COCO detection schema and geometry validation successful!"
    )


# ============================================================
# 7. Command-Line Arguments
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=150
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--annotate-only",
        action="store_true"
    )

    mode.add_argument(
        "--collect-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.limit < 1:

        parser.error(
            "--limit must be greater than zero"
        )

    if not args.annotate_only:

        if not os.environ.get("WIKIMEDIA_CONTACT"):

            parser.error(
                "Set WIKIMEDIA_CONTACT to your project contact email first."
            )

        collect(args.limit)

    if not args.collect_only:

        annotate()