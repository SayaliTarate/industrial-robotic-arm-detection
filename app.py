import json
import os
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from PIL import Image, ImageDraw, ImageOps

from dataset import SIZE, GRID, preprocess_image
from train import RobotCNN, decode_predictions


# ============================================================
# 1. Application Configuration
# ============================================================

st.set_page_config(
    page_title="Industrial Robotic Arm Detection",
    page_icon="🤖",
    layout="wide"
)

DATA_PATH = Path("data")
IMAGE_PATH = DATA_PATH / "images"
LOG_PATH = Path("logs")

ANNOTATION_PATH = DATA_PATH / "annotations.json"

MODEL_PATH = Path("models/best.pth")

METRICS_PATH = LOG_PATH / "training_metrics.json"
SUMMARY_PATH = LOG_PATH / "training_summary.json"
CONFIG_PATH = LOG_PATH / "training_config.json"

TEST_PATH = LOG_PATH / "test_evaluation.json"
SPLIT_PATH = LOG_PATH / "dataset_split.json"

VALIDATION_PATH = LOG_PATH / "dataset_validation.json"

THRESHOLD_PATH = LOG_PATH / "threshold_optimization.json"

AUDITOR_DEMO_PATH = LOG_PATH / "auditor_demo.json"


# ============================================================
# 2. Utility Functions
# ============================================================

def read_json(path):

    if not path.exists():
        return None

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def format_metric(value):

    if value is None:
        return "N/A"

    return f"{float(value):.4f}"


def draw_bounding_box(image, box, label):

    image = image.copy()

    draw = ImageDraw.Draw(image)

    x1, y1, x2, y2 = map(int, box)

    thickness = max(
        2,
        min(image.size) // 180
    )

    draw.rectangle(
        (x1, y1, x2, y2),
        outline="#00FF66",
        width=thickness
    )

    text_box = draw.textbbox(
        (0, 0),
        label
    )

    text_width = text_box[2] - text_box[0]
    text_height = text_box[3] - text_box[1]

    text_y = max(
        0,
        y1 - text_height - 8
    )

    draw.rectangle(
        (
            x1,
            text_y,
            x1 + text_width + 8,
            text_y + text_height + 8
        ),
        fill="#00FF66"
    )

    draw.text(
        (x1 + 4, text_y + 2),
        label,
        fill="black"
    )

    return image


def show_metrics(data, fields, columns=4):

    cols = st.columns(columns)

    for index, (label, key) in enumerate(fields):

        value = data.get(key)

        cols[index % columns].metric(
            label,
            format_metric(value)
        )


@st.cache_resource
def load_model(model_path, modified_time):

    model = RobotCNN()

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)

    model.eval()

    return model


def show_json_download(label, data, filename):

    st.download_button(
        label=label,
        data=json.dumps(data, indent=2),
        file_name=filename,
        mime="application/json"
    )


# ============================================================
# 3. Sidebar and Navigation
# ============================================================

st.sidebar.title("🤖 Robot Arm AI")

st.sidebar.caption(
    "Industrial Object Detection & Agentic RAG"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Dataset",
        "Training",
        "Detection",
        "AI Auditor"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Project Components")

st.sidebar.write("Grounding DINO")
st.sidebar.write("Custom Residual CNN")
st.sidebar.write("PyTorch & OpenCV")
st.sidebar.write("TensorBoard")
st.sidebar.write("Gemini Agentic RAG")

st.sidebar.divider()

st.sidebar.caption(
    "Educational AI/ML prototype"
)

st.title(
    "Industrial Robotic Arm Detection"
)

st.caption(
    "Automated Dataset Engineering | "
    "Custom Deep Learning | Agentic RAG"
)


# ============================================================
# 4. Project Overview
# ============================================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "An end-to-end AI/ML system for industrial robotic "
        "arm detection, automated dataset preparation, "
        "custom CNN training and intelligent dataset auditing."
    )

    data = read_json(ANNOTATION_PATH) or {}

    summary = read_json(SUMMARY_PATH) or {}

    test = read_json(TEST_PATH) or {}

    threshold = read_json(THRESHOLD_PATH) or {}

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Curated Images",
        len(data.get("images", []))
    )

    c2.metric(
        "Annotations",
        len(data.get("annotations", []))
    )

    c3.metric(
        "Completed Epochs",
        summary.get("completed_epochs", "N/A")
    )

    c4.metric(
        "Best Epoch",
        summary.get("best_epoch", "N/A")
    )

    st.divider()

    st.subheader("System Architecture")

    st.graphviz_chart("""
        digraph {
            rankdir=TB;
            node [shape=box, style=rounded];

            A [label="Wikimedia Commons"];
            B [label="Playwright Collection"];
            C [label="Grounding DINO"];
            D [label="COCO Dataset"];
            E [label="OpenCV Preprocessing"];
            F [label="Custom PyTorch Dataset"];
            G [label="Residual CNN"];
            H [label="Training & Evaluation"];
            I [label="Best Model"];
            J [label="TensorBoard Logs"];
            K [label="RAG Vector Store"];
            L [label="Gemini AI Auditor"];
            M [label="Python Tools"];
            N [label="Streamlit Dashboard"];

            A -> B -> C -> D -> E -> F -> G -> H;
            H -> I;
            H -> J;
            D -> K;
            J -> K;
            H -> K;
            K -> L -> M;
            I -> N;
            J -> N;
            L -> N;
        }
    """)

    st.subheader("Project Phases")

    with st.expander(
        "Phase 1 - Automated Dataset Engineering",
        expanded=True
    ):

        st.write(
            """
            - Automated image collection using Playwright.
            - Zero-shot bounding box annotation using Grounding DINO.
            - COCO JSON schema and geometry validation.
            - Manual annotation review and dataset cleaning.
            - OpenCV preprocessing and affine augmentation.
            """
        )

    with st.expander(
        "Phase 2 - Custom Deep Learning",
        expanded=True
    ):

        st.write(
            """
            - Custom CNN without a pretrained backbone.
            - Residual skip connection.
            - Custom detection loss.
            - Manual PyTorch training loop.
            - Learning rate scheduling and early stopping.
            - Held-out test evaluation.
            - TensorBoard experiment tracking.
            """
        )

    with st.expander(
        "Phase 3 - Agentic RAG",
        expanded=True
    ):

        st.write(
            """
            - COCO and training report ingestion.
            - Document chunking.
            - MiniLM embedding generation.
            - NumPy vector store and semantic retrieval.
            - Gemini LLM integration.
            - Python tool calling for exact statistics.
            """
        )

    if test:

        st.subheader("Held-Out Test Performance")

        show_metrics(
            test,
            [
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1 Score", "object_f1"),
                ("mAP@50", "map50")
            ]
        )

    if threshold:

        st.info(
            "Validation-selected confidence threshold: "
            f"{threshold.get('recommended_threshold', 0.5):.2f}"
        )

    st.warning(
        "This is an educational prototype. "
        "The dataset is small and contains curated pseudo-labels. "
        "The model has limited precision and localization accuracy "
        "and is not intended for production deployment."
    )


# ============================================================
# 5. Dataset Module
# ============================================================

elif page == "Dataset":

    st.header("Dataset Analysis")

    data = read_json(ANNOTATION_PATH)

    if not data:

        st.error("COCO annotation file is missing.")

        st.stop()

    images = data["images"]

    annotations = data["annotations"]

    categories = data["categories"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Images",
        len(images)
    )

    c2.metric(
        "Annotations",
        len(annotations)
    )

    c3.metric(
        "Categories",
        len(categories)
    )

    c4.metric(
        "Input Resolution",
        f"{SIZE} x {SIZE}"
    )

    st.subheader("Dataset Split")

    split = read_json(SPLIT_PATH)

    if split:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Training",
            len(split.get("train_ids", []))
        )

        c2.metric(
            "Validation",
            len(split.get("val_ids", []))
        )

        c3.metric(
            "Held-Out Test",
            len(split.get("test_ids", []))
        )

        with st.expander("Complete Dataset Split"):

            st.json(split)

    st.subheader("Category Distribution")

    category_lookup = {
        c["id"]: c["name"]
        for c in categories
    }

    counts = {
        c["name"]: 0
        for c in categories
    }

    for annotation in annotations:

        name = category_lookup.get(
            annotation["category_id"],
            "Unknown"
        )

        counts[name] = counts.get(name, 0) + 1

    class_df = pd.DataFrame({
        "Category": list(counts.keys()),
        "Objects": list(counts.values())
    })

    st.bar_chart(
        class_df.set_index("Category")
    )

    st.subheader("Bounding Box Area Statistics")

    areas = [
        a["bbox"][2] * a["bbox"][3]
        for a in annotations
    ]

    if areas:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Mean Area (px²)",
            f"{np.mean(areas):,.2f}"
        )

        c2.metric(
            "Minimum Area (px²)",
            f"{min(areas):,.2f}"
        )

        c3.metric(
            "Maximum Area (px²)",
            f"{max(areas):,.2f}"
        )

    st.subheader("Dataset Validation")

    validation = read_json(VALIDATION_PATH)

    if validation:

        st.success(
            "Dataset validation report is available."
        )

        with st.expander(
            "Complete Validation Report",
            expanded=True
        ):

            st.json(validation)

    else:

        st.info(
            "Run python dataset.py to generate validation results."
        )

    st.divider()

    st.subheader("COCO Annotation Preview")

    if not images:

        st.warning("No dataset images available.")

        st.stop()

    image_lookup = {
        image["file_name"]: image
        for image in images
    }

    selected_name = st.selectbox(
        "Select Dataset Image",
        list(image_lookup.keys())
    )

    selected_image = image_lookup[selected_name]

    selected_path = IMAGE_PATH / selected_name

    if not selected_path.exists():

        st.error("Selected image file is missing.")

        st.stop()

    original = Image.open(
        selected_path
    ).convert("RGB")

    annotated = original.copy()

    selected_annotations = [

        annotation

        for annotation in annotations

        if annotation["image_id"] == selected_image["id"]

    ]

    annotation_rows = []

    for annotation in selected_annotations:

        x, y, width, height = annotation["bbox"]

        category_name = category_lookup.get(
            annotation["category_id"],
            "robotic_arm"
        )

        annotated = draw_bounding_box(
            annotated,
            (x, y, x + width, y + height),
            category_name
        )

        annotation_rows.append({

            "Annotation ID": annotation["id"],

            "Category": category_name,

            "X": round(x, 2),

            "Y": round(y, 2),

            "Width": round(width, 2),

            "Height": round(height, 2),

            "Area": round(
                annotation.get("area", width * height),
                2
            )

        })

    left, right = st.columns(2)

    with left:

        st.image(
            original,
            caption="Original Image",
            use_container_width=True
        )

    with right:

        st.image(
            annotated,
            caption="Curated COCO Annotation",
            use_container_width=True
        )

    st.caption(
        "These boxes are curated dataset pseudo-labels, "
        "not predictions from the trained CNN."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Width",
        selected_image["width"]
    )

    c2.metric(
        "Height",
        selected_image["height"]
    )

    c3.metric(
        "Objects",
        len(selected_annotations)
    )

    if annotation_rows:

        st.dataframe(
            pd.DataFrame(annotation_rows),
            use_container_width=True,
            hide_index=True
        )

    with st.expander("Image COCO Metadata"):

        st.json(selected_image)

    with st.expander("Annotation JSON"):

        st.json(selected_annotations)

    show_json_download(
        "Download COCO Annotations",
        data,
        "annotations.json"
    )


# ============================================================
# 6. Training Module
# ============================================================

elif page == "Training":

    st.header("Model Training Dashboard")

    metrics = read_json(METRICS_PATH)

    summary = read_json(SUMMARY_PATH) or {}

    config = read_json(CONFIG_PATH) or {}

    test = read_json(TEST_PATH) or {}

    threshold = read_json(THRESHOLD_PATH) or {}

    if not metrics:

        st.info("Training metrics are not available.")

        st.stop()

    df = pd.DataFrame(metrics).set_index("epoch")

    st.subheader("Best Model Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Completed Epochs",
        summary.get("completed_epochs", len(df))
    )

    c2.metric(
        "Best Epoch",
        summary.get("best_epoch", "N/A")
    )

    c3.metric(
        "Best Validation F1",
        format_metric(
            summary.get("best_validation_object_f1")
        )
    )

    c4.metric(
        "Minimum Validation Loss",
        format_metric(
            df["val_loss"].min()
        )
    )

    if summary.get("early_stopped"):

        st.info(
            "Early stopping was triggered during training."
        )

    st.divider()

    st.subheader("Training and Validation Loss")

    st.line_chart(
        df[["train_loss", "val_loss"]]
    )

    chart_groups = [

        (
            "Object-Level F1 Score",
            ["train_object_f1", "val_object_f1"]
        ),

        (
            "Mean IoU",
            ["train_mean_iou", "val_mean_iou"]
        ),

        (
            "Precision",
            ["train_precision", "val_precision"]
        ),

        (
            "Recall",
            ["train_recall", "val_recall"]
        ),

        (
            "Grid-Cell F1",
            ["train_cell_f1", "val_cell_f1"]
        ),

        (
            "Learning Rate Schedule",
            ["lr"]
        )

    ]

    for index in range(0, len(chart_groups), 2):

        cols = st.columns(2)

        for col, (title, keys) in zip(
            cols,
            chart_groups[index:index + 2]
        ):

            if all(key in df.columns for key in keys):

                with col:

                    st.subheader(title)

                    st.line_chart(df[keys])

    st.divider()

    # --------------------------------------------------------
    # Held-Out Test Evaluation
    # --------------------------------------------------------

    st.header("Held-Out Test Evaluation")

    if test:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Test Images",
            test.get("test_images", "N/A")
        )

        c2.metric(
            "Ground Truth Objects",
            test.get("ground_truth_objects", "N/A")
        )

        c3.metric(
            "Test Loss",
            format_metric(test.get("loss"))
        )

        show_metrics(
            test,
            [
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("Object F1", "object_f1"),
                ("Mean IoU", "mean_iou")
            ]
        )

        show_metrics(
            test,
            [
                ("mAP@50", "map50"),
                ("AP@75", "ap75"),
                ("mAP@50:95", "map50_95")
            ],
            columns=3
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "True Positives",
            test.get("tp", "N/A")
        )

        c2.metric(
            "False Positives",
            test.get("fp", "N/A")
        )

        c3.metric(
            "False Negatives",
            test.get("fn", "N/A")
        )

        st.bar_chart(
            pd.DataFrame({
                "Result": [
                    "True Positives",
                    "False Positives",
                    "False Negatives"
                ],
                "Count": [
                    test.get("tp", 0),
                    test.get("fp", 0),
                    test.get("fn", 0)
                ]
            }).set_index("Result")
        )

        st.caption(
            "Evaluation uses the saved best checkpoint. "
            "Confidence threshold: "
            f"{test.get('confidence_threshold', 0.5)}. "
            "IoU threshold: "
            f"{test.get('iou_threshold', 0.5)}. "
            "NMS threshold: "
            f"{test.get('nms_threshold', 0.4)}."
        )

        st.warning(
            "The test dataset is small. False positives "
            "and limited precise localization remain important "
            "limitations. AP is calculated using a custom "
            "101-point interpolation implementation, "
            "not official COCOeval."
        )

        with st.expander("Complete Test Evaluation"):

            st.json(test)

        show_json_download(
            "Download Test Evaluation",
            test,
            "test_evaluation.json"
        )

    else:

        st.info("Test evaluation report is unavailable.")

    st.divider()

    # --------------------------------------------------------
    # Confidence Threshold Optimization
    # --------------------------------------------------------

    st.header("Confidence Threshold Optimization")

    if threshold:

        best = threshold.get("best_metrics", {})

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Recommended Confidence",
            format_metric(
                threshold.get("recommended_threshold")
            )
        )

        c2.metric(
            "Best Validation F1",
            format_metric(
                best.get("object_f1")
            )
        )

        c3.metric(
            "Validation Images",
            threshold.get("validation_images", "N/A")
        )

        results = threshold.get("all_results", [])

        if results:

            threshold_df = pd.DataFrame(results)

            st.line_chart(
                threshold_df.set_index("threshold")[
                    [
                        "precision",
                        "recall",
                        "object_f1"
                    ]
                ]
            )

            st.dataframe(
                threshold_df[
                    [
                        "threshold",
                        "precision",
                        "recall",
                        "object_f1",
                        "mean_iou",
                        "tp",
                        "fp",
                        "fn"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "The confidence threshold was selected using "
            "validation F1 only. The held-out test dataset "
            "was not used for threshold selection."
        )

        show_json_download(
            "Download Threshold Optimization",
            threshold,
            "threshold_optimization.json"
        )

    else:

        st.info(
            "Threshold optimization report is unavailable."
        )

    st.divider()

    st.subheader("Complete Training History")

    st.dataframe(
        df,
        use_container_width=True
    )

    with st.expander("Training Configuration"):

        st.json(config)

    with st.expander("Complete Training Summary"):

        st.json(summary)

    show_json_download(
        "Download Training Metrics",
        metrics,
        "training_metrics.json"
    )

    st.subheader("TensorBoard Experiment Tracking")

    runs = sorted(
        Path("logs/tensorboard").glob("run_*")
    )

    if runs:

        latest_run = runs[-1].as_posix()

    else:

        latest_run = "logs/tensorboard"

    st.code(
        f"tensorboard --logdir {latest_run}",
        language="powershell"
    )

    st.markdown(
        "[Open TensorBoard](http://localhost:6006)"
    )


# ============================================================
# 7. Object Detection Module
# ============================================================

elif page == "Detection":

    st.header("Robotic Arm Object Detection")

    st.write(
        "Upload an image or select a held-out test image "
        "to run inference using the custom trained CNN."
    )

    config = read_json(CONFIG_PATH) or {}

    threshold_report = read_json(THRESHOLD_PATH) or {}

    default_confidence = float(

        threshold_report.get(

            "recommended_threshold",

            config.get("confidence_threshold", 0.5)

        )

    )

    default_nms = float(
        config.get("nms_threshold", 0.4)
    )

    left, right = st.columns(2)

    with left:

        confidence_threshold = st.slider(

            "Confidence Threshold",

            min_value=0.10,

            max_value=0.95,

            value=float(
                np.clip(default_confidence, 0.10, 0.95)
            ),

            step=0.05

        )

    with right:

        nms_threshold = st.slider(

            "NMS IoU Threshold",

            min_value=0.10,

            max_value=0.90,

            value=float(
                np.clip(default_nms, 0.10, 0.90)
            ),

            step=0.05

        )

    st.caption(
        f"Validation-selected confidence: "
        f"{default_confidence:.2f}. "
        "NMS removes overlapping duplicate predictions."
    )

    input_mode = st.radio(

        "Image Source",

        [
            "Upload Image",
            "Held-Out Test Image"
        ],

        horizontal=True

    )

    original = None

    image_name = None

    selected_annotations = []

    if input_mode == "Upload Image":

        upload = st.file_uploader(

            "Upload Image",

            type=["jpg", "jpeg", "png"]

        )

        if upload is not None:

            try:

                original = ImageOps.exif_transpose(

                    Image.open(upload)

                ).convert("RGB")

                image_name = upload.name

            except Exception as exc:

                st.error(f"Unable to open image: {exc}")

                st.stop()

    else:

        data = read_json(ANNOTATION_PATH) or {}

        split = read_json(SPLIT_PATH) or {}

        test_ids = set(
            split.get("test_ids", [])
        )

        test_images = [

            image

            for image in data.get("images", [])

            if image["id"] in test_ids

        ]

        if not test_images:

            st.warning("No held-out test images found.")

            st.stop()

        image_lookup = {

            image["file_name"]: image

            for image in test_images

        }

        image_name = st.selectbox(

            "Select Held-Out Test Image",

            list(image_lookup.keys())

        )

        selected = image_lookup[image_name]

        path = IMAGE_PATH / image_name

        if not path.exists():

            st.error("Selected test image is missing.")

            st.stop()

        original = Image.open(path).convert("RGB")

        selected_annotations = [

            a

            for a in data.get("annotations", [])

            if a["image_id"] == selected["id"]

        ]

    if not MODEL_PATH.exists():

        st.error("Trained model checkpoint is missing.")

        st.stop()

    if original is not None:

        try:

            model = load_model(

                str(MODEL_PATH),

                MODEL_PATH.stat().st_mtime_ns

            )

        except Exception as exc:

            st.error(
                f"Unable to load trained checkpoint: {exc}"
            )

            st.stop()

        rgb_image = np.asarray(original)

        bgr_image = cv2.cvtColor(

            rgb_image,

            cv2.COLOR_RGB2BGR

        )

        input_tensor = preprocess_image(

            bgr_image

        ).unsqueeze(0)

        width, height = original.size

        with st.spinner("Running model inference..."):

            with torch.inference_mode():

                prediction = model(input_tensor)[0]

                boxes, scores = decode_predictions(

                    prediction,

                    confidence_threshold=confidence_threshold,

                    nms_threshold=nms_threshold

                )

        detected = original.copy()

        detection_rows = []

        for index, (box, score) in enumerate(

            zip(boxes.tolist(), scores.tolist()),

            start=1

        ):

            x1 = max(
                0,
                min(width - 1, int(box[0] * width))
            )

            y1 = max(
                0,
                min(height - 1, int(box[1] * height))
            )

            x2 = max(
                0,
                min(width - 1, int(box[2] * width))
            )

            y2 = max(
                0,
                min(height - 1, int(box[3] * height))
            )

            if x2 <= x1 or y2 <= y1:

                continue

            detected = draw_bounding_box(

                detected,

                (x1, y1, x2, y2),

                f"Robotic Arm {score:.1%}"

            )

            detection_rows.append({

                "Detection ID": index,

                "Category": "robotic_arm",

                "Confidence": round(score, 4),

                "X1": x1,

                "Y1": y1,

                "X2": x2,

                "Y2": y2,

                "Box Width": x2 - x1,

                "Box Height": y2 - y1

            })

        count = len(detection_rows)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Objects",
            count
        )

        c2.metric(
            "Confidence Threshold",
            f"{confidence_threshold:.0%}"
        )

        c3.metric(
            "NMS Threshold",
            f"{nms_threshold:.2f}"
        )

        if count:

            st.success(
                f"{count} robotic arm prediction(s) generated."
            )

        else:

            st.warning(
                "No detection at the selected confidence threshold."
            )

        if input_mode == "Held-Out Test Image":

            annotated = original.copy()

            for annotation in selected_annotations:

                x, y, w, h = annotation["bbox"]

                annotated = draw_bounding_box(

                    annotated,

                    (x, y, x + w, y + h),

                    "Dataset Annotation"

                )

            c1, c2, c3 = st.columns(3)

            with c1:

                st.image(
                    original,
                    caption="Original Test Image",
                    use_container_width=True
                )

            with c2:

                st.image(
                    annotated,
                    caption="Dataset Annotation",
                    use_container_width=True
                )

            with c3:

                st.image(
                    detected,
                    caption="CNN Prediction",
                    use_container_width=True
                )

        else:

            left, right = st.columns(2)

            with left:

                st.image(
                    original,
                    caption="Original Input Image",
                    use_container_width=True
                )

            with right:

                st.image(
                    detected,
                    caption="CNN Detection Result",
                    use_container_width=True
                )

        st.caption(
            "Predicted confidence does not guarantee "
            "that a detection is correct."
        )

        if detection_rows:

            st.subheader("Detection Details")

            st.dataframe(

                pd.DataFrame(detection_rows),

                use_container_width=True,

                hide_index=True

            )

        result = {

            "image_name": image_name,

            "image_source": input_mode,

            "image_width": width,

            "image_height": height,

            "confidence_threshold": confidence_threshold,

            "nms_threshold": nms_threshold,

            "detected_objects": count,

            "detections": detection_rows

        }

        show_json_download(

            "Download Detection Results",

            result,

            "detection_results.json"

        )

        image_buffer = BytesIO()

        detected.save(
            image_buffer,
            format="PNG"
        )

        st.download_button(

            label="Download Detected Image",

            data=image_buffer.getvalue(),

            file_name="detected_robotic_arm.png",

            mime="image/png"

        )


# ============================================================
# 8. AI Dataset Auditor Module
# ============================================================

elif page == "AI Auditor":

    st.header("Agentic RAG Dataset Auditor")

    st.write(
        "Ask natural-language questions about the COCO dataset, "
        "training results, test evaluation and model limitations."
    )

    st.subheader("Example Questions")

    examples = [

        "How many images and annotations are in the dataset?",

        "What is the average bounding box area?",

        "How many bounding boxes have area below 1000 square pixels?",

        "Summarize the training and validation loss across all epochs.",

        "Report the held-out test precision, recall, F1 and mAP, including limitations.",

        "What is the recommended confidence threshold and why?",

        "Explain the training, validation and test dataset split."

    ]

    selected_example = st.selectbox(

        "Select an Example Question",

        ["Custom Question"] + examples

    )

    default_question = (

        ""

        if selected_example == "Custom Question"

        else selected_example

    )

    question = st.text_area(

        "Enter Your Question",

        value=default_question,

        key=f"auditor_{selected_example}",

        height=100

    )

    if not os.getenv("GEMINI_API_KEY"):

        st.warning(
            "GEMINI_API_KEY is not configured. "
            "Set the environment variable before "
            "starting Streamlit to enable live queries."
        )

    if st.button(

        "Ask AI Auditor",

        type="primary"

    ):

        if not question.strip():

            st.warning("Please enter a question.")

        elif not os.getenv("GEMINI_API_KEY"):

            st.error("Gemini API key is required.")

        else:

            try:

                from llm_auditor import Auditor

                with st.spinner(

                    "Retrieving evidence and generating answer..."

                ):

                    if "auditor_instance" not in st.session_state:

                        st.session_state["auditor_instance"] = Auditor()

                    auditor = st.session_state["auditor_instance"]

                    result = auditor.ask(question.strip())

                st.session_state["auditor_result"] = result

                st.session_state["auditor_question"] = question

            except Exception as exc:

                st.session_state.pop(
                    "auditor_result",
                    None
                )

                st.error(
                    f"AI Auditor Error: {exc}"
                )

    if "auditor_result" in st.session_state:

        result = st.session_state["auditor_result"]

        st.divider()

        st.subheader("Question")

        st.write(
            st.session_state.get("auditor_question", "")
        )

        st.subheader("AI Auditor Response")

        st.markdown(

            result.get("answer")

            or "No answer returned."

        )

        st.subheader("Retrieved Evidence")

        st.write(
            result.get("retrieved_chunks", [])
        )

        st.subheader("Agent Tool Execution")

        tools = result.get("tools", [])

        if tools:

            st.success(
                f"{len(tools)} Python tool call(s) executed."
            )

            st.json(tools)

        else:

            st.info(
                "The response was generated using retrieved "
                "project evidence without additional tool calls."
            )

        with st.expander("Complete Auditor Response"):

            st.json(result)

        show_json_download(

            "Download Auditor Response",

            result,

            "auditor_response.json"

        )

    st.divider()

    # --------------------------------------------------------
    # Previously Recorded Actual Demonstrations
    # --------------------------------------------------------

    st.subheader("Recorded Auditor Demonstrations")

    demo = read_json(AUDITOR_DEMO_PATH)

    if demo:

        st.caption(
            "These are previously executed and saved "
            "LLM responses, not live API calls."
        )

        for index, item in enumerate(demo, start=1):

            with st.expander(

                f"Demo {index}: {item.get('question', '')}"

            ):

                st.markdown(
                    item.get("answer") or ""
                )

                st.write("Retrieved Chunks:")

                st.write(
                    item.get("retrieved_chunks", [])
                )

                st.write("Python Tool Execution:")

                st.json(
                    item.get("tools", [])
                )

        show_json_download(

            "Download Recorded Demonstrations",

            demo,

            "auditor_demo.json"

        )

    else:

        st.info(
            "Run python llm_auditor.py to generate demo results."
        )


# ============================================================
# 9. Footer
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Industrial Robotic Arm Detection & AI Dataset Auditor"
)