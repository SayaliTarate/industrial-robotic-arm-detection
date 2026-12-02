# Industrial Robotic Arm Detection & AI Dataset Auditor

## 1. Project Overview

This project implements an end-to-end AI/ML pipeline for industrial robotic arm detection and intelligent dataset auditing.

The system integrates automated image collection, zero-shot object annotation, COCO dataset preparation, a custom PyTorch convolutional neural network, model evaluation, experiment tracking, and an agentic Retrieval-Augmented Generation (RAG) system.

An interactive Streamlit dashboard provides access to dataset visualization, training performance, object detection, and natural-language dataset auditing.

## 2. Project Objectives

- Automatically collect high-resolution industrial robotic arm images.
- Generate bounding box annotations using a zero-shot detection model.
- Prepare and validate a COCO-format dataset.
- Implement OpenCV-based preprocessing and geometric augmentation.
- Train a custom CNN without using a pretrained backbone.
- Evaluate object detection performance on a held-out test dataset.
- Track training experiments using TensorBoard.
- Implement a RAG-based AI auditor with Python tool calling.
- Provide an interactive interface for demonstrating the complete pipeline.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Automated Collection | Playwright |
| Image Source | Wikimedia Commons |
| Zero-Shot Annotation | Grounding DINO |
| Dataset Format | COCO JSON |
| Image Processing | OpenCV, Pillow |
| Deep Learning | PyTorch, Torchvision |
| Schema Validation | JSON Schema, pycocotools |
| Experiment Tracking | TensorBoard |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Store | NumPy |
| LLM | Google Gemini |
| LLM Integration | OpenAI-compatible API |
| User Interface | Streamlit |
| Data Analysis | NumPy, Pandas |
| Version Control | Git and GitHub |

## 4. System Architecture

```mermaid
flowchart TD
    A[Wikimedia Commons] --> B[Playwright Image Collection]
    B --> C[Grounding DINO Annotation]
    C --> D[COCO JSON Dataset]
    D --> E[Manual Dataset Review]
    E --> F[OpenCV Preprocessing]
    F --> G[PyTorch Dataset and DataLoader]
    G --> H[Custom Residual CNN]
    H --> I[Model Training]
    I --> J[Best Model Checkpoint]
    I --> K[TensorBoard and Training Logs]
    J --> L[Held-out Test Evaluation]
    D --> M[RAG Document Chunking]
    K --> M
    L --> M
    M --> N[MiniLM Embeddings]
    N --> O[NumPy Vector Store]
    O --> P[Gemini AI Auditor]
    P --> Q[Python Tool Calling]
    J --> R[Streamlit Dashboard]
    K --> R
    L --> R
    P --> R
```

## 5. Project Structure

```text
robot_arm_project/
│
├── collect_and_annotate.py
├── preview_annotations.py
├── clean_dataset.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── app.py
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── images/
│   ├── annotations.json
│   └── sources.json
│
├── models/
│   └── best.pth
│
└── logs/
    ├── dataset_validation.json
    ├── dataset_split.json
    ├── training_config.json
    ├── training_metrics.json
    ├── training_summary.json
    ├── test_evaluation.json
    ├── auditor_demo.json
    └── tensorboard/
```

The threshold optimization report is also available if the optional validation-only threshold analysis has been executed.

## 6. Phase 1 - Automated Dataset Engineering

### 6.1 Automated Image Collection

The collection pipeline uses Playwright browser-associated HTTP requests to retrieve industrial robotic arm images from Wikimedia Commons.

Image categories include:

- Industrial robots
- Welding robots
- KUKA robots
- ABB robots
- FANUC robots
- Robot arms

The collection pipeline implements:

- Automated category traversal
- Image format filtering
- Minimum image dimension filtering
- Exact duplicate filtering using SHA-256 pixel hashes
- HTTP retry handling
- Request delays
- Source URL and licensing metadata preservation

The minimum accepted image side is 480 pixels.

A total of 200 raw images were collected during the experiment.

### 6.2 Zero-Shot Annotation

Grounding DINO is used to automatically identify industrial robotic arms without training an additional annotation model.

Model:

`IDEA-Research/grounding-dino-tiny`

Detection prompt:

`articulated robotic arm.`

Configuration:

- Text threshold: 0.35
- Box threshold: 0.45
- Annotation NMS threshold: 0.50

The annotation model generates bounding boxes, confidence scores, and object locations.

Grounding DINO is used only for dataset annotation. It is not used as the backbone of the custom CNN.

### 6.3 COCO Dataset Preparation

Annotations are stored using the COCO object detection format.

The dataset contains:

- Image IDs
- Image filenames
- Image dimensions
- Annotation IDs
- Category IDs
- Bounding box coordinates
- Bounding box areas
- Crowd indicators

Bounding boxes follow the COCO convention:

`[x, y, width, height]`

The dataset contains one object category:

`robotic_arm`

The validation pipeline checks:

- Required JSON fields
- Data types
- Unique image IDs
- Unique annotation IDs
- Unique category IDs
- Valid image and category references
- Positive bounding box dimensions
- Bounding box boundaries
- Bounding box area consistency
- COCO indexing compatibility

This project generates bounding boxes rather than segmentation masks.

### 6.4 Dataset Cleaning

Automatically generated annotations were visually reviewed using annotation preview images.

Suspicious or incorrect annotation previews were excluded during dataset cleaning.

Observed dataset statistics:

| Metric | Count |
|---|---:|
| Raw Images Collected | 200 |
| Images With Automatic Detections | 111 |
| Initial Bounding Boxes | 113 |
| Final Curated Images | 89 |
| Final Bounding Boxes | 89 |
| Object Categories | 1 |

The final annotations are curated pseudo-labels and are not equivalent to professionally verified ground truth.

### 6.5 OpenCV Preprocessing

The preprocessing pipeline performs:

- Image resizing to 224 x 224
- BGR to RGB conversion
- Pixel normalization to the range [0, 1]
- Tensor conversion
- Affine rotation
- Random scaling
- Random translation
- Horizontal flipping
- Brightness and contrast adjustment

Bounding box coordinates are transformed using the same affine transformation as the image.

All four bounding box corners are transformed before calculating the updated enclosing box.

Bounding boxes are clipped to image boundaries, and low-visibility boxes are filtered.

Data augmentation is applied only to training images.

### 6.6 Dataset Validation Results

The dataset validation script reported:

- Total annotations: 89
- Encoded objects: 89
- Augmented objects: 89
- Images without objects: 0
- Grid collisions: 0
- Horizontal flip test: PASSED
- Translation test: PASSED
- Tensor validation: PASSED
- Geometry validation: PASSED

The validation report is stored in:

`logs/dataset_validation.json`

## 7. Phase 2 - Custom Deep Learning Model

### 7.1 Dataset and DataLoader

A custom PyTorch Dataset class loads COCO images and annotations.

The Dataset implementation handles:

- Image loading
- Annotation retrieval
- Preprocessing
- Training augmentation
- Grid-based target encoding
- Tensor conversion

PyTorch DataLoader provides batch loading and training data shuffling.

### 7.2 Dataset Splitting

The curated dataset is divided into three non-overlapping image ID subsets.

| Dataset | Images |
|---|---:|
| Training | 63 |
| Validation | 13 |
| Held-out Test | 13 |
| Total | 89 |

Random seed: 42

The dataset split is approximately 70:15:15.

Image ID overlap check: PASSED.

The test subset is excluded from optimization and checkpoint selection during the final training run.

However, earlier development experiments used the same curated image pool, so this is not a completely untouched external benchmark.

### 7.3 Custom CNN Architecture

The model is implemented from scratch using PyTorch.

No pretrained CNN backbone is used.

| Layer | Output Shape |
|---|---|
| Input | 3 x 224 x 224 |
| Convolution Block 1 | 16 x 112 x 112 |
| Convolution Block 2 | 32 x 56 x 56 |
| Convolution Block 3 | 64 x 28 x 28 |
| Convolution Block 4 | 128 x 14 x 14 |
| Convolution Block 5 | 256 x 7 x 7 |
| Residual Block | 256 x 7 x 7 |
| Detection Head | 5 x 7 x 7 |

Total model parameters:

1,869,717

### 7.4 Architecture Design Justification

#### Network Depth

Five convolution blocks progressively extract low-level and high-level visual features while reducing spatial dimensions.

The number of channels increases from 16 to 256 to support richer feature representations.

#### Kernel Size

3 x 3 convolution kernels are used to capture local visual patterns, edges, shapes, and object structures while controlling computational complexity.

#### Residual Connection

A residual block uses an identity skip connection to support gradient flow and improve feature learning.

#### Detection Head

The detection head uses a 3 x 3 convolution followed by a 1 x 1 convolution to generate five values for each grid cell.

The five predicted values represent:

- Objectness confidence
- Center X offset
- Center Y offset
- Bounding box width
- Bounding box height

The model uses a 7 x 7 detection grid.

If multiple object centers occupy the same grid cell, the larger bounding box is retained.

This is a limitation for crowded scenes.

### 7.5 Custom Loss Function

The custom detection loss combines:

- Positive objectness Binary Cross-Entropy
- Negative objectness Binary Cross-Entropy
- Smooth L1 bounding box regression loss

Loss formula:

`Total Loss = Positive BCE + 0.5 * Negative BCE + 5.0 * Box Loss`

Positive and negative objectness losses are normalized separately to address grid-cell imbalance.

Bounding box regression loss is calculated only for positive object cells.

### 7.6 Training Configuration

| Parameter | Value |
|---|---|
| Maximum Epochs | 30 |
| Batch Size | 8 |
| Initial Learning Rate | 0.001 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Scheduler | ReduceLROnPlateau |
| Scheduler Patience | 3 |
| Scheduler Factor | 0.5 |
| Early Stopping Patience | 8 |
| Gradient Clipping | 5.0 |
| Confidence Threshold | 0.5 |
| IoU Threshold | 0.5 |
| NMS Threshold | 0.4 |
| Random Seed | 42 |
| Training Device | CPU |

The training loop is implemented manually using forward propagation, loss calculation, backpropagation, optimizer updates, and validation.

The best model is selected using validation object-level F1, with validation loss as the tie-breaker.

Early stopping is monitored using validation loss.

### 7.7 Model Sanity Test

Before final training, a four-image overfitting sanity test was performed to verify that the architecture and loss function could learn bounding box targets.

Results after 100 optimization steps:

| Metric | Value |
|---|---:|
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1 Score | 1.0000 |
| Mean IoU | 0.9711 |
| Training Loss | 0.0113 |
| Evaluation Loss | 0.0122 |

These results demonstrate learning capacity on the same four images.

They do not represent generalization accuracy on unseen images.

### 7.8 Final Training Results

| Metric | Result |
|---|---:|
| Completed Epochs | 17 |
| Best Checkpoint Epoch | 3 |
| Best Validation F1 | 0.2609 |
| Minimum Validation Loss | 0.5921 |
| Minimum Validation Loss Epoch | 9 |
| Initial Training Loss | 0.9009 |
| Final Training Loss | 0.3199 |
| Final Learning Rate | 0.00025 |

Early stopping was triggered at epoch 17.

The learning rate scheduler successfully reduced the learning rate during training.

The best checkpoint was saved to:

`models/best.pth`

### 7.9 Held-Out Test Evaluation

The best checkpoint was evaluated on 13 held-out test images containing 13 annotated robotic arms.

Evaluation configuration:

- Confidence threshold: 0.5
- IoU threshold: 0.5
- NMS threshold: 0.4

| Metric | Result |
|---|---:|
| Test Images | 13 |
| Ground Truth Objects | 13 |
| Test Loss | 0.6609 |
| Precision | 0.3333 |
| Recall | 0.7692 |
| F1 Score | 0.4651 |
| Mean Best-Box IoU | 0.5306 |
| mAP@50 | 0.5297 |
| AP@75 | 0.0132 |
| mAP@50:95 | 0.1201 |
| True Positives | 10 |
| False Positives | 20 |
| False Negatives | 3 |

The model correctly matched 10 of the 13 annotated objects at IoU 0.5.

However, the number of false positives indicates that precision requires further improvement.

Average Precision is calculated using a custom 101-point interpolation implementation.

Since the dataset contains one category, AP@50 and single-class mAP@50 are equivalent.

The reported metrics are not official COCOeval results.

### 7.10 Experiment Tracking

TensorBoard records:

- Training loss
- Validation loss
- Training precision
- Validation precision
- Training recall
- Validation recall
- Object-level F1
- Cell-level F1
- Mean IoU
- Learning rate
- Augmented image samples
- Final test metrics

Augmented image samples are logged during each completed epoch.

Training reports are stored in:

- `logs/training_config.json`
- `logs/training_metrics.json`
- `logs/training_summary.json`
- `logs/dataset_split.json`
- `logs/test_evaluation.json`

## 8. Phase 3 - Agentic RAG Dataset Auditor

### 8.1 Document Ingestion

The AI auditor ingests:

- COCO image records
- COCO annotations
- Category information
- Training metrics
- Training summary
- Test evaluation results
- Dataset split information
- Dataset validation reports
- Threshold optimization reports, when available

### 8.2 Document Chunking

Dataset records are divided into smaller document chunks.

Training records and evaluation report fields are converted into searchable text chunks.

### 8.3 Embedding Generation

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

Document chunks are converted into normalized numerical embeddings.

### 8.4 Vector Store

The embeddings are stored in an in-memory NumPy vector store.

Cosine similarity is used to retrieve the five most relevant chunks for each user question.

### 8.5 LLM Integration

Google Gemini is integrated through its OpenAI-compatible API.

The language model receives retrieved evidence and available evaluation reports before generating a response.

The system prompt instructs the model to avoid inventing values and distinguish training, validation, and test results.

### 8.6 Agentic Python Tool Calling

The auditor provides two Python tools.

#### Tool 1 - area_stats

Calculates:

- Total bounding box count
- Mean bounding box area
- Minimum bounding box area
- Maximum bounding box area
- Number of bounding boxes below a specified threshold

#### Tool 2 - dataset_counts

Calculates:

- Total images
- Total annotations
- Category-wise object counts
- Unannotated image counts

The LLM can select and invoke these tools when exact numerical calculations are required.

Tool arguments and results are recorded in the demonstration output.

### 8.7 Demonstration Queries

1. How many bounding boxes have area below 1000 square pixels?

2. What are the exact image and class counts?

3. Summarize the training and validation loss across all epochs.

4. Report the held-out test precision, recall, F1 and mAP, including limitations.

An earlier auditor execution confirmed:

- Total images: 89
- Total annotations: 89
- Robotic arm category count: 89
- Bounding boxes below 1000 square pixels: 0

Run the final auditor to generate updated demonstration results.

Actual LLM responses and tool traces are stored in:

`logs/auditor_demo.json`

## 9. Streamlit Dashboard

The application contains four modules.

### Dataset

Displays dataset statistics, source images, bounding box annotations, and dataset validation information.

### Training

Displays training and validation performance, learning curves, model configuration, and checkpoint information.

### Detection

Allows users to upload an image and run inference using the custom trained CNN.

The module supports confidence filtering and Non-Maximum Suppression.

### AI Auditor

Allows users to ask natural-language questions about the dataset and model training.

The interface displays AI-generated responses and Python tool execution results.

## 10. Installation and Setup

Python 3.11 is recommended.

Open Windows PowerShell in the project directory.

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

python -m playwright install chromium
```

The exact observed environment versions are recorded in:

`requirements-lock.txt`

The lock file reflects the Windows development environment and is not a verified cross-platform lock.

## 11. Configure Gemini API

Set the API key using an environment variable.

```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"

$env:AUDITOR_MODEL="gemini-3.5-flash-lite"
```

Use an available Gemini model supporting function calling if the default model is unavailable.

Never commit API keys or other credentials to GitHub.

## 12. Run Existing Trained Project

If the curated dataset and trained checkpoint are already available, collection and training do not need to be repeated.

Validate the dataset:

```powershell
python dataset.py
```

Run the AI auditor:

```powershell
python llm_auditor.py
```

Start the Streamlit application:

```powershell
python -m streamlit run app.py --server.fileWatcherType none
```

Open:

`http://localhost:8501`

## 13. Run TensorBoard

Open a separate terminal with the virtual environment activated.

```powershell
tensorboard --logdir logs/tensorboard/run_20261202_234314
```

Open:

`http://localhost:6006`

## 14. Reproduce the Complete Pipeline

Use a separate clean working copy when reproducing collection and training to avoid overwriting the existing curated dataset and checkpoints.

### Step 1 - Configure Wikimedia Contact

```powershell
$env:WIKIMEDIA_CONTACT="YOUR_CONTACT_EMAIL"
```

### Step 2 - Collect Images

```powershell
python collect_and_annotate.py --limit 200 --collect-only
```

### Step 3 - Generate Annotations

```powershell
python collect_and_annotate.py --annotate-only
```

### Step 4 - Generate Annotation Previews

```powershell
python preview_annotations.py
```

Review annotation previews manually.

Move rejected previews into:

`data/rejected_preview/`

### Step 5 - Clean Dataset

```powershell
python clean_dataset.py
```

### Step 6 - Validate Dataset

```powershell
python dataset.py
```

### Step 7 - Train Custom CNN

```powershell
python train.py --epochs 30 --batch-size 8 --lr 0.001 --patience 8 --confidence 0.5 --seed 42
```

### Step 8 - Execute AI Auditor

```powershell
python llm_auditor.py
```

### Step 9 - Launch Dashboard

```powershell
python -m streamlit run app.py --server.fileWatcherType none
```

Internet access is required for image collection, initial model weight downloads, embedding model downloads, and LLM API requests.

Collection results may vary depending on source availability and manual annotation review.

## 15. Limitations

- The final curated dataset contains only 89 images.
- The dataset contains a single object category.
- Images without robotic arms are not included in the final dataset.
- Automatically generated pseudo-labels may contain annotation errors.
- Exact duplicate filtering does not guarantee removal of visually similar images.
- The 7 x 7 grid limits detection of multiple nearby objects.
- The held-out test dataset contains only 13 images.
- Earlier development experiments used the same curated image pool.
- The model produces false positive detections.
- AP@75 indicates limited precise bounding box localization.
- The model is an educational prototype rather than a production-ready detector.
- Average Precision uses a custom implementation rather than official COCOeval.
- The Playwright collector uses browser-associated API requests rather than DOM-based extraction.
- The COCO schema validates detection records and geometry rather than every optional COCO extension.
- The RAG system depends on external LLM API availability.

## 16. Future Improvements

- Expand the curated dataset.
- Include negative background images.
- Improve annotation quality through manual verification.
- Detect and remove near-duplicate images.
- Improve grid resolution and localization.
- Optimize confidence and NMS thresholds using validation data.
- Evaluate using official COCOeval.
- Evaluate on an untouched external dataset.
- Improve precision and reduce false positive detections.
- Extend detection to multiple industrial object categories.
- Introduce persistent vector database storage.

## 17. Data Sources and Licensing

Images are collected from Wikimedia Commons.

Source URLs, original image pages, and available licensing metadata are recorded in:

`data/sources.json`

Each image retains its respective source licensing requirements.

Review attribution and redistribution permissions before sharing images, including through a private repository.

## 18. Conclusion

This project demonstrates an integrated AI/ML workflow combining automated dataset engineering, zero-shot annotation, custom deep learning, model evaluation, experiment tracking, and agentic RAG.

The implemented pipeline supports reproducible training, quantitative evaluation, interactive object detection, and natural-language dataset auditing.

The observed results demonstrate functional model learning and object detection while identifying limitations in dataset size, precision, and localization accuracy.

## 19. Submission

The project is intended for submission through a private GitHub repository.

The submission should include:

- Source code
- Dependency configuration
- Project documentation
- Curated dataset annotations
- Permitted dataset images with attribution
- Best trained checkpoint
- Actual training and evaluation logs
- TensorBoard experiment files
- AI auditor demonstration results

Credentials, virtual environments, and confidential assignment documents must not be committed.

Reviewer access and final application execution should be verified before submission.