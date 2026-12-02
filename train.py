import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.ops import nms, box_iou

from dataset import RobotDataset, GRID, SIZE


# ============================================================
# 1. Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. Residual Block
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        return self.relu(x + self.block(x))


# ============================================================
# 3. Custom CNN Architecture
# ============================================================

class RobotCNN(nn.Module):

    def __init__(self):

        super().__init__()

        layers = []
        in_channels = 3

        for out_channels in [16, 32, 64, 128, 256]:

            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            ])

            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.residual = ResidualBlock(256)

        self.detection_head = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 5, kernel_size=1)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.residual(x)

        return self.detection_head(x)


# ============================================================
# 4. Custom Balanced Detection Loss
# ============================================================

def loss_fn(pred, target):

    mask = target[:, 0]

    positive = mask > 0.5
    negative = ~positive

    obj_loss = nn.functional.binary_cross_entropy_with_logits(
        pred[:, 0],
        mask,
        reduction='none'
    )

    positive_loss = (
        (obj_loss * positive).sum()
        / positive.sum().clamp(min=1)
    )

    negative_loss = (
        (obj_loss * negative).sum()
        / negative.sum().clamp(min=1)
    )

    box_loss = nn.functional.smooth_l1_loss(
        pred[:, 1:].sigmoid(),
        target[:, 1:],
        reduction='none'
    )

    box_loss = (
        (box_loss * mask[:, None]).sum()
        / (mask.sum().clamp(min=1) * 4)
    )

    return (
        positive_loss
        + 0.5 * negative_loss
        + 5.0 * box_loss
    )


# ============================================================
# 5. Intersection over Union
# ============================================================

def calculate_iou(box1, box2):

    x1 = torch.maximum(box1[..., 0], box2[..., 0])
    y1 = torch.maximum(box1[..., 1], box2[..., 1])

    x2 = torch.minimum(box1[..., 2], box2[..., 2])
    y2 = torch.minimum(box1[..., 3], box2[..., 3])

    intersection = (
        (x2 - x1).clamp(min=0)
        * (y2 - y1).clamp(min=0)
    )

    area1 = (
        (box1[..., 2] - box1[..., 0]).clamp(min=0)
        * (box1[..., 3] - box1[..., 1]).clamp(min=0)
    )

    area2 = (
        (box2[..., 2] - box2[..., 0]).clamp(min=0)
        * (box2[..., 3] - box2[..., 1]).clamp(min=0)
    )

    union = area1 + area2 - intersection

    return intersection / union.clamp(min=1e-6)


# ============================================================
# 6. Decode Grid Bounding Boxes
# ============================================================

def decode_boxes(values):

    device = values.device

    gy, gx = torch.meshgrid(
        torch.arange(GRID, device=device),
        torch.arange(GRID, device=device),
        indexing='ij'
    )

    cx = (gx + values[:, 1]) / GRID
    cy = (gy + values[:, 2]) / GRID

    bw = values[:, 3]
    bh = values[:, 4]

    boxes = torch.stack([
        cx - bw / 2,
        cy - bh / 2,
        cx + bw / 2,
        cy + bh / 2
    ], dim=-1)

    return boxes.clamp(0, 1)


# ============================================================
# 7. Prediction Filtering and NMS
# ============================================================

@torch.no_grad()
def decode_predictions(
    prediction,
    confidence_threshold=0.5,
    nms_threshold=0.4
):

    values = prediction.detach().sigmoid().unsqueeze(0)

    boxes = decode_boxes(values)[0]
    scores = values[0, 0]

    selected = scores >= confidence_threshold

    boxes = boxes[selected]
    scores = scores[selected]

    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )

    boxes = boxes[valid]
    scores = scores[valid]

    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores

    keep = nms(boxes, scores, nms_threshold)

    return boxes[keep], scores[keep]


# ============================================================
# 8. Object-Level Detection Metrics
# ============================================================

@torch.no_grad()
def calculate_detection_metrics(
    pred,
    target,
    confidence_threshold=0.5,
    iou_threshold=0.5,
    nms_threshold=0.4
):

    tp = 0
    fp = 0
    fn = 0

    iou_sum = 0.0
    object_count = 0

    actual_boxes = decode_boxes(target)

    for index in range(len(pred)):

        predicted_boxes, scores = decode_predictions(
            pred[index],
            confidence_threshold,
            nms_threshold
        )

        ground_truth = actual_boxes[index][
            target[index, 0] > 0.5
        ]

        object_count += len(ground_truth)

        if len(predicted_boxes) == 0:

            fn += len(ground_truth)
            continue

        if len(ground_truth) == 0:

            fp += len(predicted_boxes)
            continue

        iou_matrix = box_iou(
            predicted_boxes,
            ground_truth
        )

        iou_sum += float(
            iou_matrix.max(dim=0).values.sum().item()
        )

        order = scores.argsort(descending=True)

        matched = set()

        for prediction_index in order.tolist():

            available = [
                gt_index
                for gt_index in range(len(ground_truth))
                if gt_index not in matched
            ]

            if not available:

                fp += 1
                continue

            available_ious = iou_matrix[
                prediction_index,
                available
            ]

            best_iou, best_index = available_ious.max(dim=0)

            if best_iou.item() >= iou_threshold:

                matched.add(
                    available[best_index.item()]
                )

                tp += 1

            else:

                fp += 1

        fn += len(ground_truth) - len(matched)

    return tp, fp, fn, iou_sum, object_count


# ============================================================
# 9. Precision, Recall and F1
# ============================================================

def calculate_scores(tp, fp, fn):

    precision = tp / max(1, tp + fp)

    recall = tp / max(1, tp + fn)

    f1 = (
        2 * precision * recall
        / max(1e-8, precision + recall)
    )

    return precision, recall, f1


# ============================================================
# 10. Single Epoch Training / Validation
# ============================================================

def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    confidence_threshold=0.5
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    sample_count = 0

    cell_tp = 0
    cell_fp = 0
    cell_fn = 0

    object_tp = 0
    object_fp = 0
    object_fn = 0

    total_iou = 0.0
    total_objects = 0

    with torch.set_grad_enabled(training):

        for images, targets in loader:

            images = images.to(device)
            targets = targets.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(images)

            loss = loss_fn(predictions, targets)

            if not torch.isfinite(loss):

                raise RuntimeError(
                    'Non-finite loss detected.'
                )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

            total_loss += loss.item() * len(images)
            sample_count += len(images)

            predicted_cells = (
                predictions[:, 0].detach().sigmoid()
                >= confidence_threshold
            )

            actual_cells = targets[:, 0] > 0.5

            cell_tp += int(
                (predicted_cells & actual_cells).sum().item()
            )

            cell_fp += int(
                (predicted_cells & ~actual_cells).sum().item()
            )

            cell_fn += int(
                (~predicted_cells & actual_cells).sum().item()
            )

            tp, fp, fn, iou_sum, object_count = (
                calculate_detection_metrics(
                    predictions,
                    targets,
                    confidence_threshold=confidence_threshold
                )
            )

            object_tp += tp
            object_fp += fp
            object_fn += fn

            total_iou += iou_sum
            total_objects += object_count

    _, _, cell_f1 = calculate_scores(
        cell_tp,
        cell_fp,
        cell_fn
    )

    precision, recall, object_f1 = calculate_scores(
        object_tp,
        object_fp,
        object_fn
    )

    return {
        'loss': total_loss / max(1, sample_count),
        'cell_f1': cell_f1,
        'precision': precision,
        'recall': recall,
        'object_f1': object_f1,
        'mean_iou': total_iou / max(1, total_objects),
        'tp': object_tp,
        'fp': object_fp,
        'fn': object_fn
    }


# ============================================================
# 11. Independent Dataset Split
# ============================================================

def create_dataset_split(seed=42):

    base = RobotDataset(augment=False)

    ids = sorted([
        image['id']
        for image in base.images
    ])

    if len(ids) < 7:

        raise ValueError(
            'At least seven images are required.'
        )

    rng = random.Random(seed)

    rng.shuffle(ids)

    val_count = max(1, int(len(ids) * 0.15))

    test_count = max(1, int(len(ids) * 0.15))

    train_count = len(ids) - val_count - test_count

    train_ids = ids[:train_count]

    val_ids = ids[
        train_count:train_count + val_count
    ]

    test_ids = ids[
        train_count + val_count:
    ]

    # Check overlapping image IDs

    assert not set(train_ids).intersection(val_ids)

    assert not set(train_ids).intersection(test_ids)

    assert not set(val_ids).intersection(test_ids)

    assert (
        set(train_ids)
        | set(val_ids)
        | set(test_ids)
    ) == set(ids)

    return train_ids, val_ids, test_ids


# ============================================================
# 12. Average Precision Calculation
# ============================================================

def calculate_average_precision(
    predictions,
    ground_truth,
    iou_threshold=0.5
):

    total_objects = sum(
        len(boxes)
        for boxes in ground_truth.values()
    )

    if total_objects == 0:
        return 0.0

    predictions = sorted(
        predictions,
        key=lambda item: item['score'],
        reverse=True
    )

    matched = {
        image_id: set()
        for image_id in ground_truth
    }

    true_positives = []
    false_positives = []

    for prediction in predictions:

        image_id = prediction['image_id']

        predicted_box = prediction['box']

        actual_boxes = ground_truth[image_id]

        if len(actual_boxes) == 0:

            true_positives.append(0)
            false_positives.append(1)

            continue

        ious = box_iou(
            predicted_box.reshape(1, 4),
            actual_boxes
        )[0]

        best_iou, best_index = ious.max(dim=0)

        best_index = best_index.item()

        if (
            best_iou.item() >= iou_threshold
            and best_index not in matched[image_id]
        ):

            matched[image_id].add(best_index)

            true_positives.append(1)
            false_positives.append(0)

        else:

            true_positives.append(0)
            false_positives.append(1)

    if not true_positives:
        return 0.0

    tp = np.cumsum(true_positives)

    fp = np.cumsum(false_positives)

    recall = tp / total_objects

    precision = tp / np.maximum(
        tp + fp,
        1e-8
    )

    # 101-point interpolated Average Precision

    interpolated_precision = []

    for recall_threshold in np.linspace(0, 1, 101):

        valid = precision[
            recall >= recall_threshold
        ]

        interpolated_precision.append(
            float(valid.max()) if len(valid) else 0.0
        )

    return float(
        np.mean(interpolated_precision)
    )


# ============================================================
# 13. Evaluate Independent Test Dataset
# ============================================================

@torch.no_grad()
def evaluate_test_dataset(
    model,
    loader,
    device,
    confidence_threshold=0.5
):

    model.eval()

    metrics = run_epoch(
        model,
        loader,
        device,
        optimizer=None,
        confidence_threshold=confidence_threshold
    )

    all_predictions = []

    all_ground_truth = {}

    image_index = 0

    for images, targets in loader:

        images = images.to(device)

        targets = targets.to(device)

        outputs = model(images)

        actual_boxes = decode_boxes(targets)

        for index in range(len(images)):

            image_id = image_index

            ground_truth = actual_boxes[index][
                targets[index, 0] > 0.5
            ].cpu()

            all_ground_truth[image_id] = ground_truth

            # Keep all valid scores for AP ranking.
            # AP is not restricted to the UI confidence threshold.

            boxes, scores = decode_predictions(
                outputs[index],
                confidence_threshold=0.0,
                nms_threshold=0.4
            )

            for box, score in zip(
                boxes.cpu(),
                scores.cpu()
            ):

                all_predictions.append({
                    'image_id': image_id,
                    'box': box,
                    'score': float(score.item())
                })

            image_index += 1

    ap50 = calculate_average_precision(
        all_predictions,
        all_ground_truth,
        iou_threshold=0.5
    )

    ap75 = calculate_average_precision(
        all_predictions,
        all_ground_truth,
        iou_threshold=0.75
    )

    ap_values = []

    for threshold in np.linspace(0.5, 0.95, 10):

        ap_values.append(
            calculate_average_precision(
                all_predictions,
                all_ground_truth,
                iou_threshold=float(threshold)
            )
        )

    metrics['ap50'] = ap50

    metrics['map50'] = ap50

    metrics['ap75'] = ap75

    metrics['map50_95'] = float(
        np.mean(ap_values)
    )

    metrics['test_images'] = image_index

    metrics['ground_truth_objects'] = sum(
        len(boxes)
        for boxes in all_ground_truth.values()
    )

    metrics['confidence_threshold'] = confidence_threshold

    metrics['iou_threshold'] = 0.5

    metrics['nms_threshold'] = 0.4

    metrics['ap_method'] = (
        'Single-class 101-point interpolated AP'
    )

    return metrics


# ============================================================
# 14. JSON Report Helper
# ============================================================

def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(data, indent=2),
        encoding='utf-8'
    )


# ============================================================
# 15. Main Training Function
# ============================================================

def train(
    epochs=30,
    batch_size=8,
    learning_rate=0.001,
    patience=8,
    confidence_threshold=0.5,
    seed=42
):

    if epochs < 1 or batch_size < 1 or patience < 1:

        raise ValueError(
            'Epochs, batch size and patience must be positive.'
        )

    if learning_rate <= 0:

        raise ValueError(
            'Learning rate must be positive.'
        )

    if not 0 < confidence_threshold < 1:

        raise ValueError(
            'Confidence threshold must be between 0 and 1.'
        )

    set_seed(seed)

    # --------------------------------------------------------
    # Dataset Split
    # --------------------------------------------------------

    train_ids, val_ids, test_ids = (
        create_dataset_split(seed)
    )

    train_dataset = RobotDataset(
        augment=True,
        ids=train_ids
    )

    val_dataset = RobotDataset(
        augment=False,
        ids=val_ids
    )

    test_dataset = RobotDataset(
        augment=False,
        ids=test_ids
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------------
    # Device and Model
    # --------------------------------------------------------

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    model = RobotCNN().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=3,
        factor=0.5,
        min_lr=0.000001
    )

    # --------------------------------------------------------
    # Output Directories
    # --------------------------------------------------------

    Path('models').mkdir(exist_ok=True)

    Path('logs').mkdir(exist_ok=True)

    run_name = datetime.now().strftime(
        'run_%Y%m%d_%H%M%S'
    )

    run_dir = Path('logs/tensorboard') / run_name

    writer = SummaryWriter(str(run_dir))

    history = []

    best_f1 = -1.0

    best_checkpoint_loss = float('inf')

    best_val_loss = float('inf')

    best_epoch = 0

    stale = 0

    early_stopped = False

    total_images = (
        len(train_ids)
        + len(val_ids)
        + len(test_ids)
    )

    # --------------------------------------------------------
    # Save Dataset Split
    # --------------------------------------------------------

    split_report = {
        'seed': seed,
        'total_images': total_images,
        'training_images': len(train_ids),
        'validation_images': len(val_ids),
        'test_images': len(test_ids),
        'train_ids': train_ids,
        'val_ids': val_ids,
        'test_ids': test_ids,
        'image_id_overlap_check': 'PASSED'
    }

    save_json(
        'logs/dataset_split.json',
        split_report
    )

    # --------------------------------------------------------
    # Save Training Configuration
    # --------------------------------------------------------

    config = {
        'architecture': 'Custom Residual RobotCNN',
        'pretrained_backbone': False,
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'optimizer': 'AdamW',
        'weight_decay': 0.0001,
        'scheduler': 'ReduceLROnPlateau',
        'scheduler_patience': 3,
        'scheduler_factor': 0.5,
        'early_stopping_patience': patience,
        'confidence_threshold': confidence_threshold,
        'iou_threshold': 0.5,
        'nms_threshold': 0.4,
        'seed': seed,
        'device': str(device),
        'image_size': SIZE,
        'grid_size': GRID,
        'training_images': len(train_ids),
        'validation_images': len(val_ids),
        'test_images': len(test_ids),
        'total_parameters': sum(
            p.numel()
            for p in model.parameters()
        ),
        'tensorboard_run': str(run_dir)
    }

    save_json(
        'logs/training_config.json',
        config
    )

    # --------------------------------------------------------
    # Training Information
    # --------------------------------------------------------

    print('\n' + '=' * 60)

    print('ROBOTIC ARM DETECTION TRAINING')

    print('=' * 60)

    print('Device:', device)

    print('Total Images:', total_images)

    print('Training Images:', len(train_ids))

    print('Validation Images:', len(val_ids))

    print('Independent Test Images:', len(test_ids))

    print('Image ID Overlap Check: PASSED')

    print('Maximum Epochs:', epochs)

    print('Batch Size:', batch_size)

    print('Learning Rate:', learning_rate)

    print('Model Parameters:', config['total_parameters'])

    print('TensorBoard Run:', run_dir)

    print('=' * 60 + '\n')

    # --------------------------------------------------------
    # Manual Training Loop
    # --------------------------------------------------------

    try:

        for epoch in range(1, epochs + 1):

            current_lr = optimizer.param_groups[0]['lr']

            train_metrics = run_epoch(
                model,
                train_loader,
                device,
                optimizer=optimizer,
                confidence_threshold=confidence_threshold
            )

            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                optimizer=None,
                confidence_threshold=confidence_threshold
            )

            scheduler.step(
                val_metrics['loss']
            )

            row = {
                'epoch': epoch,
                'train_loss': train_metrics['loss'],
                'val_loss': val_metrics['loss'],
                'train_cell_f1': train_metrics['cell_f1'],
                'val_cell_f1': val_metrics['cell_f1'],
                'train_precision': train_metrics['precision'],
                'val_precision': val_metrics['precision'],
                'train_recall': train_metrics['recall'],
                'val_recall': val_metrics['recall'],
                'train_object_f1': train_metrics['object_f1'],
                'val_object_f1': val_metrics['object_f1'],
                'train_mean_iou': train_metrics['mean_iou'],
                'val_mean_iou': val_metrics['mean_iou'],
                'val_tp': val_metrics['tp'],
                'val_fp': val_metrics['fp'],
                'val_fn': val_metrics['fn'],
                'lr': current_lr
            }

            history.append(row)

            # TensorBoard scalar logging

            for key, value in row.items():

                if key != 'epoch':

                    writer.add_scalar(
                        key,
                        value,
                        epoch
                    )

            # Log augmented images each epoch

            sample_images, _ = next(
                iter(train_loader)
            )

            writer.add_images(
                'augmented_samples',
                sample_images[:4],
                epoch
            )

            writer.flush()

            save_json(
                'logs/training_metrics.json',
                history
            )

            # Save last checkpoint

            torch.save(
                model.state_dict(),
                'models/last.pth'
            )

            # Best model selection using validation F1

            current_f1 = val_metrics['object_f1']

            current_loss = val_metrics['loss']

            improved = (
                current_f1 > best_f1
                or (
                    abs(current_f1 - best_f1) < 1e-8
                    and current_loss < best_checkpoint_loss
                )
            )

            if improved:

                best_f1 = current_f1

                best_checkpoint_loss = current_loss

                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    'models/best.pth'
                )

                print(
                    'Best model saved at epoch',
                    epoch
                )

            # Early stopping using validation loss

            if current_loss < best_val_loss - 0.0001:

                best_val_loss = current_loss

                stale = 0

            else:

                stale += 1

            print(
                f'Epoch [{epoch}/{epochs}] | '
                f'Train Loss: {row["train_loss"]:.4f} | '
                f'Val Loss: {row["val_loss"]:.4f} | '
                f'Val Precision: {row["val_precision"]:.4f} | '
                f'Val Recall: {row["val_recall"]:.4f} | '
                f'Val F1: {row["val_object_f1"]:.4f} | '
                f'Val IoU: {row["val_mean_iou"]:.4f} | '
                f'LR: {row["lr"]:.6f}',
                flush=True
            )

            if stale >= patience:

                early_stopped = True

                print(
                    '\nEarly stopping triggered at epoch',
                    epoch
                )

                break

        # ----------------------------------------------------
        # Final Training Summary
        # ----------------------------------------------------

        summary = {
            'completed_epochs': len(history),
            'best_epoch': best_epoch,
            'best_validation_loss': min(
                row['val_loss']
                for row in history
            ),
            'best_model_validation_loss': best_checkpoint_loss,
            'best_validation_object_f1': best_f1,
            'best_model_metrics': history[best_epoch - 1],
            'training_images': len(train_ids),
            'validation_images': len(val_ids),
            'test_images': len(test_ids),
            'early_stopped': early_stopped,
            'best_model': 'models/best.pth',
            'last_model': 'models/last.pth',
            'tensorboard_run': str(run_dir)
        }

        save_json(
            'logs/training_summary.json',
            summary
        )

        # ----------------------------------------------------
        # Load Best Model for Independent Test Evaluation
        # ----------------------------------------------------

        print('\n' + '=' * 60)

        print('INDEPENDENT TEST EVALUATION')

        print('=' * 60)

        model.load_state_dict(
            torch.load(
                'models/best.pth',
                map_location=device,
                weights_only=True
            )
        )

        model.eval()

        test_metrics = evaluate_test_dataset(
            model,
            test_loader,
            device,
            confidence_threshold=confidence_threshold
        )

        test_metrics['best_epoch'] = best_epoch

        test_metrics['checkpoint'] = 'models/best.pth'

        test_metrics['test_ids'] = test_ids

        test_metrics['evaluation_dataset'] = (
            'Held-out test dataset'
        )

        save_json(
            'logs/test_evaluation.json',
            test_metrics
        )

        summary['test_metrics'] = test_metrics

        save_json(
            'logs/training_summary.json',
            summary
        )

        # Log final test metrics to TensorBoard

        for key, value in test_metrics.items():

            if isinstance(value, (int, float)):

                writer.add_scalar(
                    f'test/{key}',
                    value,
                    best_epoch
                )

        writer.flush()

        print('Test Images:', test_metrics['test_images'])

        print(
            'Ground Truth Objects:',
            test_metrics['ground_truth_objects']
        )

        print(
            'Test Loss:',
            round(test_metrics['loss'], 4)
        )

        print(
            'Precision:',
            round(test_metrics['precision'], 4)
        )

        print(
            'Recall:',
            round(test_metrics['recall'], 4)
        )

        print(
            'F1 Score:',
            round(test_metrics['object_f1'], 4)
        )

        print(
            'Mean IoU:',
            round(test_metrics['mean_iou'], 4)
        )

        print(
            'mAP@50:',
            round(test_metrics['map50'], 4)
        )

        print(
            'AP@75:',
            round(test_metrics['ap75'], 4)
        )

        print(
            'mAP@50:95:',
            round(test_metrics['map50_95'], 4)
        )

        print('True Positives:', test_metrics['tp'])

        print('False Positives:', test_metrics['fp'])

        print('False Negatives:', test_metrics['fn'])

    finally:

        writer.close()

    # --------------------------------------------------------
    # Final Output
    # --------------------------------------------------------

    print('\n' + '=' * 60)

    print('TRAINING COMPLETED SUCCESSFULLY')

    print('=' * 60)

    print('Completed Epochs:', len(history))

    print('Best Epoch:', best_epoch)

    print('Best Validation F1:', round(best_f1, 4))

    print('Best Model: models/best.pth')

    print('Last Model: models/last.pth')

    print('Dataset Split: logs/dataset_split.json')

    print('Training Config: logs/training_config.json')

    print('Training Metrics: logs/training_metrics.json')

    print('Training Summary: logs/training_summary.json')

    print('Test Evaluation: logs/test_evaluation.json')

    print('TensorBoard:', run_dir)

    print('=' * 60)


# ============================================================
# 16. Command-Line Arguments
# ============================================================

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Train Custom Robotic Arm Detection CNN'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=30
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=8
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=0.001
    )

    parser.add_argument(
        '--patience',
        type=int,
        default=8
    )

    parser.add_argument(
        '--confidence',
        type=float,
        default=0.5
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42
    )

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
        confidence_threshold=args.confidence,
        seed=args.seed
    )