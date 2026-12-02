import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# 1. Dataset Configuration
# ============================================================

SIZE = 224
GRID = 7


# ============================================================
# 2. Image Preprocessing
# ============================================================

def preprocess_image(image):

    image = cv2.resize(
        image,
        (SIZE, SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image.astype(np.float32) / 255.0

    image = np.ascontiguousarray(
        image.transpose(2, 0, 1)
    )

    return torch.from_numpy(image)


# ============================================================
# 3. Custom PyTorch Dataset
# ============================================================

class RobotDataset(Dataset):

    def __init__(self, root='data', augment=False, ids=None):

        self.root = Path(root)
        self.augment = augment

        annotation_path = self.root / 'annotations.json'

        if not annotation_path.exists():
            raise FileNotFoundError(
                f'Annotation file not found: {annotation_path}'
            )

        data = json.loads(
            annotation_path.read_text(encoding='utf-8')
        )

        # Validate required COCO fields

        required_fields = [
            'images',
            'annotations',
            'categories'
        ]

        for field in required_fields:

            if field not in data:
                raise ValueError(
                    f'Missing COCO field: {field}'
                )

        # Validate image IDs

        all_image_ids = [
            image['id'] for image in data['images']
        ]

        if len(all_image_ids) != len(set(all_image_ids)):
            raise ValueError('Duplicate image IDs detected.')

        image_lookup = {
            image['id']: image
            for image in data['images']
        }

        category_ids = {
            category['id']
            for category in data['categories']
        }

        if len(category_ids) != 1:
            raise ValueError(
                'RobotCNN expects exactly one object category.'
            )

        # Select training or validation images

        selected_ids = set(ids) if ids is not None else None

        if selected_ids is not None:

            if not selected_ids.issubset(image_lookup):
                raise ValueError('Unknown image IDs requested.')

        self.images = [

            image

            for image in data['images']

            if selected_ids is None
            or image['id'] in selected_ids

        ]

        if not self.images:
            raise ValueError('No images found in dataset.')

        self.boxes = {

            image['id']: []

            for image in self.images

        }

        # Validate image metadata

        for image in self.images:

            if image['width'] <= 0 or image['height'] <= 0:

                raise ValueError(
                    f'Invalid image dimensions: {image["id"]}'
                )

            image_path = (
                self.root / 'images' / image['file_name']
            )

            if not image_path.is_file():

                raise FileNotFoundError(
                    f'Image not found: {image_path}'
                )

        # Validate annotations

        annotation_ids = set()

        for annotation in data['annotations']:

            annotation_id = annotation['id']

            if annotation_id in annotation_ids:

                raise ValueError(
                    f'Duplicate annotation ID: {annotation_id}'
                )

            annotation_ids.add(annotation_id)

            image_id = annotation['image_id']

            if image_id not in image_lookup:

                raise ValueError(
                    f'Invalid annotation image ID: {image_id}'
                )

            if annotation['category_id'] not in category_ids:

                raise ValueError(
                    f'Invalid category ID: {annotation_id}'
                )

            bbox = np.asarray(
                annotation['bbox'],
                dtype=np.float64
            )

            if bbox.shape != (4,) or not np.isfinite(bbox).all():

                raise ValueError(
                    f'Invalid bounding box: {annotation_id}'
                )

            x, y, bw, bh = bbox

            image_info = image_lookup[image_id]

            width = image_info['width']
            height = image_info['height']

            tolerance = 0.001

            if (
                x < -tolerance
                or y < -tolerance
                or bw <= 0
                or bh <= 0
                or x + bw > width + tolerance
                or y + bh > height + tolerance
            ):

                raise ValueError(
                    f'Bounding box outside image: {annotation_id}'
                )

            if image_id in self.boxes:

                self.boxes[image_id].append(
                    bbox.astype(np.float32)
                )

    # ========================================================
    # 4. Dataset Length
    # ========================================================

    def __len__(self):

        return len(self.images)

    # ========================================================
    # 5. Resize Bounding Boxes
    # ========================================================

    @staticmethod
    def resize_boxes(boxes, width, height):

        resized_boxes = []

        scale_x = SIZE / width
        scale_y = SIZE / height

        for x, y, bw, bh in boxes:

            resized_boxes.append([

                x * scale_x,

                y * scale_y,

                (x + bw) * scale_x,

                (y + bh) * scale_y

            ])

        return np.asarray(
            resized_boxes,
            dtype=np.float32
        ).reshape(-1, 4)

    # ========================================================
    # 6. Affine Transformation
    # ========================================================

    @staticmethod
    def transform_boxes(boxes, matrix):

        transformed_boxes = []

        for x1, y1, x2, y2 in boxes:

            corners = np.array([

                [x1, y1],

                [x2, y1],

                [x2, y2],

                [x1, y2]

            ], dtype=np.float32)

            # Apply the same affine matrix used for the image

            points = (
                corners @ matrix[:, :2].T
                + matrix[:, 2]
            )

            # Clip the transformed polygon to the image

            boundary = np.array([

                [0, 0],

                [SIZE, 0],

                [SIZE, SIZE],

                [0, SIZE]

            ], dtype=np.float32)

            visible_area, visible_polygon = (
                cv2.intersectConvexConvex(
                    points.astype(np.float32),
                    boundary
                )
            )

            original_area = cv2.contourArea(
                points.astype(np.float32)
            )

            if (
                visible_polygon is None
                or original_area <= 0
                or visible_area / original_area < 0.3
            ):

                continue

            visible_points = visible_polygon.reshape(-1, 2)

            lower = np.clip(
                visible_points.min(axis=0),
                0,
                SIZE
            )

            upper = np.clip(
                visible_points.max(axis=0),
                0,
                SIZE
            )

            box_width = upper[0] - lower[0]
            box_height = upper[1] - lower[1]

            # Remove degenerate transformed boxes

            if box_width < 2 or box_height < 2:

                continue

            transformed_boxes.append([

                lower[0],

                lower[1],

                upper[0],

                upper[1]

            ])

        return np.asarray(
            transformed_boxes,
            dtype=np.float32
        ).reshape(-1, 4)

    # ========================================================
    # 7. Data Augmentation
    # ========================================================

    def apply_augmentation(self, image, boxes):

        original_image = image.copy()
        original_boxes = boxes.copy()

        # Random rotation, scaling and translation

        angle = np.random.uniform(-12, 12)

        scale = np.random.uniform(0.9, 1.1)

        matrix = cv2.getRotationMatrix2D(

            (SIZE / 2, SIZE / 2),

            angle,

            scale

        )

        matrix[0, 2] += np.random.uniform(
            -0.05 * SIZE,
            0.05 * SIZE
        )

        matrix[1, 2] += np.random.uniform(
            -0.05 * SIZE,
            0.05 * SIZE
        )

        image = cv2.warpAffine(

            image,

            matrix,

            (SIZE, SIZE),

            flags=cv2.INTER_LINEAR,

            borderMode=cv2.BORDER_CONSTANT,

            borderValue=(114, 114, 114)

        )

        boxes = self.transform_boxes(
            boxes,
            matrix
        )

        # Avoid losing annotated objects during augmentation

        if len(boxes) != len(original_boxes):

            image = original_image

            boxes = original_boxes

        # Random horizontal flip

        if np.random.random() < 0.5:

            image = cv2.flip(image, 1)

            if len(boxes) > 0:

                old_x1 = boxes[:, 0].copy()

                old_x2 = boxes[:, 2].copy()

                boxes[:, 0] = SIZE - old_x2

                boxes[:, 2] = SIZE - old_x1

        # Random brightness and contrast

        if np.random.random() < 0.5:

            alpha = np.random.uniform(0.85, 1.15)

            beta = np.random.uniform(-20, 20)

            image = np.clip(

                image.astype(np.float32) * alpha + beta,

                0,

                255

            ).astype(np.uint8)

        return image, boxes

    # ========================================================
    # 8. Encode Bounding Boxes into Detection Grid
    # ========================================================

    @staticmethod
    def encode_targets(boxes):

        target = np.zeros(

            (5, GRID, GRID),

            dtype=np.float32

        )

        for x1, y1, x2, y2 in boxes:

            x1, y1, x2, y2 = np.clip(

                [x1, y1, x2, y2],

                0,

                SIZE

            )

            bw = (x2 - x1) / SIZE

            bh = (y2 - y1) / SIZE

            if bw <= 0 or bh <= 0:

                continue

            cx = (x1 + x2) / (2 * SIZE)

            cy = (y1 + y2) / (2 * SIZE)

            gx = int(np.clip(

                cx * GRID,

                0,

                GRID - 1e-6

            ))

            gy = int(np.clip(

                cy * GRID,

                0,

                GRID - 1e-6

            ))

            # This architecture supports one object per cell.
            # Keep the larger object if a collision occurs.

            if target[0, gy, gx] == 1:

                existing_area = (

                    target[3, gy, gx]

                    * target[4, gy, gx]

                )

                if existing_area >= bw * bh:

                    continue

            target[:, gy, gx] = [

                1.0,

                cx * GRID - gx,

                cy * GRID - gy,

                bw,

                bh

            ]

        return torch.from_numpy(target)

    # ========================================================
    # 9. Load Individual Dataset Sample
    # ========================================================

    def __getitem__(self, index):

        info = self.images[index]

        image_path = (

            self.root

            / 'images'

            / info['file_name']

        )

        image = cv2.imread(

            str(image_path),

            cv2.IMREAD_COLOR

        )

        if image is None:

            raise ValueError(
                f'Unable to read image: {image_path}'
            )

        height, width = image.shape[:2]

        # Verify actual image dimensions against COCO metadata

        if (
            width != info['width']
            or height != info['height']
        ):

            raise ValueError(

                f'Image dimensions do not match COCO metadata: '
                f'{info["file_name"]}'

            )

        # Resize image

        image = cv2.resize(

            image,

            (SIZE, SIZE),

            interpolation=cv2.INTER_LINEAR

        )

        # Resize corresponding bounding boxes

        boxes = self.resize_boxes(

            self.boxes[info['id']],

            width,

            height

        )

        # Apply augmentation only to training images

        if self.augment:

            image, boxes = self.apply_augmentation(

                image,

                boxes

            )

        # Generate grid-based detection targets

        target = self.encode_targets(boxes)

        # Convert image into normalized PyTorch tensor

        image = preprocess_image(image)

        return image, target


# ============================================================
# 10. Dataset Validation and Geometry Testing
# ============================================================

def validate_dataset():

    np.random.seed(42)

    dataset = RobotDataset(augment=False)

    augmented_dataset = RobotDataset(augment=True)

    print('\n' + '=' * 60)

    print('ROBOTIC ARM DATASET VALIDATION')

    print('=' * 60)

    print('Total Images:', len(dataset))

    print('Image Size:', SIZE)

    print('Grid Size:', GRID)

    total_annotations = sum(

        len(boxes)

        for boxes in dataset.boxes.values()

    )

    total_objects = 0

    augmented_objects = 0

    empty_images = 0

    collision_count = 0

    for index in range(len(dataset)):

        image, target = dataset[index]

        augmented_image, augmented_target = (
            augmented_dataset[index]
        )

        for sample_image, sample_target in [

            (image, target),

            (augmented_image, augmented_target)

        ]:

            assert sample_image.shape == (3, SIZE, SIZE)

            assert sample_target.shape == (5, GRID, GRID)

            assert sample_image.dtype == torch.float32

            assert sample_target.dtype == torch.float32

            assert torch.isfinite(sample_image).all()

            assert torch.isfinite(sample_target).all()

            assert sample_image.min() >= 0

            assert sample_image.max() <= 1

            assert sample_target.min() >= 0

            assert sample_target.max() <= 1

            positive = sample_target[0] > 0.5

            if positive.any():

                gy, gx = torch.where(positive)

                cx = (
                    gx + sample_target[1][positive]
                ) / GRID

                cy = (
                    gy + sample_target[2][positive]
                ) / GRID

                bw = sample_target[3][positive]

                bh = sample_target[4][positive]

                assert (bw > 0).all()

                assert (bh > 0).all()

                tolerance = 1e-5

                assert (cx - bw / 2 >= -tolerance).all()

                assert (cy - bh / 2 >= -tolerance).all()

                assert (cx + bw / 2 <= 1 + tolerance).all()

                assert (cy + bh / 2 <= 1 + tolerance).all()

        object_count = int(target[0].sum().item())

        augmented_count = int(
            augmented_target[0].sum().item()
        )

        total_objects += object_count

        augmented_objects += augmented_count

        annotation_count = len(

            dataset.boxes[dataset.images[index]['id']]

        )

        collision_count += annotation_count - object_count

        if object_count == 0:

            empty_images += 1

        if (index + 1) % 20 == 0:

            print(

                f'Validated {index + 1}/{len(dataset)} images'

            )

    # Test known horizontal flip geometry

    test_box = np.array(

        [[20, 30, 100, 150]],

        dtype=np.float32

    )

    flip_matrix = np.array([

        [-1, 0, SIZE],

        [0, 1, 0]

    ], dtype=np.float32)

    flipped = RobotDataset.transform_boxes(

        test_box,

        flip_matrix

    )

    expected = np.array(

        [[SIZE - 100, 30, SIZE - 20, 150]],

        dtype=np.float32

    )

    assert np.allclose(

        flipped,

        expected,

        atol=0.001

    ), 'Horizontal flip geometry test failed.'

    # Test known translation geometry

    translation_matrix = np.array([

        [1, 0, 10],

        [0, 1, 15]

    ], dtype=np.float32)

    translated = RobotDataset.transform_boxes(

        test_box,

        translation_matrix

    )

    expected_translation = np.array(

        [[30, 45, 110, 165]],

        dtype=np.float32

    )

    assert np.allclose(

        translated,

        expected_translation,

        atol=0.001

    ), 'Translation geometry test failed.'

    report = {

        'total_images': len(dataset),

        'total_annotations': total_annotations,

        'encoded_objects': total_objects,

        'augmented_objects': augmented_objects,

        'images_without_objects': empty_images,

        'grid_collision_count': collision_count,

        'image_size': SIZE,

        'grid_size': GRID,

        'horizontal_flip_test': 'PASSED',

        'translation_test': 'PASSED',

        'tensor_validation': 'PASSED',

        'geometry_validation': 'PASSED'

    }

    Path('logs').mkdir(exist_ok=True)

    Path('logs/dataset_validation.json').write_text(

        json.dumps(report, indent=2),

        encoding='utf-8'

    )

    print('\nTotal Annotations:', total_annotations)

    print('Encoded Objects:', total_objects)

    print('Augmented Objects:', augmented_objects)

    print('Images Without Objects:', empty_images)

    print('Grid Collisions:', collision_count)

    print('Horizontal Flip Test: PASSED')

    print('Translation Test: PASSED')

    print('Tensor Validation: PASSED')

    print('Geometry Validation: PASSED')

    print('\nDATASET VALIDATION COMPLETED SUCCESSFULLY')

    print('Report: logs/dataset_validation.json')

    print('=' * 60)


if __name__ == '__main__':

    validate_dataset()