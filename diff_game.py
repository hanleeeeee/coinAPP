import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from coin_data import SAMPLE_IMAGES_DIR


DiffImage = NDArray[np.uint8]
DIFF_IMAGES_DIR = SAMPLE_IMAGES_DIR / "diff"
DIFF_ANSWERS_PATH = DIFF_IMAGES_DIR / "answers.csv"


@dataclass(frozen=True)
class DifferenceBox:
    x: int
    y: int
    width: int
    height: int

    def contains(self, x: int, y: int) -> bool:
        return (
            self.x <= x < self.x + self.width
            and self.y <= y < self.y + self.height
        )


@dataclass(frozen=True)
class DiffAnswer:
    pair: str
    n_diff: int
    boxes: tuple[DifferenceBox, ...]
    note: str


def load_diff_answers(path: Path = DIFF_ANSWERS_PATH) -> list[DiffAnswer]:
    answers: list[DiffAnswer] = []
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"pair", "n_diff", "boxes", "note"}
        if reader.fieldnames is None or required_columns - set(reader.fieldnames):
            raise ValueError(f"{path}: 필수 CSV 열이 없습니다.")

        for line_number, row in enumerate(reader, start=2):
            pair = (row["pair"] or "").strip()
            if not pair:
                raise ValueError(f"{path}:{line_number}: pair 값이 비어 있습니다.")
            try:
                expected_count = int(row["n_diff"] or "")
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: n_diff 값은 정수여야 합니다."
                ) from error
            if expected_count <= 0:
                raise ValueError(f"{path}:{line_number}: n_diff는 양수여야 합니다.")

            boxes: list[DifferenceBox] = []
            raw_boxes = (row["boxes"] or "").strip()
            try:
                for raw_box in raw_boxes.split(";"):
                    values = [int(value.strip()) for value in raw_box.split(",")]
                    if len(values) != 4:
                        raise ValueError
                    x, y, width, height = values
                    if x < 0 or y < 0 or width <= 0 or height <= 0:
                        raise ValueError
                    boxes.append(DifferenceBox(x, y, width, height))
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: boxes는 유효한 x,y,w,h 목록이어야 합니다."
                ) from error

            if len(boxes) != expected_count:
                raise ValueError(
                    f"{path}:{line_number}: n_diff와 boxes 개수가 다릅니다."
                )
            answers.append(
                DiffAnswer(
                    pair=pair,
                    n_diff=expected_count,
                    boxes=tuple(boxes),
                    note=row["note"] or "",
                )
            )

    if not answers:
        raise ValueError(f"{path}: 정답 행이 없습니다.")
    return answers


def detect_difference_regions(
    image_a: DiffImage,
    image_b: DiffImage,
) -> list[DifferenceBox]:
    if (
        image_a.size == 0
        or image_b.size == 0
        or image_a.ndim != 3
        or image_b.ndim != 3
        or image_a.shape[2] != 3
        or image_b.shape[2] != 3
        or image_a.shape != image_b.shape
    ):
        raise ValueError("두 이미지는 크기가 같은 비어 있지 않은 RGB 이미지여야 합니다.")
    if image_a.dtype != np.uint8 or image_b.dtype != np.uint8:
        raise ValueError("이미지 픽셀은 8비트 정수여야 합니다.")

    grayscale_a = cv2.cvtColor(image_a, cv2.COLOR_RGB2GRAY)
    grayscale_b = cv2.cvtColor(image_b, cv2.COLOR_RGB2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        200,
        1e-7,
    )
    try:
        cv2.findTransformECC(
            grayscale_a,
            grayscale_b,
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5,
        )
    except cv2.error as error:
        raise ValueError("두 이미지의 정렬에 실패했습니다.") from error

    aligned_b = cv2.warpAffine(
        image_b,
        warp,
        (image_a.shape[1], image_a.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    difference = cv2.absdiff(image_a, aligned_b)
    grayscale_difference = cv2.cvtColor(difference, cv2.COLOR_RGB2GRAY)
    smoothed_difference = cv2.GaussianBlur(grayscale_difference, (5, 5), 0)
    difference_mask = cv2.threshold(
        smoothed_difference,
        20,
        255,
        cv2.THRESH_BINARY,
    )[1]
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        difference_mask
    )

    regions = [
        DifferenceBox(
            x=int(x),
            y=int(y),
            width=int(width),
            height=int(height),
        )
        for x, y, width, height, area in component_stats[1:component_count]
        if area >= 100
    ]
    return sorted(regions, key=lambda box: (box.y, box.x))


def difference_index_at(
    regions: list[DifferenceBox],
    x: int,
    y: int,
) -> int | None:
    return next(
        (index for index, region in enumerate(regions) if region.contains(x, y)),
        None,
    )


def draw_found_differences(
    image: DiffImage,
    regions: list[DifferenceBox],
    found_indices: set[int],
) -> DiffImage:
    marked_image = image.copy()
    thickness = max(2, round(min(image.shape[:2]) * 0.004))
    for index in found_indices:
        region = regions[index]
        cv2.rectangle(
            marked_image,
            (region.x, region.y),
            (region.x + region.width - 1, region.y + region.height - 1),
            (30, 200, 70),
            thickness,
        )
    return marked_image
