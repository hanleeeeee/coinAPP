from dataclasses import dataclass
from itertools import combinations
from math import hypot, log
from statistics import median
from typing import Mapping

import cv2
import numpy as np
from numpy.typing import NDArray


RgbImage = NDArray[np.uint8]


@dataclass(frozen=True)
class CoinCandidate:
    x: int
    y: int
    radius: int


@dataclass(frozen=True)
class CoinClassification:
    candidate: CoinCandidate
    denomination: int | None


_SILVER_DIAMETERS_MM = {
    50: 21.6,
    100: 24.0,
    500: 26.5,
}
_COPPER_SATURATION_MIN = 60.0
_SILVER_SATURATION_MAX = 35.0
_RADIUS_GROUP_TOLERANCE = 0.06
_MAX_SCALE_FIT_ERROR = 0.12
_MAX_CALIBRATED_SCORE = 0.08
_MIN_ASSIGNMENT_MARGIN = 0.02
_MIN_COIN_CIRCLE_SEPARATION_RATIO = 0.9


def decode_image(image_bytes: bytes) -> RgbImage:
    if not image_bytes:
        raise ValueError("이미지 데이터가 비어 있습니다.")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError("읽을 수 없는 이미지 형식입니다.")
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


def detect_coin_candidates(image: RgbImage) -> list[CoinCandidate]:
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("이미지는 비어 있지 않은 회색조 또는 RGB 이미지여야 합니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀은 8비트 정수여야 합니다.")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("컬러 이미지는 RGB 또는 RGBA 형식이어야 합니다.")

    if image.ndim == 2:
        grayscale = image
    elif image.shape[2] == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)

    height, width = grayscale.shape
    minimum_dimension = min(height, width)
    if minimum_dimension < 50:
        raise ValueError("이미지의 짧은 변은 최소 50픽셀이어야 합니다.")

    blurred = cv2.GaussianBlur(grayscale, (9, 9), 2)
    background = cv2.GaussianBlur(
        blurred,
        (0, 0),
        max(15.0, minimum_dimension * 0.04),
    )
    normalized = cv2.divide(blurred, background, scale=255)
    minimum_radius = max(5, round(minimum_dimension * 0.04))
    maximum_radius = max(minimum_radius + 1, round(minimum_dimension * 0.18))
    circles = cv2.HoughCircles(
        normalized,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, round(minimum_dimension * 0.13)),
        param1=100,
        param2=30,
        minRadius=minimum_radius,
        maxRadius=maximum_radius,
    )
    if circles is None:
        return []

    candidates = [
        CoinCandidate(
            x=round(float(x)),
            y=round(float(y)),
            radius=round(float(radius)),
        )
        for x, y, radius in circles[0]
    ]
    return sorted(candidates, key=lambda candidate: (candidate.y, candidate.x))


def find_overlapping_coin_pairs(
    candidates: list[CoinCandidate],
) -> list[tuple[CoinCandidate, CoinCandidate]]:
    return [
        (first, second)
        for first, second in combinations(candidates, 2)
        if hypot(first.x - second.x, first.y - second.y)
        < (first.radius + second.radius) * _MIN_COIN_CIRCLE_SEPARATION_RATIO
    ]


def classify_coin_candidates(
    image: RgbImage,
    candidates: list[CoinCandidate],
) -> list[CoinClassification]:
    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("액면 분류에는 비어 있지 않은 RGB 이미지가 필요합니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀은 8비트 정수여야 합니다.")

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    y_grid, x_grid = np.ogrid[:image.shape[0], :image.shape[1]]
    classifications: list[int | None] = [None] * len(candidates)
    copper_radii: list[int] = []
    silver_candidates: list[tuple[int, CoinCandidate]] = []

    for index, candidate in enumerate(candidates):
        sample_radius = max(5, round(candidate.radius * 0.55))
        mask = (
            (x_grid - candidate.x) ** 2 + (y_grid - candidate.y) ** 2
            <= sample_radius**2
        )
        if not np.any(mask):
            continue

        mean_saturation = float(hsv[:, :, 1][mask].mean())
        if mean_saturation >= _COPPER_SATURATION_MIN:
            classifications[index] = 10
            copper_radii.append(candidate.radius)
        elif mean_saturation <= _SILVER_SATURATION_MAX:
            silver_candidates.append((index, candidate))

    radius_groups = _group_candidates_by_radius(silver_candidates)
    denomination_groups = _assign_silver_denominations(radius_groups, copper_radii)
    for group, denomination in zip(radius_groups, denomination_groups):
        if denomination is not None:
            for index, _ in group:
                classifications[index] = denomination

    return [
        CoinClassification(candidate, denomination)
        for candidate, denomination in zip(candidates, classifications)
    ]


def _group_candidates_by_radius(
    candidates: list[tuple[int, CoinCandidate]],
) -> list[list[tuple[int, CoinCandidate]]]:
    groups: list[list[tuple[int, CoinCandidate]]] = []
    for indexed_candidate in sorted(candidates, key=lambda item: item[1].radius):
        radius = indexed_candidate[1].radius
        group_radius = (
            median(candidate.radius for _, candidate in groups[-1])
            if groups
            else 0
        )
        if groups and abs(radius - group_radius) / group_radius <= _RADIUS_GROUP_TOLERANCE:
            groups[-1].append(indexed_candidate)
        else:
            groups.append([indexed_candidate])
    return groups


def _assign_silver_denominations(
    radius_groups: list[list[tuple[int, CoinCandidate]]],
    copper_radii: list[int],
) -> list[int | None]:
    group_count = len(radius_groups)
    if group_count == 0:
        return []
    if group_count > len(_SILVER_DIAMETERS_MM):
        return [None] * group_count

    group_radii = [
        median(candidate.radius for _, candidate in group)
        for group in radius_groups
    ]
    assignments: list[tuple[float, tuple[int, ...]]] = []
    for denominations in combinations(_SILVER_DIAMETERS_MM, group_count):
        implied_scales = [
            2 * radius / _SILVER_DIAMETERS_MM[denomination]
            for radius, denomination in zip(group_radii, denominations)
        ]
        fitted_scale = median(implied_scales)
        fit_error = max(
            abs(log(implied_scale / fitted_scale))
            for implied_scale in implied_scales
        )
        if fit_error > _MAX_SCALE_FIT_ERROR:
            continue

        score = fit_error
        if group_count < len(_SILVER_DIAMETERS_MM):
            if not copper_radii:
                continue
            expected_10_radius = fitted_scale * 18.0 / 2
            copper_scale_error = min(
                abs(log(radius / expected_10_radius))
                for radius in copper_radii
            )
            score += copper_scale_error
            if score > _MAX_CALIBRATED_SCORE:
                continue

        assignments.append((score, denominations))

    assignments.sort(key=lambda assignment: assignment[0])
    if not assignments:
        return [None] * group_count
    if (
        len(assignments) > 1
        and assignments[1][0] - assignments[0][0] < _MIN_ASSIGNMENT_MARGIN
    ):
        return [None] * group_count
    return list(assignments[0][1])


def draw_coin_candidates(
    image: RgbImage,
    candidates: list[CoinCandidate],
    denominations: Mapping[CoinCandidate, int | None] | None = None,
) -> RgbImage:
    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("미리보기 이미지는 비어 있지 않은 RGB 이미지여야 합니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀은 8비트 정수여야 합니다.")

    preview = image.copy()
    thickness = max(2, round(min(image.shape[:2]) * 0.004))
    for candidate in candidates:
        cv2.circle(
            preview,
            (candidate.x, candidate.y),
            candidate.radius,
            (255, 40, 40),
            thickness,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            preview,
            (candidate.x, candidate.y),
            max(3, thickness + 1),
            (30, 90, 255),
            -1,
            lineType=cv2.LINE_AA,
        )
        if denominations is not None:
            denomination = denominations.get(candidate)
            label = str(denomination) if denomination is not None else "?"
            cv2.putText(
                preview,
                label,
                (max(0, candidate.x - candidate.radius), max(20, candidate.y - candidate.radius - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, min(image.shape[:2]) / 1000),
                (255, 40, 40),
                max(1, thickness - 1),
                lineType=cv2.LINE_AA,
            )
    return preview
