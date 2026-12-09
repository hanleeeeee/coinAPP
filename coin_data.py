import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


DENOMINATIONS = (10, 50, 100, 500)
COUNT_COLUMNS = {
    10: "n_10",
    50: "n_50",
    100: "n_100",
    500: "n_500",
}
PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_sample_images_dir(project_root: Path = PROJECT_ROOT) -> Path:
    bundled_dir = project_root / "sample_images"
    if bundled_dir.is_dir():
        return bundled_dir
    if (project_root / "coins").is_dir() and (project_root / "diff").is_dir():
        return project_root
    return bundled_dir


SAMPLE_IMAGES_DIR = resolve_sample_images_dir()
COIN_ANSWERS_PATH = SAMPLE_IMAGES_DIR / "coins" / "answers.csv"


@dataclass(frozen=True)
class CoinSummary:
    counts: dict[int, int]
    count: int
    total_won: int


@dataclass(frozen=True)
class CoinAnswer:
    filename: str
    counts: dict[int, int]
    count: int
    total_won: int
    note: str


def summarize_coin_counts(counts: Mapping[int, int]) -> CoinSummary:
    unsupported = set(counts) - set(DENOMINATIONS)
    if unsupported:
        raise ValueError(f"지원하지 않는 동전 액면: {sorted(unsupported)}")

    for denomination, quantity in counts.items():
        if type(quantity) is not int or quantity < 0:
            raise ValueError(f"{denomination}원 개수는 0 이상의 정수여야 합니다.")

    normalized_counts = {
        denomination: counts.get(denomination, 0)
        for denomination in DENOMINATIONS
    }
    return CoinSummary(
        counts=normalized_counts,
        count=sum(normalized_counts.values()),
        total_won=sum(
            denomination * quantity
            for denomination, quantity in normalized_counts.items()
        ),
    )


def _read_nonnegative_int(
    value: str | None,
    column: str,
    filename: str,
    line_number: int,
    path: Path,
) -> int:
    if value is None:
        raise ValueError(
            f"{path}:{line_number}: "
            f"{filename!r} 행의 {column!r} 값이 비어 있습니다."
        )

    try:
        parsed_value = int(value)
    except ValueError as error:
        raise ValueError(
            f"{path}:{line_number}: "
            f"{filename!r} 행의 {column!r} 값은 정수여야 합니다."
        ) from error

    if parsed_value < 0:
        raise ValueError(
            f"{path}:{line_number}: "
            f"{filename!r} 행의 {column!r} 값은 음수일 수 없습니다."
        )
    return parsed_value


def load_coin_answers(path: Path = COIN_ANSWERS_PATH) -> list[CoinAnswer]:
    required_columns = {
        "file",
        *COUNT_COLUMNS.values(),
        "count",
        "total_won",
        "note",
    }
    answers: list[CoinAnswer] = []
    seen_filenames: set[str] = set()

    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV 헤더가 없습니다.")

        missing_columns = required_columns - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"{path}: 필수 CSV 열이 없습니다: {', '.join(sorted(missing_columns))}"
            )

        for line_number, row in enumerate(reader, start=2):
            filename = (row["file"] or "").strip()
            if not filename:
                raise ValueError(f"{path}:{line_number}: 파일명이 비어 있습니다.")
            if filename in seen_filenames:
                raise ValueError(f"{path}:{line_number}: 파일명이 중복됩니다: {filename}")
            seen_filenames.add(filename)

            counts = {
                denomination: _read_nonnegative_int(
                    row[column],
                    column,
                    filename,
                    line_number,
                    path,
                )
                for denomination, column in COUNT_COLUMNS.items()
            }
            summary = summarize_coin_counts(counts)
            expected_count = _read_nonnegative_int(
                row["count"],
                "count",
                filename,
                line_number,
                path,
            )
            expected_total = _read_nonnegative_int(
                row["total_won"],
                "total_won",
                filename,
                line_number,
                path,
            )
            if summary.count != expected_count:
                raise ValueError(
                    f"{path}:{line_number}: {filename!r}의 count가 "
                    f"액면별 개수 합({summary.count})과 다릅니다."
                )
            if summary.total_won != expected_total:
                raise ValueError(
                    f"{path}:{line_number}: {filename!r}의 total_won이 "
                    f"액면별 계산값({summary.total_won})과 다릅니다."
                )

            answers.append(
                CoinAnswer(
                    filename=filename,
                    counts=summary.counts,
                    count=summary.count,
                    total_won=summary.total_won,
                    note=row["note"] or "",
                )
            )

    if not answers:
        raise ValueError(f"{path}: 정답 행이 없습니다.")
    return answers
