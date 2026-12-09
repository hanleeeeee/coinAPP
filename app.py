import math
import os
from pathlib import Path, PurePath
import time
from typing import Mapping

import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from coin_data import DENOMINATIONS, SAMPLE_IMAGES_DIR, summarize_coin_counts
from coin_vision import (
    RgbImage,
    classify_coin_candidates,
    decode_image,
    detect_coin_candidates,
    draw_coin_candidates,
    find_overlapping_coin_pairs,
)
from diff_game import (
    DIFF_IMAGES_DIR,
    DIFF_ANSWERS_PATH,
    DiffAnswer,
    DifferenceBox,
    detect_difference_regions,
    difference_index_at,
    draw_found_differences,
    load_diff_answers,
)


_DIFF_GAME_TIME_LIMIT_SECONDS = 60
_LOCAL_PHOTO_INPUT_ENV = "COIN_APP_ENABLE_LOCAL_PHOTO_INPUT"


def is_local_photo_input_enabled(
    env: Mapping[str, str] | None = None,
    app_path: PurePath | None = None,
) -> bool:
    source_env = os.environ if env is None else env
    effective_path = Path(__file__).resolve() if app_path is None else app_path
    if effective_path.as_posix().startswith("/mount/src/"):
        return False
    if source_env.get("STREAMLIT_SHARING_MODE"):
        return False
    return source_env.get(_LOCAL_PHOTO_INPUT_ENV, "").strip().lower() in {
        "1",
        "true",
    }


local_photo_input_enabled = is_local_photo_input_enabled()

st.set_page_config(page_title="한국 동전 인식", page_icon="🪙")

st.title("한국 동전 인식")
if local_photo_input_enabled:
    st.caption(
        "로컬 실행 모드: 업로드·촬영 이미지는 처리 중 메모리에서만 사용하며 "
        "저장하거나 외부로 전송하지 않습니다."
    )
else:
    st.caption(
        "합성 예제 전용 모드: 개인정보 보호를 위해 파일 업로드와 카메라 입력이 "
        "비활성화되어 있습니다. 사용자 사진은 로컬 실행에서만 처리하세요."
    )
coin_tab, diff_tab = st.tabs(["동전 인식", "틀린 그림 찾기"])


def render_coin_recognition(allow_local_photo_input: bool) -> None:
    st.write("사진에서 10원, 50원, 100원, 500원 동전을 찾아 합계를 계산합니다.")
    st.info("동전 후보의 색상과 상대 크기로 액면을 추정합니다. 확정할 수 없는 후보는 '?'로 표시합니다.")

    if allow_local_photo_input:
        input_method = st.radio(
            "사진 입력 방법",
            ("예제", "파일 업로드", "카메라"),
            horizontal=True,
        )
    else:
        input_method = "예제"
        st.caption(
            "현재 모드에서는 저장소에 포함된 합성 예제만 사용할 수 있습니다. "
            "로컬에서 파일 업로드·카메라를 쓰려면 "
            f"`{_LOCAL_PHOTO_INPUT_ENV}=1` 환경변수로 실행하세요."
        )
    if input_method == "예제":
        example_directory = SAMPLE_IMAGES_DIR / "coins"
        example_images = sorted(example_directory.glob("coins_*.png"))
        if not example_images:
            st.error(f"예제 이미지를 찾을 수 없습니다: {example_directory}")
            return

        selected_image = st.selectbox(
            "예제 사진",
            example_images,
            format_func=lambda image_path: image_path.name,
        )
        image_bytes = selected_image.read_bytes()
        image_name = selected_image.name
    elif input_method == "파일 업로드":
        uploaded_image = st.file_uploader(
            "동전 사진 선택",
            type=("png", "jpg", "jpeg"),
        )
        if uploaded_image is None:
            st.info("분석할 사진을 업로드해 주세요.")
            return

        image_bytes = uploaded_image.getvalue()
        image_name = uploaded_image.name
    else:
        captured_image = st.camera_input("동전 사진 촬영")
        if captured_image is None:
            st.info("카메라로 동전 사진을 촬영해 주세요.")
            return

        image_bytes = captured_image.getvalue()
        image_name = captured_image.name

    try:
        image = decode_image(image_bytes)
    except ValueError as error:
        st.error(f"이미지를 읽지 못했습니다: {error}")
        return

    try:
        candidates = detect_coin_candidates(image)
        classifications = classify_coin_candidates(image, candidates)
    except ValueError as error:
        st.error(
            f"이미지를 분석할 수 없습니다: {error} "
            "동전이 잘 보이고 사진이 충분히 크고 선명한지 확인해 주세요."
        )
        return

    denomination_by_candidate = {
        classification.candidate: classification.denomination
        for classification in classifications
    }
    recognized_counts = {
        denomination: sum(
            classification.denomination == denomination
            for classification in classifications
        )
        for denomination in DENOMINATIONS
    }
    summary = summarize_coin_counts(recognized_counts)
    unknown_count = sum(
        classification.denomination is None
        for classification in classifications
    )
    overlapping_pairs = find_overlapping_coin_pairs(candidates)
    preview = draw_coin_candidates(image, candidates, denomination_by_candidate)

    st.image(
        preview,
        caption=f"{image_name} - 검출 후보 {len(candidates)}개",
        width="stretch",
    )
    st.caption("빨간 원은 검출 후보이며, 숫자는 추정 액면입니다. '?'는 분류가 불확실하다는 뜻입니다.")

    columns = st.columns(6)
    for column, denomination in zip(columns, DENOMINATIONS):
        column.metric(f"{denomination}원", f"{summary.counts[denomination]}개")
    columns[4].metric("확정된 동전", f"{summary.count}개")
    columns[5].metric("확정 합계", f"{summary.total_won:,}원")
    if not candidates:
        st.warning(
            "동전 후보를 찾지 못했습니다. 동전이 사진 안에 모두 보이도록 가까이서 "
            "선명하게 촬영하고, 조명을 확인해 다시 시도해 주세요."
        )
    if unknown_count:
        st.warning(
            f"{unknown_count}개 후보의 액면을 확정하지 못했습니다. "
            "합계는 액면을 확인한 동전만 포함합니다. 동전을 겹치지 않게 놓고 "
            "밝고 선명하게 다시 촬영해 보세요."
        )
    if overlapping_pairs:
        st.warning(
            "동전 후보 영역이 서로 겹칩니다. 동전을 서로 떨어뜨려 놓고 다시 촬영하면 "
            "검출 결과가 좋아질 수 있습니다."
        )


@st.fragment(run_every=1)
def render_game_timer(started_at: float) -> None:
    remaining = math.ceil(
        _DIFF_GAME_TIME_LIMIT_SECONDS - (time.monotonic() - started_at)
    )
    if remaining <= 0:
        st.session_state["diff_game_status"] = "expired"
        st.rerun()
    st.metric("남은 시간", f"{remaining}초")


def render_difference_game() -> None:
    try:
        answers = load_diff_answers(DIFF_ANSWERS_PATH)
    except (OSError, ValueError) as error:
        st.error(f"틀린 그림 예제 정답을 읽지 못했습니다: {error}")
        return

    if any(
        not (DIFF_IMAGES_DIR / f"{answer.pair}_{suffix}.png").is_file()
        for answer in answers
        for suffix in ("a", "b")
    ):
        st.error(f"틀린 그림 예제 이미지를 찾을 수 없습니다: {DIFF_IMAGES_DIR}")
        return

    selected_pair = st.selectbox(
        "예제 쌍",
        [answer.pair for answer in answers],
        format_func=lambda pair: pair.replace("_", " "),
    )
    answer = next(answer for answer in answers if answer.pair == selected_pair)
    if st.session_state.get("diff_selected_pair") != answer.pair:
        st.session_state["diff_selected_pair"] = answer.pair
        st.session_state["diff_game_status"] = "idle"
        st.session_state["diff_found_indices"] = set()
        st.session_state["diff_feedback"] = None

    try:
        image_a = decode_image(
            (DIFF_IMAGES_DIR / f"{answer.pair}_a.png").read_bytes()
        )
        image_b = decode_image(
            (DIFF_IMAGES_DIR / f"{answer.pair}_b.png").read_bytes()
        )
        regions = detect_difference_regions(image_a, image_b)
    except (OSError, ValueError) as error:
        st.error(f"차이 영역을 분석하지 못했습니다: {error}")
        return

    if len(regions) != answer.n_diff:
        st.warning(
            f"영상 처리로 찾은 차이 후보는 {len(regions)}개입니다. "
            f"예제 정답은 {answer.n_diff}개이므로 게임을 시작할 수 없습니다."
        )
        return

    st.write("두 그림을 비교해 다른 곳을 찾아 A 그림을 클릭하세요.")
    status = st.session_state.get("diff_game_status", "idle")
    if status != "active":
        if status == "complete":
            st.success(f"모든 차이를 찾았습니다! {answer.n_diff}개를 찾았습니다.")
        elif status == "expired":
            st.warning("시간이 끝났습니다. 다시 시작해 보세요.")

        if st.button("60초 게임 시작", key="diff_game_start"):
            st.session_state["diff_game_status"] = "active"
            st.session_state["diff_game_started_at"] = time.monotonic()
            st.session_state["diff_found_indices"] = set()
            st.session_state["diff_last_click_time"] = None
            st.session_state["diff_feedback"] = None
        else:
            _display_difference_pair(image_a, image_b)
            st.caption("시작을 누르면 제한 시간 60초가 시작됩니다.")
            return

        status = st.session_state["diff_game_status"]

    if status == "active":
        started_at = st.session_state["diff_game_started_at"]
        render_game_timer(started_at)
        found_indices = set(st.session_state["diff_found_indices"])
        st.write(f"찾은 차이: {len(found_indices)} / {answer.n_diff}")
        st.progress(len(found_indices) / answer.n_diff)

        image_a_with_markers = draw_found_differences(
            image_a,
            regions,
            found_indices,
        )
        columns = st.columns(2)
        with columns[0]:
            st.write("A 그림 — 클릭해서 답하기")
            click = streamlit_image_coordinates(
                image_a_with_markers,
                width="stretch",
                key=f"diff-click-{answer.pair}-{started_at}",
                cursor="crosshair",
            )
        with columns[1]:
            st.write("B 그림")
            st.image(image_b, width="stretch")

        _handle_difference_click(click, image_a, answer, regions)
        feedback = st.session_state.get("diff_feedback")
        if feedback is not None:
            message_type, message = feedback
            getattr(st, message_type)(message)


def _handle_difference_click(
    click: object,
    image: RgbImage,
    answer: DiffAnswer,
    regions: list[DifferenceBox],
) -> None:
    if not isinstance(click, dict):
        return

    event_time = click.get("unix_time")
    if not isinstance(event_time, int):
        return
    if event_time == st.session_state.get("diff_last_click_time"):
        return
    st.session_state["diff_last_click_time"] = event_time

    x = click.get("x")
    y = click.get("y")
    display_width = click.get("width")
    display_height = click.get("height")
    values = (x, y, display_width, display_height)
    if any(type(value) not in (int, float) for value in values):
        st.session_state["diff_feedback"] = (
            "error",
            "클릭 좌표를 읽지 못했습니다. 다시 클릭해 주세요.",
        )
        st.rerun()
    if display_width <= 0 or display_height <= 0:
        st.session_state["diff_feedback"] = (
            "error",
            "이미지 크기를 읽지 못했습니다. 다시 클릭해 주세요.",
        )
        st.rerun()

    image_x = min(
        image.shape[1] - 1,
        max(0, int(x * image.shape[1] / display_width)),
    )
    image_y = min(
        image.shape[0] - 1,
        max(0, int(y * image.shape[0] / display_height)),
    )
    region_index = difference_index_at(regions, image_x, image_y)
    if region_index is None:
        st.session_state["diff_feedback"] = ("error", "틀렸어요. 다시 찾아보세요.")
    else:
        found_indices = set(st.session_state["diff_found_indices"])
        if region_index in found_indices:
            st.session_state["diff_feedback"] = ("info", "이미 찾은 차이입니다.")
        else:
            found_indices.add(region_index)
            st.session_state["diff_found_indices"] = found_indices
            st.session_state["diff_feedback"] = ("success", "맞았어요!")
            if len(found_indices) == answer.n_diff:
                st.session_state["diff_game_status"] = "complete"
                st.rerun()

    st.rerun()


def _display_difference_pair(image_a: RgbImage, image_b: RgbImage) -> None:
    columns = st.columns(2)
    with columns[0]:
        st.write("A 그림")
        st.image(image_a, width="stretch")
    with columns[1]:
        st.write("B 그림")
        st.image(image_b, width="stretch")


with coin_tab:
    render_coin_recognition(local_photo_input_enabled)

with diff_tab:
    render_difference_game()
