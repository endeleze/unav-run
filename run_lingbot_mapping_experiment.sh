#!/usr/bin/env bash
set -euo pipefail

DATA_BASE="/mnt/data/UNav-IO"
BASE_TEMP_ROOT="${DATA_BASE}/temp"
BASE_FINAL_ROOT="${DATA_BASE}/data"
EXP_TEMP_ROOT="${DATA_BASE}/temp_lingbot"
EXP_FINAL_ROOT="${DATA_BASE}/data_lingbot"

FEATURE_MODEL="${FEATURE_MODEL:-DinoV2Salad}"
PLACE="${PLACE:-New_York_City}"
BUILDING="${BUILDING:-LOH}"
FLOOR="${FLOOR:-9_floor}"
FPS="${FPS:-2}"
FIRST_K="${FIRST_K:-}"
STRIDE="${STRIDE:-1}"
YAW_DEG="${YAW_DEG:-0}"
PITCH_DEG="${PITCH_DEG:-0}"
FOV_DEG="${FOV_DEG:-90}"
PERSPECTIVE_WIDTH="${PERSPECTIVE_WIDTH:-1024}"
PERSPECTIVE_HEIGHT="${PERSPECTIVE_HEIGHT:-576}"
NUM_PERSPECTIVES="${NUM_PERSPECTIVES:-1}"
LINGBOT_MODE="${LINGBOT_MODE:-streaming}"
LINGBOT_CHECKPOINT="${LINGBOT_CHECKPOINT:-/mnt/data/checkpoints/lingbot-map/lingbot-map-long.pt}"

PYTHON="${PYTHON:-/home/unav/miniconda3/envs/unav/bin/python}"
UNAV_REPO="${UNAV_REPO:-/home/unav/Desktop/unav}"
LINGBOT_REPO="${LINGBOT_REPO:-/home/unav/Desktop/lingbot-map}"
UNAV_RUN_REPO="${UNAV_RUN_REPO:-/home/unav/Desktop/unav-run}"

SOURCE_VIDEO="${SOURCE_VIDEO:-${BASE_TEMP_ROOT}/${PLACE}/${BUILDING}/${FLOOR}/${FLOOR}.mp4}"
EXP_FLOOR_TEMP="${EXP_TEMP_ROOT}/${PLACE}/${BUILDING}/${FLOOR}"
EXP_FLOOR_FINAL="${EXP_FINAL_ROOT}/${PLACE}/${BUILDING}/${FLOOR}"
LINGBOT_INPUT_ROOT="${EXP_FLOOR_TEMP}/lingbot_input_yaw${YAW_DEG}_pitch${PITCH_DEG}"
LINGBOT_PERSPECTIVE_DIR="${LINGBOT_INPUT_ROOT}/perspective_frames"
LINGBOT_PANO_DIR="${LINGBOT_INPUT_ROOT}/pano_keyframes"

mkdir -p "${EXP_FLOOR_TEMP}" "${EXP_FLOOR_FINAL}" "${EXP_FINAL_ROOT}"
ln -sf "${SOURCE_VIDEO}" "${EXP_FLOOR_TEMP}/${FLOOR}.mp4"

if [[ ! -e "${EXP_FINAL_ROOT}/parameters" ]]; then
  ln -s "${BASE_FINAL_ROOT}/parameters" "${EXP_FINAL_ROOT}/parameters"
fi
if [[ ! -e "${EXP_FINAL_ROOT}/scale.json" ]]; then
  ln -s "${BASE_FINAL_ROOT}/scale.json" "${EXP_FINAL_ROOT}/scale.json"
fi
if [[ ! -e "${EXP_FLOOR_FINAL}/floorplan.png" ]]; then
  ln -s "${BASE_FINAL_ROOT}/${PLACE}/${BUILDING}/${FLOOR}/floorplan.png" "${EXP_FLOOR_FINAL}/floorplan.png"
fi

EXTRACT_ARGS=(
  "${UNAV_RUN_REPO}/extract_lingbot_perspective_sequence.py"
  --video_path "${SOURCE_VIDEO}"
  --perspective_dir "${LINGBOT_PERSPECTIVE_DIR}"
  --pano_dir "${LINGBOT_PANO_DIR}"
  --fps "${FPS}"
  --stride "${STRIDE}"
  --yaw_deg "${YAW_DEG}"
  --pitch_deg "${PITCH_DEG}"
  --fov_deg "${FOV_DEG}"
  --width "${PERSPECTIVE_WIDTH}"
  --height "${PERSPECTIVE_HEIGHT}"
  --overwrite
)
if [[ -n "${FIRST_K}" ]]; then
  EXTRACT_ARGS+=(--first_k "${FIRST_K}")
fi

cd "${UNAV_RUN_REPO}"
PYTHONPATH="${UNAV_REPO}" "${PYTHON}" "${EXTRACT_ARGS[@]}"

LINGBOT_ARGS=(
  "${LINGBOT_REPO}/tools/lingbot_unav_runner.py"
  --model_path "${LINGBOT_CHECKPOINT}"
  --image_folder "${LINGBOT_PERSPECTIVE_DIR}"
  --keyframe_source_folder "${LINGBOT_PANO_DIR}"
  --input_yaw_deg "${YAW_DEG}"
  --output_dir "${EXP_FLOOR_TEMP}/lingbot_map"
  --mode "${LINGBOT_MODE}"
  --use_sdpa
  --overwrite
)

cd "${LINGBOT_REPO}"
"${PYTHON}" "${LINGBOT_ARGS[@]}"

cd "${UNAV_RUN_REPO}"
PYTHONPATH="${UNAV_REPO}" "${PYTHON}" "${UNAV_RUN_REPO}/run_mapper_stage25_lingbot.py" \
  "${EXP_TEMP_ROOT}" \
  "${EXP_FINAL_ROOT}" \
  "${FEATURE_MODEL}" \
  "${PLACE}" \
  "${BUILDING}" \
  "${FLOOR}" \
  --slam-dirname lingbot_map \
  --num-perspectives "${NUM_PERSPECTIVES}"
