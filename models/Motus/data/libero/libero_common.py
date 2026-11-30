"""Constants and helpers shared by the LIBERO converter (training side) and the
LIBERO evaluation policy wrapper (inference side).

Everything that must be IDENTICAL between training data and live evaluation
lives here: the canvas geometry, the camera stacking order, the text prefix, the
qpos row layout ([state_t | action_{t-1}]) and the live-sim image orientation.

Canvas: Motus has only ever been trained at (H, W) = (384, 320) -- every config
in configs/ uses it -- so LIBERO keeps that canvas. The two 256x256 cameras are
stacked vertically (agentview on top, wrist below), which resize_with_padding
scales by 0.75 to 192x192 each, centered with 64 px of black on either side:

        320
    +---------+
    |  64|192|64
    |    |agt|      384 rows: agentview rows 0..191, wrist rows 192..383
    |    |wri|
    +---------+

Actions: LIBERO actions are OSC deltas for the NEXT step, not future states, so
the RoboTwin convention (action_i == qpos at a future index) must be shifted by
one row: row t of the qpos file stores [state_t (8) | action_{t-1} (7)] (row 0
repeats action_0).  RobotWinTaskDataset samples the condition frame c and reads
"actions" from rows c+1..c+chunk, which therefore yields action_c..action_{c+chunk-1}
= exactly the commands to execute starting from observation c.
"""

from __future__ import annotations

import numpy as np

# ---- geometry ----------------------------------------------------------------
CANVAS_HW = (384, 320)          # (height, width) fed to the Wan video expert
CAM_SIZE = 256                  # lerobot/libero renders both cameras at 256x256
STACK_ORDER = ("agentview", "wrist")   # top -> bottom

# ---- state / action layout ---------------------------------------------------
STATE_DIM = 8                   # eef_pos(3) + axis-angle(3) + gripper_qpos(2)
ACTION_DIM = 7                  # OSC delta(6) + gripper (+1 close / -1 open)
QPOS_DIM = STATE_DIM + ACTION_DIM   # one qpos row = [state_t | action_{t-1}]

# ---- text --------------------------------------------------------------------
TEXT_PREFIX = (
    "The whole scene is in a realistic, simulated style with two views: "
    "a fixed front camera on top and a wrist camera below. "
    "The Franka Panda robot is currently performing the following task: "
)


def make_instruction(task_language: str) -> str:
    return f"{TEXT_PREFIX}{task_language.strip()}"


# ---- image helpers -----------------------------------------------------------
def _resize_with_padding(frame: np.ndarray, target_size) -> np.ndarray:
    """Byte-for-byte the same algorithm as data/utils/image_utils.resize_with_padding
    (kept local so the converter can run in an env without decord/torch)."""
    import cv2

    target_height, target_width = target_size
    original_height, original_width = frame.shape[:2]
    scale = min(target_height / original_height, target_width / original_width)
    new_height = int(original_height * scale)
    new_width = int(original_width * scale)
    resized = cv2.resize(frame, (new_width, new_height))
    padded = np.zeros((target_height, target_width, frame.shape[2]), dtype=frame.dtype)
    y_off = (target_height - new_height) // 2
    x_off = (target_width - new_width) // 2
    padded[y_off:y_off + new_height, x_off:x_off + new_width] = resized
    return padded


try:  # prefer the repo implementation when importable (identical math)
    from data.utils.image_utils import resize_with_padding as _repo_resize_with_padding  # type: ignore

    resize_with_padding = _repo_resize_with_padding
except Exception:  # pragma: no cover - converter env without decord
    resize_with_padding = _resize_with_padding


def build_canvas(agentview_rgb: np.ndarray, wrist_rgb: np.ndarray) -> np.ndarray:
    """Stack agentview over wrist (both uint8 HWC RGB, dataset orientation) and
    letterbox into the Motus canvas. Returns uint8 [384, 320, 3] RGB."""
    if agentview_rgb.shape != wrist_rgb.shape:
        raise ValueError(f"camera shapes differ: {agentview_rgb.shape} vs {wrist_rgb.shape}")
    if agentview_rgb.dtype != np.uint8 or wrist_rgb.dtype != np.uint8:
        raise ValueError("build_canvas expects uint8 frames")
    stacked = np.concatenate([agentview_rgb, wrist_rgb], axis=0)   # [512, 256, 3]
    return resize_with_padding(stacked, CANVAS_HW)


def canvas_layout(cam_size: int = CAM_SIZE) -> dict:
    """Where each camera lands on the canvas (for gate checks)."""
    stacked_h, stacked_w = 2 * cam_size, cam_size
    scale = min(CANVAS_HW[0] / stacked_h, CANVAS_HW[1] / stacked_w)
    new_h, new_w = int(stacked_h * scale), int(stacked_w * scale)
    y_off = (CANVAS_HW[0] - new_h) // 2
    x_off = (CANVAS_HW[1] - new_w) // 2
    cam_h = new_h // 2
    return {
        "scale": scale, "x_off": x_off, "y_off": y_off, "cam_h": cam_h, "cam_w": new_w,
        "agentview": (y_off, y_off + cam_h, x_off, x_off + new_w),
        "wrist": (y_off + cam_h, y_off + new_h, x_off, x_off + new_w),
    }


def sim_to_dataset_orient(img: np.ndarray) -> np.ndarray:
    """Live robosuite frames are upside-down w.r.t. the OpenVLA-lineage datasets
    (lerobot/libero included): rotate 180 deg, return C-contiguous uint8."""
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8)[::-1, ::-1])


# ---- qpos row layout ---------------------------------------------------------
def make_qpos_rows(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """[T, 8] state + [T, 7] action -> [T, 15] rows [state_t | action_{t-1}]."""
    state = np.asarray(state, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    if state.ndim != 2 or action.ndim != 2 or state.shape[0] != action.shape[0]:
        raise ValueError(f"bad shapes state {state.shape} action {action.shape}")
    if state.shape[1] != STATE_DIM or action.shape[1] != ACTION_DIM:
        raise ValueError(f"expected state {STATE_DIM} / action {ACTION_DIM}, got {state.shape[1]} / {action.shape[1]}")
    shifted = np.concatenate([action[:1], action[:-1]], axis=0)   # row t <- action_{t-1}; row 0 <- action_0
    return np.concatenate([state, shifted], axis=1).astype(np.float32)


def split_qpos_rows(qpos: np.ndarray):
    """Inverse of make_qpos_rows for checks: returns (state [T,8], action_shifted [T,7])."""
    qpos = np.asarray(qpos)
    return qpos[:, :STATE_DIM], qpos[:, STATE_DIM:]


def binarize_gripper(actions: np.ndarray) -> np.ndarray:
    """lerobot/libero stores the raw robosuite gripper command (+1 close / -1 open);
    the env expects the same, so sign-binarize the regressed value."""
    a = np.asarray(actions, dtype=np.float32).copy()
    a[..., 6] = np.where(a[..., 6] > 0.0, 1.0, -1.0)
    return a
