# -*- coding: utf-8 -*-
"""
tello-dx-LR-3 (no-view / mode-based)
- PDFの仕様に合わせて「追従モード(FOLLOW)」「探索モード(SEARCH)」を明示的に実装
- 画面表示(cv2.imshow / waitKey)はすべて排除（処理を軽くするため）
"""

import time
import traceback
from pathlib import Path

import tellopy
import av
import cv2
import numpy as np
import torch
import winsound

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh, set_logging
from utils.torch_utils import select_device


# ====== パラメータ（必要に応じて調整  ） ======
WEIGHTS = 'runs/train/tello700_size320_epochs500/weights/best.pt'
IMGSZ = 320 #320

CONF_THRES = 0.25
IOU_THRES = 0.45
MAX_DET = 1
DEVICE = ''          # '' なら自動
HALF = False         # CPUならFalse推奨

CHANGE_W = 320
CHANGE_H = 240

# PDゲイン（元コードの値）
KP = 0.141 #0.141tello
KD = 0.35

DEADBAND_PX = 12          # 微小振動抑制（元コードの if -12<e<12 と同じ）
PROCESS_EVERY_N_FRAMES = 2  # 2フレームに1回推論（元コード踏襲）

N_SAMPLES = 600           # 収集フレーム数（元コード踏襲）
SKIP_FIRST_FRAMES = 100   # 起動直後の不安定なフレームをスキップ（元コード踏襲）

SAFE_MISS_FRAMES = 0    # 未検出が続いたときのフェイルセーフ（必要なら0で無効化）

MISS_TO_SEARCH = 10  # 連続未検出がこの回数を超えたらSEARCHへ


# ====== ログ ======
SPEED_LR = []
ERROR_LR = []


def stop_motion(drone: tellopy.Tello) -> None:
    """全軸停止（RCを0に）"""
    drone.up(0)
    drone.down(0)
    drone.left(0)
    drone.right(0)
    drone.forward(0)
    drone.backward(0)
    drone.clockwise(0)
    drone.counter_clockwise(0)

def beep_search():
    # SEARCH突入：短いビープを2回（見分けやすい）
    winsound.Beep(1200, 80)
    time.sleep(0.05)
    winsound.Beep(1200, 80)

def beep_follow():
    # FOLLOW復帰：短いビープ1回
    winsound.Beep(800, 120)

def safe_land(drone: tellopy.Tello) -> None:
    """停止→着陸（例外時にも呼べるように）"""
    try:
        stop_motion(drone)
        time.sleep(0.2)
        drone.land()
    except Exception:
        pass


def set_lr(drone: tellopy.Tello, speed_lr: int) -> None:
    """
    左右速度指令をTelloへ送る。
    元コードの符号規約を踏襲:
      speed_lr > 0 : left(speed)
      speed_lr < 0 : right(-speed)
    """
    speed_lr = int(np.clip(speed_lr, -100, 100))
    # 一度0にしてから片側だけ入れる（残留指令の防止）
    drone.left(0)
    drone.right(0)

    if speed_lr > 0:    
        drone.left(speed_lr)
    elif speed_lr < 0:
        drone.right(-speed_lr)


def pd_follow_speed(e_k: int, e_prev: int) -> int:
    """
    v_x^follow[k] = Kp*e[k] + Kd*(e[k]-e[k-1]) をそのまま実装（離散PD）
    """
    if -DEADBAND_PX < e_k < DEADBAND_PX:
        return 0
    v = KP * float(e_k) + KD * float(e_k - e_prev)
    return int(np.clip(int(round(v)), -100, 100))


def skip_frames(container: av.container.input.InputContainer, n_skip: int) -> None:
    """最初のn_skipフレームを捨てる（画面表示なし）"""
    if n_skip <= 0:
        return
    i = 0
    for _frame in container.decode(video=0):
        i += 1
        if i >= n_skip:
            break

@torch.no_grad()
def detect_and_control(
    weights: str = WEIGHTS,
    imgsz: int = IMGSZ,
    conf_thres: float = CONF_THRES,
    iou_thres: float = IOU_THRES,
    max_det: int = MAX_DET,
    device: str = DEVICE,
    half: bool = HALF,
    change_w: int = CHANGE_W,
    change_h: int = CHANGE_H,
) -> None:
    set_logging()

    device = select_device(device)
    half = bool(half and device.type != 'cpu')

    # --- load model ---
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz, s=stride)
    if half:
        model.half()

    # warmup
    if device.type != 'cpu':
        dummy = torch.zeros(1, 3, imgsz, imgsz, device=device)
        dummy = dummy.half() if half else dummy.float()
        _ = model(dummy)[0]

    # --- connect drone ---
    drone = tellopy.Tello()
    drone.connect()
    drone.wait_for_connection(60.0)

    container = av.open(drone.get_video_stream())

    # skip unstable frames (no view)
    skip_frames(container, SKIP_FIRST_FRAMES)

    print("接続OK。離陸します。")
    drone.takeoff()
    time.sleep(4.0)

    # skip again after takeoff
    print(f"[SKIP-2] start (after takeoff): {SKIP_FIRST_FRAMES} frames")
    skip_frames(container, SKIP_FIRST_FRAMES)

    # ===== 状態（モード遷移） =====
    mode = "SEARCH"                 # SEARCH / FOLLOW
    miss_frames = 0                 # 未検出継続フレーム
    last_seen_k = None              # 最後に検出できたフレーム番号
    last_vx_follow = 0              # v_x^follow[k_last] ＝ v_x^search の元
    e_prev = 0                      # e[k-1]

    # 推論間引き用
    frame_counter = 0
    k = 0                           # 「処理した」フレーム番号（ログ用）

    start = time.time()
    print("[START] 計測開始")
    prev_mode = mode

    try:
        for frame in container.decode(video=0):
            frame_counter += 1

            # Nフレームに1回だけ推論（元コード踏襲）
            if frame_counter % PROCESS_EVERY_N_FRAMES != 0:
                continue

            img0 = cv2.resize(np.array(frame.to_image()), (change_w, change_h))
            img0 = cv2.cvtColor(img0, cv2.COLOR_RGB2BGR)

            # letterbox -> tensor
            img = letterbox(img0, imgsz, stride=stride)[0]
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
            img = np.ascontiguousarray(img)

            img = torch.from_numpy(img).to(device)
            img = img.half() if half else img.float()
            img /= 255.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            pred = model(img, augment=False)[0]
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False, max_det=max_det)

            # 画像中心
            picture_w = img0.shape[1]
            picture_cx = int(picture_w // 2)

            detected = False
            center_x = None

            det = pred[0]
            if det is not None and len(det):
                detected = True
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()

                # 1つだけ取る（MAX_DET=1）
                *xyxy, conf, cls = det[0].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                center_x = x1 + (x2 - x1) // 2

            if detected and center_x is not None:
    # ===== FOLLOW =====
                mode = "FOLLOW"
                miss_frames = 0
                last_seen_k = k

                e_k = int(picture_cx - center_x)
                v_follow = pd_follow_speed(e_k, e_prev)
                e_prev = e_k

                last_vx_follow = v_follow
                set_lr(drone, v_follow)

                SPEED_LR.append(v_follow)
                ERROR_LR.append(e_k)

            else:
    # ===== SEARCH（未検出1回でも即）=====
                mode = "SEARCH"
                miss_frames += 1

                v_search = int(last_vx_follow)   # とりあえず直近FOLLOW速度を使う
                set_lr(drone, v_search)

                SPEED_LR.append(v_search)
                ERROR_LR.append(int(e_prev))

    # フェイルセーフ（未検出が続いたら着陸）
                if SAFE_MISS_FRAMES > 0 and miss_frames >= SAFE_MISS_FRAMES:
                    print(f"[SAFE] 未検出が {miss_frames} 回続いたので着陸します。")
                    break

    

            #ログ
            elapsed = time.time() - start
            if mode != prev_mode:
                print(f"[MODE CHANGE] t={elapsed:.2f}s k={k}: {prev_mode}->{mode} miss={miss_frames} last_seen={last_seen_k} v_last={last_vx_follow}")

                if mode == "SEARCH":
                    beep_search()
                elif mode == "FOLLOW":
                    beep_follow()
                prev_mode = mode

    finally:
        safe_land(drone)
        time.sleep(1.0)
        drone.quit()

        if elapsed > 0:
            print(f"処理フレーム数(k)={k}, FPS(推論間引き後の実効)={k/elapsed:.2f}")

        # ログ保存（必要ならコメントアウト）
        out_dir = Path("SPEED_LR")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_dir / "SPEED_LR_no_view.csv", np.array(SPEED_LR, dtype=int), delimiter=",")
        np.savetxt(out_dir / "ERROR_LR_no_view.csv", np.array(ERROR_LR, dtype=int), delimiter=",")


if __name__ == "__main__":
    detect_and_control()
