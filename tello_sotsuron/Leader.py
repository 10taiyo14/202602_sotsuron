import tellopy
import time
import traceback

# ===== パラメータ ===== 2025/12/11時点
SPEED_LR = 25      # 左右の速度（-100〜100）
MOVE_TIME = 5.0    # 片道の移動時間 [秒]
PAUSE_TIME = 7     # 端で止まる時間 [秒]
CYCLE_NUM = 2      # 往復回数

def main():
    drone = tellopy.Tello()

    try:
        # --- 接続 ---
        drone.connect()
        drone.wait_for_connection(60.0)

        print("接続OK。3秒後に離陸します。")
        time.sleep(3)

        # --- 離陸 ---
        drone.takeoff()
        time.sleep(5)  # 上昇して安定するまで待つ

        # --- 横方向のみ往復 ---
        for i in range(CYCLE_NUM):
            print(f"=== {i+1} 回目 右へ ===")
            drone.right(SPEED_LR)
            time.sleep(MOVE_TIME)
            drone.right(0)

            time.sleep(PAUSE_TIME)

            print(f"=== {i+1} 回目 左へ ===")
            drone.left(SPEED_LR)
            time.sleep(MOVE_TIME)
            drone.left(0)

            time.sleep(PAUSE_TIME)

        # --- 通常着陸 ---
        print("動作完了。着陸します。")
        drone.land()
        time.sleep(5)

    except KeyboardInterrupt:
        # ★ Ctrl+C で強制着陸 ★
        print("\nCtrl+C を検知。強制着陸します。")
        try:
            drone.land()
            time.sleep(3)
        except:
            pass

    except Exception as e:
        print("エラー発生:", e)
        traceback.print_exc()

        # 何かあっても一応着陸を試みる
        try:
            drone.land()
            time.sleep(3)
        except:
            pass

    finally:
        drone.quit()
        print("終了しました。")

if __name__ == "__main__":
    main()
