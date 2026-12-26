# 在租用的機器或自己的伺服器上執行

[English](servers.md)

| 想做的事 | 需要的機器 |
|---|---|
| 重算所有成績：`uv run reproduce.py` | 任何電腦，不需要顯示卡 |
| 重跑評估、錄示範 | Linux，具光追核心之 NVIDIA GPU（已於 RTX 6000 Ada 與 L40S 驗證），驅動 570 或 580。A100／H100 無法算繪相機 |
| 只用錄好的資料訓練 | 任何 NVIDIA 顯示卡，A100 也可以 |

## 租用的機器

1. 租用 **虛擬機**（Ubuntu 24.04、**NVIDIA RTX 6000 Ada** 或 L40S），優先選擇內建驅動 580 的 Isaac Sim VM 映像檔。不要選容器，容器無法更換主機驅動。
2. 用 SSH 登入後執行：

   ```bash
   sudo apt update && sudo apt install -y git gh ffmpeg tmux
   curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
   git clone https://github.com/wajason/tabletop-policy-lab.git && cd tabletop-policy-lab
   bash rtx/replace_driver.sh                      # 驅動已是 570 或 580 時會自動跳過
   bash rtx/run.sh setup                           # 安裝模擬器（約 20 GB），最後自動測試相機繪圖
   ```
3. 從 Hugging Face 下載最終檢查點（或把 `checkpoints.zip` 傳進專案根目錄）：
   ```bash
   hf download wajason/tabletop-cutlery-dp --local-dir checkpoints/cutlery
   hf download wajason/tabletop-sequence-dp --local-dir checkpoints/sequence
   ```
4. 在 `tmux` 裡執行避免斷線中斷：先 `tmux new -s run`，再 `uv run reproduce.py eval`（或 `compare`）。
5. 釋放機器前先把結果抓回本機：`scp -P <連接埠> -r <使用者>@<主機>:tabletop-policy-lab/outputs/rtx .`

換過驅動程式後不要重新開機。機器釋放後，上面的檔案全部消失。

## 自己的伺服器

先用 `nvidia-smi` 確認顯示卡有光追核心、驅動程式是 570 或 580，再從上面 `curl` 那一行開始做，跳過 `replace_driver.sh`。`setup` 會安裝幾個系統套件，需要 `sudo`。

## 出問題時

| 訊息或現象 | 原因與解法 |
|---|---|
| `Vulkan does not see the NVIDIA GPU` | 顯示卡或容器不支援繪圖：改用 L40S 或 RTX 顯示卡的虛擬機 |
| 模擬器在開始繪圖時當掉 | 驅動程式是 590 以上：改用 570 或 580 |
| 顯示記憶體不足 | 一個模擬器約需 8 GB。關掉其他程式，或單獨評估時設定 `NUM_ENVS=8` |
| 連線中斷 | 再執行一次同樣的指令，做完的步驟會自動跳過 |
