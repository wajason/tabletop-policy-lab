<div align="center">

# Tabletop Policy Lab

**評估回饋驅動的視覺運動模仿學習、組合覆蓋稽核與跨 GPU 可重現機器人操作基準**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LeRobot 0.4.4](https://img.shields.io/badge/LeRobot-0.4.4-FF9D00)](https://github.com/huggingface/lerobot)
[![Isaac Lab](https://img.shields.io/badge/NVIDIA-Isaac%20Sim%20%2F%20Lab-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Tests](https://img.shields.io/badge/tests-247%20passed-2EA44F)](tests/)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-2%20Checkpoints-FFD21E)](https://huggingface.co/wajason)
[![HF Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-2%20LeRobot%20v3-FFD21E)](https://huggingface.co/datasets/wajason/tabletop-cutlery-img)

[English](README.md) · [快速開始](#快速開始與重現) · [核心基準與跨 GPU 重現](#核心基準與跨-gpu-獨立重現) · [真實失敗解剖](#真實失敗機制解剖相機畫面證據) · [可復用工具箱](#可復用工程模組工具箱) · [Hugging Face 資源](#預訓練檢查點與資料集)

</div>

> **為什麼自身成功率 100% 的示範程式，教出來的視覺政策卻跌到 41%？**
> **Tabletop Policy Lab** 是一套建構於 NVIDIA Isaac Sim 與 LeRobot 的 7 自由度 Franka 機械手臂視覺操作基準與系統化除錯工具箱。所有最終政策**僅觀測**前方與手腕雙 RGB 相機、9 維關節角度與語言指令——完全不依賴真實物體座標。除了公開模型與資料集外，本專案完整開源評估回饋閉環：OWL/SHACL 組合覆蓋驗證、雙相機輔助空間定位頭、子句切分語言條件編碼、分階段失敗軌跡稽核，以及跨 GPU 成對重現驗證流程。

<p align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/media/cutlery_demo.gif" alt="餐具擺放四宮格隨機展示" width="100%"><br>
        <b>餐具擺放 — 4 組隨機起點與光線色溫同步展示</b><br>
        <code>243/256 (94.9%)</code> · 跨 GPU RTX 4090 重現：<code>249/256 (97.3%)</code>
      </td>
      <td align="center" width="50%">
        <img src="docs/media/sequence_demo.gif" alt="依序放兩塊積木四宮格多順序展示" width="100%"><br>
        <b>依序放兩塊積木 — 4 種不同順序與形狀／顏色說法</b><br>
        <code>239/256 (93.4%)</code> · 跨 GPU 512 回合順序錯誤 <b>0/512</b>
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/media/same_scene_3way.gif" alt="完全相同場景與光線、只改文字指令之三路對照" width="94%"><br>
        <b>語言指令接地鐵證 — 完全相同的起始場景與光線，只改變文字指令</b><br>
        三支影片第 0 幀方塊座標與光影完全一致，僅憑指令驅動手臂分別抓取綠、藍、紅積木（嚴格放開靜止 <code>256/256 = 100.0%</code>）
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/media/3models_compare.gif" alt="三模型同起點對照" width="90%"><br>
        <b>三種模型架構同起點對照（依序放置，驗證種子 7）</b><br>
        Diffusion Policy（<code>64/64 = 100.0%</code>）vs. ACT（<code>43/64 = 67.2%</code>）vs. SmolVLA（<code>37/64 = 57.8%</code>）
      </td>
    </tr>
  </table>
</p>

---

## 評估驅動閉環架構

多數模仿學習流程將資料錄製視為一次性工作；本專案每一輪改進皆由成對統計檢定與逐回合分階段軌跡稽核驅動：

```mermaid
flowchart LR
    A["馬可夫示範程式<br/>(純位置規則 + DART 偏移修正)"] --> B["OWL/SHACL 覆蓋稽核<br/>(位置 · 光線 · 相對關係 · 任務目標)"]
    B --> C["視覺政策訓練<br/>(雙 ResNet-18 + 輔助定位損失<br/>+ 子句切分 MiniLM 指令向量)"]
    C --> D["GPU 批次化評估<br/>(未修改 rollout.py 外層封裝<br/>+ 60 Hz 完整軌跡記錄)"]
    D --> E["分階段與成對檢定<br/>(精確 McNemar · Wilson 區間<br/>+ 跨 GPU 獨立重現)"]
    E -. "物理根因回饋" .-> A
```

---

## 核心基準與跨 GPU 獨立重現

所有正式成績皆於原生雲端環境完成 **256 個未見公開種子 42 起點**單次評估（A100 訓練；RTX 6000 Ada / L40S 原生繪圖評估），並於另一台 **NVIDIA RTX 4090（24 GB、驅動 575）Isaac Sim Docker 容器**使用相同公開評估檔獨立重跑（起始物體座標差異小於 $2\times 10^{-6}\,\text{m}$）：

| 任務與政策（`HF 版本`） | 原生雲端評估（RTX 6000 Ada / L40S） | 獨立 Docker 重現（RTX 4090 24 GB） | 合併（512 回合） | 精確 McNemar $p$ | 關鍵穩定性指標 |
|---|---|---|---|---|---|
| **餐具擺放**（`1701685`） | **243/256**（94.9%，[91.5, 97.0]） | **249/256**（97.3%，[94.5, 98.7]） | **492/512 (96.1%)** | `0.18` | 原 13 筆失敗僅 3 筆跨卡重複 |
| **依序放兩塊積木**（`b6a3f15`） | **239/256**（93.4%，[89.6, 95.8]） | **238/256**（93.0%，[89.2, 95.5]） | **477/512 (93.2%)** | `1.00` | 順序錯誤 **0/512** · 首夾全對 **512/512** |
| **超範圍壓力測試**（$\pm 7$ cm） | **53/64**（82.8%，[71.8, 90.1]） | —（驗證種子 7，超出訓練範圍 2 cm） | — | — | 順序錯誤 **0/64** · 首夾全對 **64/64** |

**多硬體與跨容器算力對照：** 純物理低維消融與 Diffusion Policy 訓練運行於 **NVIDIA A100**；相機錄製、多模型訓練與主線評估運行於 **NVIDIA RTX 6000 Ada / L40S** 原生環境；兩組已公開檢查點另於 **NVIDIA RTX 4090（24 GB、驅動 575）Docker 容器**獨立復現，統計上完全一致（$p = 0.18$ 與 $p = 1.00$）。

### 相同示範與相同起點之三架構比較

於每任務 **64 個相同驗證起點（種子 7）** 比較（批次 32；16 環境推論延遲於 A100 量測）：

| 模型架構 | 視覺骨幹 | 動作視野（預測 / 執行） | 推論延遲（16 環境） | 餐具擺放（種子 7） | 依序放置（種子 7） | 訓練步數（餐具 / 依序） |
|---|---|---|---:|---:|---:|---:|
| **Diffusion Policy**（最終採用） | 雙 ResNet-18 + Spatial Softmax + 輔助定位頭 | 16 / 8 | `569.1 ms` | **61/64 (95.3%)** | **64/64 (100.0%)** | 60,000 / 60,000 |
| **ACT** | ResNet-18（ImageNet 預訓練）+ 輔助定位頭 | 100 / 25 | `475.6 ms` | 52/64 (81.3%) | 43/64 (67.2%) | 7,500 / 30,000 |
| **SmolVLA** | 預訓練 SmolVLM2（4.5 億參數凍結） | 50 / 50 | `1778.8 ms` | 39/64 (60.9%) | 37/64 (57.8%) | 2,500 / 10,000 |

> **工程觀察（輕量 CNN 視覺政策 vs. VLA）：** 預訓練 VLM 擅長開放詞彙語意理解，但毫米級閉迴路桌面操作受制於**空間定位精度**（輔助頭達 `0.12–0.19 cm` 手腕誤差）與**控制延遲**（Diffusion Policy 比 SmolVLA 快 `3.1×`）。由於三組檢查點採用不同訓練步數，此表呈現實測檢查點的精度－延遲權衡，而非等算力條件下之架構排名。

---

## 真實失敗機制解剖（相機畫面證據）

跨 GPU 重現揭露大多數單次失敗不會重複（餐具僅 `3/13`、依序任務僅 `7/17`）。針對**結構性重複失敗**進行軌跡稽核，精準定位兩大剩餘瓶頸的物理根因：

<p align="center">
  <img src="docs/media/repro_failures_zh.jpg" alt="兩種可重複失敗機制之真實相機畫面證據" width="96%">
</p>

1. **餐具近距起點（相距 `8–10 cm`：`43/54 = 79.6%` 對 `>12 cm`：`375/382 = 98.2%`）：**
   當刀子位在手側 **6.5 cm** 內（張開夾指 `5.5 cm`＋刀半寬 `1.0 cm`），張開的遠側夾指會直接踩在刀柄上，把整隻夾爪撐高 **9.5 mm** 而於叉子上方空夾（抬起率僅 `2/9 = 22.2%` 對其餘近距起點 `43/45 = 95.6%`）。由於無碰撞示範程式刻意避開此狀態，補錄近距資料仍含零筆恢復範例（$p = 0.473$），這正解釋為何 6/7 次漏夾後夾爪全程緊閉未重開。
2. **依序放置（「紅三角形 → 綠拱橋」：`26/40 = 65.0%` 與 `27/40 = 67.5%` 對其餘五種 `≥ 97.7%`，Fisher $p \le 2.5\times10^{-8}$）：**
   收納盒 `(3.00, 0.80)`、藍圓柱 `(3.33, 0.82)` 與綠拱橋 `(3.45, 0.82)` 呈一直線。**唯獨「紅→綠」**在全部 40 回合返程皆正對藍圓柱（若先收走藍圓柱再抓綠拱橋，成功率高達 `55/56 = 98.2%`！）。手腕相機飛越藍圓柱時，失敗回合提早停在兩塊積木間的空隙空夾（原評估 `11/14`，$p=1.6\times10^{-7}$；重現 `7/11`，$p=2.6\times10^{-5}$；成功回合皆 `0/53`）。

---

## 四大核心研究洞察

1. **示範的可觀測性比自身成功率更關鍵：** 依速度煞車的示範程式 `v5` 自身成功率 100%，但教出的政策僅 **41.0%**；改採純位置馬可夫規則、移除停頓與 DART 偏移修正後，同模型由基準 `43/256` 躍升至 `255/256`（低維）與 `243/256`（雙相機）。
2. **子句切分單位向量無痛解決順序塌縮：** 整句嵌入使相反順序最小餘弦距離僅 `0.076`，放大 $\sqrt{384}$ 倍則壓制空間狀態（`193/256` 對 `253/256`）。於 `", then"` 切開編碼拉開至 `0.591`，達成跨 GPU **0/512 順序錯誤**。
3. **邊際覆蓋會遮蔽致命的組合缺口：** 通過**全部邊際覆蓋軸**的資料，在目標與位置存在組合缺口時仍由 **91.8% 跌至 53.9%**（$p = 3.7\times10^{-22}$），可由我們擴充的 OWL/SHACL `Task Target` 與 `Object Relation` 面向直接攔截。
4. **跨 GPU 重複評估區分隨機雜訊與結構弱點：** 單次評估揭露失敗「型態」，跨硬體成對重現才鎖定真正的困難起點；所有假設檢定皆逐次獨立計算，避免重複計數相同起點。

---

## 可復用工程模組工具箱

若你正在開發自己的 **LeRobot** 或 **Isaac Lab** 操作專案，以下獨立模組可直接拆走復用：

| 模組 | 檔案路徑 | 解決的核心痛點 |
|---|---|---|
| **組合覆蓋驗證器** | [`packages/data_verification/`](packages/data_verification/) · [`my_specs/`](my_specs/README.md) | 擴充 OWL/SHACL 知識本體驗證，新增 `Object Relation`（物件相對偏移）與 `Task Target`（`指令 × 位置`）面向 |
| **零開銷輔助空間定位頭** | [`scripts/cp/aux_position.py`](scripts/cp/aux_position.py) | 訓練期以模擬器真值引導雙 ResNet-18 定位（手腕誤差 `0.12 cm`），匯出時自動剝離，100% 相容原版 LeRobot |
| **子句切分語言條件編碼** | [`scripts/cp/text_embed.py`](scripts/cp/text_embed.py) · [`scripts/cp/add_text_embedding.py`](scripts/cp/add_text_embedding.py) | 透過 `observation.environment_state` 將具順序區分力的 `all-MiniLM-L6-v2` 向量注入 Diffusion Policy / ACT，無須改網路程式 |
| **GPU 批次化評估封裝器** | [`scripts/cp/rollout_policy_wrapper.py`](scripts/cp/rollout_policy_wrapper.py) | 包裝未修改的 `rollout.py`，提供 GPU 整批影像前處理、文字注入與 60 Hz 軌跡錄製（附位元一致單元測試） |
| **分階段軌跡與成對檢定工具** | [`scripts/cp/stage_report.py`](scripts/cp/stage_report.py) · [`scripts/cp/sequence_report.py`](scripts/cp/sequence_report.py) · [`scripts/cp/compare_paired.py`](scripts/cp/compare_paired.py) | 將每回合拆解為抬起／搬運／放置／盤子位移階段，自動執行精確 McNemar、Fisher 與 Wilson 信賴區間檢定 |

---

## 預訓練檢查點與資料集

所有資料集（LeRobot v3 格式）與最終 EMA 權重皆公開於 Hugging Face：

| 資源 | Hugging Face 連結 | 基準版本 | 重點指標 |
|---|---|---|---|
| **餐具相機資料集** | [wajason/tabletop-cutlery-img](https://huggingface.co/datasets/wajason/tabletop-cutlery-img) | `f4193fe` | 377 雙相機回合 · 28/28 位置、12/12 光線、16/16 相對關係 |
| **依序放置相機資料集** | [wajason/tabletop-sequence-img](https://huggingface.co/datasets/wajason/tabletop-sequence-img) | `f15d4b2` | 376 雙相機回合 · 27/27 位置、24/24 相對關係、24/24 任務目標 |
| **最佳餐具檢查點（DP）** | [wajason/tabletop-cutlery-dp](https://huggingface.co/wajason/tabletop-cutlery-dp) | `1701685` | 原評估 **243/256 (94.9%)** · RTX 4090 重現 **249/256 (97.3%)** |
| **最佳依序放置檢查點（DP）** | [wajason/tabletop-sequence-dp](https://huggingface.co/wajason/tabletop-sequence-dp) | `b6a3f15` | 原評估 **239/256 (93.4%)** · RTX 4090 **238/256 (93.0%)** · **0/512** 錯序 |

---

## 快速開始與重現

### 1. 一鍵驗證全部 100 項指標與 247 項測試（數秒完成、免 GPU、支援 Linux/macOS/Windows）

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # 首次安裝 uv
git clone https://github.com/wajason/tabletop-policy-lab.git && cd tabletop-policy-lab
uv run reproduce.py                               # 由原始紀錄重算全部 100 項數據
```

### 2. 執行 Isaac Sim 評估或端到端完整訓練（Linux + NVIDIA RTX GPU）

需具光追核心之 NVIDIA RTX 顯示卡（已於 **RTX 6000 Ada**、**RTX 4090** 與 **L40S**、驅動 570–580 驗證；A100/H100 支援訓練與低維物理模擬）。首次執行將於 `.venv-sim` 自動安裝 Isaac Sim（約 20 GB）。

```bash
# 直接自 Hugging Face 下載兩組最終最佳權重
hf download wajason/tabletop-cutlery-dp --local-dir checkpoints/cutlery
hf download wajason/tabletop-sequence-dp --local-dir checkpoints/sequence

# 重跑公開種子 42 評估（每任務 256 回合）
uv run reproduce.py eval

# 重跑三模型比較或從頭錄製與完整訓練（約需 250 GB 硬碟空間）
uv run reproduce.py compare
uv run reproduce.py train
```

---

## 工程路線圖（Roadmap）

- [ ] **DART 式空夾恢復示範資料集：** 直接從壓刀過高停住狀態（`>11.8 cm`）出發錄製「重新張開並側移重夾」之恢復軌跡。
- [ ] **障礙物與顏色歧義解耦實驗：** 於「紅→綠」測試中將藍圓柱移離盒至橋連線，獨立分離視覺障礙干擾與顏色稱呼效應。
- [ ] **System 2 + System 1 雙系統介面：** 串接低頻 VLM 高層規劃／異常重試監控（1–5 Hz）與本專案 60 Hz Diffusion Policy 底層控制器。

---

## 文件與目錄結構

| 路徑 | 說明 |
|---|---|
| [`reproduce.py`](reproduce.py) | 單一 CLI 入口（`check`、`eval`、`compare`、`train`） |
| [`docs/reproducibility.md`](docs/reproducibility.md) | 套件版本、隨機種子、超參數與單步指令 |
| [`docs/ordered_blocks.md`](docs/ordered_blocks.md) | 依序放置任務定義、知識本體面向與子句切分編碼 |
| [`docs/methods.md`](docs/methods.md) | 自寫示範程式、覆蓋檢查與 `scripts/cp/` 分析工具說明 |
| [`docs/servers.zh-TW.md`](docs/servers.zh-TW.md) | 工作站與雲端 GPU 逐步架設指南 |
| [`packages/`](packages/) · [`eval/`](eval/) · [`profiles/`](profiles/) | 模擬任務、示範程式、覆蓋驗證器與評估／蒐集設定檔 |
| [`experiments/`](experiments/) · [`rtx/`](rtx/README.md) · [`results/`](results/README.md) | 訓練腳本、RTX 評估腳本與支撐 100 項數據之原始紀錄 |

## 引用（Citation）

若本基準、覆蓋驗證器或除錯工具對你的研究有所幫助，歡迎引用：

```bibtex
@misc{tabletop_policy_lab_2026,
  title  = {Tabletop Policy Lab: Robot Learning from Evaluation Feedback in Isaac Sim},
  author = {Hsiao, Yu-Jou and Wen, Po-Hao and Yu, Pei-Cheng and Huang, Tsung-Chun},
  year   = {2026},
  url    = {https://github.com/wajason/tabletop-policy-lab}
}
```

## 作者與致謝

由 **TAICA Physical AI 第一組**（蕭語柔、温柏皓、余沛承、黃琮竣）共同開發。基於 MIT 授權之 [LeRobot](https://github.com/huggingface/lerobot)、[NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) 與課程基礎框架延伸，所有自研示範程式、任務、知識本體面向與分析模組詳列於 [`docs/methods.md`](docs/methods.md)。

## 授權

本專案採用 [MIT License](LICENSE) 授權釋出。
