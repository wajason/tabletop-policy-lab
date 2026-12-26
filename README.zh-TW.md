# Tabletop Policy Lab

[English](README.md) · **TAICA Physical AI 課程專題 — 第一組**（蕭語柔、温柏皓、余沛承、黃琮竣）

於 NVIDIA Isaac Sim 訓練 7 自由度 Franka 機械手臂執行兩項視覺語言操作任務。所有最終政策**僅輸入**雙相機 RGB 畫面（前方＋手腕）、9 維關節角度與文字指令，不使用物件真實座標。

<p align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/media/cutlery_demo.gif" alt="餐具擺放展示" width="100%"><br>
        <b>基本任務 — 餐具擺放</b><br>
        <code>243/256 (94.9%)</code> · 公開種子 42，僅跑一次
      </td>
      <td align="center" width="50%">
        <img src="docs/media/sequence_demo.gif" alt="依序放兩塊積木展示" width="100%"><br>
        <b>進階任務 — 依指令順序收兩塊積木</b><br>
        <code>239/256 (93.4%)</code> · 順序錯誤 <b>0/256</b>
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/media/3models_compare.gif" alt="三模型同起點對照" width="88%"><br>
        <b>三模型同起點對照（依序放置，種子 7）</b><br>
        Diffusion Policy 成功（<code>64/64 = 100.0%</code>）vs. ACT（<code>43/64 = 67.2%</code>）與 SmolVLA（<code>37/64 = 57.8%</code>）
      </td>
    </tr>
  </table>
</p>

## 核心成績

| 任務 / 實驗 | 評估條件 | 成績 | 關鍵指標 |
|---|---|---|---|
| **餐具擺放**（基本任務） | 公開種子 42、256 回合、只跑一次 | **256 回合成功 243 回合（94.9%）** | 40 秒內叉左刀右放定位 |
| **依序放兩塊積木**（進階任務） | 公開種子 42、256 回合、只跑一次 | **256 回合成功 239 回合（93.4%）** | 順序錯誤 **0/256**；第一次夾對第一塊 **256/256** |
| **超範圍壓力測試**（起點 $\pm 7$ cm） | 驗證種子 7、64 回合（超出訓練範圍 2 cm） | **53/64 (82.8%)** | 順序錯誤 **0/64**；第一次夾對第一塊 **64/64** |

**三種模型以相同示範與相同起點比較**（驗證種子 7，每任務相同 64 起點）：

| 模型 | 餐具擺放 | 依序放兩塊積木 | 訓練步數（餐具 / 依序） |
|---|---|---|---|
| **Diffusion Policy**（最終採用） | **64 回合成功 61 回合（95.3%）** | **64 回合成功 64 回合（100.0%）** | 60,000 / 60,000 |
| **ACT** | 64 回合成功 52 回合（81.3%） | 64 回合成功 43 回合（67.2%） | 7,500 / 30,000 |
| **SmolVLA** | 64 回合成功 39 回合（60.9%） | 64 回合成功 37 回合（57.8%） | 2,500 / 10,000 |

## 三大核心洞察

1. **示範的可觀測性比自身成功率更關鍵：** 依速度煞車的示範程式 v5 自身達 100%，但教出的政策僅 41.0%；改採純位置馬可夫規則、移除停頓與 DART 偏移修正後，相同模型由 43/256 升至 255/256（低維）與 243/256（影像）。
2. **子句切分單位向量解決順序塌縮：** 整句嵌入使相反順序距離僅 `0.076`；於 `", then"` 切開編碼後拉開至 `0.591`，達成 **0/256 順序錯誤**。
3. **邊際覆蓋會遮蔽組合缺口：** 通過課程全部邊際軸的資料，在目標與位置有組合缺口時仍由 91.8% 跌至 53.9%（$p = 3.7\times10^{-22}$），可由我們新增的 `Task Target` 與 `Object Relation` 面向直接揭露。

## 資料集與最佳檢查點（Hugging Face）

| 資源 | Hugging Face 連結 | Commit |
|---|---|---|
| **餐具相機資料集**（377 回合，LeRobot v3） | [wajason/tabletop-cutlery-img](https://huggingface.co/datasets/wajason/tabletop-cutlery-img) | `f4193fe` |
| **依序放置相機資料集**（376 回合，LeRobot v3） | [wajason/tabletop-sequence-img](https://huggingface.co/datasets/wajason/tabletop-sequence-img) | `f15d4b2` |
| **最佳餐具檢查點**（Diffusion Policy，243/256） | [wajason/tabletop-cutlery-dp](https://huggingface.co/wajason/tabletop-cutlery-dp) | `1701685` |
| **最佳依序放置檢查點**（Diffusion Policy，239/256） | [wajason/tabletop-sequence-dp](https://huggingface.co/wajason/tabletop-sequence-dp) | `b6a3f15` |

## 快速開始與重現

### 1. 核對全部 100 項成績（數秒完成，不需 GPU，支援 Linux/macOS/Windows）

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # 首次安裝 uv
git clone https://github.com/wajason/tabletop-policy-lab.git && cd tabletop-policy-lab
uv run reproduce.py
```

### 2. 執行模擬評估或完整訓練（Linux + NVIDIA RTX 顯示卡）

需具光追核心之 NVIDIA RTX 顯示卡（已於 **NVIDIA RTX 6000 Ada** 48 GB 與 L40S 驗證，驅動 570 或 580；A100/H100 僅支援訓練與低維模擬）。首次執行將自動安裝 Isaac Sim（`.venv-sim`，約 20 GB）。

```bash
# 從 Hugging Face 下載兩個最終最佳檢查點（或將 checkpoints.zip 置於專案根目錄）
hf download wajason/tabletop-cutlery-dp --local-dir checkpoints/cutlery
hf download wajason/tabletop-sequence-dp --local-dir checkpoints/sequence

# 重跑正式公開評估（每任務 256 回合）
uv run reproduce.py eval

# 重跑三模型比較（需全部 6 個檢查點）或從頭錄製與訓練（需約 250 GB 空間）
uv run reproduce.py compare
uv run reproduce.py train
```

## 專案結構

| 路徑 | 說明 |
|---|---|
| [`reproduce.py`](reproduce.py) | 單一入口（`check`、`eval`、`compare`、`train`） |
| [`docs/reproducibility.md`](docs/reproducibility.md) | 版本、種子、超參數與單步指令 |
| [`docs/ordered_blocks.md`](docs/ordered_blocks.md) | 依序放置任務定義、知識本體面向與子句切分編碼 |
| [`docs/methods.md`](docs/methods.md) | 自寫示範程式、覆蓋檢查與分析工具清單（`scripts/cp/`） |
| [`docs/servers.zh-TW.md`](docs/servers.zh-TW.md) | 工作站與雲端 GPU 逐步架設指南 |
| [`packages/`](packages/) | 模擬任務、示範程式與知識本體覆蓋驗證器 |
| [`my_specs/`](my_specs/README.md) · [`eval/`](eval/) · [`profiles/`](profiles/) | 覆蓋規格、評估設定與資料蒐集設定檔 |
| [`experiments/`](experiments/) · [`rtx/`](rtx/README.md) | 模型訓練與 RTX 相機錄製／評估腳本 |
| [`results/`](results/README.md) | 支撐全部 100 項成績之逐回合原始紀錄 |

## 授權

MIT，詳見 [LICENSE](LICENSE)。模擬任務、覆蓋驗證基礎與 `scripts/rollout.py` 以課程 MIT 授權程式為基礎延伸，所有新增模組皆列於 [`docs/methods.md`](docs/methods.md)。
