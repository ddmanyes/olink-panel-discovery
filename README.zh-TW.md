# olink-panel-discovery

*[English](README.md)*

在 Olink NPX 資料裡找候選蛋白標記——差異分析、GO/GSEA 富集、分類效能——
設計目標是：**你報出來的 AUC，是換一批人之後還站得住的那一個。**

```bash
pip install git+https://github.com/ddmanyes/olink-panel-discovery.git
olink-panel init ~/analysis/my-cohort   # 建立慣例目錄
olink-panel demo                        # 用合成資料完整跑一遍
```

## 為什麼有這個套件

小樣本蛋白質組學有一種固定的失敗方式：拿手上全部的人去排序幾千個蛋白、挑出最好的幾個、
做交叉驗證、然後發表一個 0.95 以上的 AUC。那個「保留」的 fold 從來沒被保留過——它參與了
選特徵。數字換一批人就不見，而等你發現時，論文、panel 和麻煩都已經在了。

這個套件的作法是把那個失敗**變成可以量測的東西**，而不是宣稱「原則上可以避免」。

```python
from olink_panel import synth
from olink_panel.validation import optimism_gap, batch_only_control

data = synth.make_dataset(n_true_signal=0, effect_size=0.0)   # 裡面完全沒有訊號

optimism_gap(data, positive="case")
# {'honest_auc': 0.52, 'optimistic_auc': 0.86, 'optimism_gap': 0.34}
```

**永遠給兩個數字。** 樂觀的那個，是有洩漏的 pipeline 在一份什麼都沒有的資料上會報出來的值。

```python
batch_only_control(data, batch_column="batch").auc
```

同一條流程，改成預測「哪一批」而不是預測結果。**如果批次比生物學更好預測，這個發現是技術性的。**
只要檢體跨過一片以上的盤、一次以上的上機或一個以上的中心，就該跑這一條。

`olink-panel demo --batch-effect 2` 就是在演練這件事：outcome AUC 看起來還行，
批次對照卻到 0.999，而 CLI 會直接把它印出來。

## 模組

| 模組 | 用途 |
| --- | --- |
| `contracts` | 輸入契約，開頭檢查一次 |
| `differential` | 逐 assay 對比與 BH FDR，crude **與**共變數校正並列 |
| `enrichment` | 以 panel 為 background 的 GO 過度表現，以及 prerank GSEA |
| `validation` | Nested CV、故意做錯的洩漏對照、批次陰性對照 |
| `resampling` | 分層 bootstrap 區間；置換與隨機 panel 兩種參照帶 |
| `stratified` | 依盤或中心切分、跨層一致性、跨層轉移 |
| `selection` | LASSO、穩定度選取、Boruta，以及「必須有共識」這條規則 |
| `plots` | 七張報告用圖，每張都綁著會跟著走的 caption |
| `report` | 沒有限制章節就不 render 的 Markdown 骨架 |
| `layout` | 慣例專案目錄，與一份擋掉資料的 `.gitignore` |
| `synth` | 已知 ground truth 的合成資料；所有範例與測試都用它 |

**模組彼此獨立。** 沒有任何一個假設另一個先被呼叫過，沒有任何一個在呼叫之間持有狀態，
而且只有 `report.save()`、`CaptionedFigure.save()` 與 `ProjectLayout.create()` 會碰檔案系統——
所以你可以只拿一個函式，也可以整套拼起來。

選用套件：`[viz]` 出圖，`[enrichment]` 跑 GO/GSEA。

## 詳細文件

細節文件只有英文版——一個人維護雙語文件必然會漂移，而漂移的文件比只有英文更糟。

| | |
| --- | --- |
| [一條完整流程](docs/pipeline.md) | 八個步驟、輸入契約，以及所有進入點的一覽表 |
| [圖表](docs/figures.md) | 七張圖、caption 為什麼要獨立成檔，以及圖遵守的規範 |
| [專案結構](docs/project-layout.md) | 原始資料、結果、圖、報告各放哪，哪些會進 git |
| [設計說明](docs/design-notes.md) | 統計上的判斷、agent skills、以及刻意不做的事 |

## 永遠不放真實資料

這裡每一個範例都是合成的。`tools/check_no_data.py` 跑在 CI——排在測試**之前**，因為外洩比
測試失敗嚴重——也跑在 pre-commit。它會擋下任何被追蹤的資料型檔案，以及原始碼裡的研究專屬
識別字。`.gitignore` 是方便，那支腳本才是閘門。

## 授權

Apache-2.0。Copyright 2026 Chan Chi Ru。見 `LICENSE` 與 `NOTICE`。

獨立開發。不含任何屬於雇主或客戶的資料、結果、檢體識別碼、蛋白 panel、廠商名稱或研究設計。
