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

### 一個幾乎每篇小樣本論文都會踩的坑

假設你有 40 位病人、40 位對照，每人測了 5000 個蛋白，要找出能區分兩組的標記。
標準做法是這四步：

1. 用**全部 80 個人**算出每個蛋白的 p 值，挑出最好的 20 個
2. 把這 20 個蛋白丟進模型
3. 做 5 折交叉驗證，得到 AUC 0.96
4. 發表

第 3 步看起來很嚴謹——每一折都留了「沒參與訓練」的測試資料。
**但第 1 步已經看過那 80 個人全部了。**

被挑中的那 20 個蛋白，是因為它們在**這 80 個人身上**剛好分得開才被選中的；
而每一折的測試資料，也是從這 80 個人裡切出來的。
所以測試資料從來沒有真正被保留過——它早就參與過「決定哪些蛋白值得看」。

問題在於：5000 個蛋白裡，就算全部都是純雜訊，總會有幾十個「剛好」在你手上這 80 個人身上
分得很開。挑出它們，等於在挑巧合。**換一批人，巧合就不見了。**

### 這個套件怎麼處理

不是叫你「小心一點」，而是**把高估的幅度直接算給你看**。

拿一份**完全沒有訊號**的資料——每個蛋白都是隨機數字，兩組之間沒有任何真實差異：

```python
from olink_panel import synth
from olink_panel.validation import optimism_gap

data = synth.make_dataset(n_true_signal=0, effect_size=0.0)

optimism_gap(data, positive="case")
```

回傳三個值：

| 值 | 意思 |
| --- | --- |
| `optimistic_auc` | 照上面那四步做會報出來的值——**很好看** |
| `honest_auc` | 把「挑蛋白」也放進交叉驗證**裡面**之後的值——**掉到擲硬幣附近** |
| `optimism_gap` | 兩者的差，也就是純粹由「先看過答案再挑」製造出來的部分 |

資料裡什麼都沒有，第一個數字卻漂亮得可以拿去投稿。
**所以一個 AUC 單獨出現時是無法判讀的**——這個套件的每個效能數字都成對給。

### 還有一個更常被忽略的陷阱

同一套流程，改成預測「這管檢體上的是哪一片盤」，而不是預測病人分組：

```python
from olink_panel.validation import batch_only_control

batch_only_control(data, batch_column="plate").auc
```

如果**盤比疾病更好預測**，那你找到的差異不是生物學，是儀器。
只要檢體跨過一片以上的盤、一次以上的上機、或一個以上的中心，就該跑這一條。

`olink-panel demo --batch-effect 2` 演練的正是這個情境：疾病的 AUC 看起來還不錯，
但批次對照**幾乎完美**，CLI 會直接把這句話印出來：

```text
batch is more predictable than the outcome — treat any finding as technical
```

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
