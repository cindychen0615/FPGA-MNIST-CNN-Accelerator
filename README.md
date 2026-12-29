# FPGA-Based MNIST CNN Accelerator on PYNQ-Z2

這是一個雙人 SoC 設計專題。我們在 PYNQ-Z2 上用 Verilog 實作兩層 INT8 卷積神經網路，將一張 28 × 28 的灰階手寫數字影像轉成 0 到 9 的分類結果。ARM 處理器負責準備影像與控制 AXI DMA，FPGA 負責從卷積到選出最高分類分數的全部推論運算。

我的貢獻:讓兩層卷積共用 **3 組平行乘加單元（MAC）**。在 Vivado 2022.1 完成synthesis後，整體設計符合 **50 MHz** 的時序要求，使用了 **16.58% 的 LUT** 和 **2.50% 的 BRAM**。

## 一張圖片如何完成辨識

```text
ARM 在 DDR 準備 784 個像素
        ↓
AXI DMA（MM2S）讀取影像
        ↓  196 筆 32-bit AXI4-Stream 資料
mnist_axis_top 解包並逐一寫入 Image RAM
        ↓
mnist_core 執行兩層卷積、池化、全連接與 Argmax
        ↓  1 筆 32-bit AXI4-Stream 結果
AXI DMA（S2MM）寫回 DDR
        ↓
ARM 讀取分類結果，透過 Jupyter Notebook 顯示
```

影像封包不含額外標頭。每筆 32-bit 資料放入 4 個像素，最低位元組對應第一個像素。接收端只在 `TVALID` 與 `TREADY` 同時為 1 時接受資料。解包期間，介面會拉低 `TREADY`，等 4 個像素都寫入 RAM 後再接收下一筆。

每筆輸入的 `TKEEP` 必須為 `0xF`，且只有第 196 筆的 `TLAST` 為 1。若封包格式有誤，控制器會等到封包結束，再回傳 `0xFFFFFFFF`。正常推論時，硬體只回傳預測類別，因此 ARM 不需要再比較 10 個分類分數。

## 模型與資料格式

尺寸依高度 × 寬度 × 通道數排列。兩層卷積都採用 3 × 3 核心、步幅 1，邊界補一圈 0。

| 階段 | 運算 | 輸出 |
| --- | --- | --- |
| 輸入 | 灰階影像量化 | 28 × 28 × 1 |
| Conv1 | 8 組濾波器、ReLU、重新量化 | 28 × 28 × 8 |
| Pool1 | 2 × 2 最大池化 | 14 × 14 × 8 |
| Conv2 | 16 組濾波器，每組涵蓋 8 個輸入通道 | 14 × 14 × 16 |
| Pool2 | 2 × 2 最大池化 | 7 × 7 × 16 |
| 全連接層 | 將 784 個特徵轉為分類分數 | 10 個分數 |
| Argmax | 選出分數最高的類別 | 1 個數字 |

## 硬體設計與取捨

### 三組 MAC 如何完成一次 3 × 3 卷積

每個處理單元（PE）固定負責卷積核心的一列。控制器用 `kx` 選擇欄位，三個 PE 同步更新各自的部分和（PSUM）。例如下圖中，三列的部分和分別為 8、20、32。當偏置為 0 時，重新量化前的卷積值為 60。圖中數值用於示範運算。

![三個 PE 逐欄累加，並在第 8 個時脈週期進行後處理](docs/MNIST_Conv1_PE.png)

控制器將讀取資料與乘加拆成兩個狀態。Conv1 的第 3、5、7 個時脈週期各完成 3 次乘加。Conv2 每切換一個輸入通道，仍保留先前的部分和，直到 8 個通道都算完。

| 每個卷積輸出值的工作量 | Conv1 | Conv2 |
| --- | ---: | ---: |
| 乘加次數 | 9 | 72 |
| 讀取週期 | 3 | 24 |
| 乘加週期 | 3 | 24 |
| 初始化與後處理週期 | 2 | 2 |
| 合計 | 8 週期 | 50 週期 |

以上週期數依 RTL 狀態轉移計算，不包含 DMA 傳輸。兩層共用相同的卷積硬體，代價是依序處理各欄與輸入通道。每次算完一個 2 × 2 池化視窗中的四個值，只將最大值寫入 RAM，省去儲存整張卷積輸出特徵圖的空間。

### 量化與控制

- **數值精度**　輸入與權重採用 INT8，乘積為 INT16，經符號延伸後用 INT32 累加。每層使用獨立的位移量，再將 ReLU 後的數值限制在 0 到 127。
- **卷積控制**　`C_INIT` 清除部分和並讀取偏置，`C_READ` 讀取像素與權重，`C_MAC` 平行乘加，`C_POST` 完成重新量化與最大池化比較。
- **分類控制**　全連接層逐類計算分數，`F_SCORE` 保留目前最高分及其類別。完成第 10 類後，核心更新 `result` 並拉高 `done`。

## 實作結果

下表為團隊在 PYNQ-Z2 上使用的整體 SoC 設計之 Vivado 實作報告摘要，資源數量包含整合後的 PL 邏輯。

| 指標 | 結果 |
| --- | ---: |
| PL 目標時脈 | 50 MHz（20 ns） |
| 最差 Setup Slack | +4.515 ns |
| 最差 Hold Slack | +0.031 ns |
| LUT | 8,818 / 53,200（16.58%） |
| FF | 6,672 / 106,400（6.27%） |
| BRAM | 3.5 / 140（2.50%） |
| 晶片總功耗估算 | 1.706 W |
| 接面溫度估算 | 44.7 °C |

功耗為 Vivado 在佈局繞線後的估算，信心水準為 Medium。其中 PS7 佔 1.527 W，總值包含 ARM 處理系統。

團隊在雙層卷積版本的測試中，記錄10個分類到 FPGA 推論相對於板上 ARM Python 實作約 **498 倍**的加速。這個數值取決於當時的軟體實作與計時範圍。此版本未附該次測試的原始計時紀錄。下方的 NumPy 比較程式可用來重新量測，結果應與原始紀錄分開報告。

## 原始碼導覽

| 檔案 | 功能 |
| --- | --- |
| [mnist_core.v](rtl/mnist_core.v) | CNN 資料路徑、九狀態 FSM、記憶體與分類運算 |
| [mnist_axis_top.v](rtl/mnist_axis_top.v) | AXI4-Stream 收發、解包、啟動核心與錯誤處理 |
| [tb_mnist_axis_top.sv](sim/tb_mnist_axis_top.sv) | 比對預測結果、模擬接收端暫停、測試 TLAST 過早與錯誤後恢復 |
| [train_export.py](train_export.py) | 用 PyTorch 訓練、校正量化尺度、匯出權重及模擬樣本 |
| [mnist_inference.ipynb](mnist_inference.ipynb) | 在 PYNQ 上載入硬體設計，透過 DMA 執行單張推論 |
| [MNIST_ARM.ipynb](MNIST_ARM.ipynb) | 以 NumPy 執行軟體推論，並可選擇與 FPGA 比較 |

## 如何執行

這是原始碼版本。預訓練參數、完整 Vivado Block Design 與板端部署檔需另行準備。

### 1. 產生權重和測試資料

在電腦上準備相容的 Python、PyTorch、torchvision 與 NumPy 環境，於專案根目錄執行以下指令。首次執行會下載 MNIST 資料集。

```bash
python train_export.py --epochs 3
```

訓練程式會在 `rtl/` 下產生六份權重與偏置檔、`mnist_params.vh`、`sample_image.mem` 及 `sample_expected.mem`，並更新根目錄推論 Notebook 中的範例影像與預期結果。請保留原本的相對路徑。

### 2. 執行 RTL 模擬

在 Vivado 將兩份 Verilog 檔與標頭加入設計，加入權重、偏置與測試用的記憶體初始化檔，並將 SystemVerilog 測試程式加入 Simulation Sources。指定 `tb_mnist_axis_top` 為模擬頂層，確認模擬器能讀取所有 `.mem` 後，執行 Behavioral Simulation。若測試正常結束，主控台會顯示 `ALL AXIS TESTS PASSED`。

### 3. 整合 SoC 並上板

在 Vivado 建立 Zynq PS、AXI DMA 與 `mnist_axis_top` 的 Block Design。DMA 使用 Simple Mode，收發串流寬度皆為 32 bits。PS 透過 GP 控制 DMA，DMA 透過 HP 存取 DDR。將 DMA 的 `M_AXIS_MM2S` 接到加速器的 `S_AXIS`，再將加速器的 `M_AXIS` 接回 DMA 的 `S_AXIS_S2MM`。推論程式預設 DMA 實例名稱為 `axi_dma_0`。

完成時脈、重置及位址配置後，驗證設計並產生 Bitstream。將同一次建置的 `mnist_cnn.bit`、`mnist_cnn.hwh` 和步驟 1 更新的推論 Notebook 放到板子上的同一個資料夾，開啟 Jupyter 依序執行。更換模型參數後，需重新建置使用該組參數的硬體。

### 4. 比較 ARM 與 FPGA

將 `rtl/` 內匯出的參數及樣本放在 ARM Notebook 旁的 `rtl/` 目錄，或另備含有 `x_test` 和 `y_test` 的 `mnist.npz` 作為測試資料。先執行 ARM 推論。若要比較速度，確認硬體採用同一組權重後，將最後一格的 `RUN_FPGA` 改成 `True`。

比較程式從同一批已量化的影像開始計時，直到取得預測類別。FPGA 路徑包含緩衝區複製、DMA 傳輸與結果讀回。程式先暖機，再取三次整批測量的中位數。確認兩邊預測類別一致後，再用 ARM 耗時除以 FPGA 路徑耗時計算加速倍數。
