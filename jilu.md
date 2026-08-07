# human_crop 实验记录（jilu）

方法统一为 **GAFIC**（AGFF + GACE，backbone=VGG16）。  
论文 Acc 为百分数；仓库 CSV 为 0–1。下表「实际」Acc 已换算成百分数，便于与论文同列对照。

项目根目录：`/home/yanghaotian/server_data/yanghaotian/human_crop`

---

## 0. 训练集 / 测试集路径

| 数据集 | 图像路径 | 标注路径 |
| :--- | :--- | :--- |
| **GAICD**（训练+测试） | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/GAICD/images` | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/GAICD/image_crop.json` |
| GAICD 划分 | — | `.../GAICD/original_data_split.json`，`.../GAICD/human_data_split.json` |
| **CPC**（训练） | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/CPC/images` | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/CPC/image_crop.json` |
| **FCDB**（测试） | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/FCDB/data` | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/FCDB/image_crop.json` |
| **FLMS**（测试） | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/FLMS/image` | `/home/yanghaotian/server_data/yanghaotian/human_crop/human_bboxes/FLMS/image_crop.json` |

---

## 1. GAICD 表（对齐论文 Table 3 格式）

Training Set = **GAICD**，Test = **GAICD**

| Method | Training Set | \(\overline{\mathrm{SRCC}}\uparrow\) | \(\overline{\mathrm{Acc}_5}\uparrow\) | \(\overline{\mathrm{Acc}_{10}}\uparrow\) |
| :--- | :--- | :---: | :---: | :---: |
| **GAFIC (论文 Ours)** | GAICD | **0.906** | **84.5** | **96.6** |
| GAFIC（实际·无 human 全量最好） | GAICD | 0.800 | 59.3 | 76.0 |
| GAFIC（实际·human 最好） | GAICD | 0.796 | 62.9 | 79.7 |
| GAFIC（实际·近次 PA+CP-conv） | GAICD | 0.787 | 58.1 | 74.0 |
| GAFIC（实际·近次·human） | GAICD | 0.782 | 58.7 | 77.7 |

**实际来源**

| 行 | CSV / 说明 |
| :--- | :--- |
| 无 human 全量最好 | `experiments/GAICD_PA_CP_repeat1.csv`：best srcc=0.800；best acc5=0.593；best acc10=0.760 |
| human 最好 | human_srcc=0.796（`GAICD_PA_CP_repeat1`）；human_acc5=0.629（`GAICD_CP-conv_repeat24`）；human_acc10=0.797（`GAICD_CP-conv_repeat41`） |
| 近次 PA+CP-conv | `experiments/GAICD_PA_CP-conv_repeat6.csv` |

---

## 2. CPC 表（对齐论文 Table 4 / FLMS 表格式）

Training Set = **CPC**

### 2.1 FCDB & FLMS（对齐论文对比表：Method | Training Set | IoU↑ | Disp↓）

| Method | Training Set | IoU↑ | Disp↓ |
| :--- | :--- | :---: | :---: |
| **GAFIC (论文 Ours，FCDB+FLMS 合并表)** | CPC | **0.7689** | **0.0512** |
| GAFIC（实际·FCDB 全量最好） | CPC | 0.7033 | 0.0753 |
| GAFIC（实际·FLMS 全量最好） | CPC | 0.8469 | 0.0356 |
| GAFIC（实际·human 最好） | CPC | 0.7423 | 0.0658 |
| GAFIC（实际·最近一次 FCDB，repeat42） | CPC | 0.6955 | 0.0762 |

**实际来源：** `experiments/CPC_PA_CP_repeat22.csv`（含 human / FCDB / FLMS 分列）；最近一次为 `experiments/CPC_PA_CP_repeat42.csv`（iou/disp 列为 FCDB）。

### 2.2 仅 FLMS（对齐论文复杂度表中的 IoU / Disp 列）

| Method | Training | IoU↑ | Disp↓ |
| :--- | :--- | :---: | :---: |
| VEN [32] | CPC | 0.837 | 0.041 |
| ASM-Net [34] | CPC | 0.849 | 0.039 |
| LVRN [30] | CPC | 0.843 | — |
| GAIC [1] | GAICD | 0.834 | 0.041 |
| CGS [35] | GAICD | 0.836 | 0.039 |
| CAC-Net [36] | FCDB | 0.854 | 0.033 |
| HCIC [6] | CPC | 0.850 | 0.034 |
| **GAFIC (论文 Ours)** | **CPC** | **0.853** | **0.031** |
| **GAFIC（实际）** | **CPC** | **0.8469** | **0.0356** |

---

## 3. GAFIC 总表（论文 vs 实际）

| Method | Training Set | Test Set | 指标 | 论文 | 实际最好 | 记录文件 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| GAFIC | GAICD | GAICD（无 human） | SRCC | 0.906 | 0.800 | `GAICD_PA_CP_repeat1.csv` |
| GAFIC | GAICD | GAICD（无 human） | Acc5 | 84.5 | 59.3 | 同上 |
| GAFIC | GAICD | GAICD（无 human） | Acc10 | 96.6 | 76.0 | 同上 |
| GAFIC | GAICD | GAICD（human） | SRCC | — | 0.796 | 同上 |
| GAFIC | GAICD | GAICD（human） | Acc5 | — | 62.9 | `GAICD_CP-conv_repeat24.csv` |
| GAFIC | GAICD | GAICD（human） | Acc10 | — | 79.7 | `GAICD_CP-conv_repeat41.csv` |
| GAFIC | CPC | FCDB+FLMS（论文合并） | IoU | 0.7689 | —（未合并评测） | — |
| GAFIC | CPC | FCDB+FLMS（论文合并） | Disp | 0.0512 | —（未合并评测） | — |
| GAFIC | CPC | FCDB | IoU | — | 0.7033 | `CPC_PA_CP_repeat22.csv` |
| GAFIC | CPC | FCDB | Disp | — | 0.0753 | 同上 |
| GAFIC | CPC | FLMS | IoU | 0.853 | 0.8469 | 同上 |
| GAFIC | CPC | FLMS | Disp | 0.031 | 0.0356 | 同上 |
| GAFIC | CPC | human | IoU | — | 0.7423 | 同上 |
| GAFIC | CPC | human | Disp | — | 0.0658 | 同上 |

---

## 4. Checkpoint 路径

| 实验 | 路径 |
| :--- | :--- |
| GAICD 全量 SRCC 较好 | `experiments/GAICD_PA_CP_repeat1/checkpoints/` |
| GAICD 近次 PA+CP-conv | `experiments/GAICD_PA_CP-conv_repeat6/checkpoints/` |
| CPC·FCDB/FLMS 分列最好 | `experiments/CPC_PA_CP_repeat22/checkpoints/` |
| CPC·最近一次 | `experiments/CPC_PA_CP_repeat42/checkpoints/`（建议 `best-iou.pth`） |

---

*论文数字来自你提供的表格截图；实际数字来自 `experiments/*.csv` 的 `best *` 行。*
