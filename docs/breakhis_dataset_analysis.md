# BreakHis 数据集详细解析

本文档基于以下两部分信息整理：

1. 本地数据目录 `/autodl-fs/data/BreakHis_data` 的实际扫描与统计。
2. 官方 BreaKHis 页面、原始论文、Kaggle 包装版及其公开示例代码。

本文目标不是简单复述介绍，而是把后续开发真正会用到的结构、统计、坑点、拆分原则和工程建议一次说清楚。

## 1. 结论先看

- 你当前本地目录里的有效图像总数是 `7909`，不是很多二手页面常见的 `9109`。
- 数据是 `2` 大类、`8` 个病理子类、`4` 个倍率、`82` 个 slide/patient 目录。
- 所有图像都是 `PNG`，抽样核验为 `700x460`、`RGB`、`8-bit/color`。
- 当前本地数据只包含 `SOB`，不包含 `CNB` 实例。
- 本地目录不含 Kaggle 的 `Folds.csv`，但 Kaggle 包装版提供了预定义 split。
- 绝对不要做随机图像级切分。至少要做 patient/slide 级切分，更稳妥的是按 `core_id` 分组切分。
- 类别不均衡明显：良性 `2480`，恶性 `5429`，恶性约是良性的 `2.19x`。
- 子类极不均衡最典型的是 `malignant/ductal_carcinoma`，单类就占全体 `43.63%`。

## 2. 数据来源与本地位置

### 2.1 本地目录

本地有效数据根目录是：

```text
/autodl-fs/data/BreakHis_data/histology_slides/breast
```

本地扫描结果：

- 总文件数：`7923`
- 其中 PNG 图像：`7909`
- 非图像辅助文件：`14`
- 整体磁盘占用：约 `4.0G`
- 良性目录占用：约 `1.4G`
- 恶性目录占用：约 `2.7G`

本地存在的非图像文件包括：

- `README.txt`
- `benign/README_B.txt`
- `*.stat.txt`
- `process_db_stat.py`
- `count_files.sh`

这说明你当前拿到的是官方原始目录的解压版本，而不是 Kaggle 打包版的完整元数据目录。

### 2.2 外部来源之间的关系

- 官方站点给出数据集介绍、下载链接和原论文链接。
- 原论文给出最可信的样本规模、采集流程和基准 protocol。
- Kaggle 版本在官方原始图像之外，额外提供了 `Folds.csv`，便于直接复现实验 split。

## 3. 一个必须先讲清楚的事实：公开资料里有统计不一致

BreakHis 在很多网页、镜像站、博客里存在重复传播的数字错误。做开发前先把这些错位信息对齐很重要。

### 3.1 `9109` 是常见误写，真实图像数是 `7909`

以下信息彼此一致：

- 本地实际扫描得到 `7909` 张 PNG。
- 官方论文摘要与正文写的是 `7909`。
- 论文给出的二分类计数 `2480 + 5429 = 7909`。

因此，后续开发请把 `7909` 当作唯一可信总数。

### 3.2 官方网页里 `40X benign=652` 这一项疑似笔误

本地统计结果：

- `40X benign = 625`
- `100X benign = 644`
- `200X benign = 623`
- `400X benign = 588`

这四项加总正好等于 `2480`，并与论文 Table II 一致。

官方网页的一个表格里出现过 `40X benign = 652`，这会导致 benign 总数对不上。因此后续以本地扫描和论文 Table II 为准，不以网页单表格为准。

### 3.3 本地 `README.txt` 的文件名语法和实际文件名不完全一致

本地 `README.txt` 里写的是：

```text
<BIOPSY_PROCEDURE>_<TUMOR_CLASS>_<TUMOR_TYPE>_<YEAR>-<SLIDE_ID>-<MAGNIFICATION>-<SEQ>
```

但实际文件名例如：

```text
SOB_B_A-14-22549AB-40-001.png
```

也就是说：

- 目录名使用了 `SOB_B_A_14-22549AB`
- 文件名使用了 `SOB_B_A-14-22549AB-40-001.png`

实际开发中要按真实文件路径写 parser，不要完全照抄本地 `README.txt` 的那行 BNF。

## 4. 任务定义与标签层级

这个数据集天然支持至少 4 种任务：

1. 二分类：`benign` vs `malignant`
2. 八分类：8 个病理子类
3. 单倍率分类：固定倍率下训练与评估
4. 多倍率建模：把不同倍率作为多视角输入

建议你在开发中同时维护两套标签：

- `binary_label`
- `subtype_label`

推荐 8 类标签顺序固定为：

```text
0  benign_adenosis
1  benign_fibroadenoma
2  benign_phyllodes_tumor
3  benign_tubular_adenoma
4  malignant_ductal_carcinoma
5  malignant_lobular_carcinoma
6  malignant_mucinous_carcinoma
7  malignant_papillary_carcinoma
```

这套顺序与公开示例代码中的编码方式一致，便于和外部 notebook 对齐。

## 5. 采集方式与图像物理属性

根据官方论文与本地 `README.txt`：

- 样本来自乳腺组织活检切片。
- 染色方式为 `H&E (hematoxylin and eosin)`。
- 制片厚度约 `3 µm`。
- 当前版本样本来自 `SOB (Surgical Open Biopsy)`。
- 采集设备为 Olympus BX-50 显微镜配合 Samsung SCC-131AN 彩色相机。
- 图像无标准化、无 stain normalization、无颜色标准化。
- 图像保存为 `3-channel RGB`、每通道 `8-bit`、`PNG`。
- 裁切后的输出尺寸为 `700 x 460`。

论文还给出了不同倍率下的有效像素尺寸：

| 视觉倍率 | 物镜 | 有效像素尺寸 |
|---|---|---|
| 40X | 4X | 0.49 µm |
| 100X | 10X | 0.20 µm |
| 200X | 20X | 0.10 µm |
| 400X | 40X | 0.05 µm |

这意味着 4 个倍率并不是“同一张图简单缩放”，而是实际采集粒度不同的显微视野。

## 6. 目录结构解析

本地目录结构是：

```text
histology_slides/breast/
├── README.txt
├── benign/
│   ├── README_B.txt
│   └── SOB/
│       ├── adenosis/
│       ├── fibroadenoma/
│       ├── phyllodes_tumor/
│       └── tubular_adenoma/
└── malignant/
    └── SOB/
        ├── ductal_carcinoma/
        ├── lobular_carcinoma/
        ├── mucinous_carcinoma/
        └── papillary_carcinoma/
```

图像完整路径形式为：

```text
breast/{benign|malignant}/SOB/{subtype}/{slide_dir}/{mag_dir}/{filename}.png
```

例如：

```text
benign/SOB/adenosis/SOB_B_A_14-22549AB/100X/SOB_B_A-14-22549AB-100-001.png
```

可以把这条路径拆成 6 层语义：

1. 大类：`benign` 或 `malignant`
2. 活检方式：`SOB`
3. 病理子类：如 `adenosis`
4. slide/patient 目录：如 `SOB_B_A_14-22549AB`
5. 倍率目录：`40X / 100X / 200X / 400X`
6. 具体图像文件

## 7. 文件名与目录名的可解析字段

### 7.1 目录名

目录名示例：

```text
SOB_B_A_14-22549AB
```

推荐解析规则：

```text
{procedure}_{class_code}_{type_code}_{core_id}
```

对应字段：

- `procedure = SOB`
- `class_code = B`
- `type_code = A`
- `core_id = 14-22549AB`

### 7.2 文件名

文件名示例：

```text
SOB_B_A-14-22549AB-100-001.png
```

推荐解析规则：

```text
{procedure}_{class_code}_{type_code}-{year}-{slide_id}-{mag}-{seq}.png
```

推荐正则：

```python
FILE_RE = re.compile(
    r'^(?P<procedure>SOB|CNB)_'
    r'(?P<class_code>B|M)_'
    r'(?P<type_code>A|F|PT|TA|DC|LC|MC|PC)-'
    r'(?P<year>\d{2})-'
    r'(?P<slide_id>[0-9A-Z]+)-'
    r'(?P<mag>40|100|200|400)-'
    r'(?P<seq>\d+)\.png$'
)
```

### 7.3 类型代码映射

| class_code | type_code | 语义 |
|---|---|---|
| B | A | Adenosis |
| B | F | Fibroadenoma |
| B | PT | Phyllodes Tumor |
| B | TA | Tubular Adenoma |
| M | DC | Ductal Carcinoma |
| M | LC | Lobular Carcinoma |
| M | MC | Mucinous Carcinoma |
| M | PC | Papillary Carcinoma |

### 7.4 当前版本的实际情况

虽然官方命名规则里提到了 `CNB|SOB`，但你当前本地数据全部是：

```text
procedure = SOB
```

没有发现 `CNB` 实例。

## 8. 本地统计总览

### 8.1 大类分布

| 大类 | 图像数 | 占全体比例 |
|---|---:|---:|
| 良性 | 2480 | 31.36% |
| 恶性 | 5429 | 68.64% |

这说明二分类任务天然是显著不平衡的。

### 8.2 倍率分布

| 倍率 | 总图像数 | 占全体比例 | 良性 | 恶性 |
|---|---:|---:|---:|---:|
| 40X | 1995 | 25.22% | 625 | 1370 |
| 100X | 2081 | 26.31% | 644 | 1437 |
| 200X | 2013 | 25.45% | 623 | 1390 |
| 400X | 1820 | 23.01% | 588 | 1232 |

4 个倍率的样本量并不完全相同，`400X` 最少。

### 8.3 8 个病理子类分布

| 大类 | 子类 | 图像数 | 占全体比例 | 占所属大类比例 | slide/patient目录数 | 平均每目录图像数 |
|---|---|---:|---:|---:|---:|---:|
| 良性 | Adenosis (A) | 444 | 5.61% | 17.90% | 4 | 111.00 |
| 良性 | Fibroadenoma (F) | 1014 | 12.82% | 40.89% | 10 | 101.40 |
| 良性 | Phyllodes Tumor (PT) | 453 | 5.73% | 18.27% | 3 | 151.00 |
| 良性 | Tubular Adenoma (TA) | 569 | 7.19% | 22.94% | 7 | 81.29 |
| 恶性 | Ductal Carcinoma (DC) | 3451 | 43.63% | 63.57% | 38 | 90.82 |
| 恶性 | Lobular Carcinoma (LC) | 626 | 7.92% | 11.53% | 5 | 125.20 |
| 恶性 | Mucinous Carcinoma (MC) | 792 | 10.01% | 14.59% | 9 | 88.00 |
| 恶性 | Papillary Carcinoma (PC) | 560 | 7.08% | 10.31% | 6 | 93.33 |

这张表非常关键，因为它直接说明：

- 子类分布高度偏斜。
- `DC` 会主导 8 分类训练。
- 良性内部也不均衡，`fibroadenoma` 明显最多。
- 如果你做 subtype classification，仅看 overall accuracy 容易被大类掩盖。

### 8.4 子类与倍率交叉分布

| 子类 | 40X | 100X | 200X | 400X | 合计 |
|---|---:|---:|---:|---:|---:|
| Adenosis (A) | 114 | 113 | 111 | 106 | 444 |
| Fibroadenoma (F) | 253 | 260 | 264 | 237 | 1014 |
| Phyllodes Tumor (PT) | 109 | 121 | 108 | 115 | 453 |
| Tubular Adenoma (TA) | 149 | 150 | 140 | 130 | 569 |
| Ductal Carcinoma (DC) | 864 | 903 | 896 | 788 | 3451 |
| Lobular Carcinoma (LC) | 156 | 170 | 163 | 137 | 626 |
| Mucinous Carcinoma (MC) | 205 | 222 | 196 | 169 | 792 |
| Papillary Carcinoma (PC) | 145 | 142 | 135 | 138 | 560 |

可以看到：

- 每个子类都覆盖了 4 个倍率。
- 但不同倍率下的计数并不严格相等。
- `400X` 在多个子类上都略少。

## 9. patient/slide 粒度分析

### 9.1 目录数

本地共有：

- `82` 个 slide/patient 目录

与论文中的 `82 patients` 数字一致。

### 9.2 每个目录都覆盖全部 4 个倍率

本地检查结果：

- `82/82` 个目录都同时具有 `40X, 100X, 200X, 400X`
- 没有发现缺失某个倍率目录的 case

这对做多倍率实验很友好，因为不需要额外补齐视角。

### 9.3 每个目录的图像数并不均匀

本地统计：

- 最少：`38`
- 最多：`235`
- 平均：`96.45`
- 中位数：`90`

这意味着：

- 不能把每个 patient/slide 当成相同权重的样本桶
- 如果做 bag-level / MIL / patient-level 聚合，bag size 差异会比较大

### 9.4 一个需要格外注意的重复 core ID

本地扫描发现：

- `82` 个 slide/patient 目录
- 但只有 `81` 个唯一 `core_id`

原因是 `14-13412` 同时出现在：

- `malignant/ductal_carcinoma/SOB_M_DC_14-13412`
- `malignant/lobular_carcinoma/SOB_M_LC_14-13412`

进一步核验结果：

- 这两个目录各有 `123` 张图
- 每个倍率计数完全相同：`40X=32, 100X=33, 200X=32, 400X=26`
- 但两目录之间没有发现相同图像哈希，说明不是简单重复拷贝

工程上最稳妥的处理原则是：

- 不要仅按完整目录名分组切分
- 应优先按 `core_id` 分组切分

也就是说，`14-13412` 这两个目录最好始终落在同一个 split 中，避免潜在 patient leakage。

## 10. Kaggle 版 `Folds.csv` 应该怎么理解

### 10.1 Kaggle 包装版多了一个 `Folds.csv`

你给出的 Kaggle 链接指向的数据集包装版包含一个 `Folds.csv`。公开示例代码显示，这个文件至少包含以下字段：

- `filename`
- `mag`
- `fold`
- `grp`

典型用法是：

```python
folds = pd.read_csv("Folds.csv")
folds_100x = folds[folds["mag"] == 100]
folds_100x = folds_100x[folds_100x["fold"] == 1]
train_df = folds_100x[folds_100x["grp"] == "train"]
test_df = folds_100x[folds_100x["grp"] == "test"]
```

然后用：

```python
os.path.join(BASE_PATH, filename)
```

把 `filename` 映射回图像路径。

### 10.2 `fold` 更像“5 个预定义实验 split”，而不是严格 textbook 5-fold CV

这里需要强调一个细节。

原论文写的是：

- 每次按 patient 级做 `70% train / 30% test`
- 一共随机做 `5` 次
- 结果取 `5` 次平均

因此，结合 Kaggle 的 `fold + grp(train/test)` 设计，更合理的理解是：

- 它对应 `5` 个预定义 patient-wise repeated holdout splits
- 不一定是“每个样本恰好只做一次 test”的标准 K-fold 交叉验证

这条判断是根据论文 protocol 和 Kaggle 用法推断出来的工程解释，不是 Kaggle 页面明文写出的定义。

### 10.3 对你当前本地目录的意义

你当前本地目录里没有 `Folds.csv`，所以如果你想复现公开 split，有两种路：

1. 去 Kaggle 版本取 `Folds.csv`
2. 去官方站点提供的 `mkfold.py` 相关脚本生成相同结构

如果你只想做自己的实验，我建议直接自己生成一份 metadata 表，并明确固化以下字段：

- `split_name`
- `binary_label`
- `subtype_label`
- `core_id`
- `magnification`
- `group_key`

## 11. 官方论文 protocol 对开发的直接影响

### 11.1 评估应以 patient-level 为主，不要只报 image-level

论文强调他们报告的是 patient-wise recognition rate，而不是简单 image-wise accuracy。

论文定义可以理解为：

```text
Patient Score = 该 patient 被正确分类的图像数 / 该 patient 图像总数
Recognition Rate = 所有 patient score 的平均值
```

这对开发非常重要，因为：

- 图像级指标会被大 bag 主导
- patient 级指标更接近真实使用场景
- 如果只报 image accuracy，很容易虚高

### 11.2 原论文最好的经典基线

论文在 4 个倍率上分别做了经典特征 + 传统分类器实验。最佳结果是：

- `200X`
- `PFTAS + SVM`
- patient-wise recognition rate 约 `85.1%`

这不意味着 200X 永远最优，但说明：

- 200X 很值得做成首批 baseline
- 单倍率实验可以先从 `200X` 和 `40X` 开始

### 11.3 错误集中在某些形态学相近子类

论文指出在其经典基线下：

- 很多假阳性来自 `fibroadenoma`
- 即良性 `fibroadenoma` 容易被判成恶性

这对你后续建模很有价值，因为它说明：

- 数据难点不只来自类不平衡
- 某些子类本身在形态上就接近决策边界

## 12. 工程开发建议

### 12.1 先做什么 baseline 最稳

建议按这个顺序推进：

1. `100X` 或 `200X` 单倍率二分类 baseline
2. 单倍率八分类 baseline
3. patient-level 聚合评估
4. 多倍率联合建模
5. stain normalization / color augmentation 对比实验

这样推进的好处是：

- 先把 split、标签和评估跑通
- 再增加多倍率与多任务复杂度

### 12.2 切分策略建议

强烈建议：

- 最低要求：按 `slide/patient` 目录切分
- 更稳妥：按 `core_id` 切分
- 同时保持二分类与子类分布尽量接近

不建议：

- 随机图像级切分
- 先混合全部倍率再随机划分
- 不记录 group key 的 train/val/test 生成方式

### 12.3 推荐维护一张统一 metadata 表

建议至少包含这些列：

| 列名 | 说明 |
|---|---|
| `filepath` | 图像绝对路径 |
| `relpath` | 相对路径 |
| `super_class` | `benign` / `malignant` |
| `binary_label` | `0/1` |
| `subtype_name` | 8 类名称 |
| `subtype_code` | `A/F/PT/TA/DC/LC/MC/PC` |
| `procedure` | 当前均为 `SOB` |
| `slide_dir` | 完整目录名 |
| `core_id` | 如 `14-22549AB` |
| `year_code` | 如 `14` |
| `mag` | `40/100/200/400` |
| `seq` | 图像序号 |
| `group_key` | 推荐直接等于 `core_id` |
| `split` | `train/val/test` |

### 12.4 图像预处理建议

因为原始图像没有做颜色标准化，建议至少做以下对照实验：

1. 原图直接训练
2. 只做基础几何增强
3. 加 stain augmentation
4. 加 stain normalization

同时注意：

- 原图比例是 `700:460`，不是正方形
- 直接中心裁成正方形可能会丢组织区域
- 更合理的是 resize 短边或保留长宽比后 pad

### 12.5 类不平衡处理建议

针对当前分布，建议优先尝试：

- `weighted loss`
- `balanced sampler`
- `macro-F1`
- `balanced accuracy`
- `per-class AUROC`

如果做 8 分类，单报 overall accuracy 信息量太低。

### 12.6 多倍率建模的建议

BreakHis 很适合做 3 类多倍率方案：

1. 完全分开训练 4 个单倍率模型
2. 把倍率当作一个离散条件输入
3. 以 `core_id` 为主键，把 4 个倍率视为多视角样本联合编码

如果你后面要做更复杂模型，我建议先保留以下两种对照：

- 单倍率 strongest baseline
- 多倍率联合模型

这样你能清楚知道收益到底来自架构，还是只是来自更多视角信息。

## 13. 推荐的 parser 逻辑

下面这段伪代码足够作为后续 metadata builder 的基础：

```python
from pathlib import Path
import re

FILE_RE = re.compile(
    r'^(?P<procedure>SOB|CNB)_'
    r'(?P<class_code>B|M)_'
    r'(?P<type_code>A|F|PT|TA|DC|LC|MC|PC)-'
    r'(?P<year>\d{2})-'
    r'(?P<slide_id>[0-9A-Z]+)-'
    r'(?P<mag>40|100|200|400)-'
    r'(?P<seq>\d+)\.png$'
)

def parse_breakhis_path(path: str):
    p = Path(path)
    super_class = p.parts[-6]
    procedure_dir = p.parts[-5]
    subtype_dir = p.parts[-4]
    slide_dir = p.parts[-3]
    mag_dir = p.parts[-2]
    filename = p.name

    m = FILE_RE.match(filename)
    if not m:
        raise ValueError(f"Unexpected filename: {filename}")

    g = m.groupdict()
    core_id = f"{g['year']}-{g['slide_id']}"

    return {
        "filepath": str(p),
        "super_class": super_class,
        "subtype_dir": subtype_dir,
        "procedure": g["procedure"],
        "class_code": g["class_code"],
        "type_code": g["type_code"],
        "year_code": g["year"],
        "slide_id": g["slide_id"],
        "core_id": core_id,
        "slide_dir": slide_dir,
        "mag": int(g["mag"]),
        "seq": int(g["seq"]),
        "group_key": core_id,
    }
```

## 14. 对后续开发最重要的坑点清单

### 14.1 数据泄漏风险

最重要的一条：

- 不能随机图像级 split

因为：

- 同一 `core_id` 下有大量同源图像
- 同一 case 在不同倍率下存在强相关
- `14-13412` 还出现了跨子类重复 core ID

### 14.2 Kaggle `fold` 不要想当然当标准 K-fold

更合理的心智模型是：

- “5 个固定实验切分”

不是：

- “严格互斥、轮流 test 的 textbook 5-fold”

### 14.3 不要忽视 patient-level 指标

如果你只优化 image-level accuracy，很可能无法真实反映模型在 case-level 的价值。

### 14.4 不要默认 4 个倍率可以无脑混训

4 个倍率对应的是不同物理尺度，不是同一图简单 resize。混训前至少要问清楚：

- 是否显式告诉模型倍率信息？
- 是否做倍率特异的 head？
- 是否先分别训练再集成？

### 14.5 公开资料里的统计数字不要直接复用

后续写实验报告时建议统一引用：

- 本地扫描结果
- 原论文

不要直接抄二手网站的总数和倍率计数。

## 15. 建议的实验记录模板

你后面真正做开发时，每个实验至少应记录以下字段：

| 字段 | 说明 |
|---|---|
| `task` | binary / 8-class / multi-view |
| `magnification` | 40 / 100 / 200 / 400 / mixed |
| `split_policy` | by_core_id / by_slide_dir / kaggle_fold |
| `train_size` | 图像数 |
| `val_size` | 图像数 |
| `test_size` | 图像数 |
| `num_groups_train` | train 中 group 数 |
| `num_groups_test` | test 中 group 数 |
| `class_balance` | 每类样本数 |
| `metrics_image` | accuracy / F1 / AUROC |
| `metrics_group` | patient-level score |
| `preprocess` | resize / pad / norm / stain |
| `augmentation` | 几何与颜色增强配置 |
| `backbone` | 模型主干 |
| `seed` | 随机种子 |

## 16. 追加建议：你下一步最值得先做的产物

如果目的是为后续开发铺底，我建议优先产出 3 个东西：

1. 一份标准化 metadata CSV / Parquet
2. 一个 leak-safe split generator
3. 一个 patient-level evaluator

这 3 个产物的价值通常高于一开始就堆复杂模型，因为：

- 数据问题如果没先处理好，后面的结果不可信
- BreakHis 的难点更多在 protocol 和分组，而不是单纯网络结构

## 17. 附录：82 个 slide/patient 目录详细计数

下表给出每个目录在 4 个倍率下的图像数量，可直接用于：

- 检查 split 是否均衡
- 做 MIL / bag-size 分析
- 设计 batch sampler

| 大类 | 子类 | 目录名 | 40X | 100X | 200X | 400X | 合计 |
|---|---|---|---:|---:|---:|---:|---:|
| 良性 | adenosis | SOB_B_A_14-22549AB | 29 | 30 | 32 | 30 | 121 |
| 良性 | adenosis | SOB_B_A_14-22549CD | 35 | 36 | 31 | 30 | 132 |
| 良性 | adenosis | SOB_B_A_14-22549G | 35 | 34 | 32 | 29 | 130 |
| 良性 | adenosis | SOB_B_A_14-29960CD | 15 | 13 | 16 | 17 | 61 |
| 良性 | fibroadenoma | SOB_B_F_14-14134 | 36 | 31 | 38 | 37 | 142 |
| 良性 | fibroadenoma | SOB_B_F_14-14134E | 29 | 32 | 21 | 12 | 94 |
| 良性 | fibroadenoma | SOB_B_F_14-21998CD | 37 | 31 | 37 | 32 | 137 |
| 良性 | fibroadenoma | SOB_B_F_14-21998EF | 31 | 33 | 29 | 28 | 121 |
| 良性 | fibroadenoma | SOB_B_F_14-23060AB | 23 | 22 | 18 | 18 | 81 |
| 良性 | fibroadenoma | SOB_B_F_14-23060CD | 14 | 11 | 16 | 16 | 57 |
| 良性 | fibroadenoma | SOB_B_F_14-23222AB | 17 | 16 | 17 | 18 | 68 |
| 良性 | fibroadenoma | SOB_B_F_14-25197 | 22 | 33 | 32 | 33 | 120 |
| 良性 | fibroadenoma | SOB_B_F_14-29960AB | 18 | 15 | 18 | 17 | 68 |
| 良性 | fibroadenoma | SOB_B_F_14-9133 | 26 | 36 | 38 | 26 | 126 |
| 良性 | phyllodes_tumor | SOB_B_PT_14-21998AB | 58 | 66 | 52 | 59 | 235 |
| 良性 | phyllodes_tumor | SOB_B_PT_14-22704 | 38 | 39 | 42 | 39 | 158 |
| 良性 | phyllodes_tumor | SOB_B_PT_14-29315EF | 13 | 16 | 14 | 17 | 60 |
| 良性 | tubular_adenoma | SOB_B_TA_14-13200 | 15 | 14 | 21 | 15 | 65 |
| 良性 | tubular_adenoma | SOB_B_TA_14-15275 | 12 | 14 | 12 | 15 | 53 |
| 良性 | tubular_adenoma | SOB_B_TA_14-16184 | 39 | 34 | 35 | 24 | 132 |
| 良性 | tubular_adenoma | SOB_B_TA_14-16184CD | 35 | 37 | 23 | 29 | 124 |
| 良性 | tubular_adenoma | SOB_B_TA_14-19854C | 16 | 16 | 16 | 16 | 64 |
| 良性 | tubular_adenoma | SOB_B_TA_14-21978AB | 16 | 18 | 17 | 14 | 65 |
| 良性 | tubular_adenoma | SOB_B_TA_14-3411F | 16 | 17 | 16 | 17 | 66 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-10926 | 11 | 10 | 9 | 9 | 39 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-11031 | 14 | 17 | 14 | 15 | 60 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-11520 | 25 | 26 | 24 | 23 | 98 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-11951 | 27 | 25 | 28 | 20 | 100 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-12312 | 32 | 41 | 35 | 38 | 146 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-13412 | 32 | 33 | 32 | 26 | 123 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-13993 | 37 | 42 | 34 | 32 | 145 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-14015 | 18 | 27 | 30 | 20 | 95 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-14926 | 20 | 19 | 18 | 16 | 73 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-14946 | 31 | 32 | 34 | 34 | 131 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-15572 | 23 | 23 | 19 | 15 | 80 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-15696 | 23 | 23 | 22 | 15 | 83 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-15792 | 14 | 14 | 12 | 15 | 55 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-16188 | 24 | 19 | 21 | 23 | 87 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-16336 | 13 | 19 | 19 | 9 | 60 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-16448 | 11 | 14 | 13 | 15 | 53 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-16601 | 12 | 10 | 10 | 13 | 45 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-16716 | 38 | 36 | 34 | 29 | 137 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-16875 | 14 | 22 | 17 | 8 | 61 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-17614 | 39 | 29 | 33 | 28 | 129 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-17901 | 26 | 26 | 24 | 28 | 104 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-17915 | 26 | 16 | 21 | 16 | 79 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-18650 | 29 | 22 | 28 | 29 | 108 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-20629 | 36 | 33 | 32 | 24 | 125 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-20636 | 25 | 37 | 27 | 22 | 111 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-2523 | 10 | 23 | 18 | 24 | 75 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-2773 | 30 | 41 | 35 | 38 | 144 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-2980 | 20 | 25 | 21 | 18 | 84 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-2985 | 20 | 11 | 14 | 14 | 59 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-3909 | 26 | 26 | 29 | 14 | 95 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-4364 | 1 | 10 | 25 | 8 | 44 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-4372 | 21 | 22 | 17 | 24 | 84 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-5287 | 23 | 21 | 21 | 23 | 88 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-5694 | 22 | 21 | 21 | 26 | 90 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-5695 | 23 | 21 | 22 | 24 | 90 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-6241 | 32 | 21 | 12 | 13 | 78 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-8168 | 10 | 10 | 9 | 9 | 38 |
| 恶性 | ductal_carcinoma | SOB_M_DC_14-9461 | 26 | 36 | 62 | 31 | 155 |
| 恶性 | lobular_carcinoma | SOB_M_LC_14-12204 | 20 | 31 | 28 | 24 | 103 |
| 恶性 | lobular_carcinoma | SOB_M_LC_14-13412 | 32 | 33 | 32 | 26 | 123 |
| 恶性 | lobular_carcinoma | SOB_M_LC_14-15570 | 51 | 54 | 55 | 41 | 201 |
| 恶性 | lobular_carcinoma | SOB_M_LC_14-15570C | 31 | 35 | 30 | 29 | 125 |
| 恶性 | lobular_carcinoma | SOB_M_LC_14-16196 | 22 | 17 | 18 | 17 | 74 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-10147 | 15 | 12 | 22 | 15 | 64 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-12773 | 26 | 25 | 21 | 18 | 90 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-13413 | 29 | 41 | 23 | 26 | 119 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-13418DE | 15 | 15 | 14 | 11 | 55 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-16456 | 46 | 50 | 47 | 35 | 178 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-18842 | 15 | 22 | 16 | 9 | 62 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-18842D | 16 | 16 | 16 | 16 | 64 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-19979 | 26 | 27 | 21 | 24 | 98 |
| 恶性 | mucinous_carcinoma | SOB_M_MC_14-19979C | 17 | 14 | 16 | 15 | 62 |
| 恶性 | papillary_carcinoma | SOB_M_PC_14-12465 | 21 | 21 | 19 | 13 | 74 |
| 恶性 | papillary_carcinoma | SOB_M_PC_14-15687B | 17 | 16 | 14 | 15 | 62 |
| 恶性 | papillary_carcinoma | SOB_M_PC_14-15704 | 30 | 29 | 33 | 35 | 127 |
| 恶性 | papillary_carcinoma | SOB_M_PC_14-19440 | 35 | 38 | 33 | 36 | 142 |
| 恶性 | papillary_carcinoma | SOB_M_PC_14-9146 | 23 | 22 | 21 | 24 | 90 |
| 恶性 | papillary_carcinoma | SOB_M_PC_15-190EF | 19 | 16 | 15 | 15 | 65 |

## 18. 参考来源

1. 官方数据集页面：<https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/>
2. 原始论文：<https://www.inf.ufpr.br/lesoliveira/download/TBME-00608-2015-R2-preprint.pdf>
3. Kaggle 包装页：<https://www.kaggle.com/datasets/ambarish/breakhis?resource=download&select=Folds.csv>
4. 一个可访问的 Kaggle 使用示例镜像，展示了 `Folds.csv` 的字段与用法：<https://aetos.ai/posts/6ab9d5a3e560a6b4>

## 19. 哪些结论来自本地扫描，哪些来自外部资料

来自本地扫描的结论：

- `7909` 张 PNG 的真实数量
- 目录结构
- 各大类、子类、倍率计数
- 82 个 slide/patient 目录
- `14-13412` 的重复 core ID 现象
- 样本图像的本地格式核验
- 磁盘占用

来自外部资料的结论：

- 采集设备、切片厚度、染色方式
- patient-wise 评估定义
- 论文经典基线结果
- Kaggle 包装版包含 `Folds.csv`

带有推断性质的结论：

- Kaggle 的 `fold` 更应理解为 5 个预定义 repeated holdout splits，而不是严格 textbook 5-fold CV。这个判断来自论文 protocol 与公开示例代码的联合解释。
