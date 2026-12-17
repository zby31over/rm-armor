# RoboMaster 装甲板视觉考核 · 答卷工程

Python + OpenCV 实现「灯条检测 → 4 角点导出 → solvePnP 位姿解算 → 重投影 RMS 验证」全流程。
无 GPU、纯 CPU、离线单帧处理，轻薄本可跑。

---

## 快速开始

```bash
# 1 环境（详见 docker.md 第 3 节）
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install opencv-python numpy openvino ultralytics

# 2 跑
cd armor_pipeline
python main.py
```

必须**先 `cd armor_pipeline` 再运行**：`result.csv` / `result_vis.png` 写的是相对路径，落在当前工作目录。

参数：

```bash
python main.py --frame 1500
python main.py --video "D:/data/other.mp4" --frame 2000
python main.py --mode red              # 只配红色装甲板（auto / red / blue）
python main.py --detector yolo         # 双轨：YOLO 粗定位 → CV 精修 4 角
```

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--video` | 输入视频 | `C:/Users/ZBY/Videos/original_video.mp4` |
| `--frame` | 取第几帧 | `1500` |
| `--mode` | 灯条颜色过滤：`auto` / `red` / `blue` | `auto` |
| `--detector` | 检测分支：`cv`（阈值法全图）/ `yolo`（自训模型 + ROI 精修） | `cv` |

换视频时改 `config.py` 的 `VIDEO_PATH`，或用 `--video` 传。

**双轨说明**：默认 `--detector cv` 走纯 OpenCV 链路，不依赖权重文件；`--detector yolo` 加载 `runs/armor/weights/best.pt`（由 `train_yolo.py` 生成），YOLO 只给粗框，框外扩 30px 切 ROI 后仍用 CV 阈值法精修 4 角，再送 `solvePnP`。两条分支在第 1500 帧输出一致（`Z=2.039m / RMS=0.181px`）。`--mode` 只对 `cv` 分支生效。

> `result.csv` / `result_vis.png` 是「谁最后跑就是谁」的生成物，提交样例前最后一条请用 `python main.py --detector cv` 收尾。

### 全片多帧统计（L2 验收：统计表 + 最差帧定位）

```bash
cd armor_pipeline
python multi_frame.py
```

每 60 帧抽 1 帧（共 104 帧）跑完整检测+PnP 链，出 `multi_result.csv`（每帧明细）和终端统计摘要。实跑结果：

| 指标 | 数值 |
|---|---|
| 成功率 | 77 / 104 帧（74.0%） |
| Z 中位数 / 范围 | 2.830 m / [1.449, 5.481] m |
| RMS 中位数 / 范围 | 1.492 px / [0.181, 10.935] px |
| RMS < 1px | 19 / 77（24.7%） |
| 最差帧 | 第 2580 帧（RMS 10.935 px，贴边大倾角） |

配对加了**同色 + 间距双重约束**（`config.py` 的 `PAIR_GAP_RATIO_*`）：两块灯条必须同色（红配红、蓝配蓝），且中心间距/灯条高度比落在 **1.2~5.0** 之间才配成对。上限从 6.0 收紧到 5.0：两台并排车时，"左车右灯条↔右车左灯条"的比值约 5.4，在 6.0 下会配成横跨两台车的大错框；5.0 刚好砍掉这类跨车错配，又保住真实装甲板（斜视角间距比可达 4.7）。代价是全片成功率 78.8%→74.0%（少数斜视角帧改判为不配对，符合"宁可不配也不错配"）。基准帧不受影响。

二值化阈值取 **160**（原 190）：阈值与基准帧非单调相关——150~125 区间会因某个噪点灯条凑成轮廓而把基准配对毁到 Z≈4.9m，160 是"刚好能检出远处细暗灯条、又不引入噪点"的甜点。细暗灯条（如灰度峰值 243、均值仅 32 的窄灯条）在 190 下漏检，会导致只剩两根跨板灯条硬配、框错装甲板；160 下正确检出并配对。基准帧反而更优（`2.039m / 0.181px`），全片成功率 76.0%→78.8%、RMS<1px 19.0%→25.6%。

**多车同屏**：`detector.py` 的 `pair_lights` 只返回打分最优的一对（供 `main.py` 解算基准）；`pair_all` 返回画面里所有合格装甲板对（每根灯条最多用一次），供 `preview.py` 把每辆车都框出来——否则前景蓝车会被远处红车"抢走"配对机会而不框。⚠️ 调用顺序必须为**先配对、后画框**：判色读灯条原始像素，一旦画上绿框红点，红色灯条的 R−B 会被污染成 `unknown` 导致漏框。

**配对模式对比（preview 按 k 切换）**：
- `global`（`pair_all`，默认）：所有灯条丢进一个池子全局贪心配对，只要同色 + 间距比 1.2~5.0 就配。缺点：可能把"左车右灯条 ↔ 右车左灯条"配成一对（跨车错配）。
- `byCar`（`pair_by_car`，按车分开）：**先把灯条按 x 排序切成一辆辆车，相邻的左右两根才判为同一辆车的两块灯条**（同色 + 高度比 0.6~1.6 + y 差 ≤`PAIR_STRICT_YTOL` + 间距比），配过的灯条不再参与 —— 每根灯条只属于一辆车，从结构上杜绝跨车混配。
- **验证**：全片抽帧，跨车错配（配对两灯条中间还夹着第三根）从 `global` 的 10 块/8 帧降到 `byCar` 的 **0 块**。代价是少数帧少配一两块（309 vs 327），符合"宁可不配也不错配"。两种模式都只用于演示对比，交付链 `main.py` 始终走 `pair_lights`，基准 `2.039m / 0.181px` 不受影响。

**口径说明**：题面 `rms<1px` 验收线针对第 1500 帧正面装甲板（实测 0.181px，通过）。全片统计是鲁棒性摸底，斜视角/贴边/只检出 2 根灯条的帧 RMS 天然偏大（近帧中位反而高于远帧，因近处装甲板透视畸变更狠）。Z 中位数从 2.4 涨到 2.7、上限到 5.5m，是降阈值后检出了更多原被漏检的远处真实车，不是变差。`worst_frame.png`（最差帧定位图）由脚本生成，属运行产物不入库。

---

## 目录结构

```
D:\python_demo\
├── README.md              ← 本文件：运行方式
├── docker.md              ← 环境安装 / 镜像构建 / 运行方法
├── .gitignore
├── armor_pipeline\        ← 主程序（一条命令跑通）
│   ├── config.py          ← 所有可调数字：内参 K/D、装甲板尺寸、阈值、视频路径
│   ├── detector.py        ← 图像处理：找轮廓→筛灯条→4 角点排序→配对成装甲板
│   ├── pnp_solver.py      ← solvePnP + projectPoints + RMS
│   ├── main.py            ← 入口：--detector cv|yolo 双轨 + --mode 颜色过滤
│   ├── yolo_detector.py   ← E 项：YOLO 自训模型粗定位 → ROI → CV 精修 4 角
│   ├── auto_label.py      ← E 项：阈值法自动生成伪标签（每 30 帧 + 几何过滤）
│   ├── train_yolo.py      ← E 项：加载 yolov8n 微调为单类 armor（50 epochs, CPU）
│   ├── infer_yolo.py      ← E 项：自训模型给 ROI → CV 精修 4 角 → solvePnP/RMS
│   ├── multi_frame.py     ← L2 验收：抽 104 帧跑全链 → 统计表 + 最差帧定位
│   ├── preview.py         ← 演示工具：整段视频连续播放；o 切阈值/k 切配对模式(全局↔按车分开)/q 退出
│   ├── multi_result.csv   ← 多帧统计表（104 行明细，交付物）
│   └── result.csv         ← 样例输出（第 1500 帧）
├── openvino\              ← E 项：YOLO / OpenVINO 实验链
│   ├── ov01.py            ← 自建最小 IR，理解 .xml + .bin
│   ├── ov02.py            ← 导出真 YOLO IR（yolov8n）
│   └── ov03.py            ← 真视频帧前处理 + 推理 + 输出解析成 4 角点
└── opencv\                ← 学习过程脚本（cv01–cv08）与滤波说明
    ├── reference.py       ← 早期单文件参考实现（本工程由它拆分而来）
    └── 滤波说明.md        ← 附加分：滑动平均滤波原理与前后数据对比
```

**改参数只动 `config.py`**，不用翻代码。

---

## 输出

`result.csv` 一行，16 列：

```
frame, x0,y0, x1,y1, x2,y2, x3,y3, rx,ry,rz, tx,ty,tz, rms
```

- `x0..y3`：装甲板 4 角点，顺序 **左上 → 右上 → 右下 → 左下**（图像像素）
- `rx,ry,rz`：旋转向量（solvePnP 输出）
- `tx,ty,tz`：平移向量，**单位米**，`tz` 即距离
- `rms`：重投影均方根误差，**单位像素**

`result_vis.png`：灯条绿色旋转框、红色角点、黄色编号（可在代码里换颜色/线宽）。

---

## 基准结果（第 1500 帧，实跑）

```
筛出灯条 6 根
装甲板4角 [(999, 1001), (1234, 1030), (1226, 1111), (993, 1081)]
解算成功 True  距离 Z = 2.039 m
重投影 RMS = 0.181 px      （考卷验收线：rms < 1 px）
```

参数口径：6mm 镜头内参 `fx=3571.19 / fy=3569.02 / cx=683.60 / cy=565.58`；视频内目标均为步兵，装甲板按 small **135 × 55 mm**，3D 物点与 `tvec` 统一用米。

> 注意：`RMS < 1px` 只说明「角点与位姿自洽」，不保证距离合理。本答卷额外做了距离合理性检查（Z≈2m 与近处装甲板视觉大小相符）。

---

## 算法链（对应考卷得分点）

| 步骤 | 代码位置 | 说明 |
|---|---|---|
| 读取视频 + 判空 | `main.py` | `VideoCapture` + `isOpened()` |
| 灰度 / 高斯 / 二值化 | `detector.py` | `cvtColor` → `GaussianBlur(5,5)` → `threshold(160)` |
| 找轮廓 / 筛灯条 | `detector.py` | 面积 > 100 且高宽比 > 2 |
| 4 角点 + 排序 | `detector.py` | `minAreaRect` + `boxPoints`，按 x±y 排成 TL/TR/BR/BL |
| 配对成装甲板 | `detector.py` | 同色 + 间距约束（间距/高度 1.2~6.0）后，按高度差 + y 差 + 间距偏离打分取最小 |
| 画框 / 标点 / 编号 | `main.py` | `polylines` / `circle` / `putText` |
| 导出角点 | `main.py` | 写 `result.csv` |
| PnP 位姿 | `pnp_solver.py` | `cv2.solvePnP(obj, img, K, D)` |
| 重投影 + RMS | `pnp_solver.py` | `cv2.projectPoints` 后逐点算误差 |

附加分：滑动平均滤波见 `opencv/cv08.py` 与 `opencv/滤波说明.md`（Z 波动 0.3522m → 0.1325m）。

---

## 依赖

Python 3.11+（本机实跑 3.15.2）、`opencv-python`、`numpy`；`openvino/` 目录另需 `openvino`、`ultralytics`。
镜像构建与换机复现步骤见 **`docker.md`**。

---

## 说明

- 本仓库为**答题人自己的答卷工程**，考卷原文不作修改。
- 大权重（`yolov8n.pt` 6.5MB、`yolov8n_openvino_model/` 12.9MB）与每次运行覆盖的 `result_vis.png` 已由 `.gitignore` 排除，按 `openvino/ov02.py` 可重新生成。
- E 项进度：L0 已跑通 IR 导出、真帧推理与输出解析；公开 `yolov8n` 是 COCO 80 类模型，**认不出装甲板**，因此用 `auto_label.py` 由阈值法生成 107 帧伪标签（train 90 / val 17）、`train_yolo.py` 微调出单类 `armor` 模型，CPU 50 epochs 约 12 分钟，`best.pt` 验证 `P=0.531 / R=0.824 / mAP50=0.706 / mAP50-95=0.574`。`dataset/`、`runs/` 等生成物由 `.gitignore` 排除，两条命令即可复现。
