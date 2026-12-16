# 环境封装说明（docker.md）

> 对应考卷「环境封装 docker（5 分）」的**选项②：提供 docker.md**。
> 本工程选择文档方案而非提交可运行镜像，理由见第 6 节。

---

## 1. 这份文档要回答的三件事

| 考卷要求 | 本文位置 |
|---|---|
| 环境安装 | 第 3 节（本机）／第 4 节（镜像内） |
| 镜像构建 | 第 4 节（Dockerfile 全文 + 构建命令） |
| 运行方法 | 第 5 节 |
| 验收：能在其他电脑上运行程序 | 第 5.3 节逐条核对 |

---

## 2. 实测环境（本机，2026-12-08 实跑）

| 组件 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.15.2 |
| opencv-python | 5.0.0 |
| numpy | 2.5.5 |
| openvino | 2026.5.0 |
| ultralytics | 8.4.228 |
| torch | 2.15.0+cpu |

> 这些版本是实跑 `import` 读出来的，不是估的。

**硬件**：无独立 GPU，纯 CPU 运行（考卷「轻薄本」情形）。视频为本地 mp4 文件，逐帧离线处理，不要求实时帧率。

---

## 3. 环境安装（不装 Docker 的最短路径）

在另一台电脑上，按下面三步就能跑起来：

```bash
# 1 建虚拟环境
python -m venv .venv
# Windows 激活： .venv\Scripts\activate
# Linux/macOS 激活： source .venv/bin/activate

# 2 装依赖
pip install opencv-python numpy openvino ultralytics

# 3 跑
cd armor_pipeline
python main.py
```

依赖说明：
- `opencv-python`：图像处理全链 + `solvePnP` / `projectPoints`
- `numpy`：数组与矩阵
- `openvino` + `ultralytics`：E 项的 YOLO IR 推理链（`openvino/` 目录）
- `torch`：ultralytics 的传递依赖，CPU 版即可，不需要 CUDA

输入视频路径写在 `armor_pipeline/config.py` 的 `VIDEO_PATH`，也可用 `--video` 覆盖（见第 5 节）。

---

## 4. 镜像构建（Docker）

### 4.1 Dockerfile

放在仓库根目录，文件名 `Dockerfile`：

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# 系统库：OpenCV 需要的图形/视频底层依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY armor_pipeline /app/armor_pipeline
COPY openvino /app/openvino

WORKDIR /app/armor_pipeline
CMD ["python", "main.py"]
```

`requirements.txt`（放仓库根目录）：

```
opencv-python>=4.8
numpy>=1.24
openvino>=2025.0
ultralytics>=8.3
```

> **版本差异说明**：本机是 Python 3.15.2，镜像用 `python:3.12-slim`。代码只用到 Python 基础语法和 OpenCV/NumPy 稳定 API，3.12 可直接运行；镜像内各包版本以 `requirements.txt` 的下限为准，不必和本机逐位一致。若某个包在 3.12 上暂无 wheel，把基座换成 `python:3.11-slim` 即可。

> 本工程走的是**选项②（只交文档）**，所以 `Dockerfile` 与 `requirements.txt` 目前**只是上面给出的模板内容，仓库里还没有这两个实体文件**。真要构建镜像时，把 4.1 的两段代码按文件名另存到仓库根目录即可，一条 `docker build` 就能用。

### 4.2 构建命令

```bash
docker build -t rm-armor-pipeline:0.1 .
```

### 4.3 关于 ROS2（如实说明）

考卷第 80 行把 ROS2 列为镜像可包含项。**本工程没有使用 ROS2**：题目要求的「导出 4 角点 → PnP → 重投影」是纯离线图像处理链，不依赖话题通信、坐标变换广播或 foxglove 可视化，引入 ROS2 只会增加镜像体积和启动复杂度。

若确实需要 ROS2 环境，把基座改为 `ros:humble-ros-base` 并在 `apt-get` 里补 `ros-humble-cv-bridge`，其余步骤不变。这属于环境扩展，不影响 `armor_pipeline/` 里的任何一行代码。

---

## 5. 运行方法

### 5.1 本机（无 Docker）

```bash
cd armor_pipeline
python main.py
```

可选参数：

```bash
python main.py --frame 1500
python main.py --video "D:/data/other.mp4" --frame 2000
python main.py --mode red              # 灯条颜色过滤：auto / red / blue
python main.py --detector yolo         # 双轨：YOLO 自训模型粗定位 → CV 精修 4 角
```

| 参数 | 含义 | 默认值（config.py） |
|---|---|---|
| `--video` | 输入视频路径 | `C:/Users/ZBY/Videos/original_video.mp4` |
| `--frame` | 取第几帧 | `1500` |
| `--mode` | 灯条颜色过滤：`auto` / `red` / `blue` | `auto` |
| `--detector` | 检测分支：`cv` / `yolo`（yolo 需先训练出 `best.pt`） | `cv` |

全片多帧统计（L2 验收）另见 `armor_pipeline/multi_frame.py`：每 60 帧抽 1 帧、共 104 帧跑全链，输出统计表与最差帧定位；本机实测成功率 77.9%、RMS 中位 1.670px，细节见 `README.md`。

### 5.2 Docker 方式

视频在宿主机，用挂载传进去；输出目录也挂载出来，否则容器一删结果就没了：

```bash
docker run --rm \
  -v "D:/data":/app/data \
  -v "D:/rm_out":/app/armor_pipeline/out \
  rm-armor-pipeline:0.1 \
  python main.py --video /app/data/original_video.mp4
```

Windows PowerShell 下把 `\` 换行改成反引号 `` ` ``，或写成一行。

### 5.3 换机验收清单（考卷「能在其他电脑上运行程序」）

在另一台电脑上逐条打勾：

- [ ] 按第 3 节装好依赖，`python -c "import cv2, numpy; print(cv2.__version__)"` 有输出
- [ ] 把 `config.py` 的 `VIDEO_PATH` 改成本机视频路径（或用 `--video` 传）
- [ ] `python main.py` 退出码 0，终端打印「已导出 result.csv / result_vis.png」
- [ ] `result.csv` 有一行数据，`rms` 列 < 1
- [ ] `result_vis.png` 能看到灯条绿框、红色角点、黄色编号

**基准值（本机实跑）**：`Z=2.057m / RMS=0.211px`。换机后视频、帧号一致时，角点坐标应完全相同；`rms` 允许因 OpenCV 小版本差异有微小浮动。

---

## 6. 为什么选「只写文档」而不是交镜像

考卷第 77–88 行是**二选一**：① 提供可运行 Docker 环境，② 提供 `docker.md`。选②的依据：

1. 本工程纯 CPU、无 GPU 依赖、无系统服务，环境复现只需 4 个 pip 包，容器化收益低。
2. 考卷第 120 行自己也提示「不要用 docker？（可能有性能损失）」——轻薄本场景下镜像构建和多一层抽象反而是负担。
3. 本文档已给出完整 Dockerfile + 构建命令 + 运行命令，需要镜像时一条 `docker build` 即可生成，没有信息损失。

---

## 7. 已知限制

- `result_vis.png` 每次运行覆盖，已加入 `.gitignore`，不进仓库；需要图就重跑一次。
- 大权重 `yolov8n.pt`（6.5MB）和导出的 IR（12.9MB）同样被 `.gitignore` 排除，按 `openvino/ov02.py` 可重新生成。
- 默认处理单帧（`--frame`）；全片批量统计已由 `multi_frame.py` 实现，E 项自训模型已接入 `--detector yolo` 双轨。
- `result.csv` / `result_vis.png` 为「谁最后跑就是谁」的生成物；交付样例请用 `python main.py --detector cv` 收尾（两分支第 1500 帧输出同为 `Z=2.057m / RMS=0.211px`）。
