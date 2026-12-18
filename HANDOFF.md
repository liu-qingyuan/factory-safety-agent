# HANDOFF: Factory Safety Agent

> 给接手的 AI / 开发者。中文为主，关键处附英文。跑法、配置、API 见 [README.md](README.md)，本文件只记录目标、架构约束、已验证事实和剩余工作。
> Updated 2026-12-18. State: **end-to-end chain works on CPU with trained PPE weights (150 tests pass); all four alert types verified on the sample video.** Start at "4. 剩余工作".

## 1. 项目目标 Goal

做一个可演示的「工厂安全监管 + 人员考勤 + 环境监测」平台，用于 LLM 应用开发岗位面试作品集。目标是 **一条真实可跑通的端到端链路**，而不是功能堆砌。全部能在 CPU 上运行，不需要 GPU。

| 场景 | 实现方式 |
|---|---|
| 安全监管 | YOLO11 检测未戴安全帽、未穿反光衣、闯入危险区域 |
| 人员行为分析 | ByteTrack 跟踪 + 多边形区域 + 持续时间 / 冷却规则 |
| 考勤 | InsightFace 人脸注册与识别，打卡记录存 SQLite |
| 环境监测 | 模拟传感器读数 + 阈值报警 |
| 大模型 | 报警截图交给视觉大模型复核并写描述；Agent 用 Function Calling 查询报警/考勤/传感器、生成日报；安全规程 BM25 RAG |

## 2. 架构约束 Architecture rules（保持）

1. **每个能力是一个 `typing.Protocol`**（`core/interfaces.py`）+ 一个或多个实现，实现只在 `core/registry.py` 里按配置懒加载构造（组装根）。新增实现时改 registry，不在业务代码里 import 实现类。
2. **模块之间只通过 pydantic 事件模型（`core/schemas.py`）和 EventStore 交流**。视觉流水线只产生事件，VLM 复核回写复核结论，Agent / API / UI 只读。
3. 外部依赖（权重、大模型 API、摄像头）都在适配器层；规则、考勤、去重、报表是纯 Python，测试用 Fake，不依赖网络和权重。
4. 所有 `datetime` 是 naive 本地时间。

架构图见 README。代码即契约：schemas / interfaces / registry 的文件头注释是最新说明，不要在本文件里再抄一份。

Agent 工具（全部只读）：`query_alerts`、`count_alerts`、`query_attendance`、`list_late_employees`、`get_latest_sensor_readings`、`search_safety_rules`、`get_daily_summary`。

已做的设计决定：
- **no_helmet 判定**：直接信任检测器的 `no_helmet` / `no_vest` 类别（原方案 A），误报交给视觉大模型复核。
- **VLM 复核**：流水线内同步调用；`VLM_ENABLED=false` 或 `--no-vlm` 时用 `NoopReviewer`，状态 `skipped`。环境报警没有截图，同样 `skipped`。
- **Gradio UI 进程内直接调用** runner / store / agent，不走 HTTP API。

## 3. 已验证的事实 Verified facts

- **环境**：Python 3.13，Linux 4 核 CPU。`torch 2.16` + `ultralytics 8.4.246` + `onnxruntime 1.32` + `insightface 2.2` + `langgraph 1.3` + `gradio 6.34` + `fastapi 0.168` 一起装成功，`requirements.txt` 即这套组合。
- **torch 安装**：`download.pytorch.org` 在本环境被拦，CPU index 用不了，实际装的是 PyPI torch（CUDA 版，venv 约 6.7 GB）。能访问时优先用 `--index-url https://download.pytorch.org/whl/cpu`。
- **跟踪器**：supervision 0.34 已经没有 `ByteTrack`（>= 0.27 移除），改用 `ultralytics.trackers.byte_tracker.BYTETracker`，需要 `lap`。supervision 已从依赖中去掉。
- **人脸**：InsightFace `buffalo_s` 在 CPU 上实测约 90 ms/帧，模型包首次使用自动下载。流水线每秒视频时间采样一次人脸。
- **DeepSeek**：OpenAI 兼容，`base_url=https://api.deepseek.com`，模型 `deepseek-flash`。**文本、function calling、图片输入（base64 data URL 的 `image_url`）均已用真实调用验证**，一个 key 同时覆盖 Agent 和视觉复核。
- **检测模型**：没有许可清楚、可直接下载的现成安全帽权重，所以在 Ultralytics Construction-PPE（train 800 / val 200，12 类，CC BY 4.0）上微调 `yolo11n.pt`。规则只用 `Person / helmet / no_helmet / vest / no_vest`。`scripts/download_assets.py` 下载权重和数据集，`scripts/train_ppe.py` 训练并把 `best.pt` 复制到 `weights/ppe_yolo11n.pt`。
- **PPE 权重（已验收）**：CPU 训练 50 轮 / 1.3 小时，val mAP50 总体 0.72：Person 0.90、vest 0.90、helmet 0.77、no_vest 0.70、no_helmet 0.60（召回偏低，误报交给 VLM 复核）。示例视频前 300 帧：no_helmet 5、no_vest 4、zone_intrusion 9、env_threshold 6；VLM 复核 9 confirmed / 9 rejected（拒绝的多为戴了安全帽或目标过小，复核说明合理），`detector_fallback=false`，约 3 fps。想提高 no_helmet 召回可用 GPU（`--device 0 --imgsz 640 --epochs 100 --time 0`）重训。
- **检测器回退**：`weights/ppe_yolo11n.pt` 不存在时用 COCO `yolo11n.pt`，只出 `Person`，只能产生 `zone_intrusion`。运行摘要的 `detector_fallback` 字段会标明。用回退模型在示例视频上已跑通：检测 → 跟踪 → 区域闯入 → 截图 → VLM 复核（`confirmed` 且描述准确）→ Agent 查询 → Gradio 三个 tab（截图在 `docs/images/`）。CPU 上约 3 fps。
- **示例视频**：没有找到可用的授权真实视频。`download_assets.py --sample-video` 用 val 图片生成幻灯片视频 `data/videos/sample.mp4`（1280×720，每张约 2 秒，10 fps），足以触发 `ALERT_MIN_SECONDS=1.5`。

## 4. 剩余工作 What's left

已完成：第 2 节所有模块（core / ingest / perception / rules / store / llm / pipeline / app）、三个脚本、安全规程语料、150 个测试、README 和截图。

待做，按优先级：
1. **真实演示视频**：找一段公开授权、有工人且部分没戴安全帽的工地/工厂视频（Pexels、Pixabay 等，确认授权），放 `data/videos/`，不提交；按画面调 `DANGER_ZONE`。
2. **演示 GIF**：录 Gradio 三个 tab 的操作，放 `docs/images/` 并在 README 引用。
3. **可选 Dockerfile**（CPU 镜像，注意 torch 体积）。

## 5. 待定问题 Open questions

- **示例视频授权**：见第 4 节第 2 项，目前只有幻灯片视频，跟踪和持续时间规则展示效果差。
- **许可**：Ultralytics 是 AGPL-3.0，仓库是 MIT，README 已注明。作品集问题不大，若对外提供服务需再评估。
- **面试口径**：可以说「自己做过一个这样的 demo」，不要说成落地过的商用项目。
