# Factory Safety Agent

## 项目简介

一个工厂安全监管的 AI 应用 demo，把视觉检测和大模型串成一条完整、可运行的链路，全部在 CPU 上运行。

- **安全监管**：YOLO11（在 Construction-PPE 上微调）+ ByteTrack 跟踪，检测未戴安全帽、未穿反光衣、闯入危险区域；同一人违规持续 1.5 秒才报警，30 秒内不重复报。
- **大模型复核**：报警截图交给视觉大模型（DeepSeek `deepseek-flash`）二次确认，过滤误报并自动写一句事件描述。
- **智能问答**：LangGraph Agent 通过 Function Calling 查询报警、考勤、传感器数据，用 BM25 RAG 检索安全规程并引用条款，可回答“今天谁迟到了”“下午有几次没戴安全帽”“闯入危险区域怎么处理”，并生成安全日报。
- **人脸考勤**：InsightFace 识别员工并记录打卡、判断迟到。
- **环境监测**：模拟温度、粉尘、一氧化碳传感器，超阈值报警。
- **入口**：命令行、FastAPI 接口、Gradio 网页（视频检测 / 报警列表 / 安全助手）。

实测（样例视频前 300 帧，CPU 约 3 fps）：检测模型 val mAP50 0.72；四类报警均能触发，视觉大模型复核 18 条报警、驳回 9 条误报。

A CPU-only portfolio demo: PPE / danger-zone detection, VLM re-check of alert snapshots, face attendance, simulated sensors, and a tool-calling agent over the event store.

| 视频检测 | 报警列表（含 VLM 复核结论） | 安全助手（Agent） |
|---|---|---|
| ![视频检测](docs/images/tab1_video.jpg) | ![报警列表](docs/images/tab2_alerts.png) | ![安全助手](docs/images/tab3_chat.png) |

## 架构 Architecture

```mermaid
flowchart LR
    VS[VideoSource] --> DET[Detector YOLO11] --> TRK[Tracker ByteTrack] --> RE[RuleEngine]
    VS --> FACE[FaceRecognizer InsightFace] --> ATT[AttendanceService]
    SS[SensorSource 模拟] --> ENV[EnvMonitor]
    RE --> BUS[(EventStore SQLite + 截图)]
    ATT --> BUS
    ENV --> BUS
    BUS -- 新报警截图 --> VLM[VlmReviewer] -- 复核结论 --> BUS
    AG[Agent LangGraph] -- 只读工具 --> BUS
    AG --> RAG[RuleRetriever BM25]
    VLM --> LC[LLMClient OpenAI 兼容]
    AG --> LC
    API[FastAPI] --> BUS
    API --> AG
    UI[Gradio] --> BUS
    UI --> AG
```

## 快速开始 Quick start

需要 Python ≥ 3.11（在 3.13 上验证）。命令都在仓库根目录执行。

```bash
python -m venv .venv && source .venv/bin/activate

# 1. 依赖。先装 CPU 版 torch，否则 pip 会装 CUDA 版（venv 约 6.7 GB）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#    如果 download.pytorch.org 访问不了：直接 pip install torch torchvision（PyPI，可用但很大）
pip install -r requirements.txt

# 2. 配置：填 LLM_API_KEY / VLM_API_KEY（同一个 DeepSeek key 即可）
cp .env.example .env

# 3. 资源：weights/yolo11n.pt + datasets/construction-ppe（约 650 MB）
#    --sample-video 额外用验证集图片生成 data/videos/sample.mp4；已存在的文件都会跳过
python scripts/download_assets.py --sample-video

# 4. PPE 模型：CPU 训练约 1.3 小时，结束后自动复制到 weights/ppe_yolo11n.pt
nohup python scripts/train_ppe.py > outputs/train.log 2>&1 &
#    也可以直接放一个训练好的 weights/ppe_yolo11n.pt；GPU 上: --device 0 --imgsz 640 --epochs 100 --time 0

# 5. 跑视觉流水线：标注视频、报警截图、SQLite 事件
python -m factory_safety.pipeline.runner --source data/videos/sample.mp4 --max-frames 300   # 加 --no-vlm 跳过视觉复核

# 6. 问 Agent
python -m factory_safety.llm.agent "今天有多少条闯入危险区域的报警？"

# 7. HTTP API（http://localhost:8000/docs）或 Gradio 界面（http://localhost:7860）
uvicorn factory_safety.app.api:app --port 8000
python -m factory_safety.app.ui

# 8. 测试：不需要网络、权重和 API key
pytest -q
```

人脸考勤（可选）：把照片放到 `data/faces_raw/<工号>_<姓名>/`，然后 `python scripts/register_faces.py --raw-dir data/faces_raw`（`--list` 查看、`--remove E001` 删除）。首次运行会下载 InsightFace `buffalo_s` 模型包。没有注册人脸时流水线照常运行，只是不产生考勤记录。

Gradio 的视频播放器需要 H.264；系统里有 `ffmpeg` 时会自动转码，否则只提供下载链接。

## 配置 Configuration

`.env` 中最常改的项（完整列表见 [.env.example](.env.example)）：

| Key | 默认 | 说明 |
|---|---|---|
| `LLM_API_KEY` / `VLM_API_KEY` | 空 | DeepSeek key；Agent 和视觉复核分开配置，可以填同一个 |
| `LLM_MODEL` / `VLM_MODEL` | `deepseek-flash` | 文本、function calling 和图片输入都已实测可用 |
| `VLM_ENABLED` | `true` | `false` 时不调用视觉大模型，报警复核状态记为 `skipped` |
| `VIDEO_SOURCE` | `data/videos/sample.mp4` | 视频文件、`rtsp://` 地址或摄像头编号 |
| `DETECTOR_WEIGHTS` | `weights/ppe_yolo11n.pt` | 不存在时回退到 COCO `yolo11n.pt` |
| `DANGER_ZONE` | 见示例 | 危险区域多边形，像素坐标 JSON |
| `ALERT_MIN_SECONDS` / `ALERT_COOLDOWN_SECONDS` | `1.5` / `30` | 同一目标持续违规多久才报警 / 报警后多久内不重复报 |
| `DB_PATH` / `SNAPSHOT_DIR` | `data/factory.db` / `outputs/snapshots` | 事件库和报警截图目录 |
| `FACE_MATCH_THRESHOLD` / `WORK_START_TIME` | `0.45` / `09:00` | 人脸匹配阈值 / 迟到判定时间 |

## 设计要点 Design notes

- **接口 + 组装根**：每个能力是一个 `typing.Protocol`（[core/interfaces.py](factory_safety/core/interfaces.py)），实现只在 [core/registry.py](factory_safety/core/registry.py) 里按配置懒加载构造。规则、考勤、去重、报表是纯 Python，测试用 Fake 实现，不装模型、不联网也能跑。
- **EventStore 是视觉侧和大模型侧之间唯一的通道**：流水线只写事件，Agent / API / UI 只读事件（VLM 复核回写复核结论）。两边可以独立运行和测试。
- **时间约定**：所有 `datetime` 都是 naive 本地时间，"今天""迟到"等判定依赖这一点。
- **视觉复核按开关启用**：`VLM_ENABLED=true` 时每条安全报警的截图同步交给视觉大模型，结论为 `confirmed` / `rejected` 加一句描述；环境报警没有截图，记为 `skipped`。
- **检测器回退**：PPE 权重不存在时用 COCO `yolo11n.pt`，只能检出 `Person`，因此只会产生 `zone_intrusion` 报警；`no_helmet` / `no_vest` 需要训练好的 PPE 权重。运行摘要里的 `detector_fallback` 字段会标明。随仓库脚本在 CPU 上训练 1.3 小时得到的 PPE 权重 val mAP50 为 0.72（no_helmet 0.60），示例视频上四类报警都能产生，误报由 VLM 复核拒绝。
- **跟踪器**：supervision 0.34 已移除 ByteTrack，改用 ultralytics 自带的 `BYTETracker`（依赖 `lap`）。

## API

启动后访问 `http://localhost:8000/docs` 查看交互文档。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/alerts?start&end&type&limit` | 报警列表，最新在前，默认最近 100 条 |
| GET | `/alerts/{id}` | 单条报警 |
| GET | `/alerts/{id}/snapshot` | 报警截图（图片） |
| GET | `/attendance?day=YYYY-MM-DD` | 当天考勤，默认今天 |
| GET | `/sensors/latest` | 各传感器最新读数 |
| POST | `/agent/ask` | `{question, history?}` → 回答 + 工具调用记录 |
| POST | `/pipeline/run` | `{source?, max_frames?}` → 运行摘要；同步阻塞，`max_frames` 请设小 |

## 局限与说明 Limitations

- 这是作品集 demo，不是落地过的商用系统。
- 仓库没有附带真实授权的工地视频。`--sample-video` 生成的是 Construction-PPE 验证集图片（CC BY 4.0）拼成的幻灯片视频，每张停约 2 秒，跟踪和持续时间规则的演示效果有限。
- 视觉复核在流水线里同步调用，开启后处理速度受 API 延迟限制；CPU 上检测本身约 3 fps。
- 检测依赖 Ultralytics（AGPL-3.0）。
- [knowledge/safety_rules.md](knowledge/safety_rules.md) 是为演示编写的虚构规程，不是任何正式标准。

## License

MIT（见 [LICENSE](LICENSE)）。依赖的 Ultralytics 为 AGPL-3.0，分发或提供网络服务时请注意其许可要求。
