# HANDOFF: Factory Safety Agent

> 给接手的 AI / 开发者。中文为主，关键处附英文。
> Written 2026-12-18. State: **architecture decided, no application code written yet.** Start at "下一步".

## 1. 项目目标 Goal

做一个可演示的「工厂安全监管 + 人员考勤 + 环境监测」平台，用于 LLM 应用开发岗位面试作品集。目标是 **一条真实可跑通的端到端链路**，而不是功能堆砌。全部能在 CPU 上运行，不需要 GPU。

覆盖的 JD 场景：

| 场景 | 实现方式 |
|---|---|
| 安全监管 | YOLO11 检测未戴安全帽、未穿反光衣、闯入危险区域 |
| 人员行为分析 | supervision ByteTrack 跟踪 + 多边形区域 + 持续时间规则 |
| 考勤 | InsightFace 人脸注册与识别，打卡记录存 SQLite |
| 环境监测 | 模拟传感器读数（温度、粉尘、气体）+ 阈值报警（可选） |
| 大模型 | 报警截图交给视觉大模型复核误报并写事件描述；Agent 用 Function Calling 查询报警/考勤、生成日报；安全规程 RAG |

## 2. 架构 Architecture（已定，必须解耦）

原则：
1. **每个能力是一个接口（`typing.Protocol`）+ 一个或多个实现**，实现通过配置选择，可替换、可 mock。
2. **模块之间只通过统一的事件模型（pydantic）和事件存储交流**，不互相 import 实现类。
3. 视觉流水线只负责「产生事件」，大模型、Agent、界面只负责「消费事件」。两边可以单独运行和测试。
4. 所有外部依赖（模型权重、大模型 API、摄像头）都在适配器层，业务逻辑（规则、去重、考勤判定、报表）是纯 Python，可以不装模型直接单测。

```mermaid
flowchart LR
    subgraph Ingest[采集层]
        VS[VideoSource<br/>file / RTSP / webcam]
        SS[SensorSource<br/>simulated]
    end
    subgraph Perception[感知层]
        DET[Detector<br/>YOLO11 PPE]
        TRK[Tracker<br/>ByteTrack]
        FACE[FaceRecognizer<br/>InsightFace]
    end
    subgraph Rules[规则层 纯 Python]
        RE[RuleEngine<br/>no_helmet / no_vest / zone_intrusion<br/>持续时间 + 冷却去重]
        ATT[AttendanceService<br/>打卡 / 迟到判定]
        ENV[EnvMonitor<br/>阈值判定]
    end
    BUS[(EventStore<br/>SQLite + 截图目录)]
    subgraph LLM[大模型层]
        VLM[VlmReviewer<br/>截图复核]
        AG[Agent<br/>LangGraph + tools]
        RAG[RuleRetriever<br/>安全规程 RAG]
        LC[LLMClient<br/>OpenAI 兼容]
    end
    subgraph App[应用层]
        API[FastAPI]
        UI[Gradio]
    end

    VS --> DET --> TRK --> RE --> BUS
    VS --> FACE --> ATT --> BUS
    SS --> ENV --> BUS
    BUS -- 新报警 --> VLM --> BUS
    VLM --> LC
    AG --> LC
    AG -- tools --> BUS
    AG --> RAG
    API --> BUS
    API --> AG
    UI --> API
```

### 2.1 建议目录结构

```
factory_safety/
  core/
    schemas.py        # 所有 pydantic 模型（见 2.2）
    interfaces.py     # 所有 Protocol（见 2.3）
    config.py         # 读 .env，pydantic-settings 或手写
    registry.py       # 按配置名构造实现：build_detector(cfg) 等
  ingest/
    video.py          # OpenCVVideoSource
    sensors.py        # SimulatedSensorSource
  perception/
    yolo_detector.py  # UltralyticsDetector
    tracker.py        # SupervisionByteTrack
    face.py           # InsightFaceRecognizer
  rules/
    safety_rules.py   # RuleEngine：纯逻辑
    attendance.py     # AttendanceService：纯逻辑
    env_monitor.py    # 阈值判定：纯逻辑
  store/
    sqlite_store.py   # SqliteEventStore
  llm/
    client.py         # OpenAICompatClient + FakeLLMClient（测试用）
    vlm_reviewer.py   # LlmVlmReviewer + NoopReviewer
    rag.py            # 规程切块 + 检索（先用 BM25/关键词，够用）
    agent.py          # LangGraph 图 + 工具
  pipeline/
    runner.py         # 把上面串起来，跑一个视频，产出事件和标注视频
  app/
    api.py            # FastAPI
    ui.py             # Gradio
knowledge/
  safety_rules.md     # 安全规程（RAG 语料，自己写，中文）
scripts/
  download_assets.py  # 下载 yolo11n.pt、Construction-PPE 数据集、示例视频
  train_ppe.py        # 微调检测模型
  register_faces.py   # 注册员工人脸
tests/                # 只测纯逻辑和用 Fake 的集成，不依赖网络和权重
```

### 2.2 事件模型 Schemas（契约，先写这个）

```python
class BBox(BaseModel):
    x1: float; y1: float; x2: float; y2: float

class Detection(BaseModel):
    bbox: BBox
    cls: str            # "Person" | "helmet" | "no_helmet" | "vest" | "no_vest" | ...
    conf: float
    track_id: int | None = None

class FramePacket(BaseModel):          # 不进库，只在流水线内传递
    camera_id: str
    frame_idx: int
    ts: datetime
    # 图像本体用 numpy，放在 dataclass 或 arbitrary_types_allowed

class AlertType(str, Enum):
    NO_HELMET = "no_helmet"
    NO_VEST = "no_vest"
    ZONE_INTRUSION = "zone_intrusion"
    ENV_THRESHOLD = "env_threshold"

class ReviewStatus(str, Enum):
    PENDING = "pending"; CONFIRMED = "confirmed"; REJECTED = "rejected"; SKIPPED = "skipped"

class SafetyAlert(BaseModel):
    id: str
    type: AlertType
    camera_id: str
    ts: datetime
    track_id: int | None
    bbox: BBox | None
    snapshot_path: str | None
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_note: str | None = None     # 视觉大模型写的一句描述
    extra: dict = {}

class AttendanceRecord(BaseModel):
    id: str
    employee_id: str
    name: str
    ts: datetime
    camera_id: str
    similarity: float
    is_late: bool

class SensorReading(BaseModel):
    sensor_id: str; metric: str; value: float; unit: str; ts: datetime
```

### 2.3 接口 Interfaces（Protocol）

```python
class VideoSource(Protocol):
    def frames(self) -> Iterator[tuple[FramePacket, np.ndarray]]: ...

class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]: ...

class Tracker(Protocol):
    def update(self, dets: list[Detection]) -> list[Detection]: ...   # 填好 track_id

class RuleEngine(Protocol):
    def evaluate(self, pkt: FramePacket, dets: list[Detection]) -> list[SafetyAlert]: ...
    # 规则：no_helmet 头框与 Person 框关联；zone 用 Person 框底边中点是否在多边形内；
    # 同一 track 持续 ALERT_MIN_SECONDS 才报，报后 ALERT_COOLDOWN_SECONDS 内不重复报

class FaceRecognizer(Protocol):
    def register(self, employee_id: str, name: str, images: list[np.ndarray]) -> None: ...
    def identify(self, image: np.ndarray) -> list[tuple[str, float, BBox]]: ...  # (employee_id, sim, bbox)

class EventStore(Protocol):
    def add_alert(self, a: SafetyAlert) -> None: ...
    def update_review(self, alert_id: str, status: ReviewStatus, note: str | None) -> None: ...
    def query_alerts(self, start: datetime, end: datetime, type: AlertType | None = None) -> list[SafetyAlert]: ...
    def add_attendance(self, r: AttendanceRecord) -> None: ...
    def query_attendance(self, day: date) -> list[AttendanceRecord]: ...
    def add_reading(self, r: SensorReading) -> None: ...

class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict: ...
    # OpenAI 格式；图片用 content=[{"type":"text"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}]

class VlmReviewer(Protocol):
    def review(self, alert: SafetyAlert, image_path: str) -> tuple[ReviewStatus, str]: ...
```

Agent 工具（function calling），全部只读 EventStore：
- `query_alerts(start, end, type?)`
- `count_alerts(start, end, type?)`
- `query_attendance(day)` / `list_late_employees(day)`
- `get_latest_sensor_readings()`
- `search_safety_rules(query)`（RAG）
- `generate_daily_report(day)`（汇总上面几项再交给 LLM 成文）

示例问题：「今天谁迟到了」「下午有几次没戴安全帽」「闯入危险区域应该怎么处理（引用规程）」「写一份今天的安全日报」。

## 3. 已确认的事实 What has been verified

- **仓库**：此前只有 LICENSE（MIT），本次提交加了本文件、README、`.env.example`、`.gitignore`、`requirements.txt`。**没有任何应用代码。**
- **检测模型权重**：没找到可以直接下载、许可清楚的现成安全帽权重。Hugging Face 上的几个（如 keremberke 系列）在我的环境里访问不了；GitHub 上的候选要么放在网盘、要么未发布、多为 AGPL。**决定：自己在 Ultralytics 官方数据集上微调 YOLO11n。**
  - 预训练权重：`https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt`（已下载验证，5.6 MB）
  - 数据集：Ultralytics Construction-PPE，`https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip`（已下载验证，约 650 MB，train 800 张 / val 200 张）。配置在 ultralytics 包里：`ultralytics/cfg/datasets/construction-ppe.yaml`
  - 12 个类别：`helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest`。规则只需要 `Person / helmet / no_helmet / vest / no_vest`。
  - 训练命令（我启动过，按要求在数据扫描阶段就停了，**没有训练结果**）：
    ```bash
    yolo detect train model=yolo11n.pt data=construction-ppe.yaml imgsz=512 epochs=40 time=1.3 batch=16 device=cpu
    ```
    4 核 CPU 预计 1 小时出一个能演示的模型；有条件就用 Colab T4，`imgsz=640 epochs=100`，半小时左右。产出 `runs/detect/<name>/weights/best.pt`，复制到 `weights/ppe_yolo11n.pt`。权重不要提交到 git。
- **安装**：Python 3.13 + `torch 2.16` + `ultralytics 8.4.246` + `onnxruntime 1.32` 在 Linux CPU 上装成功。注意：直接 `pip install torch` 会装 CUDA 版，venv 6.5 GB；CPU 机器请用 `--index-url https://download.pytorch.org/whl/cpu`。`insightface / langgraph / gradio` **还没装过，没验证**。
- **DeepSeek API**（来自官方文档 api-docs.deepseek.com/guides/vision，2026-12 查阅）：
  - OpenAI 兼容，`base_url=https://api.deepseek.com`
  - 图片输入模型名 `deepseek-flash`（旧名 `deepseek-v4-flash-vision-exp` 仍可用但已退役）
  - 图片放在 `messages[].content` 数组里：`{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}`，可加 `"detail":"low"` 缩到 512×512 省 token
  - 格式 JPEG/PNG/GIF/WebP；单张约 1024 token
  - 所以一个 DeepSeek key 同时覆盖视觉复核和 Agent。

## 4. 下一步 What's left, in priority order

1. **`core/schemas.py` + `core/interfaces.py` + `core/config.py`**：照第 2 节写，这是所有模块的契约。
2. **`rules/` + `store/` + 单测**：纯逻辑，最容易先写对。规则引擎的测试用手造的 `Detection` 列表。
3. **`scripts/download_assets.py` + `scripts/train_ppe.py`**，训练放后台跑。训练期间可以先用 COCO 预训练的 `yolo11n.pt` 检 `person`，把区域闯入这条链路跑通。
4. **`perception/yolo_detector.py` + `tracker.py` + `pipeline/runner.py`**：跑一段视频，输出标注视频、截图、SQLite 里的报警。**这是第一条要跑通的端到端链路。**
5. **`llm/client.py`（含 `FakeLLMClient`）+ `vlm_reviewer.py`**：`VLM_ENABLED=false` 时用 `NoopReviewer`，状态记为 `skipped`。
6. **`llm/agent.py` + `rag.py` + `knowledge/safety_rules.md`**：LangGraph ReAct 风格，工具见 2.3。测试用 `FakeLLMClient` 按脚本返回 tool_call。
7. **`app/api.py` + `app/ui.py`**：Gradio 三个 tab：视频检测、报警列表（带截图和复核结论）、Agent 对话。
8. **人脸考勤**：InsightFace `buffalo_l` 或 `buffalo_s`（CPU 用 s），先装上确认能下载模型包，再写 `register_faces.py`。
9. **环境监测（可选）**：模拟数据 + 阈值，几十行。
10. **README**：架构图、演示 GIF、跑法。可选 Dockerfile。

## 5. 运行方式 How to run（目标形态，尚未实现）

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env            # 填 DeepSeek key
python scripts/download_assets.py
python scripts/train_ppe.py     # 或放一个已训练的 weights/ppe_yolo11n.pt
python -m factory_safety.pipeline.runner --source data/videos/sample.mp4
uvicorn factory_safety.app.api:app --port 8000
python -m factory_safety.app.ui
pytest -q
```

## 6. 待定问题 Open questions

- **示例视频**：还没找到。需要一段公开授权、有工人且部分没戴安全帽的工地/工厂视频（如 Pexels、Pixabay 的免费素材，确认授权后下载到 `data/videos/`，不要提交）。实在没有可以用 Construction-PPE 验证集图片拼成幻灯片视频，但演示效果差。
- **DeepSeek 文本模型名**：文档明确的是图片输入用 `deepseek-flash`；纯文本和 function calling 是否也用它、`deepseek-chat` 是否还可用，没核实。先用 `deepseek-flash`，跑不通就看官方 Models 页面。所以模型名放在 `.env` 里，两处分开配置。
- **no_helmet 判定方式**：方案 A 直接信任 `no_helmet` 类别；方案 B 用 `Person` 框上 1/3 区域与 `helmet` 框的 IoU 关联。建议先 A，误报交给视觉大模型复核。
- **许可**：Ultralytics 是 AGPL-3.0，仓库是 MIT。作品集问题不大，但 README 里应注明依赖 AGPL 组件。
- **面试口径**：可以说「自己做过一个这样的 demo」，不要说成落地过的商用项目。
