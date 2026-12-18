# Factory Safety Agent

工厂安全监管 + 人员考勤 + 环境监测的 LLM 应用 demo：YOLO11 检测安全帽 / 反光衣 / 危险区域闯入，视觉大模型复核报警截图，人脸考勤，LangGraph Agent 用自然语言查询报警和考勤并生成日报。全部可在 CPU 上运行。

A CPU-only demo of a factory safety platform: PPE and danger-zone detection with YOLO11, VLM re-check of alert snapshots, face attendance, and a LangGraph agent that answers questions over alerts and attendance.

**状态 Status：** 架构已定，代码尚未开始。接手请看 [HANDOFF.md](HANDOFF.md)。

## 配置 Config

```bash
cp .env.example .env   # 填入 DeepSeek API key（文本和视觉共用）
```

## License

MIT. Depends on Ultralytics (AGPL-3.0).
