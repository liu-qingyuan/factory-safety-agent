"""Gradio demo UI: 视频检测 / 报警列表 / 安全助手.

    python -m factory_safety.app.ui          # http://0.0.0.0:7860

Talks to the backend in-process (pipeline runner, event store, SafetyAgent), not via the
HTTP API. ``build_ui(cfg, store, agent)`` only builds the Blocks; tests inject a store and
an agent and never launch.

The runner writes mp4v, which browsers usually cannot play; when ``ffmpeg`` is on PATH the
annotated video is re-encoded to H.264 for the player, otherwise only the download link
(and the alert snapshots in 报警列表) are shown.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry calls

import gradio as gr  # noqa: E402

from factory_safety.core import registry
from factory_safety.core.config import Settings, get_settings
from factory_safety.core.interfaces import EventStore
from factory_safety.llm.agent import SafetyAgent
from factory_safety.pipeline import runner

log = logging.getLogger(__name__)

OUTPUT_DIR = Path("outputs/ui")
ALERT_COLUMNS = ["时间", "类型", "摄像头", "跟踪ID", "复核状态", "复核说明"]
EXAMPLE_QUESTIONS = ["今天谁迟到了", "下午有几次没戴安全帽", "闯入危险区域应该怎么处理", "写一份今天的安全日报"]


def to_h264(path: str) -> str | None:
    """Browser-playable H.264 copy of ``path`` via ffmpeg, or None if ffmpeg is missing/fails."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    out = str(Path(path).with_name(Path(path).stem + "_h264.mp4"))
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("H.264 re-encode failed: %s", exc)
        return None
    return out


def build_ui(
    cfg: Settings | None = None,
    store: EventStore | None = None,
    agent: SafetyAgent | None = None,
) -> gr.Blocks:
    cfg = cfg or get_settings()
    store = store or registry.build_store(cfg)
    agent = agent or registry.build_agent(cfg, store=store)

    # -- callbacks -----------------------------------------------------------

    def run_video(video: str | None, max_frames: float, vlm: bool):
        source = video or cfg.video_source
        out = OUTPUT_DIR / f"annotated_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        try:
            summary = runner.run(
                cfg.model_copy(update={"vlm_enabled": vlm}), source,
                max_frames=int(max_frames) or None, output_video=str(out),
            )
        except Exception as exc:
            raise gr.Error(f"检测失败：{exc}") from exc
        raw = summary.output_video
        return (to_h264(raw) if raw else None), raw, summary.model_dump()

    def load_alerts():
        alerts = store.list_alerts(limit=200)
        rows = [
            [a.ts.strftime("%Y-%m-%d %H:%M:%S"), a.type.value, a.camera_id,
             "" if a.track_id is None else a.track_id, a.review_status.value, a.review_note or ""]
            for a in alerts
        ]
        return rows, [a.id for a in alerts], None, ""

    def show_alert(ids: list[str], evt: gr.SelectData):
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        alert = store.get_alert(ids[row]) if 0 <= row < len(ids) else None
        if alert is None:
            return None, "未找到该报警"
        image = alert.snapshot_path if alert.snapshot_path and Path(alert.snapshot_path).is_file() else None
        detail = (
            f"**{alert.type.value}** · {alert.ts:%Y-%m-%d %H:%M:%S} · {alert.camera_id}"
            f" · 复核：{alert.review_status.value}\n\n{alert.review_note or ''}"
            + ("" if image else "\n\n（无截图）")
        )
        return image, detail

    def chat(question: str, chat_log: list, history: list):
        question = (question or "").strip()
        if not question:
            return "", chat_log, history
        chat_log = chat_log + [{"role": "user", "content": question}]
        try:
            ans = agent.ask(question, history=history or None)
        except Exception as exc:
            return "", chat_log + [{"role": "assistant", "content": f"出错了：{exc}"}], history
        if ans.tool_calls:
            lines = [
                f"- `{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})`\n  → {tc['result']}"
                for tc in ans.tool_calls
            ]
            chat_log.append({
                "role": "assistant",
                "content": "\n".join(lines),
                "metadata": {"title": f"调用了 {len(ans.tool_calls)} 个工具", "status": "done"},
            })
        chat_log.append({"role": "assistant", "content": ans.answer})
        return "", chat_log, ans.messages

    # -- layout --------------------------------------------------------------

    default_video = cfg.video_source if Path(cfg.video_source).is_file() else None
    with gr.Blocks(title="工厂安全生产助手") as demo:
        gr.Markdown("# 工厂安全生产助手")
        with gr.Tab("视频检测"):
            with gr.Row():
                with gr.Column():
                    video_in = gr.Video(value=default_video, sources=["upload"], label="输入视频（默认示例视频）")
                    max_frames = gr.Number(value=150, precision=0, minimum=0, label="最多处理帧数（0 = 全部）")
                    vlm = gr.Checkbox(value=cfg.vlm_enabled, label="启用视觉大模型复核")
                    run_btn = gr.Button("开始检测", variant="primary")
                with gr.Column():
                    video_out = gr.Video(label="标注后视频", interactive=False)
                    video_file = gr.File(label="下载标注视频（原始 mp4）")
                    summary = gr.JSON(label="运行摘要")
            run_btn.click(run_video, [video_in, max_frames, vlm], [video_out, video_file, summary])

        with gr.Tab("报警列表"):
            alert_ids = gr.State([])
            refresh = gr.Button("刷新")
            with gr.Row():
                table = gr.Dataframe(headers=ALERT_COLUMNS, interactive=False, wrap=True, scale=3)
                with gr.Column(scale=2):
                    snapshot = gr.Image(label="报警截图", interactive=False)
                    detail = gr.Markdown()
            refresh.click(load_alerts, None, [table, alert_ids, snapshot, detail])
            table.select(show_alert, [alert_ids], [snapshot, detail])
            demo.load(load_alerts, None, [table, alert_ids, snapshot, detail])

        with gr.Tab("安全助手"):
            history = gr.State([])
            chatbot = gr.Chatbot(label="安全助手", height=520)
            question = gr.Textbox(placeholder="输入问题后回车", show_label=False)
            gr.Examples(EXAMPLE_QUESTIONS, inputs=question, label="示例问题")
            clear = gr.Button("清空对话")
            question.submit(chat, [question, chatbot, history], [question, chatbot, history])
            clear.click(lambda: ([], []), None, [chatbot, history])
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = get_settings()
    build_ui(cfg).launch(
        server_name="0.0.0.0", server_port=7860,
        allowed_paths=[str(Path(cfg.snapshot_dir).resolve()), str(OUTPUT_DIR.resolve())],
    )


if __name__ == "__main__":
    main()


__all__ = ["build_ui", "main", "to_h264"]
