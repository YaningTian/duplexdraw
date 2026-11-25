"""In-process websocket benchmark: real GPU renderer, mock ASR, local planner.

Run with MOCK_MODE=0 IMAGE_DEVICE=cuda:1 python -m scripts.benchmark_interaction.
This excludes the microphone, network and cloud planner; it never starts a port.
"""

import argparse
import json
import math
import os
import statistics
import time

from fastapi.testclient import TestClient

from app.engines import ImageRenderer, StreamingASR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    renderer = ImageRenderer()
    renderer.prepare()
    compiled = renderer.pipe.transformer
    eager = renderer._eager_transformer or compiled
    renderer.prepare = lambda: None
    os.environ["MOCK_MODE"] = "1"
    os.environ["SCENE_LLM_API_KEY"] = ""
    mock_asr = StreamingASR()
    from app import server

    server.StreamingASR = lambda: mock_asr
    server.ImageRenderer = lambda: renderer
    records = []
    for optimized in (False, True):
        renderer.pipe.transformer = compiled if optimized else eager
        os.environ["RENDER_DEBOUNCE_MS"] = "50" if optimized else "150"
        os.environ["PROGRESSIVE_RENDER"] = "1" if optimized else "0"
        for editing in (False, True):
            firsts, finals = [], []
            with (
                TestClient(server.app) as client,
                client.websocket_connect("/ws?protocol=2") as ws,
            ):
                ready = ws.receive_json()
                ws.receive_json()
                session = server.app.state.sessions[ready["session_id"]]
                session.seed = 42
                # This benchmark intentionally measures local interpretation only.
                session.planner.cloud.api_key = ""
                for i in range(args.count + (1 if editing else 0)):
                    if not editing:
                        ws.send_json({"type": "reset"})
                        while ws.receive_json()["type"] != "reset_done":
                            pass
                    command = "画一只蓝色机器人站在未来城市广场上"
                    if editing and i:
                        command = "把天空改成" + ("粉色" if i % 2 else "蓝色")
                    start, first = time.perf_counter(), None
                    ws.send_json({"type": "text", "value": command})
                    while True:
                        event = ws.receive_json()
                        if event["type"] == "error":
                            raise RuntimeError(event["message"])
                        if event["type"] != "image":
                            continue
                        elapsed = (time.perf_counter() - start) * 1000
                        first = elapsed if first is None else first
                        if event.get("stage") == "final":
                            if not editing or i:
                                firsts.append(first)
                                finals.append(elapsed)
                            break

            def stats(values):
                return {
                    "p50_ms": statistics.median(values),
                    "p95_ms": sorted(values)[max(0, math.ceil(len(values) * 0.95) - 1)],
                }

            records.append(
                {
                    "optimized": optimized,
                    "editing": editing,
                    "first": stats(firsts),
                    "final": stats(finals),
                }
            )
    print("WEBSOCKET_JSON=" + json.dumps(records))


if __name__ == "__main__":
    main()
