"""Run from project root: python -m scripts.benchmark_render --count 20."""

import argparse
import json
import math
import os
import statistics
import time

from app.engines import ImageRenderer, image_to_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    renderer = ImageRenderer()
    if args.prepare:
        renderer.prepare()
    prompt = "A blue robot standing in a futuristic city square, cinematic lighting"
    reference = renderer.render(prompt, width=768, height=768, seed=42)
    records = []
    for editing in (False, True):
        ref = reference if editing else None
        for size in (512, 768):
            renderer.render(prompt, ref, width=size, height=size, seed=42)
            timings, encodings, lengths = [], [], []
            for _ in range(args.count):
                start = time.perf_counter()
                image = renderer.render(prompt, ref, width=size, height=size, seed=42)
                timings.append((time.perf_counter() - start) * 1000)
                start = time.perf_counter()
                data = image_to_bytes(image, preview=size == 512)
                encodings.append((time.perf_counter() - start) * 1000)
                lengths.append(len(data))
            ordered = sorted(timings)
            records.append(
                {
                    "editing": editing,
                    "size": size,
                    "count": args.count,
                    "p50_ms": statistics.median(timings),
                    "p95_ms": ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)],
                    "encode_p50_ms": statistics.median(encodings),
                    "bytes": statistics.median(lengths),
                }
            )
    print(
        "BENCHMARK_JSON="
        + json.dumps(
            {
                "device": renderer.device,
                "compile_status": renderer.compile_status,
                "records": records,
            }
        )
    )


if __name__ == "__main__":
    os.environ.setdefault("MOCK_MODE", "0")
    main()
