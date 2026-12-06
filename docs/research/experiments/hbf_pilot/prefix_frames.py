import argparse
from collections import deque
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw

from audit import WINDOWS


def sampled_frames(video, begin, end, step):
    with av.open(str(video)) as stream:
        track = stream.streams.video[0]
        origin = float((track.start_time or 0) * track.time_base)
        if begin > 0:
            stream.seek(int((origin + begin) / track.time_base), stream=track)
        next_sample = begin
        for frame in stream.decode(track):
            if frame.time is None:
                continue
            time = frame.time - origin
            if time > end:
                break
            if time < next_sample:
                continue
            scale = min(1, 240 / frame.width, 140 / frame.height)
            reduced = frame.reformat(width=round(frame.width * scale), height=round(frame.height * scale))
            yield time, reduced.to_image()
            next_sample = begin + ((time - begin) // step + 1) * step


def write_pages(frames, destination, case_number):
    count = 0
    for offset in range(0, len(frames), 18):
        page = frames[offset : offset + 18]
        sheet = Image.new("RGB", (3 * 256, ((len(page) + 2) // 3) * 166), "#172033")
        draw = ImageDraw.Draw(sheet)
        for index, (time, frame) in enumerate(page):
            x, y = (index % 3) * 256, (index // 3) * 166
            sheet.paste(frame, (x + (256 - frame.width) // 2, y))
            draw.text((x + 9, y + 142), f"{time:.2f}s", fill="white")
        sheet.save(destination / f"case-{case_number:02}-{offset // 18 + 1:02}.jpg", quality=86)
        count += len(page)
    return count


def fifo_hits(video, evidence, query):
    low, high = evidence
    begin = max(0, min(low - 2, query - max(WINDOWS) - 2))
    buffers = {window: deque() for window in WINDOWS}
    for time, _ in sampled_frames(video, begin, query, step=1):
        for window, buffer in buffers.items():
            buffer.append(time)
            while buffer and buffer[0] < time - window:
                buffer.popleft()
    return {
        window: any(max(query - window, low) <= time <= high for time in buffer)
        for window, buffer in buffers.items()
    }


def main():
    parser = argparse.ArgumentParser(description="Create chronological frames without displaying QA labels.")
    parser.add_argument("sample_dir", type=Path)
    parser.add_argument("--step", type=float, default=2)
    parser.add_argument("--window", type=float, default=60)
    parser.add_argument("--fifo", action="store_true", help="Measure annotated frame overlap at query time")
    args = parser.parse_args()
    if args.step <= 0 or args.window <= 0:
        parser.error("--step and --window must be positive")

    frame_dir = args.sample_dir / "prefixes"
    frame_dir.mkdir(exist_ok=True)
    manifest = json.loads((args.sample_dir / "manifest.json").read_bytes())
    for index, case in enumerate(manifest, start=1):
        video = args.sample_dir / case["local_video"]
        evidence = case["intervals"][0]
        if args.fifo:
            hits = fifo_hits(video, evidence, case["query"])
            print(f"Case {index}: " + ", ".join(f"{window}s={int(hit)}" for window, hit in hits.items()))
            continue
        begin = max(0, evidence[0] - 6)
        end = min(case["query"], evidence[1] + args.window)
        frames = list(sampled_frames(video, begin, end, args.step))
        print(f"Case {index}: {write_pages(frames, frame_dir, index)} frames in [{begin:.2f}, {end:.2f}] s")


if __name__ == "__main__":
    main()
