"""Expose native LeRobot v3 PushT replay through an in-process LwM2M resource API.

Run: python pusht_replay.py DATASET_DIRECTORY --episode 0 [--vision]
Dependencies: pyarrow and imageio-ffmpeg. Dataset: huggingface.co/datasets/lerobot/pusht.
Object IDs are provisional. This adapter can back Read/Execute handlers.
"""
import argparse
import base64
import json
from pathlib import Path
import struct
import zlib
from urllib.request import ProxyHandler, Request, build_opener

import imageio_ffmpeg
import pyarrow.parquet as pq

ACTUATOR = "/32771/0"
CAMERA = "/32772/0"


def encode_png(rgb, width, height):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    stride = width * 3
    if len(rgb) != stride * height:
        raise ValueError("Incomplete RGB frame")
    scanlines = b"".join(b"\0" + rgb[i:i+stride] for i in range(0, len(rgb), stride))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")


def samples(root, episode):
    info = json.loads((root / "meta/info.json").read_text())
    matches = []
    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        matches.extend(pq.read_table(path, filters=[("episode_index", "=", episode)]).to_pylist())
    if len(matches) != 1:
        raise ValueError(f"Expected one entry for episode {episode}, found {len(matches)}")
    meta = matches[0]
    video = "videos/observation.image/"
    data_path = info["data_path"].format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
    video_path = info["video_path"].format(video_key="observation.image",
        chunk_index=meta[video+"chunk_index"], file_index=meta[video+"file_index"])
    rows = pq.read_table(root / data_path, filters=[("episode_index", "=", episode)],
        columns=["frame_index", "timestamp", "observation.state", "action"]).to_pylist()
    if not rows or len(rows) != meta["length"]:
        raise ValueError("Incomplete episode records")
    frames = imageio_ffmpeg.read_frames(str(root / video_path), pix_fmt="rgb24")
    try:
        video_info = next(frames)
        fps = video_info["fps"]
        if abs(info["fps"] - fps) > 0.001:
            raise ValueError("Video rate differs from dataset rate")
        # Use the episode's offset in the concatenated video, even for episode > 0.
        for _ in range(round(meta[video+"from_timestamp"] * fps)):
            next(frames)
        for i, row in enumerate(rows):
            if row["frame_index"] != i or abs(row["timestamp"] * fps - i) > 0.01:
                raise ValueError("Record and frame timestamps do not align")
            yield row, encode_png(next(frames), *video_info["size"])
    finally:
        frames.close()


class PushTReplay:
    """One cursor shared by actuator and camera. Reads never advance it."""
    def __init__(self, source):
        self.source = iter(source)
        self.row, self.image = next(self.source)

    def read(self, path):
        for axis in (0, 1):
            if path == f"{ACTUATOR}/0/{axis}":
                return self.row["observation.state"][axis]
            if path == f"{ACTUATOR}/1/{axis}":
                return self.row["action"][axis]
        if path in (f"{ACTUATOR}/2", f"{CAMERA}/1"):
            return self.row["frame_index"]
        if path == f"{ACTUATOR}/3":
            return self.row["timestamp"]
        if path == f"{CAMERA}/0":
            return self.image
        raise KeyError(path)

    def execute(self, path):
        if path != f"{ACTUATOR}/4":
            raise KeyError(path)
        try:
            self.row, self.image = next(self.source)
        except StopIteration:
            raise EOFError("End of recorded episode") from None


def vision_check(device):
    model = "qwen3.5:9b"
    client = build_opener(ProxyHandler({}))
    body = {
        "model": model, "stream": False, "think": False,
        "options": {"num_gpu": 0, "temperature": 0, "num_ctx": 4096, "num_predict": 256},
        "messages": [{"role": "user", "content":
            "This is a PushT task. Predict the next horizontal movement of the round "
            "pusher: left, right, or still. Reply with exactly one word: left, right, or still.",
            "images": [base64.b64encode(device.read(f"{CAMERA}/0")).decode()]}],
    }
    req = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with client.open(req, timeout=900) as response:
        reply = json.load(response)
        content = reply["message"]["content"]
        if not content.strip():
            raise ValueError(f"Ollama returned empty content (stop reason: {reply.get('done_reason')})")
        prediction = content.strip().lower().strip('."')
        if prediction not in ("left", "right", "still"):
            raise ValueError("Invalid direction from Ollama")
    with client.open("http://127.0.0.1:11434/api/ps", timeout=10) as response:
        loaded = next(m for m in json.load(response)["models"] if m["name"] == model)
    if loaded["size_vram"] != 0:
        raise RuntimeError("CPU-only execution could not be verified")
    delta = device.read(f"{ACTUATOR}/1/0") - device.read(f"{ACTUATOR}/0/0")
    label = "left" if delta < 0 else "right" if delta > 0 else "still"
    print(f"frame={device.read(f'{ACTUATOR}/2')} predicted={prediction} recorded={label} match={prediction == label} VRAM=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--vision", action="store_true", help="evaluate the first frame with CPU Ollama")
    args = parser.parse_args()
    source = samples(args.dataset, args.episode)
    try:
        replay = PushTReplay(source)
        count = 0
        while True:
            assert replay.read(f"{CAMERA}/1") == replay.read(f"{ACTUATOR}/2") == count
            assert replay.read(f"{CAMERA}/0").startswith(b"\x89PNG\r\n\x1a\n")
            if count == 0:
                print("initial state/action:", [replay.read(f"{ACTUATOR}/0/{i}") for i in (0,1)],
                      [replay.read(f"{ACTUATOR}/1/{i}") for i in (0,1)], flush=True)
                if args.vision:
                    vision_check(replay)
            count += 1
            try:
                replay.execute(f"{ACTUATOR}/4")
            except EOFError:
                break
        print(f"Verified episode {args.episode}: {count} synchronized samples")
    finally:
        source.close()


