"""Run a CPU-only Ollama vision loop: python examples/virtual_arm/vision_loop.py"""

import base64
import json
import struct
import zlib
from urllib.request import ProxyHandler, Request, build_opener

from demo import BASE, CAMERA, VirtualArm, VirtualCamera

MODEL = "qwen3-vl:latest"
API = "http://127.0.0.1:11434/api/"
client = build_opener(ProxyHandler({}))


def api(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with client.open(req, timeout=900) as response:
        return json.load(response)


def display_frame(pgm):
    """Magnify the captured marker in red and overlay a fixed blue center line."""
    pixels = pgm.removeprefix(b"P5\n61 9\n255\n")
    width, height = 488, 144
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            gx = x // 8
            if pixels[(y // 16) * 61 + gx]:
                rows.extend((230, 15, 15))
            elif gx == 30:
                rows.extend((15, 70, 220))
            else:
                rows.extend((250, 250, 250))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def observe(pgm):
    image = base64.b64encode(display_frame(pgm)).decode()
    response = api("chat", {
        "model": MODEL, "stream": False, "think": False, "keep_alive": "2m",
        "options": {"num_gpu": 0, "temperature": 0, "num_ctx": 2048},
        "format": {"type": "string", "enum": ["left", "right", "aligned"]},
        "messages": [{"role": "user", "images": [image], "content":
            "Where is the small red rectangle relative to the vertical blue line? "
            "Return left, right, or aligned. Aligned means the red rectangle lies on the line."}],
    })
    decision = json.loads(response["message"]["content"])
    model = next(m for m in api("ps")["models"] if m["name"] == MODEL)
    if model["size_vram"] != 0:
        raise RuntimeError("Expected CPU-only inference")
    return decision


# Source: https://huggingface.co/datasets/lerobot/pusht
# Episode 0, frame 0: observation.state=[222, 97], action=[233, 71].
# Project only the horizontal offset onto the mock joint. Six synthetic
# degrees per dataset unit makes the offset visible in the small camera.
PUSHT_STATE_X = 222
PUSHT_ACTION_X = 233


def run(start=(PUSHT_STATE_X - PUSHT_ACTION_X) * 6):
    arm = VirtualArm()
    camera = VirtualCamera(arm)
    def move(goal):
        arm.write(f"{BASE}/0/0", goal)
        arm.execute(f"{BASE}/2")
        arm.tick(6)

    move(start)
    for _ in range(6):
        camera.execute(f"{CAMERA}/0")
        decision = observe(camera.read(f"{CAMERA}/2"))
        position = arm.read(f"{BASE}/1/0")
        print(f"joint={position:g} deg, vision={decision}, VRAM=0", flush=True)
        if decision == "aligned":
            if camera.read(f"{CAMERA}/3") != 30:
                raise RuntimeError("False alignment on independent pixel check")
            return
        delta = {"left": 33, "right": -33}[decision]
        move(position + delta)
    raise RuntimeError("Alignment did not converge")


if __name__ == "__main__":
    run()

