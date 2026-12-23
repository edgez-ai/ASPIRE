"""Export a previously successful policy test to a compact H.264 MP4."""
import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from visual_policy import evaluate


class Recorder:
    def __init__(self, path, fps=12):
        self.fps = fps
        self.origin = None
        self.count = 0
        self.writer = imageio_ffmpeg.write_frames(str(path), (384,256), fps=fps,
            codec="libx264", quality=7, output_params=["-movflags","+faststart"])
        self.writer.send(None)

    def capture(self, time, render):
        if self.origin is None:
            self.origin = time
        due = int((time-self.origin)*self.fps+1e-8)+1
        if due > self.count:
            frame = cv2.resize(render(), (384,256), interpolation=cv2.INTER_AREA)
            while self.count < due:
                self.writer.send(frame.tobytes())
                self.count += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=int,default=3)
    parser.add_argument("--target",type=int,default=4)
    parser.add_argument("--view",default="diagonal")
    args = parser.parse_args()
    saved = json.loads((args.run/"results.json").read_text())
    case = next((r for r in saved if r["success"] and not r["wrong_object_observation"]
                 and (r["source"],r["target"],r["view"])==(args.source,args.target,args.view)),None)
    if case is None:
        parser.error("No matching successful run")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        path = Path(tmp)/"preview.mp4"
        recorder = Recorder(path)
        try:
            with np.load(args.run/"policy.npz") as weights:
                result = evaluate(weights,args.source,args.target,args.view,case["seed"],recorder=recorder)
        finally:
            recorder.writer.close()
        if not result["success"]:
            raise RuntimeError("Recorded run did not succeed")
        np.testing.assert_allclose(result["actions"],case["actions"],rtol=0,atol=1e-7)
        path.replace(args.out)
        print(f"{recorder.count} frames, {len(result['actions'])} verified actions")


if __name__=="__main__":
    main()
