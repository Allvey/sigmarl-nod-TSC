"""Stream RGB frames to ffmpeg without OpenCV or an in-memory video list."""
from pathlib import Path
import shutil
import subprocess


class VideoSink:
    def __init__(self, filename, fps):
        self.encoder = shutil.which("ffmpeg")
        if not self.encoder:
            raise RuntimeError("Video export requires ffmpeg; use --no-video for a live view")
        self.filename, self.fps = Path(filename), fps
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        self.process = None
        self.shape = None

    def write(self, frame):
        import numpy as np
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Video frame must be RGB")
        if self.process is None:
            self.shape = frame.shape
            h, w = frame.shape[:2]
            self.process = subprocess.Popen([
                self.encoder, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "pipe:0", "-an",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-threads", "1",
                "-pix_fmt", "yuv420p", str(self.filename)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        if frame.shape != self.shape:
            raise ValueError("Video frame dimensions changed")
        self.process.stdin.write(frame.tobytes())

    def close(self):
        if self.process is None:
            return
        process, self.process = self.process, None
        process.stdin.close()
        message = process.stderr.read().decode(errors="replace")
        if process.wait() != 0:
            raise RuntimeError("Video encoder failed: " + message)
