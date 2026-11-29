"""Actual small RGB export without requiring OpenCV or a graphics window."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from baselines.original_sigmarl.video import VideoSink


def test_video_sink_streams_frames_and_closes_idempotently(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg is unavailable")
    video = tmp_path / "clip.mp4"
    sink = VideoSink(video, fps=20)
    for value in range(8):
        sink.write(np.full((31, 33, 3), value * 20, dtype=np.uint8))
    sink.close()
    sink.close()
    data = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                    "stream=nb_frames,width,height", "-of", "json", str(video)], text=True)
    stream = json.loads(data)["streams"][0]
    assert stream["nb_frames"] == "8" and stream["width"] == 34 and stream["height"] == 32
