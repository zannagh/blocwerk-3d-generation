"""decode_gray yields the frames stored in a file, also when the frame rate varies."""

import shutil
import subprocess

import pytest

from scanpipe.video import decode_gray


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_variable_frame_rate_keeps_stored_frames(tmp_path):
    clip = tmp_path / "vfr.mov"
    # 10 frames at 30 fps with a 0.1 s gap after frame 5: a constant-rate output would add 3 frames
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=30", "-frames:v", "10",
                    "-vf", "setpts='N/30/TB+if(gte(N,5),0.1/TB,0)'", "-fps_mode", "passthrough",
                    "-c:v", "mjpeg", str(clip)], check=True)
    assert sum(1 for _ in decode_gray(clip, 32, 18)) == 10
