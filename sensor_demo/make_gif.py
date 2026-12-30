"""Turn a rendered clip into the small GIF shown at the top of README.md.

  python make_gif.py output/scene-0061_compare.mp4
"""
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
    raise SystemExit("Usage: python make_gif.py output/your_clip.mp4  (file must exist)")
out = Path("media/demo.gif")
out.parent.mkdir(exist_ok=True)
subprocess.run(
    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-t", "8", "-i", sys.argv[1],
     "-vf", "fps=8,scale=900:-1:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
     str(out)], check=True)
print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
