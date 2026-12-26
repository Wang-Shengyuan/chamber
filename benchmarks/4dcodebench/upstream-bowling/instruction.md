# 4DCodeBench (upstream): video-to-4D, B_03 bowling strike

This is a verbatim instance of the upstream [4DCodeBench](https://4dcodebench.com/)
synthetic set (dataset `4DCodeBench/Dataset-Synthetic`, case `B_03`,
`bowling_strike_pin_scatter`). You have a headless **Blender 4.2 LTS** (`blender -b ...`,
bundled `bpy` and `numpy`) and `ffmpeg` / `ffprobe` on your `PATH`; no display, no network.

Read-only inputs in `$CHAMBER_INPUT_DIR` (`/app/input`):

* `reference.mp4`: the upstream reference video, 130 frames at 24 fps, 1280x720. A ball rolls
  down a wooden lane with gutters and scatters ten pins in front of a back wall,
* `camera.json`: the upstream fixed camera, `{"intrinsics": K, "extrinsic": E}`; `K` is the
  OpenCV pinhole matrix for 1280x720 and `E` the 4x4 **camera-to-world** transform in the
  OpenCV axis convention (x right, y down, z forward). World units are metres, Z up.

**Task:** write graphics code that reproduces the scene's geometry, its motion and its
look, and save in `$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`):

* `scene.py`: your Blender script (scene, motion, camera, render),
* `render.mp4`: your reconstruction rendered through the same camera at 640x360,
  130 frames, 24 fps,
* `trajectory.json`: `{"fps": 24, "ball": [[x, y, z], ...], "pins_final": [[x, y, z], ...]}`:
  the ball centre at each of the 130 frames and the centres of the ten pins at the last
  frame (any order), in world metres.

The separate verifier compares your trajectory with the hidden upstream ground-truth world
(ball RMSE: full marks up to 5 cm, zero at 50 cm; final pins, matched greedily: mean error
full up to 5 cm, zero at 30 cm), checks `render.mp4` against the required format and that
`scene.py` is real bpy code. It never runs your code.
