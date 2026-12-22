# Design

## Goal

`splatpass run <shot> <output folder>` turns any continuous shot into the passes listed in the README,
without tuning for the shot.

Fixed decisions:

- Splats only: no depth model, no segmentation model.
- Feature extraction, matching, camera solve, training and motion run on the GPU.
- No client data in the repository: no footage, frame, path, or shot name. Tests make their own shots.

## Steps

Each step is one module with one public entry point. It reads and writes the types of `scene.py`, not
the files of another step.

| Step | Module | In → out |
|---|---|---|
| Read | `media.py` | video or image folder → frames, size, rate |
| Features | `features.py` | frames → tracks (frame, point, pixel) |
| Camera | `solve.py` | tracks → one lens, one pose per frame, points |
| Splats | `train.py` | frames, cameras, points → splats |
| Motion | `motion.py` | frames, cameras, splats → motion per frame and per splat |
| Settle | `settle.py` | splats, motion → moving splats put back near the still scene around them |
| Export | `export.py` | cameras, splats → EXR files and the USD camera |

`cli.py` chains them and caches each result in a work folder. The cache key covers the input and every
setting of the steps before it, so an old result is never reused by mistake.

## Outputs of the first version

Only these. Anything derived from them (fog, height, slope) is left to the compositor.

- **`WorldP`** (`X`, `Y`, `Z`) and **`Depth`** (`Z`) come from the rendered splat depth.
- **`Normal`** (`x`, `y`, `z`) is in world space, on the axes of `WorldP`, of unit length and facing
  the camera. Values go from -1 to 1 and are not remapped. It comes from the trained splats: the
  shortest axis of each, blended with the same weights as `Depth`, then normalised. Where `Opacity`
  is 0 it is 0, never NaN.
- **`Opacity`** (`A`) is the accumulated opacity of the splats, not a matte of an object.
- **`ST`** (`S`, `T`, `mask`): `WorldP` projected into the reference frame, an option that defaults to
  the middle of the shot. 0 to 1 across the picture, origin at the bottom left, pixel centres at 0.5
  pixel, as Nuke's STMap reads it. Values are not clamped: outside 0 to 1 means outside the reference
  picture. `mask` is 1 where the reference frame sees the point, 0 where it is outside, behind the
  camera or hidden, found by comparing its depth with the depth of the reference frame. In the
  reference frame itself, `ST` is the identity.
- **3D camera**: one animated camera in a `.usda` file, Z up, with the rate of the shot and the same
  units as `WorldP` and `Depth`. A point of `WorldP` seen through it lands on its own pixel.

Motion is an internal step, not an output: it only tells which splats to settle.

## Conventions

- Camera axes: X right, Y down, Z forward. World axes: X right, Y away, Z up.
- Pixel centres are at 0.5.
- One pinhole lens for the whole shot, no distortion.
- EXR channels are named `<shot>.<Pass>.<channel>`, which Blender and Nuke read as layers.

## Behaviour to guarantee

- A camera that does not travel is refused, with the measured parallax in the message.
- The range of focal lengths that explain the shot is logged, found by solving again with the lens held
  on each side. A wide range is warned about, not refused: the best lens is used.
- `Normal` is checked against the exact normal of the synthetic relief, by its median angle error.
- A shot where nothing moves has no splat to settle: motion is compared with a floor in pixels.
- `WorldP`, `Depth`, `ST` and the camera agree with each other, checked by projecting one into the other.
- Features use PopSift in its VLFeat mode. SiftGPU, and so COLMAP's GPU SIFT, is excluded by its licence.
- Untagged HD video is decoded as BT.709.
- Results are checked against a synthetic shot whose camera, positions and motion are known exactly.

## Known limits

- One shot, no cut. No lens distortion.
- The lens range does not show what the model cannot fit, such as a distorted picture.
- Up is a guess unless the camera pans; an option gives the pitch of the camera.
- The depth of moving things is that of their surroundings, not measured.
