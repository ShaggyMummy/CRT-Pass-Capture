# CRT color-pass capture (v0)

A Raspberry Pi drives a **monochrome CRT over composite video**. For every frame of a
source video it shows each color channel in turn as grayscale (R pass, G pass, B pass).
A camera on the Pi's **CSI** port photographs each pass. The Pi rectifies, checks and
stitches the captures, and writes one **MKV** with a separate track per pass plus a
combined color track.

It works offline, frame by frame. The CRT refreshes at about 60 Hz, while the source
footage is usually 24 or 30 fps, so each pass can stay on screen for several refreshes.

It is a network device: drop a video into an **inbox** folder (for example a Samba share)
and the processed MKV appears in the **outbox**.

v0 runs end to end on any Linux box through a **simulator**, so the pipeline can be
tested before the hardware exists. The Pi backends are written but **have not been run on hardware**.

## Quick start (simulator)

```bash
cd crt-pass-capture
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m crtpass demo --out demo_out                 # 24 and 30 fps test clips with audio
python -m crtpass demo --out demo_stale --stale-every 5   # inject stale frames; the marker check catches and retries them
python -m pytest -q
```

Other commands:

```bash
python -m crtpass run INPUT.mov -c config.yaml [-o OUT.mkv] [--exr]
python -m crtpass calibrate -c config.yaml
python -m crtpass watch -c config.yaml          # hot-folder daemon (--once scans and exits)
```

Needs `ffmpeg`/`ffprobe` on PATH.

## Architecture

```mermaid
flowchart LR
  IN[inbox folder<br/>Samba share] --> W[watcher daemon]
  W --> S[source decoder<br/>ffmpeg -> RGB frames]
  S --> P[pass planner<br/>R, G, B per frame]
  P --> M[compose screen<br/>fiducials + pass marker + content]
  M --> D{display backend}
  D -->|Pi| KMS[KMS / framebuffer<br/>composite out] --> CRT[(monochrome CRT)]
  D -->|sim| SD[simulated CRT]
  CRT --> CAM{camera backend}
  SD --> SC[simulated camera<br/>keystone, blur, gamma, noise,<br/>stale/dropped frames]
  CAM -->|Pi| PICAM[Picamera2 CSI<br/>locked exposure/gain/WB/focus]
  CAM --> T[timing strategy<br/>hold N refreshes, settle delay,<br/>discard frames, vsync hook]
  SC --> T
  PICAM --> T
  T --> V[verify marker<br/>pass id + frame index<br/>retry on mismatch]
  V --> C[calibrate<br/>homography + flat-field + gamma]
  C --> ST[stitch<br/>crop content, stack RGB]
  ST --> MKV[MKV writer<br/>Composite, R, G, B + audio]
  ST -.optional.-> EXR[EXR sequence writer]
  MKV --> OUT[outbox folder]
```

### Modules

| Module | Purpose |
|---|---|
| `crtpass/config.py` | YAML config and defaults; relative paths resolve against the config file |
| `crtpass/source.py` | ffprobe metadata and an ffmpeg RGB frame stream |
| `crtpass/passes.py` | pass planner; R/G/B implemented, C/M/Y/LUMA/ALPHA registered as planned |
| `crtpass/layout.py` | screen layout: corner fiducials, marker strip, letterboxed content |
| `crtpass/marker.py` | encodes and decodes the pass-verification marker |
| `crtpass/strategy.py` | pluggable timing (`hold_settle`), trigger hook (`NoTrigger`, `GpioTrigger` stub) |
| `crtpass/display/` | `simulator`, `kms` (pygame/KMSDRM or fbdev, untested) |
| `crtpass/camera/` | `simulator`, `picamera2_backend` (untested) |
| `crtpass/geometry.py` | finds fiducials, computes the homography, rectifies |
| `crtpass/verify.py` | checks a capture's marker against the expected pass and frame |
| `crtpass/calibrate.py` | white/black fields give geometry, flat-field and gamma correction |
| `crtpass/stitch.py` | crops content back to the source size and stacks R, G, B |
| `crtpass/writers/mkv.py` | multi-track FFV1 MKV through ffmpeg |
| `crtpass/writers/exr.py` | optional EXR sequence (float32) through ffmpeg's EXR encoder |
| `crtpass/pipeline.py` | one job end to end |
| `crtpass/watcher.py` | hot-folder daemon |
| `crtpass/cli.py` | `run`, `watch`, `calibrate`, `demo` |

## How a pass is captured

1. The screen is drawn with four white corner squares (fiducials), a marker strip along
   the top, and the pass image letterboxed in the middle.
2. The marker is 30 black/white cells: a black and a white reference, sync bits `10`,
   a 3-bit pass id, a 20-bit frame index and a 3-bit checksum.
3. Strategy `hold_settle`: show the pass, wait `settle_refreshes` CRT refreshes, throw
   away `discard_after_change` camera frames, then keep the first frame whose exposure
   started after the settle time. The exposure start comes from the camera metadata
   (Picamera2 `SensorTimestamp`).
4. The capture is rectified with the calibration homography and the marker is decoded.
   If it is unreadable or names a different pass or frame (a stale or mislabeled
   capture), the pass is shown again and retried up to `max_retries` times.
5. Flat-field correction: `(img - black) / (white - black)`, then `^(1 / crt_gamma)`.
6. The content area is cropped and resized to the source resolution.

Timing will be tuned on the real CRT, which is why strategies are pluggable. A hardware
vsync/trigger hook exists (`timing.use_hardware_trigger`) but `GpioTrigger` is a stub.

## Output format

| Track | Content | Codec / pixel format | Title |
|---|---|---|---|
| 0 | combined color (R, G, B passes stacked) | FFV1, gbrp16le (lossless) | `Composite` |
| 1 | red pass | FFV1, gray16le (or gray) | `R` |
| 2 | green pass | FFV1, gray16le | `G` |
| 3 | blue pass | FFV1, gray16le | `B` |
| audio | source audio, stream-copied | same as source | |

All video tracks have the source frame rate and frame count, and identical timestamps.
Optional EXR export (`output.exr: true` or `--exr`) writes `<name>_exr/{composite,R,G,B}/*.exr`
as 32-bit float frames.

## Calibration

`crtpass calibrate` shows a white content field and a black content field, both with the
fiducials lit. It finds the four corner squares, computes the camera-to-screen
homography, and stores the rectified white and black fields for flat-field correction in
`paths.calibration` (`.npz`). The pipeline calibrates automatically when the file is
missing. Calibration captures are checked by field brightness, so a stale frame can't
corrupt them. Delete the file to recalibrate after moving the camera.

## Simulator

The simulated CRT keeps a short history of displayed frames. The simulated camera:

- models persistence: for `persistence_s` after a change, the old frame bleeds into the new one
- applies phosphor gamma (`light = signal ** phosphor_gamma`)
- warps the screen into the camera image with keystone, on a dark surround
- adds lens blur and sensor noise
- injects stale frames (a buffered copy of the **previous** pass) every `stale_every`
  captures or at listed `stale_frames`, and drops frames every `drop_every` captures

It uses a virtual clock, so runs are fast and deterministic for a given seed.

## Raspberry Pi setup (not yet verified on hardware)

Composite output, from the Raspberry Pi documentation:

```ini
# /boot/firmware/config.txt
dtoverlay=vc4-kms-v3d,composite
enable_tvout=1        # Pi 4 / CM4 / Zero series; ignored on Pi 5 and later
```

The `,composite` overlay parameter enables composite output. On a Pi 4 it disables the
other outputs. Composite defaults to NTSC. To force a mode, append to the single line in
`/boot/firmware/cmdline.txt`:

```
video=Composite-1:720x480@60i,tv_mode=NTSC
```

The docs show the interlaced form `720x480@60ie`. Whether a progressive 240p mode is
better for frame-accurate capture is still open. The composite connector reports its
status as unknown, so the desktop may not start on it. A fullscreen KMSDRM app or fbdev
should still work, but that needs testing. Older notes also mention `sdtv_mode=0` (NTSC).

Software:

```bash
sudo apt install python3-picamera2 ffmpeg python3-pygame
# or use a venv with --system-site-packages so picamera2 is visible
```

Set `backend.display: kms` and `backend.camera: picamera2` in the config. The display
backend uses pygame with `SDL_VIDEODRIVER=kmsdrm` by default, or writes to `/dev/fb0`
with `display.driver: fbdev`.

Camera: the backend turns off AE and AWB and locks `ExposureTime`, `AnalogueGain` and
`ColourGains`. On AF modules it sets `AfMode=0` (manual) and `LensPosition`. It reads
`SensorTimestamp` from each request's metadata. Set the exposure to cover whole CRT
refreshes (multiples of about 16.7 ms for NTSC) to avoid brightness beating. That still
needs testing.

Network share: export the inbox and outbox folders with Samba. Any share setup is fine,
as long as finished files land in `paths.inbox`.

## Config reference

See `config.example.yaml`. Every key has a default in `crtpass/config.py`.

| Section | Keys |
|---|---|
| `paths` | `inbox`, `outbox`, `work`, `done`, `failed`, `calibration` |
| `backend` | `display`: simulator or kms; `camera`: simulator or picamera2 |
| `display` | `width`, `height`, `refresh_hz`, `driver`, `sdl_driver`, `fb_device` |
| `camera` | `width`, `height`, `fps`, `exposure_us`, `analogue_gain`, `colour_gains`, `lens_position` |
| `passes` | `sequence` (v0: `[R, G, B]`) |
| `timing` | `strategy`, `hold_refreshes`, `settle_refreshes`, `discard_after_change`, `max_retries`, `use_hardware_trigger` |
| `verify` | `enabled` |
| `calibration` | `enabled`, `reuse`, `crt_gamma`, `apply_gamma`, `average` |
| `output` | `pass_pix_fmt` (gray16le or gray), `copy_audio`, `exr`, `suffix` |
| `simulator` | `blur_sigma`, `phosphor_gamma`, `noise_sigma`, `keystone`, `persistence_s`, `stale_every`, `stale_frames`, `drop_every`, `seed` |
| `watch` | `poll_s`, `stable_checks`, `extensions` |

## Open hardware questions (for Hardware)

1. Which Pi model? Pi 4 or 5 both have composite through `vc4-kms-v3d,composite`. Does the Pi 5's composite behave the same?
2. Which CSI sensor? Resolution, mono vs color (a mono sensor avoids the Bayer filter and gives more light), and global vs rolling shutter. How does a rolling shutter interact with the CRT raster scan (banding or tearing)?
3. Can we get a vsync or trigger signal, e.g. CRT vertical sync or a camera strobe/trigger line to a GPIO, so capture timing doesn't rely on delays alone? Which pins?
4. What input standard does the CRT use (NTSC composite, or separate sync), and is it truly monochrome/single-gun? Interlaced 480i or progressive 240p?
5. Phosphor persistence: how many refreshes until a changed frame is fully settled?
6. Lens and filters: focal length, close focus, and whether a neutral density or polarizing filter helps with glare and exposure.
7. Mounting and light shielding: a rigid camera-to-CRT mount, a light-tight shroud, and keeping reflections off the glass.
8. Which cable and pinout for Pi composite (4-pole 3.5 mm TRRS wiring varies)?

## Next steps

- CMY passes, a luminance pass, and the **CRT alpha/matte pass**: capture a black field
  and the content, then use the difference to separate emitted CRT light from
  reflections, giving a keyable matte of the screen.
- A/B frame-rate and timing strategies: hold counts, settle delays, discarding frames,
  exposure as a multiple of the refresh period, and a hardware trigger.
- EXR: multi-channel or multi-part EXR with all passes in one file per frame, with alpha.
- Geometry: lens distortion correction, and subpixel alignment between passes.
- Measured gamma/response curve from a gray-step calibration pattern instead of a configured `crt_gamma`.
- Test the Pi backends on real hardware.

## Status / unverified

- Tested only with the simulator on the build box (see tests).
- Not tested: composite output on a Pi, the KMS/pygame/fbdev display, Picamera2 controls
  and timestamps, and real CRT timing and phosphor behavior.
