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
python -m crtpass ui --sim                      # 800×480 touch UI on a desktop window
python -m crtpass ui --sim --headless --screenshot docs/ui   # write tab PNGs and exit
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
| `crtpass/strategy.py` | pluggable timing (`frame_stepped` default, `hold_settle`, `live_gs_60fps` future), trigger hook (`NoTrigger`, `GpioTrigger` stub) |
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
| `crtpass/cli.py` | `run`, `watch`, `calibrate`, `demo`, `ui` |
| `crtpass/patterns.py` | alignment, ChArUco, ramp and step-wedge patterns |
| `crtpass/scopes.py` | luma histogram, waveform, clipping and Laplacian focus meter |
| `crtpass/tone.py` | step-wedge tone curve and 256-entry LUT |
| `crtpass/monitor.py` | batch-run counters, progress, elapsed time and ETA |
| `crtpass/ui/` | 800×480 six-tab touchscreen (camera, align, calib, tone, run, clips) |

## How a pass is captured

1. The screen is drawn with four white corner squares (fiducials), a marker strip along
   the top, and the pass image letterboxed in the middle.
2. The marker is 30 black/white cells: a black and a white reference, sync bits `10`,
   a 3-bit pass id, a 20-bit frame index and a 3-bit checksum.
3. Default strategy `frame_stepped` (HQ Camera, rolling shutter): hold the pass static and
   expose for a whole number of NTSC field periods (1/59.94 s each), default 4 fields =
   66.7 ms (~1/15 s). Whole-field exposures mean every scanline integrates the same
   number of CRT refreshes, so rolling shutter leaves no banding. The pass is shown, the
   pipeline waits `settle_fields` fields, throws away `discard_after_change` captures
   (default 1: the first capture after the change), then keeps a long exposure that
   started after settling.
   The older `hold_settle` strategy is still available: show the pass, wait `settle_refreshes` CRT refreshes, throw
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

The touchscreen **CALIB** and **TONE** tabs extend the same `.npz`: ChArUco corners
refine the homography and a mild radial `k1`, white/black fields still supply the
flat-field, and a step-wedge writes a 256-entry tone LUT. Older calibration files
without those extra keys still load.

## 7" touchscreen UI (labwc dual display)

The Pi 3B+ can drive both outputs at once under **labwc** (Wayland):

| Output | Role | Mode | Position |
|---|---|---|---|
| `Composite-1` | Curtis RTO68M B&W CRT | `720×480i @ 59.94 Hz` (or `720×240` 240p) | `0,0` |
| `DSI-1` | official 7" capacitive panel (`ft5x06`) | `800×480 @ 60.03 Hz` | `720,0` |

```bash
# on the Pi, inside the labwc session
python -m crtpass ui -c config.pi.example.yaml --display labwc --input inbox/clip.mov
```

`--display labwc` opens two borderless SDL2 windows titled `CRT-Pass Composite-1`
and `CRT-Pass DSI-1`. Wayland ignores `SDL_VIDEO_WINDOW_POS`, and
`pygame.display.set_mode` can own only one window, so labwc window rules move
each titled surface onto the named output and fullscreen it. Install the rules
once:

```bash
python -m crtpass ui --labwc-setup
# or: scripts/setup-pi-desktop.sh
```

`--labwc-setup` / `--install-desktop` backs up non-empty existing files, makes
**DSI-1** the primary display at `0,0`, leaves **Composite-1** at `800,0`,
writes both trixie `~/.config/wf-panel-pi/wf-panel-pi.ini` and the legacy
`~/.config/wf-panel-pi.ini`, writes pcmanfm desktop items under both
`~/.config/pcmanfm/default/` (trixie) and `~/.config/pcmanfm/LXDE-pi/`,
paints Composite-1 black with an empty desktop folder, points DSI-1 at
`~/Desktop`, hides
squeekboard, and adds a one-tap `CRT-Pass Capture` icon. kanshi keeps each
output's preferred mode; labwc autostart also runs `wlr-randr` at login.
Reload or reboot, then launch from the touchscreen. **EXIT** returns to the desktop.

The Curtis CRT is **4:3**. `720×480` and `720×240` composite frames use
non-square pixels (PAR 8:9 and 4:9). Alignment patterns are drawn in square
pixels and scaled to the framebuffer so grids, Siemens stars and ChArUco
squares look square on the tube. The DSI preview panes letterbox those CRT
images into a 4:3 viewport instead of stretching them into wide boxes.

Live preview runs on a background latest-frame thread. ALIGN/CALIB target
about 24 fps; Composite-1 is redrawn only when the pattern or overscan
changes. Picamera2 live view uses a 640×480 YUV420 `lores` Y plane;
full `1640×1232` is kept for calibration and capture shots.

**AUTO COMP** defaults to **OFF**. While OFF the DSI preview is the raw
camera plus CRT pattern, and saved calibration is not applied. Toggle
`AUTO COMP: ON` on ALIGN or CALIB after manual alignment to apply the
solved homography / flat-field / tone model. When ON, that model is scaled
from its recorded capture size (typically 1640×1232) to the live frame
(640×480 lores preview or any later CAMERA resolution). Flat-field gain is
capped at 4× and out-of-bounds warp pixels stay black, so the compensated
CRT image fills the 4:3 pane without border static.

The ALIGN tab camera overlay blends the live Pi Camera v2 / simulator
frame with the CRT pattern. If Picamera2 is unavailable, set
`backend.camera: v4l2` to preview through OpenCV/V4L2.

Curtis overscan: ALIGN has L/R/T/B steppers, fine rotation, **RST** and **SAVE**.
Margins shrink the active picture into a 4:3 safe rectangle on Composite-1 with
black outside it; rotation turns that safe-area image and leaves a black surround.
SAVE writes `work/overscan.json` and reloads on the next launch; `ui.overscan`
in the YAML is the fallback.

Six tabs: **CAMERA | ALIGN | CALIB | TONE | RUN | CLIPS**

1. **CAMERA** — shutter, ISO/gain, resolution, fps, contrast, sharpness, EV, AWB, AE auto/manual, and mono method (`LUMA` / `GREEN` / `RED` / `BLUE` / `AVG`). SAVE writes `work/camera.json`.
2. **ALIGN** — grid / Siemens star / focus bars / corners / ChArUco, camera overlay, overscan L/R/T/B, fine rotation (`0.05°` / `0.5°`), RST and SAVE.
3. **CALIB** — `AUTO | CURVE | CORNERS` sub-modes. Auto is the ChArUco pass; curve is k1/k2/H-BOW/V-BOW; corners pin TL/TR/BL/BR. Manual values save to `work/manual_calib.json` and apply when AUTO COMP is ON.
4. **TONE** — step-wedge LUT plus `-`/`+` steppers for black, white, gamma, contrast, lift, gain and exposure, with RESET and SAVE (`work/tone.json`).
5. **RUN** — source vs capture, counters, ETA, Pause and Stop. With no `--input`, a procedural SMPTE-style colour-bar demo is used.
6. **CLIPS** — outbox browser (newest first) with Play/Pause, Prev/Next and Loop in a 4:3 pane.

Simulator / CI (no Pi, no CRT):

```bash
python -m crtpass ui --sim                         # windowed 800×480 UI
python -m crtpass ui --sim --display window
SDL_VIDEODRIVER=dummy python -m crtpass ui --sim --headless --frames 2
python -m crtpass ui --sim --headless --screenshot docs/ui
```

## Simulator

The simulated CRT keeps a short history of displayed frames. The simulated camera:

- models persistence: for `persistence_s` after a change, the old frame bleeds into the new one
- applies phosphor gamma (`light = signal ** phosphor_gamma`)
- warps the screen into the camera image with keystone, on a dark surround
- adds lens blur and sensor noise
- injects stale frames (a buffered copy of the **previous** pass) every `stale_every`
  captures or at listed `stale_frames`, and drops frames every `drop_every` captures

It uses a virtual clock, so runs are fast and deterministic for a given seed.

## Raspberry Pi setup (Pi 3B+)

Verified capture bench: **Raspberry Pi 3B+ Rev 1.3**, Debian 13 (trixie, aarch64),
**labwc**, **Curtis RTO68M** B&W NTSC composite CRT on `Composite-1`, official 7"
DSI touchscreen on `DSI-1`, **Pi Camera Module v2** (IMX219, 8 MP) at **1640×1232**.
See `config.pi.example.yaml`. The HQ Camera (IMX477) keys in `config.example.yaml`
still work; only the sensor size changes.

Earlier notes below still apply to composite bring-up.

Composite output on the Pi 3B+ (Raspberry Pi documentation):

- The Pi 3B+ has composite on its 3.5 mm AV jack.
- `enable_tvout` defaults to **1** on "all other models", which includes the Pi 3, so it
  does not need to be set. It only defaults to 0 on the Pi 4, CM4 and keyboard models.
- Composite is only used when HDMI output is disabled, which happens when no HDMI
  display is detected. Leave HDMI unplugged.

```ini
# /boot/config.txt on older Pi OS releases, /boot/firmware/config.txt on Bookworm and later
dtoverlay=vc4-kms-v3d,composite
```

The `,composite` parameter is listed on the generic `vc4-kms-v3d` overlay, which is the
one the Pi 3 uses. Composite defaults to NTSC. To force NTSC and keep the connector on,
append this to the single line in `cmdline.txt`:

```
video=Composite-1:720x480@60ie,tv_mode=NTSC
```

The composite connector reports its status as unknown, and the desktop needs a connector
that reports as connected. Running from the console with a fullscreen KMSDRM app or
fbdev should avoid that, but it has not been tested. Whether interlaced 480i or
progressive 240p is better for capture is still open.

Software:

```bash
sudo apt install python3-picamera2 python3-pygame ffmpeg
python3 -m venv --system-site-packages .venv   # so the apt picamera2 is visible
.venv/bin/pip install numpy opencv-python-headless pyyaml pygame
```

Set `backend.display: kms` and `backend.camera: picamera2`. The display backend uses
pygame with `SDL_VIDEODRIVER=kmsdrm` by default, or `/dev/fb0` with `display.driver: fbdev`.

Camera (HQ Camera): AE and AWB off, `ExposureTime`, `AnalogueGain` and `ColourGains`
locked, noise reduction off. Focus and iris are set and taped on the lens. In
`frame_stepped` mode the exposure is `exposure_fields / 59.94` s.

Pi 3B+ limits (1 GB RAM, slow CPU):

- Frames are streamed one at a time from ffmpeg, processed, and spooled to raw files on
  disk (in `paths.work`) before the final mux. Nothing holds the whole clip in memory.
- `camera.buffer_count` defaults to 2, and each request is released right after use.
- `camera.width`/`camera.height` set the output size, and `camera.sensor_mode` can
  select a binned IMX477 mode (e.g. 2028x1520) to cut memory and readout time.
- `camera.save_raw_dng: true` optionally saves DNG files to `camera.raw_dir`. DNGs are
  large, so watch SD card space.

Network share: export the inbox and outbox folders with Samba, so finished files land in
`paths.inbox`.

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
| `ui` | `width`, `height`, `preview_fps`, `preview_width`, `preview_height`, `crt_output`, `touch_output`, `crt_position`, `touch_position`, `crt_size`, `touch_size` |

## Open hardware questions (for Hardware)

1. Composite on the Pi 3B+ with KMS: does `dtoverlay=vc4-kms-v3d,composite` give a stable
   NTSC picture on the Curtis RTO68M from the console, and is 480i or 240p better?
2. HQ Camera: which sensor mode and output size fit the Pi 3B+ memory, and how long does
   a 4-field (66.7 ms) or 6-field (100 ms) exposure plus readout take per capture?
3. Rolling shutter with long exposures: does 4 fields fully remove banding on this CRT?
4. Phosphor persistence: how many fields after a pass change until the old pass is gone?
5. Is a vsync/trigger signal needed at all in frame-stepped mode, or are settle delays
   plus marker checks enough? (The GS camera's XTR trigger is only for the future live path.)
6. Lens: 6 mm CS vs 16 mm C, and any filtering for glare.
7. Mounting and a matte-black light shroud between the CRT and the lens.
8. Ground loop hum bars: is an isolator or a shared 12 V supply needed?

## Next steps

- CMY passes, a luminance pass, and the **CRT alpha/matte pass**: capture a black field
  and the content, then use the difference to separate emitted CRT light from
  reflections, giving a keyable matte of the screen.
- The future `live_gs_60fps` strategy (global shutter, live or hardware-synced 60 fps).
- A/B frame-rate and timing strategies: hold counts, settle delays, discarding frames,
  exposure as a multiple of the refresh period, and a hardware trigger.
- EXR: multi-channel or multi-part EXR with all passes in one file per frame, with alpha.
- Geometry: lens distortion correction, and subpixel alignment between passes.
- Measured gamma/response curve from a gray-step calibration pattern instead of a configured `crt_gamma`.
- Test the Pi backends on real hardware.

## Status / unverified

- Tested only with the simulator on the build box (see tests).
- Not tested: composite output on a Pi 3B+, the KMS/pygame/fbdev display, Picamera2 controls
  and timestamps, and real CRT timing and phosphor behavior.
