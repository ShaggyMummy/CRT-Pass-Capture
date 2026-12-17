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
| `crtpass/cli.py` | `run`, `watch`, `calibrate`, `demo` |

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

## Simulator

The simulated CRT keeps a short history of displayed frames. The simulated camera:

- models persistence: for `persistence_s` after a change, the old frame bleeds into the new one
- applies phosphor gamma (`light = signal ** phosphor_gamma`)
- warps the screen into the camera image with keystone, on a dark surround
- adds lens blur and sensor noise
- injects stale frames (a buffered copy of the **previous** pass) every `stale_every`
  captures or at listed `stale_frames`, and drops frames every `drop_every` captures

It uses a virtual clock, so runs are fast and deterministic for a given seed.

## Raspberry Pi setup (Pi 3B+, not yet verified on hardware)

Target hardware (from Hardware): **Raspberry Pi 3B+**, **Curtis RTO68M** 5 inch B&W NTSC
composite CRT, **Raspberry Pi HQ Camera** (SC0261, IMX477, 12.3 MP, rolling shutter,
12-bit RAW, long exposures), manual CS/C lens, Adafruit #2881 TRRS-to-RCA cable.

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
sudo apt install python3-picamera2 ffmpeg
python3 -m venv --system-site-packages .venv   # so the apt picamera2 is visible
.venv/bin/pip install numpy opencv-python-headless pyyaml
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
