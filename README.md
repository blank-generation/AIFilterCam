# AIFilterCam

**A live AI video filter for VJs, running entirely on your Mac.**

AIFilterCam takes a webcam or any [Syphon](https://syphon.info) source, repaints
it from a text prompt with SD-Turbo, and publishes the result as a new Syphon source for
your VJ, projection or streaming software.

Inspired by [Dcam](https://github.com/keijiro/Dcam) by
[Keijiro Takahashi](https://github.com/keijiro).

<!-- Add a demo GIF or video link here. -->

- **Local:** inference runs through Core ML. After setup it needs no internet
  connection or API key.
- **Responsive:** inference runs on a background thread, so the UI and Syphon
  output keep running while the next AI frame is generated.
- **Made for live use:** animated transitions fill the gap between AI frames.

Built with C++ and [openFrameworks](https://openframeworks.cc).

## How it works

```
Syphon or webcam in -> 640x384 frame -> SD-Turbo (Core ML) -> temporal blend -> transition -> Syphon out
```

AIFilterCam always processes the newest available frame and skips the ones that
arrive while the model is busy. The model runs at 640x384 on the CPU and GPU
with the LCM scheduler. A tiny image encoder and decoder,
[TAESD](https://github.com/madebyollin/taesd), replaces the original pair to cut
the delay.

## Requirements

- Apple silicon Mac with macOS 13.1 or later
- Xcode with its command line tools
- [openFrameworks 0.12.1](https://github.com/openframeworks/openFrameworks/releases/tag/0.12.1) for macOS
- [ofxSyphon](https://github.com/astellato/ofxSyphon)
- Python 3, used only to download the model
- About 2.5 GB of free disk space

## Setup

1. Install ofxSyphon in your openFrameworks folder. AIFilterCam was developed
   against commit `fb2aac0`.

   ```sh
   cd /path/to/of_v0.12.1_osx_release
   git clone https://github.com/astellato/ofxSyphon.git addons/ofxSyphon
   git -C addons/ofxSyphon checkout fb2aac0
   ```

2. Put this repository at `apps/myApps/AIFilterCam` in the same openFrameworks
   folder. The build relies on that location.

3. From the AIFilterCam folder, download the plugin and model, then build and run:

   ```sh
   ./setup_coreml.sh
   PATH="/usr/bin:/bin:/usr/sbin:/sbin" /usr/bin/make Release
   open bin/AIFilterCam.app
   ```

`setup_coreml.sh` downloads fixed versions of both files and verifies the
plugin's checksum.

For a quick test, press `W` to use your webcam and allow camera access when
macOS asks. For live use, start an app that publishes a Syphon source, then
choose `AIFilterCam Output` as the source in the app that receives the result.

## Controls

- `prompt`: visual description applied to the source.
- `strength`: input transformation strength. The minimum is `0.25` because an
  LCM img2img run must contain at least one effective denoising step.
- `steps`: one to four configured LCM steps. The app raises this internally
  when necessary to keep the selected strength valid.
- `seed`: fixed noise seed. Keeping it fixed reduces frame-to-frame flicker.
- `temporal blend`: blends the previous AI result into the latest result.
- `transition (s)`: duration of the effect that plays when a new AI frame
  arrives. Set to `0` for hard cuts.
- `transition warp`: amount of horizontal displacement used by the wipe and
  band effects.
- `transition mode`: `0` crossfade, `1` staggered band dissolve, `2` wipe.
- `use webcam`: uses the default camera instead of a Syphon source.
- `hide faces`: finds faces and blurs them before the frame reaches the model, so
  it has no facial features to follow. Bypass output is not blurred, and faces
  that are turned away, small or covered can be missed. Do not rely on it for
  privacy.
- `AI enabled`: toggles between Core ML inference and direct passthrough.

The transition runs on the CPU over the `640x384` keyframes and is applied to
both the on-screen preview and the published `AIFilterCam Output`, so the
latency between AI keyframes is filled with motion instead of a hard cut.

Arrow keys select a Syphon source, W toggles the webcam, Space toggles bypass, and Tab hides the
controls.

## Latency

SD-Turbo does not generate at video frame rate. Like Dcam, AIFilterCam displays
the latest completed AI frame while processing the newest available input. The
built-in transition effects interpolate between successive keyframes to mask
inference latency during live use.

## Inspiration and credits

AIFilterCam is inspired by [Dcam](https://github.com/keijiro/Dcam), Keijiro
Takahashi's real-time AI camera project. It uses the same SD-Turbo model and
inference settings, along with his Core ML
[model conversion](https://huggingface.co/keijiro-tk/coreml-sd-turbo-640x384)
and [plugin](https://github.com/keijiro/UnityMLStableDiffusion). AIFilterCam is
a separate openFrameworks app built around Syphon and is not affiliated with
Dcam.

## Licence

The code is available under the [MIT licence](LICENSE). The model, plugin and
libraries are downloaded separately and have their own terms, listed in
[THIRD_PARTY.md](THIRD_PARTY.md). SD-Turbo in particular uses the Stability AI
Community License, which limits commercial use for larger organisations.
