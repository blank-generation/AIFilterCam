# Third-party components

The [MIT licence](LICENSE) covers the source code in this repository. The
components below keep their own terms. Only TAESD is included, in
`models/taesd`; you download the rest separately.

| Component | Used for | Terms |
|---|---|---|
| [openFrameworks](https://github.com/openframeworks/openFrameworks) | Application framework, including ofxGui | MIT |
| [ofxSyphon](https://github.com/astellato/ofxSyphon) by Anthony Stellato, Tom Butterworth (bangnoise) and Anton Marini (vade) | Syphon input and output | See its `License.txt` |
| [Syphon](https://github.com/Syphon/Syphon-Framework) | Frame sharing between apps (shipped with ofxSyphon) | See its repository |
| [UnityMLStableDiffusion](https://github.com/keijiro/UnityMLStableDiffusion) by Keijiro Takahashi | Prebuilt `libStableDiffusionPlugin.dylib` | See its licence file, which includes the Stable Diffusion and Apple notices |
| [ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion) by Apple | Core ML pipeline inside the plugin | See its licence file |
| [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) by Stability AI | Image model | [Stability AI Community License](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) |
| [TAESD](https://github.com/madebyollin/taesd) by Ollin Boer Bohan | Fast image encoder and decoder, converted to Core ML | MIT, see `models/taesd/LICENSE` |
| [coreml-sd-turbo-640x384](https://huggingface.co/keijiro-tk/coreml-sd-turbo-640x384) by Keijiro Takahashi | Core ML conversion of SD-Turbo | Derived from SD-Turbo |

A built `AIFilterCam.app` contains the plugin and the Syphon framework. If you
distribute the app, include their licence notices as well.

AIFilterCam is inspired by Keijiro Takahashi's
[Dcam](https://github.com/keijiro/Dcam) and follows its model and inference
settings.
