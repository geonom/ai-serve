# What has been tried where

What has actually been run, as of this release (one NVIDIA Linux machine, one Apple Silicon MacBook). "Not tried"
means nobody has run it there yet -- not that it can't work:

| Part | Linux + NVIDIA | Mac (Apple Silicon) | Other | Details |
|---|---|---|---|---|
| `./install.sh` on a clean copy, Gemma 4, chat with images | ✅ | ✅ | not tried | [Mac](testing-on-a-mac.md#measured-so-far-m5-pro-24-gb) |
| Chatterbox, other TTS engines | ✅ | ✅ Chatterbox (MLX) | not tried | [ai-serve-tts](https://github.com/geonom/ai-serve-tts#status) |
| Whisper and other STT engines | ✅ | ✅ Whisper | not tried | [ai-serve-stt](https://github.com/geonom/ai-serve-stt#status) |
| Piper | ✅ | ✅ | not tried | [ai-serve-piper](https://github.com/geonom/ai-serve-piper#status) |
| Iris | ✅ | ✅ | not tried | [ai-serve-sd](https://github.com/geonom/ai-serve-sd#status) |
| ComfyUI: pictures, sound effects, video | ✅ | ✅ except Qwen-Image-Edit | not tried | [ai-serve-image](https://github.com/geonom/ai-serve-image#status) |
| Faces in photos | ✅ | ✅ | not tried | [ai-serve-vision](https://github.com/geonom/ai-serve-vision#status) |
| Downloads from the Playground / dashboard | ✅ ComfyUI, Piper (STT and Iris items unit-tested only) | ✅ ComfyUI, Piper | not tried | |
| Plugins: `plugin add`, install by a click, `plugin adopt` | ✅ (install by a click unit-tested only) | ✅ | not tried | |
| More machines (Tailscale) | ✅ | ✅ as a device | not tried | [devices.md](devices.md) |
| Mac app from the disk image (setup page, dashboard, menu bar icon) | – | ✅ (one Mac; moving itself to Applications not tried) | – | [install.md](install.md#on-a-mac-without-a-terminal) |
| Strata | ✅ | not tried | not tried | [ai-serve-strata](https://github.com/geonom/ai-serve-strata) |
| Benchmark | ✅ run by hand (install by a click unit-tested only) | not tried | not tried | [ai-serve-benchmark](https://github.com/geonom/ai-serve-benchmark/blob/main/docs/RESULTS.md) |
| Ollama, LM Studio as extra model servers | tried with a plain llama-server standing in | – | not tried | [install.md](install.md#other-model-servers) |

"Other" means AMD, Vulkan-only, CPU-only, a Raspberry Pi, Android or networks other than Tailscale.

Everything else listed in the docs (other TTS engines, diarization, OCR, the GPU manager …) runs daily on the
developer's NVIDIA machine, but not necessarily from a fresh install. Reports of what works elsewhere are welcome.
