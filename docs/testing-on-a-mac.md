# Testing ai-serve on a Mac (Apple Silicon)

What still needs a real Mac (see the Status table in the README). Each step says what to run and what to send back.
Use a fresh copy so nothing from an earlier install helps it along:

    git clone https://github.com/geonom/ai-serve ~/ai-serve-test && cd ~/ai-serve-test

Keep the terminal output of each step. If something fails, the plugin's log is in `plugins/<name>/logs/` and the
gateway's in `logs/`.

Done on an M5 Pro with 24 GB (2026-12-01, README Status): install with `--recommended`, Gemma 4 12B and E4B with a
picture, Whisper, Piper, Iris, and Chatterbox through MLX (after a fix: it now gets ai-serve's default voice when no
clip is given, and `"model": "chatterbox"` means the MLX one on a Mac). On 2026-12-03, from a fresh copy with
`scripts/test_on_a_mac.sh`: faces (ai-serve-vision) and cutting out with ComfyUI + BiRefNet -- that script runs both
and writes a report to send back. Sections 2 and 3 below also ran that day (README Status) -- they stay here for
other Macs. Still open: section 1.

A fresh copy still shares Hugging Face's download cache (`~/.cache/huggingface`) with other installs. For real
cold-start times put `HF_HOME=$(mktemp -d)` in front of the setup command. When timing pictures, use a new seed for each call: ComfyUI
answers the same prompt with the same seed from its cache (~2 s, the identical picture).

## 1. A 16 GB Mac

    ./install.sh --recommended --yes
    AI_SERVE_PORT=8031 ./ai-serve start

The setup should suggest Gemma 4 E4B and Piper (not Chatterbox). Chat with a photo in the Playground, then speak a
sentence while the language model is loaded. **Send back:** what was suggested, whether the language model stayed
loaded, and:

    curl -s localhost:8031/api/version | python3 -m json.tool

## 2. Chatterbox again, from a fresh copy

    ./ai-serve setup --offers tts-chatterbox --yes
    curl -s localhost:8031/v1/audio/speech -H 'Content-Type: application/json' \
      -d '{"model": "chatterbox", "input": "Hallo, das ist ein Test.", "voice": "alloy", "language": "de"}' -o t.wav

**Send back:** whether `t.wav` plays, and how long the first and second call took.

## 3. ComfyUI (image-serve) without NVIDIA

    ./ai-serve setup --offers image-comfyui --yes

On a Mac this sets up Z-Image Turbo and FLUX.2 [klein] 4B (Qwen-Image-Edit's fp8 text encoder doesn't run on Metal).
In the Playground (Create images): a Z-Image picture, then an edit of it with FLUX.2 [klein]. Then download `birefnet`
in the dashboard (Compute & models → Downloads) and cut out the picture:

    curl -s localhost:8031/v1/images/edits -F image=@picture.png -F task=remove_background \
      | python3 -c "import json,sys,base64; open('cutout.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"

**Send back:** what worked, the time per image, and the first error message of anything that failed.

## 4. Tidy up

    ./ai-serve stop 2>/dev/null; rm -rf ~/ai-serve-test

The models are inside that folder, so this frees the disk space again.

## Measured so far (M5 Pro, 24 GB)

- Gemma 4 12B: 7.3 / 7.7 / 8.3 GB at 8k / 16k / 32k context, ~22 tokens/s; E4B 4.3–4.9 GB, ~58 tokens/s.
- Whisper: first call ~100 s, then ~1 s. Chatterbox (MLX): ~3 s for 5 s of speech (first load ~30 s); from a fresh
  copy 23 s with loading, then 1 s. Piper: ~1 s per sentence.
- Iris: 1024×1024 in ~24 s (first ~50 s), ~6.4 GB.
- ComfyUI (fresh copy through the setup offer, ~18.5 GB): Z-Image Turbo 1024×1024 in 51 s (76 s with loading), peak
  ~13.4 GB; FLUX.2 [klein] edits ~34 s, from text ~12 s (less reliable with fine structures), peak ~11.4 GB; BiRefNet
  cut-out 9–12 s. MOSS (GGUF) turbo-4 1024×1024 in 26 s (71 s with loading), text with umlauts right, peak ~11.4 GB.
- Sound effects (Stable Audio 3): 4 s of sound in 5 s, peak ~3.3 GB -- only with ComfyUI's `--fp32-vae` (the plugin
  sets it on a Mac; bf16 gave only noise).
- Video, LTX-2.5 Q3 (files by hand, `Lightricks/LTX-2.5` needs a Hugging Face account): 512×512, 4 s with sound in
  ~4 min with `--disable-smart-memory` (the plugin sets it for video on Macs up to 24 GB); 768×768 took 14 min, past
  Metal's 16 GB limit.
- Faces (ai-serve-vision): 6 / 1 / 0 faces in the test photos, as on Linux.
