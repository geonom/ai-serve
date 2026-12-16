# ai-serve

[![tests](https://github.com/geonom/ai-serve/actions/workflows/tests.yml/badge.svg)](https://github.com/geonom/ai-serve/actions/workflows/tests.yml)

ai-serve runs ready-made open models on your own computer and offers them at one OpenAI-compatible address
(`/v1/...`), with a dashboard: language models through [llama.cpp](https://github.com/ggml-org/llama.cpp), and
through plugins speech output, transcription, pictures, video, music and sound effects. Requests are computed on your
machines, not sent to an online service (unless you add one yourself as a further model server).

A request names the model it wants; ai-serve loads it on a graphics card with room, starts the program it needs, and
unloads it again after a while unused or when the memory is needed for something else.

<table>
<tr>
<td width="50%"><img src="docs/images/ui/dashboard-overview.webp" alt="The dashboard's overview: memory free on all graphics cards, the two models loaded and which card each one uses"><br><sub><b>Dashboard</b> -- what runs where: the models loaded right now and how much of each graphics card they use</sub></td>
<td width="50%"><img src="docs/images/ui/dashboard-compute.webp" alt="Compute and models: this machine with an RTX 3090 and an RTX 4060 Ti, a model working on each, and the list of models with what they can do"><br><sub><b>Compute &amp; models</b> -- every card and every model; a request loads its model on the card with room</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/ui/playground-chat.webp" alt="The Playground's chat: a request for a short note to customers and Gemma 4 12B's answer"><br><sub><b>Playground</b> (an app on the gateway) -- chat with any local model; it is loaded when the first message needs it</sub></td>
<td width="50%"><img src="docs/images/ui/playground-compare.webp" alt="Comparing image models: the same description drawn by Z-Image, MOSS and Iris side by side"><br><sub><b>Playground</b> -- the same description drawn by several image models side by side (Z-Image, MOSS, Iris)</sub></td>
</tr>
</table>

## What you can do with it

- **Chat and write** with local language models through [llama.cpp](https://github.com/ggml-org/llama.cpp) --
  Gemma, Qwen, gpt-oss and other GGUF models that llama.cpp supports, with pictures for models that can read them.
- **Speech:** text-to-speech with voice cloning, or fixed voices on the CPU; transcription that can tell speakers apart.
- **Pictures, video, music and sounds** through ComfyUI and stable-diffusion.cpp: pictures from a description,
  editing by instruction, short clips with voices and sound, songs. Video was run on graphics cards with 16 and 24 GB;
  on a Mac with 24 GB, four seconds took about four minutes.
- **From your own programs:** programs written for the OpenAI API (chat, embeddings, speech, transcription,
  images) can use ai-serve by pointing them at `http://localhost:8030/v1`:

  ```python
  from openai import OpenAI
  client = OpenAI(base_url="http://localhost:8030/v1", api_key="not-needed")
  answer = client.chat.completions.create(
      model="default", messages=[{"role": "user", "content": "Name three cheesecake flavours."}])
  print(answer.choices[0].message.content)
  ```

- **Other machines of yours:** a MacBook or a second PC takes a request when this machine can't -- no graphics card
  here has enough free memory, or the model isn't here (tried with a Linux PC and a MacBook).
- **Comparing models** with the [benchmark](https://github.com/geonom/ai-serve-benchmark): everyday tasks of an
  invented company, scored exactly, with how often and how badly each model fails.

```mermaid
flowchart LR
    A["your apps,<br/>the Playground,<br/>scripts"] -->|"OpenAI API<br/>/v1/..."| G["ai-serve"]
    G --> L["llama.cpp<br/>language models"]
    G --> P["plugins<br/>speech, pictures,<br/>video, music"]
    G -.->|"not enough RAM / VRAM<br/>or model missing"| D["your other<br/>machines"]
```

## Which language model for your machine

A few that did well in the [benchmark](https://github.com/geonom/ai-serve-benchmark/blob/main/docs/RESULTS.md)
(11 everyday office tasks in English, text only -- sorting mail, reading an order out of a mail, computing from
tables, planning deliveries, working with tools, resisting instructions hidden in what the model reads, blacking out
personal data; 165 runs per model). The seconds per task are an estimate for one RTX 3090: the tokens a model wrote
per task over its writing speed measured there. Leave 1 to 3 GB beside the model for its context.

| Graphics memory | Model² | On the card | Solved | Seconds per task |
|---|---|---:|---:|---:|
| 8 GB | Gemma 4 E4B | 4.2 GB | 61 % | 6 |
| 16 GB | gpt-oss 20B | 12.1 GB | 68 % | 8 |
| 24 GB | Gemma 4 26B-A4B | 16.9 GB | 76 % | 16 |
| 24 GB | Qwen3.8 27B | 17.9 GB | 94 % | 19 |
| 24 GB | Qwen4-35B-A3B¹ | 19.4 GB, + 11.5 GB in RAM | 90 % | 6 |
| 24 GB | Inkling 2 Mini | 17.6 GB | 96 % | 39 |

165 runs tell apart about 10 points, so E4B and gpt-oss are not shown to differ; in the longer full runs (645 runs
each) Inkling solved clearly more than Qwen4 (with either file) and Gemma 4 26B.
Gemma 4 12B solved as many as E4B (61 %) at about three times the wait. On a Mac the graphics memory is the share of
the RAM macOS lets the graphics part use; these models have not been tried on one.

With 8 or 12 GB, Inkling 2 Mini also runs through [PolyStrata](https://github.com/simplexai-labs/PolyStrata), a
separate program that keeps the busy parts of the model on the card: 53 to 59 tokens per second on an RTX 3060 Ti or
3060, against 4 to 6 through llama.cpp on the same machines, and it solved as much on text -- but tool calls and fixed JSON
answers were not reliable through it yet ([the measurements](https://github.com/geonom/ai-serve-benchmark/blob/main/docs/ENGINES.md#inkling-2-mini-and-qwen38-flash-next-on-8-and-12-gb)).

¹ In UD-Q3_K_XL, because it fits a 24 GB card. The more common UD-Q4_K_XL needs 24.7 GB on the card -- on a 24 GB
card only with a short context and without its picture part. Both solved as many in the full run (562 and 567 of 645,
p = 0.63); the quick test over three seeds had Q3 ahead (92 % to 85 %), mostly from four of its 33 cases, run 15 times
each; in the full run, 5 runs on each of 129 cases, the two did about as well on those four too. Both keep an 11.5 GB table of the model in the computer's RAM, not on
the card.

² The exact files: [at the end](#model-files).

## Try it

**On a Mac with Apple Silicon:** download `ai-serve-arm64.dmg` from the
[release page](https://github.com/geonom/ai-serve/releases), drag ai-serve onto Applications and open it. The app
isn't signed by Apple, so macOS blocks it the first time; allowing it takes a detour through System Settings --
[how](docs/install.md#on-a-mac-without-a-terminal).

**On Linux (or a Mac, with a terminal):** you need `git` and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/geonom/ai-serve.git && cd ai-serve
./install.sh            # looks at your machine and suggests what fits; everything is optional
./ai-serve start        # then open http://localhost:8030
```

The installer suggests a set that fits your graphics card, memory and disk -- e.g. Gemma 4 for chat (it also reads
pictures), Chatterbox or Piper for speech, Whisper for transcription, Iris or ComfyUI for making pictures. More models and plugins can
be added later from the dashboard. Everything in detail: [docs/install.md](docs/install.md).

## Examples

Made with ai-serve's plugins for Kernweiß, a made-up vegan cheesecake bakery, on a Linux machine with an RTX 3090.
Prompts, seeds and further examples are in each plugin's README.

<table>
<tr>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/651fc35c-8e89-43d4-a753-316531feed2b

<sub><b>A voice, Chatterbox</b> (<a href="https://github.com/geonom/ai-serve-tts">ai-serve-tts</a>) -- a synthetic German voice, designed, never recorded: <i>"Guten Morgen, hier ist Kernweiß! Heute frisch aus dem Ofen: Zitrone-Mohn und Blaubeere."</i></sub>
</td>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/e8326cde-d4c7-4127-aa84-48006352c772

<sub><b>The same sentence with Piper</b> (<a href="https://github.com/geonom/ai-serve-piper">ai-serve-piper</a>), the voice Thorsten (CC0) -- in 2.1 s on the CPU, no graphics card needed</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/d8ba0454-d193-4ed5-9db7-c4181fb1372e

<sub><b>A video with sound, LTX-2.5</b> (<a href="https://github.com/geonom/ai-serve-image">ai-serve-image</a>) -- 8 s at 1280×704 from one paragraph (a baker lifts a cheesecake out of the oven and says "Frisch aus dem Ofen: Zitrone-Mohn!"), made in 112 s with Lightricks' int8 model and text encoder, which need a Hugging Face token; the token-free download is slower. The whole lemon beside the cake is the model's own idea.</sub>
</td>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/9daff1e4-a585-49ad-9eb8-20f8b91ffad0

<sub><b>A song, ACE-Step 1.5 Turbo</b> (<a href="https://github.com/geonom/ai-serve-image">ai-serve-image</a>) -- "Cheesecake for Christmas", 2:30 made in 47 s; an excerpt</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/b1a71566-3754-4dc8-8884-ef2301c47c5f

<sub><b>A sound effect, Stable Audio 3</b> (<a href="https://github.com/geonom/ai-serve-image">ai-serve-image</a>) -- <i>a heavy industrial bakery oven door opens with a clunk, a tray slides out, the door shuts</i>; 4 s, made in 19 s</sub>
</td>
<td width="50%" valign="top"><img src="https://raw.githubusercontent.com/geonom/ai-serve-image/main/docs/examples/zimage.webp" alt="A blueberry cheesecake with one slice cut out on a marble counter, made with Z-Image Turbo"><br>
<sub><b>A product photo, Z-Image Turbo</b> (<a href="https://github.com/geonom/ai-serve-image">ai-serve-image</a>) -- a blueberry cheesecake with one slice cut out; 44.9 s including loading the model</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="https://raw.githubusercontent.com/geonom/ai-serve-image/main/docs/examples/moss.webp" alt="A delivery van lettered KERNWEISS – Vegane Käsekuchen, made with MOSS-Image"><br>
<sub><b>Lettering, MOSS-Image</b> (<a href="https://github.com/geonom/ai-serve-image">ai-serve-image</a>) -- the van lettered as asked, umlaut included, in 16.8 s. The signs in the background it made up; with another background the same request once came out as "Käsescan".</sub>
</td>
<td width="50%" valign="top"><img src="https://raw.githubusercontent.com/geonom/ai-serve-sd/main/docs/examples/iris.webp" alt="A lemon and poppy seed cheesecake as a watercolour, made with Iris"><br>
<sub><b>A watercolour, Iris-3B Turbo</b> (<a href="https://github.com/geonom/ai-serve-sd">ai-serve-sd</a>) -- a lemon and poppy seed cheesecake on a cake stand, in 13.2 s</sub>
</td>
</tr>
</table>

## Plugins

Everything except the language models comes as a **plugin**, a separate program with a repository of its own.
ai-serve starts it when a request needs it. You install it in the dashboard (*Apps & Services → Plugins*) or with
`./ai-serve plugin add`, and see what its setup will do before anything runs.

| Plugin | What it does |
|---|---|
| [ai-serve-tts](https://github.com/geonom/ai-serve-tts) | Speech with voice cloning (CosyVoice 3, Chatterbox, OmniVoice, Qwen3-TTS, VoxCPM2) |
| [ai-serve-piper](https://github.com/geonom/ai-serve-piper) | Fast speech on the CPU (Piper) -- also a template for writing your own plugin |
| [ai-serve-stt](https://github.com/geonom/ai-serve-stt) | Transcription with speakers (WhisperX, Nemotron, MOSS-Transcribe) |
| [ai-serve-image](https://github.com/geonom/ai-serve-image) | Pictures, editing, video, music and sound effects through ComfyUI |
| [ai-serve-sd](https://github.com/geonom/ai-serve-sd) | Pictures with Iris-3B (stable-diffusion.cpp), a small model and a small setup |
| [ai-serve-vision](https://github.com/geonom/ai-serve-vision) | Faces and objects in photos |
| [ai-serve-strata](https://github.com/geonom/ai-serve-strata) | Large mixture-of-experts models whose experts partly stay in RAM -- for a PC with a graphics card and lots of RAM ([docs/strata.md](docs/strata.md)) |
| [ai-serve-benchmark](https://github.com/geonom/ai-serve-benchmark) | Which of your models can do what (early alpha) |

OpenAI-compatible servers such as Ollama or LM Studio can be added as further model servers (tried with a plain
llama-server standing in, not with Ollama or LM Studio themselves). Any other plugin by its git URL, and writing your own:
[docs/install.md](docs/install.md#plugins).

## Good to know

- **Beta.** Developed and used daily on Linux with NVIDIA graphics cards; run on one Apple Silicon Mac. AMD,
  Vulkan-only and CPU-only machines are meant to work but haven't been tried; Windows is not supported. What exactly
  has been tried where: [docs/status.md](docs/status.md).
- **A vibe coding project.** Built largely with AI-assisted coding, for my own machines first. It has a sizeable test
  suite and the security-relevant parts were written test-first, but it has not been audited. **It comes without any
  warranty or responsibility for functionality or security** -- use it at your own risk (sections 15 and 16 of the
  [license](LICENSE)).
- **Only you, by default.** Only this machine (your user account) can use ai-serve; other devices need a key or your
  private network, and nothing reaches the internet unless you set it up: [docs/security.md](docs/security.md).
- **Models and plugins are other people's work.** Take models from known sources and look at a plugin before
  installing it -- why, and what to look for: [docs/security.md](docs/security.md#where-models-come-from).
- **A model runs on one machine.** Your other machines take whole requests; a model is not split across them.

## Documentation

| | |
|---|---|
| [Installing, updating, plugins](docs/install.md) | the Mac app, the terminal install, what the installer offers, adding models and plugins |
| [Models](docs/models.md) | what it takes to add each kind of model |
| [More machines](docs/devices.md) | running models on your other computers over a private network |
| [llama.cpp versions](docs/UPDATE_LLAMA_CPP.md) | updating llama.cpp, several versions side by side, which model runs with which |
| [API](docs/API.md) | the dashboard's API and the OpenAI-compatible gateway, with examples; what stays stable: [docs/contracts](docs/contracts) |
| [Writing a plugin](docs/plugins.md) | how a plugin is found, started and asked; its [manifest](docs/service-manifest.md) |
| [Strata](docs/strata.md) | large mixture-of-experts models with experts in RAM |
| [Security](docs/security.md) | who can reach ai-serve, and where models come from |
| [Status](docs/status.md) | what has been tried on which machines |
| [Testing on a Mac](docs/testing-on-a-mac.md) | steps for trying ai-serve on a Mac, and what was measured there |

## Licenses

ai-serve itself: **AGPL-3.0** ([LICENSE](LICENSE)). The models have their own licenses, which the installer shows for
each offer (e.g. Gemma Terms of Use, Chatterbox MIT, Iris Apache-2.0). Some optional engines (e.g. OmniVoice) are not
licensed for commercial use.

## Model files

The files behind the table [Which language model for your machine](#which-language-model-for-your-machine):
`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, `gpt-oss-20b-Q8_0.gguf`, `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`,
`Qwen3.8-27B-UD-Q4_K_XL.gguf`, `Qwen4-35B-A3B-UD-Q3_K_XL` (two parts), `Inkling-2-Mini-UD-Q4_K_XL.gguf`.
