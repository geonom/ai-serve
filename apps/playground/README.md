# Playground

A web page for trying the models of [ai-serve](https://github.com/geonom/ai-serve) in the browser: chat with
language models, compare texts, read documents, make and compare pictures, make videos, have text read aloud,
transcribe recordings and hold a spoken conversation. It asks the gateway what it offers, so a model or plugin added
there shows up here after reloading the page. It is an app of ai-serve (*Apps & Services*), with an English and a
German interface.

## Start it

In ai-serve's dashboard: *Apps & Services → Playground → Start*, then open it from there
(<http://localhost:8037>). Without the dashboard, from this folder:

```bash
./run.sh                                         # Python 3.9+, nothing to install; talks to http://127.0.0.1:8030
AI_SERVE_URL=http://127.0.0.1:8031 ./run.sh      # another gateway
```

A page whose plugin or model is missing says so and offers to install it. Further settings,
how it talks to the gateway, tests: [docs/details.md](docs/details.md).

## What is on it

<table>
<tr>
<td width="50%" valign="top"><img src="static/help/overview.jpg" alt="The overview: one card per page with what the gateway offers right now, e.g. 89 chat models, 12 image models"><br>
<sub><b>Overview</b> -- one card per page, with what the gateway offers right now (counted from its catalogs); greyed out what it can't do</sub></td>
<td width="50%" valign="top"><img src="static/help/gateway.jpg" alt="The chat: model Auto, a system prompt, a question and the streamed answer"><br>
<sub><b>Chat</b> -- any language model of the gateway, or "Auto" (the one already loaded, else ai-serve's default); thinking on or off, pictures and audio for models that take them; the model is loaded with the first message</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="static/help/texts.jpg" alt="Compare texts: eight customer messages compared by meaning -- the three about a late delivery, one of them in German, lie close together -- and passages of delivery terms sorted by how well they answer a question"><br>
<sub><b>Compare texts</b> -- which messages mean the same, whatever the wording or language (an embedding model), and which passage of your documents answers a question (a reranker) -- the building blocks of searching by meaning</sub></td>
<td width="50%" valign="top"><img src="static/help/docs.jpg" alt="Read documents: a photographed invoice transcribed as a table in Markdown"><br>
<sub><b>Read documents</b> -- photos and PDFs (up to 50 pages) transcribed as Markdown, or particular fields pulled out (NuExtract3)</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="static/help/image-gen.jpg" alt="Create images: a description and a fox in the snow made by Z-Image Turbo"><br>
<sub><b>Create images</b> -- from a description, editing by instruction, style transfer, enlarging, cutting out, a batch of several</sub></td>
<td width="50%" valign="top"><img src="static/help/layout.jpg" alt="With positions: boxes drawn on a canvas for a sign and a character, and MOSS-Image's bakery front with the sign Bäckerei Sonnenschein"><br>
<sub><b>With positions</b> -- draw boxes for what goes where, lettering included (MOSS-Image)</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="static/help/compare.jpg" alt="Compare models: the same description drawn by Z-Image Turbo, MOSS Turbo and Iris side by side, with times"><br>
<sub><b>Compare models</b> -- the same description drawn by several image models side by side, with seeds and step counts; <b>My images</b> keeps everything made here</sub></td>
<td width="50%" valign="top"><img src="static/help/speech.jpg" alt="Speech: engine CosyVoice 3, a voice to clone, language English, the text and a player with the result"><br>
<sub><b>Speech</b> -- text read aloud by any engine of the gateway, with a cloned voice where the engine can; transcription; a spoken conversation with a speech model</sub></td>
</tr>
</table>

**Video** has its own page: text or a start picture to a clip, with a prompt writer that turns a few words into a
description the video model works well with.

## Good to know

- **Needs ai-serve for most pages.** Pointed at another OpenAI-compatible server (Ollama, LM Studio), only the chat
  and comparing texts work; the overview says which pages need ai-serve. Tried with a plain llama-server standing in,
  not with Ollama or LM Studio themselves.
- **What it can do depends on the gateway.** Pictures, speech, video and documents need their plugins and models,
  and large ones need a graphics card with room.
- **Only on this machine by default.** It listens on 127.0.0.1; who else may reach it is set in ai-serve's
  dashboard. It passes on only the calls its pages need (using models, downloading missing ones) -- never starting
  or stopping services or changing ai-serve's settings; installing a plugin only for the owner, on this machine or
  their own devices.
- Part of ai-serve's alpha: see its [status](https://github.com/geonom/ai-serve/blob/main/docs/status.md).

License: AGPL-3.0, like ai-serve.
