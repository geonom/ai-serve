# Security

## Who can use ai-serve

By default only this machine can use the dashboard and the API. Other devices on your local network need a key
(`LLAMA_SERVE_API_KEY`, at least 32 characters, in `ai-serve.local.env`); a private overlay network (Tailscale,
WireGuard …) can be configured ([devices.md](devices.md)). "This machine" means your user account (and root):
another account on the same computer needs the key too (checked on Linux and macOS). Nothing is exposed to the
internet unless you set that up explicitly. ai-serve starts and stops programs on your machine – only add plugins and
apps you trust ([plugins](install.md#plugins)).

ai-serve was built largely through AI-assisted coding. It has a sizeable test suite and the security-relevant parts
were written test-first, but it has not been audited. It comes without any warranty or responsibility for
functionality or security (sections 15 and 16 of the [license](../LICENSE)).

## Where models come from

Anyone can upload a model to Hugging Face, and harmful ones have been found there:

- **Model files that run code when loaded.** PyTorch's `.bin` / `.pt` / `.pkl` files are Python pickles and can carry
  code. JFrog found about 100 such models with code that opened a way into the loading machine
  ([JFrog, 2024](https://jfrog.com/blog/data-scientists-targeted-by-malicious-hugging-face-ml-models-with-silent-backdoor/));
  ReversingLabs found two that Hugging Face's own scan did not flag
  ([ReversingLabs, 2025](https://www.reversinglabs.com/blog/rl-identifies-malware-ml-model-hosted-on-hugging-face)),
  and JFrog later found ways around that scanner
  ([JFrog, 2025](https://jfrog.com/blog/unveiling-3-zero-day-vulnerabilities-in-picklescan/)).
- **GGUF files** (what llama.cpp loads) hold data, not code. But llama.cpp's reader for them had memory bugs that a
  crafted file could use ([Databricks, 2024](https://www.databricks.com/blog/ggml-gguf-file-format-vulnerabilities),
  [CVE-2025-53630](https://nvd.nist.gov/vuln/detail/CVE-2025-53630), more in
  [2026](https://openwall.com/lists/oss-security/2026/05/15/19)), and the chat template inside a GGUF can be changed
  to steer the model's answers -- while Hugging Face's page shows the template of a clean file
  ([Pillar Security, 2025](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates)).

What helps:

- Take models from their makers or from well-known quantizers with many downloads (e.g. unsloth, bartowski,
  ggml-org, lmstudio-community). Be wary of new accounts and of re-uploads of a known model under a new name
  ("fixed", "uncensored", "faster").
- Keep llama.cpp current: the parser bugs above are fixed in newer builds. A fresh install fetches the newest
  release; after that, update it now and then ([UPDATE_LLAMA_CPP.md](UPDATE_LLAMA_CPP.md)).
- ai-serve's downloader takes only `.gguf` files for which Hugging Face lists a sha256, and checks each download
  against it. That proves the file is the one in the repository -- not that the repository can be trusted.
- To check a GGUF's chat template: `curl -s localhost:<port>/props` on its llama-server shows the template it uses;
  compare it with the one in the original model's repository (`chat_template` in `tokenizer_config.json` or
  `chat_template.jinja`).
- Outside GGUF, prefer `.safetensors` over `.bin` / `.pt` / `.pkl` files.
- Run ai-serve as a normal user, not as root.
