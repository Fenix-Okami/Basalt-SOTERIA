<img src="serve/web/mark.svg" width="68" alt="" align="right">

# Basalt-SOTERIA

**Local multimodal inference on one RTX 5070 Ti.** An independent experimental fork of [Basalt](https://github.com/jesdga95/basalt), built around the 16 GB Blackwell GPU in the ITHAKA Lab. SOTERIA explores models that exceed its VRAM by placing routed experts in system memory: an on-demand voice and vision assistant with **MiniCPM-o 5.5** and speech synthesis with **Fish Audio Drama 3**, from the command line or through an HTTP server with a web console.

![Illustration of SOTERIA's charcoal-and-orange desktop hardware, GPU, CPU, RAM and storage](docs/assets/soteria-hardware.png)

**SOTERIA** · GeForce RTX 5070 Ti 16 GB · Ryzen 9 5900XT (16 cores) · 64 GB DDR4 · Windows 11 · Fractal Define R

[MiniCPM-o 5.5](#minicpm-o-55--local-voice-and-vision) · [Drama 3](#fish-audio-drama-3--local-speech) · [Run on Windows](#run-on-windows) · [ERIS companion fork](https://github.com/Fenix-Okami/Basalt-ERIS) · [Upstream Basalt guide](UPSTREAM.md)

> **Status:** `main` holds both experiments on top of the upstream base. Neither is presented as upstream Basalt support.

## MiniCPM-o 5.5 — local voice and vision

The fork integrates the NVFP4 language backbone with OpenBMB's media encoders, speech decoder, projector and vocoder. One native process exchanges embeddings, token IDs and hidden states between the components; no second LLM is required. The opt-in SOTERIA console is built for interactive, local voice conversations with camera or screen input.

[![SOTERIA MiniCPM-o 5.5 desktop voice console with orange waveform, input mode selector, NVFP4 badge and transcript panel](docs/assets/minicpm-o-desktop.png)](miniCPM/README.md)

<p align="center"><img src="docs/assets/minicpm-o-mobile.png" alt="Responsive mobile MiniCPM-o console" width="265"> <img src="docs/assets/minicpm-o-settings.png" alt="Session settings: microphone, camera, prompt and OpenBMB demo" width="530"></p>

*Actual UI captures from SOTERIA's development build, showing the idle desktop, responsive layout, and session settings. They demonstrate the interface, not a measured live inference result.*

- **Voice, camera and screen:** microphone input, optional video context, streaming assistant captions and audio playback. Camera and screen sharing require browser permission.
- **On-demand residency:** the model loads when a session starts; ending the session releases it. The launcher checks for sufficient free VRAM before loading.
- **Local by default:** console at `127.0.0.1:9529`; remote microphone/camera access requires a secure origin. The console itself does not provide password authentication.
- **Optional OpenBMB interface:** a patched implementation shares the same local session limit.

### Fitting a 19.58 GiB language pack onto a 16 GB GPU

The [model guide](docs/models/minicpm-o-5_5.md) documents a 40-layer MoE model routing to eight of 256 experts each token. The 19.58 GiB NVFP4 pack cannot fit entirely in VRAM. Basalt holds all routed experts in page-locked system RAM and copies of each layer's most used ones in the VRAM that is free at load time. An expert that VRAM lacks is copied over PCIe when a token chooses it, or in a live session mostly computed by the CPU.

| Session type | Experts of each layer in VRAM (documented idle-GPU test) | What competes for memory |
|---|---:|---|
| Text only | about 110 of 256 | Language backbone and text context |
| Voice | about 60 of 256 | Media components and live context |
| Voice + video | about 40 of 256 | Audio, vision and live context |

These are documented placement observations, not fixed guarantees. Available VRAM and context affect placement. The media path is experimental; the console guide reports approximately 0.2 s per one-second audio step and 0.35 s with a frame under idle-GPU conditions, with spoken replies arriving a little over two seconds after a question ends. These are illustrative development observations, not a formal ABBA throughput or quality benchmark.

[Model format & native build](docs/models/minicpm-o-5_5.md) · [Console guide](miniCPM/README.md) · [OpenBMB model](https://huggingface.co/openbmb/MiniCPM-o-5_5)

## Fish Audio Drama 3 — local speech

This experiment adapts Fish Audio's speech backbone to the Blackwell NVFP4 expert path. The documented 23.84 GiB pack combines the quantized language backbone, tokenizer, codebook decoder, waveform codec, and model configuration. SOTERIA keeps routed experts in system RAM and a bounded VRAM cache so it can synthesize speech even when the complete pack exceeds GPU capacity.

- Local text-to-speech with reference voice conditioning, repeated independent texts and resident speech sessions.
- CUDA codebook decoding, with a waveform codec that supports streamed or completed WAV output.
- Long-form recovery around stalls and near-silence; listening or separate transcription remains important for checking skipped words.

### Speech server and console

`drama3_server` answers `POST /v1/audio/speech` in the format of OpenAI's speech API. Requests that arrive separately are spoken together, up to four at a time by default, each with its own voice. Its web console is on the same address, `127.0.0.1:8080`:

![Basalt's web console while Drama 3 speaks seven texts: the live expert map, the queue, and the speeds](docs/img/drama-3-console-live.webp)

- **Console:** the live map of the experts in VRAM and RAM, the queue, the time to the first sound, the loading progress, and the VRAM the experts use.
- **Requests:** each text with its voice and direction, and its audio to play back.
- **Voices:** save a voice from a sound file or the microphone, direct how a text is spoken, and try tags such as `[laughs]`. Use only voices you have permission to use.

![The Voices page: a text with tags is typed, directed and spoken, and the take plays](docs/img/drama-3-voices-live.webp)

*Both clips were recorded on SOTERIA with [basalt-drama3](https://github.com/Fenix-Okami/basalt-drama3), where this server and console were first built.*

Drama 3 and MiniCPM-o each need most of the card, so stop the speech server before starting a MiniCPM-o session. MiniCPM-o keeps its own console on port 9529.

[Drama 3 model & Windows build guide](docs/models/drama-3.md) · [Fish Audio release](https://huggingface.co/fishaudio/drama-3) · [ERIS implementation](https://github.com/Fenix-Okami/Basalt-ERIS/blob/main/docs/model-file/drama3.md)

## Run on Windows

Use the model's guide for DLLs, CUDA 13, weights and native build prerequisites before running an experiment. Keep model packs outside Git.

**MiniCPM-o 5.5:**

```powershell
git clone https://github.com/Fenix-Okami/Basalt-SOTERIA.git
cd Basalt-SOTERIA
# Follow the linked native build & weights guide first.
npm --prefix miniCPM ci --omit=dev
.\bin\basalt.exe serve --minicpm
```

Open the [local console](http://127.0.0.1:9529/). Choose Voice, Camera or Screen and select **Start session**. Use **End session** to free the GPU and Ctrl+C to stop the server. Ordinary Basalt text serving does not need the MiniCPM console.

**Drama 3:**

```powershell
git clone https://github.com/Fenix-Okami/Basalt-SOTERIA.git
cd Basalt-SOTERIA
# Follow the linked Drama 3 guide to build and stage the model and Fish environment.
$py = '..\Speech\envs\drama3\Scripts\python.exe'
& $py -m src.models.qwen35.drama3 --model '..\Speech\models\Drama-3-NVFP4-Oct29.basalt' --text 'Hello from SOTERIA.' --out .\hello.wav
# Or start the speech server and open http://127.0.0.1:8080/
& $py -m src.models.qwen35.drama3_server --model '..\Speech\models\Drama-3-NVFP4-Oct29.basalt'
```

## What still limits performance

- **VRAM headroom.** Both experimental packs exceed 16 GB; camera, audio, caches and other applications compete with expert residency.
- **System memory and PCIe.** Off-card expert access costs bandwidth and latency, even when inference executes on CUDA.
- **End-to-end speech quality and throughput.** Model-token or audio-frame decode rates are not complete wall-clock generation rates; measure startup, media processing, vocoder work, retries and accepted audio separately.

Both remain experiments. The model guides describe current verification, constraints and build instructions; no cross-model throughput comparison or full-precision parity is implied here.

## Credits & license

Built on [Basalt](https://github.com/jesdga95/basalt), [OpenBMB MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) and Fish Audio's Drama 3 release. The [original Basalt README](UPSTREAM.md) preserves upstream installation instructions, supported models, contributor credits and support links. Model checkpoints and media assets have their own respective licenses.

[Upstream requirements and model guide](UPSTREAM.md) · [Third-party licenses](THIRD_PARTY_LICENSES) · [MIT license](LICENSE)
