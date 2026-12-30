<img src="serve/web/mark.svg" width="68" alt="" align="right">

# Basalt-SOTERIA

**Local multimodal inference on one RTX 5070 Ti.** An independent experimental fork of [Basalt](https://github.com/jesdga95/basalt), built around the 16 GB Blackwell GPU in the ITHAKA Lab. SOTERIA explores models that exceed its VRAM by placing routed experts in system memory: an on-demand voice and vision assistant with **MiniCPM-o 5.5** and offline speech synthesis with **Fish Audio Drama 3**.

![Illustration of SOTERIA's charcoal-and-orange desktop hardware, GPU, CPU, RAM and storage](docs/assets/soteria-hardware.png)

**SOTERIA** · GeForce RTX 5070 Ti 16 GB · Ryzen 9 5900XT (16 cores) · 64 GB DDR4 · Windows 11 · Fractal Define R

[MiniCPM-o 5.5](#minicpm-o-55--local-voice-and-vision) · [Drama 3](#fish-audio-drama-3--offline-narration) · [Run on Windows](#run-on-windows) · [ERIS companion fork](https://github.com/Fenix-Okami/Basalt-ERIS) · [Upstream Basalt guide](UPSTREAM.md)

> **Branch guide:** `main` is the upstream-derived base; the experimental implementations live on [`minicpm-o-5.5`](https://github.com/Fenix-Okami/Basalt-SOTERIA/tree/minicpm-o-5.5) and [`drama-3-nvfp4`](https://github.com/Fenix-Okami/Basalt-SOTERIA/tree/drama-3-nvfp4). Check out the branch for the model you want to run. Neither experiment is presented as upstream Basalt support.

## MiniCPM-o 5.5 — local voice and vision

The fork integrates the NVFP4 language backbone with OpenBMB's media encoders, speech decoder, projector and vocoder. One native process exchanges embeddings, token IDs and hidden states between the components; no second LLM is required. The opt-in SOTERIA console is built for interactive, local voice conversations with camera or screen input.

[![SOTERIA MiniCPM-o 5.5 desktop voice console with orange waveform, input mode selector, NVFP4 badge and transcript panel](docs/assets/minicpm-o-desktop.png)](https://github.com/Fenix-Okami/Basalt-SOTERIA/tree/minicpm-o-5.5/miniCPM)

<p align="center"><img src="docs/assets/minicpm-o-mobile.png" alt="Responsive mobile MiniCPM-o console" width="265"> <img src="docs/assets/minicpm-o-settings.png" alt="Session settings: microphone, camera, prompt and OpenBMB demo" width="530"></p>

*Actual UI captures from SOTERIA's development build, showing the idle desktop, responsive layout, and session settings. They demonstrate the interface, not a measured live inference result.*

- **Voice, camera and screen:** microphone input, optional video context, streaming assistant captions and audio playback. Camera and screen sharing require browser permission.
- **On-demand residency:** the model loads when a session starts; ending the session releases it. The launcher checks for sufficient free VRAM before loading.
- **Local by default:** console at `127.0.0.1:9529`; remote microphone/camera access requires a secure origin. The console itself does not provide password authentication.
- **Optional OpenBMB interface:** a patched implementation shares the same local session limit.

### Fitting a 19.58 GiB language pack onto a 16 GB GPU

The [model guide](https://github.com/Fenix-Okami/Basalt-SOTERIA/blob/minicpm-o-5.5/docs/models/minicpm-o-5_5.md) documents a 40-layer MoE model routing to eight of 256 experts each token. The 19.58 GiB NVFP4 pack cannot fit entirely in VRAM. Basalt chooses a layer placement from free VRAM at load time, holds the remaining routed experts in page-locked system RAM, and stages selected experts over PCIe for computation.

| Session type | Expert layers in VRAM (documented idle-GPU test) | What competes for memory |
|---|---:|---|
| Text only | 18 of 40 | Language backbone and text context |
| Voice | 10 of 40 | Media components and live context |
| Voice + video | 7 of 40 | Audio, vision and live context |

These are documented placement observations, not fixed guarantees. Available VRAM and context affect placement. The media path is experimental; the guide reports approximately 0.2 s per one-second audio step and 0.35 s with a frame under idle-GPU conditions, with spoken replies arriving a little over two seconds after a question ends. These are illustrative development observations, not a formal ABBA throughput or quality benchmark.

[Model format & native build](https://github.com/Fenix-Okami/Basalt-SOTERIA/blob/minicpm-o-5.5/docs/models/minicpm-o-5_5.md) · [Console guide](https://github.com/Fenix-Okami/Basalt-SOTERIA/blob/minicpm-o-5.5/miniCPM/README.md) · [OpenBMB model](https://huggingface.co/openbmb/MiniCPM-o-5_5)

## Fish Audio Drama 3 — offline narration

A separate experimental branch adapts Fish Audio's speech backbone to the Blackwell NVFP4 expert path. The documented 23.84 GiB pack combines the quantized language backbone, tokenizer, codebook decoder, waveform codec, and model configuration. SOTERIA keeps routed experts in system RAM and a bounded VRAM cache so it can synthesize speech even when the complete pack exceeds GPU capacity.

- Local text-to-speech with reference voice conditioning, repeated independent texts and resident speech sessions.
- CUDA codebook decoding, with a waveform codec that supports streamed or completed WAV output.
- Long-form recovery around stalls and near-silence; listening or separate transcription remains important for checking skipped words.

[Drama 3 model & Windows build guide](https://github.com/Fenix-Okami/Basalt-SOTERIA/blob/drama-3-nvfp4/docs/models/drama-3.md) · [Fish Audio release](https://huggingface.co/fishaudio/drama-3) · [ERIS implementation](https://github.com/Fenix-Okami/Basalt-ERIS/blob/main/docs/model-file/drama3.md)

## Run on Windows

Use the branch-specific guide for DLLs, CUDA 13, weights and native build prerequisites before running an experiment. Keep model packs outside Git.

**MiniCPM-o 5.5:**

```powershell
git clone --branch minicpm-o-5.5 https://github.com/Fenix-Okami/Basalt-SOTERIA.git
cd Basalt-SOTERIA
# Follow the linked native build & weights guide first.
npm --prefix miniCPM ci --omit=dev
.\bin\basalt.exe serve --minicpm
```

Open the [local console](http://127.0.0.1:9529/). Choose Voice, Camera or Screen and select **Start session**. Use **End session** to free the GPU and Ctrl+C to stop the server. Ordinary Basalt text serving does not need the MiniCPM console.

**Drama 3:**

```powershell
git clone --branch drama-3-nvfp4 https://github.com/Fenix-Okami/Basalt-SOTERIA.git Basalt-SOTERIA-Drama3
cd Basalt-SOTERIA-Drama3
# Follow the linked Drama 3 guide to build and stage the model and Fish environment.
$py = '..\Speech\envs\drama3\Scripts\python.exe'
& $py -m src.models.qwen35.drama3 --model '..\Speech\models\Drama-3-NVFP4-Oct29.basalt' --text 'Hello from SOTERIA.' --out .\hello.wav
```

## What still limits performance

- **VRAM headroom.** Both experimental packs exceed 16 GB; camera, audio, caches and other applications compete with expert residency.
- **System memory and PCIe.** Off-card expert access costs bandwidth and latency, even when inference executes on CUDA.
- **End-to-end speech quality and throughput.** Model-token or audio-frame decode rates are not complete wall-clock generation rates; measure startup, media processing, vocoder work, retries and accepted audio separately.

Both branches remain experiments. The detailed branch documentation describes current verification, constraints and build instructions; no cross-model throughput comparison or full-precision parity is implied here.

## Credits & license

Built on [Basalt](https://github.com/jesdga95/basalt), [OpenBMB MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) and Fish Audio's Drama 3 release. The [original Basalt README](UPSTREAM.md) preserves upstream installation instructions, supported models, contributor credits and support links. Model checkpoints and media assets have their own respective licenses.

[Upstream requirements and model guide](UPSTREAM.md) · [Third-party licenses](THIRD_PARTY_LICENSES) · [MIT license](LICENSE)
