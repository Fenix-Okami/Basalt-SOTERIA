# MiniCPM-o 5.5 NVFP4

Basalt runs the language model on a Blackwell GPU using its `qwen35moe` engine. The optional
`basalt-minicpmo` executable links OpenBMB's audio and image encoders, speech decoder,
projector and Token2Wav vocoder, which run on the same GPU. They exchange embeddings, token
IDs and hidden states with Basalt in the same process. Only one language model is loaded.

## Local voice and video console

After the native build and `npm --prefix miniCPM ci --omit=dev`, run
`.\bin\basalt.exe serve --minicpm` and open [SOTERIA](http://127.0.0.1:9529/).
This opt-in mode loads the model when a session starts. See the
[console guide](../../miniCPM/README.md) for camera and screen sharing, the optional
OpenBMB interface, and limitations of the experimental duplex path.

## Run a turn on Windows

Start PowerShell in the Basalt-SOTERIA checkout. These paths match the sibling model and
OpenBMB directories used for testing. Adjust them for a different layout.

```powershell
$models = "..\LLMs\MiniCPM-o-5_5"
$pack = "$models\MiniCPM-o-5_5-NVFP4.basalt"
$media = "$models\GGUF"
$omni = "..\MiniCPM-o-5_5\llama.cpp-omni"
$photo = "$omni\tools\omni\assets\test_case\duplex_omni_test_case\duplex_omni_test_case_0000.jpg"
$exe = ".\bin\basalt-minicpmo.exe"

& $exe --model $pack --prompt "What is 19 + 23? Give only the number."
& $exe --model $pack --media-dir $media --image $photo --prompt "Which floor is shown on the digital display next to the up arrow?" --speak floor.wav
& $exe --model $pack --media-dir $media --audio floor.wav --prompt "Transcribe the spoken words in English."
```

For a spoken question about a photo, supply `--image PHOTO --audio QUESTION.wav --speak ANSWER.wav`
together. The typed prompt is optional. Use a fresh output filename each time. The command
writes mono 24 kHz PCM16 audio using OpenBMB's bundled reference voice. Keep
`minicpmo-reference.wav` and `minicpmo-media.dll` beside the executable.

This is one turn per invocation, with greedy decoding, 2,048 positions including media and
reply, and `--max-new 128` by default. Keep clips short. The language model releases its GPU
allocations before speech synthesis. For live microphone input and video, use the console.

## Make a voice

A voice is a folder in `voices` beside the other media files. It holds `reference.wav`, the
recording that the language model hears, and `prompt_cache.gguf`, the speech decoder's cache of
the same recording. The console lists these folders in its settings, and the command takes one
with `--voice DIR`. Without a voice, both use OpenBMB's default one.

`tools/convert/minicpmo_voice.py` makes a voice from 3 to 15 seconds of clean speech by one
person who agrees to it, as WAV, FLAC or MP3. It runs on the CPU and needs OpenBMB's original
speech weights (1.3 GB) and its Python package. Use the variables from the first example.

```powershell
hf download openbmb/MiniCPM-o-5_5 --revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be --local-dir "$models\voice-tools" --include "assets/token2wav_causal_vocoder/*" "assets/ref_audio_en.wav"
uv venv --python 3.12 voice-env
uv pip install --python voice-env torch==2.8.0 torchaudio==2.8.0 onnxruntime onnx s3tokenizer hyperpyyaml "ruamel.yaml<0.19" soundfile librosa scipy einops
uv pip install --python voice-env --no-deps minicpmo-utils==2.0.7
.\voice-env\Scripts\python.exe tools\convert\minicpmo_voice.py "$models\voice-tools\assets\ref_audio_en.wav" "OpenBMB English" --assets "$models\voice-tools\assets\token2wav_causal_vocoder" --omni $omni --media-dir $media
```

Use 10 to 15 seconds if you can. With a short recording, the model is more likely to repeat the
words of the recording when nobody speaks. A longer one makes a larger cache, about 35 MB a second,
which takes VRAM from the model.

## Serve text chat

```powershell
.\bin\basalt.exe serve --model $pack --alias minicpm-o --host 127.0.0.1 --port 8080 --gpu 0 --max-context 2048 --max-running 1 --kv fp16 --spec 0 --vision off
```

Use `http://127.0.0.1:8080/v1/chat/completions` with model `minicpm-o`. Set
`"chat_template_kwargs": {"enable_thinking": false}` for a short answer. Stop the server
with Ctrl+C before running the separate media command on a 16 GiB card. The HTTP server
currently handles text for this pack. The media command handles the MiniCPM-o encoders.

## Reproduce the build

Follow the [Windows build prerequisites](../building.md). Run the following from the
repository root in a Visual Studio developer shell with CUDA 13 and CMake on PATH.
Use the variables from the first example. For a fresh OpenBMB checkout, apply the
patch once. Skip the clone, checkout and patch steps for the already patched local tree.
The build stops at a tree with an older patch: `git -C $omni stash` puts that one aside,
then apply the current one.

```powershell
git clone https://github.com/OpenBMB/llama.cpp-omni.git $omni
git -C $omni checkout 0f7114f0cbe46ae487f6befe2ccd38afaff20ff2
$patch = (Resolve-Path src\models\qwen35\minicpmo\openbmb.patch).Path
git -C $omni apply --check $patch
git -C $omni apply $patch
uv sync --locked --group test
$source = (Resolve-Path $omni).Path
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen35moe -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF "-DBASALT_MINICPM_OMNI:PATH=$source"
cmake --build build --config Release --target basalt basalt-minicpmo --parallel 8
```

The [OpenBMB patch](../../src/models/qwen35/minicpmo/openbmb.patch) adds a media-only
context and Windows build fixes. Its private library keeps the two GGML implementations
separate. It compiles GGML's CUDA code, which takes most of the build's time, and loads the
CUDA toolkit's `cublas64_13.dll` when it starts, so keep the toolkit's `bin\x64` on PATH.
For the text server alone, leave `BASALT_MINICPM_OMNI` empty and build `basalt`.

## Get the weights and convert

Skip this section when the pack and media files already exist. Keep weights outside Git.
The language model comes from the [compressed-tensors checkpoint](https://huggingface.co/prithivMLmods/MiniCPM-o-5_5-NVFP4/tree/5e0cba5ca577b4f5524cd5870fbc38f7898f268b).
Media comes from the [official OpenBMB GGUF release](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/409762fc4236f3ed9b1e32bbcd68522a6ca4817f).
The Q4_K_M language model is only used by the independent CPU reference.

```powershell
hf download prithivMLmods/MiniCPM-o-5_5-NVFP4 --revision 5e0cba5ca577b4f5524cd5870fbc38f7898f268b --local-dir "$models\NVFP4" --include "*.json" "*.safetensors" "README.md" "chat_template.jinja"
hf download openbmb/MiniCPM-o-5_5-gguf --revision 409762fc4236f3ed9b1e32bbcd68522a6ca4817f --local-dir $media --include "audio/*-F16.gguf" "vision/*-F16.gguf" "tts/*-F16.gguf" "token2wav-gguf/*.gguf"
.\.venv\Scripts\python.exe tools\convert\convert.py --checkpoint "$models\NVFP4" --out $pack --workers 6 --name "MiniCPM-o 5.5 NVFP4"
```

The converter uses only the `llm.` subtree of the 16 shards. It keeps the E2M1 codes and
group scales for all 30,720 routed expert matrices, reorders their bytes for Basalt, and stores
the reciprocal global scale in FP32. BF16 dense projections use Q8_0 and the output head
uses FP8 rows. The source has no MTP tensors. The 40-layer model routes to eight of 256
experts per token. Its vocabulary has 248,168 entries.

The 19.58 GiB pack exceeds a 16 GiB card's capacity. Basalt then keeps all routed experts in
page-locked RAM (16.9 GiB) and copies of each layer's most used ones in the VRAM left beside
session memory. When a token chooses an expert that VRAM lacks, the GPU copies it over PCIe in
place of a less used one. In a live session the CPU computes such an expert instead, unless
enough tokens chose it to be worth a copy. The CPU rounds a little differently, so the wording
of a live reply can depend on how many experts fit in VRAM. Text and single turns give the same
reply however many fit.

How many fit is decided once, from the memory that is free when the model loads. On an RTX 5070 Ti
with nothing else running, about 110 of each layer's 256 experts fit for text, 60 for a live voice
session and 40 for one with video, because the media components and the longer context take their
share. This placement needs about 23 GiB of free RAM. Windows lets a GPU map only about half of the
RAM, so a PC with Windows needs 48 GB in all. With less, or with several sessions at once, Basalt
places as many whole layers of experts in VRAM as fit and copies the others' experts for each use.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest -q tools/convert/test_checkpoint_minicpmo.py tools/convert/test_checkpoint_qwen35.py tools/convert/test_checkpoint_qwen35_formats.py tools/convert/test_checkpoint.py
$env:BASALT_MINICPM_PACK = (Resolve-Path $pack).Path
$env:BASALT_MINICPM_MEDIA = (Resolve-Path $media).Path
ctest --test-dir build -C Release -R '^minicpmo_media_test$' --output-on-failure
```

The opt-in GPU test synthesizes a question, then sends only the resulting WAV and an
elevator photo to a fresh session. It checks for the displayed floor, 16, and validates
both WAV headers. The test skips when the model paths are unset. Throughput and numerical
parity with the full-precision source have yet to be measured.
