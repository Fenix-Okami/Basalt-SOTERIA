# Fish Audio Drama 3 on Basalt-SOTERIA

Built with Fish Audio.

Run offline speech synthesis on one Blackwell GPU. The `.basalt` file holds the native Qwen3.5
MoE backbone, the tokenizer, all 192 BF16 codebook decoder tensors, configuration, waveform
codec, license and notice. After conversion the original checkpoint folder can stay offline.
The speech command requires the Basalt library and the Fish Speech Python environment below.
It has no chat server dependency. An [HTTP server](#http-server) with a [web console](#web-console)
and [saved voices](#saved-voices) runs in the same environment.

## Synthesize

Run from the repository root in PowerShell with an idle GPU. Use new output filenames.

```powershell
$py = '..\Speech\envs\drama3\Scripts\python.exe'
$pack = '..\Speech\models\Drama-3-NVFP4-Oct29.basalt'
& $py -m src.models.qwen35.drama3 --model $pack --seed 42 `
  --text "The sun is shining, and it's a beautiful day." --out .\sun.wav
```

For several independent files, repeat `--text` and `--out` in order. This shares one load of the
backbone and codebook decoder. Each text gets its own history and starts at the specified seed.
The waveform codec stays loaded during generation so that the command can detect stalls.

```powershell
& $py -m src.models.qwen35.drama3 --model $pack `
  --text 'Good morning.' --out .\morning.wav `
  --text 'Good night.' --out .\night.wav
```

## Speak several texts at once

Add `--batch 2`, `4` or `8` to speak that many texts at the same time. All of them together take less time, but each one
takes longer. A finished text makes room for the next one. Every text keeps its own history, seed and retries.

```powershell
& $py -m src.models.qwen35.drama3 --model $pack --batch 4 `
  --text 'Good morning.' --out .\morning.wav `
  --text 'Good night.' --out .\night.wav
```

Each text that runs beside others needs VRAM for its state, which leaves room for fewer experts. The amount grows with
`--max-frames` and with texts long enough for several chunks. The chunks of one text depend on each other and run in
order, so split a long script into several texts to speak its parts at once. With `--no-cpu-experts`, a batch
writes the same files as single texts. `--stream` plays one text at a time and can't be combined with it.

## Text and takes

Within one text, Fish speaker tags `<|speaker:0|>` through `<|speaker:15|>` identify turns.
Speaker changes start new chunks. Fish carries recent audio and text into the next prompt.
Pair a tag with a voice sample as described below. The CLI and `SpeechSession` use Fish's reference
sampler with temperature 1, top-p 1, no top-k cap and a main-token epsilon cutoff of 0.001.
Repeated main-token draws use the most likely replacement. The sampler restricts residual
codes to the codec's vocabulary.

The default limit is 600 frames (about 28 seconds) per attempt. Set `--max-frames` or
`SpeechSession(max_frames=...)` to any integer from 1 to 2048. If a chunk reaches the
limit, ends without speech or contains four seconds of continuous near-silence, the
generator discards that take and retries the chunk in two parts at the sentence
boundary nearest its midpoint. A split must leave at least three letters or digits on
each side, so short greetings keep their context. With no safe boundary the generator
retries the chunk intact. Each part gets one attempt with its own reproducible seed.
Only completed turns enter the history. If recovery fails, the error includes the request,
chunk, seed and stop reason. No WAVs from that generation batch are written.

The codec decodes the audio in pieces while the frames are generated, about one second at a time,
so its VRAM use does not grow with the length of a take. After about five seconds, the decoder
checks the last six seconds with every piece. It also checks each completed chunk before accepting it.
The detector treats a 20 ms interval as quiet below 10% of the speech level, estimated
from the loudest second. A deliberate long pause can trigger a retry. A faint take whose level
hardly varies counts as noise without speech. Whispers vary and pass.

Listen for long pauses and skipped words. The model can emit an end token after speaking
only part of the text. Neither the CLI nor the session runs a speech recognizer.

Each frame contains one semantic code and nine residual codes. The codec produces 2048 samples
per frame at 44,100 Hz, mono PCM16. Divide the reported decode frames per second by 21.53
to get the fraction of real time. Decode timing includes the waveform and the silence checks, and in a batch
the work for the other texts.
Prompt processing, the last piece of the waveform, retries and startup take additional time.
Use `Measure-Command` around the whole command for wall time.

## Hear the speech while it is generated

Add `--stream` to play each text on the default output while the rest is generated. It needs FFmpeg's `ffplay` on the
PATH. Without it the command only writes the WAV files, which are the same either way.

```powershell
& $py -m src.models.qwen35.drama3 --model $pack --stream `
  --text "The sun is shining, and it's a beautiful day." --out .\sun.wav
```

The first two pieces hold eight frames (0.37 seconds) and later ones up to a second. A take that fails has
already been heard in part, so its retry repeats those words. The WAV holds only the accepted takes.

## Experts on the processor

When the experts don't all fit in VRAM, the processor computes most of the missing ones from system RAM while the GPU
runs the others, instead of copying them all over PCIe. This helps when the processor reads RAM faster than the bus carries
it. It keeps every core busy while speech is generated. `--no-cpu-experts`, or `cpu_experts=False` for `SpeechSession`,
turns it off.

The processor rounds its inputs to 8 bits, so a seed gives another take than on the GPU alone. The take also depends on
which experts are in VRAM, so on the texts spoken before in the same session and on the free VRAM at the start, which other
programs change. A command repeats its output only when the log shows the same number of experts in VRAM. Use
`--no-cpu-experts` when a seed has to give the same take every time.

## Speak with a sample's voice

Pass a recording and the exact words spoken in it. Use a clean sample of one speaker, about 10 to
30 seconds long, in WAV, FLAC or MP3 format. Use only voices you have permission to use.

```powershell
& $py -m src.models.qwen35.drama3 --model $pack `
  --voice .\narrator.wav --voice-text 'The words spoken in the sample.' `
  --text 'Good morning.' --out .\morning.wav
```

For a dialogue, repeat `--voice` and `--voice-text` in order and start each transcript with its
speaker tag, such as `<|speaker:1|>`. A transcript without a tag belongs to speaker 0, as does
untagged text. The codec's encoder reads the samples and leaves the GPU before the backbone loads.
Samples count toward the prompt's 8192 rows, at 21.53 rows per second of audio plus the transcript.
The backbone reads them once for each text of a batch. Later prompts restore the state behind them.

## Keep the model loaded between requests

For text arriving one line at a time in a Python application, open a `SpeechSession` in the
Fish environment. Each call finishes its WAV before returning. Use one caller at a time.

```python
from src.models.qwen35.drama3 import SpeechSession

with SpeechSession("../Speech/models/Drama-3-NVFP4-Oct29.basalt") as speaker:
    speaker.speak("Did you hear that?", "question.wav")
    speaker.speak("It was just the wind.", "reply.wav")
```

The first call warms the CUDA graphs. The session reserves room for the waveform codec
and a full dialogue prompt, so fewer experts may fit on the GPU. Each call resets
the history and seed. Pass both speaker tags in one call to carry dialogue history.
Pass `stream=function` to `speak` to receive each piece as soon as it is ready. The function gets mono PCM16 bytes at
44,100 Hz. Generation waits until it returns, so it should only queue or forward them.
For voices, pass `SpeechSession(path, voices=[("narrator.wav", "The words spoken in the sample.")])`.
They stay fixed until the context exits, which releases the model and codec.

## HTTP server

```powershell
$py = '..\Speech\envs\drama3\Scripts\python.exe'
$pack = '..\Speech\models\Drama-3-NVFP4-Oct29.basalt'
& $py -m src.models.qwen35.drama3_server --model $pack
```

It listens on <http://127.0.0.1:8080>, where the [web console](#web-console) is too. `GET /health` says `"loaded": true` once it can speak;
requests that come earlier wait. Ctrl+C stops it.

```powershell
curl.exe http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{\"input\": \"Did you hear that?\"}' -o question.mp3
```

`POST /v1/audio/speech` takes the JSON of OpenAI's speech API and answers with the whole audio file:

| Field | |
| --- | --- |
| `input` | The text, with speaker tags for a dialogue. Up to 1 MB with the rest of the request. |
| `voice` | A saved voice's name, or a list with one for each speaker: `["anna", "ben"]` speaks `<\|speaker:0\|>` as anna. Without it, or with `default`, no sample is used. |
| `instructions` | How to speak the whole text, in your own words: `icy calm, as if you already accepted it`. Up to 200 characters. |
| `response_format` | `mp3` (default), `wav` or `flac`, all 44.1 kHz mono. |
| `seed` | Default 42. |

- **Batching:** requests that arrive separately are spoken together, up to `--batch` of them (1, 2, 4 or 8, default 4), each with its own
  voice and seed. A new one joins at the next frame while the others go on, and takes the place of the first that is done when all are
  taken. The rest wait in order of arrival. A request whose client hangs up is dropped.
- **Not supported:** streaming and `speed` are refused. `model` is not checked, as there is only one.
- **Long prompts:** voices, history and text share 4,096 rows, which leaves about 80 s for the samples of one request. The others pause
  while a new request's prompt is read, 0.2 s for a short text and 1 to 2 s for a voice that its place in the batch did not speak last.
- **Failures:** a request that fails [twice](#text-and-takes) gets a 500 and the others go on.
- **Access:** only this computer, unless `--host 0.0.0.0` opens it to the network. Then set `--api-key` or `--api-key-file`; clients send the
  key as `Authorization: Bearer KEY`.
- **Other options:** `--port` (default 8080, like Basalt's own server), `--voices` (the folder of saved voices,
  default `voices`), `--max-frames` and `--no-cpu-experts`.
- **One model at a time:** Drama 3 and [MiniCPM-o](minicpm-o-5_5.md) do not fit on one 16 GB card together. Their servers use different
  ports, 8080 and 9529, but stop the speech server before starting a MiniCPM-o session.

## Web console

[`Console`](../../src/models/qwen35/drama3_console.py) shows the server in Basalt's [web console](../console.md): the expert map
lights the experts that the speech uses, a frame counts as a token in the speeds, and the queue lists the texts that wait. What only a
chat model can do is switched off: Chat, Bench, Config, prices, and load, unload and sleep.

**Requests** has each text with its voice and direction, and plays the audio. The server keeps the latest 50 requests in memory, with up
to 64 MiB of audio. **Clear all** removes them, and with `--api-key` nobody sees them without the key.

The map is read from the card once a second. If the map changes only once a
second, the system asks for reduced motion: on Windows, turn on Settings > Accessibility > Visual effects > Animation effects.

## Saved voices

**Voices** in the top bar of the server's console (`/voices`) saves a voice under a name, from a sound file or the microphone and the
exact words in it. Pick one, type a text and press Speak. The field above the text is the `instructions` of a request. Tags such as
`[laughs]` or `<whisper>these words</whisper>` go into the text, and the page's Guide has examples to try. What was spoken stays in
the page's History until a reload, with its seed and a download. Without a seed each press gives a new take. Browsers allow the
microphone only on this computer or over HTTPS.

| Route | |
| --- | --- |
| `GET /v1/audio/voices` | The saved voices. |
| `POST /v1/audio/voices` | Save one: `{"name": "anna", "text": "The exact words.", "audio": "<base64 of a WAV, FLAC or MP3>"}`, 1 to 60 s long and up to 30 MB in all. |
| `GET /v1/audio/voices/{name}/sample` | Its recording, as WAV. |
| `DELETE /v1/audio/voices/{name}` | Delete it for good. |

- **Names** have up to 40 letters, digits, spaces or `.` `'` `-` `_`. Case makes no difference.
- **The words** hold no speaker tags: a request's `voice` list says who speaks.
- **Saving** takes several seconds. It encodes the sample on the processor, with several GB of RAM for that time, and takes
  no VRAM. Speaking with a saved voice does not encode it again.
- **On disk** each voice is a folder with its recording, words and codes, which can be copied to another server before it starts.

## Windows build and runtime

Start with the [build prerequisites](../building.md). These commands use Visual Studio 2026
Build Tools, CUDA 13.5 and the release preset for SM120. Use the Visual Studio developer shell
with CMake on the path. Include the [MiniCPM-o build option](minicpm-o-5_5.md) only if needed.

```powershell
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen35moe `
  -DBASALT_BUILD_DRAMA3=ON -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --config Release --parallel 8 --target basalt-drama3 `
  qwen35_drama3_pack_test qwen35_drama3_session_test qwen35_moe_parity_test
```

The command loads `bin\basalt-drama3.dll`. Keep the Fish Speech and converter environments
separate. For a new speech environment on Windows x64, install the CUDA PyTorch wheels and
the [pinned Fish source](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1).
Use the source tree because the runtime needs both the model modules and the DAC YAML file.

```powershell
$envDir = '..\Speech\envs\drama3'
$py = "$envDir\Scripts\python.exe"
uv venv --python 3.12 $envDir
$wheels = 'https://download.pytorch.org/whl/cu128'
uv pip install --python $py "torch @ $wheels/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" `
  "torchaudio @ $wheels/torchaudio-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" 'numpy==1.26.4'
uv pip install --python $py 'torch==2.8.0+cu128' 'torchaudio==2.8.0+cu128' 'numpy==1.26.4' `
  'hydra-core==1.3.2' loguru 'descript-audio-codec==1.0.0' safetensors 'tokenizers==0.23.2' tqdm einops soundfile
$rev = '0f8a12e8a651062fdee9c33a894bdccd3a8513f1'
Invoke-WebRequest "https://github.com/fishaudio/fish-speech/archive/$rev.zip" -OutFile "$envDir\fish-speech.zip"
Expand-Archive -LiteralPath "$envDir\fish-speech.zip" -DestinationPath $envDir
$source = (Resolve-Path "$envDir\fish-speech-$rev").Path
[IO.File]::WriteAllText("$((Resolve-Path $envDir).Path)\Lib\site-packages\fish-speech-source.pth", $source)
& $py -m src.models.qwen35.drama3 --help
```

## Source checkpoint

The converter accepts one source, [Fish Audio's own release](https://huggingface.co/fishaudio/drama-3/tree/9718202c34c295af2c12a665b715f2669797a2c3)
with the weights of October 29, 2026. It has 256 routed experts per layer, eight of them active. The experts are
stored as FP8 (E4M3 with one scale per 128 x 128 block) and the remaining tensors, including the audio decoder,
as BF16. The 15 safetensors shards take 36.9 GiB and the codec another 1.87 GB.

Fish's first release has the same tensor names and configuration but other weights. The converter tells them
apart by a digest and refuses any other weights. It doesn't read community NVFP4 conversions. To move to a newer
release, set its `NAME`, `REVISION` and `WEIGHTS_SHA256` in the [converter](../../tools/convert/checkpoint_drama3.py),
then convert and test it. The error message shows the digest of the weights it found.

## Stage and verify the release

From the repository root in PowerShell, set `$dir` to a separate model directory. These commands use the Hugging Face
CLI. They only download and hash files.

```powershell
$repo = 'fishaudio/drama-3'
$rev = '9718202c34c295af2c12a665b715f2669797a2c3'
$dir = '..\Speech\models\drama-3-fp8'
hf download $repo --revision $rev --local-dir $dir --exclude '.gitattributes'
hf cache verify $repo --revision $rev --local-dir $dir
```

Expect `checked=24`. That covers all 15 shards, the index, configuration, tokenizer, template and `codec.pth`.
The CLI may report `.gitattributes` as missing and its own `.cache` files as extra. A hash mismatch or a missing
checkpoint file needs investigation. The converter checks the pinned codec digest before copying it.

## Convert and test

The converter recognizes `fish_omni` in `config.json`. It checks the weights, geometry,
special tokens, tower and codec. Use a separate converter environment with Basalt's locked
dependencies. The dry run checks the checkpoint without writing a pack.

```powershell
uv sync --locked --group test --python 3.12
$convert = '.\.venv\Scripts\python.exe'
$dir = '..\Speech\models\drama-3-fp8'
$pack = '..\Speech\models\Drama-3-NVFP4-Oct29.basalt'
& $convert tools\convert\convert.py --checkpoint $dir --dry-run
& $convert tools\convert\convert.py --checkpoint $dir --workers 6 --out $pack
& $convert -m pytest -q tools\convert\test_checkpoint_drama3.py
```

Keep large weights outside Git. Allow disk space for the original checkpoint and another 23.84 GiB for the pack.
The release has no `NOTICE` file, so the converter writes the attribution that the license requires into the pack.

With `$py` pointing to the Fish environment, run the model tests on an idle GPU.

```powershell
$env:BASALT_DRAMA3_PACK = (Resolve-Path $pack).Path
$env:BASALT_DRAMA3_PYTHON = (Resolve-Path $py).Path
ctest --test-dir build -C Release -R '^qwen35_drama3_' --no-tests=error --output-on-failure
```

The pack test checks the speech sections and geometry on the CPU. The native session test checks
a known semantic prediction and agreement between token IDs, embeddings and cached steps on
host and CUDA streams, and between lines alone and together. The speech test checks recovery, Basalt's codebook decoder against
Fish's with the same INT8 weights, and both WAV headers and lengths across reuse.
Listen to the result or transcribe it separately to check the words.

For the recovery, console, server and voice tests alone, leave `BASALT_DRAMA3_PACK` unset and use the Fish
Python environment. The codebook decoder tests will be skipped.

```powershell
& $py -B -m unittest discover -s tests/models/qwen35 -p "drama3_*.py"
```

Run the routed expert test on an idle GPU. It compares single rows, whose experts are copied from
mapped RAM as they are needed or computed by the processor, with a batch using the same experts already resident in VRAM.

```powershell
.\build\Release\qwen35_moe_parity_test.exe $pack 256
```

## Model interface

The [converter](../../tools/convert/checkpoint_drama3.py) rounds every routed projection from FP8 to NVFP4. It keeps
one FP32 scale per matrix and picks the UE4M3 scale with the least squared error for every 16 values. It writes
them in Basalt's gate, up and down layout and adds 128 zero bytes per expert to reach the 1,769,616-byte
stride. The backbone uses Q8_0 projections, BF16 token embeddings and an FP8 output head,
of which the GPU holds the last 8192 rows, those of the end token and the audio codes.
The [Qwen3.5 MoE engine](qwen36-35b-a3b.md) maps every expert in system RAM, 16.9 GiB in all. The VRAM
left after the other weights is divided evenly between the layers, and each layer keeps copies
of its most used experts there. When a row needs an expert that has no copy, the GPU copies it from
RAM over the least used one, then runs the same W4A16 products. Up to 512 prompt rows go through a layer
together, so that it copies each expert they use at most once, in several passes when they need more than
it has room for. Their results are those of single rows. An expert's use counts half as much
after 32 rows, so the copies follow the text, the voice and the language. The output does not
depend on which experts have copies. Routing and copying stay inside the native CUDA graph. With the processor's share,
the GPU only copies an expert whose use exceeds the least used one's by more than one row, with a half-life of 100 rows.
It hands the others to Basalt's expert pool and waits for their results inside the same graph. Prompt rows run on the GPU alone. At exit
the log gives the average number of experts copied for each row and computed by the processor. With room for fewer than eight
experts a layer, the GPU reads them in place, which is much slower. If every expert fits in VRAM,
they all stay there. Leave enough free RAM for the experts and the audio runtime.

The [native API](../../include/basalt/models/qwen35/drama3.h) adapts the
[Basalt-ERIS interface](https://github.com/Fenix-Okami/Basalt-ERIS/blob/ca446fdc06ad450278e8c765724c0efa10ccf607/docs/model-file/drama3.md).
Each prefill resets the 40-layer hybrid decoder. It returns normalized 2048-wide hidden rows
and the last row's 4097 logits, ordered as EOS followed by semantic IDs 248099 through 252194.
Each step takes one embedding with audio feedback, or one for each of several lines, the sequences that a batch
speaks side by side. Their rows go through the layers in one window, so each expert is copied once for all of them. The [speech command](../../src/models/qwen35/drama3.py)
uses Fish's tokenizer and Basalt's codebook decoder to produce that feedback.

The [codebook decoder](../../src/models/qwen35/drama3_tower.cu) draws the nine residual codes of a frame with 13
layers, in one CUDA graph for 1, 2, 4 or 8 lines. Its layer kernels come from [drama-rs](https://github.com/apiplant/drama-rs). At load the
command rounds the decoder's matrices from BF16 to INT8, with one FP16 scale for every 128 inputs, and keeps the 1024
head rows that the codec has codes for. Fish's PyTorch code reads the prompt with the same weights and fills the same
attention cache. The sampler follows Fish's reference rules, takes its noise from PyTorch's generator, so `--seed`
applies, and checks the logits it draws from. The command verifies the embedded codec digest, loads weights only and
uses the installed Fish configuration to decode PCM.
