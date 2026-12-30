# SOTERIA · MiniCPM-o 5.5

The console is an opt-in mode of `basalt serve`. It hosts the SOTERIA interface and,
if installed, the OpenBMB demo. Each session uses one native Basalt NVFP4 model.
Ordinary text serving is unchanged and does not require Node.js.

## Start on Windows

From the Basalt-SOTERIA checkout, with the native binaries and dependencies installed, run

```powershell
.\bin\basalt.exe serve --minicpm
```

Open [SOTERIA](http://127.0.0.1:9529/). Keep the terminal open until you finish.
Use **End session** to release the model and **Ctrl+C** to stop the console.
Omit `--minicpm` to use the regular `serve --model` or `serve --config` command.
Put `--minicpm` immediately after `serve`. This mode does not start a second text server.

* **Check devices** tests the microphone level and camera preview inside the browser.
  It works while the GPU is busy. The settings dialog also lets you choose devices and the
  speaking voice, and enter an optional system prompt, up to 2,048 UTF-8 bytes. The
  [voices section](../docs/models/minicpm-o-5_5.md#make-a-voice) shows how to add a voice.
* **Voice** uses microphone input alone. **Camera** and **Screen** open a local preview
  immediately after permission. Choose **Voice** to release the preview. Pick a mode
  before starting a session. Screen sharing captures the chosen surface without system audio.
* **Start session** requests microphone access and loads the local model on demand.
  Use headphones to reduce interruptions from speaker echo. The orange waveform reacts to
  both input and playback. The two buttons beside the session control mute each independently.
  Android treats a session like a phone call: while it runs, the volume buttons set the call volume.
* **Transcript** shows streaming assistant captions. Your turns show microphone activity
  and duration. The model protocol does not supply verbatim user captions. Download the text
  before clearing, reloading or starting another conversation. The SOTERIA page keeps
  the current transcript in memory only.

The server binds to `127.0.0.1:9529` and accepts same-origin browser sessions. `--host ADDRESS`
binds to another address of this computer, or to all of them with `0.0.0.0`. The console has no
password, so anyone who can reach that address can use it.
One session at a time can use the GPU. The browser polls the local availability check.
On start, the launcher checks GPU 0 with `nvidia-smi` and declines to load if it reports
less than 11,800 MiB free or utilization of 25% or more. These checks are snapshots.
Keep the console stopped while another job needs exclusive use of the card.

## Use from another device

Browsers allow the microphone and camera only over HTTPS or on the computer itself, so another
device needs an HTTPS address in front of the console. Name it with `--origin`, because the
console refuses pages from addresses it does not know. With Tailscale, for example:

```powershell
.\bin\basalt.exe serve --minicpm --origin https://my-pc.my-tailnet.ts.net:8445
tailscale serve --https=8445 http://127.0.0.1:9529
```

Run the second command in its own terminal. Only devices on that tailnet can open the address,
and it is gone when you stop the command.

## Setup from a fresh checkout

1. Follow the [native build and weights guide](../docs/models/minicpm-o-5_5.md)
   for both `basalt` and `basalt-minicpmo`. After an update, apply the current OpenBMB
   media patch and rebuild both.
2. Use Node.js 22.18 or newer and run `npm --prefix miniCPM ci --omit=dev`.
   The SOTERIA page is static and needs no bundler. Its fonts come from `serve/web/fonts`.
3. Start the console. The default pack and media paths are the ones shown below,
   relative to the checkout. For a different layout pass paths relative to your shell.

```powershell
.\bin\basalt.exe serve --minicpm --model "..\LLMs\MiniCPM-o-5_5\MiniCPM-o-5_5-NVFP4.basalt" --media-dir "..\LLMs\MiniCPM-o-5_5\GGUF"
```

## Optional OpenBMB demo

The [original frontend](https://github.com/OpenBMB/MiniCPM-o-Demo/tree/5e58b30ca495de2ac5809ee0c6fc3f7244cf9dd2)
is a separate, ignored checkout. The integration patch pins requests to the console origin,
removes the API-key fields, enables English by default, forwards interruption events and
keeps audio worklets in local files. For a fresh installation, run these steps once.

```powershell
$demo = "miniCPM\MiniCPM-o-Demo"
git clone https://github.com/OpenBMB/MiniCPM-o-Demo.git $demo
git -C $demo checkout 5e58b30ca495de2ac5809ee0c6fc3f7244cf9dd2
$patch = (Resolve-Path miniCPM\openbmb-demo.patch).Path
git -C $demo apply --check $patch
git -C $demo apply $patch
Push-Location "$demo\app\playground"
npm ci --no-audit --no-fund --ignore-scripts
$env:VITE_PLAYGROUND_ALLOW_FC = "0"
$env:VITE_PLAYGROUND_DEFAULT_SLIDING_WINDOW_MODE = "off"
npm run build
Pop-Location
```

Restart the console and open **Settings → OpenBMB demo** or go to
[the official interface](http://127.0.0.1:9529/official/). Use `--demo DIR` to select
a different trusted patched checkout. The server imports that checkout's application
and preset handlers. Both pages share the same session limit. Advanced cloud tools,
remote API settings and context sliding are unavailable in this bridge.

## Live mode and tests

The browser sends one second of 16 kHz mono float32 audio per input unit, with one JPEG
when video is enabled. The native helper reads each second together with its own frame and
sends back text and 24 kHz speech. Input capture continues during playback. Sustained voice
input can cut a reply. The server drops queued silence first when inference falls behind.
The live context limit is 16,384 positions including media, about three minutes with video.
Start a new session at the limit.

The model listens, decides, writes and speaks in steps of one second, so some delay is part of
how it works: it notices the end of a question at the next step, and the first step's words are
often too few to make a sound. A session only listens until someone speaks. On an RTX 5070 Ti with
nothing else running, a step takes about 0.2 seconds with sound alone and 0.35 seconds with a
frame, and a reply is heard a little over two seconds after the question ends. Another program
that takes much video memory during a session makes replies stall until it gives the memory back.

Duplex inference is experimental.

The tests use Node's test runner and installed Chrome. They exercise a temporary loopback
endpoint, fake browser media and in-memory native pipes, without probing the GPU or loading
weights. The optional demo test skips when its build is absent.

```powershell
npm --prefix miniCPM ci --ignore-scripts
npm --prefix miniCPM test
```
