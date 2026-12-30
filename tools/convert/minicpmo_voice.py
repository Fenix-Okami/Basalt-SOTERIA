"""Make a voice for MiniCPM-o 5.5's speech from a short recording of one speaker.

It writes the two files of a voice: the recording as the language model hears it, and the speech decoder's cache of the
same recording. It runs on the CPU, in an environment with OpenBMB's minicpmo-utils. See docs/models/minicpm-o-5_5.md.
"""
import argparse
from pathlib import Path
import re
import shutil
import sys

STEPS = 5  # the flow steps of a live session, which the cache must match
SECONDS = (3, 15)  # a longer recording makes a larger cache, which takes VRAM from the model


def main():
    ap = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    ap.add_argument("recording", type=Path,
                    help=f"clean speech of one person, {SECONDS[0]} to {SECONDS[1]} seconds, as WAV, FLAC or MP3")
    ap.add_argument("name", help="the name to show in the console: letters, digits, spaces, - and _")
    ap.add_argument("--assets", type=Path, required=True, help="token2wav_causal_vocoder of openbmb/MiniCPM-o-5_5")
    ap.add_argument("--omni", type=Path, required=True, help="the llama.cpp-omni checkout")
    ap.add_argument("--media-dir", type=Path, required=True, help="the folder of the media GGUF files")
    args = ap.parse_args()
    if not re.fullmatch(r"\w[\w -]{0,38}\w", args.name):
        ap.error("use 2 to 40 letters, digits, spaces, - and _ for the name")
    out = args.media_dir / "voices" / args.name
    if out.exists():
        ap.error(f"{out} already exists")

    import soundfile
    import torch
    import torchaudio
    sound, rate = soundfile.read(args.recording, dtype="float32", always_2d=True)
    if not SECONDS[0] <= len(sound) / rate <= SECONDS[1]:
        ap.error(f"the recording has {len(sound) / rate:.1f} seconds, use {SECONDS[0]} to {SECONDS[1]}")
    sys.path.insert(0, str(args.omni / "tools/omni/convert"))
    from convert_o5_t2w import write_prompt
    from stepaudio2.token2wav import Token2wav

    torch.manual_seed(0)  # the cache starts from noise: the same recording gives the same file
    model = Token2wav(args.assets, n_timesteps=STEPS, device="cpu")
    cache, _ = model.set_stream_cache(args.recording)
    speaker = model.cache[str(args.recording)][2]
    mono = torch.from_numpy(sound.mean(axis=1))
    if rate != 16000:
        mono = torchaudio.functional.resample(mono, rate, 16000)
    part = args.media_dir / (args.name + ".part")  # the console lists what is in voices
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    soundfile.write(part / "reference.wav", mono.numpy(), 16000, subtype="PCM_16")
    write_prompt(part / "prompt_cache.gguf", cache, speaker, steps=STEPS)
    out.parent.mkdir(exist_ok=True)
    part.rename(out)
    print(out)


if __name__ == "__main__":
    main()
