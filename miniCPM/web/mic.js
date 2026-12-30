// AudioWorklet runs in a 16 kHz context. A complete second is one MiniCPM input unit.
class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.port.onmessage = ({data}) => {
      this.muted = data.muted;
      // A mid-unit mute must discard samples that have not been sent yet.
      if (this.muted) this.pcm.fill(0);
      this.active = data.active;
    };
    this.pcm = new Float32Array(sampleRate);
    this.at = 0;
    this.count = 0;
  }
  process(inputs, outputs) {
    // Chrome moves a context that stays silent for a while to a coarse timer, and the microphone falls behind.
    // This level keeps the context awake and is far too low to hear.
    const quiet = outputs[0][0].fill(1e-6);
    if (!this.active) return true;
    const samples = inputs[0][0] || quiet;
    let energy = 0;
    for (const sample of samples) {
      const x = this.muted ? 0 : sample;
      energy += x*x;
      this.pcm[this.at++] = x;
      if (this.at === this.pcm.length) {
        this.port.postMessage({pcm:this.pcm}, [this.pcm.buffer]);
        this.pcm = new Float32Array(sampleRate);
        this.at = 0;
      }
    }
    if (++this.count%5 === 0) this.port.postMessage({rms: Math.sqrt(energy/samples.length)});
    return true;
  }
}
registerProcessor('minicpm-mic', Microphone);
