// 100ms mono PCM snapshots; resampling is done in the browser main thread.
class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = [];
    this.target = Math.round(sampleRate / 10);
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (input) {
      for (let i = 0; i < input.length; i++) this.samples.push(input[i]);
      if (this.samples.length >= this.target) {
        const data = new Float32Array(this.samples);
        this.samples = [];
        this.port.postMessage(data, [data.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('mic-capture', MicCapture);
