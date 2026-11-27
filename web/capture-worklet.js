// 100ms mono Float32 snapshots. The server performs stateful resampling.
class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = [];
    this.target = Math.round(sampleRate / 10);
    this.port.onmessage = event => {
      if (event.data && event.data.type === 'flush') {
        this.emit();
        this.port.postMessage({type: 'flushed', requestId: event.data.requestId});
      }
    };
  }
  emit() {
    if (!this.samples.length) return;
    const data = new Float32Array(this.samples);
    this.samples = [];
    this.port.postMessage({type: 'audio', data}, [data.buffer]);
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (input) {
      for (let i = 0; i < input.length; i++) this.samples.push(input[i]);
      if (this.samples.length >= this.target) {
        this.emit();
      }
    }
    return true;
  }
}
registerProcessor('mic-capture', MicCapture);
