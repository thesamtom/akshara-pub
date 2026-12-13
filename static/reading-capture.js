// Batch the mono input on the audio thread. The graph's output stays silent.
class ReadingCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(1024);
    this.used = 0;
    this.active = false;
    this.port.onmessage = ({ data }) => {
      this.active = data === 'start';
      if (data === 'drain') {
        this.emit();
        this.port.postMessage('drained');
      }
    };
  }

  emit() {
    if (!this.used) return;
    const samples = this.buffer.slice(0, this.used);
    this.port.postMessage(samples, [samples.buffer]);
    this.used = 0;
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (this.active && input) {
      for (const value of input) {
        this.buffer[this.used++] = value;
        if (this.used === this.buffer.length) this.emit();
      }
    }
    return true;
  }
}

registerProcessor('reading-capture', ReadingCapture);
