// Browser microphone → backend ring buffer. Used when config.mic_source === "browser".
// Streams mono Float32 PCM continuously; push-to-talk and bar-locked recording both read
// from the backend's buffer, so the stream stays open once the user has allowed it.

import { getState, setState, toast } from "./store";
import { onStudioOpen, send, sendBinary } from "./studio";

const CHUNK = 1024;

const WORKLET_SRC = `
class HeliumMicTap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(${CHUNK}); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    let i = 0;
    while (i < ch.length) {
      const take = Math.min(ch.length - i, this.buf.length - this.n);
      this.buf.set(ch.subarray(i, i + take), this.n);
      this.n += take; i += take;
      if (this.n === this.buf.length) {
        const out = this.buf;
        this.port.postMessage(out, [out.buffer]);
        this.buf = new Float32Array(${CHUNK});
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("helium-mic-tap", HeliumMicTap);
`;

let ctx: AudioContext | null = null;
let stream: MediaStream | null = null;
let offOpen: (() => void) | null = null;

function announce(): void {
  if (ctx) send({ type: "mic_format", sample_rate: ctx.sampleRate });
}

export function micOn(): boolean {
  return getState().mic === "on";
}

export async function startMic(preferredRate: number): Promise<boolean> {
  const st = getState().mic;
  if (st === "on") return true;
  if (st === "starting") return false;
  if (!navigator.mediaDevices?.getUserMedia) {
    setState({ mic: "denied" });
    toast("error", "This page cannot reach a microphone. Open it on localhost, or switch the mic source to studio in settings.");
    return false;
  }
  setState({ mic: "starting" });
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
  } catch {
    setState({ mic: "denied" });
    toast("error", "Microphone access was blocked. Allow it in the browser's site settings, then press space again.");
    return false;
  }

  try {
    // Ask for the engine's sample rate; Firefox refuses a context whose rate differs from
    // the capture device, so fall back to the device rate and let the backend resample.
    let source: MediaStreamAudioSourceNode;
    try {
      ctx = new AudioContext({ sampleRate: preferredRate, latencyHint: "interactive" });
      source = ctx.createMediaStreamSource(stream);
    } catch {
      await ctx?.close().catch(() => undefined);
      ctx = new AudioContext({ latencyHint: "interactive" });
      source = ctx.createMediaStreamSource(stream);
    }
    if (ctx.state === "suspended") await ctx.resume();

    announce();
    offOpen = onStudioOpen(announce);

    const sink = ctx.createGain();
    sink.gain.value = 0; // keeps the graph pulling without monitoring the mic
    sink.connect(ctx.destination);

    let tapped = false;
    if (ctx.audioWorklet) {
      try {
        const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "application/javascript" }));
        await ctx.audioWorklet.addModule(url);
        URL.revokeObjectURL(url);
        const node = new AudioWorkletNode(ctx, "helium-mic-tap", {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
          channelCountMode: "explicit",
        });
        node.port.onmessage = (ev: MessageEvent<Float32Array>) => sendBinary(ev.data.buffer);
        source.connect(node);
        node.connect(sink);
        tapped = true;
      } catch (err) {
        console.warn("AudioWorklet unavailable, using ScriptProcessor", err);
      }
    }
    if (!tapped) {
      const node = ctx.createScriptProcessor(CHUNK, 1, 1);
      node.onaudioprocess = (ev) => {
        const copy = new Float32Array(ev.inputBuffer.getChannelData(0));
        sendBinary(copy.buffer);
      };
      source.connect(node);
      node.connect(sink);
    }

    stream.getAudioTracks()[0]?.addEventListener("ended", () => {
      stopMic();
      toast("warn", "The microphone disconnected. Press space to turn it back on.");
    });
    setState({ mic: "on" });
    return true;
  } catch (err) {
    console.error(err);
    stopMic();
    toast("error", "Could not start the microphone stream.");
    return false;
  }
}

export function stopMic(): void {
  offOpen?.();
  offOpen = null;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  void ctx?.close().catch(() => undefined);
  ctx = null;
  if (getState().mic !== "denied") setState({ mic: "off" });
}
