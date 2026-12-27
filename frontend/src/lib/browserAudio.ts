"use client";

import type {
  PlaygroundAgentState,
  PlaygroundConnectionStatus,
  PlaygroundSessionResponse,
  PlaygroundTranscriptItem,
} from "@/types/platform";
import {
  computePcmRmsNormalized,
  derivePlaygroundWebSocketUrl,
  downsampleFloat32ToInt16Pcm,
  int16ArrayFromPcmBytes,
  int16ToFloat32,
} from "@/lib/playgroundHelpers";

export interface PlaygroundAudioClientCallbacks {
  onConnectionStatus?: (status: PlaygroundConnectionStatus) => void;
  onAgentState?: (state: PlaygroundAgentState) => void;
  onTranscript?: (entry: PlaygroundTranscriptItem) => void;
  onMicLevel?: (level01: number) => void;
  onError?: (message: string) => void;
  onEnded?: (info: { outcome?: string; durationSeconds?: number; reason?: string }) => void;
}

const WORKLET_PROCESSOR_SOURCE = `
class PlaygroundMicProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const copy = new Float32Array(input[0].length);
      copy.set(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor('playground-mic-processor', PlaygroundMicProcessor);
`;

export function mapBrowserAudioError(err: unknown): string {
  if (typeof window !== "undefined" && !window.isSecureContext) {
    return "Microphone access requires a secure HTTPS context (or localhost).";
  }
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      return "Microphone permission denied. Please allow microphone access in your browser site settings and try again.";
    }
    if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      return "No microphone was detected on this device. Connect a microphone and try again.";
    }
    if (err.name === "NotReadableError" || err.name === "TrackStartError") {
      return "Your microphone is currently in use by another app or tab.";
    }
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return "Unable to start browser voice session.";
}

export class PlaygroundVoiceClient {
  private readonly callbacks: PlaygroundAudioClientCallbacks;
  private readonly apiBaseUrl: string;

  private ws: WebSocket | null = null;
  private mediaStream: MediaStream | null = null;
  private captureCtx: AudioContext | null = null;
  private playbackCtx: AudioContext | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private scriptNode: ScriptProcessorNode | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private silentGain: GainNode | null = null;
  private workletBlobUrl: string | null = null;

  private readonly activePlaybackNodes = new Set<AudioBufferSourceNode>();
  private nextPlaybackTime = 0;
  private targetSampleRate = 16000;
  private targetFrameSamples = 640; // 40ms @ 16kHz
  private pendingPcmSamples: number[] = [];
  private muted = false;
  private closed = false;
  private sessionId: string | null = null;

  constructor(apiBaseUrl: string, callbacks: PlaygroundAudioClientCallbacks) {
    this.apiBaseUrl = apiBaseUrl;
    this.callbacks = callbacks;
  }

  public async start(session: PlaygroundSessionResponse): Promise<void> {
    this.closed = false;
    this.sessionId = session.session_id;
    this.targetSampleRate = Math.max(8000, session.sample_rate_hz || 16000);
    const frameMs = Math.max(20, session.frame_duration_ms || 40);
    this.targetFrameSamples = Math.round((this.targetSampleRate * frameMs) / 1000);
    this.pendingPcmSamples = [];

    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        typeof window !== "undefined" && !window.isSecureContext
          ? "Browser microphone capture requires HTTPS or localhost."
          : "This browser does not support Web Audio microphone streaming."
      );
    }

    this.callbacks.onConnectionStatus?.("requesting_mic");

    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtxCtor) {
      throw new Error("Web Audio API (AudioContext) is unavailable in this browser.");
    }

    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      this.captureCtx = new AudioCtxCtor({ latencyHint: "interactive" });
      if (this.captureCtx.state === "suspended") {
        await this.captureCtx.resume();
      }

      this.playbackCtx = new AudioCtxCtor({
        latencyHint: "interactive",
        sampleRate: this.targetSampleRate,
      });
      if (this.playbackCtx.state === "suspended") {
        await this.playbackCtx.resume();
      }
      this.nextPlaybackTime = this.playbackCtx.currentTime;

      this.callbacks.onConnectionStatus?.("connecting");
      const wsUrl = derivePlaygroundWebSocketUrl(this.apiBaseUrl, session.ws_url);
      await this.connectWebSocket(wsUrl);
      await this.startMicGraph();
      this.callbacks.onConnectionStatus?.("connected");
    } catch (err) {
      await this.cleanup();
      throw new Error(mapBrowserAudioError(err));
    }
  }

  private connectWebSocket(wsUrl: string): Promise<void> {
    return new Promise((resolve, reject) => {
      let settled = false;
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      this.ws = ws;

      const connectTimer = setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error("Timed out connecting to Playground voice WebSocket."));
        }
      }, 12000);

      ws.onopen = () => {
        clearTimeout(connectTimer);
        if (!settled) {
          settled = true;
          resolve();
        }
      };

      ws.onerror = () => {
        clearTimeout(connectTimer);
        if (!settled) {
          settled = true;
          reject(new Error("WebSocket connection to voice backend failed."));
        } else if (!this.closed) {
          this.callbacks.onError?.("Voice WebSocket encountered a connection error.");
        }
      };

      ws.onclose = (ev) => {
        clearTimeout(connectTimer);
        if (!settled) {
          settled = true;
          reject(new Error(ev.reason || `Voice WebSocket closed (${ev.code}).`));
          return;
        }
        if (!this.closed) {
          this.closed = true;
          this.clearPlayback();
          this.stopMicTracks();
          this.callbacks.onConnectionStatus?.("ended");
          this.callbacks.onEnded?.({ reason: ev.reason || "disconnected" });
        }
      };

      ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
          this.enqueuePlaybackPcm(event.data);
        } else if (typeof event.data === "string") {
          this.handleJsonEvent(event.data);
        }
      };
    });
  }

  private async startMicGraph(): Promise<void> {
    if (!this.captureCtx || !this.mediaStream) return;
    this.micSource = this.captureCtx.createMediaStreamSource(this.mediaStream);
    this.silentGain = this.captureCtx.createGain();
    this.silentGain.gain.value = 0;

    const handleFloatChunk = (chunk: Float32Array) => {
      if (this.closed || !this.captureCtx) return;
      const pcm = downsampleFloat32ToInt16Pcm(
        chunk,
        this.captureCtx.sampleRate,
        this.targetSampleRate
      );
      if (!pcm.length) return;

      if (this.muted) {
        this.callbacks.onMicLevel?.(0);
      } else {
        this.callbacks.onMicLevel?.(computePcmRmsNormalized(pcm));
      }

      for (let i = 0; i < pcm.length; i += 1) {
        this.pendingPcmSamples.push(this.muted ? 0 : pcm[i]);
      }

      while (this.pendingPcmSamples.length >= this.targetFrameSamples) {
        const frame = new Int16Array(this.pendingPcmSamples.splice(0, this.targetFrameSamples));
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(frame.buffer);
        }
      }
    };

    if (typeof AudioWorkletNode !== "undefined" && this.captureCtx.audioWorklet) {
      try {
        const blob = new Blob([WORKLET_PROCESSOR_SOURCE], { type: "application/javascript" });
        this.workletBlobUrl = URL.createObjectURL(blob);
        await this.captureCtx.audioWorklet.addModule(this.workletBlobUrl);
        this.workletNode = new AudioWorkletNode(this.captureCtx, "playground-mic-processor");
        this.workletNode.port.onmessage = (ev) => {
          if (ev.data instanceof Float32Array) {
            handleFloatChunk(ev.data);
          }
        };
        this.micSource.connect(this.workletNode);
        this.workletNode.connect(this.silentGain);
        this.silentGain.connect(this.captureCtx.destination);
        return;
      } catch {
        // Fallback smoothly to ScriptProcessorNode (older iOS/Android WebViews)
      }
    }

    this.scriptNode = this.captureCtx.createScriptProcessor(2048, 1, 1);
    this.scriptNode.onaudioprocess = (ev) => {
      const channelData = ev.inputBuffer.getChannelData(0);
      handleFloatChunk(new Float32Array(channelData));
    };
    this.micSource.connect(this.scriptNode);
    this.scriptNode.connect(this.silentGain);
    this.silentGain.connect(this.captureCtx.destination);
  }

  private enqueuePlaybackPcm(buffer: ArrayBuffer): void {
    if (this.closed || !this.playbackCtx) return;
    if (this.playbackCtx.state === "suspended") {
      void this.playbackCtx.resume();
    }
    const pcm16 = int16ArrayFromPcmBytes(buffer);
    if (!pcm16.length) return;
    const floats = int16ToFloat32(pcm16);

    const audioBuffer = this.playbackCtx.createBuffer(1, floats.length, this.targetSampleRate);
    audioBuffer.getChannelData(0).set(floats);

    const source = this.playbackCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this.playbackCtx.destination);

    const now = this.playbackCtx.currentTime;
    if (this.nextPlaybackTime < now) {
      this.nextPlaybackTime = now + 0.025;
    }
    const startAt = this.nextPlaybackTime;
    this.nextPlaybackTime = startAt + audioBuffer.duration;

    this.activePlaybackNodes.add(source);
    source.onended = () => {
      this.activePlaybackNodes.delete(source);
      source.disconnect();
    };
    source.start(startAt);
  }

  private clearPlayback(): void {
    for (const node of Array.from(this.activePlaybackNodes)) {
      try {
        node.stop();
        node.disconnect();
      } catch {
        // Ignore already-stopped nodes
      }
    }
    this.activePlaybackNodes.clear();
    if (this.playbackCtx) {
      this.nextPlaybackTime = this.playbackCtx.currentTime;
    }
  }

  private handleJsonEvent(raw: string): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw) as Record<string, unknown>;
    } catch {
      return;
    }
    const type = String(msg.type || "").toLowerCase();
    if (type === "clear_audio") {
      this.clearPlayback();
    } else if (type === "agent_state") {
      const state = String(msg.state || "listening") as PlaygroundAgentState;
      this.callbacks.onAgentState?.(state);
    } else if (type === "transcript") {
      const turnNumber = Number(msg.turn_number ?? 0);
      const speaker = String(msg.speaker ?? "agent");
      const entry: PlaygroundTranscriptItem = {
        id: `${this.sessionId || "pg"}-${turnNumber}-${speaker}`,
        turnNumber,
        speaker,
        text: String(msg.text || ""),
        workflowStage: msg.workflow_stage ? String(msg.workflow_stage) : null,
        responseSource: String(msg.response_source || "llm"),
        interrupted: Boolean(msg.interrupted),
        privacyBlocked: Boolean(msg.privacy_blocked),
        timestampMs: Number(msg.timestamp_ms || Date.now()),
      };
      this.callbacks.onTranscript?.(entry);
    } else if (type === "error") {
      this.callbacks.onError?.(String(msg.message || "Voice backend reported an error."));
    } else if (type === "session_ended") {
      this.callbacks.onEnded?.({
        outcome: msg.outcome ? String(msg.outcome) : undefined,
        durationSeconds:
          typeof msg.duration_seconds === "number" ? msg.duration_seconds : undefined,
      });
    }
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (muted) {
      this.callbacks.onMicLevel?.(0);
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "mute", muted }));
    }
  }

  public interruptAgent(): void {
    this.clearPlayback();
    this.callbacks.onAgentState?.("interrupted");
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "interrupt" }));
    }
  }

  public async stop(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.callbacks.onConnectionStatus?.("ending");
    try {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: "stop" }));
      }
    } catch {
      // Best-effort control signal
    }
    await this.cleanup();
    this.callbacks.onConnectionStatus?.("ended");
    this.callbacks.onAgentState?.("idle");
    this.callbacks.onMicLevel?.(0);
  }

  private stopMicTracks(): void {
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors
        }
      }
      this.mediaStream = null;
    }
  }

  private async cleanup(): Promise<void> {
    this.clearPlayback();
    this.stopMicTracks();

    if (this.workletNode) {
      try {
        this.workletNode.disconnect();
      } catch {}
      this.workletNode = null;
    }
    if (this.scriptNode) {
      try {
        this.scriptNode.disconnect();
      } catch {}
      this.scriptNode = null;
    }
    if (this.micSource) {
      try {
        this.micSource.disconnect();
      } catch {}
      this.micSource = null;
    }
    if (this.silentGain) {
      try {
        this.silentGain.disconnect();
      } catch {}
      this.silentGain = null;
    }
    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
    if (this.ws) {
      try {
        if (
          this.ws.readyState === WebSocket.OPEN ||
          this.ws.readyState === WebSocket.CONNECTING
        ) {
          this.ws.close(1000, "Session ended");
        }
      } catch {}
      this.ws = null;
    }
    if (this.captureCtx) {
      try {
        await this.captureCtx.close();
      } catch {}
      this.captureCtx = null;
    }
    if (this.playbackCtx) {
      try {
        await this.playbackCtx.close();
      } catch {}
      this.playbackCtx = null;
    }
  }
}
