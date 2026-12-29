"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { TARGETS, type Target } from "@/lib/orbit";
import { PALETTES } from "@/lib/palettes";
import { LAP_START, SetupError, ZoomRenderer } from "@/lib/renderer";

const IDLE_MS = 3000;
const DEPTHS = [
  { label: "Zoom to 10³⁰×", includes: (t: Target) => t.sizeLog2 > -200 },
  { label: "Zoom to 10¹⁰⁰×", includes: (t: Target) => t.sizeLog2 <= -200 },
];

function magnification(depth: number) {
  const log10 = Math.max(0, depth - LAP_START) * Math.log10(2);
  if (log10 < 4) return `${Math.round(10 ** log10).toLocaleString("en-US")}×`;
  const exp = Math.floor(log10);
  return `${(10 ** (log10 - exp)).toFixed(1)}e${exp}×`;
}

/** The 10¹⁰⁰× Elephant Valley; the 10³⁰× one has the same name. */
const DEFAULT_TARGET = TARGETS.findIndex((t) => t.name === "Elephant Valley" && t.sizeLog2 < -200);

export default function ZoomPlayer() {
  const root = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const slider = useRef<HTMLInputElement>(null);
  const readout = useRef<HTMLOutputElement>(null);
  const renderer = useRef<ZoomRenderer | null>(null);

  const [error, setError] = useState<{ title: string; detail: string } | null>(null);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(0.8);
  const [target, setTarget] = useState(DEFAULT_TARGET);
  const [palette, setPalette] = useState(Object.keys(PALETTES)[0]);
  const [terrain, setTerrain] = useState(false);
  const [idle, setIdle] = useState(false);
  const [started, setStarted] = useState(false);
  const [canFullscreen, setCanFullscreen] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let mine: ZoomRenderer | null = null;
    setCanFullscreen(document.fullscreenEnabled ?? false);
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) setPlaying(false);
    ZoomRenderer.create(canvas.current!).then(
      (r) => {
        if (cancelled) return r.destroy();
        mine = renderer.current = r;
        r.playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        r.setPalette(Object.keys(PALETTES)[0]);
        r.setTarget(TARGETS[DEFAULT_TARGET]);
        r.onError = (detail) => setError({ title: "Rendering stopped", detail: `${detail} Reload the page to try again.` });
        // Updated every frame, so written straight to the DOM instead of through React.
        r.onStatus = ({ depth, waiting }) => {
          if (canvas.current) canvas.current.ariaBusy = String(waiting);
          if (!waiting) setStarted(true);
          if (slider.current) slider.current.value = String((depth - LAP_START) / r.lapLength);
          if (readout.current) readout.current.value = magnification(depth);
        };
        r.start();
      },
      (e) => {
        if (cancelled) return;
        if (e instanceof SetupError) {
          console.error(e.message);
          return setError({ title: "The renderer couldn't start", detail: e.message });
        }
        setError({
          title: "This browser can't run WebGPU",
          detail: "The zoom is drawn live on your graphics card using WebGPU. Try a current version of Chrome, Edge or Safari.",
        });
      },
    );
    return () => {
      cancelled = true;
      mine?.destroy();
      renderer.current = null;
    };
  }, []);

  const toggle = useCallback(() => setPlaying((p) => !p), []);

  useEffect(() => {
    if (renderer.current) renderer.current.playing = playing;
  }, [playing]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space" || (e.target as HTMLElement).closest("button, select")) return;
      e.preventDefault();
      toggle();
    };
    let timer = 0;
    const wake = () => {
      setIdle(false);
      clearTimeout(timer);
      timer = window.setTimeout(() => setIdle(true), IDLE_MS);
    };
    wake();
    window.addEventListener("keydown", onKey);
    const events = ["pointermove", "pointerdown", "keydown"] as const;
    events.forEach((n) => window.addEventListener(n, wake));
    return () => {
      clearTimeout(timer);
      window.removeEventListener("keydown", onKey);
      events.forEach((n) => window.removeEventListener(n, wake));
    };
  }, [toggle]);

  if (error) {
    return (
      <main className="message" role="alert">
        <h1>{error.title}</h1>
        <p>{error.detail}</p>
      </main>
    );
  }

  return (
    <main ref={root} className={`player${idle && playing ? " idle" : ""}`}>
      <canvas ref={canvas} aria-label="Continuous zoom into the Mandelbrot set" role="img" />
      {!started && (
        <p className="message" role="status">
          Starting…
        </p>
      )}
      <div className="controls">
        <button className="play" onClick={toggle}>
          {playing ? "Pause" : "Play"}
        </button>
        <button
          className="terrain"
          aria-pressed={terrain}
          onClick={() => {
            setTerrain(!terrain);
            const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
            renderer.current?.set3D(!terrain, !still);
          }}
        >
          3D
        </button>
        <label className="depth">
          Depth
          <input
            ref={slider}
            type="range"
            min={0}
            max={0.999}
            step={0.0001}
            defaultValue={0}
            onChange={(e) => {
              const r = renderer.current;
              if (r) r.depth = LAP_START + Number(e.target.value) * r.lapLength;
            }}
          />
          <output ref={readout}>1×</output>
        </label>
        <label>
          Speed
          <input
            type="range"
            min={0.2}
            max={3}
            step={0.1}
            value={speed}
            onChange={(e) => {
              const v = Number(e.target.value);
              setSpeed(v);
              if (renderer.current) renderer.current.speed = v;
            }}
          />
        </label>
        <select
          aria-label="Destination"
          value={target}
          onChange={(e) => {
            const i = Number(e.target.value);
            setTarget(i);
            renderer.current?.setTarget(TARGETS[i]);
          }}
        >
          {DEPTHS.map(({ label, includes }) => (
            <optgroup key={label} label={label}>
              {TARGETS.map((t, i) =>
                includes(t) ? (
                  <option key={t.re} value={i}>
                    {t.name}
                  </option>
                ) : null,
              )}
            </optgroup>
          ))}
        </select>
        <select
          aria-label="Colors"
          value={palette}
          onChange={(e) => {
            setPalette(e.target.value);
            renderer.current?.setPalette(e.target.value);
          }}
        >
          {Object.keys(PALETTES).map((p) => (
            <option key={p}>{p}</option>
          ))}
        </select>
        {canFullscreen && (
          <button
            className="fullscreen"
            onClick={() => {
              if (document.fullscreenElement) void document.exitFullscreen();
              else void root.current?.requestFullscreen();
            }}
          >
            Fullscreen
          </button>
        )}
      </div>
    </main>
  );
}
