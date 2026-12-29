import { buildReference, selfSimilarOffset, type Scaled, type Target } from "./orbit";
import { linearStops } from "./palettes";
import { COLOR, DISPLAY, DOWNSAMPLE, ITERATE } from "./shaders";

/** Half the height of the view at depth 0. Each unit of depth is a 2x zoom. */
const BASE_RADIUS = 8;
/** Depth where the whole set fits on screen; a lap runs from here to LAP_START + lapLength. */
export const LAP_START = 2;
/** Length, in doublings, of the crossfade from the minibrot to the full set. */
const FADE = 1.5;
const MAX_KEYFRAME_PIXELS = 2_400_000;
const CACHE = 9;
const LOOKAHEAD = 3;
/** GPU time to spend on a keyframe before letting the display draw. */
const SLICE_MS = 10;
/** Share of the time between keyframes that may go into rendering one; the rest is headroom. */
const KEYFRAME_SHARE = 0.65;
const MAX_KEYFRAME_MS = 900;
/** Lowest fraction of full resolution (by pixel count) to fall back to on slow GPUs. */
const MIN_DETAIL = 0.12;
const MAX_ITERATIONS = 200_000;
const PIXEL_BYTES = 32;
const PARAM_BYTES = 64 + 6 * 16 + 16;
/** Uniform block for the display shader: a 16-byte header, then six 32-byte layers. */
const VIEW_BYTES = 16 + 6 * 32;

type Keyframe = {
  key: number;
  ready: boolean;
  raw: GPUTexture;
  color: GPUTexture;
};

type Job = {
  frame: Keyframe;
  iterations: number;
  slice: number;
  started: number;
  /** Batch size for the next slice. */
  steps: number;
  lastProgress: number;
  remaining: number;
};

export type Status = { depth: number; waiting: boolean };

/** WebGPU exists, but this browser rejected our setup. */
export class SetupError extends Error {}

export class ZoomRenderer {
  depth = LAP_START;
  playing = true;
  /** Doublings per second. */
  speed = 0.8;
  onStatus: (s: Status) => void = () => {};
  onError: (message: string) => void = () => {};

  private context: GPUCanvasContext;
  private iterate: GPUComputePipeline;
  private colorize: GPURenderPipeline;
  private downsample: GPURenderPipeline;
  private display: GPURenderPipeline;
  private sampler: GPUSampler;
  private params: GPUBuffer;
  private paletteBuffer: GPUBuffer;
  private viewBuffer: GPUBuffer;
  private counter: GPUBuffer;
  private readback: GPUBuffer;
  private blank: GPUTexture;
  private orbit?: GPUBuffer;
  private skips?: GPUBuffer;
  private levelStart: number[] = [];
  private pixels?: GPUBuffer;
  /** Indices of unfinished pixels; each slice reads one and writes the other. */
  private lists: GPUBuffer[] = [];

  private target!: Target;
  private offset: Scaled = { x: 0, y: 0, exp: 0 };
  private frames: Keyframe[] = [];
  private job: Job | null = null;
  private busy = false;
  /** Batch size for a keyframe's first slice, when every pixel is still active. */
  private firstSteps = 64;
  private size = { w: 0, h: 0 };
  /** Fraction of the full keyframe pixel count currently used. Phones start lower, then adapt. */
  private detail = window.matchMedia("(pointer: coarse)").matches ? 0.4 : 1;
  private raf = 0;
  private last = 0;
  private pace = 1;
  private destroyed = false;

  static async create(canvas: HTMLCanvasElement): Promise<ZoomRenderer> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("WebGPU is not available");
    const device = await adapter.requestDevice();
    // Shader and pipeline mistakes are otherwise silent and leave a black canvas.
    device.pushErrorScope("validation");
    const renderer = new ZoomRenderer(canvas, device);
    const error = await device.popErrorScope();
    if (error) {
      renderer.destroy();
      throw new SetupError(error.message);
    }
    return renderer;
  }

  private constructor(
    private canvas: HTMLCanvasElement,
    private device: GPUDevice,
  ) {
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.context = canvas.getContext("webgpu")!;
    this.context.configure({ device, format, alphaMode: "opaque" });

    const module = (code: string) => device.createShaderModule({ code });
    const pass = (code: string, target: GPUTextureFormat, layout: GPUPipelineLayout | "auto" = "auto") => {
      const m = module(code);
      return device.createRenderPipeline({
        layout,
        vertex: { module: m },
        fragment: { module: m, targets: [{ format: target }] },
      });
    };
    this.iterate = device.createComputePipeline({ layout: "auto", compute: { module: module(ITERATE) } });
    // rg32float cannot be filtered, so its layout has to be spelled out.
    const colorLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
      ],
    });
    this.colorize = pass(COLOR, "rgba8unorm-srgb", device.createPipelineLayout({ bindGroupLayouts: [colorLayout] }));
    this.downsample = pass(DOWNSAMPLE, "rgba8unorm-srgb");
    this.display = pass(DISPLAY, format);
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });

    const { UNIFORM, STORAGE, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
    this.params = device.createBuffer({ size: PARAM_BYTES, usage: UNIFORM | COPY_DST });
    this.paletteBuffer = device.createBuffer({ size: 96, usage: UNIFORM | COPY_DST });
    this.viewBuffer = device.createBuffer({ size: VIEW_BYTES, usage: UNIFORM | COPY_DST });
    this.counter = device.createBuffer({ size: 4, usage: STORAGE | COPY_DST | COPY_SRC });
    this.readback = device.createBuffer({ size: 4, usage: MAP_READ | COPY_DST });
    this.blank = device.createTexture({
      size: [1, 1],
      format: "rgba8unorm-srgb",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });

    device.lost.then((info) => {
      if (!this.destroyed) this.onError(`The graphics device stopped responding. ${info.message}`);
    });
    device.addEventListener("uncapturederror", (e) => {
      console.error(e.error.message);
      if (!this.destroyed) this.onError(e.error.message);
    });
  }

  start() {
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.tick);
  }

  destroy() {
    this.destroyed = true;
    cancelAnimationFrame(this.raf);
    this.device.destroy();
  }

  /** Number of doublings between the full set and its copy at the bottom. */
  get lapLength() {
    return -this.target.sizeLog2;
  }

  setTarget(target: Target) {
    this.target = target;
    this.offset = selfSimilarOffset(target);
    const { orbit, skips, levelStart } = buildReference(target);
    this.levelStart = levelStart;
    this.orbit?.destroy();
    this.skips?.destroy();
    this.orbit = this.upload(orbit);
    this.skips = this.upload(skips);
    this.depth = LAP_START;
    this.clear();
  }

  private upload(data: ArrayBuffer | Float32Array<ArrayBuffer>) {
    const buffer = this.device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  setPalette(name: string) {
    this.device.queue.writeBuffer(this.paletteBuffer, 0, linearStops(name));
    const encoder = this.device.createCommandEncoder();
    for (const f of this.frames) if (f.ready) this.paint(encoder, f);
    this.device.queue.submit([encoder.finish()]);
  }

  private clear() {
    for (const f of this.frames) this.free(f);
    this.frames = [];
    this.job = null;
  }

  private free(f: Keyframe) {
    f.raw.destroy();
    f.color.destroy();
  }

  private resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const limit = this.device.limits.maxTextureDimension2D;
    const w = Math.min(limit, Math.max(1, Math.round(this.canvas.clientWidth * dpr)));
    const h = Math.min(limit, Math.max(1, Math.round(this.canvas.clientHeight * dpr)));
    if (w === this.canvas.width && h === this.canvas.height && this.pixels) return;
    this.canvas.width = w;
    this.canvas.height = h;
    // Slightly oversampled, because a keyframe is magnified up to 2x before the next takes over.
    const ratio = Math.min(1.4, Math.sqrt(MAX_KEYFRAME_PIXELS / (w * h)), limit / Math.max(w, h));
    this.size = { w: Math.max(1, Math.round(w * ratio)), h: Math.max(1, Math.round(h * ratio)) };
    this.pixels?.destroy();
    this.pixels = this.device.createBuffer({
      size: this.size.w * this.size.h * PIXEL_BYTES,
      usage: GPUBufferUsage.STORAGE,
    });
    this.lists.forEach((l) => l.destroy());
    this.lists = [0, 1].map(() =>
      this.device.createBuffer({ size: this.size.w * this.size.h * 4, usage: GPUBufferUsage.STORAGE }),
    );
    this.clear();
  }

  /** The camera turns slowly so that it arrives aligned with the tilted minibrot. */
  private angle(depth: number) {
    return (this.target.sizeAngle * depth) / this.lapLength;
  }

  private get end() {
    return LAP_START + this.lapLength;
  }

  /** Keyframes in the order they are needed. */
  private wanted(): number[] {
    const base = Math.floor(this.depth);
    const keys: number[] = [];
    for (let k = base; k <= base + LOOKAHEAD; k++) {
      if (k <= Math.ceil(this.end)) keys.push(k);
      const next = Math.floor(k - this.lapLength);
      if (next >= 0) keys.push(next);
    }
    if (this.depth + LOOKAHEAD > this.end) keys.push(0, 1, 2, 3);
    return [...new Set(keys)].filter((k) => k >= 0);
  }

  private find(key: number) {
    return this.frames.find((f) => f.key === key && f.ready);
  }

  private schedule() {
    if (this.busy) return;
    const wanted = this.wanted();
    // Drop work that a jump in depth has made pointless.
    if (this.job && !wanted.includes(this.job.frame.key)) {
      this.free(this.job.frame);
      this.frames = this.frames.filter((f) => f !== this.job!.frame);
      this.job = null;
    }
    if (!this.job) {
      const key = wanted.find((k) => !this.frames.some((f) => f.key === k));
      if (key === undefined) return;
      const spare = this.frames
        .filter((f) => !wanted.includes(f.key))
        .sort((a, b) => Math.abs(b.key - this.depth) - Math.abs(a.key - this.depth));
      while (this.frames.length >= CACHE && spare.length) {
        const old = spare.shift()!;
        this.free(old);
        this.frames = this.frames.filter((f) => f !== old);
      }
      const w = Math.max(1, Math.round(this.size.w * Math.sqrt(this.detail)));
      const h = Math.max(1, Math.round(this.size.h * Math.sqrt(this.detail)));
      const { TEXTURE_BINDING, STORAGE_BINDING, RENDER_ATTACHMENT } = GPUTextureUsage;
      const frame: Keyframe = {
        key,
        ready: false,
        raw: this.device.createTexture({
          size: [w, h],
          format: "rg32float",
          usage: STORAGE_BINDING | TEXTURE_BINDING,
        }),
        color: this.device.createTexture({
          size: [w, h],
          format: "rgba8unorm-srgb",
          mipLevelCount: Math.min(3, 1 + Math.floor(Math.log2(Math.max(w, h)))),
          usage: TEXTURE_BINDING | RENDER_ATTACHMENT,
        }),
      };
      this.frames.push(frame);
      this.job = { frame, iterations: 0, slice: 0, started: performance.now(), steps: this.firstSteps, lastProgress: 0, remaining: w * h };
    }
    this.advance(this.job).catch((e) => {
      if (!this.destroyed) this.onError(String(e));
    });
  }

  /** Runs one slice of iterations, sized to keep the page responsive. */
  private async advance(job: Job) {
    this.busy = true;
    try {
      const { device } = this;
      const { width: w, height: h } = job.frame.raw;
      const { steps } = job;
      const first = job.iterations === 0;
      const data = new ArrayBuffer(PARAM_BYTES);
      const u = new Uint32Array(data);
      const i = new Int32Array(data);
      const f = new Float32Array(data);
      const key = job.frame.key;
      const a = this.angle(key);
      const shift = 2 ** Math.max(-1000, this.offset.exp + key);
      u.set([w, h, steps, this.target.period]);
      f.set([this.offset.x * shift, this.offset.y * shift, Math.cos(a), Math.sin(a)], 4);
      f[8] = (2 * BASE_RADIUS) / Math.min(w, h);
      i[9] = -key;
      u[10] = job.iterations === 0 ? 1 : 0;
      u[11] = this.levelStart.length;
      const nearCopy = key > this.lapLength - 8;
      if (nearCopy) {
        const s = 2 ** (-key - this.target.sizeLog2);
        f.set([0, 0, s * Math.cos(this.target.sizeAngle), -s * Math.sin(this.target.sizeAngle)], 12);
      } else if (key < 14) {
        f.set([Number(this.target.re), Number(this.target.im), 2 ** -key, 0], 12);
      }
      u.set(this.levelStart, 16);
      u[40] = job.remaining;
      device.queue.writeBuffer(this.params, 0, data);

      const encoder = device.createCommandEncoder();
      encoder.clearBuffer(this.counter);
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.iterate);
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: this.iterate.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.params } },
            { binding: 1, resource: { buffer: this.orbit! } },
            { binding: 2, resource: { buffer: this.pixels! } },
            { binding: 3, resource: { buffer: this.counter } },
            { binding: 4, resource: job.frame.raw.createView() },
            { binding: 5, resource: { buffer: this.skips! } },
            { binding: 6, resource: { buffer: this.lists[job.slice % 2] } },
            { binding: 7, resource: { buffer: this.lists[1 - (job.slice % 2)] } },
          ],
        }),
      );
      pass.dispatchWorkgroups(first ? Math.ceil(w / 8) * Math.ceil(h / 8) : Math.ceil(job.remaining / 64));
      pass.end();
      encoder.copyBufferToBuffer(this.counter, 0, this.readback, 0, 4);
      const begin = performance.now();
      device.queue.submit([encoder.finish()]);
      await this.readback.mapAsync(GPUMapMode.READ);
      const remaining = new Uint32Array(this.readback.getMappedRange())[0];
      this.readback.unmap();
      const elapsed = performance.now() - begin;
      // Batches grow as pixels finish. The first one is tuned separately, because starting a full
      // frame with the large batches that suit a nearly finished one would freeze the display.
      const factor = Math.min(2, Math.max(0.2, SLICE_MS / elapsed));
      job.steps = Math.round(Math.min(4096, Math.max(4, steps * factor)));
      if (first) this.firstSteps = Math.min(256, job.steps);

      if (this.job !== job) return; // cancelled while the GPU was working
      const total = w * h;
      job.iterations += steps;
      job.slice++;
      if (job.remaining - remaining > total * 2e-5) job.lastProgress = job.iterations;
      job.remaining = remaining;
      // Pixels still going long after the last ones escaped are taken to be inside the set.
      // Around the tiny copy nothing escapes until the orbit has gone round a few times.
      const patience = 1000 + (nearCopy ? 4 * this.target.period : 0);
      const stalled = remaining < total * 0.99 && job.iterations > patience + 1.6 * job.lastProgress;
      if (remaining === 0 || stalled || job.iterations >= MAX_ITERATIONS) {
        const paint = device.createCommandEncoder();
        this.paint(paint, job.frame);
        device.queue.submit([paint.finish()]);
        job.frame.ready = true;
        this.adapt(total, performance.now() - job.started);
        this.job = null;
      }
    } finally {
      this.busy = false;
      if (!this.destroyed && this.job) this.schedule();
    }
  }

  /** Picks the next keyframe's pixel count so that this GPU keeps up with the zoom. */
  private adapt(pixels: number, elapsed: number) {
    const full = this.size.w * this.size.h;
    const budget = Math.min(MAX_KEYFRAME_MS, (KEYFRAME_SHARE * 1000) / this.speed);
    const ideal = (pixels * budget) / elapsed / full;
    // Drop quickly, recover gradually, so that one easy keyframe does not cause a stall.
    this.detail = Math.min(1, Math.max(MIN_DETAIL, Math.min(ideal, this.detail * 1.25)));
  }

  private paint(encoder: GPUCommandEncoder, frame: Keyframe) {
    const draw = (pipeline: GPURenderPipeline, level: number, entries: GPUBindGroupEntry[]) => {
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: frame.color.createView({ baseMipLevel: level, mipLevelCount: 1 }),
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      pass.draw(3);
      pass.end();
    };
    draw(this.colorize, 0, [
      { binding: 0, resource: frame.raw.createView() },
      { binding: 1, resource: { buffer: this.paletteBuffer } },
    ]);
    for (let level = 1; level < frame.color.mipLevelCount; level++) {
      draw(this.downsample, level, [
        { binding: 0, resource: frame.color.createView({ baseMipLevel: level - 1, mipLevelCount: 1 }) },
        { binding: 1, resource: this.sampler },
      ]);
    }
  }

  private tick = (now: number) => {
    if (this.destroyed) return;
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    this.resize();

    // Ease to a stop rather than zoom into a blur when the next keyframe is late.
    const next = Math.floor(this.depth) + 1;
    const nextNeeded = next <= Math.ceil(this.end);
    const waiting = !this.find(next - 1) || (nextNeeded && !this.find(next) && this.depth % 1 > 0.6);
    this.pace += ((waiting ? 0 : 1) - this.pace) * Math.min(1, dt * 6);
    if (this.playing) this.depth += dt * this.speed * this.pace;
    if (this.depth >= this.end) this.depth -= this.lapLength;

    this.schedule();
    this.draw();
    this.onStatus({ depth: this.depth, waiting });
    this.raf = requestAnimationFrame(this.tick);
  };

  private draw() {
    const { width, height } = this.canvas;
    const data = new ArrayBuffer(VIEW_BYTES);
    const f = new Float32Array(data);
    const textures: GPUTexture[] = Array(6).fill(this.blank);

    const place = (group: number, depth: number) => {
      const base = this.frames
        .filter((k) => k.ready && k.key <= depth)
        .sort((a, b) => b.key - a.key)[0];
      if (!base) return false;
      for (let i = 0; i < 3; i++) {
        const frame = i === 0 ? base : this.find(base.key + i);
        if (!frame) continue;
        const slot = group * 3 + i;
        const turn = this.angle(frame.key) - this.angle(depth); // screen y points down
        const scale = 2 ** (frame.key - depth);
        const lod = Math.max(0, Math.log2((scale * frame.raw.width) / width));
        f.set([Math.cos(turn), Math.sin(turn), scale, lod, 1], 4 + slot * 8);
        textures[slot] = frame.color;
      }
      return true;
    };
    place(0, this.depth);
    const fade = Math.min(1, Math.max(0, (this.depth - (this.end - FADE)) / (FADE * 0.9)));
    const hasNext = fade > 0 && place(1, this.depth - this.lapLength);
    f.set([width, height, hasNext ? fade * fade * (3 - 2 * fade) : 0]);
    this.device.queue.writeBuffer(this.viewBuffer, 0, data);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(this.display);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.display.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.viewBuffer } },
          { binding: 1, resource: this.sampler },
          ...textures.map((t, i) => ({ binding: i + 2, resource: t.createView() })),
        ],
      }),
    );
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
