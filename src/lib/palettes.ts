export const PALETTES: Record<string, string[]> = {
  Classic: ["#04103a", "#1f5fae", "#d9f1ff", "#ffc545", "#a8420a", "#1a0620"],
  Ember: ["#0b0508", "#5c0f1d", "#d4391c", "#ffb03a", "#fff2c9", "#6e2f2a"],
  Lagoon: ["#02141c", "#045e66", "#25c2a0", "#eafbd0", "#4a87c4", "#141a4a"],
  Orchid: ["#0d0620", "#4b1d7a", "#d0479f", "#ffd9c7", "#5fb4d6", "#14305c"],
  Mono: ["#050505", "#3a3a3a", "#a5a5a5", "#ffffff", "#7a7a7a", "#1c1c1c"],
};

export function linearStops(name: string): Float32Array<ArrayBuffer> {
  const out = new Float32Array(24);
  PALETTES[name].forEach((hex, i) => {
    for (let c = 0; c < 3; c++) {
      const v = parseInt(hex.slice(1 + c * 2, 3 + c * 2), 16) / 255;
      out[i * 4 + c] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    }
    out[i * 4 + 3] = 1;
  });
  return out;
}
