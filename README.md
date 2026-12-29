# Endless Mandelbrot

A continuous Mandelbrot zoom to about 10^30x that loops seamlessly, rendered live with WebGPU.

- `npm run dev`: run locally
- `npm run build`: export the static site to `out/`
- `npm run find-targets`: search for new destinations to add to `src/lib/targets.json`

## Deploy to Render

`render.yaml` describes a free static site. In Render, choose **New > Blueprint** and select this
repository. Later pushes to the default branch redeploy it.

## How it works

- `src/lib/orbit.ts` computes one reference orbit in high precision with BigInt.
- `src/lib/shaders.ts` iterates each pixel's offset from that orbit in 32-bit floats (perturbation).
- `src/lib/renderer.ts` renders one keyframe per 2x of zoom ahead of time, then scales and blends them.
- Each destination is the centre of a tiny copy of the whole set, which is what the loop fades through.
