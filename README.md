# Endless Mandelbrot

A continuous Mandelbrot zoom, to about 10^30x or 10^100x, that loops seamlessly, rendered live with WebGPU.

- `npm run dev`: run locally
- `npm run build`: export the static site to `out/`
- `npm run find-targets`: search for new destinations to add to `src/lib/targets.json`
  (`npm run find-targets -- 100` searches near 10^100x)

## Deploy to Render

`render.yaml` describes a free static site. In Render, choose **New > Blueprint** and select this
repository. Later pushes to the default branch redeploy it.

## How it works

- `src/lib/orbit.ts` computes one reference orbit in high precision with BigInt, and a table of
  shortcuts that skip many iterations at once (bilinear approximation).
- `src/lib/shaders.ts` iterates each pixel's offset from that orbit (perturbation), as 32-bit floats
  with a separate exponent so that offsets near 1e-100 still fit.
- `src/lib/renderer.ts` renders one keyframe per 2x of zoom ahead of time, then scales and blends them.
- Each destination is the centre of a tiny copy of the whole set, which is what the loop fades through.
- The **3D** button tilts the camera over the same keyframes, drawn as terrain. Height is the distance
  from the set, which scales with the zoom, so the landscape is equally steep at every depth.
