# Architecture map

A map of the workspace as of commit `deb2a0d`. About 217,000 lines of Rust.

## Crates

| Crate | Lines | Tests | What it does |
|---|---:|---:|---|
| `apps/larp` | 12,300 | 11 | Command line: `run`, inspection, translation, diagnostics |
| `larp-gpu` | 110,600 | 19 | D3D12.X on host D3D12: recording, submission, copies of title memory, textures, ray tracing, upscalers |
| `larp-shader` | 44,300 | 1 | GFX10 shader code to DXIL |
| `larp-hle` | 28,800 | 63 | The console's system APIs: files, memory, input, audio, saves, async queues |
| `larp-game` | 7,300 | 61 | Title-specific formats, build identities and hooks |
| `larp-formats` | 5,800 | 40 | Texture layouts, BCPack, XMA, GFx. Pure bytes in, bytes out |
| `larp-loader` | 5,300 | 3 | Maps the title's x86-64 image into our process and binds its imports |
| `larp-core` | 1,100 | 7 | Config, localisation, logging, write policy |
| `larp-pe` | 600 | 0 | Read-only PE and import library analysis |
| `larp-tracy` | 500 | 0 | Profiler instrumentation (feature `tracy`) |
| `larp-pipeline` | 110 | 0 | Content-addressed cache of converted data |

The test counts are `#[test]` attributes. `larp-gpu` and `larp-shader` hold
71% of the code and have almost no tests.

## Dependencies

```
apps/larp ─► larp-hle ─► larp-gpu ─► larp-shader ─► larp-tracy
    │            │            ├────► larp-pipeline ─► larp-core
    │            │            └────► larp-formats
    │            ├────► larp-loader ─► larp-pe, larp-core
    │            ├────► larp-game ───► larp-formats, larp-loader, larp-core
    │            └────► larp-pe
    └──► larp-loader, larp-shader, larp-game, larp-core, larp-pe
```

Simplified: only the main edges are drawn. `Cargo.toml` in each crate is
authoritative.

## Run path

`apps/larp/src/run.rs`:

1. `larp_loader::prepare` patches a copy of the executable; `larp_game::identify` names the build by hash.
2. Shader cache, replacement shaders and DirectStorage cache are set up.
3. `larp_loader::load` maps the image and the title's DLLs.
4. `larp_hle` mounts drives, picks the console model, installs hooks, and resolves each import: our module, then the host if allowed, then a reporting stub.
5. The title's entry point runs natively.

## Frame path (where runtime cost lives)

| Stage | Main files in `larp-gpu/src` |
|---|---|
| Recording commands | `list.rs`, `draw.rs`, `barriers.rs`, `passrec.rs` |
| Descriptors and root arguments | `descriptor.rs`, `descriptor/`, `tablefill.rs`, `slotfree.rs` |
| Submission and in-flight tracking | `host.rs`, `queue.rs`, `queues.rs`, `fence.rs` |
| Host copies of title memory | `shadow.rs`, `watch.rs`, `finals.rs`, `wcheap.rs`, `heapfeed.rs`, `bufobj.rs` |
| Textures and streaming | `resource.rs`, `texevents.rs`, `mips.rs`, `pager.rs`, `pieces.rs`, `poolheap.rs` |
| Pipelines | `pipeline/`, `shader_cache.rs`, `shader_replace.rs` |
| Ray tracing, upscaling, frame generation | `rt.rs`, `bvh.rs`, `dlss.rs`, `dlssfg.rs`, `fsr.rs`, `mvfg.rs` |

## Shader translation path (startup cost)

`larp-shader`: `dxbc` / `dxil` (container) → `gfx10` (decode) → `ir::build`
(SSA form) → `structure` (per-lane control flow) → `resource::track` →
`emit::lower` → `emit/bitcode` (DXIL writer). Entry point:
`emit::translate`. Results are cached on disk, so output must stay
deterministic.

## Performance work

Findings are tracked as issues labelled `performance`. Most of the code
already uses maps, interval maps and indexes. What remains are local
superlinear spots, listed there. None has been timed on a real run.
