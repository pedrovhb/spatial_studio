# Web rendering, animation and interchange

Spatial Studio can evaluate a scene at any time in seconds.
Two things determine how well that motion reaches a viewer.
During playback, the browser needs to produce new poses quickly enough.
During export, the file needs to describe how each moving part changes between poses.
These can fail independently. A correct windmill can stutter in Studio, and a smooth export can leave a boat frozen in place.

The measurements and file inspections below cover [revision `99ddbce`](https://github.com/pedrovhb/spatial_studio/tree/99ddbcee868f1a0dffaaeb3fe0361b213eb196ed).
The final section proposes changes to the engine.

## One windmill, three ways to play it

The [animated harbor](../examples/b4_animated_harbor.studio#L37) defines a pivot, an axis and an angle for its sails.
The last expression in the joint header gives the angle in degrees as a function of time.

```studio
joint sails 0 2.48 0.58 0 0 1 t*60 {
  // The hub and all four blades rotate together.
}
```

At 0.65 seconds the angle is 39°.
A player updating five times per second would still be showing 36°, the pose from 0.60 seconds.
Another player could store just the angles at 0 and 2 seconds, then calculate 39° from the fraction of the interval that has elapsed.
Those stored values are **keyframes**. Calculating the values between them is **interpolation**.

Open [the windmill illustration](animation.html) locally in a browser.
Pause it and drag the time slider to compare the three approaches.
Then choose **Varying speed** with the keys two seconds apart.
The last windmill still turns smoothly, but the samples miss every speed variation.
Set the spacing to 0.1 seconds to recover the motion.
The illustration uses a simple drawing and a simulated update rate, so it runs without Studio or WebGPU.

## From source to pixels

The web server delivers the `.studio` program, its assets and the browser application.
The browser runs the Rust compiler through WebAssembly (WASM) and sends drawing commands to the graphics processor (GPU) through WebGPU.

```text
.studio source + assets
         │
         ▼
      Project ─── selected scene + time in seconds
         │
         ▼
   CompiledWorld ─── spatial queries and export
         │
         ▼
   GPU buffers + textures + shader programs
         │
         ▼
   WebGPU rendering ─── browser canvas
```

1. **Build the scene.** The editable [project](../crates/studio-lang/src/project.rs) holds named definitions.
   The compiler expands placements, loops, expressions and joints into a [world at one instant](../crates/studio-ir/src/lib.rs#L343).
2. **Describe shape and placement separately.** A mesh stores points called vertices and indices that connect them into triangles.
   Each instance refers to a mesh and material and has a transform describing its placement, orientation and scale.
   Four identical blades can share a mesh. A parent transform can turn them all together.
3. **Prepare the GPU.** The [renderer](../crates/studio-render/src/lib.rs#L1561) packs geometry, instances and material parameters into arrays in GPU memory called buffers.
   It groups opaque instances sharing a mesh so one drawing command can draw several copies.
4. **Draw the picture.** In [raster rendering](../crates/studio-render/src/studio.wgsl), a small GPU program called a vertex shader places each vertex relative to the camera.
   The GPU determines which pixels the triangles cover. A fragment shader computes surface colors using materials, lights and shadows.
   A final pass prepares the image for display.
   [WebGPU Fundamentals](https://webgpufundamentals.org/webgpu/lessons/webgpu-fundamentals.html) walks through these stages with a single triangle.

Studio also has a path tracer that accumulates samples of light traveling through the scene.
Moving the camera or changing the world invalidates those samples.
The browser uses raster rendering while the timeline plays, even when the user has selected path tracing.

## Why 4D playback can look stepped

Studio uses “4D” for a 3D scene evaluated over time.
There are three separate rates to consider.

| Rate | What controls it | What it affects |
|---|---|---|
| Display refresh | Browser and display | Opportunities to present a picture. At 60 Hz each interval lasts about 16.7 ms. |
| Scene updates | Browser scheduling, CPU evaluation and GPU work | How many different poses Studio actually asks the renderer to draw. |
| Export sampling | `timeline` duration and `fps`, subject to a compiler limit | How many times the compiler evaluates a joint angle to build an animation track. |

The [playback clock](../python/spatial_studio/web/app.js#L1057) advances by elapsed time using [`requestAnimationFrame`](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame).
It keeps advancing while the GPU is busy.
The [render callback](../python/spatial_studio/web/app.js#L416) runs separately and waits for the previous GPU submission to finish before starting another.
If the player misses a pose, the next update jumps ahead to keep pace with the clock.
Raising `timeline fps` cannot force more live updates.

### What a time change costs

Changing only the viewing angle can reuse the existing world.
Changing `t` takes a longer route.

- [`set_time`](../crates/studio-wasm/src/lib.rs#L866) reevaluates the selected scene with the existing project and compiler.
  It can reuse parsed expressions, meshes and textures. It defers rebuilding the spatial search index until needed.
- The compiler also [samples joint angles across the timeline](../crates/studio-ir/src/compiler.rs#L4447) during ordinary evaluation, even when nobody is exporting.
- The [world identifier includes time](../crates/studio-ir/src/compiler.rs#L710).
  A new timestamp therefore causes [`prepare_scene`](../crates/studio-render/src/lib.rs#L1193) to repack the scene, recreate buffers, upload textures and invalidate cached shadows.
  This happens even if the only visible change is a rotating joint.

### Measurements

Short playback runs in Chrome 159 on Linux used an AMD Radeon GPU through Vulkan, a virtual X display and a 1280 × 768 browser viewport.
All three timelines declare `fps=24`.

| Scene and selected screen | Initial parts | Median compiler time | Median `set_time` duration | Scene updates/s |
|---|---:|---:|---:|---:|
| [Harbor](../examples/b4_animated_harbor.studio) · `animated_harbor` | 27 | 0.7 ms | 1.2 ms | 29.7 |
| [Surveyor](../examples/v2_surveyor_transit.studio) · `main` | 25 | 14.8 ms | 16.0 ms | 20.0 |
| [Walker](../examples/r3_walker.studio#L356) · `flat` | 389 | 29.3 ms | 30.6 ms | 14.6 |

To compare runs, [start the web studio](../README.md#3-launch-the-client-side-webgpu-3d-browser--live-studio-ide), select the indicated screen and start 4D playback.
The walker's first scene, `locus`, is a static diagram. Select `flat` for the walk.
The probe recorded `performance.now()` at entry and exit of `StudioEngine.set_time` for roughly 4–5 seconds per scene.
Compiler time comes from the returned `compile_ms`. The enclosing call also includes GPU preparation on the CPU.
The update rate uses the mean interval between call starts after skipping the first four calls.
It measures submitted scene updates. The display may present fewer distinct pictures.

The walker spent more than a 60 Hz display interval in compilation alone.
The harbor spent just 1.2 ms in `set_time` and still updated at about half the browser's 60 callbacks per second.
The latter makes scheduling and GPU waits worth measuring separately from compiler cost.
These numbers describe one setup and vary with the scene, browser and hardware.

The [Python `view(mode="play")` tool](../crates/studio-py/src/lib.rs#L620) uses another sampling policy.
It renders a fixed number of pictures, 12 by default, evenly spaced across the requested interval including both endpoints.
For a six-second clip that leaves about 0.55 seconds between pictures.

## What other animation systems can consume

A common representation is a **track** that targets one property of an object, such as a door's rotation.
Tracks that play together form a **clip**, such as opening two doors and raising a portcullis.
A player samples each track at the current time and applies the result to the scene hierarchy.
See the Three.js [track](https://threejs.org/docs/pages/KeyframeTrack.html) and [player](https://threejs.org/docs/pages/AnimationMixer.html) APIs for a concrete example.

| Kind of motion | Common representation | Studio today |
|---|---|---|
| A windmill or hinged gate | Animate a parent transform. Children inherit its motion. | Rigid joints and parent transforms are a close match. |
| A bending elbow | Skinning lets several bones influence each mesh vertex by different amounts. | Rigid joints alone cannot express weighted bending. |
| A facial expression | Morph targets store alternative vertex positions and animate their blend weights. | No general morph track export. |
| A boat following waves | Evaluate a formula, or record its results as position and rotation tracks. | Studio evaluates the formula live. General transform expressions lack exported tracks. |
| Rippling water or growing geometry | Animate shader inputs, deform vertices or store a sequence of evaluated meshes. | Studio can reevaluate the source. Portability depends on the receiver's capabilities. |

Recording the results of a procedure for another player is called **baking**.
The right delivery format depends on what the recipient needs to do.

- **Editable procedures.** Keep the `.studio` source and companion assets to preserve expressions, parameters and assembly rules.
- **Interactive delivery.** [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#animations) supports node translation, rotation, scale and morph weights in its core animation model.
  A GLB packages glTF data in a binary file. Players can hold values, interpolate linearly or follow cubic curves.
  For rotations, a player can interpolate orientations along the shortest arc. A full revolution needs intermediate orientations to distinguish it from standing still.
- **Scene composition.** [OpenUSD](https://openusd.org/release/tut_xforms.html) can layer animated properties over shared geometry and retime the animation.
  Studio writes a USDA scene with sampled joint transforms. It does not export the source program as an editable set of USD layers.
- **Evaluated geometry.** [Alembic](https://www.alembic.io/) is an option for exchanging baked geometry when the receiving application cannot run the original procedure.
  Studio has no Alembic exporter.
- **Offline viewing.** Studio's [standalone HTML](../crates/studio-export/src/html.rs) embeds a single evaluated world with simplified shading.
  **Spin** moves the camera around that snapshot. It does not play the scene timeline.

## What survived export

The [glTF writer](../crates/studio-export/src/gltf.rs#L695) emits rotation tracks from joint samples.
The [USD writer](../crates/studio-export/src/usd.rs#L521) uses the same samples for time-varying transforms.
The compiler rounds `duration × fps`, clamps the interval count to 2–60 across the **whole clip**, then samples both endpoints.
A six-second, 24 fps timeline therefore has at most 61 joint samples.
The limit can miss fast or reversing motion even when interpolation looks smooth.

### Harbor

Inspection of the GLB at time zero found two rotation tracks.

| Element | File contents | Consequence |
|---|---|---|
| Sails | 61 distinct rotations over six seconds, `LINEAR` interpolation, nine child nodes | The player has the geometry and orientations needed to turn the sails. |
| Beacon | 61 rotations on `beacon_arm`, which has no children. `Light_0` is a scene root. | The rotating node carries no light. |
| Boat | No tracks for the `at` block's vertical offset or roll | The boat keeps its export-time pose. |
| Water | No animation for the time-dependent material | The procedural waves do not replay. |

The harbor USDA contained two `rotateXYZ.timeSamples` blocks and declared 24 time codes per second.
These are file inspections. Playback in an independent glTF or USD application remains unverified.

### Walker

The `flat` and `specimen` GLBs each contained three rotation tracks, `crank`, `whirl` and `crest`.
Each track held two identical orientations.
This is a dependency problem that increasing the sampling rate cannot fix.

The [scene](../examples/r3_walker.studio#L356) evaluates `let u = OMEGA * t` and passes `u` into `beast`.
The [crank](../examples/r3_walker.studio#L158) uses `-u` for its angle.
During live playback, evaluating the whole scene updates `u`.
During export sampling, the compiler changes `t` in a copy of the current environment and reevaluates only the angle expression.
The already computed `u` stays fixed. The sampler sees a constant angle and emits the same value at both ends.

### Reproduce the file checks

Run from the repository root with the [Rust CLI](TOOLS.md#command-line).

```sh
cargo build --release --locked -p studio-cli
mkdir -p artifacts/animation
studio=target/release/spatial-studio
for ext in glb usda; do
  "$studio" export examples/b4_animated_harbor.studio --screen animated_harbor -o "artifacts/animation/harbor.$ext"
done
for screen in flat specimen; do
  "$studio" export examples/r3_walker.studio --screen "$screen" -o "artifacts/animation/$screen.glb"
done
grep -E 'timeCodesPerSecond|timeSamples' artifacts/animation/harbor.usda
```

This Python snippet reads the rotation tracks produced by Studio's GLB writer.
It counts distinct stored rotations and checks which nodes have children.

```python
import json
import struct
from pathlib import Path

for name in ("harbor", "flat", "specimen"):
    data = Path(f"artifacts/animation/{name}.glb").read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + size])
    binary = memoryview(data)[28 + size:]
    for clip in doc["animations"]:
        for channel in clip["channels"]:
            target = channel["target"]
            if target["path"] != "rotation":
                continue
            node = doc["nodes"][target["node"]]
            sampler = clip["samplers"][channel["sampler"]]
            values = doc["accessors"][sampler["output"]]
            view = doc["bufferViews"][values["bufferView"]]
            start = view.get("byteOffset", 0) + values.get("byteOffset", 0)
            rotations = struct.iter_unpack("<4f", binary[start:start + 16 * values["count"]])
            print(name, node["name"], values["count"], "keys", len(set(rotations)),
                  "distinct", len(node.get("children", [])), "children")
```

## Engineering direction

Preserve the relationship between time and each changing property when compiling the scene.
A practical first target is a scene with fixed meshes, moving rigid parts and time-dependent material parameters.

1. **Make exports testable against live evaluation.** Sample the full dependency chain at several times and compare world-space poses in an independent player.
   Check a blade tip, the beacon light, the boat and a walker foot. Include times between keys.
   Report motion that a target format cannot carry.
2. **Separate persistent resources from the current pose.** Keep unchanged meshes, textures and materials on the GPU.
   Update only the camera, instance transforms, lights or shader parameters that depend on time.
   Reevaluate geometry when its shape or connectivity changes.
3. **Separate export sampling from drawing.** Generate tracks on demand, using enough samples to bound motion error.
   Keep exact expressions for live use and preserve parent relationships for attached objects.
4. **Measure the playback scheduler independently.** Compare clock ticks, scene evaluations, GPU completion and presented frames.
   Test whether choosing the latest timestamp in a single render callback reduces missed refreshes while keeping queued GPU work bounded.

The harbor makes a useful first test because one small scene combines four different cases.
The sails need a rotating parent, the beacon needs a light that follows it, the boat needs derived transforms, and the water needs a changing material.
The walker then tests whether the same approach survives nested parameters and geometry that appears during playback.
