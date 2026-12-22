/* tslint:disable */
/* eslint-disable */

/**
 * Client-side WebGPU Spatial Studio engine bound to a browser `<canvas>`.
 */
export class StudioEngine {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Return the current baked vertex-AO ray count.
     */
    ao_rays(): number;
    /**
     * Clear all preloaded external asset bytes.
     */
    clear_assets(): void;
    /**
     * Compile `.studio` source at `time` (selecting `screen` or the project default screen),
     * pre-upload GPU scene buffers, reset path-trace accumulation, and return scene metadata.
     */
    compile(source: string, screen: string | null | undefined, time: number): any;
    /**
     * Initialize client-side WebGPU directly against an HTML `<canvas>` element.
     * Installs `console_error_panic_hook` once for clean browser devtools stack traces.
     */
    static create(canvas: HTMLCanvasElement): Promise<StudioEngine>;
    /**
     * Return `{ yaw, pitch, distance, target, eye, fov }` derived from the active screen/named
     * camera or scene bounds so JS orbit controls match the scene camera cleanly.
     */
    default_camera(camera_name?: string | null): any;
    /**
     * Export hierarchical binary glTF 2.0 (`.glb`) directly in the browser.
     */
    export_glb(): Uint8Array;
    /**
     * Export hierarchical OpenUSD ASCII (`.usda`) directly in the browser.
     */
    export_usda(): string;
    /**
     * Return part list (`path`, `material`, `bounds`, `triangles`) for the Inspector panel.
     */
    list_parts(): any;
    /**
     * Trace `samples_per_step` incremental WebGPU path-trace samples, accumulate on GPU,
     * and blit directly to `<canvas>` with zero CPU readback.
     * Returns `{ accumulated_spp, target_spp, done, step_ms }`.
     */
    pathtrace_step(params_json: string): any;
    /**
     * Exact BVH ray-pick at normalized canvas coordinates `(nx, ny)` in `[0, 1]`.
     * Lazily builds `SpaceIndex` on first call.
     * Returns `{ hit, part, world_pos, normal, distance, material }`.
     */
    pick(nx: number, ny: number, params_json: string): any;
    /**
     * Render a single WebGPU raster PBR/stylized frame directly to the `<canvas>` surface
     * with zero CPU readback.
     */
    render_frame(params_json: string): void;
    /**
     * Reset progressive path-trace sample accumulation (keeps cached BVH/material GPU buffers).
     */
    reset_pathtrace(): void;
    /**
     * Resize the WebGPU swapchain surface and offscreen targets (width/height in physical pixels).
     */
    resize(width: number, height: number): void;
    /**
     * Set baked CPU vertex-AO ray count (`0` = fast-first browser default, e.g. `8` = full baked AO).
     * Call `compile()` afterwards to rebuild meshes with the new AO setting.
     */
    set_ao_rays(rays: number): void;
    /**
     * Preload raw bytes (PNG, JPEG, Radiance `.hdr`) for an external asset path referenced in `.studio`.
     */
    set_asset(path: string, bytes: Uint8Array | number[]): void;
    /**
     * Re-evaluate the active compiled `.studio` project at animation timestamp `time` (seconds),
     * leveraging persistent incremental AST/mesh/texture caches.
     */
    set_time(time: number): any;
    /**
     * Run Verifier 2.0 on the compiled world and return grouped summary + full diagnostics JSON.
     */
    verify(): any;
    /**
     * Return a Promise that resolves once the browser WebGPU queue finishes all submitted work.
     */
    wait_gpu_done(): Promise<any>;
}

/**
 * Collect all external asset paths (`image`, `env`, `relief_mesh`, `cutout_mesh`) referenced
 * by `.studio` source text so the browser can pre-fetch them before `compile()`.
 */
export function extract_assets(source: string): any;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_studioengine_free: (a: number, b: number) => void;
    readonly extract_assets: (a: number, b: number) => any;
    readonly studioengine_ao_rays: (a: number) => number;
    readonly studioengine_clear_assets: (a: number) => void;
    readonly studioengine_compile: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly studioengine_create: (a: any) => any;
    readonly studioengine_default_camera: (a: number, b: number, c: number) => any;
    readonly studioengine_export_glb: (a: number) => [number, number, number, number];
    readonly studioengine_export_usda: (a: number) => [number, number, number, number];
    readonly studioengine_list_parts: (a: number) => any;
    readonly studioengine_pathtrace_step: (a: number, b: number, c: number) => [number, number, number];
    readonly studioengine_pick: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly studioengine_render_frame: (a: number, b: number, c: number) => [number, number];
    readonly studioengine_reset_pathtrace: (a: number) => void;
    readonly studioengine_resize: (a: number, b: number, c: number) => void;
    readonly studioengine_set_ao_rays: (a: number, b: number) => void;
    readonly studioengine_set_asset: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly studioengine_set_time: (a: number, b: number) => [number, number, number];
    readonly studioengine_verify: (a: number) => [number, number, number];
    readonly studioengine_wait_gpu_done: (a: number) => [number, number, number];
    readonly wasm_bindgen_4fb4a84a95a3a5ef___convert__closures_____invoke___js_sys_80a7da6873bdf967___Function_fn_wasm_bindgen_4fb4a84a95a3a5ef___JsValue_____wasm_bindgen_4fb4a84a95a3a5ef___sys__Undefined___js_sys_80a7da6873bdf967___Function_fn_wasm_bindgen_4fb4a84a95a3a5ef___JsValue_____wasm_bindgen_4fb4a84a95a3a5ef___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_4fb4a84a95a3a5ef___convert__closures_____invoke___wasm_bindgen_4fb4a84a95a3a5ef___JsValue__core_37ee0ce0c4cd57d5___result__Result_____wasm_bindgen_4fb4a84a95a3a5ef___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
