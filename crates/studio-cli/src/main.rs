use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use glam::Vec3;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use studio_export::{export_glb, export_html, export_usda};
use studio_ir::{CameraSpec, FindingKind, SceneCompiler, SpatialFinding, View};
use studio_lang::Project;
use studio_pathtrace::{PathTraceConfig, PathTracer};
use studio_render::{PassMode, RenderMode, WgpuRenderer};

#[derive(Parser)]
#[command(
    name = "spatial-studio",
    version,
    about = "Spatial Studio: 3D/4D procedural modeling, WebGPU PBR + path-traced look-dev, and export CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Render a single PBR, stylized, or intrinsic AOV frame to PNG (raster or --pathtrace).
    Render {
        source: PathBuf,
        #[arg(short, long, default_value = "out.png")]
        out: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 768)]
        width: u32,
        #[arg(long, default_value_t = 768)]
        height: u32,
        #[arg(long, default_value = "lit")]
        mode: String,
        /// Intrinsic AOV pass: albedo | normal | direct | shadow | indirect | final
        #[arg(long)]
        pass: Option<String>,
        /// Use WGSL compute BVH path tracer instead of rasterizer.
        #[arg(long, default_value_t = false)]
        pathtrace: bool,
        #[arg(long, default_value_t = 16)]
        spp: u32,
        #[arg(long, default_value_t = 5)]
        bounces: u32,
        /// Path tracer radiance clamp for firefly suppression (default 12.0).
        #[arg(long, default_value_t = 12.0)]
        clamp: f32,
        /// Disable post-trace bilateral denoiser in --pathtrace mode.
        #[arg(long, default_value_t = false)]
        no_denoise: bool,
        /// Disable raster HDR bloom glow.
        #[arg(long, default_value_t = false)]
        no_bloom: bool,
        /// Select a named camera from the scene or override as "ex ey ez tx ty tz [fov]" (6 or 7 numbers).
        #[arg(long)]
        camera: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        #[arg(long)]
        az: Option<f32>,
        #[arg(long)]
        el: Option<f32>,
        #[arg(long, default_value_t = false)]
        ortho: bool,
        /// Run deterministic compile-time BVH spatial verification alongside rendering.
        #[arg(long, default_value_t = false)]
        verify: bool,
        /// Optional path to write structured spatial verification JSON report.
        #[arg(long)]
        verify_json: Option<PathBuf>,
    },
    /// Render a 2x2 turnaround contact sheet (Front / Right / Top / 3-4 Hero).
    Sheet {
        source: PathBuf,
        #[arg(short, long, default_value = "sheet.png")]
        out: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 1024)]
        size: u32,
        #[arg(long, default_value = "lit")]
        mode: String,
        /// Frame a specific group/sub-hierarchy prefix instead of full world bounds.
        #[arg(long)]
        focus: Option<String>,
        /// Disable raster HDR bloom glow.
        #[arg(long, default_value_t = false)]
        no_bloom: bool,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
    },
    /// Render a WGSL compute path-traced look-dev frame with global illumination and glass refraction.
    Pathtrace {
        source: PathBuf,
        #[arg(short, long, default_value = "pathtrace.png")]
        out: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 512)]
        width: u32,
        #[arg(long, default_value_t = 512)]
        height: u32,
        #[arg(long, default_value_t = 16)]
        spp: u32,
        #[arg(long, default_value_t = 5)]
        bounces: u32,
        /// Per-sample radiance clamp for firefly suppression (default 12.0).
        #[arg(long, default_value_t = 12.0)]
        clamp: f32,
        /// Disable post-trace bilateral denoiser.
        #[arg(long, default_value_t = false)]
        no_denoise: bool,
        /// Select a named camera from the scene or override as "ex ey ez tx ty tz [fov]" (6 or 7 numbers).
        #[arg(long)]
        camera: Option<String>,
        /// Intrinsic AOV pass: albedo | normal | direct | shadow | indirect | final
        #[arg(long, default_value = "final")]
        pass: String,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
    },
    /// Render a 360-degree parallax turntable frame sequence into an output directory.
    Turntable {
        source: PathBuf,
        #[arg(short, long, default_value = "turntable")]
        out_dir: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 12)]
        frames: usize,
        #[arg(long, default_value_t = 512)]
        size: u32,
        #[arg(long, default_value_t = 22.0)]
        el: f32,
        #[arg(long, default_value = "lit")]
        mode: String,
    },
    /// Render a 4D animation sequence over [t0, t1] into an output directory.
    Play {
        source: PathBuf,
        #[arg(short, long, default_value = "clip")]
        out_dir: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        t0: f32,
        #[arg(long)]
        t1: Option<f32>,
        #[arg(long, default_value_t = 12)]
        frames: usize,
        #[arg(long, default_value_t = 512)]
        size: u32,
        #[arg(long, default_value = "lit")]
        mode: String,
    },
    /// Export compiled Scene IR to glTF 2.0 (.glb), OpenUSD (.usda), or standalone HTML viewer (.html).
    Export {
        source: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        #[arg(long)]
        format: Option<String>,
    },
    /// Run exact BVH spatial queries (measure bounds/support/overlap, or focus).
    Query {
        source: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value = "")]
        path: String,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
    },
    /// Run deterministic compile-time BVH spatial verification (overlaps, floating parts, gaps).
    Check {
        source: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        /// Emit structured machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
        /// Print individual ungrouped findings instead of path-pair grouped summary.
        #[arg(long, default_value_t = false)]
        raw: bool,
        /// Exit with non-zero code when overlaps > 0 or floating > 0.
        #[arg(long, default_value_t = false)]
        strict: bool,
        /// Flush-contact / penetration threshold in mm (overlaps <= tol_mm ignored).
        #[arg(long)]
        tol_mm: Option<f32>,
        /// Floating gap threshold in mm (gaps in (tol_mm, gap_mm] flagged as near_miss_gap; > gap_mm as floating).
        #[arg(long)]
        gap_mm: Option<f32>,
        /// Also check overlaps between sibling primitives inside the same non-root parent group/def.
        #[arg(long, default_value_t = false)]
        check_internal: bool,
        /// Maximum findings to report.
        #[arg(long, default_value_t = 200)]
        max_findings: usize,
        /// Run full render compilation (CPU vertex-AO bake + PBR textures) instead of fast geometry-only check mode.
        #[arg(long, default_value_t = false)]
        full_compile: bool,
    },
    /// Benchmark cold build vs. cached incremental single-definition edit vs. 4D time scrub.
    Bench {
        source: PathBuf,
        #[arg(long)]
        screen: Option<String>,
        #[arg(long, default_value_t = 512)]
        size: u32,
    },
}

fn load_project(path: &PathBuf, screen_override: Option<String>) -> Result<(Project, String)> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed reading {}", path.display()))?;
    let project = Project::from_source(&text)?;
    let screen = screen_override.unwrap_or_else(|| project.screen.clone());
    Ok((project, screen))
}

fn make_compiler(source: &PathBuf) -> SceneCompiler {
    let mut compiler = SceneCompiler::new();
    if let Some(parent) = source.parent() {
        if !parent.as_os_str().is_empty() {
            compiler.base_dir = Some(parent.to_path_buf());
        }
    }
    compiler
}

fn parse_camera_arg(spec: &str) -> Result<CameraSpec> {
    let nums: Vec<f32> = spec
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<f32>()
                .with_context(|| format!("invalid number '{s}' in --camera"))
        })
        .collect::<Result<Vec<_>>>()?;
    if nums.len() != 6 && nums.len() != 7 {
        bail!(
            "--camera expects 6 or 7 numbers: \"ex ey ez tx ty tz [fov]\", got {} values",
            nums.len()
        );
    }
    let fov = if nums.len() == 7 { nums[6] } else { 45.0 };
    if fov <= 1.0 || fov >= 175.0 {
        bail!("--camera fov must be in (1, 175) degrees, got {fov}");
    }
    Ok(CameraSpec {
        eye: [nums[0], nums[1], nums[2]],
        target: [nums[3], nums[4], nums[5]],
        fov,
        near: None,
        far: None,
    })
}

fn resolve_view(
    world: &studio_ir::CompiledWorld,
    camera_override: Option<&str>,
    az: Option<f32>,
    el: Option<f32>,
    ortho: bool,
) -> Result<View> {
    if let Some(spec) = camera_override {
        let cam = if let Some(&named) = world.cameras.get(spec) {
            named
        } else {
            match parse_camera_arg(spec) {
                Ok(c) => c,
                Err(e) => {
                    if !world.cameras.is_empty() {
                        let names: Vec<&str> = world.cameras.keys().map(|s| s.as_str()).collect();
                        bail!(
                            "unknown camera '{spec}' (available named cameras: {}; or pass \"ex ey ez tx ty tz [fov]\": {e})",
                            names.join(", ")
                        );
                    }
                    return Err(e);
                }
            }
        };
        return Ok(View::perspective_with_all(cam, world.bounds, world.all_bounds));
    }
    if !ortho && az.is_none() && el.is_none() {
        if let Some(cam) = world.camera {
            return Ok(View::perspective_with_all(cam, world.bounds, world.all_bounds));
        }
    }
    let dir = View::direction(az.unwrap_or(35.0), el.unwrap_or(22.0));
    if ortho {
        Ok(View::ortho_with_all(world.bounds, world.all_bounds, dir, 1.15))
    } else {
        let c = world.bounds.center();
        let diag = world.bounds.extent().length().max(0.25);
        Ok(View::perspective_with_all(
            CameraSpec {
                eye: (c + dir * (diag * 1.45)).to_array(),
                target: c.to_array(),
                fov: 45.0,
                near: None,
                far: None,
            },
            world.bounds,
            world.all_bounds,
        ))
    }
}

fn write_stdout_line(line: &str) -> Result<bool> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    match writeln!(handle, "{line}") {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Strip `:N` instance index suffixes from every `/`-separated segment in a scene path.
fn normalize_finding_path(path: &str) -> String {
    path.split('/')
        .map(|seg| match seg.rfind(':') {
            Some(pos) if seg[pos + 1..].chars().all(|c| c.is_ascii_digit()) && pos + 1 < seg.len() => {
                &seg[..pos]
            }
            _ => seg,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn kind_priority(kind: FindingKind) -> u8 {
    match kind {
        FindingKind::Floating => 0,
        FindingKind::Overlap => 1,
        FindingKind::NearMissGap => 2,
    }
}

fn top_level_group_counts(world: &studio_ir::CompiledWorld) -> Vec<(String, usize)> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for inst in &world.instances {
        let seg = inst.path.split('/').next().unwrap_or(&inst.path);
        let clean = match seg.rfind(':') {
            Some(pos) if seg[pos + 1..].chars().all(|c| c.is_ascii_digit()) && pos + 1 < seg.len() => {
                &seg[..pos]
            }
            _ => seg,
        };
        *counts.entry(clean.to_string()).or_insert(0) += 1;
    }
    let mut list: Vec<(String, usize)> = counts.into_iter().collect();
    list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    list
}

fn verify_report_json(
    source: &PathBuf,
    scr: &str,
    geometry_only: bool,
    world: &studio_ir::CompiledWorld,
    report: &studio_ir::VerifyReport,
) -> serde_json::Value {
    serde_json::json!({
        "source": source.display().to_string(),
        "screen": scr,
        "geometry_only": geometry_only,
        "parts": world.instances.len(),
        "unique_meshes": world.meshes.len(),
        "triangles": world.triangle_count,
        "materials": world.materials.len(),
        "textures": world.textures.len(),
        "compile_stats": world.stats,
        "warnings": world.rig_warnings,
        "parts_checked": report.parts_checked,
        "parts_excluded_bounds0": report.parts_excluded_bounds0,
        "pairs_broadphase": report.pairs_broadphase,
        "pairs_narrowphase": report.pairs_narrowphase,
        "unique_pairs_tested": report.unique_pairs_tested,
        "budget_capped_pairs": report.budget_capped_pairs,
        "budget_capped": report.budget_capped,
        "verify_ms": report.verify_ms,
        "overlaps": report.overlaps,
        "floating": report.floating,
        "near_miss_gaps": report.near_miss_gaps,
        "tol_mm": report.tol_mm,
        "gap_mm": report.gap_mm,
        "findings": report.findings,
    })
}

fn print_verify_report(
    source: &PathBuf,
    scr: &str,
    geometry_only: bool,
    raw: bool,
    world: &studio_ir::CompiledWorld,
    report: &studio_ir::VerifyReport,
) -> Result<()> {
    if !write_stdout_line(&format!(
        "Spatial check '{}' ({}): parts_checked={} (verify=0/bounds=0 excluded={}), broadphase={}, narrowphase={} (unique={}), capped={}, verify={:.2}ms (compile={:.1}ms, geom_only={})",
        scr,
        source.display(),
        report.parts_checked,
        report.parts_excluded_bounds0,
        report.pairs_broadphase,
        report.pairs_narrowphase,
        report.unique_pairs_tested,
        report.budget_capped_pairs,
        report.verify_ms,
        world.stats.compile_ms,
        geometry_only,
    ))? {
        return Ok(());
    }
    if !write_stdout_line(&format!(
        "Summary: overlaps={} (> {:.1}mm), floating={} (> {:.1}mm), near_miss_gaps={}",
        report.overlaps,
        report.tol_mm,
        report.floating,
        report.gap_mm,
        report.near_miss_gaps
    ))? {
        return Ok(());
    }
    let groups = top_level_group_counts(world);
    if !groups.is_empty() {
        let max_show = 12;
        let mut parts_str: Vec<String> = groups
            .iter()
            .take(max_show)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        if groups.len() > max_show {
            parts_str.push(format!("+{} groups", groups.len() - max_show));
        }
        if !write_stdout_line(&format!("Parts by group: {}", parts_str.join(", ")))? {
            return Ok(());
        }
    }
    if report.budget_capped_pairs > 0 {
        if !write_stdout_line(&format!(
            "Note: {} pair checks hit the narrowphase/contact budget cap; affected components were not flagged as floating.",
            report.budget_capped_pairs
        ))? {
            return Ok(());
        }
    }
    for w in &world.rig_warnings {
        if !write_stdout_line(&format!("Warning: {w}"))? {
            return Ok(());
        }
    }

    if raw {
        let mut sorted: Vec<&SpatialFinding> = report.findings.iter().collect();
        sorted.sort_by(|a, b| {
            kind_priority(a.kind)
                .cmp(&kind_priority(b.kind))
                .then_with(|| b.metric_mm.total_cmp(&a.metric_mm))
        });
        for (idx, f) in sorted.iter().take(40).enumerate() {
            if !write_stdout_line(&format!(
                "  {:2}. [{:?}/{:?}] {} <-> {} | {:.2} mm @ [{:.3}, {:.3}, {:.3}] | {}",
                idx + 1,
                f.severity,
                f.kind,
                f.part_a,
                f.part_b,
                f.metric_mm,
                f.point[0],
                f.point[1],
                f.point[2],
                f.suggested_cut
            ))? {
                return Ok(());
            }
        }
        if sorted.len() > 40 {
            let _ = write_stdout_line(&format!(
                "  ... +{} more findings (use --json for full list)",
                sorted.len() - 40
            ))?;
        }
        return Ok(());
    }

    // Default grouped view: aggregate by (kind, normalized path pair), sorted Floating -> Overlap -> NearMissGap
    struct GroupBucket<'a> {
        kind: FindingKind,
        severity: studio_ir::FindingSeverity,
        norm_a: String,
        norm_b: String,
        count: usize,
        worst_mm: f32,
        sample: &'a SpatialFinding,
    }
    let mut buckets: BTreeMap<(u8, String, String), GroupBucket<'_>> = BTreeMap::new();
    for f in &report.findings {
        let na = normalize_finding_path(&f.part_a);
        let nb = normalize_finding_path(&f.part_b);
        let (ka, kb) = if f.kind == FindingKind::Overlap && nb < na {
            (nb, na)
        } else {
            (na, nb)
        };
        let key = (kind_priority(f.kind), ka.clone(), kb.clone());
        buckets
            .entry(key)
            .and_modify(|b| {
                b.count += 1;
                if f.metric_mm > b.worst_mm {
                    b.worst_mm = f.metric_mm;
                    b.sample = f;
                }
            })
            .or_insert(GroupBucket {
                kind: f.kind,
                severity: f.severity,
                norm_a: ka,
                norm_b: kb,
                count: 1,
                worst_mm: f.metric_mm,
                sample: f,
            });
    }
    let mut grouped: Vec<GroupBucket<'_>> = buckets.into_values().collect();
    grouped.sort_by(|a, b| {
        kind_priority(a.kind)
            .cmp(&kind_priority(b.kind))
            .then_with(|| b.worst_mm.total_cmp(&a.worst_mm))
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.norm_a.cmp(&b.norm_a))
            .then_with(|| a.norm_b.cmp(&b.norm_b))
    });
    for (idx, g) in grouped.iter().take(30).enumerate() {
        let count_prefix = if g.count > 1 {
            format!("{} x ", g.count)
        } else {
            String::new()
        };
        if !write_stdout_line(&format!(
            "  {:2}. [{:?}/{:?}] {}{} <-> {} (worst {:.2} mm @ [{:.3}, {:.3}, {:.3}])",
            idx + 1,
            g.severity,
            g.kind,
            count_prefix,
            g.norm_a,
            g.norm_b,
            g.worst_mm,
            g.sample.point[0],
            g.sample.point[1],
            g.sample.point[2],
        ))? {
            return Ok(());
        }
    }
    if grouped.len() > 30 {
        let _ = write_stdout_line(&format!(
            "  ... +{} more finding groups (use --raw or --json for full list)",
            grouped.len() - 30
        ))?;
    }
    let total_reported = report.overlaps + report.floating + report.near_miss_gaps;
    if report.findings.len() < total_reported {
        let _ = write_stdout_line(&format!(
            "  (grouped from top {} of {} total findings)",
            report.findings.len(),
            total_reported
        ))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Render {
            source,
            out,
            screen,
            width,
            height,
            mode,
            pass,
            pathtrace,
            spp,
            bounces,
            clamp,
            no_denoise,
            no_bloom,
            camera,
            time,
            az,
            el,
            ortho,
            verify,
            verify_json,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let pass_mode = match pass.as_deref() {
                Some(p) => Some(
                    PassMode::from_name(p).ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown pass '{p}' (expected albedo|normal|direct|shadow|indirect|final)"
                        )
                    })?,
                ),
                None => None,
            };
            let mut compiler = make_compiler(&source);
            let mut world = compiler.compile(&project, &scr, time)?;
            if no_bloom {
                world.response.bloom = 0.0;
            }
            let view = resolve_view(&world, camera.as_deref(), az, el, ortho)?;
            let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
            if let Some(p) = out.parent() {
                if !p.as_os_str().is_empty() {
                    std::fs::create_dir_all(p)?;
                }
            }
            if pathtrace {
                let pmode = pass_mode.unwrap_or(PassMode::Final);
                let space = world.build_space();
                let renderer = WgpuRenderer::new(64, 64)?;
                let pt = PathTracer::new(&renderer.ctx);
                let cfg = PathTraceConfig {
                    cuts,
                    pass: pmode,
                    radiance_clamp: clamp,
                    denoise: !no_denoise,
                    ..Default::default()
                };
                let (img, pt_ms) = pt.render_with_config(
                    &renderer.ctx,
                    &world,
                    &space,
                    view,
                    width,
                    height,
                    spp,
                    bounces,
                    cfg,
                )?;
                img.save(&out)?;
                let _ = write_stdout_line(&format!(
                    "Path-traced {} ({}x{}, pass={}, {} spp, {} bounces, clamp={:.1}, denoise={}, t={:.2}s) -> {} | parts={}, tris={}, compile={:.1}ms, pt={:.1}ms, adapter={}",
                    scr,
                    width,
                    height,
                    pmode.name(),
                    spp,
                    bounces,
                    clamp,
                    !no_denoise,
                    time,
                    out.display(),
                    world.instances.len(),
                    world.triangle_count,
                    world.stats.compile_ms,
                    pt_ms,
                    renderer.ctx.adapter_name
                ))?;
            } else {
                let rmode = if let Some(pm) = pass_mode {
                    pm.to_render_mode()
                } else {
                    RenderMode::from_name(&mode)
                        .ok_or_else(|| anyhow::anyhow!("unknown render mode '{mode}'"))?
                };
                let mut renderer = WgpuRenderer::new(width, height)?;
                let (img, gpu_ms) = renderer.render(&world, view, cuts, rmode)?;
                img.save(&out)?;
                let _ = write_stdout_line(&format!(
                    "Rendered {} ({}x{}, mode={}, t={:.2}s) -> {} | parts={}, tris={}, compile={:.1}ms, gpu={:.1}ms, adapter={}",
                    scr,
                    width,
                    height,
                    rmode.name(),
                    time,
                    out.display(),
                    world.instances.len(),
                    world.triangle_count,
                    world.stats.compile_ms,
                    gpu_ms,
                    renderer.ctx.adapter_name
                ))?;
            }
            if verify || verify_json.is_some() {
                let cfg = world.verify_config.clone().unwrap_or_default();
                let report = world.verify(&cfg);
                if verify {
                    print_verify_report(&source, &scr, false, false, &world, &report)?;
                }
                if let Some(vpath) = verify_json {
                    if let Some(parent) = vpath.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    let json_val = verify_report_json(&source, &scr, false, &world, &report);
                    std::fs::write(&vpath, serde_json::to_string_pretty(&json_val)?)?;
                    let _ = write_stdout_line(&format!(
                        "Verify JSON -> {} (overlaps={}, floating={}, near_miss_gaps={})",
                        vpath.display(),
                        report.overlaps,
                        report.floating,
                        report.near_miss_gaps
                    ))?;
                }
            }
        }
        Commands::Sheet {
            source,
            out,
            screen,
            size,
            mode,
            focus,
            no_bloom,
            time,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let rmode = RenderMode::from_name(&mode)
                .ok_or_else(|| anyhow::anyhow!("unknown render mode '{mode}'"))?;
            let mut compiler = make_compiler(&source);
            let mut world = compiler.compile(&project, &scr, time)?;
            if no_bloom {
                world.response.bloom = 0.0;
            }
            let focus_bounds = if let Some(ref prefix) = focus {
                match world.bounds_for_prefix(prefix) {
                    Some(bb) => bb,
                    None => {
                        let avail: Vec<String> = top_level_group_counts(&world)
                            .into_iter()
                            .take(12)
                            .map(|(k, _)| k)
                            .collect();
                        bail!(
                            "--focus '{}' matched no instances (top-level groups: {})",
                            prefix,
                            avail.join(", ")
                        );
                    }
                }
            } else {
                world.bounds
            };
            let mut renderer = WgpuRenderer::new(size, size)?;
            let (img, gpu_ms) = renderer.render_sheet_bounds(
                &world,
                focus_bounds,
                (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)),
                rmode,
            )?;
            if let Some(p) = out.parent() {
                if !p.as_os_str().is_empty() {
                    std::fs::create_dir_all(p)?;
                }
            }
            img.save(&out)?;
            let focus_note = focus
                .as_deref()
                .map(|f| format!(", focus={f}"))
                .unwrap_or_default();
            let _ = write_stdout_line(&format!(
                "Rendered 2x2 sheet {} ({}x{}{}) -> {} | tris={}, compile={:.1}ms, gpu={:.1}ms",
                scr,
                img.width(),
                img.height(),
                focus_note,
                out.display(),
                world.triangle_count,
                world.stats.compile_ms,
                gpu_ms
            ))?;
        }
        Commands::Pathtrace {
            source,
            out,
            screen,
            width,
            height,
            spp,
            bounces,
            clamp,
            no_denoise,
            camera,
            pass,
            time,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let pmode = PassMode::from_name(&pass).ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown pass '{pass}' (expected albedo|normal|direct|shadow|indirect|final)"
                )
            })?;
            let mut compiler = make_compiler(&source);
            let world = compiler.compile(&project, &scr, time)?;
            let space = world.build_space();
            let renderer = WgpuRenderer::new(64, 64)?;
            let pt = PathTracer::new(&renderer.ctx);
            let view = resolve_view(&world, camera.as_deref(), None, None, false)?;
            let cfg = PathTraceConfig {
                cuts: (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)),
                pass: pmode,
                radiance_clamp: clamp,
                denoise: !no_denoise,
                ..Default::default()
            };
            let (img, pt_ms) = pt.render_with_config(
                &renderer.ctx,
                &world,
                &space,
                view,
                width,
                height,
                spp,
                bounces,
                cfg,
            )?;
            if let Some(p) = out.parent() {
                if !p.as_os_str().is_empty() {
                    std::fs::create_dir_all(p)?;
                }
            }
            img.save(&out)?;
            let _ = write_stdout_line(&format!(
                "Path-traced {} ({}x{}, pass={}, {} spp, {} bounces, clamp={:.1}, denoise={}) -> {} | tris={}, pt={:.1}ms, adapter={}",
                scr,
                width,
                height,
                pmode.name(),
                spp,
                bounces,
                clamp,
                !no_denoise,
                out.display(),
                world.triangle_count,
                pt_ms,
                renderer.ctx.adapter_name
            ))?;
        }
        Commands::Turntable {
            source,
            out_dir,
            screen,
            frames,
            size,
            el,
            mode,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let rmode = RenderMode::from_name(&mode)
                .ok_or_else(|| anyhow::anyhow!("unknown render mode '{mode}'"))?;
            let mut compiler = make_compiler(&source);
            let world = compiler.compile(&project, &scr, 0.0)?;
            let mut renderer = WgpuRenderer::new(size, size)?;
            std::fs::create_dir_all(&out_dir)?;
            let (imgs, ms) =
                renderer.render_turntable(&world, frames, el, (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)), rmode)?;
            for (i, img) in imgs.iter().enumerate() {
                img.save(out_dir.join(format!("frame_{i:03}.png")))?;
            }
            let _ = write_stdout_line(&format!(
                "Turntable {} ({} frames @ {}x{}) -> {} | total_gpu={:.1}ms ({:.1}ms/frame)",
                scr,
                imgs.len(),
                size,
                size,
                out_dir.display(),
                ms,
                ms / imgs.len().max(1) as f64
            ))?;
        }
        Commands::Play {
            source,
            out_dir,
            screen,
            t0,
            t1,
            frames,
            size,
            mode,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let rmode = RenderMode::from_name(&mode)
                .ok_or_else(|| anyhow::anyhow!("unknown render mode '{mode}'"))?;
            let mut compiler = make_compiler(&source);
            let first = compiler.compile(&project, &scr, t0)?;
            let end_t = t1.unwrap_or(first.timeline.duration);
            let mut renderer = WgpuRenderer::new(size, size)?;
            std::fs::create_dir_all(&out_dir)?;
            let n = frames.clamp(2, 120);
            let t_start = Instant::now();
            for i in 0..n {
                let frac = i as f32 / (n - 1).max(1) as f32;
                let t = t0 + (end_t - t0) * frac;
                let w = compiler.compile(&project, &scr, t)?;
                let view = resolve_view(&w, None, None, None, false)?;
                let (img, _) = renderer.render(&w, view, (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)), rmode)?;
                img.save(out_dir.join(format!("t_{i:03}_{:.3}s.png", t)))?;
            }
            let _ = write_stdout_line(&format!(
                "Rendered 4D clip {} ({} frames, t=[{:.2}s, {:.2}s]) -> {} in {:.1}ms",
                scr,
                n,
                t0,
                end_t,
                out_dir.display(),
                t_start.elapsed().as_secs_f64() * 1000.0
            ))?;
        }
        Commands::Export {
            source,
            out,
            screen,
            time,
            format,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let mut compiler = make_compiler(&source);
            let world = compiler.compile(&project, &scr, time)?;
            let fmt = format.unwrap_or_else(|| {
                out.extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("glb")
                    .to_lowercase()
            });
            if let Some(p) = out.parent() {
                if !p.as_os_str().is_empty() {
                    std::fs::create_dir_all(p)?;
                }
            }
            let bytes = match fmt.as_str() {
                "glb" | "gltf" => export_glb(&world, &out)?,
                "usda" | "usd" => export_usda(&world, &out)?,
                "html" | "htm" => export_html(&world, &scr, &out)?,
                other => bail!("unsupported export format '{other}' (use glb, usda, or html)"),
            };
            let _ = write_stdout_line(&format!(
                "Exported {} ({}) -> {} ({} bytes, {} parts, {} tris)",
                scr,
                fmt,
                out.display(),
                bytes,
                world.instances.len(),
                world.triangle_count
            ))?;
        }
        Commands::Query {
            source,
            screen,
            path,
            time,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let mut compiler = make_compiler(&source);
            let world = compiler.compile(&project, &scr, time)?;
            let space = world.build_space();
            let _ = write_stdout_line(&space.measure(&path)?)?;
        }
        Commands::Check {
            source,
            screen,
            time,
            json,
            raw,
            strict,
            tol_mm,
            gap_mm,
            check_internal,
            max_findings,
            full_compile,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let mut compiler = make_compiler(&source);
            let compile_opts = if full_compile {
                studio_ir::CompileOptions::full()
            } else {
                studio_ir::CompileOptions::geometry_only()
            };
            let world = compiler.compile_with_options(&project, &scr, time, compile_opts)?;
            let mut cfg = world.verify_config.clone().unwrap_or_default();
            if let Some(t) = tol_mm {
                cfg.tol_mm = t;
            }
            if let Some(g) = gap_mm {
                cfg.gap_mm = g;
            }
            if check_internal {
                cfg.ignore_same_parent = false;
                cfg.ignore_scatter_overlaps = false;
            }
            cfg.max_findings = max_findings;
            let report = world.verify(&cfg);
            if json {
                let out = verify_report_json(&source, &scr, !full_compile, &world, &report);
                let _ = write_stdout_line(&serde_json::to_string_pretty(&out)?)?;
            } else {
                print_verify_report(&source, &scr, !full_compile, raw, &world, &report)?;
            }
            if strict && (report.overlaps > 0 || report.floating > 0) {
                std::process::exit(1);
            }
        }
        Commands::Bench {
            source,
            screen,
            size,
        } => {
            let (project, scr) = load_project(&source, screen)?;
            let mut compiler = make_compiler(&source);
            let cold = compiler.compile(&project, &scr, 0.0)?;
            let warm_same = compiler.compile(&project, &scr, 0.0)?;
            let warm_t = compiler.compile(&project, &scr, 1.25)?;
            let mut renderer = WgpuRenderer::new(size, size)?;
            let view = resolve_view(&cold, None, None, None, false)?;
            let (_, gpu_cold_ms) = renderer.render(&cold, view, (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)), RenderMode::Lit)?;
            let (_, gpu_warm_ms) = renderer.render(&warm_same, view, (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)), RenderMode::Lit)?;
            let report = serde_json::json!({
                "screen": scr,
                "adapter": renderer.ctx.adapter_name,
                "parts": cold.instances.len(),
                "unique_meshes": cold.meshes.len(),
                "triangles": cold.triangle_count,
                "cold_compile_ms": cold.stats.compile_ms,
                "warm_compile_ms": warm_same.stats.compile_ms,
                "warm_time_scrub_ms": warm_t.stats.compile_ms,
                "mesh_cache_hits_warm": warm_same.stats.mesh_cache_hits,
                "mesh_cache_misses_warm": warm_same.stats.mesh_cache_misses,
                "gpu_first_frame_ms": gpu_cold_ms,
                "gpu_cached_view_ms": gpu_warm_ms,
            });
            let _ = write_stdout_line(&serde_json::to_string_pretty(&report)?)?;
        }
    }
    Ok(())
}
