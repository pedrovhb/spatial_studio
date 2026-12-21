use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use studio_canvas2d::{load_image_texture, render_texture_with_ctx, Texture2d};
use studio_geom::bvh::{Aabb, Bvh, BvhTri};
use studio_geom::mesh::{bake_ao_and_curvature, Mesh, Vertex};
use studio_geom::primitives::{
    catmull_rom_path, catmull_rom_path_with_radii, circle_profile, ellipse_profile, endpoint_frame,
    make_ball, make_band, make_box, make_branch_tree, make_catenary, make_convex_hull, make_cyl,
    make_cutout_mesh, make_disc, make_extrude, make_lathe, make_relief_mesh, make_ring, make_shell,
    make_shell_split, sweep_profile_along_path,
};
use studio_geom::scatter::{drape_cloth, scatter_on_mesh, ScatterSample};
use studio_geom::sdf::{polygonize_sdf, NoiseKind, SdfNode};
use studio_geom::subd::{build_subd_loft_cage, mirror_cage, subdivide_catmull_clark, ControlCage};
use studio_lang::wgsl::{emit_wgsl_expr, hex_to_linear_rgb, WgslEmitCtx, WgslType};
use studio_lang::{
    eval_expr, parse_expr, parse_fn_decl, parse_program, EvalContext, Project, Statement, Value,
};

use crate::query::CameraSpec;
use crate::{
    CompiledWorld, EnvMapHdr, InstanceIr, IrError, LightIr, MaterialIr, Result, SkyIr, TimelineIr,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileStats {
    pub compile_ms: f64,
    pub mesh_cache_hits: usize,
    pub mesh_cache_misses: usize,
    pub tex_cache_hits: usize,
    pub tex_cache_misses: usize,
    pub unique_meshes: usize,
    pub total_instances: usize,
    pub total_triangles: usize,
}

/// Persistent incremental DAG compiler.
/// Keeps content-addressed caches for parsed ASTs, 2D canvas/image textures, HDRI envmaps,
/// built + AO/curvature-baked meshes, and deterministic scatter placement lists.
pub struct SceneCompiler {
    ast_cache: HashMap<String, (String, Statement)>,
    tex_cache: HashMap<String, Arc<Texture2d>>,
    envmap_cache: HashMap<String, Arc<EnvMapHdr>>,
    mesh_cache: HashMap<String, Arc<Mesh>>,
    scatter_cache: HashMap<String, Vec<ScatterSample>>,
    pub bake_ao_rays: usize,
    pub base_dir: Option<PathBuf>,
}

impl Default for SceneCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneCompiler {
    pub fn new() -> Self {
        Self {
            ast_cache: HashMap::new(),
            tex_cache: HashMap::new(),
            envmap_cache: HashMap::new(),
            mesh_cache: HashMap::new(),
            scatter_cache: HashMap::new(),
            bake_ao_rays: 12,
            base_dir: None,
        }
    }

    pub fn resolve_asset_path(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            return p.to_path_buf();
        }
        if let Some(ref base) = self.base_dir {
            let cand = base.join(p);
            if cand.exists() {
                return cand;
            }
        }
        p.to_path_buf()
    }

    fn load_envmap_cached(&mut self, raw_path: &str) -> Result<Arc<EnvMapHdr>> {
        let path = self.resolve_asset_path(raw_path);
        let meta_sig = file_meta_sig(&path)?;
        let key = format!("env:{}:{meta_sig}", path.display());
        if let Some(hit) = self.envmap_cache.get(&key) {
            return Ok(Arc::clone(hit));
        }
        let env = Arc::new(load_envmap_file(&path)?);
        self.envmap_cache.insert(key, Arc::clone(&env));
        Ok(env)
    }

    pub fn compile(&mut self, project: &Project, screen: &str, time: f32) -> Result<CompiledWorld> {
        let t0 = Instant::now();
        let mut stats = CompileStats::default();

        // 1. Incrementally parse only definitions whose source text changed
        let mut defs: BTreeMap<String, Statement> = BTreeMap::new();
        for (name, src) in &project.sources {
            let hash = blake3::hash(src.as_bytes()).to_hex().to_string();
            if let Some((cached_hash, cached_stmt)) = self.ast_cache.get(name) {
                if cached_hash == &hash {
                    defs.insert(name.clone(), cached_stmt.clone());
                    continue;
                }
            }
            let parsed = parse_program(src)?;
            let top = parsed
                .into_iter()
                .next()
                .ok_or_else(|| IrError::Compile(format!("empty definition '{name}'")))?;
            self.ast_cache.insert(name.clone(), (hash, top.stmt.clone()));
            defs.insert(name.clone(), top.stmt);
        }

        if !defs.contains_key(screen) {
            return Err(IrError::Compile(format!("unknown target screen '{screen}'")));
        }

        // 1.5 Evaluate top-level `const` / `let` constants and `fn` pure helper functions
        let mut base_env = EvalContext::default();
        let mut globals_hasher = blake3::Hasher::new();
        for name in &project.order {
            if let Some(stmt) = defs.get(name) {
                match stmt.op.as_str() {
                    "const" | "let" => {
                        let (var, rhs) = parse_let_or_assign_rhs(&stmt.words)?;
                        let v = eval_expr(&parse_expr(&rhs)?, &base_env)?;
                        base_env.set(var, v);
                        globals_hasher.update(project.sources[name].as_bytes());
                    }
                    "fn" => {
                        let (fname, ufn) = parse_fn_decl(&stmt.words)?;
                        base_env.set_fn(fname, ufn);
                        globals_hasher.update(project.sources[name].as_bytes());
                    }
                    _ => {}
                }
            }
        }
        let globals_hash = globals_hasher.finalize().to_hex().to_string();

        // 2. Compile 2D textures (`tex` procedural blocks or external `image` / `tex name "path"`)
        let mut textures: Vec<Arc<Texture2d>> = Vec::new();
        let mut tex_map: HashMap<String, u32> = HashMap::new();
        for name in &project.order {
            if let Some(stmt) = defs.get(name) {
                if stmt.op == "tex" || stmt.op == "image" {
                    let is_external = stmt.op == "image" || stmt.block.is_none();
                    let tex = if is_external {
                        let (raw_path, crop, is_linear, max_size) =
                            parse_image_tex_stmt(stmt, &base_env)?;
                        let resolved = self.resolve_asset_path(&raw_path);
                        let sig = file_meta_sig(&resolved)?;
                        let key = blake3::hash(
                            format!(
                                "img:{name}:{}:{sig}:{crop:?}:{is_linear}:{max_size:?}",
                                resolved.display()
                            )
                            .as_bytes(),
                        )
                        .to_hex()
                        .to_string();
                        if let Some(hit) = self.tex_cache.get(&key) {
                            stats.tex_cache_hits += 1;
                            Arc::clone(hit)
                        } else {
                            stats.tex_cache_misses += 1;
                            let loaded = Arc::new(load_image_texture(
                                name.clone(),
                                &resolved,
                                crop,
                                is_linear,
                                max_size,
                            )?);
                            self.tex_cache.insert(key, Arc::clone(&loaded));
                            loaded
                        }
                    } else {
                        let src = &project.sources[name];
                        let key = blake3::hash(format!("{globals_hash}:{src}").as_bytes())
                            .to_hex()
                            .to_string();
                        if let Some(hit) = self.tex_cache.get(&key) {
                            stats.tex_cache_hits += 1;
                            Arc::clone(hit)
                        } else {
                            stats.tex_cache_misses += 1;
                            let rendered = Arc::new(render_texture_with_ctx(stmt, &base_env)?);
                            self.tex_cache.insert(key, Arc::clone(&rendered));
                            rendered
                        }
                    };
                    let id = textures.len() as u32;
                    tex_map.insert(name.clone(), id);
                    textures.push(tex);
                }
            }
        }

        // 3. Compile materials (`mat`)
        let mut materials: Vec<MaterialIr> = Vec::new();
        let mut mat_map: HashMap<String, u32> = HashMap::new();
        for name in &project.order {
            if let Some(stmt) = defs.get(name) {
                if stmt.op == "mat" {
                    let id = materials.len() as u32;
                    let mat = compile_material(id, name, stmt, &tex_map, &base_env)?;
                    mat_map.insert(name.clone(), id);
                    materials.push(mat);
                }
            }
        }

        // 4. Expand target screen (or `mat` preview sphere / `tex` preview quad)
        let mut meshes: Vec<Arc<Mesh>> = Vec::new();
        let mut mesh_id_map: HashMap<usize, u32> = HashMap::new();
        let mut instances: Vec<InstanceIr> = Vec::new();
        let mut lights: Vec<LightIr> = Vec::new();
        let mut camera: Option<CameraSpec> = None;
        let mut sky = SkyIr::default();
        let mut timeline = TimelineIr::default();

        let target_stmt = defs[screen].clone();
        if target_stmt.op == "mat" {
            sky.studio_ibl = true;
            let mat_id = mat_map[screen];
            let sphere = self.get_or_build_mesh("preview_mat_sphere", &mut stats, || {
                make_ball(0.25, 0.25, 0.25, 48)
            })?;
            let mid = register_mesh(&mut meshes, &mut mesh_id_map, &sphere);
            instances.push(InstanceIr {
                mesh_id: mid,
                world_bounds: sphere.bounds,
                mesh: sphere,
                matrix: Mat4::IDENTITY,
                material_id: mat_id,
                path: "preview:1".into(),
                include_in_bounds: true,
            });
        } else if target_stmt.op == "tex" || target_stmt.op == "image" {
            sky.studio_ibl = true;
            let tid = tex_map[screen];
            let mat_id = materials.len() as u32;
            let mut mat = MaterialIr::solid_color(mat_id, format!("__tex_{screen}"), [1.0, 1.0, 1.0]);
            mat.rough = 0.85;
            mat.primary_tex = Some(tid);
            mat.wgsl_body = format!("  out.color = sampleTex({tid}u, in_uv).rgb;\n");
            materials.push(mat);
            let tex_ref = &textures[tid as usize];
            let aspect = (tex_ref.width as f32 / tex_ref.height.max(1) as f32).clamp(0.15, 6.0);
            let qw = 0.5 * aspect.min(1.5);
            let qh = qw / aspect;
            let quad_key = format!("preview_tex_quad:{qw:.4}:{qh:.4}");
            let quad = self.get_or_build_mesh(&quad_key, &mut stats, || {
                make_box(qw, qh, 0.02, 0.0, 2, 50.0)
            })?;
            let mid = register_mesh(&mut meshes, &mut mesh_id_map, &quad);
            instances.push(InstanceIr {
                mesh_id: mid,
                world_bounds: quad.bounds,
                mesh: quad,
                matrix: Mat4::IDENTITY,
                material_id: mat_id,
                path: "tex_quad:1".into(),
                include_in_bounds: true,
            });
        } else {
            if screen != "scene" {
                sky.studio_ibl = true;
            }
            let mut env = base_env.clone();
            env.set("t", Value::Num(time as f64));
            for m_name in mat_map.keys() {
                env.set(m_name.clone(), Value::Str(m_name.clone()));
            }
            for t_name in tex_map.keys() {
                env.set(t_name.clone(), Value::Str(t_name.clone()));
            }

            let mut state = ExpandState {
                compiler: self,
                defs: &defs,
                materials: &mut materials,
                mat_map: &mut mat_map,
                tex_map: &tex_map,
                textures: &textures,
                meshes: &mut meshes,
                mesh_id_map: &mut mesh_id_map,
                instances: &mut instances,
                lights: &mut lights,
                camera: &mut camera,
                sky: &mut sky,
                timeline: &mut timeline,
                stats: &mut stats,
                stack: Vec::new(),
                work: 0,
                include_in_bounds: true,
            };
            state.expand_def(screen, &BTreeMap::new(), Mat4::IDENTITY, "", &env)?;
        }

        if instances.is_empty() {
            return Err(IrError::Compile(format!("'{screen}' produced no geometry")));
        }

        let envmap = if let Some(ref ep) = sky.envmap_path {
            Some(self.load_envmap_cached(ep)?)
        } else {
            None
        };

        let mut bounds = Aabb::empty();
        let mut all_bounds = Aabb::empty();
        let mut any_bounded = false;
        let mut tri_count = 0usize;
        for inst in &instances {
            if inst.include_in_bounds {
                bounds.expand_aabb(inst.world_bounds);
                any_bounded = true;
            }
            all_bounds.expand_aabb(inst.world_bounds);
            tri_count += inst.mesh.tri_count();
        }
        if !any_bounded {
            bounds = all_bounds;
        }

        stats.compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        stats.unique_meshes = meshes.len();
        stats.total_instances = instances.len();
        stats.total_triangles = tri_count;

        let mut ir_hasher = blake3::Hasher::new();
        ir_hasher.update(screen.as_bytes());
        ir_hasher.update(&time.to_le_bytes());
        for (k, v) in &project.sources {
            ir_hasher.update(k.as_bytes());
            ir_hasher.update(v.as_bytes());
        }
        if let Some(ref em) = envmap {
            ir_hasher.update(em.content_hash.as_bytes());
        }
        let ir_hash = ir_hasher.finalize().to_hex().to_string();

        Ok(CompiledWorld {
            screen: screen.to_string(),
            time,
            meshes,
            materials,
            textures,
            envmap,
            instances,
            lights,
            camera,
            sky,
            timeline,
            bounds,
            triangle_count: tri_count,
            stats,
            ir_hash,
        })
    }

    fn get_or_build_mesh<F>(&mut self, key: &str, stats: &mut CompileStats, f: F) -> Result<Arc<Mesh>>
    where
        F: FnOnce() -> studio_geom::Result<Mesh>,
    {
        if let Some(hit) = self.mesh_cache.get(key) {
            stats.mesh_cache_hits += 1;
            return Ok(Arc::clone(hit));
        }
        stats.mesh_cache_misses += 1;
        let mut mesh = f()?;
        bake_ao_and_curvature(&mut mesh, self.bake_ao_rays);
        let arc = Arc::new(mesh);
        self.mesh_cache.insert(key.to_string(), Arc::clone(&arc));
        Ok(arc)
    }
}

fn register_mesh(
    meshes: &mut Vec<Arc<Mesh>>,
    mesh_id_map: &mut HashMap<usize, u32>,
    mesh: &Arc<Mesh>,
) -> u32 {
    let ptr = Arc::as_ptr(mesh) as usize;
    if let Some(&id) = mesh_id_map.get(&ptr) {
        return id;
    }
    let id = meshes.len() as u32;
    meshes.push(Arc::clone(mesh));
    mesh_id_map.insert(ptr, id);
    id
}

fn compile_material(
    id: u32,
    name: &str,
    stmt: &Statement,
    tex_map: &HashMap<String, u32>,
    base_env: &EvalContext,
) -> Result<MaterialIr> {
    let (args, opts) = stmt.split_fields();
    let mut mat = MaterialIr::solid_color(id, name.to_string(), [0.7, 0.7, 0.7]);
    let mut wgsl_lines = Vec::new();
    let mut deform_lines = Vec::new();
    let mut has_deform = false;
    let mut emit_ctx = WgslEmitCtx {
        locals: HashMap::new(),
        textures: tex_map.clone(),
        consts: base_env.vars.clone(),
        fns: base_env.fns.clone(),
    };
    let mut deform_emit_ctx = WgslEmitCtx {
        locals: HashMap::new(),
        textures: HashMap::new(),
        consts: base_env.vars.clone(),
        fns: base_env.fns.clone(),
    };

    // 1-line shorthand compatibility: `mat name #base [#second mask] [rough=.. metal=.. coat=.. trans=.. ior=.. sss=.. emit=.. alpha=.. bump=..]`
    if args.len() >= 2 {
        let c_val = eval_expr(&parse_expr(args[1])?, base_env)?;
        mat.base_color = hex_to_linear_rgb(c_val.as_str()?).map_err(studio_lang::LangError::from)?;
    }
    if args.len() == 4 {
        let s_val = eval_expr(&parse_expr(args[2])?, base_env)?;
        let sec = hex_to_linear_rgb(s_val.as_str()?).map_err(studio_lang::LangError::from)?;
        let mask_ast = parse_expr(args[3])?;
        let (mask_wgsl, mask_ty) = emit_wgsl_expr(&mask_ast, &emit_ctx)
            .map_err(|e| annotate_err(studio_lang::LangError::from(e).into(), &format!("mat {name}"), stmt.span.line))?;
        if mask_ty != WgslType::F32 {
            return Err(IrError::Compile(format!(
                "in 'mat {name}' line {}: shorthand mask expression must evaluate to scalar f32, got color/vec3",
                stmt.span.line
            )));
        }
        wgsl_lines.push(format!("  let l_mask = clamp({mask_wgsl}, 0.0, 1.0);"));
        wgsl_lines.push(format!(
            "  out.color = mix(out.color, vec3f({:.6},{:.6},{:.6}), l_mask);",
            sec[0], sec[1], sec[2]
        ));
        wgsl_lines.push("  out.bump = l_mask;".into());
    }
    for (k, v) in &opts {
        let num = eval_expr(&parse_expr(v)?, base_env)?.as_num()? as f32;
        match *k {
            "rough" => mat.rough = num.clamp(0.02, 1.0),
            "metal" => mat.metal = num.clamp(0.0, 1.0),
            "emit" => mat.emit = num.clamp(0.0, 50.0),
            "alpha" => mat.alpha = num.clamp(0.01, 1.0),
            "coat" => mat.coat = num.clamp(0.0, 1.0),
            "coat_rough" => mat.coat_rough = num.clamp(0.02, 1.0),
            "trans" => mat.trans = num.clamp(0.0, 1.0),
            "ior" => mat.ior = num.clamp(1.0, 2.6),
            "sss" => mat.sss = num.clamp(0.0, 1.0),
            "bump" => mat.bump_scale = num,
            "normal_strength" => mat.normal_strength = num.clamp(0.0, 4.0),
            "alpha_cut" => {
                mat.alpha_cut = num.clamp(0.0, 1.0);
                if mat.alpha_cut > 0.0 {
                    mat.has_alpha_cut = true;
                }
            }
            other => return Err(IrError::Compile(format!("mat '{name}': unknown option '{other}'"))),
        }
    }

    // Block form: `mat name { let ...; color = ...; rough = ...; metal = ...; bump = ...; coat = ...; trans = ...; ior = ...; sss = ...; emit = ...; emit_color = ...; alpha = ...; deform = ...; }`
    if let Some(block) = &stmt.block {
        let mut block_hex_colors: Vec<[f32; 3]> = Vec::new();
        let mut color_was_const = false;
        for s in &block.statements {
            if s.op == "let" {
                // `let var expr` or `let var = expr`
                let (var, expr_str) = parse_let_or_assign_rhs(&s.words)
                    .map_err(|e| annotate_err(e, &format!("mat {name}"), s.span.line))?;
                let ast = parse_expr(&expr_str)
                    .map_err(|e| annotate_err(e.into(), &format!("mat {name}"), s.span.line))?;
                collect_hex_colors(&ast, base_env, &mut block_hex_colors);
                if mat.primary_tex.is_none() {
                    if let Some(tid) = find_first_sample_tex(&ast, tex_map) {
                        mat.primary_tex = Some(tid);
                    }
                }
                let (w, ty) = emit_wgsl_expr(&ast, &emit_ctx)
                    .map_err(|e| annotate_err(studio_lang::LangError::from(e).into(), &format!("mat {name}"), s.span.line))?;
                emit_ctx.locals.insert(var.clone(), ty);
                wgsl_lines.push(format!("  let l_{var} = {w};"));
                // Also expose texture-free locals to vertex `deform` expressions
                if let Ok((dw, dty)) = emit_wgsl_expr(&ast, &deform_emit_ctx) {
                    deform_lines.push(format!("  let l_{var} = {dw};"));
                    deform_emit_ctx.locals.insert(var, dty);
                }
                continue;
            }
            // Channel assignment: `color = expr` or `color expr` or `color=expr`
            let (chan, expr_str) = if let Some((k, v)) = split_inline_assign(&s.op) {
                (k.to_string(), v.to_string())
            } else if s.words.first().map(|w| w.as_str()) == Some("=") && s.words.len() >= 2 {
                (s.op.clone(), s.words[1..].join(" "))
            } else if !s.words.is_empty() {
                (s.op.clone(), s.words.join(" "))
            } else {
                return Err(IrError::Compile(format!(
                    "in 'mat {name}' line {}: expected channel assignment",
                    s.span.line
                )));
            };
            let ast = parse_expr(&expr_str)
                .map_err(|e| annotate_err(e.into(), &format!("mat {name}"), s.span.line))?;

            // Vertex deformation channels are evaluated in the vertex shader (`evalDeform`)
            if matches!(chan.as_str(), "deform" | "deform_x" | "deform_y" | "deform_z") {
                let (dw, dty) = emit_wgsl_expr(&ast, &deform_emit_ctx).map_err(|e| {
                    let hint = if expr_str.contains("sample(") {
                        " (texture sample() is not supported inside vertex deform)"
                    } else {
                        ""
                    };
                    IrError::Compile(format!(
                        "in 'mat {name}' line {}: {e}{hint}",
                        s.span.line
                    ))
                })?;
                match chan.as_str() {
                    "deform" => match dty {
                        WgslType::F32 => deform_lines.push(format!("  d_out += in_normal * ({dw});")),
                        WgslType::Vec3 => deform_lines.push(format!("  d_out += {dw};")),
                    },
                    "deform_x" => {
                        if dty != WgslType::F32 {
                            return Err(IrError::Compile(format!(
                                "in 'mat {name}' line {}: channel 'deform_x' expects scalar f32, got vec3/color",
                                s.span.line
                            )));
                        }
                        deform_lines.push(format!("  d_out.x += {dw};"));
                    }
                    "deform_y" => {
                        if dty != WgslType::F32 {
                            return Err(IrError::Compile(format!(
                                "in 'mat {name}' line {}: channel 'deform_y' expects scalar f32, got vec3/color",
                                s.span.line
                            )));
                        }
                        deform_lines.push(format!("  d_out.y += {dw};"));
                    }
                    "deform_z" => {
                        if dty != WgslType::F32 {
                            return Err(IrError::Compile(format!(
                                "in 'mat {name}' line {}: channel 'deform_z' expects scalar f32, got vec3/color",
                                s.span.line
                            )));
                        }
                        deform_lines.push(format!("  d_out.z += {dw};"));
                    }
                    _ => unreachable!(),
                }
                has_deform = true;
                continue;
            }

            // Track primary texture if `sample(tex, ...)` appears in `color`
            if chan == "color" {
                if let Some(tid) = find_first_sample_tex(&ast, tex_map) {
                    mat.primary_tex = Some(tid);
                }
                let mut color_hex = Vec::new();
                collect_hex_colors(&ast, base_env, &mut color_hex);
                if !color_hex.is_empty() {
                    block_hex_colors.extend_from_slice(&color_hex);
                }
            }
            // Also extract constant fallback values when expression has no shader-only vars
            if let Ok(val) = eval_expr(&ast, base_env) {
                match (chan.as_str(), val) {
                    ("color", Value::Str(hex)) => {
                        if let Ok(rgb) = hex_to_linear_rgb(&hex) {
                            mat.base_color = rgb;
                            color_was_const = true;
                        }
                    }
                    ("rough", Value::Num(n)) => mat.rough = (n as f32).clamp(0.02, 1.0),
                    ("metal", Value::Num(n)) => mat.metal = (n as f32).clamp(0.0, 1.0),
                    ("emit", Value::Num(n)) => mat.emit = (n as f32).clamp(0.0, 50.0),
                    ("emit" | "emit_color", Value::Str(hex)) => {
                        if let Ok(rgb) = hex_to_linear_rgb(&hex) {
                            mat.emit_color = Some(rgb);
                            mat.emit = mat.emit.max(1.0);
                        }
                    }
                    ("alpha", Value::Num(n)) => mat.alpha = (n as f32).clamp(0.0, 1.0),
                    ("coat", Value::Num(n)) => mat.coat = (n as f32).clamp(0.0, 1.0),
                    ("coat_rough", Value::Num(n)) => mat.coat_rough = (n as f32).clamp(0.02, 1.0),
                    ("trans", Value::Num(n)) => mat.trans = (n as f32).clamp(0.0, 1.0),
                    ("ior", Value::Num(n)) => mat.ior = (n as f32).clamp(1.0, 2.6),
                    ("sss", Value::Num(n)) => mat.sss = (n as f32).clamp(0.0, 1.0),
                    ("bump_scale", Value::Num(n)) => mat.bump_scale = n as f32,
                    ("normal_strength", Value::Num(n)) => mat.normal_strength = (n as f32).clamp(0.0, 4.0),
                    ("alpha_cut", Value::Num(n)) => {
                        mat.alpha_cut = (n as f32).clamp(0.0, 1.0);
                        if mat.alpha_cut > 0.0 {
                            mat.has_alpha_cut = true;
                        }
                    }
                    _ => {}
                }
            } else if let Some(mid) = extract_clamp_midpoint(&ast, base_env) {
                match chan.as_str() {
                    "rough" => mat.rough = mid.clamp(0.02, 1.0),
                    "metal" => mat.metal = mid.clamp(0.0, 1.0),
                    _ => {}
                }
            }
            let (w, ty) = emit_wgsl_expr(&ast, &emit_ctx)
                .map_err(|e| annotate_err(studio_lang::LangError::from(e).into(), &format!("mat {name}"), s.span.line))?;
            let require_f32 = |ch: &str| -> Result<()> {
                if ty != WgslType::F32 {
                    Err(IrError::Compile(format!(
                        "in 'mat {name}' line {}: channel '{ch}' expects scalar f32, got color/vec3",
                        s.span.line
                    )))
                } else {
                    Ok(())
                }
            };
            match chan.as_str() {
                "color" => {
                    let expr_v3 = if ty == WgslType::Vec3 { w } else { format!("vec3f({w})") };
                    wgsl_lines.push(format!("  out.color = {expr_v3};"));
                }
                "rough" => {
                    require_f32("rough")?;
                    wgsl_lines.push(format!("  out.rough = clamp({w}, 0.02, 1.0);"));
                }
                "metal" => {
                    require_f32("metal")?;
                    wgsl_lines.push(format!("  out.metal = clamp({w}, 0.0, 1.0);"));
                }
                "emit" => match ty {
                    WgslType::F32 => {
                        wgsl_lines.push(format!("  out.emit = max(0.0, {w}); out.emit_has_color = 0.0;"));
                    }
                    WgslType::Vec3 => {
                        wgsl_lines.push(format!(
                            "  out.emit_color = max(vec3f(0.0), {w}); out.emit_has_color = 1.0;"
                        ));
                    }
                },
                "emit_color" => {
                    let expr_v3 = if ty == WgslType::Vec3 { w } else { format!("vec3f({w})") };
                    wgsl_lines.push(format!(
                        "  out.emit_color = max(vec3f(0.0), {expr_v3}); out.emit_has_color = 1.0;"
                    ));
                }
                "alpha" => {
                    require_f32("alpha")?;
                    wgsl_lines.push(format!("  out.alpha = clamp({w}, 0.0, 1.0);"));
                }
                "coat" => {
                    require_f32("coat")?;
                    wgsl_lines.push(format!("  out.coat = clamp({w}, 0.0, 1.0);"));
                }
                "coat_rough" => {
                    require_f32("coat_rough")?;
                    wgsl_lines.push(format!("  out.coat_rough = clamp({w}, 0.02, 1.0);"));
                }
                "trans" => {
                    require_f32("trans")?;
                    wgsl_lines.push(format!("  out.trans = clamp({w}, 0.0, 1.0);"));
                }
                "ior" => {
                    require_f32("ior")?;
                    wgsl_lines.push(format!("  out.ior = clamp({w}, 1.0, 2.6);"));
                }
                "sss" => {
                    require_f32("sss")?;
                    wgsl_lines.push(format!("  out.sss = clamp({w}, 0.0, 1.0);"));
                }
                "bump" => {
                    require_f32("bump")?;
                    wgsl_lines.push(format!("  out.bump = {w};"));
                    if mat.bump_scale == 0.0 {
                        mat.bump_scale = 0.015;
                    }
                }
                "bump_scale" => {
                    require_f32("bump_scale")?;
                    wgsl_lines.push(format!("  out.bump_scale = {w};"));
                }
                "normal_map" => {
                    let expr_v3 = if ty == WgslType::Vec3 { w } else { format!("vec3f({w})") };
                    wgsl_lines.push(format!(
                        "  out.normal_map = {expr_v3}; out.has_normal_map = 1.0;"
                    ));
                }
                "normal_strength" => {
                    require_f32("normal_strength")?;
                    wgsl_lines.push(format!("  out.normal_strength = clamp({w}, 0.0, 4.0);"));
                }
                "ao_mul" => {
                    require_f32("ao_mul")?;
                    wgsl_lines.push(format!("  out.ao_mul = clamp({w}, 0.0, 1.0);"));
                }
                "alpha_cut" => {
                    require_f32("alpha_cut")?;
                    mat.has_alpha_cut = true;
                    wgsl_lines.push(format!("  out.alpha_cut = clamp({w}, 0.0, 1.0);"));
                }
                other => {
                    return Err(IrError::Compile(format!(
                        "in 'mat {name}' line {}: unknown PBR channel '{other}'",
                        s.span.line
                    )))
                }
            }
        }
        if !color_was_const && mat.primary_tex.is_none() && !block_hex_colors.is_empty() {
            let n = block_hex_colors.len() as f32;
            let mut sum = [0.0f32; 3];
            for c in &block_hex_colors {
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
            }
            mat.base_color = [sum[0] / n, sum[1] / n, sum[2] / n];
        }
    }

    mat.wgsl_body = wgsl_lines.join("\n");
    if has_deform {
        deform_lines.push("  is_active = 1.0;".into());
        mat.deform_wgsl_body = deform_lines.join("\n");
    }
    mat.content_hash = blake3::hash(format!("{mat:?}").as_bytes()).to_hex().to_string();
    Ok(mat)
}

fn collect_hex_colors(expr: &studio_lang::Expr, base_env: &EvalContext, out: &mut Vec<[f32; 3]>) {
    use studio_lang::Expr;
    match expr {
        Expr::Color(s) => {
            if let Ok(rgb) = hex_to_linear_rgb(s) {
                out.push(rgb);
            }
        }
        Expr::Ident(id) => {
            if let Some(Value::Str(s)) = base_env.vars.get(id) {
                if let Ok(rgb) = hex_to_linear_rgb(s) {
                    out.push(rgb);
                }
            }
        }
        Expr::Call(_, args) => {
            for a in args {
                collect_hex_colors(a, base_env, out);
            }
        }
        Expr::Binary(_, a, b) => {
            collect_hex_colors(a, base_env, out);
            collect_hex_colors(b, base_env, out);
        }
        Expr::Unary(_, a) | Expr::Field(a, _) => collect_hex_colors(a, base_env, out),
        _ => {}
    }
}

fn extract_clamp_midpoint(expr: &studio_lang::Expr, base_env: &EvalContext) -> Option<f32> {
    use studio_lang::Expr;
    if let Expr::Call(name, args) = expr {
        if name == "clamp" && args.len() == 3 {
            let lo = eval_expr(&args[1], base_env).ok()?.as_num().ok()? as f32;
            let hi = eval_expr(&args[2], base_env).ok()?.as_num().ok()? as f32;
            return Some((lo + hi) * 0.5);
        }
    }
    None
}

fn split_inline_assign(s: &str) -> Option<(&str, &str)> {
    let idx = s.find('=')?;
    if idx == 0 {
        return None;
    }
    Some((&s[..idx], &s[idx + 1..]))
}

fn parse_let_or_assign_rhs(words: &[String]) -> Result<(String, String)> {
    if let Some(first) = words.first() {
        if let Some((var, rest0)) = split_inline_assign(first) {
            let mut rhs = rest0.to_string();
            if words.len() > 1 {
                if !rhs.is_empty() {
                    rhs.push(' ');
                }
                rhs.push_str(&words[1..].join(" "));
            }
            if !rhs.trim().is_empty() {
                return Ok((var.to_string(), rhs));
            }
        }
    }
    if words.len() >= 3 && words[1] == "=" {
        Ok((words[0].clone(), words[2..].join(" ")))
    } else if words.len() >= 2 {
        Ok((words[0].clone(), words[1..].join(" ")))
    } else {
        Err(IrError::Compile("let/const requires a variable name and expression".into()))
    }
}

fn find_first_sample_tex(expr: &studio_lang::Expr, tex_map: &HashMap<String, u32>) -> Option<u32> {
    use studio_lang::Expr;
    match expr {
        Expr::Call(name, args)
            if matches!(name.as_str(), "sample" | "sample_clamp" | "matcap") && !args.is_empty() =>
        {
            if let Expr::Ident(id) = &args[0] {
                return tex_map.get(id).copied();
            }
            None
        }
        Expr::Call(_, args) => args.iter().find_map(|a| find_first_sample_tex(a, tex_map)),
        Expr::Binary(_, a, b) => {
            find_first_sample_tex(a, tex_map).or_else(|| find_first_sample_tex(b, tex_map))
        }
        Expr::Unary(_, a) | Expr::Field(a, _) => find_first_sample_tex(a, tex_map),
        _ => None,
    }
}

struct ExpandState<'a> {
    compiler: &'a mut SceneCompiler,
    defs: &'a BTreeMap<String, Statement>,
    materials: &'a mut Vec<MaterialIr>,
    mat_map: &'a mut HashMap<String, u32>,
    tex_map: &'a HashMap<String, u32>,
    textures: &'a [Arc<Texture2d>],
    meshes: &'a mut Vec<Arc<Mesh>>,
    mesh_id_map: &'a mut HashMap<usize, u32>,
    instances: &'a mut Vec<InstanceIr>,
    lights: &'a mut Vec<LightIr>,
    camera: &'a mut Option<CameraSpec>,
    sky: &'a mut SkyIr,
    timeline: &'a mut TimelineIr,
    stats: &'a mut CompileStats,
    stack: Vec<String>,
    work: usize,
    include_in_bounds: bool,
}

impl<'a> ExpandState<'a> {
    fn spend(&mut self, amount: usize) -> Result<()> {
        self.work += amount;
        if self.work > 300_000 {
            return Err(IrError::Compile(
                "scene expansion exceeded work budget; reduce loop counts or mesh resolution".into(),
            ));
        }
        Ok(())
    }

    fn resolve_mat(&mut self, token: &str, env: &EvalContext) -> Result<u32> {
        let val = eval_expr(&parse_expr(token)?, env)?;
        let s = val.as_str()?;
        if let Some(&id) = self.mat_map.get(s) {
            return Ok(id);
        }
        // Inline hex color material
        let rgb = hex_to_linear_rgb(s).map_err(studio_lang::LangError::from)?;
        let key = format!("__hex_{s}");
        if let Some(&id) = self.mat_map.get(&key) {
            return Ok(id);
        }
        let id = self.materials.len() as u32;
        self.materials.push(MaterialIr::solid_color(id, key.clone(), rgb));
        self.mat_map.insert(key, id);
        Ok(id)
    }

    fn expand_def(
        &mut self,
        name: &str,
        overrides: &BTreeMap<String, Value>,
        parent: Mat4,
        prefix: &str,
        base_env: &EvalContext,
    ) -> Result<()> {
        // Allow bounded recursive `def` expansion (L-systems, branching trees, fractals) up to depth 16
        if self.stack.len() >= 16 {
            return Err(IrError::Compile(format!(
                "recursion depth limit (16) exceeded while expanding '{name}'"
            )));
        }
        let stmt = self
            .defs
            .get(name)
            .ok_or_else(|| IrError::Compile(format!("unknown definition '{name}'")))?
            .clone();
        let mut env = base_env.clone();
        if stmt.op == "def" {
            let (_, header_opts) = stmt.split_fields();
            for (k, v) in header_opts {
                let default = eval_expr(&parse_expr(v)?, &env)?;
                let chosen = overrides.get(k).cloned().unwrap_or(default);
                env.set(k, chosen);
            }
        }
        self.stack.push(name.to_string());
        let body = stmt.block_stmts()?.to_vec();
        let mut counts: HashMap<String, usize> = HashMap::new();
        let res = self.run_block(&body, &mut env, parent, prefix, &mut counts);
        self.stack.pop();
        res
    }

    fn next_path(prefix: &str, counts: &mut HashMap<String, usize>, name: &str) -> String {
        let c = counts.entry(name.to_string()).or_insert(0);
        *c += 1;
        if prefix.is_empty() {
            format!("{name}:{c}")
        } else {
            format!("{prefix}/{name}:{c}")
        }
    }

    fn push_instance(
        &mut self,
        mesh: Arc<Mesh>,
        matrix: Mat4,
        mat_id: u32,
        path: String,
        include_in_bounds: bool,
    ) -> Result<()> {
        if self.instances.len() >= 50_000 {
            return Err(IrError::Compile("scene exceeded 50,000 parts".into()));
        }
        let world_bounds = transform_aabb(mesh.bounds, matrix);
        let mesh_id = register_mesh(self.meshes, self.mesh_id_map, &mesh);
        self.instances.push(InstanceIr {
            mesh_id,
            mesh,
            matrix,
            material_id: mat_id,
            path,
            world_bounds,
            include_in_bounds,
        });
        Ok(())
    }

    fn run_block(
        &mut self,
        stmts: &[Statement],
        env: &mut EvalContext,
        parent: Mat4,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<()> {
        let mut prev_if: Option<bool> = None;
        for stmt in stmts {
            self.spend(1)?;
            let op = stmt.op.as_str();
            let ctx_name = self.stack.last().cloned().unwrap_or_else(|| "<root>".into());
            let line = stmt.span.line;
            if op == "if" || (op == "else" && prev_if.is_some()) {
                let block = stmt
                    .block_stmts()
                    .map_err(|e| annotate_err(e.into(), &ctx_name, line))?
                    .to_vec();
                if op == "if" {
                    if stmt.words.is_empty() {
                        return Err(annotate_err(
                            IrError::Compile("if needs condition".into()),
                            &ctx_name,
                            line,
                        ));
                    }
                    let cond_src = stmt.words.join(" ");
                    let cond = eval_num(&cond_src, env).map_err(|e| annotate_err(e, &ctx_name, line))?;
                    if cond != 0.0 {
                        let mut child_env = env.clone();
                        self.run_block(&block, &mut child_env, parent, prefix, counts)?;
                        prev_if = Some(true);
                    } else {
                        prev_if = Some(false);
                    }
                } else if stmt.words.is_empty() {
                    if prev_if == Some(false) {
                        let mut child_env = env.clone();
                        self.run_block(&block, &mut child_env, parent, prefix, counts)?;
                    }
                    prev_if = None;
                } else if stmt.words.first().map(|s| s.as_str()) == Some("if") && stmt.words.len() >= 2 {
                    if prev_if == Some(false) {
                        let cond_src = stmt.words[1..].join(" ");
                        let cond = eval_num(&cond_src, env).map_err(|e| annotate_err(e, &ctx_name, line))?;
                        if cond != 0.0 {
                            let mut child_env = env.clone();
                            self.run_block(&block, &mut child_env, parent, prefix, counts)?;
                            prev_if = Some(true);
                        }
                    }
                } else {
                    return Err(annotate_err(
                        IrError::Compile("invalid if/else syntax".into()),
                        &ctx_name,
                        line,
                    ));
                }
                continue;
            }
            prev_if = None;
            if let Err(err) = self.exec_stmt(stmt, env, parent, prefix, counts) {
                return Err(annotate_err(err, &ctx_name, line));
            }
        }
        Ok(())
    }

    fn exec_stmt(
        &mut self,
        stmt: &Statement,
        env: &mut EvalContext,
        parent: Mat4,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<()> {
        let (args, opts) = stmt.split_fields();
        let op = stmt.op.as_str();
        let prev_bounds = self.include_in_bounds;
        let stmt_bounds = opt_num(&opts, "bounds", if prev_bounds { 1.0 } else { 0.0 }, env)? != 0.0;

        match op {
            "let" => {
                let (var, rhs) = parse_let_or_assign_rhs(&stmt.words)?;
                let v = eval_expr(&parse_expr(&rhs)?, env)?;
                env.set(var, v);
                return Ok(());
            }
            "for" => {
                let pairs = parse_for_pairs(&args)?;
                let body = stmt.block_stmts()?.to_vec();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_for_pairs(&pairs, &body, env, parent, prefix, counts);
                self.include_in_bounds = prev_bounds;
                return res;
            }
            "at" => {
                let local = parse_transform_mat(&args, &opts, env)?;
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, parent * local, prefix, counts);
                self.include_in_bounds = prev_bounds;
                return res;
            }
            "group" => {
                // `group name [tx ty tz] [rx= ry= rz= s= sx= sy= sz= bounds=0|1] { ... }`
                let gname = args
                    .first()
                    .ok_or_else(|| IrError::Compile("group requires a name".into()))?;
                let local = parse_transform_mat(&args[1..], &opts, env)?;
                let body = stmt.block_stmts()?.to_vec();
                let path = Self::next_path(prefix, counts, gname);
                let mut child_env = env.clone();
                let mut sub_counts = HashMap::new();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, parent * local, &path, &mut sub_counts);
                self.include_in_bounds = prev_bounds;
                return res;
            }
            "paint" => {
                // `paint M { ... }` (replace all) OR `paint old -> new [old2 -> new2 ...] { ... }` (targeted remap)
                if args.is_empty() {
                    return Err(IrError::Compile(
                        "paint requires a material name/#color or `old -> new` remapping".into(),
                    ));
                }
                let is_remap = args.iter().any(|a| *a == "->" || a.contains("->"));
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, parent, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;

                if is_remap {
                    let mappings = parse_paint_remaps(&args)?;
                    let mut id_map: HashMap<u32, u32> = HashMap::new();
                    for (from_tok, to_tok) in mappings {
                        let from_id = self.resolve_mat(&from_tok, env)?;
                        let to_id = self.resolve_mat(&to_tok, env)?;
                        id_map.insert(from_id, to_id);
                    }
                    for inst in &mut self.instances[start_idx..] {
                        if let Some(&new_id) = id_map.get(&inst.material_id) {
                            inst.material_id = new_id;
                        }
                    }
                } else {
                    let mat_id = self.resolve_mat(args[0], env)?;
                    for inst in &mut self.instances[start_idx..] {
                        inst.material_id = mat_id;
                    }
                }
                return Ok(());
            }
            "mirror" => {
                // `mirror [x|y|z|xy|xz|yz] [keep=1] { ... }`
                let spec = args.first().copied().unwrap_or("x");
                let keep = opt_num(&opts, "keep", 1.0, env)? != 0.0;
                let mut axes = Vec::new();
                if spec.contains('x') { axes.push(Vec3::new(-1.0, 1.0, 1.0)); }
                if spec.contains('y') { axes.push(Vec3::new(1.0, -1.0, 1.0)); }
                if spec.contains('z') { axes.push(Vec3::new(1.0, 1.0, -1.0)); }
                if axes.is_empty() {
                    return Err(IrError::Compile(format!(
                        "mirror axis must contain x, y, or z; got '{spec}'"
                    )));
                }
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                let mut current: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                for (ax_idx, scale_v) in axes.iter().enumerate() {
                    let r_mat = Mat4::from_scale(*scale_v);
                    let mut next = if keep { current.clone() } else { Vec::new() };
                    for inst in &current {
                        // Conjugate reflection: P * (R * M * R) * (R * mesh), keeping det > 0 & outward winding
                        let flip_key = format!(
                            "mirror:{ax_idx}:{:.0}:{:.0}:{:.0}:{:x}",
                            scale_v.x,
                            scale_v.y,
                            scale_v.z,
                            Arc::as_ptr(&inst.mesh) as usize
                        );
                        let src_mesh = Arc::clone(&inst.mesh);
                        let flipped = self.compiler.get_or_build_mesh(&flip_key, self.stats, || {
                            Ok(src_mesh.transform(r_mat))
                        })?;
                        let conj_mat = r_mat * inst.matrix * r_mat;
                        let m_id = register_mesh(self.meshes, self.mesh_id_map, &flipped);
                        next.push(InstanceIr {
                            mesh_id: m_id,
                            world_bounds: transform_aabb(flipped.bounds, conj_mat),
                            mesh: flipped,
                            matrix: conj_mat,
                            material_id: inst.material_id,
                            path: format!("{}_m{}", inst.path, ax_idx + 1),
                            include_in_bounds: inst.include_in_bounds,
                        });
                    }
                    current = next;
                }
                for inst in current {
                    self.push_instance(
                        inst.mesh,
                        parent * inst.matrix,
                        inst.material_id,
                        inst.path,
                        inst.include_in_bounds,
                    )?;
                }
                return Ok(());
            }
            "radial" => {
                // `radial N [r=0 start=0 span=360 axis=y face=1] { ... }`
                let count = eval_num(
                    args.first().ok_or_else(|| IrError::Compile("radial requires count N".into()))?,
                    env,
                )?
                .round() as i32;
                if !(1..=2048).contains(&count) {
                    return Err(IrError::Compile("radial count must be 1..2048".into()));
                }
                let radius = opt_num(&opts, "r", 0.0, env)?;
                let start_deg = opt_num(&opts, "start", 0.0, env)?;
                let span_deg = opt_num(&opts, "span", 360.0, env)?;
                let face = opt_num(&opts, "face", 1.0, env)? != 0.0;
                let axis = opts
                    .iter()
                    .find(|(k, _)| *k == "axis")
                    .map(|(_, v)| *v)
                    .unwrap_or("y");
                let body = stmt.block_stmts()?.to_vec();
                let denom = if (span_deg.abs() - 360.0).abs() < 1e-3 || count == 1 {
                    count as f32
                } else {
                    (count - 1) as f32
                };
                self.include_in_bounds = stmt_bounds;
                let mut run_res = Ok(());
                for i in 0..count {
                    if let Err(e) = self.spend(1) {
                        run_res = Err(e);
                        break;
                    }
                    let frac = i as f32 / denom;
                    let ang_deg = start_deg + span_deg * frac;
                    let ang_rad = ang_deg.to_radians();
                    let local = match axis {
                        "x" => {
                            let rot = Mat4::from_rotation_x(ang_rad);
                            if face {
                                rot * Mat4::from_translation(Vec3::new(0.0, 0.0, radius))
                            } else {
                                Mat4::from_translation(rot.transform_point3(Vec3::new(0.0, 0.0, radius)))
                            }
                        }
                        "z" => {
                            let rot = Mat4::from_rotation_z(ang_rad);
                            if face {
                                rot * Mat4::from_translation(Vec3::new(radius, 0.0, 0.0))
                            } else {
                                Mat4::from_translation(rot.transform_point3(Vec3::new(radius, 0.0, 0.0)))
                            }
                        }
                        _ => {
                            let rot = Mat4::from_rotation_y(ang_rad);
                            if face {
                                rot * Mat4::from_translation(Vec3::new(radius, 0.0, 0.0))
                            } else {
                                Mat4::from_translation(rot.transform_point3(Vec3::new(radius, 0.0, 0.0)))
                            }
                        }
                    };
                    let mut child_env = env.clone();
                    child_env.set("i", Value::Num(i as f64));
                    child_env.set("a", Value::Num(ang_deg as f64));
                    child_env.set("u", Value::Num(frac as f64));
                    if let Err(e) = self.run_block(&body, &mut child_env, parent * local, prefix, counts) {
                        run_res = Err(e);
                        break;
                    }
                }
                self.include_in_bounds = prev_bounds;
                return run_res;
            }
            "grid" => {
                // `grid nx nz [dx=1 dz=1 centered=1] { ... }` or `grid nx ny nz [dx=1 dy=1 dz=1 centered=1] { ... }`
                let (nx, ny, nz) = match args.len() {
                    2 => (
                        eval_num(args[0], env)?.round() as i32,
                        1,
                        eval_num(args[1], env)?.round() as i32,
                    ),
                    3 => (
                        eval_num(args[0], env)?.round() as i32,
                        eval_num(args[1], env)?.round() as i32,
                        eval_num(args[2], env)?.round() as i32,
                    ),
                    _ => {
                        return Err(IrError::Compile(
                            "grid expects `grid nx nz [dx=.. dz=..]` or `grid nx ny nz [dx=.. dy=.. dz=..]`"
                                .into(),
                        ))
                    }
                };
                if nx < 1 || ny < 1 || nz < 1 || (nx as i64 * ny as i64 * nz as i64) > 10_000 {
                    return Err(IrError::Compile("grid cell count must be 1..10000".into()));
                }
                let dx = opt_num(&opts, "dx", 1.0, env)?;
                let dy = opt_num(&opts, "dy", 1.0, env)?;
                let dz = opt_num(&opts, "dz", 1.0, env)?;
                let centered = opt_num(&opts, "centered", 1.0, env)? != 0.0;
                let ox = if centered { (nx - 1) as f32 * 0.5 } else { 0.0 };
                let oy = if centered { (ny - 1) as f32 * 0.5 } else { 0.0 };
                let oz = if centered { (nz - 1) as f32 * 0.5 } else { 0.0 };
                let body = stmt.block_stmts()?.to_vec();
                let mut lin = 0i32;
                self.include_in_bounds = stmt_bounds;
                let mut run_res = Ok(());
                'grid_outer: for iy in 0..ny {
                    for iz in 0..nz {
                        for ix in 0..nx {
                            if let Err(e) = self.spend(1) {
                                run_res = Err(e);
                                break 'grid_outer;
                            }
                            let tr = Mat4::from_translation(Vec3::new(
                                (ix as f32 - ox) * dx,
                                (iy as f32 - oy) * dy,
                                (iz as f32 - oz) * dz,
                            ));
                            let mut child_env = env.clone();
                            child_env.set("ix", Value::Num(ix as f64));
                            child_env.set("iy", Value::Num(iy as f64));
                            child_env.set("iz", Value::Num(iz as f64));
                            child_env.set("i", Value::Num(lin as f64));
                            if let Err(e) = self.run_block(&body, &mut child_env, parent * tr, prefix, counts) {
                                run_res = Err(e);
                                break 'grid_outer;
                            }
                            lin += 1;
                        }
                    }
                }
                self.include_in_bounds = prev_bounds;
                return run_res;
            }
            "joint" => {
                // `joint name px py pz ax ay az angle_expr [local=0|1] { ... }`
                if args.len() != 8 {
                    return Err(IrError::Compile(
                        "joint expects: joint name px py pz ax ay az angle [local=1] { ... }".into(),
                    ));
                }
                let jname = args[0];
                let pivot = Vec3::new(eval_num(args[1], env)?, eval_num(args[2], env)?, eval_num(args[3], env)?);
                let axis = Vec3::new(eval_num(args[4], env)?, eval_num(args[5], env)?, eval_num(args[6], env)?)
                    .normalize_or_zero();
                let ang = eval_num(args[7], env)?.to_radians();
                let local_frame = opt_num(&opts, "local", 0.0, env)? != 0.0;
                let rot = if local_frame {
                    if axis.length_squared() > 0.5 {
                        Mat4::from_translation(pivot) * Mat4::from_axis_angle(axis, ang)
                    } else {
                        Mat4::from_translation(pivot)
                    }
                } else if axis.length_squared() > 0.5 {
                    Mat4::from_translation(pivot)
                        * Mat4::from_axis_angle(axis, ang)
                        * Mat4::from_translation(-pivot)
                } else {
                    Mat4::IDENTITY
                };
                let body = stmt.block_stmts()?.to_vec();
                let path = Self::next_path(prefix, counts, jname);
                let mut child_env = env.clone();
                let mut sub_counts = HashMap::new();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, parent * rot, &path, &mut sub_counts);
                self.include_in_bounds = prev_bounds;
                return res;
            }
            "camera" if args.len() == 6 || args.len() == 7 => {
                let eye = [eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?];
                let target = [eval_num(args[3], env)?, eval_num(args[4], env)?, eval_num(args[5], env)?];
                let fov = if args.len() == 7 { eval_num(args[6], env)? } else { 42.0 };
                *self.camera = Some(CameraSpec { eye, target, fov: fov.clamp(5.0, 150.0) });
                return Ok(());
            }
            "sky" if args.len() <= 3 => {
                if !args.is_empty() {
                    self.sky.color = hex_to_linear_rgb(args[0]).map_err(studio_lang::LangError::from)?;
                }
                if args.len() >= 2 {
                    self.sky.ambient = eval_num(args[1], env)?.max(0.0);
                }
                if args.len() >= 3 {
                    self.sky.fog = eval_num(args[2], env)?.max(0.0);
                }
                for (k, v) in &opts {
                    let clean_v = v.trim_end_matches(',');
                    match *k {
                        "studio" => self.sky.studio_ibl = eval_num(clean_v, env)? != 0.0,
                        "envmap" | "hdri" => {
                            let s = strip_quotes(clean_v);
                            if !s.is_empty() {
                                self.sky.envmap_path = Some(s.to_string());
                            }
                        }
                        "env_exposure" => self.sky.env_exposure = eval_num(clean_v, env)?.max(0.0),
                        "env_rot" => self.sky.env_rot = eval_num(clean_v, env)?,
                        "env_bg" => self.sky.env_bg = eval_num(clean_v, env)? != 0.0,
                        "ambient" => self.sky.ambient = eval_num(clean_v, env)?.max(0.0),
                        "fog" => self.sky.fog = eval_num(clean_v, env)?.max(0.0),
                        _ => {}
                    }
                }
                if let Some(block) = &stmt.block {
                    for s in &block.statements {
                        let raw_op = s.op.trim_end_matches(':');
                        let (k, val_str) = if let Some((k0, v0)) = split_inline_assign(raw_op) {
                            (k0.trim_end_matches(':').to_string(), v0.trim_end_matches(',').to_string())
                        } else if s.words.first().map(|w| w.as_str()) == Some("=") && s.words.len() >= 2 {
                            (raw_op.to_string(), s.words[1..].join(" ").trim_end_matches(',').to_string())
                        } else if s.words.first().map(|w| w.as_str()) == Some(":") && s.words.len() >= 2 {
                            (raw_op.to_string(), s.words[1..].join(" ").trim_end_matches(',').to_string())
                        } else if !s.words.is_empty() {
                            (raw_op.to_string(), s.words.join(" ").trim_end_matches(',').to_string())
                        } else {
                            continue;
                        };
                        match k.as_str() {
                            "color" => {
                                self.sky.color = hex_to_linear_rgb(strip_quotes(&val_str))
                                    .map_err(studio_lang::LangError::from)?;
                            }
                            "ambient" => self.sky.ambient = eval_num(&val_str, env)?.max(0.0),
                            "fog" => self.sky.fog = eval_num(&val_str, env)?.max(0.0),
                            "studio" => self.sky.studio_ibl = eval_num(&val_str, env)? != 0.0,
                            "envmap" | "hdri" => {
                                let p = strip_quotes(&val_str);
                                if !p.is_empty() {
                                    self.sky.envmap_path = Some(p.to_string());
                                }
                            }
                            "env_exposure" => self.sky.env_exposure = eval_num(&val_str, env)?.max(0.0),
                            "env_rot" => self.sky.env_rot = eval_num(&val_str, env)?,
                            "env_bg" => self.sky.env_bg = eval_num(&val_str, env)? != 0.0,
                            other => {
                                return Err(IrError::Compile(format!("sky: unknown field '{other}'")));
                            }
                        }
                    }
                }
                return Ok(());
            }
            "sun" if args.len() == 5 => {
                self.sky.sun_color = hex_to_linear_rgb(args[0]).map_err(studio_lang::LangError::from)?;
                self.sky.sun_strength = eval_num(args[1], env)?.max(0.0);
                let d = Vec3::new(eval_num(args[2], env)?, eval_num(args[3], env)?, eval_num(args[4], env)?)
                    .normalize_or_zero();
                if d.length_squared() < 1e-6 {
                    return Err(IrError::Compile("sun direction must be nonzero".into()));
                }
                self.sky.sun_dir = d.to_array();
                return Ok(());
            }
            "light" if args.len() == 5 || args.len() == 6 => {
                if self.lights.len() >= 32 {
                    return Err(IrError::Compile("at most 32 local lights per view".into()));
                }
                let col = hex_to_linear_rgb(args[0]).map_err(studio_lang::LangError::from)?;
                let pos = parent.transform_point3(Vec3::new(
                    eval_num(args[1], env)?,
                    eval_num(args[2], env)?,
                    eval_num(args[3], env)?,
                ));
                let radius = eval_num(args[4], env)?.max(0.01);
                let power = if args.len() == 6 { eval_num(args[5], env)?.max(0.0) } else { 3.0 };
                let cast_shadow = opts
                    .iter()
                    .find(|(k, _)| *k == "shadow")
                    .map(|(_, v)| eval_num(v, env).unwrap_or(1.0) != 0.0)
                    .unwrap_or(true);
                self.lights.push(LightIr {
                    position: pos.to_array(),
                    color: col,
                    radius,
                    power,
                    cast_shadow,
                });
                return Ok(());
            }
            "timeline" => {
                for (k, v) in &opts {
                    let n = eval_num(v, env)?;
                    match *k {
                        "duration" => self.timeline.duration = n.max(0.1),
                        "fps" => self.timeline.fps = n.clamp(1.0, 60.0),
                        "loop" => self.timeline.looping = n != 0.0,
                        _ => {}
                    }
                }
                return Ok(());
            }
            // ---- Primitive & Advanced Shapes ----
            "box" | "ball" | "cyl" | "ring" | "disc" | "band" | "rod" | "beam" | "lathe"
            | "extrude" | "tube" | "sweep" | "loft" | "sweep_profile" | "catenary" | "branch"
            | "decal" | "relief_mesh" | "cutout_mesh" => {
                if args.is_empty() {
                    return Err(IrError::Compile(format!("{op} requires a material and geometry args")));
                }
                let mat_id = self.resolve_mat(args[0], env)?;
                let (mesh, local_pose) = self.build_shape(op, &args[1..], &opts, env)?;
                let path = Self::next_path(prefix, counts, op);
                return self.push_instance(mesh, parent * local_pose, mat_id, path, stmt_bounds);
            }
            "surface" => {
                // `surface M nu nv x_expr y_expr z_expr [thickness=0] [back_mat=M2] [sharp=85]`
                if args.len() != 6 {
                    return Err(IrError::Compile(
                        "surface requires: surface M nu nv x_expr y_expr z_expr".into(),
                    ));
                }
                let mat_id = self.resolve_mat(args[0], env)?;
                let thickness = opt_num(&opts, "thickness", 0.0, env)?;
                let sharp = opt_num(&opts, "sharp", 85.0, env)?;
                let back_mat_name = opts
                    .iter()
                    .find(|(k, _)| *k == "back_mat")
                    .map(|(_, v)| *v);
                let (base_mesh, local_pose) = self.build_shape("surface", &args[1..], &opts, env)?;
                let path = Self::next_path(prefix, counts, "surface");
                let xform = parent * local_pose;

                let base_hash = if back_mat_name.is_some() || thickness.abs() > 1e-6 {
                    let mut h = blake3::Hasher::new();
                    for v in &base_mesh.vertices {
                        for f in v.pos {
                            h.update(&f.to_le_bytes());
                        }
                    }
                    h.finalize().to_hex().to_string()
                } else {
                    String::new()
                };

                if let Some(bm_name) = back_mat_name {
                    let back_mat_id = self.resolve_mat(bm_name, env)?;
                    let t = if thickness.abs() < 1e-6 { 0.004 } else { thickness };
                    let pair_hash = blake3::hash(
                        format!("surf_split:{base_hash}:{t:.5}:{sharp:.1}").as_bytes(),
                    )
                    .to_hex()
                    .to_string();
                    let front_key = format!("{pair_hash}:front");
                    let back_key = format!("{pair_hash}:back");
                    let need_front = !self.compiler.mesh_cache.contains_key(&front_key);
                    let need_back = !self.compiler.mesh_cache.contains_key(&back_key);
                    let (front_mesh, back_mesh) = if need_front || need_back {
                        let (fm, bm) = make_shell_split(&base_mesh, t, sharp)?;
                        let f_arc = self
                            .compiler
                            .get_or_build_mesh(&front_key, self.stats, || Ok(fm))?;
                        let b_arc = self
                            .compiler
                            .get_or_build_mesh(&back_key, self.stats, || Ok(bm))?;
                        (f_arc, b_arc)
                    } else {
                        let f_arc = self
                            .compiler
                            .get_or_build_mesh(&front_key, self.stats, || unreachable!())?;
                        let b_arc = self
                            .compiler
                            .get_or_build_mesh(&back_key, self.stats, || unreachable!())?;
                        (f_arc, b_arc)
                    };
                    self.push_instance(front_mesh, xform, mat_id, path.clone(), stmt_bounds)?;
                    return self.push_instance(
                        back_mesh,
                        xform,
                        back_mat_id,
                        format!("{path}_back"),
                        stmt_bounds,
                    );
                } else if thickness.abs() > 1e-6 {
                    let key = blake3::hash(
                        format!("surf_shell:{base_hash}:{thickness:.5}:{sharp:.1}").as_bytes(),
                    )
                    .to_hex()
                    .to_string();
                    let solid = self
                        .compiler
                        .get_or_build_mesh(&key, self.stats, || make_shell(&base_mesh, thickness, sharp))?;
                    return self.push_instance(solid, xform, mat_id, path, stmt_bounds);
                } else {
                    return self.push_instance(base_mesh, xform, mat_id, path, stmt_bounds);
                }
            }
            "sdf" => {
                // `sdf M [res=44] [tx ty tz] [rot/scale] [bounds=0|1] { ... }`
                if args.is_empty() {
                    return Err(IrError::Compile("sdf requires a material".into()));
                }
                let mat_id = self.resolve_mat(args[0], env)?;
                let res = opt_num(&opts, "res", 40.0, env)?.round() as usize;
                let local = parse_transform_mat(&args[1..], &opts, env)?;
                let body = stmt.block_stmts()?;
                let node = parse_sdf_block(body, env)?;
                let cache_key = blake3::hash(format!("sdf:{res}:{node:?}").as_bytes())
                    .to_hex()
                    .to_string();
                let mesh = self
                    .compiler
                    .get_or_build_mesh(&cache_key, self.stats, || polygonize_sdf(&node, res))?;
                let path = Self::next_path(prefix, counts, "sdf");
                return self.push_instance(mesh, parent * local, mat_id, path, stmt_bounds);
            }
            "subd" => {
                // `subd M [levels=2] [sharp=70] [mirror=x|y|z] [bounds=0|1] { v x y z; ...; f i0 i1 i2 i3; ...; crease a b s; }`
                if args.is_empty() {
                    return Err(IrError::Compile("subd requires a material".into()));
                }
                let mat_id = self.resolve_mat(args[0], env)?;
                let levels = opt_num(&opts, "levels", 2.0, env)?.round() as usize;
                let sharp = opt_num(&opts, "sharp", 70.0, env)?;
                let mirror_axis = parse_mirror_axis(&opts)?;
                let local = parse_transform_mat(&args[1..], &opts, env)?;
                let mut cage = parse_subd_block(stmt.block_stmts()?, env)?;
                if let Some(ax) = mirror_axis {
                    cage = mirror_cage(&cage, ax, 1e-4);
                }
                let cache_key = blake3::hash(format!("subd:{levels}:{sharp:.1}:{cage:?}").as_bytes())
                    .to_hex()
                    .to_string();
                let mesh = self.compiler.get_or_build_mesh(&cache_key, self.stats, || {
                    subdivide_catmull_clark(&cage, levels, sharp)
                })?;
                let path = Self::next_path(prefix, counts, "subd");
                return self.push_instance(mesh, parent * local, mat_id, path, stmt_bounds);
            }
            "subd_loft" => {
                // `subd_loft M [levels=2] [sharp=70] [cap=1] [closed=0] [mirror=x|y|z] [crease_cols=i0,i1] [crease_weight=2.0] [thickness=0] [back_mat=M2] [tx ty tz] [rot/scale] { ring [z=...] [crease=...] x0,y0 ...; ... }`
                if args.is_empty() {
                    return Err(IrError::Compile("subd_loft requires a material".into()));
                }
                let mat_id = self.resolve_mat(args[0], env)?;
                let levels = opt_num(&opts, "levels", 2.0, env)?.round() as usize;
                let sharp = opt_num(&opts, "sharp", 70.0, env)?;
                let cap = opt_num(&opts, "cap", 1.0, env)? > 0.5;
                let closed = opt_num(&opts, "closed", 0.0, env)? > 0.5;
                let mirror_axis = parse_mirror_axis(&opts)?;
                let crease_weight = opt_num(&opts, "crease_weight", 2.0, env)?.max(0.0);
                let col_creases: Vec<(usize, f32)> = if let Some((_, cols_spec)) =
                    opts.iter().find(|(k, _)| *k == "crease_cols")
                {
                    let mut out = Vec::new();
                    for tok in cols_spec.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                        let idx = eval_num(tok, env)?.round();
                        if idx < 0.0 {
                            return Err(IrError::Compile(format!(
                                "subd_loft crease_cols index must be >= 0, got '{tok}'"
                            )));
                        }
                        out.push((idx as usize, crease_weight));
                    }
                    out
                } else {
                    Vec::new()
                };
                let thickness = opt_num(&opts, "thickness", 0.0, env)?;
                let back_mat_name = opts
                    .iter()
                    .find(|(k, _)| *k == "back_mat")
                    .map(|(_, v)| *v);
                let local = parse_transform_mat(&args[1..], &opts, env)?;
                let mut rings = Vec::new();
                let mut ring_creases = Vec::new();
                let mut loft_env = env.clone();
                collect_subd_loft_rings(stmt.block_stmts()?, &mut loft_env, &mut rings, &mut ring_creases)?;
                let cage = build_subd_loft_cage(
                    &rings,
                    &ring_creases,
                    &col_creases,
                    cap,
                    closed,
                    mirror_axis,
                )?;
                let cache_key = blake3::hash(
                    format!("subd_loft:{levels}:{sharp:.1}:{cage:?}").as_bytes(),
                )
                .to_hex()
                .to_string();
                let base_mesh = self.compiler.get_or_build_mesh(&cache_key, self.stats, || {
                    subdivide_catmull_clark(&cage, levels, sharp)
                })?;
                let path = Self::next_path(prefix, counts, "subd_loft");
                let xform = parent * local;
                if let Some(bm_name) = back_mat_name {
                    let back_mat_id = self.resolve_mat(bm_name, env)?;
                    let t = if thickness.abs() < 1e-6 { 0.004 } else { thickness };
                    let pair_hash = blake3::hash(
                        format!("subd_split:{cache_key}:{t:.5}:{sharp:.1}").as_bytes(),
                    )
                    .to_hex()
                    .to_string();
                    let front_key = format!("{pair_hash}:front");
                    let back_key = format!("{pair_hash}:back");
                    let need_front = !self.compiler.mesh_cache.contains_key(&front_key);
                    let need_back = !self.compiler.mesh_cache.contains_key(&back_key);
                    let (front_mesh, back_mesh) = if need_front || need_back {
                        let (fm, bm) = make_shell_split(&base_mesh, t, sharp)?;
                        let f_arc = self
                            .compiler
                            .get_or_build_mesh(&front_key, self.stats, || Ok(fm))?;
                        let b_arc = self
                            .compiler
                            .get_or_build_mesh(&back_key, self.stats, || Ok(bm))?;
                        (f_arc, b_arc)
                    } else {
                        let f_arc = self
                            .compiler
                            .get_or_build_mesh(&front_key, self.stats, || unreachable!())?;
                        let b_arc = self
                            .compiler
                            .get_or_build_mesh(&back_key, self.stats, || unreachable!())?;
                        (f_arc, b_arc)
                    };
                    self.push_instance(front_mesh, xform, mat_id, path.clone(), stmt_bounds)?;
                    return self.push_instance(
                        back_mesh,
                        xform,
                        back_mat_id,
                        format!("{path}_back"),
                        stmt_bounds,
                    );
                } else if thickness.abs() > 1e-6 {
                    let shell_key = blake3::hash(
                        format!("subd_shell:{cache_key}:{thickness:.5}:{sharp:.1}").as_bytes(),
                    )
                    .to_hex()
                    .to_string();
                    let solid = self.compiler.get_or_build_mesh(&shell_key, self.stats, || {
                        make_shell(&base_mesh, thickness, sharp)
                    })?;
                    return self.push_instance(solid, xform, mat_id, path, stmt_bounds);
                } else {
                    return self.push_instance(base_mesh, xform, mat_id, path, stmt_bounds);
                }
            }
            "shell" => {
                // `shell thickness { ... }`
                let thickness = eval_num(
                    args.first().ok_or_else(|| IrError::Compile("shell requires thickness".into()))?,
                    env,
                )?;
                let sharp = opt_num(&opts, "sharp", 50.0, env)?;
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                let produced: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                for inst in produced {
                    let baked = inst.mesh.transform(inst.matrix);
                    let key = blake3::hash(
                        format!("shell:{thickness:.5}:{sharp:.1}:{}:{}", inst.mesh_id, inst.matrix)
                            .as_bytes(),
                    )
                    .to_hex()
                    .to_string();
                    let shelled = self
                        .compiler
                        .get_or_build_mesh(&key, self.stats, || make_shell(&baked, thickness, sharp))?;
                    self.push_instance(shelled, parent, inst.material_id, inst.path, inst.include_in_bounds)?;
                }
                return Ok(());
            }
            "warp" => {
                // `warp X Y Z [n=3] { ... }`
                if args.len() != 3 {
                    return Err(IrError::Compile("warp requires 3 expressions: X Y Z".into()));
                }
                let n = opt_num(&opts, "n", 1.0, env)?.round().clamp(1.0, 12.0) as usize;
                let ex = parse_expr(args[0])?;
                let ey = parse_expr(args[1])?;
                let ez = parse_expr(args[2])?;
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                let produced: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                for inst in produced {
                    let mut m = inst.mesh.transform(inst.matrix);
                    if n > 1 {
                        m = m.refine(n)?;
                    }
                    let mut new_verts = Vec::with_capacity(m.vertices.len());
                    for v in &m.vertices {
                        let mut v_env = env.clone();
                        v_env.set("x", Value::Num(v.pos[0] as f64));
                        v_env.set("y", Value::Num(v.pos[1] as f64));
                        v_env.set("z", Value::Num(v.pos[2] as f64));
                        let nx = eval_expr(&ex, &v_env)?.as_num()? as f32;
                        let ny = eval_expr(&ey, &v_env)?.as_num()? as f32;
                        let nz = eval_expr(&ez, &v_env)?.as_num()? as f32;
                        new_verts.push(Vertex::new(Vec3::new(nx, ny, nz), Vec3::Y, Vec2::from(v.uv)));
                    }
                    let mut warped = Mesh::new(new_verts, m.indices)?.with_split_normals(50.0)?;
                    bake_ao_and_curvature(&mut warped, self.compiler.bake_ao_rays);
                    self.push_instance(Arc::new(warped), parent, inst.material_id, inst.path, inst.include_in_bounds)?;
                }
                return Ok(());
            }
            "union" | "diff" | "intersect" | "hull" => {
                let res = opt_num(&opts, "res", 36.0, env)?.round() as usize;
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let run_res = self.run_block(&body, &mut child_env, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                run_res?;
                let produced: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                if produced.len() < 2 {
                    return Err(IrError::Compile(format!("{op} requires at least 2 solids")));
                }
                let mat_id = produced[0].material_id;
                let mesh = if op == "hull" {
                    let mut pts = Vec::new();
                    for inst in &produced {
                        let m = inst.mesh.transform(inst.matrix);
                        pts.extend(m.vertices.iter().map(|v| Vec3::from(v.pos)));
                    }
                    let mut m = make_convex_hull(&pts)?;
                    bake_ao_and_curvature(&mut m, self.compiler.bake_ao_rays);
                    Arc::new(m)
                } else {
                    // Hybrid exact-mesh SDF boolean via BVH signed distance + Surface Nets
                    let nodes: Vec<SdfNode> = produced
                        .iter()
                        .map(|inst| {
                            let m = inst.mesh.transform(inst.matrix);
                            let bounds = m.bounds;
                            let bvh = Bvh::build_from_mesh(&m);
                            SdfNode::MeshSolid { bvh, bounds }
                        })
                        .collect();
                    let combined = match op {
                        "union" => SdfNode::Union(nodes),
                        "intersect" => SdfNode::Intersect(nodes),
                        "diff" => {
                            let mut iter = nodes.into_iter();
                            let first = iter.next().unwrap();
                            let rest: Vec<_> = iter.collect();
                            SdfNode::Diff {
                                a: Box::new(first),
                                b: Box::new(SdfNode::Union(rest)),
                            }
                        }
                        _ => unreachable!(),
                    };
                    let mut m = polygonize_sdf(&combined, res)?;
                    bake_ao_and_curvature(&mut m, self.compiler.bake_ao_rays);
                    Arc::new(m)
                };
                let path = Self::next_path(prefix, counts, op);
                return self.push_instance(mesh, parent, mat_id, path, stmt_bounds);
            }
            "drop" => {
                // `drop [max_dist=5] { ... }`: build child items, then raycast downward onto prior scene geometry!
                let max_dist = opt_num(&opts, "max_dist", 10.0, env)?.max(0.05);
                let collider = build_scene_bvh(self.instances);
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, parent, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                if !collider.tris.is_empty() && self.instances.len() > start_idx {
                    let mut group_bounds = Aabb::empty();
                    for inst in &self.instances[start_idx..] {
                        group_bounds.expand_aabb(inst.world_bounds);
                    }
                    let c = group_bounds.center();
                    let ray_orig = Vec3::new(c.x, group_bounds.min.y + 0.05, c.z);
                    if let Some(hit) = collider.intersect_ray(ray_orig, -Vec3::Y, max_dist) {
                        let dy = hit.point.y - group_bounds.min.y;
                        let shift = Mat4::from_translation(Vec3::new(0.0, dy, 0.0));
                        for inst in &mut self.instances[start_idx..] {
                            inst.matrix = shift * inst.matrix;
                            inst.world_bounds = transform_aabb(inst.mesh.bounds, inst.matrix);
                        }
                    }
                }
                return Ok(());
            }
            "drape" => {
                // `drape M x y z w d [nx=16] [nz=16] [pin=none|top|corners|edges] [steps=45] [bounds=0|1]`
                if args.len() < 6 {
                    return Err(IrError::Compile("drape expects: drape M x y z w d [options]".into()));
                }
                let mat_id = self.resolve_mat(args[0], env)?;
                let origin = parent.transform_point3(Vec3::new(
                    eval_num(args[1], env)?,
                    eval_num(args[2], env)?,
                    eval_num(args[3], env)?,
                ));
                let w = eval_num(args[4], env)?;
                let d = eval_num(args[5], env)?;
                let nx = opt_num(&opts, "nx", 16.0, env)?.round() as usize;
                let nz = opt_num(&opts, "nz", 16.0, env)?.round() as usize;
                let steps = opt_num(&opts, "steps", 45.0, env)?.round() as usize;
                let pin = opts
                    .iter()
                    .find(|(k, _)| *k == "pin")
                    .map(|(_, v)| *v)
                    .unwrap_or("none");
                let collider = build_scene_bvh(self.instances);
                let mut m = drape_cloth(
                    w,
                    d,
                    origin,
                    nx,
                    nz,
                    pin,
                    steps,
                    if collider.tris.is_empty() { None } else { Some(&collider) },
                )?;
                bake_ao_and_curvature(&mut m, self.compiler.bake_ao_rays);
                let path = Self::next_path(prefix, counts, "drape");
                return self.push_instance(Arc::new(m), Mat4::IDENTITY, mat_id, path, stmt_bounds);
            }
            "scatter" => {
                // `scatter target_prefix [count=32] [min_dist=0.1] [slope_max=45] [align=normal|up] [smin=0.8] [smax=1.2] [seed=1] [exclude=a,b] [exclude_pad=0.02] [avoid_occluded=0|1] { ... }`
                let target_prefix = args
                    .first()
                    .ok_or_else(|| IrError::Compile("scatter requires target part name/prefix".into()))?;
                let count = opt_num(&opts, "count", 24.0, env)?.round().clamp(1.0, 2000.0) as usize;
                let min_dist = opt_num(&opts, "min_dist", 0.0, env)?.max(0.0);
                let slope_max = opt_num(&opts, "slope_max", 45.0, env)?;
                let smin = opt_num(&opts, "smin", 0.85, env)?;
                let smax = opt_num(&opts, "smax", 1.15, env)?;
                let seed = opt_num(&opts, "seed", 1.0, env)?.round() as u64;
                let align_normal = opts
                    .iter()
                    .find(|(k, _)| *k == "align")
                    .map(|(_, v)| *v == "normal")
                    .unwrap_or(false);
                let exclude_pad = opt_num(&opts, "exclude_pad", 0.02, env)?.max(0.0);
                let avoid_occluded = opt_num(&opts, "avoid_occluded", 0.0, env)? > 0.5;
                let exclude_patterns: Vec<String> = opts
                    .iter()
                    .find(|(k, _)| *k == "exclude")
                    .map(|(_, v)| {
                        v.split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();

                let path_matches_tag = |path: &str, pat: &str| -> bool {
                    if path == pat
                        || path.starts_with(&format!("{pat}:"))
                        || path.starts_with(&format!("{pat}/"))
                        || path.contains(&format!("/{pat}:"))
                        || path.contains(&format!("/{pat}/"))
                        || path.ends_with(&format!("/{pat}"))
                    {
                        return true;
                    }
                    path.split('/').any(|seg| {
                        let base = seg.split(':').next().unwrap_or(seg);
                        base == pat
                    })
                };

                // Collect matching target instances placed earlier in this scope/scene
                let mut target_indices = Vec::new();
                let mut matching: Vec<(Arc<Mesh>, Mat4)> = Vec::new();
                for (idx, inst) in self.instances.iter().enumerate() {
                    if path_matches_tag(&inst.path, target_prefix) {
                        target_indices.push(idx);
                        matching.push((Arc::clone(&inst.mesh), inst.matrix));
                    }
                }
                if matching.is_empty() {
                    return Err(IrError::Compile(format!(
                        "scatter target '{target_prefix}' matched no previously placed geometry"
                    )));
                }

                // Build exclusion AABBs (expanded by exclude_pad)
                let exclude_boxes: Vec<Aabb> = if exclude_patterns.is_empty() {
                    Vec::new()
                } else {
                    self.instances
                        .iter()
                        .filter(|inst| {
                            exclude_patterns
                                .iter()
                                .any(|pat| path_matches_tag(&inst.path, pat))
                        })
                        .map(|inst| {
                            let pad = Vec3::splat(exclude_pad);
                            Aabb::from_min_max(inst.world_bounds.min - pad, inst.world_bounds.max + pad)
                        })
                        .collect()
                };

                // Content-addressed cache key for scatter placement (reuses placements across time when static)
                let hash_inst = |h: &mut blake3::Hasher, inst: &InstanceIr| {
                    h.update(&(Arc::as_ptr(&inst.mesh) as usize).to_le_bytes());
                    h.update(&(inst.mesh.vertices.len() as u64).to_le_bytes());
                    h.update(&(inst.mesh.indices.len() as u64).to_le_bytes());
                    if let Some(v0) = inst.mesh.vertices.first() {
                        for f in v0.pos {
                            h.update(&f.to_le_bytes());
                        }
                    }
                    if let Some(vn) = inst.mesh.vertices.last() {
                        for f in vn.pos {
                            h.update(&f.to_le_bytes());
                        }
                    }
                    for f in inst.matrix.to_cols_array() {
                        h.update(&f.to_le_bytes());
                    }
                };
                let mut sh = blake3::Hasher::new();
                sh.update(b"scatter_v1:");
                sh.update(&(count as u64).to_le_bytes());
                sh.update(&min_dist.to_bits().to_le_bytes());
                sh.update(&slope_max.to_bits().to_le_bytes());
                sh.update(&smin.to_bits().to_le_bytes());
                sh.update(&smax.to_bits().to_le_bytes());
                sh.update(&seed.to_le_bytes());
                sh.update(&[if avoid_occluded { 1 } else { 0 }]);
                sh.update(&(target_indices.len() as u64).to_le_bytes());
                for &ti in &target_indices {
                    hash_inst(&mut sh, &self.instances[ti]);
                }
                sh.update(&(exclude_boxes.len() as u64).to_le_bytes());
                for b in &exclude_boxes {
                    for f in b.min.to_array() {
                        sh.update(&f.to_le_bytes());
                    }
                    for f in b.max.to_array() {
                        sh.update(&f.to_le_bytes());
                    }
                }
                if avoid_occluded {
                    sh.update(&(self.instances.len() as u64).to_le_bytes());
                    for (idx, inst) in self.instances.iter().enumerate() {
                        if !target_indices.contains(&idx) {
                            hash_inst(&mut sh, inst);
                        }
                    }
                }
                let scatter_key = sh.finalize().to_hex().to_string();

                let samples = if let Some(cached) = self.compiler.scatter_cache.get(&scatter_key) {
                    cached.clone()
                } else {
                    let merged_target = if matching.len() == 1 {
                        matching[0].0.transform(matching[0].1)
                    } else {
                        let parts: Vec<Mesh> =
                            matching.iter().map(|(m, mat)| m.transform(*mat)).collect();
                        Mesh::merge(&parts)?
                    };

                    let occluder_bvh: Option<Bvh> = if avoid_occluded {
                        let non_target: Vec<InstanceIr> = self
                            .instances
                            .iter()
                            .enumerate()
                            .filter(|(idx, _)| !target_indices.contains(idx))
                            .map(|(_, inst)| inst.clone())
                            .collect();
                        if non_target.is_empty() {
                            None
                        } else {
                            Some(build_scene_bvh(&non_target))
                        }
                    } else {
                        None
                    };

                    let needs_filter = !exclude_boxes.is_empty() || occluder_bvh.is_some();
                    let raw_count = if needs_filter {
                        (count * 5).clamp(count, 4000)
                    } else {
                        count
                    };
                    let raw_samples = scatter_on_mesh(
                        &merged_target,
                        Mat4::IDENTITY,
                        raw_count,
                        min_dist,
                        slope_max,
                        smin,
                        smax,
                        seed,
                    );
                    let mut computed = Vec::with_capacity(count);
                    for mut s in raw_samples {
                        let p = s.pos;
                        if exclude_boxes.iter().any(|b| {
                            p.x >= b.min.x
                                && p.x <= b.max.x
                                && p.y >= b.min.y
                                && p.y <= b.max.y
                                && p.z >= b.min.z
                                && p.z <= b.max.z
                        }) {
                            continue;
                        }
                        if let Some(ref bvh) = occluder_bvh {
                            let ray_o = p + Vec3::Y * 0.02;
                            if bvh.intersect_ray(ray_o, Vec3::Y, 100.0).is_some() {
                                continue;
                            }
                        }
                        s.index = computed.len();
                        computed.push(s);
                        if computed.len() >= count {
                            break;
                        }
                    }
                    self.compiler
                        .scatter_cache
                        .insert(scatter_key, computed.clone());
                    computed
                };

                let body = stmt.block_stmts()?.to_vec();
                let scatter_path = Self::next_path(prefix, counts, "scatter");
                let mut sub_counts = HashMap::new();
                self.include_in_bounds = stmt_bounds;
                let mut run_res = Ok(());
                for sample in samples {
                    let mut child_env = env.clone();
                    child_env.set("i", Value::Num(sample.index as f64));
                    child_env.set("sx_pos", Value::Num(sample.pos.x as f64));
                    child_env.set("sy_pos", Value::Num(sample.pos.y as f64));
                    child_env.set("sz_pos", Value::Num(sample.pos.z as f64));
                    let m = sample.matrix(align_normal);
                    if let Err(e) = self.run_block(&body, &mut child_env, m, &scatter_path, &mut sub_counts) {
                        run_res = Err(e);
                        break;
                    }
                }
                self.include_in_bounds = prev_bounds;
                return run_res;
            }
            _ => {}
        }

        // Otherwise check if `op` is a `def` placement!
        if let Some(def_stmt) = self.defs.get(op) {
            if def_stmt.op == "def" {
                let local = parse_transform_mat(&args, &opts, env)?;
                let mut overrides = BTreeMap::new();
                for (k, v) in &opts {
                    if !matches!(*k, "s" | "sx" | "sy" | "sz" | "rx" | "ry" | "rz" | "bounds") {
                        overrides.insert(k.to_string(), eval_expr(&parse_expr(v)?, env)?);
                    }
                }
                let path = Self::next_path(prefix, counts, op);
                self.include_in_bounds = stmt_bounds;
                let res = self.expand_def(op, &overrides, parent * local, &path, env);
                self.include_in_bounds = prev_bounds;
                return res;
            }
        }

        Err(IrError::Compile(format!(
            "unknown statement or invalid arguments for '{op}'"
        )))
    }

    fn run_for_pairs(
        &mut self,
        pairs: &[(String, String)],
        body: &[Statement],
        env: &mut EvalContext,
        parent: Mat4,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<()> {
        let (var, spec) = &pairs[0];
        let rest = &pairs[1..];
        let seq = eval_for_spec(spec, env)?;
        for val in seq {
            self.spend(1)?;
            let mut child_env = env.clone();
            child_env.set(var.as_str(), val);
            if rest.is_empty() {
                self.run_block(body, &mut child_env, parent, prefix, counts)?;
            } else {
                self.run_for_pairs(rest, body, &mut child_env, parent, prefix, counts)?;
            }
        }
        Ok(())
    }

    fn build_shape(
        &mut self,
        op: &str,
        args: &[&str],
        opts: &[(&str, &str)],
        env: &EvalContext,
    ) -> Result<(Arc<Mesh>, Mat4)> {
        let rot_scale = parse_rot_scale(opts, env)?;
        let sharp = opt_num(opts, "sharp", 50.0, env)?;
        let default_n = match op {
            "tube" | "sweep" | "catenary" => 12.0,
            "rod" => 16.0,
            "lathe" | "ring" => 36.0,
            "disc" | "band" => 48.0,
            _ => 24.0,
        };
        let n = opt_num(opts, "n", default_n, env)?.round().clamp(3.0, 192.0) as usize;
        let bevel = opt_num(opts, "bevel", 0.0, env)?.max(0.0);

        match op {
            "box" if args.len() == 6 => {
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let (w, h, d) = (eval_num(args[3], env)?, eval_num(args[4], env)?, eval_num(args[5], env)?);
                let b_segs = opt_num(opts, "bevel_segs", 3.0, env)?.round() as usize;
                let key = format!("box:{w:.5}:{h:.5}:{d:.5}:{bevel:.5}:{b_segs}:{sharp:.1}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_box(w, h, d, bevel, b_segs, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "decal" if args.len() == 5 => {
                // `decal M x y z w h [rx= ry= rz=]` — thin surface-hugging card with exact 0..1 UVs
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let (w, h) = (eval_num(args[3], env)?, eval_num(args[4], env)?);
                let key = format!("decal:{w:.5}:{h:.5}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    let hw = w * 0.5;
                    let hh = h * 0.5;
                    let verts = vec![
                        Vertex::new(Vec3::new(-hw, -hh, 0.0), Vec3::Z, Vec2::new(0.0, 1.0)),
                        Vertex::new(Vec3::new(hw, -hh, 0.0), Vec3::Z, Vec2::new(1.0, 1.0)),
                        Vertex::new(Vec3::new(hw, hh, 0.0), Vec3::Z, Vec2::new(1.0, 0.0)),
                        Vertex::new(Vec3::new(-hw, hh, 0.0), Vec3::Z, Vec2::new(0.0, 0.0)),
                    ];
                    Mesh::new(verts, vec![0, 1, 2, 0, 2, 3])
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "ball" if args.len() == 4 || args.len() == 6 => {
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let rx = eval_num(args[3], env)?;
                let (ry, rz) = if args.len() == 6 {
                    (eval_num(args[4], env)?, eval_num(args[5], env)?)
                } else {
                    (rx, rx)
                };
                let key = format!("ball:{rx:.5}:{ry:.5}:{rz:.5}:{n}");
                let mesh = self
                    .compiler
                    .get_or_build_mesh(&key, self.stats, || make_ball(rx, ry, rz, n))?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "cyl" if args.len() == 5 || args.len() == 6 => {
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let r = eval_num(args[3], env)?;
                let h = eval_num(args[4], env)?;
                let top = if args.len() == 6 { eval_num(args[5], env)? } else { r };
                let key = format!("cyl:{r:.5}:{h:.5}:{top:.5}:{bevel:.5}:{n}:{sharp:.1}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_cyl(r, h, top, bevel, n, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "ring" if args.len() == 5 => {
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let major = eval_num(args[3], env)?;
                let minor = eval_num(args[4], env)?;
                let key = format!("ring:{major:.5}:{minor:.5}:{n}");
                let mesh = self
                    .compiler
                    .get_or_build_mesh(&key, self.stats, || make_ring(major, minor, n))?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "rod" | "beam" if args.len() == 7 || args.len() == 8 => {
                let a = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let b = Vec3::new(eval_num(args[3], env)?, eval_num(args[4], env)?, eval_num(args[5], env)?);
                let (frame, len) = endpoint_frame(a, b)?;
                let r = eval_num(args[6], env)?;
                let r2 = if args.len() == 8 { eval_num(args[7], env)? } else { r };
                let mesh = if op == "rod" {
                    let key = format!("cyl:{r:.5}:{len:.5}:{r2:.5}:{bevel:.5}:{n}:{sharp:.1}");
                    self.compiler.get_or_build_mesh(&key, self.stats, || {
                        make_cyl(r, len, r2, bevel, n, sharp)
                    })?
                } else {
                    let key = format!("box:{r:.5}:{len:.5}:{r2:.5}:{bevel:.5}:2:{sharp:.1}");
                    self.compiler.get_or_build_mesh(&key, self.stats, || {
                        make_box(r, len, r2, bevel, 2, sharp)
                    })?
                };
                Ok((mesh, frame * rot_scale))
            }
            "lathe" if args.len() >= 2 => {
                let pts = parse_vec2_list(args, env)?;
                let key = blake3::hash(format!("lathe:{n}:{sharp:.1}:{pts:?}").as_bytes())
                    .to_hex()
                    .to_string();
                let mesh = self
                    .compiler
                    .get_or_build_mesh(&key, self.stats, || make_lathe(&pts, n, sharp))?;
                Ok((mesh, rot_scale))
            }
            "extrude" if args.len() >= 4 => {
                let depth = eval_num(args[0], env)?;
                let twist = opt_num(opts, "twist", 0.0, env)?;
                let top = opt_num(opts, "top", 1.0, env)?;
                let pts = parse_vec2_list(&args[1..], env)?;
                let key = blake3::hash(
                    format!("extrude:{depth:.5}:{bevel:.5}:{twist:.3}:{top:.4}:{n}:{sharp:.1}:{pts:?}")
                        .as_bytes(),
                )
                .to_hex()
                .to_string();
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_extrude(&pts, depth, bevel, twist, top, n, sharp)
                })?;
                Ok((mesh, rot_scale))
            }
            "disc" if args.len() == 4 => {
                // `disc M x y z r [inner_r=0] [h=0.004] [n=48] [sharp=50]`
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let r = eval_num(args[3], env)?;
                let inner_r = opt_num(opts, "inner_r", 0.0, env)?.max(0.0);
                let h = opt_num(opts, "h", 0.004, env)?.max(1e-4);
                let key = format!("disc:{r:.5}:{inner_r:.5}:{h:.5}:{n}:{sharp:.1}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_disc(r, inner_r, h, n, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "band" if args.len() == 5 => {
                // `band M x y z r h [thickness=0.01] [n=48] [start=0] [span=360] [sharp=50]`
                let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                let r = eval_num(args[3], env)?;
                let h = eval_num(args[4], env)?;
                let thickness = opt_num(opts, "thickness", 0.01, env)?;
                let start_deg = opt_num(opts, "start", 0.0, env)?;
                let span_deg = opt_num(opts, "span", 360.0, env)?;
                let key = format!(
                    "band:{r:.5}:{h:.5}:{thickness:.5}:{n}:{start_deg:.2}:{span_deg:.2}:{sharp:.1}"
                );
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_band(r, h, thickness, n, start_deg, span_deg, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "tube" if args.len() >= 3 => {
                let default_r = eval_num(args[0], env)?;
                let aspect = opt_num(opts, "aspect", 1.0, env)?.clamp(0.05, 20.0);
                let roll_deg = opt_num(opts, "roll", 0.0, env)?;
                let is_default_xsec = (aspect - 1.0).abs() < 1e-5 && roll_deg.abs() < 1e-5;
                let mut ctrl_pts = Vec::with_capacity(args.len() - 1);
                let mut ctrl_radii = Vec::with_capacity(args.len() - 1);
                let mut has_custom_r = false;
                for tok in &args[1..] {
                    let colon_parts = split_top_level(tok, b':');
                    let (xyz_part, r_val) = if colon_parts.len() == 2 {
                        has_custom_r = true;
                        (colon_parts[0].as_str(), eval_num(colon_parts[1].trim(), env)?)
                    } else if colon_parts.len() == 1 {
                        (*tok, default_r)
                    } else {
                        return Err(IrError::Compile(format!(
                            "tube point expects `x,y,z` or `x,y,z:r`; got '{tok}'"
                        )));
                    };
                    let parts = split_top_level(xyz_part, b',');
                    if parts.len() != 3 {
                        return Err(IrError::Compile(format!(
                            "tube point expects 3 coordinates `x,y,z`; got '{tok}'"
                        )));
                    }
                    ctrl_pts.push(Vec3::new(
                        eval_num(parts[0].trim(), env)?,
                        eval_num(parts[1].trim(), env)?,
                        eval_num(parts[2].trim(), env)?,
                    ));
                    ctrl_radii.push(r_val);
                }
                if !has_custom_r {
                    let key_str = if is_default_xsec {
                        format!("tube:{default_r:.5}:{n}:{sharp:.1}:{ctrl_pts:?}")
                    } else {
                        format!("tube:{default_r:.5}:{aspect:.4}:{roll_deg:.3}:{n}:{sharp:.1}:{ctrl_pts:?}")
                    };
                    let key = blake3::hash(key_str.as_bytes()).to_hex().to_string();
                    let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                        let path = catmull_rom_path(&ctrl_pts, 6)?;
                        let prof = if is_default_xsec {
                            circle_profile(default_r, n)
                        } else {
                            ellipse_profile(default_r, default_r * aspect, n)
                        };
                        let scales = vec![1.0; path.len()];
                        let twists = vec![roll_deg.to_radians(); path.len()];
                        sweep_profile_along_path(&path, &prof, &scales, &twists, true, sharp)
                    })?;
                    Ok((mesh, rot_scale))
                } else {
                    let ctrl_pairs: Vec<(Vec3, f32)> = ctrl_pts.into_iter().zip(ctrl_radii).collect();
                    let key_str = if is_default_xsec {
                        format!("tube_taper:{n}:{sharp:.1}:{ctrl_pairs:?}")
                    } else {
                        format!("tube_taper:{aspect:.4}:{roll_deg:.3}:{n}:{sharp:.1}:{ctrl_pairs:?}")
                    };
                    let key = blake3::hash(key_str.as_bytes()).to_hex().to_string();
                    let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                        let (path, scales) = catmull_rom_path_with_radii(&ctrl_pairs, 6)?;
                        let prof = if is_default_xsec {
                            circle_profile(1.0, n)
                        } else {
                            ellipse_profile(1.0, aspect, n)
                        };
                        let twists = vec![roll_deg.to_radians(); path.len()];
                        sweep_profile_along_path(&path, &prof, &scales, &twists, true, sharp)
                    })?;
                    Ok((mesh, rot_scale))
                }
            }
            "sweep" if args.len() == 5 => {
                let count = eval_num(args[0], env)?.round().clamp(2.0, 256.0) as usize;
                let er = parse_expr(args[1])?;
                let ex = parse_expr(args[2])?;
                let ey = parse_expr(args[3])?;
                let ez = parse_expr(args[4])?;
                let mut path = Vec::with_capacity(count + 1);
                let mut radii = Vec::with_capacity(count + 1);
                for i in 0..=count {
                    let u = i as f64 / count as f64;
                    let mut u_env = env.clone();
                    u_env.set("u", Value::Num(u));
                    radii.push(eval_expr(&er, &u_env)?.as_num()? as f32);
                    path.push(Vec3::new(
                        eval_expr(&ex, &u_env)?.as_num()? as f32,
                        eval_expr(&ey, &u_env)?.as_num()? as f32,
                        eval_expr(&ez, &u_env)?.as_num()? as f32,
                    ));
                }
                let key = blake3::hash(format!("sweep:{n}:{sharp:.1}:{path:?}:{radii:?}").as_bytes())
                    .to_hex()
                    .to_string();
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    let prof = circle_profile(1.0, n);
                    let twists = vec![0.0; path.len()];
                    sweep_profile_along_path(&path, &prof, &radii, &twists, true, sharp)
                })?;
                Ok((mesh, rot_scale))
            }
            "loft" | "sweep_profile" => {
                // `loft x,y x,y ... : x,y,z x,y,z ... [twist=0] [top=1]`
                let colon = args
                    .iter()
                    .position(|&a| a == ":")
                    .ok_or_else(|| IrError::Compile("loft requires `:` separating 2D profile from 3D path".into()))?;
                let prof = parse_vec2_list(&args[..colon], env)?;
                let ctrl = parse_vec3_list(&args[colon + 1..], env)?;
                let twist_deg = opt_num(opts, "twist", 0.0, env)?;
                let top = opt_num(opts, "top", 1.0, env)?;
                let key = blake3::hash(
                    format!("loft:{twist_deg:.3}:{top:.4}:{sharp:.1}:{prof:?}:{ctrl:?}").as_bytes(),
                )
                .to_hex()
                .to_string();
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    let path = catmull_rom_path(&ctrl, 6)?;
                    let m = path.len();
                    let scales: Vec<f32> = (0..m)
                        .map(|i| 1.0 + (top - 1.0) * (i as f32 / (m - 1) as f32))
                        .collect();
                    let twists: Vec<f32> = (0..m)
                        .map(|i| (twist_deg * (i as f32 / (m - 1) as f32)).to_radians())
                        .collect();
                    sweep_profile_along_path(&path, &prof, &scales, &twists, true, sharp)
                })?;
                Ok((mesh, rot_scale))
            }
            "surface" if args.len() == 5 => {
                let nu = eval_num(args[0], env)?.round().clamp(2.0, 128.0) as usize;
                let nv = eval_num(args[1], env)?.round().clamp(2.0, 128.0) as usize;
                let flip = opt_num(opts, "flip", 0.0, env)? > 0.5;
                let ex = parse_expr(args[2])?;
                let ey = parse_expr(args[3])?;
                let ez = parse_expr(args[4])?;
                let mut grid = Vec::with_capacity((nu + 1) * (nv + 1));
                for iv in 0..=nv {
                    let v = iv as f64 / nv as f64;
                    for iu in 0..=nu {
                        let u = iu as f64 / nu as f64;
                        let mut uv_env = env.clone();
                        uv_env.set("u", Value::Num(u));
                        uv_env.set("v", Value::Num(v));
                        let p = Vec3::new(
                            eval_expr(&ex, &uv_env)?.as_num()? as f32,
                            eval_expr(&ey, &uv_env)?.as_num()? as f32,
                            eval_expr(&ez, &uv_env)?.as_num()? as f32,
                        );
                        grid.push((p, Vec2::new(u as f32, v as f32)));
                    }
                }
                let key_str = if flip {
                    format!("surface_flip:{nu}:{nv}:{grid:?}")
                } else {
                    format!("surface:{nu}:{nv}:{grid:?}")
                };
                let key = blake3::hash(key_str.as_bytes()).to_hex().to_string();
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    let verts: Vec<Vertex> = grid
                        .iter()
                        .map(|&(p, uv)| Vertex::new(p, Vec3::Y, uv))
                        .collect();
                    let stride = (nu + 1) as u32;
                    let mut indices = Vec::with_capacity(nu * nv * 6);
                    for iv in 0..nv as u32 {
                        for iu in 0..nu as u32 {
                            let a = iv * stride + iu;
                            let b = a + 1;
                            let c = a + stride;
                            let d = c + 1;
                            if flip {
                                indices.extend_from_slice(&[a, b, c, b, d, c]);
                            } else {
                                indices.extend_from_slice(&[a, c, b, b, c, d]);
                            }
                        }
                    }
                    Mesh::new(verts, indices)?.with_split_normals(85.0)
                })?;
                Ok((mesh, rot_scale))
            }
            "catenary" if args.len() == 8 => {
                // `catenary M r ax ay az bx by bz sag`
                let r = eval_num(args[0], env)?;
                let a = Vec3::new(eval_num(args[1], env)?, eval_num(args[2], env)?, eval_num(args[3], env)?);
                let b = Vec3::new(eval_num(args[4], env)?, eval_num(args[5], env)?, eval_num(args[6], env)?);
                let sag = eval_num(args[7], env)?;
                let segs = opt_num(opts, "segs", 20.0, env)?.round() as usize;
                let key = format!("cat:{a:?}:{b:?}:{r:.5}:{sag:.5}:{segs}:{n}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_catenary(a, b, r, sag, segs, n)
                })?;
                Ok((mesh, rot_scale))
            }
            "branch" if args.len() >= 2 => {
                // `branch M height base_radius [depth=4] [spread=36] [seed=1]`
                let height = eval_num(args[0], env)?;
                let r = eval_num(args[1], env)?;
                let depth = opt_num(opts, "depth", 4.0, env)?.round() as usize;
                let spread = opt_num(opts, "spread", 36.0, env)?;
                let seed = opt_num(opts, "seed", 1.0, env)?.round() as u32;
                let pos = if args.len() >= 5 {
                    Vec3::new(eval_num(args[2], env)?, eval_num(args[3], env)?, eval_num(args[4], env)?)
                } else {
                    Vec3::ZERO
                };
                let key = format!("branch:{height:.4}:{r:.4}:{depth}:{spread:.2}:{seed}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_branch_tree(height, r, depth, spread, seed)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "relief_mesh" if args.len() == 7 || args.len() == 4 => {
                // `relief_mesh M tex_name x y z w h depth [res=144] [circle=0|1] [base=0.02] [smooth=1]`
                // or `relief_mesh M tex_name w h depth [...]`
                let tex_tok = strip_quotes(args[0]);
                let &tid = self.tex_map.get(tex_tok).ok_or_else(|| {
                    IrError::Compile(format!("relief_mesh: unknown texture '{tex_tok}'"))
                })?;
                let tex = Arc::clone(&self.textures[tid as usize]);
                let (pos, w, h, depth) = if args.len() == 7 {
                    (
                        Vec3::new(
                            eval_num(args[1], env)?,
                            eval_num(args[2], env)?,
                            eval_num(args[3], env)?,
                        ),
                        eval_num(args[4], env)?,
                        eval_num(args[5], env)?,
                        eval_num(args[6], env)?,
                    )
                } else {
                    (
                        Vec3::ZERO,
                        eval_num(args[1], env)?,
                        eval_num(args[2], env)?,
                        eval_num(args[3], env)?,
                    )
                };
                let res = opt_num(opts, "res", 144.0, env)?.round().clamp(16.0, 384.0) as usize;
                let circle = opt_num(opts, "circle", 0.0, env)? > 0.5;
                let base_thick = opt_num(opts, "base", 0.018, env)?.max(0.0);
                let smooth = opt_num(opts, "smooth", 1.0, env)?.round().clamp(0.0, 6.0) as usize;
                let tex_hash = blake3::hash(&tex.rgba).to_hex();
                let key = format!(
                    "relief:{}:{}:{}x{}:{w:.5}:{h:.5}:{depth:.5}:{res}:{circle}:{base_thick:.5}:{smooth}",
                    tex.name, tex_hash, tex.width, tex.height
                );
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_relief_mesh(
                        &tex.rgba,
                        tex.width,
                        tex.height,
                        w,
                        h,
                        depth,
                        res,
                        circle,
                        base_thick,
                        smooth,
                    )
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "cutout_mesh" if args.len() == 7 || args.len() == 4 => {
                // `cutout_mesh M tex_name x y z w h thick [res=224] [bevel=0.55] [sculpt=0.35] [alpha_cut=0.5]`
                // or `cutout_mesh M tex_name w h thick [...]`
                let tex_tok = strip_quotes(args[0]);
                let &tid = self.tex_map.get(tex_tok).ok_or_else(|| {
                    IrError::Compile(format!("cutout_mesh: unknown texture '{tex_tok}'"))
                })?;
                let tex = Arc::clone(&self.textures[tid as usize]);
                let (pos, w, h, thick) = if args.len() == 7 {
                    (
                        Vec3::new(
                            eval_num(args[1], env)?,
                            eval_num(args[2], env)?,
                            eval_num(args[3], env)?,
                        ),
                        eval_num(args[4], env)?,
                        eval_num(args[5], env)?,
                        eval_num(args[6], env)?,
                    )
                } else {
                    (
                        Vec3::ZERO,
                        eval_num(args[1], env)?,
                        eval_num(args[2], env)?,
                        eval_num(args[3], env)?,
                    )
                };
                let res = opt_num(opts, "res", 224.0, env)?.round().clamp(24.0, 320.0) as usize;
                let bevel = opt_num(opts, "bevel", 0.55, env)?.clamp(0.0, 1.0);
                let sculpt = opt_num(opts, "sculpt", 0.35, env)?.clamp(0.0, 1.0);
                let alpha_cut = opt_num(opts, "alpha_cut", 0.5, env)?.clamp(0.05, 0.95);
                let tex_hash = blake3::hash(&tex.rgba).to_hex();
                let key = format!(
                    "cutout:{}:{}:{}x{}:{w:.5}:{h:.5}:{thick:.5}:{res}:{bevel:.3}:{sculpt:.3}:{alpha_cut:.3}",
                    tex.name, tex_hash, tex.width, tex.height
                );
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_cutout_mesh(
                        &tex.rgba,
                        tex.width,
                        tex.height,
                        w,
                        h,
                        thick,
                        res,
                        bevel,
                        sculpt,
                        alpha_cut,
                    )
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            _ => Err(IrError::Compile(format!(
                "invalid arguments for shape '{op}' (got {} args)",
                args.len()
            ))),
        }
    }
}

fn eval_num(s: &str, env: &EvalContext) -> Result<f32> {
    Ok(eval_expr(&parse_expr(s)?, env)?.as_num()? as f32)
}

fn opt_num(opts: &[(&str, &str)], key: &str, default: f32, env: &EvalContext) -> Result<f32> {
    if let Some((_, v)) = opts.iter().find(|(k, _)| *k == key) {
        eval_num(v, env)
    } else {
        Ok(default)
    }
}

fn parse_rot_scale(opts: &[(&str, &str)], env: &EvalContext) -> Result<Mat4> {
    let s = opt_num(opts, "s", 1.0, env)?;
    let sx = s * opt_num(opts, "sx", 1.0, env)?;
    let sy = s * opt_num(opts, "sy", 1.0, env)?;
    let sz = s * opt_num(opts, "sz", 1.0, env)?;
    let rx = opt_num(opts, "rx", 0.0, env)?.to_radians();
    let ry = opt_num(opts, "ry", 0.0, env)?.to_radians();
    let rz = opt_num(opts, "rz", 0.0, env)?.to_radians();
    let rot = Mat4::from_rotation_y(ry) * Mat4::from_rotation_x(rx) * Mat4::from_rotation_z(rz);
    Ok(rot * Mat4::from_scale(Vec3::new(sx, sy, sz)))
}

fn parse_transform_mat(args: &[&str], opts: &[(&str, &str)], env: &EvalContext) -> Result<Mat4> {
    let trans = if args.len() == 3 {
        Mat4::from_translation(Vec3::new(
            eval_num(args[0], env)?,
            eval_num(args[1], env)?,
            eval_num(args[2], env)?,
        ))
    } else if args.is_empty() {
        Mat4::IDENTITY
    } else {
        return Err(IrError::Compile(format!(
            "expected 0 or 3 position coordinates, got {}",
            args.len()
        )));
    };
    Ok(trans * parse_rot_scale(opts, env)?)
}

fn split_top_level(s: &str, sep: u8) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            c if c == sep && depth == 0 => {
                out.push(s[start..i].to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].to_string());
    out
}

fn split_range_outside_parens(s: &str) -> Option<Vec<String>> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'.' => {
                parts.push(s[start..i].to_string());
                i += 2;
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if parts.is_empty() {
        return None;
    }
    parts.push(s[start..].to_string());
    Some(parts)
}

fn annotate_err(err: IrError, ctx: &str, line: usize) -> IrError {
    let msg = err.to_string();
    if msg.contains("in '") && msg.contains("line ") {
        return err;
    }
    let clean = msg.strip_prefix("Compile error: ").unwrap_or(&msg);
    IrError::Compile(format!("in '{ctx}' line {line}: {clean}"))
}

fn parse_for_pairs(args: &[&str]) -> Result<Vec<(String, String)>> {
    let mut pairs = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let var = args[i].to_string();
        i += 1;
        if i >= args.len() {
            return Err(IrError::Compile(format!(
                "for variable '{var}' is missing an iteration range or list"
            )));
        }
        let mut spec = args[i].to_string();
        i += 1;
        while i < args.len() {
            let trimmed_end = spec.trim_end();
            let next = args[i];
            if trimmed_end.ends_with(',') || next.starts_with(',') {
                spec.push_str(next);
                i += 1;
            } else {
                break;
            }
        }
        pairs.push((var, spec));
    }
    if pairs.is_empty() {
        return Err(IrError::Compile("for requires pairs of `var spec`".into()));
    }
    Ok(pairs)
}

fn parse_paint_remaps(args: &[&str]) -> Result<Vec<(String, String)>> {
    let mut flat: Vec<String> = Vec::new();
    for &tok in args {
        if tok == "->" {
            flat.push("->".to_string());
        } else if let Some(pos) = tok.find("->") {
            let lhs = &tok[..pos];
            let rhs = &tok[pos + 2..];
            if !lhs.is_empty() {
                flat.push(lhs.to_string());
            }
            flat.push("->".to_string());
            if !rhs.is_empty() {
                flat.push(rhs.to_string());
            }
        } else {
            flat.push(tok.to_string());
        }
    }
    if flat.len() % 3 != 0 {
        return Err(IrError::Compile(
            "paint remap expects `paint old -> new [old2 -> new2 ...] { ... }`".into(),
        ));
    }
    let mut out = Vec::with_capacity(flat.len() / 3);
    for chunk in flat.chunks_exact(3) {
        if chunk[1] != "->" {
            return Err(IrError::Compile(format!(
                "paint remap expects `old -> new`, got `{} {} {}`",
                chunk[0], chunk[1], chunk[2]
            )));
        }
        out.push((chunk[0].clone(), chunk[2].clone()));
    }
    Ok(out)
}

fn eval_for_spec(spec: &str, env: &EvalContext) -> Result<Vec<Value>> {
    if let Some(parts) = split_range_outside_parens(spec) {
        if parts.len() == 2 || parts.len() == 3 {
            let start = eval_expr(&parse_expr(&parts[0])?, env)?.as_num()?;
            let end = eval_expr(&parse_expr(&parts[1])?, env)?.as_num()?;
            let step = if parts.len() == 3 {
                eval_expr(&parse_expr(&parts[2])?, env)?.as_num()?
            } else if end >= start {
                1.0
            } else {
                -1.0
            };
            if step.abs() < 1e-9 {
                return Err(IrError::Compile("for range step cannot be zero".into()));
            }
            let mut vals = Vec::new();
            let mut cur = start;
            let eps = step.abs() * 1e-6;
            while (step > 0.0 && cur <= end + eps) || (step < 0.0 && cur >= end - eps) {
                vals.push(Value::Num(cur));
                if vals.len() > 10_000 {
                    return Err(IrError::Compile("for range exceeded 10000 steps".into()));
                }
                cur += step;
            }
            return Ok(vals);
        }
    }
    if spec.contains(',') {
        let items = split_top_level(spec, b',');
        return Ok(items
            .into_iter()
            .filter(|item| !item.trim().is_empty())
            .map(|item| eval_expr(&parse_expr(item.trim())?, env))
            .collect::<studio_lang::Result<_>>()?);
    }
    let n = eval_num(spec, env)?.round() as i32;
    if !(0..=10_000).contains(&n) {
        return Err(IrError::Compile("for loop count must be 0..10000".into()));
    }
    Ok((0..n).map(|i| Value::Num(i as f64)).collect())
}

fn parse_vec2_list(words: &[&str], env: &EvalContext) -> Result<Vec<Vec2>> {
    let mut out = Vec::with_capacity(words.len());
    for w in words {
        let parts = split_top_level(w, b',');
        if parts.len() != 2 {
            return Err(IrError::Compile(format!("expected x,y coordinate pair, got '{w}'")));
        }
        out.push(Vec2::new(eval_num(&parts[0], env)?, eval_num(&parts[1], env)?));
    }
    Ok(out)
}

fn parse_vec3_list(words: &[&str], env: &EvalContext) -> Result<Vec<Vec3>> {
    let mut out = Vec::with_capacity(words.len());
    for w in words {
        let parts = split_top_level(w, b',');
        if parts.len() != 3 {
            return Err(IrError::Compile(format!("expected x,y,z triple, got '{w}'")));
        }
        out.push(Vec3::new(
            eval_num(&parts[0], env)?,
            eval_num(&parts[1], env)?,
            eval_num(&parts[2], env)?,
        ));
    }
    Ok(out)
}

fn collect_sdf_for_pairs(
    pairs: &[(String, String)],
    body: &[Statement],
    env: &EvalContext,
    out: &mut Vec<SdfNode>,
) -> Result<()> {
    let (var, spec) = &pairs[0];
    let rest = &pairs[1..];
    let seq = eval_for_spec(spec, env)?;
    for val in seq {
        let mut child_env = env.clone();
        child_env.set(var.as_str(), val);
        if rest.is_empty() {
            collect_sdf_children(body, &child_env, out)?;
        } else {
            collect_sdf_for_pairs(rest, body, &child_env, out)?;
        }
    }
    Ok(())
}

fn collect_sdf_children(
    stmts: &[Statement],
    env: &EvalContext,
    out: &mut Vec<SdfNode>,
) -> Result<()> {
    let mut local_env = env.clone();
    let mut prev_if: Option<bool> = None;
    for s in stmts {
        let (args, _) = s.split_fields();
        match s.op.as_str() {
            "let" => {
                prev_if = None;
                let (var, rhs) = parse_let_or_assign_rhs(&s.words)?;
                let v = eval_expr(&parse_expr(&rhs)?, &local_env)?;
                local_env.set(var, v);
            }
            "for" => {
                prev_if = None;
                let pairs = parse_for_pairs(&args)?;
                let body = s.block_stmts()?;
                collect_sdf_for_pairs(&pairs, body, &local_env, out)?;
            }
            "if" => {
                if s.words.is_empty() {
                    return Err(IrError::Compile("sdf if needs condition".into()));
                }
                let cond_src = s.words.join(" ");
                let cond = eval_num(&cond_src, &local_env)?;
                if cond != 0.0 {
                    collect_sdf_children(s.block_stmts()?, &local_env, out)?;
                    prev_if = Some(true);
                } else {
                    prev_if = Some(false);
                }
            }
            "else" if prev_if.is_some() => {
                if s.words.is_empty() {
                    if prev_if == Some(false) {
                        collect_sdf_children(s.block_stmts()?, &local_env, out)?;
                    }
                    prev_if = None;
                } else if s.words.first().map(|w| w.as_str()) == Some("if") && s.words.len() >= 2 {
                    if prev_if == Some(false) {
                        let cond_src = s.words[1..].join(" ");
                        let cond = eval_num(&cond_src, &local_env)?;
                        if cond != 0.0 {
                            collect_sdf_children(s.block_stmts()?, &local_env, out)?;
                            prev_if = Some(true);
                        }
                    }
                } else {
                    return Err(IrError::Compile("invalid sdf if/else syntax".into()));
                }
            }
            _ => {
                prev_if = None;
                out.push(parse_sdf_stmt(s, &local_env)?);
            }
        }
    }
    Ok(())
}

fn parse_sdf_block(stmts: &[Statement], env: &EvalContext) -> Result<SdfNode> {
    let mut children = Vec::new();
    collect_sdf_children(stmts, env, &mut children)?;
    if children.is_empty() {
        return Err(IrError::Compile("sdf block must contain at least one primitive".into()));
    }
    if children.len() == 1 {
        Ok(children.pop().unwrap())
    } else {
        Ok(SdfNode::Union(children))
    }
}

fn parse_sdf_stmt(stmt: &Statement, env: &EvalContext) -> Result<SdfNode> {
    let (args, opts) = stmt.split_fields();
    let op = stmt.op.as_str();
    let base = match op {
        "ball" if args.len() == 4 || args.len() == 6 => {
            let c = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
            let rx = eval_num(args[3], env)?;
            let radii = if args.len() == 6 {
                Vec3::new(rx, eval_num(args[4], env)?, eval_num(args[5], env)?)
            } else {
                Vec3::splat(rx)
            };
            SdfNode::Ball { center: c, radii }
        }
        "box" if args.len() == 6 => {
            let c = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
            let half = Vec3::new(eval_num(args[3], env)?, eval_num(args[4], env)?, eval_num(args[5], env)?) * 0.5;
            let round = opt_num(&opts, "bevel", opt_num(&opts, "r", 0.0, env)?, env)?;
            SdfNode::Box { center: c, half, round }
        }
        "capsule" if args.len() == 7 => {
            let a = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
            let b = Vec3::new(eval_num(args[3], env)?, eval_num(args[4], env)?, eval_num(args[5], env)?);
            let r = eval_num(args[6], env)?;
            SdfNode::Capsule { a, b, r }
        }
        "torus" | "ring" if args.len() == 5 => {
            let c = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
            SdfNode::Torus {
                center: c,
                major: eval_num(args[3], env)?,
                minor: eval_num(args[4], env)?,
            }
        }
        "cyl" if args.len() == 5 => {
            let c = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
            SdfNode::Cylinder {
                center: c,
                radius: eval_num(args[3], env)?,
                half_h: eval_num(args[4], env)? * 0.5,
                round: opt_num(&opts, "bevel", 0.0, env)?,
            }
        }
        "cone" if args.len() == 6 => {
            let c = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
            SdfNode::Cone {
                center: c,
                r_bot: eval_num(args[3], env)?,
                r_top: eval_num(args[4], env)?,
                half_h: eval_num(args[5], env)? * 0.5,
            }
        }
        "union" => {
            let mut kids = Vec::new();
            collect_sdf_children(stmt.block_stmts()?, env, &mut kids)?;
            SdfNode::Union(kids)
        }
        "smin" | "smooth_union" => {
            let k = eval_num(args.first().copied().unwrap_or("0.05"), env)?;
            let mut kids = Vec::new();
            collect_sdf_children(stmt.block_stmts()?, env, &mut kids)?;
            SdfNode::SmoothUnion { k, children: kids }
        }
        "diff" | "sdiff" => {
            let k = if op == "sdiff" {
                eval_num(args.first().copied().unwrap_or("0.03"), env)?
            } else {
                0.0
            };
            let mut kids = Vec::new();
            collect_sdf_children(stmt.block_stmts()?, env, &mut kids)?;
            if kids.len() < 2 {
                return Err(IrError::Compile(format!("sdf {op} needs >= 2 children")));
            }
            let first = kids.remove(0);
            let sub = if kids.len() == 1 {
                kids.pop().unwrap()
            } else {
                SdfNode::Union(kids)
            };
            if k > 0.0 {
                SdfNode::SmoothDiff {
                    k,
                    a: Box::new(first),
                    b: Box::new(sub),
                }
            } else {
                SdfNode::Diff {
                    a: Box::new(first),
                    b: Box::new(sub),
                }
            }
        }
        "intersect" | "sinter" => {
            let mut kids = Vec::new();
            collect_sdf_children(stmt.block_stmts()?, env, &mut kids)?;
            if op == "sinter" {
                let k = eval_num(args.first().copied().unwrap_or("0.03"), env)?;
                SdfNode::SmoothIntersect { k, children: kids }
            } else {
                SdfNode::Intersect(kids)
            }
        }
        "round" => {
            let r = eval_num(args.first().ok_or_else(|| IrError::Compile("sdf round needs radius".into()))?, env)?;
            SdfNode::Round {
                radius: r,
                child: Box::new(parse_sdf_block(stmt.block_stmts()?, env)?),
            }
        }
        "onion" => {
            let t = eval_num(args.first().ok_or_else(|| IrError::Compile("sdf onion needs thickness".into()))?, env)?;
            SdfNode::Onion {
                thickness: t,
                child: Box::new(parse_sdf_block(stmt.block_stmts()?, env)?),
            }
        }
        "mirror" => {
            let spec = args.first().copied().unwrap_or("x");
            let axes = [spec.contains('x'), spec.contains('y'), spec.contains('z')];
            SdfNode::Mirror {
                axes,
                child: Box::new(parse_sdf_block(stmt.block_stmts()?, env)?),
            }
        }
        "displace" => {
            // `displace fbm|ridged|voronoi|noise freq amp [seed=0] { ... }`
            if args.len() != 3 {
                return Err(IrError::Compile(
                    "sdf displace expects: displace fbm|ridged|voronoi|noise freq amp [seed=0] { ... }".into(),
                ));
            }
            let kind = match args[0] {
                "fbm" => NoiseKind::Fbm,
                "ridged" => NoiseKind::Ridged,
                "voronoi" => NoiseKind::Voronoi,
                "noise" => NoiseKind::Noise,
                other => return Err(IrError::Compile(format!("unknown displace noise '{other}'"))),
            };
            let seed_val = opt_num(&opts, "seed", 0.0, env)?;
            let seed_vec = if seed_val.abs() < 1e-9 {
                Vec3::ZERO
            } else {
                let h = blake3::hash(&seed_val.to_bits().to_le_bytes());
                let b = h.as_bytes();
                let u0 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / u32::MAX as f32;
                let u1 = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as f32 / u32::MAX as f32;
                let u2 = u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as f32 / u32::MAX as f32;
                Vec3::new((u0 - 0.5) * 200.0, (u1 - 0.5) * 200.0, (u2 - 0.5) * 200.0)
            };
            SdfNode::Displace {
                kind,
                freq: eval_num(args[1], env)?,
                amp: eval_num(args[2], env)?,
                seed: seed_vec,
                child: Box::new(parse_sdf_block(stmt.block_stmts()?, env)?),
            }
        }
        "cyl" => {
            return Err(IrError::Compile(format!(
                "sdf cyl expects 5 arguments (x y z r h), got {}; for tapered cylinder use `cone x y z r_bot r_top h`",
                args.len()
            )))
        }
        "cone" => {
            return Err(IrError::Compile(format!(
                "sdf cone expects 6 arguments (x y z r_bot r_top h), got {}",
                args.len()
            )))
        }
        "ball" => {
            return Err(IrError::Compile(format!(
                "sdf ball expects 4 arguments (x y z r) or 6 arguments (x y z rx ry rz), got {}",
                args.len()
            )))
        }
        "box" => {
            return Err(IrError::Compile(format!(
                "sdf box expects 6 arguments (x y z sx sy sz), got {}",
                args.len()
            )))
        }
        "capsule" => {
            return Err(IrError::Compile(format!(
                "sdf capsule expects 7 arguments (ax ay az bx by bz r), got {}",
                args.len()
            )))
        }
        "torus" | "ring" => {
            return Err(IrError::Compile(format!(
                "sdf {op} expects 5 arguments (x y z major minor), got {}",
                args.len()
            )))
        }
        other => return Err(IrError::Compile(format!("unknown sdf op '{other}'"))),
    };

    // Optional transform wrapper on any SDF node
    let has_rot_scale = opts
        .iter()
        .any(|(k, _)| matches!(*k, "rx" | "ry" | "rz" | "s"));
    if has_rot_scale {
        let s = opt_num(&opts, "s", 1.0, env)?.abs().max(1e-4);
        let rx = opt_num(&opts, "rx", 0.0, env)?.to_radians();
        let ry = opt_num(&opts, "ry", 0.0, env)?.to_radians();
        let rz = opt_num(&opts, "rz", 0.0, env)?.to_radians();
        let m = Mat4::from_rotation_y(ry) * Mat4::from_rotation_x(rx) * Mat4::from_rotation_z(rz)
            * Mat4::from_scale(Vec3::splat(s));
        Ok(SdfNode::Transform {
            inv: m.inverse(),
            scale: s,
            child: Box::new(base),
        })
    } else {
        Ok(base)
    }
}

fn parse_subd_block(stmts: &[Statement], env: &EvalContext) -> Result<ControlCage> {
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut creases = BTreeMap::new();
    for s in stmts {
        let (args, _) = s.split_fields();
        match s.op.as_str() {
            "v" if args.len() == 3 => {
                positions.push(Vec3::new(
                    eval_num(args[0], env)?,
                    eval_num(args[1], env)?,
                    eval_num(args[2], env)?,
                ));
            }
            "f" if args.len() >= 3 => {
                let mut face = Vec::with_capacity(args.len());
                for a in args {
                    face.push(eval_num(a, env)?.round() as usize);
                }
                faces.push(face);
            }
            "crease" if args.len() == 3 => {
                let a = eval_num(args[0], env)?.round() as usize;
                let b = eval_num(args[1], env)?.round() as usize;
                let sh = eval_num(args[2], env)?;
                let key = if a < b { (a, b) } else { (b, a) };
                creases.insert(key, sh);
            }
            other => {
                return Err(IrError::Compile(format!(
                    "subd expects `v x y z`, `f i0 i1 ...`, or `crease a b s`; got '{other}'"
                )))
            }
        }
    }
    Ok(ControlCage {
        positions,
        faces,
        creases,
    })
}

fn parse_mirror_axis(opts: &[(&str, &str)]) -> Result<Option<usize>> {
    if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "mirror") {
        let low = v.to_lowercase();
        match low.as_str() {
            "x" => Ok(Some(0)),
            "y" => Ok(Some(1)),
            "z" => Ok(Some(2)),
            "none" | "0" => Ok(None),
            other => Err(IrError::Compile(format!(
                "mirror= expects x, y, or z; got '{other}'"
            ))),
        }
    } else {
        Ok(None)
    }
}

fn collect_subd_loft_for_pairs(
    pairs: &[(String, String)],
    body: &[Statement],
    env: &EvalContext,
    rings: &mut Vec<Vec<Vec3>>,
    ring_creases: &mut Vec<f32>,
) -> Result<()> {
    let Some(((var, spec), rest)) = pairs.split_first() else {
        let mut child_env = env.clone();
        return collect_subd_loft_rings(body, &mut child_env, rings, ring_creases);
    };
    let seq = eval_for_spec(spec, env)?;
    for val in seq {
        let mut child_env = env.clone();
        child_env.set(var.as_str(), val);
        if rest.is_empty() {
            collect_subd_loft_rings(body, &mut child_env, rings, ring_creases)?;
        } else {
            collect_subd_loft_for_pairs(rest, body, &child_env, rings, ring_creases)?;
        }
    }
    Ok(())
}

fn collect_subd_loft_rings(
    stmts: &[Statement],
    env: &mut EvalContext,
    rings: &mut Vec<Vec<Vec3>>,
    ring_creases: &mut Vec<f32>,
) -> Result<()> {
    let mut prev_if: Option<bool> = None;
    for s in stmts {
        let (args, opts) = s.split_fields();
        match s.op.as_str() {
            "let" => {
                prev_if = None;
                let (name, expr_src) = parse_let_or_assign_rhs(&s.words)?;
                let val = eval_expr(&parse_expr(&expr_src)?, env)?;
                env.set(name, val);
            }
            "for" => {
                prev_if = None;
                let pairs = parse_for_pairs(&args)?;
                let body = s.block_stmts()?;
                collect_subd_loft_for_pairs(&pairs, body, env, rings, ring_creases)?;
            }
            "if" => {
                if s.words.is_empty() {
                    return Err(IrError::Compile("subd_loft if needs condition".into()));
                }
                let cond_src = s.words.join(" ");
                let cond = eval_num(&cond_src, env)?;
                if cond != 0.0 {
                    let mut child_env = env.clone();
                    collect_subd_loft_rings(s.block_stmts()?, &mut child_env, rings, ring_creases)?;
                    prev_if = Some(true);
                } else {
                    prev_if = Some(false);
                }
            }
            "else" if prev_if.is_some() => {
                if s.words.is_empty() {
                    if prev_if == Some(false) {
                        let mut child_env = env.clone();
                        collect_subd_loft_rings(s.block_stmts()?, &mut child_env, rings, ring_creases)?;
                    }
                    prev_if = None;
                } else if s.words.first().map(|w| w.as_str()) == Some("if") && s.words.len() >= 2 {
                    if prev_if == Some(false) {
                        let cond_src = s.words[1..].join(" ");
                        let cond = eval_num(&cond_src, env)?;
                        if cond != 0.0 {
                            let mut child_env = env.clone();
                            collect_subd_loft_rings(s.block_stmts()?, &mut child_env, rings, ring_creases)?;
                            prev_if = Some(true);
                        }
                    }
                } else {
                    return Err(IrError::Compile("invalid subd_loft if/else syntax".into()));
                }
            }
            "ring" => {
                prev_if = None;
                let crease = opt_num(&opts, "crease", 0.0, env)?;
                let opt_z = opts.iter().find(|(k, _)| *k == "z").map(|(_, v)| eval_num(v, env)).transpose()?;
                let opt_y = opts.iter().find(|(k, _)| *k == "y").map(|(_, v)| eval_num(v, env)).transpose()?;
                let opt_x = opts.iter().find(|(k, _)| *k == "x").map(|(_, v)| eval_num(v, env)).transpose()?;
                if args.len() < 2 {
                    return Err(IrError::Compile(
                        "subd_loft ring requires at least 2 points".into(),
                    ));
                }
                let mut pts = Vec::with_capacity(args.len());
                for tok in &args {
                    let parts = split_top_level(tok, b',');
                    if parts.len() == 3 {
                        pts.push(Vec3::new(
                            eval_num(parts[0].trim(), env)?,
                            eval_num(parts[1].trim(), env)?,
                            eval_num(parts[2].trim(), env)?,
                        ));
                    } else if parts.len() == 2 {
                        let a = eval_num(parts[0].trim(), env)?;
                        let b = eval_num(parts[1].trim(), env)?;
                        if let Some(z) = opt_z {
                            pts.push(Vec3::new(a, b, z));
                        } else if let Some(y) = opt_y {
                            pts.push(Vec3::new(a, y, b));
                        } else if let Some(x) = opt_x {
                            pts.push(Vec3::new(x, a, b));
                        } else {
                            return Err(IrError::Compile(
                                "2D subd_loft ring points `a,b` require z=..., y=..., or x=... plane coordinate".into(),
                            ));
                        }
                    } else {
                        return Err(IrError::Compile(format!(
                            "subd_loft ring point expects `x,y,z` or `a,b` with z=/y=/x=; got '{tok}'"
                        )));
                    }
                }
                rings.push(pts);
                ring_creases.push(crease);
            }
            other => {
                return Err(IrError::Compile(format!(
                    "subd_loft expects `ring`, `let`, `for`, or `if`; got '{other}'"
                )))
            }
        }
    }
    Ok(())
}

fn transform_aabb(aabb: Aabb, mat: Mat4) -> Aabb {
    let mut out = Aabb::empty();
    for x in [aabb.min.x, aabb.max.x] {
        for y in [aabb.min.y, aabb.max.y] {
            for z in [aabb.min.z, aabb.max.z] {
                out.expand_point(mat.transform_point3(Vec3::new(x, y, z)));
            }
        }
    }
    out
}

fn build_scene_bvh(instances: &[InstanceIr]) -> Bvh {
    let mut tris = Vec::new();
    for (idx, inst) in instances.iter().enumerate() {
        let nmat = inst.matrix.inverse().transpose();
        for (ti, tri) in inst.mesh.indices.chunks_exact(3).enumerate() {
            let va = inst.mesh.vertices[tri[0] as usize];
            let vb = inst.mesh.vertices[tri[1] as usize];
            let vc = inst.mesh.vertices[tri[2] as usize];
            tris.push(BvhTri {
                v0: inst.matrix.transform_point3(Vec3::from(va.pos)),
                v1: inst.matrix.transform_point3(Vec3::from(vb.pos)),
                v2: inst.matrix.transform_point3(Vec3::from(vc.pos)),
                n0: nmat.transform_vector3(Vec3::from(va.normal)).normalize_or_zero(),
                n1: nmat.transform_vector3(Vec3::from(vb.normal)).normalize_or_zero(),
                n2: nmat.transform_vector3(Vec3::from(vc.normal)).normalize_or_zero(),
                uv0: Vec2::from(va.uv),
                uv1: Vec2::from(vb.uv),
                uv2: Vec2::from(vc.uv),
                item_index: idx as u32,
                tri_index: ti as u32,
            });
        }
    }
    Bvh::build(tris)
}

fn strip_quotes(s: &str) -> &str {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
    {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn parse_bool_flag(s: &str, env: &EvalContext) -> Result<bool> {
    let low = strip_quotes(s).to_ascii_lowercase();
    match low.as_str() {
        "true" | "yes" | "on" => Ok(true),
        "false" | "no" | "off" => Ok(false),
        _ => Ok(eval_num(s, env)? != 0.0),
    }
}

fn parse_image_tex_stmt(
    stmt: &Statement,
    env: &EvalContext,
) -> Result<(String, Option<[f32; 4]>, bool, Option<u32>)> {
    let (args, opts) = stmt.split_fields();
    // args[0] is the texture name, args[1] is `"path"` or `image("path")`
    if args.len() < 2 {
        return Err(IrError::Compile(format!(
            "external texture '{}' expects a file path, e.g. `image {} \"path.png\"` or `tex {} image(\"path.png\")`",
            args.first().copied().unwrap_or("?"),
            args.first().copied().unwrap_or("name"),
            args.first().copied().unwrap_or("name")
        )));
    }
    let mut raw_arg = args[1].trim();
    if let Some(inner) = raw_arg
        .strip_prefix("image(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        raw_arg = inner.trim();
    }
    let path = strip_quotes(raw_arg).to_string();
    if path.is_empty() {
        return Err(IrError::Compile("image texture path cannot be empty".into()));
    }

    let mut crop: Option<[f32; 4]> = None;
    let mut is_linear = false;
    let mut max_size: Option<u32> = None;

    for (k, v) in &opts {
        match *k {
            "crop" => {
                let inner = v
                    .trim()
                    .trim_start_matches('(')
                    .trim_end_matches(')');
                let parts = split_top_level(inner, b',');
                if parts.len() != 4 {
                    return Err(IrError::Compile(format!(
                        "image crop expects 4 normalized coordinates `(u0,v0,u1,v1)`, got '{v}'"
                    )));
                }
                crop = Some([
                    eval_num(parts[0].trim(), env)?,
                    eval_num(parts[1].trim(), env)?,
                    eval_num(parts[2].trim(), env)?,
                    eval_num(parts[3].trim(), env)?,
                ]);
            }
            "linear" => {
                is_linear = parse_bool_flag(v, env)?;
            }
            "max_size" | "size" => {
                max_size = Some(eval_num(v, env)?.round().clamp(32.0, 2048.0) as u32);
            }
            other => {
                return Err(IrError::Compile(format!(
                    "image texture: unknown option '{other}'"
                )));
            }
        }
    }
    Ok((path, crop, is_linear, max_size))
}

fn file_meta_sig(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path).map_err(|e| {
        IrError::Compile(format!("asset file '{}' not found or unreadable: {e}", path.display()))
    })?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(format!("{}:{}", meta.len(), mtime))
}

fn load_envmap_file(path: &Path) -> Result<EnvMapHdr> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (width, height, rgb) = if ext == "hdr" || ext == "pic" {
        let bytes = std::fs::read(path).map_err(|e| {
            IrError::Compile(format!("failed reading HDR envmap '{}': {e}", path.display()))
        })?;
        decode_radiance_hdr(&bytes)?
    } else {
        let img = image::open(path)
            .map_err(|e| IrError::Compile(format!("failed loading envmap '{}': {e}", path.display())))?
            .to_rgb8();
        let (w, h) = img.dimensions();
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for px in img.pixels() {
            for &ch in &px.0 {
                let s = ch as f32 / 255.0;
                let lin = if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                };
                rgb.push(lin);
            }
        }
        (w, h, rgb)
    };

    let mut hasher = blake3::Hasher::new();
    hasher.update(&width.to_le_bytes());
    hasher.update(&height.to_le_bytes());
    for f in rgb.iter().step_by(17) {
        hasher.update(&f.to_bits().to_le_bytes());
    }
    let content_hash = hasher.finalize().to_hex().to_string();

    Ok(EnvMapHdr {
        width,
        height,
        rgb,
        content_hash,
    })
}

fn decode_radiance_hdr(data: &[u8]) -> Result<(u32, u32, Vec<f32>)> {
    // Skip header lines until blank line
    let mut pos = 0usize;
    while pos < data.len() {
        let line_start = pos;
        while pos < data.len() && data[pos] != b'\n' {
            pos += 1;
        }
        let line_end = if pos > line_start && data[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        if pos < data.len() {
            pos += 1;
        }
        if line_end == line_start {
            break;
        }
    }
    // Read resolution line: e.g. `-Y 512 +X 1024`
    let res_start = pos;
    while pos < data.len() && data[pos] != b'\n' {
        pos += 1;
    }
    let res_line = std::str::from_utf8(&data[res_start..pos])
        .map_err(|_| IrError::Compile("invalid UTF-8 in Radiance HDR resolution line".into()))?
        .trim();
    if pos < data.len() {
        pos += 1;
    }
    let toks: Vec<&str> = res_line.split_whitespace().collect();
    if toks.len() < 4 {
        return Err(IrError::Compile(format!(
            "invalid Radiance HDR resolution line: '{res_line}'"
        )));
    }
    let height: usize = toks[1]
        .parse()
        .map_err(|_| IrError::Compile(format!("invalid HDR height '{}'", toks[1])))?;
    let width: usize = toks[3]
        .parse()
        .map_err(|_| IrError::Compile(format!("invalid HDR width '{}'", toks[3])))?;
    if width == 0 || height == 0 || width > 8192 || height > 4096 {
        return Err(IrError::Compile(format!(
            "unsupported HDR dimensions {width}x{height}"
        )));
    }

    let mut rgb = vec![0.0f32; width * height * 3];
    let mut scanline = vec![0u8; width * 4];

    for y in 0..height {
        if pos + 4 > data.len() {
            return Err(IrError::Compile("unexpected EOF in Radiance HDR scanline".into()));
        }
        let is_new_rle = data[pos] == 2
            && data[pos + 1] == 2
            && (data[pos + 2] & 0x80) == 0
            && ((((data[pos + 2] as usize) << 8) | data[pos + 3] as usize) == width);

        if is_new_rle {
            pos += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < width {
                    if pos >= data.len() {
                        return Err(IrError::Compile("unexpected EOF in HDR RLE channel".into()));
                    }
                    let code = data[pos];
                    pos += 1;
                    if code > 128 {
                        let count = (code - 128) as usize;
                        if pos >= data.len() || x + count > width {
                            return Err(IrError::Compile("corrupt HDR RLE run".into()));
                        }
                        let val = data[pos];
                        pos += 1;
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = val;
                        }
                        x += count;
                    } else {
                        let count = code as usize;
                        if count == 0 || pos + count > data.len() || x + count > width {
                            return Err(IrError::Compile("corrupt HDR RLE literal".into()));
                        }
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = data[pos + k];
                        }
                        pos += count;
                        x += count;
                    }
                }
            }
        } else {
            let need = width * 4;
            if pos + need > data.len() {
                return Err(IrError::Compile("unexpected EOF in uncompressed HDR scanline".into()));
            }
            scanline.copy_from_slice(&data[pos..pos + need]);
            pos += need;
        }

        let row_off = y * width * 3;
        for x in 0..width {
            let r = scanline[x * 4];
            let g = scanline[x * 4 + 1];
            let b = scanline[x * 4 + 2];
            let e = scanline[x * 4 + 3];
            let dst = row_off + x * 3;
            if e == 0 {
                rgb[dst] = 0.0;
                rgb[dst + 1] = 0.0;
                rgb[dst + 2] = 0.0;
            } else {
                let scale = 2.0f32.powi(e as i32 - 136);
                rgb[dst] = r as f32 * scale;
                rgb[dst + 1] = g as f32 * scale;
                rgb[dst + 2] = b as f32 * scale;
            }
        }
    }

    Ok((width as u32, height as u32, rgb))
}
