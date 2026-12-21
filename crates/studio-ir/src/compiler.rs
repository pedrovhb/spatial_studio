use glam::{Mat3, Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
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
use studio_lang::wgsl::hex_to_linear_rgb;
use studio_lang::{
    eval_expr, parse_attach_words, parse_expr, parse_fn_decl, parse_let_binding, parse_place_words,
    parse_program, parse_project_call, parse_rig_stmt, parse_seat_words, parse_span_words,
    EvalContext, Expr, Project, Statement, Value,
};

use crate::material::compile_material_with_inheritance;
use crate::ports::{
    canonical_ports_for_aabb, canonical_ports_for_mesh, compute_attach_transform,
    compute_seat_transform, extract_isotropic_scale, orthogonalize_tangent, project_onto_bvh,
    AttachAlign, PortFrame, PortSnapKind,
};
use crate::query::CameraSpec;
use crate::rig::{parse_response_ir, parse_rig_block, resolve_rig, RigSpec};
use crate::{
    CompiledWorld, ContactKind, ContactLink, EnvMapHdr, InstanceIr, IrError, JointSpec, LightIr,
    MaterialIr, ResponseIr, Result, SkyIr, TimelineIr, TransformNode, VerifyConfig,
};

/// Optional compilation mode knobs (e.g., fast geometry-only compilation for `spatial-studio check`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CompileOptions {
    /// Skip CPU vertex-AO/curvature baking (keeps exact geometry, bounds, provenance, and content_hash).
    pub skip_ao_bake: bool,
    /// Skip decoding/rendering PBR-only 2D textures & HDRI envmaps while STILL decoding any textures
    /// referenced by geometry generators (`relief_mesh`, `cutout_mesh`).
    pub skip_pbr_textures: bool,
}

impl CompileOptions {
    pub const fn full() -> Self {
        Self {
            skip_ao_bake: false,
            skip_pbr_textures: false,
        }
    }

    pub const fn geometry_only() -> Self {
        Self {
            skip_ao_bake: true,
            skip_pbr_textures: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileStats {
    pub compile_ms: f64,
    #[serde(default)]
    pub parse_eval_ms: f64,
    #[serde(default)]
    pub assets_ms: f64,
    #[serde(default)]
    pub geom_ms: f64,
    #[serde(default)]
    pub ao_bake_ms: f64,
    #[serde(default)]
    pub ir_overhead_ms: f64,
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
    mesh_cache_noao: HashMap<String, Arc<Mesh>>,
    scatter_cache: HashMap<String, Vec<ScatterSample>>,
    pub bake_ao_rays: usize,
    pub base_dir: Option<PathBuf>,
    skip_ao_bake_active: bool,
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
            mesh_cache_noao: HashMap::new(),
            scatter_cache: HashMap::new(),
            bake_ao_rays: 12,
            base_dir: None,
            skip_ao_bake_active: false,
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
        self.compile_with_options(project, screen, time, CompileOptions::default())
    }

    pub fn compile_with_options(
        &mut self,
        project: &Project,
        screen: &str,
        time: f32,
        options: CompileOptions,
    ) -> Result<CompiledWorld> {
        let t0 = Instant::now();
        self.skip_ao_bake_active = options.skip_ao_bake;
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

        // 1.5 Evaluate top-level `const` / `let` constants, `fn` pure helper functions, `verify`, `rig`, and `response`
        let mut base_env = EvalContext::default();
        let mut globals_hasher = blake3::Hasher::new();
        let mut verify_config: Option<VerifyConfig> = None;
        let mut rig_defs: HashMap<String, RigSpec> = HashMap::new();
        let mut top_anon_rig: Option<RigSpec> = None;
        let mut response = ResponseIr::default();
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
                    "verify" => {
                        verify_config = Some(parse_verify_block(stmt, &base_env)?);
                    }
                    "rig" => {
                        let ruse = parse_rig_stmt(stmt)?;
                        let spec = parse_rig_block(None, stmt, &ruse.opts, &base_env)?;
                        if let Some(rname) = ruse.name {
                            rig_defs.insert(rname, spec);
                        } else {
                            top_anon_rig = Some(spec);
                        }
                    }
                    "response" => {
                        response = parse_response_ir(stmt, &base_env)?;
                    }
                    _ => {}
                }
            }
        }
        let globals_hash = globals_hasher.finalize().to_hex().to_string();
        stats.parse_eval_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Determine which textures are required by geometry generators (`relief_mesh` / `cutout_mesh`)
        // so fast geometry-only check mode skips PBR-only textures while preserving exact geometry!
        let geom_tex_needed: Option<HashSet<String>> = if options.skip_pbr_textures {
            Some(collect_geom_texture_names(&defs, screen))
        } else {
            None
        };

        // 2. Compile 2D textures (`tex` procedural blocks or external `image` / `tex name "path"`)
        let t_assets = Instant::now();
        let mut textures: Vec<Arc<Texture2d>> = Vec::new();
        let mut tex_map: HashMap<String, u32> = HashMap::new();
        for name in &project.order {
            if let Some(stmt) = defs.get(name) {
                if stmt.op == "tex" || stmt.op == "image" {
                    let skip_this_tex = geom_tex_needed
                        .as_ref()
                        .map(|needed| !needed.contains(name))
                        .unwrap_or(false);
                    let tex = if skip_this_tex {
                        Arc::new(Texture2d {
                            name: name.clone(),
                            width: 1,
                            height: 1,
                            size: 1,
                            rgba: vec![255, 255, 255, 255],
                            is_linear: false,
                        })
                    } else {
                        let is_external = stmt.op == "image" || stmt.block.is_none();
                        if is_external {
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
                        }
                    };
                    let id = textures.len() as u32;
                    tex_map.insert(name.clone(), id);
                    textures.push(tex);
                }
            }
        }

        // 3. Compile materials (`mat`) with `extends` inheritance, layered weathering & `mat_params` hoisting
        let mut materials: Vec<MaterialIr> = Vec::new();
        let mut mat_map: HashMap<String, u32> = HashMap::new();
        let mut mat_params: Vec<[f32; 4]> = Vec::new();
        for name in &project.order {
            if let Some(stmt) = defs.get(name) {
                if stmt.op == "mat" {
                    let id = materials.len() as u32;
                    let mut mat =
                        compile_material_with_inheritance(id, name, &defs, &tex_map, &base_env)?;
                    mat.param_offset = mat_params.len() as u32;
                    mat_params.extend_from_slice(&mat.param_slots);
                    mat_map.insert(name.clone(), id);
                    materials.push(mat);
                }
            }
        }
        stats.assets_ms = t_assets.elapsed().as_secs_f64() * 1000.0;

        // 4. Expand target screen (or `mat` preview sphere / `tex` preview quad)
        let mut meshes: Vec<Arc<Mesh>> = Vec::new();
        let mut mesh_id_map: HashMap<[u8; 32], u32> = HashMap::new();
        let mut instances: Vec<InstanceIr> = Vec::new();
        let mut nodes: Vec<TransformNode> = vec![TransformNode {
            id: 0,
            name: "root".into(),
            parent: None,
            local_static: Mat4::IDENTITY,
            joint: None,
            world_matrix: Mat4::IDENTITY,
        }];
        let mut contact_links: Vec<ContactLink> = Vec::new();
        let mut lights: Vec<LightIr> = Vec::new();
        let mut camera: Option<CameraSpec> = None;
        let mut sky = SkyIr::default();
        let mut timeline = TimelineIr::default();
        let mut pending_rigs: Vec<RigSpec> = Vec::new();
        let mut explicit_sun_authored = false;
        let mut rig_warnings: Vec<String> = Vec::new();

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
                node_id: 0,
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
                node_id: 0,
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
                nodes: &mut nodes,
                contact_links: &mut contact_links,
                verify_config: &mut verify_config,
                lights: &mut lights,
                camera: &mut camera,
                sky: &mut sky,
                response: &mut response,
                rig_defs: &rig_defs,
                pending_rigs: &mut pending_rigs,
                explicit_sun_authored: &mut explicit_sun_authored,
                timeline: &mut timeline,
                stats: &mut stats,
                stack: Vec::new(),
                work: 0,
                include_in_bounds: true,
                skip_ao_bake: options.skip_ao_bake,
                current_node: 0,
                active_joint_delta: Mat4::IDENTITY,
                active_joint_node: None,
                paint_stack: Vec::new(),
                target_bvh_cache: HashMap::new(),
            };
            let mut root_scope = SpatialScope::default();
            state.expand_def(
                screen,
                &BTreeMap::new(),
                Mat4::IDENTITY,
                "",
                &env,
                &mut root_scope,
            )?;
        }

        if instances.is_empty() {
            return Err(IrError::Compile(format!("'{screen}' produced no geometry")));
        }

        // Resolve deferred subject-relative `rig` lighting after all geometry & camera are finalized
        if pending_rigs.is_empty() {
            if let Some(ref anon) = top_anon_rig {
                if target_stmt.op == "scene" {
                    pending_rigs.push(anon.clone());
                }
            }
        }
        for rig_spec in &pending_rigs {
            resolve_rig(
                rig_spec,
                &instances,
                camera.as_ref(),
                explicit_sun_authored,
                &mut lights,
                &mut sky,
                &mut rig_warnings,
            )?;
        }

        if mat_params.is_empty() {
            mat_params.push([0.0; 4]);
        }

        let t_env = Instant::now();
        let envmap = if options.skip_pbr_textures {
            None
        } else if let Some(ref ep) = sky.envmap_path {
            Some(self.load_envmap_cached(ep)?)
        } else {
            None
        };
        stats.assets_ms += t_env.elapsed().as_secs_f64() * 1000.0;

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
        stats.ir_overhead_ms = (stats.compile_ms
            - stats.parse_eval_ms
            - stats.assets_ms
            - stats.geom_ms
            - stats.ao_bake_ms)
            .max(0.0);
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
            mat_params,
            textures,
            envmap,
            instances,
            nodes,
            contact_links,
            verify_config,
            lights,
            camera,
            sky,
            response,
            rig_warnings,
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
        if self.skip_ao_bake_active {
            if let Some(hit) = self.mesh_cache.get(key).or_else(|| self.mesh_cache_noao.get(key)) {
                stats.mesh_cache_hits += 1;
                return Ok(Arc::clone(hit));
            }
            stats.mesh_cache_misses += 1;
            let t_geom = Instant::now();
            let mesh = f()?;
            stats.geom_ms += t_geom.elapsed().as_secs_f64() * 1000.0;
            let arc = Arc::new(mesh);
            self.mesh_cache_noao.insert(key.to_string(), Arc::clone(&arc));
            return Ok(arc);
        }
        if let Some(hit) = self.mesh_cache.get(key) {
            stats.mesh_cache_hits += 1;
            return Ok(Arc::clone(hit));
        }
        stats.mesh_cache_misses += 1;
        let t_geom = Instant::now();
        let mut mesh = f()?;
        stats.geom_ms += t_geom.elapsed().as_secs_f64() * 1000.0;
        let t_ao = Instant::now();
        bake_ao_and_curvature(&mut mesh, self.bake_ao_rays);
        stats.ao_bake_ms += t_ao.elapsed().as_secs_f64() * 1000.0;
        let arc = Arc::new(mesh);
        self.mesh_cache.insert(key.to_string(), Arc::clone(&arc));
        Ok(arc)
    }
}

fn register_mesh(
    meshes: &mut Vec<Arc<Mesh>>,
    mesh_id_map: &mut HashMap<[u8; 32], u32>,
    mesh: &Arc<Mesh>,
) -> u32 {
    if let Some(&id) = mesh_id_map.get(&mesh.content_hash) {
        return id;
    }
    let id = meshes.len() as u32;
    meshes.push(Arc::clone(mesh));
    mesh_id_map.insert(mesh.content_hash, id);
    id
}

fn collect_geom_texture_names(defs: &BTreeMap<String, Statement>, screen: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    // If the target screen itself is a tex/image preview, keep it
    if let Some(s) = defs.get(screen) {
        if s.op == "tex" || s.op == "image" {
            out.insert(screen.to_string());
        }
    }
    fn walk_stmt(stmt: &Statement, out: &mut HashSet<String>) {
        let op = stmt.op.as_str();
        if op == "relief_mesh" || op == "cutout_mesh" {
            let (args, _) = stmt.split_fields();
            if args.len() >= 2 {
                out.insert(strip_quotes(args[1]).to_string());
            }
        } else if op == "let" {
            // Check `let x = relief_mesh M tex_name ...` or `let x = cutout_mesh M tex_name ...`
            if let Ok(lb) = parse_let_binding(stmt) {
                if let Some(first) = lb.rhs_words.first().map(|s| s.as_str()) {
                    if first == "relief_mesh" || first == "cutout_mesh" {
                        let pos: Vec<&str> = lb.rhs_words[1..]
                            .iter()
                            .filter(|w| !w.contains('='))
                            .map(|s| s.as_str())
                            .collect();
                        if pos.len() >= 2 {
                            out.insert(strip_quotes(pos[1]).to_string());
                        }
                    }
                }
            }
        }
        if let Some(ref b) = stmt.block {
            for child in &b.statements {
                walk_stmt(child, out);
            }
        }
    }
    for stmt in defs.values() {
        walk_stmt(stmt, &mut out);
    }
    out
}

fn parse_verify_block(stmt: &Statement, env: &EvalContext) -> Result<VerifyConfig> {
    let mut cfg = VerifyConfig::default();
    let (_, opts) = stmt.split_fields();
    for (k, v) in opts {
        apply_verify_kv(&mut cfg, k, v, env)?;
    }
    if let Some(ref block) = stmt.block {
        for s in &block.statements {
            let raw_k = s.op.trim_end_matches(':');
            let (k, val_str) = if let Some((k0, v0)) = split_inline_assign(raw_k) {
                (k0.trim_end_matches(':'), v0.trim_end_matches(',').to_string())
            } else if s.words.first().map(|w| w.as_str()) == Some("=") && s.words.len() >= 2 {
                (raw_k, s.words[1..].join(" ").trim_end_matches(',').to_string())
            } else if !s.words.is_empty() {
                (raw_k, s.words.join(" ").trim_end_matches(',').to_string())
            } else {
                continue;
            };
            apply_verify_kv(&mut cfg, k, &val_str, env)?;
        }
    }
    Ok(cfg)
}

fn apply_verify_kv(cfg: &mut VerifyConfig, key: &str, val: &str, env: &EvalContext) -> Result<()> {
    match key {
        "tol" | "overlap_tol" => cfg.tol_mm = (eval_num(val, env)?.max(0.0)) * 1000.0,
        "tol_mm" => cfg.tol_mm = eval_num(val, env)?.max(0.0),
        "float_tol" | "gap" => cfg.gap_mm = (eval_num(val, env)?.max(0.0)) * 1000.0,
        "gap_mm" => cfg.gap_mm = eval_num(val, env)?.max(0.0),
        "decal_hover_tol_mm" => cfg.decal_hover_tol_mm = eval_num(val, env)?.max(0.0),
        "ignore_same_parent" => cfg.ignore_same_parent = parse_bool_flag(val, env)?,
        "ignore_scatter_overlaps" => cfg.ignore_scatter_overlaps = parse_bool_flag(val, env)?,
        "max_findings" => cfg.max_findings = eval_num(val, env)?.round().max(1.0) as usize,
        "mode" => {}
        _ => {}
    }
    Ok(())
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

#[derive(Debug, Clone)]
struct PartInst {
    mesh: Arc<Mesh>,
    local_matrix: Mat4,
    material_id: u32,
    rel_path: String,
    include_in_bounds: bool,
    local_node_id: usize,
}

#[derive(Debug, Clone)]
struct PartValue {
    name: String,
    instances: Vec<PartInst>,
    nodes: Vec<TransformNode>,
    contact_links: Vec<ContactLink>,
    bounds: Aabb,
    ports: BTreeMap<String, PortFrame>,
}

#[derive(Debug, Clone)]
struct PlacedHandle {
    name: String,
    #[allow(dead_code)]
    path: String,
    node_id: usize,
    world_xform: Mat4,
    bounds: Aabb,
    instance_indices: Vec<usize>,
    ports: BTreeMap<String, PortFrame>,
}

#[derive(Debug, Clone)]
struct FrameBinding {
    frame: PortFrame,
    target_instances: Vec<usize>,
}

#[derive(Debug, Clone)]
enum PaintLayer {
    ReplaceAll(u32),
    Remap(HashMap<u32, u32>),
}

#[derive(Debug, Clone, Default)]
struct SpatialScope {
    parts: BTreeMap<String, PartValue>,
    handles: BTreeMap<String, PlacedHandle>,
    frames: BTreeMap<String, FrameBinding>,
    declared_ports: BTreeMap<String, PortFrame>,
}

struct ExpandState<'a> {
    compiler: &'a mut SceneCompiler,
    defs: &'a BTreeMap<String, Statement>,
    materials: &'a mut Vec<MaterialIr>,
    mat_map: &'a mut HashMap<String, u32>,
    tex_map: &'a HashMap<String, u32>,
    textures: &'a [Arc<Texture2d>],
    meshes: &'a mut Vec<Arc<Mesh>>,
    mesh_id_map: &'a mut HashMap<[u8; 32], u32>,
    instances: &'a mut Vec<InstanceIr>,
    nodes: &'a mut Vec<TransformNode>,
    contact_links: &'a mut Vec<ContactLink>,
    verify_config: &'a mut Option<VerifyConfig>,
    lights: &'a mut Vec<LightIr>,
    camera: &'a mut Option<CameraSpec>,
    sky: &'a mut SkyIr,
    response: &'a mut ResponseIr,
    rig_defs: &'a HashMap<String, RigSpec>,
    pending_rigs: &'a mut Vec<RigSpec>,
    explicit_sun_authored: &'a mut bool,
    timeline: &'a mut TimelineIr,
    stats: &'a mut CompileStats,
    stack: Vec<String>,
    work: usize,
    include_in_bounds: bool,
    skip_ao_bake: bool,
    current_node: usize,
    active_joint_delta: Mat4,
    active_joint_node: Option<usize>,
    paint_stack: Vec<PaintLayer>,
    target_bvh_cache: HashMap<(String, usize), Bvh>,
}

fn is_shape_op(op: &str) -> bool {
    matches!(
        op,
        "box"
            | "ball"
            | "cyl"
            | "ring"
            | "disc"
            | "band"
            | "rod"
            | "beam"
            | "lathe"
            | "extrude"
            | "tube"
            | "sweep"
            | "loft"
            | "sweep_profile"
            | "catenary"
            | "branch"
            | "decal"
            | "relief_mesh"
            | "cutout_mesh"
            | "surface"
            | "sdf"
            | "subd"
            | "subd_loft"
            | "union"
            | "diff"
            | "intersect"
            | "hull"
            | "warp"
            | "shell"
    )
}

fn is_analytic_shape_op(op: &str) -> bool {
    matches!(
        op,
        "box" | "ball" | "cyl" | "ring" | "disc" | "band" | "rod" | "beam" | "decal" | "extrude"
    )
}

/// Parse `Name(k1=v1, k2=v2)` or bare `Name` into `(name, [(k, v), ...])`.
fn parse_def_call_or_header(tok: &str) -> (String, Vec<(String, String)>) {
    let s = tok.trim();
    if let Some(open) = s.find('(') {
        if s.ends_with(')') {
            let name = s[..open].trim().to_string();
            let inner = &s[open + 1..s.len() - 1];
            let mut pairs = Vec::new();
            for item in split_top_level(inner, b',') {
                let it = item.trim();
                if it.is_empty() {
                    continue;
                }
                if let Some((k, v)) = split_inline_assign(it) {
                    pairs.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            return (name, pairs);
        }
    }
    (s.to_string(), Vec::new())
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

    fn apply_paint_stack(&self, mut mat_id: u32) -> u32 {
        for layer in self.paint_stack.iter().rev() {
            match layer {
                PaintLayer::ReplaceAll(new_id) => mat_id = *new_id,
                PaintLayer::Remap(map) => {
                    if let Some(&mapped) = map.get(&mat_id) {
                        mat_id = mapped;
                    }
                }
            }
        }
        mat_id
    }

    fn add_node(
        &mut self,
        name: String,
        parent: Option<usize>,
        local_static: Mat4,
        joint: Option<JointSpec>,
        world_matrix: Mat4,
    ) -> usize {
        let id = self.nodes.len();
        self.nodes.push(TransformNode {
            id,
            name,
            parent,
            local_static,
            joint,
            world_matrix,
        });
        id
    }

    fn is_node_descendant_of(&self, mut node_id: usize, ancestor: usize) -> bool {
        let mut guard = 0usize;
        while guard < 128 {
            if node_id == ancestor {
                return true;
            }
            match self.nodes.get(node_id).and_then(|n| n.parent) {
                Some(p) => node_id = p,
                None => return false,
            }
            guard += 1;
        }
        false
    }

    fn register_contact_links(&mut self, a_list: &[usize], b_list: &[usize], kind: ContactKind) {
        if a_list.is_empty() || b_list.is_empty() {
            return;
        }
        // Keep link registration bounded for very large assemblies while covering all touching pairs
        for &a in a_list.iter().take(64) {
            for &b in b_list.iter().take(64) {
                if a != b {
                    self.contact_links.push(ContactLink {
                        inst_a: a,
                        inst_b: b,
                        kind,
                    });
                }
            }
        }
    }

    fn eval_scoped_value(&self, expr_str: &str, env: &EvalContext, scope: &SpatialScope) -> Result<Value> {
        let parsed = parse_expr(expr_str)?;
        let rewritten = rewrite_spatial_expr(parsed, scope);
        Ok(eval_expr(&rewritten, env)?)
    }

    fn eval_scoped_num(&self, expr_str: &str, env: &EvalContext, scope: &SpatialScope) -> Result<f32> {
        Ok(self.eval_scoped_value(expr_str, env, scope)?.as_num()? as f32)
    }

    fn eval_scoped_vec3(&self, expr_str: &str, env: &EvalContext, scope: &SpatialScope) -> Result<Vec3> {
        let trimmed = expr_str.trim();
        // Support `x,y,z` comma shorthand as well as `(x, y, z)` and spatial field expressions
        if !trimmed.starts_with('(') && !trimmed.contains(' ') {
            let parts = split_top_level(trimmed, b',');
            if parts.len() == 3 {
                return Ok(Vec3::new(
                    self.eval_scoped_num(parts[0].trim(), env, scope)?,
                    self.eval_scoped_num(parts[1].trim(), env, scope)?,
                    self.eval_scoped_num(parts[2].trim(), env, scope)?,
                ));
            }
        }
        let val = self.eval_scoped_value(trimmed, env, scope)?;
        let arr = val.as_vec3()?;
        Ok(Vec3::new(arr[0] as f32, arr[1] as f32, arr[2] as f32))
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
        scope: &mut SpatialScope,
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
            // Support both `def Foo(a=1, b=2)` and `def Foo a=1 b=2`
            if let Some(first_word) = stmt.words.first() {
                let (_, paren_defaults) = parse_def_call_or_header(first_word);
                for (k, v) in paren_defaults {
                    let default = eval_expr(&parse_expr(&v)?, &env)?;
                    let chosen = overrides.get(&k).cloned().unwrap_or(default);
                    env.set(k, chosen);
                }
            }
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
        let res = self.run_block(&body, &mut env, scope, parent, prefix, &mut counts);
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
        let eff_mat = self.apply_paint_stack(mat_id);
        let nid = self.current_node;
        self.push_instance_raw(mesh, matrix, eff_mat, path, include_in_bounds, nid)
    }

    fn push_instance_raw(
        &mut self,
        mesh: Arc<Mesh>,
        matrix: Mat4,
        mat_id: u32,
        path: String,
        include_in_bounds: bool,
        node_id: usize,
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
            node_id,
        });
        Ok(())
    }

    /// Capture geometry generated by a closure into an isolated unemitted `PartValue`
    /// without leaving any instances, nodes, or contact links in the active world.
    fn capture_part<F>(
        &mut self,
        part_name: &str,
        analytic_hint: bool,
        f: F,
    ) -> Result<PartValue>
    where
        F: FnOnce(&mut Self, &mut SpatialScope) -> Result<()>,
    {
        let saved_inst_len = self.instances.len();
        let saved_node_len = self.nodes.len();
        let saved_links_len = self.contact_links.len();
        let saved_cur_node = self.current_node;
        let saved_joint_delta = self.active_joint_delta;
        let saved_joint_node = self.active_joint_node;
        let saved_paint = std::mem::take(&mut self.paint_stack);
        let saved_bounds = self.include_in_bounds;

        // Add temporary part-local root node
        let part_root_id = self.add_node(
            format!("part:{part_name}"),
            None,
            Mat4::IDENTITY,
            None,
            Mat4::IDENTITY,
        );
        self.current_node = part_root_id;
        self.active_joint_delta = Mat4::IDENTITY;
        self.active_joint_node = None;
        self.include_in_bounds = true;

        let mut part_scope = SpatialScope::default();
        let res = f(self, &mut part_scope);

        // Drain everything produced during capture and restore outer state
        let drained_insts: Vec<InstanceIr> = self.instances.drain(saved_inst_len..).collect();
        let drained_nodes: Vec<TransformNode> = self.nodes.drain(saved_node_len..).collect();
        let drained_links: Vec<ContactLink> = self.contact_links.drain(saved_links_len..).collect();
        self.current_node = saved_cur_node;
        self.active_joint_delta = saved_joint_delta;
        self.active_joint_node = saved_joint_node;
        self.paint_stack = saved_paint;
        self.include_in_bounds = saved_bounds;

        res?;

        if drained_insts.is_empty() {
            return Err(IrError::Compile(format!(
                "part '{part_name}' produced no geometry"
            )));
        }

        // Re-index captured nodes to 0-based local IDs (where 0 == part_root_id)
        let mut local_nodes = Vec::with_capacity(drained_nodes.len());
        for (local_i, mut node) in drained_nodes.into_iter().enumerate() {
            node.id = local_i;
            node.parent = node.parent.and_then(|p| p.checked_sub(saved_node_len));
            local_nodes.push(node);
        }

        // Re-index captured instances
        let mut bounds = Aabb::empty();
        let mut part_insts = Vec::with_capacity(drained_insts.len());
        for inst in drained_insts {
            bounds.expand_aabb(inst.world_bounds);
            let local_nid = inst.node_id.checked_sub(saved_node_len).unwrap_or(0);
            part_insts.push(PartInst {
                mesh: inst.mesh,
                local_matrix: inst.matrix,
                material_id: inst.material_id,
                rel_path: inst.path,
                include_in_bounds: inst.include_in_bounds,
                local_node_id: local_nid,
            });
        }

        // Re-index captured contact links
        let mut local_links = Vec::with_capacity(drained_links.len());
        for link in drained_links {
            if let (Some(a), Some(b)) = (
                link.inst_a.checked_sub(saved_inst_len),
                link.inst_b.checked_sub(saved_inst_len),
            ) {
                local_links.push(ContactLink {
                    inst_a: a,
                    inst_b: b,
                    kind: link.kind,
                });
            }
        }

        // Compute canonical 7 ports: mesh-aware for single-instance parts, AABB for composite parts
        let mut ports = if part_insts.len() == 1 {
            let p0 = &part_insts[0];
            let raw_ports = canonical_ports_for_mesh(&p0.mesh, analytic_hint);
            let mut xf_ports = BTreeMap::new();
            for (k, f) in raw_ports {
                let mut tf = f.transform(p0.local_matrix);
                tf.source_node = Some(p0.local_node_id);
                xf_ports.insert(k, tf);
            }
            xf_ports
        } else {
            let mut pmap = canonical_ports_for_aabb(bounds);
            for f in pmap.values_mut() {
                f.source_node = Some(0);
            }
            pmap
        };

        // Overlay any custom `port` declarations from inside the `def`/`group`, remapping source_node
        for (pname, mut pframe) in part_scope.declared_ports {
            pframe.source_node = pframe
                .source_node
                .and_then(|nid| nid.checked_sub(saved_node_len))
                .or(Some(0));
            ports.insert(pname, pframe);
        }

        Ok(PartValue {
            name: part_name.to_string(),
            instances: part_insts,
            nodes: local_nodes,
            contact_links: local_links,
            bounds,
            ports,
        })
    }

    /// Emit a `PartValue` into the scene at `world_xform`, attached to kinematic `kinematic_parent`,
    /// stamped with the CURRENT lexical `prefix`, `paint_stack`, and `stmt_bounds`.
    fn emit_part_value(
        &mut self,
        part: &PartValue,
        handle_name: &str,
        world_xform: Mat4,
        kinematic_parent: usize,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
        stmt_bounds: bool,
    ) -> Result<PlacedHandle> {
        let parent_world = self
            .nodes
            .get(kinematic_parent)
            .map(|n| n.world_matrix)
            .unwrap_or(Mat4::IDENTITY);
        let inv_parent = if Mat3::from_mat4(parent_world).determinant().abs() > 1e-12 {
            parent_world.inverse()
        } else {
            Mat4::IDENTITY
        };
        let local_static = inv_parent * world_xform;

        // Remap part's local TransformNode DAG into self.nodes
        let mut node_remap = Vec::with_capacity(part.nodes.len().max(1));
        if part.nodes.is_empty() {
            let nid = self.add_node(
                handle_name.to_string(),
                Some(kinematic_parent),
                local_static,
                None,
                world_xform,
            );
            node_remap.push(nid);
        } else {
            for (li, lnode) in part.nodes.iter().enumerate() {
                let (p_node, l_stat) = if li == 0 {
                    (Some(kinematic_parent), local_static)
                } else {
                    let mapped_parent = lnode
                        .parent
                        .and_then(|p| node_remap.get(p).copied())
                        .unwrap_or(node_remap[0]);
                    (Some(mapped_parent), lnode.local_static)
                };
                let w_mat = world_xform * lnode.world_matrix;
                let nid = self.add_node(
                    if li == 0 {
                        handle_name.to_string()
                    } else {
                        format!("{handle_name}/{}", lnode.name)
                    },
                    p_node,
                    l_stat,
                    lnode.joint.clone(),
                    w_mat,
                );
                node_remap.push(nid);
            }
        }
        let placed_root_node = node_remap[0];

        // Emit instances using lexical prefix, paint_stack, and stmt_bounds
        let base_path = Self::next_path(prefix, counts, handle_name);
        let inst_start = self.instances.len();
        let mut emitted_indices = Vec::with_capacity(part.instances.len());
        let mut world_bounds = Aabb::empty();

        for pinst in &part.instances {
            let inst_mat = world_xform * pinst.local_matrix;
            let inst_node = node_remap
                .get(pinst.local_node_id)
                .copied()
                .unwrap_or(placed_root_node);
            let inst_path = if part.instances.len() == 1 {
                base_path.clone()
            } else {
                format!("{base_path}/{}", pinst.rel_path)
            };
            let eff_mat = self.apply_paint_stack(pinst.material_id);
            let eff_bounds = stmt_bounds && pinst.include_in_bounds;
            let idx = self.instances.len();
            self.push_instance_raw(
                Arc::clone(&pinst.mesh),
                inst_mat,
                eff_mat,
                inst_path,
                eff_bounds,
                inst_node,
            )?;
            world_bounds.expand_aabb(self.instances[idx].world_bounds);
            emitted_indices.push(idx);
        }

        // Remap internal contact links
        for link in &part.contact_links {
            self.contact_links.push(ContactLink {
                inst_a: inst_start + link.inst_a,
                inst_b: inst_start + link.inst_b,
                kind: link.kind,
            });
        }

        // Transform ports into world space and remap source_node to world NodeIds
        let mut world_ports = BTreeMap::new();
        for (k, pframe) in &part.ports {
            let mut tf = pframe.transform(world_xform);
            tf.source_node = Some(
                pframe
                    .source_node
                    .and_then(|ln| node_remap.get(ln).copied())
                    .unwrap_or(placed_root_node),
            );
            world_ports.insert(k.clone(), tf);
        }

        Ok(PlacedHandle {
            name: handle_name.to_string(),
            path: base_path,
            node_id: placed_root_node,
            world_xform,
            bounds: world_bounds,
            instance_indices: emitted_indices,
            ports: world_ports,
        })
    }

    /// Resolve a `PartValue` from either a `let`-bound part in `scope.parts` or a `def` name / call `Def(k=v)`.
    fn resolve_part_value(
        &mut self,
        part_expr: &str,
        extra_opts: &[(&str, &str)],
        env: &EvalContext,
        scope: &SpatialScope,
    ) -> Result<PartValue> {
        if let Some(p) = scope.parts.get(part_expr) {
            return Ok(p.clone());
        }
        let (def_name, paren_opts) = parse_def_call_or_header(part_expr);
        if let Some(def_stmt) = self.defs.get(&def_name) {
            if def_stmt.op == "def" {
                let mut overrides = BTreeMap::new();
                for (k, v) in paren_opts {
                    overrides.insert(k, self.eval_scoped_value(&v, env, scope)?);
                }
                for &(k, v) in extra_opts {
                    if !matches!(
                        k,
                        "s" | "sx"
                            | "sy"
                            | "sz"
                            | "rx"
                            | "ry"
                            | "rz"
                            | "bounds"
                            | "align"
                            | "spin"
                            | "twist"
                            | "gap"
                            | "offset"
                            | "inherit_scale"
                            | "dir"
                            | "max_tilt"
                            | "recess"
                            | "sink"
                            | "clear"
                            | "max_dist"
                            | "overlap"
                    ) {
                        overrides.insert(k.to_string(), self.eval_scoped_value(v, env, scope)?);
                    }
                }
                let env_clone = env.clone();
                let dname = def_name.clone();
                return self.capture_part(&def_name, false, move |st, pscope| {
                    st.expand_def(&dname, &overrides, Mat4::IDENTITY, "", &env_clone, pscope)
                });
            }
        }
        Err(IrError::Compile(format!(
            "unknown part or def '{part_expr}'"
        )))
    }

    /// Resolve a port reference (`handle.port`, `group/joint.port`, or `frame_var`) into
    /// `(PortFrame, target_instance_indices, optional_parent_world_xform)`.
    fn resolve_port_target(
        &self,
        tok: &str,
        scope: &SpatialScope,
    ) -> Result<(PortFrame, Vec<usize>, Option<Mat4>)> {
        if let Some(fb) = scope.frames.get(tok) {
            return Ok((fb.frame, fb.target_instances.clone(), None));
        }
        if let Some(dot) = tok.rfind('.') {
            let base = &tok[..dot];
            let port_name = &tok[dot + 1..];
            if let Some(handle) = scope.handles.get(base) {
                let frame = handle.ports.get(port_name).copied().ok_or_else(|| {
                    IrError::Compile(format!(
                        "handle '{}' has no port '{}' (available: {:?})",
                        base,
                        port_name,
                        handle.ports.keys().collect::<Vec<_>>()
                    ))
                })?;
                return Ok((
                    frame,
                    handle.instance_indices.clone(),
                    Some(handle.world_xform),
                ));
            }
        }
        Err(IrError::Compile(format!(
            "unknown port or frame reference '{tok}'"
        )))
    }

    /// Collect scene instance indices matching a target selector (placed handle name, `"scene"`,
    /// or path tag prefix).
    fn collect_target_instances(&self, target: &str, scope: &SpatialScope) -> Vec<usize> {
        if target == "scene" {
            return (0..self.instances.len()).collect();
        }
        if let Some(handle) = scope.handles.get(target) {
            return handle.instance_indices.clone();
        }
        let mut out = Vec::new();
        for (idx, inst) in self.instances.iter().enumerate() {
            if path_matches_tag(&inst.path, target) {
                out.push(idx);
            }
        }
        out
    }

    /// Build or reuse a cached world-space BVH for `target` instances up to the current watermark.
    fn get_or_build_target_bvh(&mut self, target: &str, indices: &[usize]) -> Bvh {
        let key = (target.to_string(), self.instances.len());
        if let Some(cached) = self.target_bvh_cache.get(&key) {
            return cached.clone();
        }
        let subset: Vec<InstanceIr> = indices
            .iter()
            .filter_map(|&i| self.instances.get(i).cloned())
            .collect();
        let bvh = build_scene_bvh(&subset);
        self.target_bvh_cache.insert(key, bvh.clone());
        bvh
    }

    fn eval_project_binding(
        &mut self,
        expr_str: &str,
        env: &EvalContext,
        scope: &SpatialScope,
    ) -> Result<FrameBinding> {
        let call = parse_project_call(expr_str)?;
        let origin = self.eval_scoped_vec3(&call.origin_expr, env, scope)?;
        let dir = self.eval_scoped_vec3(&call.dir_expr, env, scope)?;
        let target_indices = self.collect_target_instances(&call.target_expr, scope);
        if target_indices.is_empty() {
            return Err(IrError::Compile(format!(
                "project(): target '{}' matched no placed geometry",
                call.target_expr
            )));
        }
        let source_node = scope
            .handles
            .get(&call.target_expr)
            .map(|h| h.node_id)
            .or_else(|| {
                target_indices
                    .first()
                    .and_then(|&i| self.instances.get(i).map(|inst| inst.node_id))
            });
        let bvh = self.get_or_build_target_bvh(&call.target_expr, &target_indices);
        let dir_opt = if dir.length_squared() > 1e-8 {
            Some(dir)
        } else {
            None
        };
        let frame = project_onto_bvh(&bvh, origin, dir_opt, 100.0, source_node).ok_or_else(|| {
            IrError::Compile(format!(
                "project(): ray from {:?} dir {:?} missed target '{}'",
                origin, dir, call.target_expr
            ))
        })?;
        Ok(FrameBinding {
            frame,
            target_instances: target_indices,
        })
    }

    fn exec_place_stmt(
        &mut self,
        words: &[String],
        line: usize,
        bind_name: Option<&str>,
        env: &EvalContext,
        scope: &SpatialScope,
        parent: Mat4,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<PlacedHandle> {
        let spec = parse_place_words(words, line)?;
        let pos_refs: Vec<&str> = spec.pos_words.iter().map(|s| s.as_str()).collect();
        let opt_refs: Vec<(&str, &str)> = spec
            .opts
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let stmt_bounds =
            opt_num(&opt_refs, "bounds", if self.include_in_bounds { 1.0 } else { 0.0 }, env)?
                != 0.0;
        let local = parse_transform_mat_scoped(&pos_refs, &opt_refs, self, env, scope)?;
        let part = self.resolve_part_value(&spec.part_expr, &opt_refs, env, scope)?;
        let hname = bind_name.unwrap_or(&part.name);
        self.emit_part_value(
            &part,
            hname,
            parent * local,
            self.current_node,
            prefix,
            counts,
            stmt_bounds,
        )
    }

    fn exec_attach_stmt(
        &mut self,
        words: &[String],
        line: usize,
        bind_name: Option<&str>,
        env: &EvalContext,
        scope: &SpatialScope,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<PlacedHandle> {
        let spec = parse_attach_words(words, line)?;
        let opt_refs: Vec<(&str, &str)> = spec
            .opts
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let stmt_bounds =
            opt_num(&opt_refs, "bounds", if self.include_in_bounds { 1.0 } else { 0.0 }, env)?
                != 0.0;

        let (part_ref, child_port_name) = if let Some(dot) = spec.part_port.rfind('.') {
            (&spec.part_port[..dot], &spec.part_port[dot + 1..])
        } else {
            (spec.part_port.as_str(), "bottom")
        };

        let part = self.resolve_part_value(part_ref, &opt_refs, env, scope)?;
        let child_port = part.ports.get(child_port_name).copied().ok_or_else(|| {
            IrError::Compile(format!(
                "attach: part '{}' has no port '{}' (available: {:?})",
                part.name,
                child_port_name,
                part.ports.keys().collect::<Vec<_>>()
            ))
        })?;

        let (mut target_port, target_insts, target_xform_opt) =
            self.resolve_port_target(&spec.target_port, scope)?;

        // Determine kinematic parent node and whether active enclosing `joint` rotation applies:
        // If we are currently inside a `joint` block AND `target_port` was created OUTSIDE
        // this joint's subtree (e.g., `joint elbow at post.top { attach arm.bottom to post.top }`),
        // apply `active_joint_delta` to `target_port` and parent the child to the active joint!
        let kinematic_parent = if let Some(active_j) = self.active_joint_node {
            let target_in_joint = target_port
                .source_node
                .map(|sn| self.is_node_descendant_of(sn, active_j))
                .unwrap_or(false);
            if !target_in_joint {
                target_port = target_port.transform(self.active_joint_delta);
                target_port.source_node = Some(active_j);
                active_j
            } else {
                target_port.source_node.unwrap_or(active_j)
            }
        } else {
            target_port.source_node.unwrap_or(self.current_node)
        };

        let align = opt_refs
            .iter()
            .find(|(k, _)| *k == "align")
            .map(|(_, v)| match *v {
                "coalign" => Ok(AttachAlign::Coalign),
                "oppose" => Ok(AttachAlign::Oppose),
                other => Err(IrError::Compile(format!(
                    "attach align must be 'oppose' or 'coalign', got '{other}'"
                ))),
            })
            .transpose()?
            .unwrap_or(AttachAlign::Oppose);

        let spin_deg = if let Some((_, v)) = opt_refs.iter().find(|(k, _)| *k == "spin" || *k == "twist") {
            self.eval_scoped_num(v, env, scope)?
        } else {
            0.0
        };
        let gap = if let Some((_, v)) = opt_refs.iter().find(|(k, _)| *k == "gap") {
            self.eval_scoped_num(v, env, scope)?
        } else {
            0.0
        };
        let offset_local = if let Some((_, v)) = opt_refs.iter().find(|(k, _)| *k == "offset") {
            self.eval_scoped_vec3(v, env, scope)?
        } else {
            Vec3::ZERO
        };
        let inherit_scale = opt_num(&opt_refs, "inherit_scale", 0.0, env)? != 0.0;
        let explicit_scale = opt_num(&opt_refs, "s", 1.0, env)?;

        let parent_scale = if inherit_scale {
            target_xform_opt
                .map(extract_isotropic_scale)
                .unwrap_or(1.0)
        } else {
            1.0
        };
        let eff_scale = parent_scale * explicit_scale;

        let world_xform = compute_attach_transform(
            &target_port,
            &child_port,
            align,
            spin_deg,
            gap,
            offset_local,
            eff_scale,
        );

        let hname = bind_name.unwrap_or(&part.name);
        let handle = self.emit_part_value(
            &part,
            hname,
            world_xform,
            kinematic_parent,
            prefix,
            counts,
            stmt_bounds,
        )?;
        self.register_contact_links(&handle.instance_indices, &target_insts, ContactKind::Attach);
        Ok(handle)
    }

    fn exec_span_stmt(
        &mut self,
        words: &[String],
        line: usize,
        bind_name: Option<&str>,
        env: &EvalContext,
        scope: &SpatialScope,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<PlacedHandle> {
        let spec = parse_span_words(words, line)?;
        let opt_refs: Vec<(&str, &str)> = spec
            .opts
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let stmt_bounds =
            opt_num(&opt_refs, "bounds", if self.include_in_bounds { 1.0 } else { 0.0 }, env)?
                != 0.0;

        let (mut frame_a, insts_a, _) = self.resolve_port_target(&spec.from_frame, scope)?;
        let (mut frame_b, insts_b, _) = self.resolve_port_target(&spec.to_frame, scope)?;
        if let Some(active_j) = self.active_joint_node {
            if !frame_a
                .source_node
                .map(|sn| self.is_node_descendant_of(sn, active_j))
                .unwrap_or(false)
            {
                frame_a = frame_a.transform(self.active_joint_delta);
            }
            if !frame_b
                .source_node
                .map(|sn| self.is_node_descendant_of(sn, active_j))
                .unwrap_or(false)
            {
                frame_b = frame_b.transform(self.active_joint_delta);
            }
        }

        let pad_a = opt_num(&opt_refs, "pad_a", 0.0, env)?;
        let pad_b = opt_num(&opt_refs, "pad_b", 0.0, env)?;
        let p_a = frame_a.p + frame_a.n * pad_a;
        let p_b = frame_b.p + frame_b.n * pad_b;
        let v = p_b - p_a;
        let len = v.length();
        if len < 1e-5 {
            return Err(IrError::Compile(format!(
                "span endpoints '{}' and '{}' are coincident (len={len})",
                spec.from_frame, spec.to_frame
            )));
        }

        let hname = bind_name.unwrap_or(&spec.kind);
        let kinematic_parent = frame_a
            .source_node
            .or(frame_b.source_node)
            .unwrap_or(self.current_node);

        // Builtin procedural spans: rod, cyl, beam, catenary, tube
        let kind_str = spec.kind.as_str();
        let handle = if matches!(kind_str, "rod" | "cyl" | "beam" | "catenary" | "tube") {
            let mat_id = if !spec.mat.is_empty() {
                self.resolve_mat(&spec.mat, env)?
            } else {
                0
            };
            let segs = opt_num(&opt_refs, "segs", 16.0, env)?.round().clamp(3.0, 128.0) as usize;
            let bevel = opt_num(&opt_refs, "bevel", 0.0, env)?.max(0.0);
            let sharp = opt_num(&opt_refs, "sharp", 50.0, env)?;

            let (mesh, world_xform) = match kind_str {
                "rod" | "cyl" => {
                    let r = opt_num(&opt_refs, "r", 0.01, env)?;
                    let r2 = opt_num(&opt_refs, "r2", r, env)?;
                    let (frame, slen) = endpoint_frame(p_a, p_b)?;
                    let key = format!("span_rod:{r:.5}:{slen:.5}:{r2:.5}:{bevel:.5}:{segs}:{sharp:.1}");
                    let m = self.compiler.get_or_build_mesh(&key, self.stats, || {
                        make_cyl(r, slen, r2, bevel, segs, sharp)
                    })?;
                    (m, frame)
                }
                "beam" => {
                    let w = opt_num(&opt_refs, "w", 0.02, env)?;
                    let h = opt_num(&opt_refs, "h", w, env)?;
                    let (frame, slen) = endpoint_frame(p_a, p_b)?;
                    let key = format!("span_beam:{w:.5}:{slen:.5}:{h:.5}:{bevel:.5}:{sharp:.1}");
                    let m = self.compiler.get_or_build_mesh(&key, self.stats, || {
                        make_box(w, slen, h, bevel, 2, sharp)
                    })?;
                    (m, frame)
                }
                "catenary" | "tube" => {
                    let r = opt_num(&opt_refs, "r", 0.008, env)?;
                    let sag = opt_num(&opt_refs, "sag", if kind_str == "catenary" { len * 0.08 } else { 0.0 }, env)?;
                    let key = blake3::hash(
                        format!("span_cat:{p_a:?}:{p_b:?}:{sag:.5}:{r:.5}:{segs}").as_bytes(),
                    )
                    .to_hex()
                    .to_string();
                    let m = self.compiler.get_or_build_mesh(&key, self.stats, || {
                        make_catenary(p_a, p_b, r, sag, segs, 12)
                    })?;
                    (m, Mat4::IDENTITY)
                }
                _ => unreachable!(),
            };

            let node_id = self.add_node(
                hname.to_string(),
                Some(kinematic_parent),
                world_xform,
                None,
                world_xform,
            );
            let path = Self::next_path(prefix, counts, hname);
            let eff_mat = self.apply_paint_stack(mat_id);
            let idx = self.instances.len();
            self.push_instance_raw(Arc::clone(&mesh), world_xform, eff_mat, path.clone(), stmt_bounds, node_id)?;
            let wb = self.instances[idx].world_bounds;
            let mut ports = canonical_ports_for_aabb(wb);
            let dir_u = v / len;
            ports.insert(
                "start".to_string(),
                PortFrame::from_origin_normal_tangent(p_a, -dir_u, Some(frame_a.t), PortSnapKind::Analytic)
                    .with_node(node_id),
            );
            ports.insert(
                "end".to_string(),
                PortFrame::from_origin_normal_tangent(p_b, dir_u, Some(frame_b.t), PortSnapKind::Analytic)
                    .with_node(node_id),
            );
            for pf in ports.values_mut() {
                pf.source_node = Some(node_id);
            }
            PlacedHandle {
                name: hname.to_string(),
                path,
                node_id,
                world_xform,
                bounds: wb,
                instance_indices: vec![idx],
                ports,
            }
        } else {
            // Part-template span (`span my_strut from a to b [axis=y] [scale=axial|uniform|none] [roll=0]`)
            let part = self.resolve_part_value(&spec.kind, &opt_refs, env, scope)?;
            let axis_opt = opt_refs
                .iter()
                .find(|(k, _)| *k == "axis")
                .map(|(_, v)| *v)
                .unwrap_or("y");
            let scale_mode = opt_refs
                .iter()
                .find(|(k, _)| *k == "scale")
                .map(|(_, v)| *v)
                .unwrap_or("axial");
            let roll_deg = opt_num(&opt_refs, "roll", 0.0, env)?;

            let ext = part.bounds.extent();
            let part_len = match axis_opt {
                "x" => ext.x,
                "z" => ext.z,
                _ => ext.y,
            }
            .max(1e-4);

            let u = v / len;
            let t_proj = orthogonalize_tangent(u, Some(frame_a.t));
            let b_ax = u.cross(t_proj).normalize();
            let r_roll = Mat3::from_axis_angle(u, roll_deg.to_radians());
            let t_rot = r_roll * t_proj;
            let b_rot = r_roll * b_ax;

            let basis = match axis_opt {
                "x" => Mat3::from_cols(u, b_rot, t_rot),
                "z" => Mat3::from_cols(t_rot, b_rot, u),
                _ => Mat3::from_cols(t_rot, u, b_rot),
            };
            // Ensure right-handed det = +1
            let basis = if basis.determinant() < 0.0 {
                Mat3::from_cols(-basis.x_axis, basis.y_axis, basis.z_axis)
            } else {
                basis
            };

            let ratio = len / part_len;
            let scale_vec = match scale_mode {
                "none" => Vec3::ONE,
                "uniform" => Vec3::splat(ratio),
                _ => match axis_opt {
                    "x" => Vec3::new(ratio, 1.0, 1.0),
                    "z" => Vec3::new(1.0, 1.0, ratio),
                    _ => Vec3::new(1.0, ratio, 1.0),
                },
            };
            let mid = (p_a + p_b) * 0.5;
            let c_part = part.bounds.center();
            let world_xform = Mat4::from_translation(mid)
                * Mat4::from_mat3(basis)
                * Mat4::from_scale(scale_vec)
                * Mat4::from_translation(-c_part);

            self.emit_part_value(
                &part,
                hname,
                world_xform,
                kinematic_parent,
                prefix,
                counts,
                stmt_bounds,
            )?
        };

        self.register_contact_links(&handle.instance_indices, &insts_a, ContactKind::Span);
        self.register_contact_links(&handle.instance_indices, &insts_b, ContactKind::Span);
        Ok(handle)
    }

    fn exec_seat_stmt(
        &mut self,
        words: &[String],
        line: usize,
        bind_name: Option<&str>,
        env: &EvalContext,
        scope: &SpatialScope,
        parent: Mat4,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<PlacedHandle> {
        let spec = parse_seat_words(words, line)?;
        let pos_refs: Vec<&str> = spec.pos_words.iter().map(|s| s.as_str()).collect();
        let opt_refs: Vec<(&str, &str)> = spec
            .opts
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let stmt_bounds =
            opt_num(&opt_refs, "bounds", if self.include_in_bounds { 1.0 } else { 0.0 }, env)?
                != 0.0;

        let part = self.resolve_part_value(&spec.part_expr, &opt_refs, env, scope)?;
        let target_indices = self.collect_target_instances(&spec.target_expr, scope);
        if target_indices.is_empty() {
            return Err(IrError::Compile(format!(
                "seat: target '{}' matched no previously placed geometry",
                spec.target_expr
            )));
        }

        let dir = if let Some((_, v)) = opt_refs.iter().find(|(k, _)| *k == "dir") {
            self.eval_scoped_vec3(v, env, scope)?
        } else {
            -Vec3::Y
        };
        let align_normal = opt_refs
            .iter()
            .find(|(k, _)| *k == "align")
            .map(|(_, v)| *v == "normal")
            .unwrap_or(false);
        let max_tilt = opt_num(&opt_refs, "max_tilt", 45.0, env)?;
        let recess = opt_num(&opt_refs, "recess", 0.0, env)?
            + opt_num(&opt_refs, "sink", 0.0, env)?
            - opt_num(&opt_refs, "clear", 0.0, env)?;
        let max_dist = opt_num(&opt_refs, "max_dist", 10.0, env)?.max(0.05);

        let target_bvh = self.get_or_build_target_bvh(&spec.target_expr, &target_indices);

        // Compute initial child world pose: if no explicit (x, y, z) position was supplied,
        // horizontally center over target bounds so unpositioned `seat Transit on board` lands on the target.
        let init_local = if pos_refs.is_empty() {
            let rot_scale = parse_rot_scale(&opt_refs, env)?;
            let t_bounds = target_bvh.bounds();
            let tc = t_bounds.center();
            let d_hat = if dir.length_squared() > 1e-12 {
                dir.normalize()
            } else {
                -Vec3::Y
            };
            // Position centered laterally on target, lifted cleanly on approach side `-d_hat`
            let diag = t_bounds.extent().length().max(0.2);
            let start_pos = tc - d_hat * (diag + part.bounds.extent().length() * 0.5 + 0.1);
            Mat4::from_translation(start_pos) * rot_scale
        } else {
            parent * parse_transform_mat_scoped(&pos_refs, &opt_refs, self, env, scope)?
        };

        let child_meshes: Vec<(Arc<Mesh>, Mat4)> = part
            .instances
            .iter()
            .map(|pi| (Arc::clone(&pi.mesh), init_local * pi.local_matrix))
            .collect();

        let seat_res = compute_seat_transform(
            &child_meshes,
            &target_bvh,
            dir,
            align_normal,
            max_tilt,
            recess,
            max_dist,
        )
        .ok_or_else(|| {
            IrError::Compile(format!(
                "seat: no support surface found on '{}' within max_dist={:.3}m",
                spec.target_expr, max_dist
            ))
        })?;

        let seated_xform = seat_res.delta * init_local;
        let kinematic_parent = scope
            .handles
            .get(&spec.target_expr)
            .map(|h| h.node_id)
            .unwrap_or(self.current_node);
        let hname = bind_name.unwrap_or(&part.name);
        let handle = self.emit_part_value(
            &part,
            hname,
            seated_xform,
            kinematic_parent,
            prefix,
            counts,
            stmt_bounds,
        )?;
        self.register_contact_links(&handle.instance_indices, &target_indices, ContactKind::Seat);
        Ok(handle)
    }

    fn exec_port_decl(
        &mut self,
        stmt: &Statement,
        env: &EvalContext,
        scope: &mut SpatialScope,
        parent: Mat4,
    ) -> Result<()> {
        // Forms:
        // 1. `port name = frame_expr`
        // 2. `port name at x y z n nx ny nz [t tx ty tz]`
        // 3. `port name on target dir dx dy dz`
        let words = &stmt.words;
        if words.is_empty() {
            return Err(IrError::Compile("port requires a name and frame definition".into()));
        }
        // Check `port name at ...` or `port name on ...`
        if words.len() >= 3 && words[1] == "at" {
            let pname = words[0].clone();
            let rest = &words[2..];
            let n_pos = rest
                .iter()
                .position(|w| w == "n")
                .ok_or_else(|| IrError::Compile("port ... at ... requires 'n nx ny nz'".into()))?;
            let p_vec = if n_pos == 1 {
                self.eval_scoped_vec3(&rest[0], env, scope)?
            } else if n_pos == 3 {
                Vec3::new(
                    self.eval_scoped_num(&rest[0], env, scope)?,
                    self.eval_scoped_num(&rest[1], env, scope)?,
                    self.eval_scoped_num(&rest[2], env, scope)?,
                )
            } else {
                return Err(IrError::Compile("port at expects Vec3 or x y z".into()));
            };
            let after_n = &rest[n_pos + 1..];
            let t_pos = after_n.iter().position(|w| w == "t");
            let n_slice = match t_pos {
                Some(tp) => &after_n[..tp],
                None => after_n,
            };
            let n_vec = if n_slice.len() == 1 {
                self.eval_scoped_vec3(&n_slice[0], env, scope)?
            } else if n_slice.len() == 3 {
                Vec3::new(
                    self.eval_scoped_num(&n_slice[0], env, scope)?,
                    self.eval_scoped_num(&n_slice[1], env, scope)?,
                    self.eval_scoped_num(&n_slice[2], env, scope)?,
                )
            } else {
                return Err(IrError::Compile("port n expects Vec3 or nx ny nz".into()));
            };
            if n_vec.length_squared() < 1e-12 {
                return Err(IrError::Compile("port normal must be non-zero".into()));
            }
            let t_hint = if let Some(tp) = t_pos {
                let ts = &after_n[tp + 1..];
                if ts.len() == 1 {
                    Some(self.eval_scoped_vec3(&ts[0], env, scope)?)
                } else if ts.len() == 3 {
                    Some(Vec3::new(
                        self.eval_scoped_num(&ts[0], env, scope)?,
                        self.eval_scoped_num(&ts[1], env, scope)?,
                        self.eval_scoped_num(&ts[2], env, scope)?,
                    ))
                } else {
                    return Err(IrError::Compile("port t expects Vec3 or tx ty tz".into()));
                }
            } else {
                None
            };
            let local_frame =
                PortFrame::from_origin_normal_tangent(p_vec, n_vec, t_hint, PortSnapKind::Explicit);
            let world_frame = local_frame.transform(parent).with_node(self.current_node);
            scope.declared_ports.insert(pname.clone(), world_frame);
            scope.frames.insert(
                pname,
                FrameBinding {
                    frame: world_frame,
                    target_instances: Vec::new(),
                },
            );
            return Ok(());
        }

        if words.len() >= 4 && words[1] == "on" {
            let pname = words[0].clone();
            let target = &words[2];
            let dir_idx = words
                .iter()
                .position(|w| w == "dir")
                .ok_or_else(|| IrError::Compile("port ... on <target> requires 'dir ...'".into()))?;
            let d_slice = &words[dir_idx + 1..];
            let dir = if d_slice.len() == 1 {
                self.eval_scoped_vec3(&d_slice[0], env, scope)?
            } else if d_slice.len() == 3 {
                Vec3::new(
                    self.eval_scoped_num(&d_slice[0], env, scope)?,
                    self.eval_scoped_num(&d_slice[1], env, scope)?,
                    self.eval_scoped_num(&d_slice[2], env, scope)?,
                )
            } else {
                return Err(IrError::Compile("port dir expects Vec3 or dx dy dz".into()));
            };
            let target_indices = self.collect_target_instances(target, scope);
            if target_indices.is_empty() {
                return Err(IrError::Compile(format!(
                    "port '{pname}': target '{target}' matched no geometry"
                )));
            }
            let bvh = self.get_or_build_target_bvh(target, &target_indices);
            let b_bounds = bvh.bounds();
            let d_hat = dir.normalize_or_zero();
            let diag = b_bounds.extent().length().max(0.1);
            let ray_o = b_bounds.center() + d_hat * (diag + 0.1);
            let source_node = scope
                .handles
                .get(target.as_str())
                .map(|h| h.node_id)
                .or(Some(self.current_node));
            let frame = project_onto_bvh(&bvh, ray_o, Some(-d_hat), diag * 3.0 + 1.0, source_node)
                .ok_or_else(|| {
                    IrError::Compile(format!(
                        "port '{pname}': surface projection missed target '{target}'"
                    ))
                })?;
            scope.declared_ports.insert(pname.clone(), frame);
            scope.frames.insert(
                pname,
                FrameBinding {
                    frame,
                    target_instances: target_indices,
                },
            );
            return Ok(());
        }

        // Standard `port name = frame_expr`
        let lb = parse_let_binding(stmt)?;
        let rhs_joined = lb.rhs_words.join(" ");
        let (frame, target_insts) = if rhs_joined.trim().starts_with("project(") {
            let fb = self.eval_project_binding(&rhs_joined, env, scope)?;
            (fb.frame, fb.target_instances)
        } else if lb.rhs_words.len() == 1 {
            let (mut f, insts, _) = self.resolve_port_target(&lb.rhs_words[0], scope)?;
            if f.source_node.is_none() {
                f.source_node = Some(self.current_node);
            }
            (f, insts)
        } else {
            return Err(IrError::Compile(format!(
                "port '{}': expected frame reference or project(...), got '{rhs_joined}'",
                lb.name
            )));
        };
        scope.declared_ports.insert(lb.name.clone(), frame);
        scope.frames.insert(
            lb.name,
            FrameBinding {
                frame,
                target_instances: target_insts,
            },
        );
        Ok(())
    }

    fn exec_let_stmt(
        &mut self,
        stmt: &Statement,
        env: &mut EvalContext,
        scope: &mut SpatialScope,
        parent: Mat4,
        prefix: &str,
        counts: &mut HashMap<String, usize>,
    ) -> Result<()> {
        let lb = parse_let_binding(stmt)?;
        let first = lb.rhs_words.first().map(|s| s.as_str()).unwrap_or("");

        match first {
            "place" => {
                let h = self.exec_place_stmt(
                    &lb.rhs_words[1..],
                    stmt.span.line,
                    Some(&lb.name),
                    env,
                    scope,
                    parent,
                    prefix,
                    counts,
                )?;
                scope.handles.insert(lb.name, h);
                return Ok(());
            }
            "attach" => {
                let h = self.exec_attach_stmt(
                    &lb.rhs_words[1..],
                    stmt.span.line,
                    Some(&lb.name),
                    env,
                    scope,
                    prefix,
                    counts,
                )?;
                scope.handles.insert(lb.name, h);
                return Ok(());
            }
            "span" => {
                let h = self.exec_span_stmt(
                    &lb.rhs_words[1..],
                    stmt.span.line,
                    Some(&lb.name),
                    env,
                    scope,
                    prefix,
                    counts,
                )?;
                scope.handles.insert(lb.name, h);
                return Ok(());
            }
            "seat" => {
                let h = self.exec_seat_stmt(
                    &lb.rhs_words[1..],
                    stmt.span.line,
                    Some(&lb.name),
                    env,
                    scope,
                    parent,
                    prefix,
                    counts,
                )?;
                scope.handles.insert(lb.name, h);
                return Ok(());
            }
            "group" => {
                let block = lb.block.ok_or_else(|| {
                    IrError::Compile(format!("let {} = group requires a '{{ ... }}' block", lb.name))
                })?;
                let syn_words = if lb.rhs_words.len() > 1 {
                    lb.rhs_words[1..].to_vec()
                } else {
                    vec![lb.name.clone()]
                };
                let syn = Statement {
                    op: "group".to_string(),
                    words: syn_words,
                    block: Some(block),
                    span: stmt.span,
                };
                let mut child_env = env.clone();
                let part = self.capture_part(&lb.name, false, |st, pscope| {
                    let mut c = HashMap::new();
                    st.exec_stmt(&syn, &mut child_env, pscope, Mat4::IDENTITY, "", &mut c)
                })?;
                scope.parts.insert(lb.name, part);
                return Ok(());
            }
            op if is_shape_op(op) => {
                let syn = Statement {
                    op: op.to_string(),
                    words: lb.rhs_words[1..].to_vec(),
                    block: lb.block.clone(),
                    span: stmt.span,
                };
                let mut child_env = env.clone();
                let analytic = is_analytic_shape_op(op);
                let part = self.capture_part(&lb.name, analytic, |st, pscope| {
                    let mut c = HashMap::new();
                    st.exec_stmt(&syn, &mut child_env, pscope, Mat4::IDENTITY, "", &mut c)
                })?;
                scope.parts.insert(lb.name, part);
                return Ok(());
            }
            _ => {}
        }

        // Check `let p = MyDef(...)` or `let p = MyDef arg=val` (pure unemitted def template!)
        if !first.is_empty() {
            let (def_name, paren_opts) = parse_def_call_or_header(first);
            if self
                .defs
                .get(&def_name)
                .map(|s| s.op == "def")
                .unwrap_or(false)
            {
                let mut overrides = BTreeMap::new();
                for (k, v) in paren_opts {
                    overrides.insert(k, self.eval_scoped_value(&v, env, scope)?);
                }
                for w in &lb.rhs_words[1..] {
                    if let Some((k, v)) = split_inline_assign(w) {
                        overrides.insert(k.to_string(), self.eval_scoped_value(v, env, scope)?);
                    }
                }
                let env_clone = env.clone();
                let part = self.capture_part(&lb.name, false, move |st, pscope| {
                    st.expand_def(&def_name, &overrides, Mat4::IDENTITY, "", &env_clone, pscope)
                })?;
                scope.parts.insert(lb.name, part);
                return Ok(());
            }
        }

        let rhs_joined = lb.rhs_words.join(" ");
        if rhs_joined.trim().starts_with("project(") {
            let fb = self.eval_project_binding(&rhs_joined, env, scope)?;
            scope.frames.insert(lb.name, fb);
            return Ok(());
        }

        // Check frame alias `let f = base.top` or `let f = other_frame`
        if lb.rhs_words.len() == 1 {
            if let Ok((frame, target_insts, _)) = self.resolve_port_target(&lb.rhs_words[0], scope) {
                scope.frames.insert(
                    lb.name,
                    FrameBinding {
                        frame,
                        target_instances: target_insts,
                    },
                );
                return Ok(());
            }
        }

        // Standard scalar / string / Vec3 expression binding (with spatial field resolution!)
        let v = self.eval_scoped_value(&rhs_joined, env, scope)?;
        env.set(lb.name, v);
        Ok(())
    }

    fn run_block(
        &mut self,
        stmts: &[Statement],
        env: &mut EvalContext,
        scope: &mut SpatialScope,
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
                    let cond = self
                        .eval_scoped_num(&cond_src, env, scope)
                        .map_err(|e| annotate_err(e, &ctx_name, line))?;
                    if cond != 0.0 {
                        let mut child_env = env.clone();
                        self.run_block(&block, &mut child_env, scope, parent, prefix, counts)?;
                        prev_if = Some(true);
                    } else {
                        prev_if = Some(false);
                    }
                } else if stmt.words.is_empty() {
                    if prev_if == Some(false) {
                        let mut child_env = env.clone();
                        self.run_block(&block, &mut child_env, scope, parent, prefix, counts)?;
                    }
                    prev_if = None;
                } else if stmt.words.first().map(|s| s.as_str()) == Some("if") && stmt.words.len() >= 2 {
                    if prev_if == Some(false) {
                        let cond_src = stmt.words[1..].join(" ");
                        let cond = self
                            .eval_scoped_num(&cond_src, env, scope)
                            .map_err(|e| annotate_err(e, &ctx_name, line))?;
                        if cond != 0.0 {
                            let mut child_env = env.clone();
                            self.run_block(&block, &mut child_env, scope, parent, prefix, counts)?;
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
            if let Err(err) = self.exec_stmt(stmt, env, scope, parent, prefix, counts) {
                return Err(annotate_err(err, &ctx_name, line));
            }
        }
        Ok(())
    }

    fn exec_stmt(
        &mut self,
        stmt: &Statement,
        env: &mut EvalContext,
        scope: &mut SpatialScope,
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
                return self.exec_let_stmt(stmt, env, scope, parent, prefix, counts);
            }
            "place" => {
                self.exec_place_stmt(&stmt.words, stmt.span.line, None, env, scope, parent, prefix, counts)?;
                return Ok(());
            }
            "attach" => {
                self.exec_attach_stmt(&stmt.words, stmt.span.line, None, env, scope, prefix, counts)?;
                return Ok(());
            }
            "span" => {
                self.exec_span_stmt(&stmt.words, stmt.span.line, None, env, scope, prefix, counts)?;
                return Ok(());
            }
            "seat" => {
                self.exec_seat_stmt(&stmt.words, stmt.span.line, None, env, scope, parent, prefix, counts)?;
                return Ok(());
            }
            "port" => {
                return self.exec_port_decl(stmt, env, scope, parent);
            }
            "verify" => {
                *self.verify_config = Some(parse_verify_block(stmt, env)?);
                return Ok(());
            }
            "rig" => {
                let ruse = parse_rig_stmt(stmt)?;
                let base = if let Some(ref rname) = ruse.name {
                    if let Some(def_rig) = self.rig_defs.get(rname) {
                        Some(def_rig)
                    } else if ruse.has_block {
                        None
                    } else {
                        return Err(IrError::Compile(format!(
                            "line {}: unknown rig '{rname}'",
                            stmt.span.line
                        )));
                    }
                } else {
                    None
                };
                let spec = parse_rig_block(base, stmt, &ruse.opts, env)?;
                self.pending_rigs.push(spec);
                return Ok(());
            }
            "response" => {
                *self.response = parse_response_ir(stmt, env)?;
                return Ok(());
            }
            "for" => {
                let pairs = parse_for_pairs(&args)?;
                let body = stmt.block_stmts()?.to_vec();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_for_pairs(&pairs, &body, env, scope, parent, prefix, counts);
                self.include_in_bounds = prev_bounds;
                return res;
            }
            "at" => {
                let local = parse_transform_mat_scoped(&args, &opts, self, env, scope)?;
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                let mut child_scope = scope.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, &mut child_scope, parent * local, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                // Propagate handles & declared ports out of `at` blocks
                for (k, v) in child_scope.handles {
                    if !scope.handles.contains_key(&k) {
                        scope.handles.insert(k, v);
                    }
                }
                for (k, v) in child_scope.declared_ports {
                    scope.declared_ports.insert(k, v);
                }
                return Ok(());
            }
            "group" => {
                // `group name [tx ty tz] [rx= ry= rz= s= sx= sy= sz= bounds=0|1] { ... }`
                let gname = args
                    .first()
                    .ok_or_else(|| IrError::Compile("group requires a name".into()))?;
                let local = parse_transform_mat_scoped(&args[1..], &opts, self, env, scope)?;
                let body = stmt.block_stmts()?.to_vec();
                let path = Self::next_path(prefix, counts, gname);
                let start_idx = self.instances.len();
                let world_xform = parent * local;
                let group_node = self.add_node(
                    gname.to_string(),
                    Some(self.current_node),
                    local,
                    None,
                    world_xform,
                );
                let prev_node = self.current_node;
                self.current_node = group_node;
                let mut child_env = env.clone();
                let mut child_scope = scope.clone();
                child_scope.declared_ports.clear();
                let mut sub_counts = HashMap::new();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(
                    &body,
                    &mut child_env,
                    &mut child_scope,
                    world_xform,
                    &path,
                    &mut sub_counts,
                );
                self.include_in_bounds = prev_bounds;
                self.current_node = prev_node;
                res?;

                // Register a handle for this group AND nested `group/subhandle` handles in outer scope
                let inst_indices: Vec<usize> = (start_idx..self.instances.len()).collect();
                let mut g_bounds = Aabb::empty();
                for &idx in &inst_indices {
                    g_bounds.expand_aabb(self.instances[idx].world_bounds);
                }
                let mut g_ports = canonical_ports_for_aabb(g_bounds);
                for pf in g_ports.values_mut() {
                    pf.source_node = Some(group_node);
                }
                for (pk, pf) in &child_scope.declared_ports {
                    g_ports.insert(pk.clone(), *pf);
                }
                scope.handles.insert(
                    (*gname).to_string(),
                    PlacedHandle {
                        name: (*gname).to_string(),
                        path,
                        node_id: group_node,
                        world_xform,
                        bounds: g_bounds,
                        instance_indices: inst_indices,
                        ports: g_ports,
                    },
                );
                for (sub_k, sub_h) in child_scope.handles {
                    if !scope.handles.contains_key(&sub_k) {
                        scope
                            .handles
                            .insert(format!("{gname}/{sub_k}"), sub_h.clone());
                        if !sub_k.contains('/') {
                            scope.handles.insert(sub_k, sub_h);
                        }
                    }
                }
                return Ok(());
            }
            "paint" => {
                // `paint M { ... }` (replace all) OR `paint old -> new [old2 -> new2 ...] { ... }` (targeted remap)
                // Resolved lexically via `paint_stack` at emission time so distal kinematic attachments
                // NEVER inherit the kinematic parent's paint block!
                if args.is_empty() {
                    return Err(IrError::Compile(
                        "paint requires a material name/#color or `old -> new` remapping".into(),
                    ));
                }
                let is_remap = args.iter().any(|a| *a == "->" || a.contains("->"));
                let layer = if is_remap {
                    let mappings = parse_paint_remaps(&args)?;
                    let mut id_map: HashMap<u32, u32> = HashMap::new();
                    for (from_tok, to_tok) in mappings {
                        let from_id = self.resolve_mat(&from_tok, env)?;
                        let to_id = self.resolve_mat(&to_tok, env)?;
                        id_map.insert(from_id, to_id);
                    }
                    PaintLayer::Remap(id_map)
                } else {
                    let mat_id = self.resolve_mat(args[0], env)?;
                    PaintLayer::ReplaceAll(mat_id)
                };
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                let mut child_scope = scope.clone();
                self.paint_stack.push(layer);
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, &mut child_scope, parent, prefix, counts);
                self.include_in_bounds = prev_bounds;
                self.paint_stack.pop();
                res?;
                // Propagate handles & declared ports created inside `paint` so outer statements can reference them
                for (k, v) in child_scope.handles {
                    if !scope.handles.contains_key(&k) {
                        scope.handles.insert(k, v);
                    }
                }
                for (k, v) in child_scope.declared_ports {
                    scope.declared_ports.insert(k, v);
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
                let mut child_scope = scope.clone();
                let orig_handle_keys: HashSet<String> = scope.handles.keys().cloned().collect();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(
                    &body,
                    &mut child_env,
                    &mut child_scope,
                    Mat4::IDENTITY,
                    prefix,
                    counts,
                );
                self.include_in_bounds = prev_bounds;
                res?;
                let mut current: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                let mut cur_handles: Vec<(String, PlacedHandle)> = child_scope
                    .handles
                    .into_iter()
                    .filter(|(k, _)| !orig_handle_keys.contains(k))
                    .collect();

                for (ax_idx, scale_v) in axes.iter().enumerate() {
                    let r_mat = Mat4::from_scale(*scale_v);
                    let mut next = if keep { current.clone() } else { Vec::new() };
                    for inst in &current {
                        // Conjugate reflection: P * (R * M * R) * (R * mesh), keeping det > 0 & outward winding.
                        // Deterministic content_hash cache key (never Arc::as_ptr!).
                        let mesh_hex = blake3::Hash::from(inst.mesh.content_hash).to_hex();
                        let flip_key = format!(
                            "mirror:{ax_idx}:{:.0}:{:.0}:{:.0}:{mesh_hex}",
                            scale_v.x, scale_v.y, scale_v.z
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
                            node_id: inst.node_id,
                        });
                    }
                    current = next;

                    // Mirror handles with guaranteed right-handed ports (det = +1, outward normals)
                    let mut next_handles = if keep { cur_handles.clone() } else { Vec::new() };
                    for (hk, hh) in &cur_handles {
                        let mut mh = hh.clone();
                        mh.name = if keep {
                            format!("{hk}_m{}", ax_idx + 1)
                        } else {
                            hk.clone()
                        };
                        mh.world_xform = r_mat * hh.world_xform * r_mat;
                        mh.bounds = transform_aabb(hh.bounds, r_mat);
                        mh.ports = hh
                            .ports
                            .iter()
                            .map(|(pk, pf)| (pk.clone(), pf.mirror(r_mat)))
                            .collect();
                        next_handles.push((mh.name.clone(), mh));
                    }
                    cur_handles = next_handles;
                }
                let emit_start = self.instances.len();
                for inst in current {
                    // Already painted during body expansion: push raw to avoid double-remapping
                    self.push_instance_raw(
                        inst.mesh,
                        parent * inst.matrix,
                        inst.material_id,
                        inst.path,
                        inst.include_in_bounds,
                        self.current_node,
                    )?;
                }
                let emit_end = self.instances.len();
                let all_new: Vec<usize> = (emit_start..emit_end).collect();
                for (hk, mut hh) in cur_handles {
                    hh.world_xform = parent * hh.world_xform;
                    hh.bounds = transform_aabb(hh.bounds, parent);
                    hh.ports = hh
                        .ports
                        .into_iter()
                        .map(|(pk, pf)| (pk, pf.transform(parent).with_node(self.current_node)))
                        .collect();
                    hh.instance_indices = all_new.clone();
                    scope.handles.insert(hk, hh);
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
                    let mut child_scope = scope.clone();
                    if let Err(e) = self.run_block(&body, &mut child_env, &mut child_scope, parent * local, prefix, counts) {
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
                            let mut child_scope = scope.clone();
                            if let Err(e) = self.run_block(&body, &mut child_env, &mut child_scope, parent * tr, prefix, counts) {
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
                // Supports BOTH:
                // v1: `joint name px py pz ax ay az angle_expr [local=0|1] { ... }`
                // v2: `joint name at <port_or_vec3> axis=(ax,ay,az) angle=<expr> [local=0|1] { ... }`
                let (jname, pivot, axis, ang, local_frame, angle_expr_opt) = if args.len() == 8 {
                    let jname = args[0];
                    let pivot = Vec3::new(
                        self.eval_scoped_num(args[1], env, scope)?,
                        self.eval_scoped_num(args[2], env, scope)?,
                        self.eval_scoped_num(args[3], env, scope)?,
                    );
                    let axis = Vec3::new(
                        self.eval_scoped_num(args[4], env, scope)?,
                        self.eval_scoped_num(args[5], env, scope)?,
                        self.eval_scoped_num(args[6], env, scope)?,
                    )
                    .normalize_or_zero();
                    let ang = self.eval_scoped_num(args[7], env, scope)?.to_radians();
                    let local_frame = opt_num(&opts, "local", 0.0, env)? != 0.0;
                    (jname, pivot, axis, ang, local_frame, Some(args[7]))
                } else if !args.is_empty()
                    && (args.get(1) == Some(&"at") || opts.iter().any(|(k, _)| *k == "axis" || *k == "angle"))
                {
                    let jname = args[0];
                    let pivot_world = if args.get(1) == Some(&"at") && args.len() >= 3 {
                        if let Ok((pf, _, _)) = self.resolve_port_target(args[2], scope) {
                            pf.p
                        } else {
                            self.eval_scoped_vec3(args[2], env, scope)?
                        }
                    } else if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "at" || *k == "pivot") {
                        if let Ok((pf, _, _)) = self.resolve_port_target(v, scope) {
                            pf.p
                        } else {
                            self.eval_scoped_vec3(v, env, scope)?
                        }
                    } else {
                        Vec3::ZERO
                    };
                    let inv_parent = if Mat3::from_mat4(parent).determinant().abs() > 1e-12 {
                        parent.inverse()
                    } else {
                        Mat4::IDENTITY
                    };
                    let pivot = inv_parent.transform_point3(pivot_world);
                    let axis_v = if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "axis") {
                        self.eval_scoped_vec3(v, env, scope)?
                    } else {
                        Vec3::Z
                    }
                    .normalize_or_zero();
                    let angle_expr_opt = opts.iter().find(|(k, _)| *k == "angle").map(|(_, v)| *v);
                    let ang_deg = if let Some(v) = angle_expr_opt {
                        self.eval_scoped_num(v, env, scope)?
                    } else {
                        0.0
                    };
                    let local_frame = opt_num(&opts, "local", 0.0, env)? != 0.0;
                    (jname, pivot, axis_v, ang_deg.to_radians(), local_frame, angle_expr_opt)
                } else {
                    return Err(IrError::Compile(
                        "joint expects: joint name px py pz ax ay az angle [local=1] { ... } OR joint name at <port> axis=(ax,ay,az) angle=<deg> { ... }".into(),
                    ));
                };

                // Deterministically sample `(time_s, angle_rad)` keyframes over `[0, timeline.duration]`
                // for animated glTF 2.0 / OpenUSD export.
                let keyframes = {
                    let dur = self.timeline.duration.max(0.1);
                    let fps = self.timeline.fps.clamp(1.0, 60.0);
                    let steps = ((dur * fps).round() as usize).clamp(2, 60);
                    if let Some(expr_str) = angle_expr_opt {
                        let mut samples = Vec::with_capacity(steps + 1);
                        let mut min_a = f32::INFINITY;
                        let mut max_a = f32::NEG_INFINITY;
                        let mut sample_env = env.clone();
                        let mut ok = true;
                        for k in 0..=steps {
                            let tk = dur * (k as f32) / (steps as f32);
                            sample_env.vars.insert("t".to_string(), Value::Num(tk as f64));
                            match self.eval_scoped_num(expr_str, &sample_env, scope) {
                                Ok(deg) if deg.is_finite() => {
                                    let rad = deg.to_radians();
                                    min_a = min_a.min(rad);
                                    max_a = max_a.max(rad);
                                    samples.push((tk, rad));
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok && samples.len() >= 2 && (max_a - min_a) > 1e-6 {
                            samples
                        } else {
                            vec![(0.0, ang), (dur, ang)]
                        }
                    } else {
                        vec![(0.0, ang), (dur, ang)]
                    }
                };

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

                let world_xform = parent * rot;
                let parent_node = self.current_node;
                let joint_node = self.add_node(
                    jname.to_string(),
                    Some(parent_node),
                    Mat4::IDENTITY,
                    Some(JointSpec {
                        pivot: pivot.to_array(),
                        axis: axis.to_array(),
                        local_frame,
                        angle_rad: ang,
                        keyframes,
                    }),
                    world_xform,
                );

                // World-space rotation delta introduced by this joint (for attaching to pre-joint ports inside the joint)
                let inv_parent = if Mat3::from_mat4(parent).determinant().abs() > 1e-12 {
                    parent.inverse()
                } else {
                    Mat4::IDENTITY
                };
                let this_joint_delta = parent * rot * inv_parent;

                let prev_node = self.current_node;
                let prev_jdelta = self.active_joint_delta;
                let prev_jnode = self.active_joint_node;
                self.current_node = joint_node;
                self.active_joint_delta = this_joint_delta * prev_jdelta;
                self.active_joint_node = Some(joint_node);

                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let path = Self::next_path(prefix, counts, jname);
                let mut child_env = env.clone();
                let mut child_scope = scope.clone();
                child_scope.declared_ports.clear();
                let mut sub_counts = HashMap::new();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(
                    &body,
                    &mut child_env,
                    &mut child_scope,
                    world_xform,
                    &path,
                    &mut sub_counts,
                );
                self.include_in_bounds = prev_bounds;
                self.current_node = prev_node;
                self.active_joint_delta = prev_jdelta;
                self.active_joint_node = prev_jnode;
                res?;

                // Expose `jname` as a PlacedHandle in the enclosing scope with its declared `port`s
                // carrying `source_node = Some(joint_node)` for lexical-safe distal attachments!
                let inst_indices: Vec<usize> = (start_idx..self.instances.len()).collect();
                let mut j_bounds = Aabb::empty();
                for &idx in &inst_indices {
                    j_bounds.expand_aabb(self.instances[idx].world_bounds);
                }
                let mut j_ports = canonical_ports_for_aabb(j_bounds);
                for pf in j_ports.values_mut() {
                    pf.source_node = Some(joint_node);
                }
                for (pk, mut pf) in child_scope.declared_ports {
                    if pf.source_node.is_none() {
                        pf.source_node = Some(joint_node);
                    }
                    j_ports.insert(pk, pf);
                }
                scope.handles.insert(
                    jname.to_string(),
                    PlacedHandle {
                        name: jname.to_string(),
                        path,
                        node_id: joint_node,
                        world_xform,
                        bounds: j_bounds,
                        instance_indices: inst_indices,
                        ports: j_ports,
                    },
                );
                for (sub_k, sub_h) in child_scope.handles {
                    if !scope.handles.contains_key(&sub_k) {
                        scope.handles.insert(format!("{jname}/{sub_k}"), sub_h);
                    }
                }
                return Ok(());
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
                *self.explicit_sun_authored = true;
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
                let mut child_scope = scope.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, &mut child_scope, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                let produced: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                for inst in produced {
                    let baked = inst.mesh.transform(inst.matrix);
                    let mesh_hex = blake3::Hash::from(inst.mesh.content_hash).to_hex();
                    let key = blake3::hash(
                        format!("shell:{thickness:.5}:{sharp:.1}:{mesh_hex}:{}", inst.matrix)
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
                let mut child_scope = scope.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, &mut child_scope, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                res?;
                let produced: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                for inst in produced {
                    let t_g = Instant::now();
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
                    self.stats.geom_ms += t_g.elapsed().as_secs_f64() * 1000.0;
                    if !self.skip_ao_bake {
                        let t_ao = Instant::now();
                        bake_ao_and_curvature(&mut warped, self.compiler.bake_ao_rays);
                        self.stats.ao_bake_ms += t_ao.elapsed().as_secs_f64() * 1000.0;
                    }
                    self.push_instance(Arc::new(warped), parent, inst.material_id, inst.path, inst.include_in_bounds)?;
                }
                return Ok(());
            }
            "union" | "diff" | "intersect" | "hull" => {
                let res = opt_num(&opts, "res", 36.0, env)?.round() as usize;
                let start_idx = self.instances.len();
                let body = stmt.block_stmts()?.to_vec();
                let mut child_env = env.clone();
                let mut child_scope = scope.clone();
                self.include_in_bounds = stmt_bounds;
                let run_res = self.run_block(&body, &mut child_env, &mut child_scope, Mat4::IDENTITY, prefix, counts);
                self.include_in_bounds = prev_bounds;
                run_res?;
                let produced: Vec<InstanceIr> = self.instances.drain(start_idx..).collect();
                if produced.len() < 2 {
                    return Err(IrError::Compile(format!("{op} requires at least 2 solids")));
                }
                let mat_id = produced[0].material_id;
                let mesh = if op == "hull" {
                    let t_g = Instant::now();
                    let mut pts = Vec::new();
                    for inst in &produced {
                        let m = inst.mesh.transform(inst.matrix);
                        pts.extend(m.vertices.iter().map(|v| Vec3::from(v.pos)));
                    }
                    let mut m = make_convex_hull(&pts)?;
                    self.stats.geom_ms += t_g.elapsed().as_secs_f64() * 1000.0;
                    if !self.skip_ao_bake {
                        let t_ao = Instant::now();
                        bake_ao_and_curvature(&mut m, self.compiler.bake_ao_rays);
                        self.stats.ao_bake_ms += t_ao.elapsed().as_secs_f64() * 1000.0;
                    }
                    Arc::new(m)
                } else {
                    // Hybrid exact-mesh SDF boolean via BVH signed distance + Surface Nets
                    let t_g = Instant::now();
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
                    self.stats.geom_ms += t_g.elapsed().as_secs_f64() * 1000.0;
                    if !self.skip_ao_bake {
                        let t_ao = Instant::now();
                        bake_ao_and_curvature(&mut m, self.compiler.bake_ao_rays);
                        self.stats.ao_bake_ms += t_ao.elapsed().as_secs_f64() * 1000.0;
                    }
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
                let mut child_scope = scope.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.run_block(&body, &mut child_env, &mut child_scope, parent, prefix, counts);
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
                let t_g = Instant::now();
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
                self.stats.geom_ms += t_g.elapsed().as_secs_f64() * 1000.0;
                if !self.skip_ao_bake {
                    let t_ao = Instant::now();
                    bake_ao_and_curvature(&mut m, self.compiler.bake_ao_rays);
                    self.stats.ao_bake_ms += t_ao.elapsed().as_secs_f64() * 1000.0;
                }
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

                // Content-addressed deterministic cache key for scatter placement (content_hash, never Arc::as_ptr)
                let hash_inst = |h: &mut blake3::Hasher, inst: &InstanceIr| {
                    h.update(&inst.mesh.content_hash);
                    for f in inst.matrix.to_cols_array() {
                        h.update(&f.to_le_bytes());
                    }
                };
                let mut sh = blake3::Hasher::new();
                sh.update(b"scatter_v2:");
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
                    let mut child_scope = scope.clone();
                    let m = sample.matrix(align_normal);
                    if let Err(e) = self.run_block(&body, &mut child_env, &mut child_scope, m, &scatter_path, &mut sub_counts) {
                        run_res = Err(e);
                        break;
                    }
                }
                self.include_in_bounds = prev_bounds;
                return run_res;
            }
            _ => {}
        }

        // Otherwise check if `op` is a `def` placement (supports both `MyDef ...` and `MyDef(...) ...`)!
        let (def_name, paren_opts) = parse_def_call_or_header(op);
        if let Some(def_stmt) = self.defs.get(&def_name) {
            if def_stmt.op == "def" {
                let local = parse_transform_mat_scoped(&args, &opts, self, env, scope)?;
                let mut overrides = BTreeMap::new();
                for (k, v) in paren_opts {
                    overrides.insert(k, self.eval_scoped_value(&v, env, scope)?);
                }
                for (k, v) in &opts {
                    if !matches!(*k, "s" | "sx" | "sy" | "sz" | "rx" | "ry" | "rz" | "bounds") {
                        overrides.insert(k.to_string(), self.eval_scoped_value(v, env, scope)?);
                    }
                }
                let path = Self::next_path(prefix, counts, &def_name);
                let mut child_scope = scope.clone();
                self.include_in_bounds = stmt_bounds;
                let res = self.expand_def(&def_name, &overrides, parent * local, &path, env, &mut child_scope);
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
        scope: &mut SpatialScope,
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
            let mut child_scope = scope.clone();
            if rest.is_empty() {
                self.run_block(body, &mut child_env, &mut child_scope, parent, prefix, counts)?;
            } else {
                self.run_for_pairs(rest, body, &mut child_env, &mut child_scope, parent, prefix, counts)?;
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
            "box" if args.len() == 6 || args.len() == 3 || args.is_empty() => {
                let (pos, w, h, d) = if args.len() == 6 {
                    (
                        Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?),
                        eval_num(args[3], env)?,
                        eval_num(args[4], env)?,
                        eval_num(args[5], env)?,
                    )
                } else if args.len() == 3 {
                    (
                        Vec3::ZERO,
                        eval_num(args[0], env)?,
                        eval_num(args[1], env)?,
                        eval_num(args[2], env)?,
                    )
                } else {
                    (
                        Vec3::ZERO,
                        opt_num(opts, "w", 0.1, env)?,
                        opt_num(opts, "h", 0.1, env)?,
                        opt_num(opts, "d", 0.1, env)?,
                    )
                };
                let b_segs = opt_num(opts, "bevel_segs", 3.0, env)?.round() as usize;
                let key = format!("box:{w:.5}:{h:.5}:{d:.5}:{bevel:.5}:{b_segs}:{sharp:.1}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_box(w, h, d, bevel, b_segs, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "decal" if args.len() == 5 || args.len() == 2 || args.is_empty() => {
                // `decal M x y z w h [rx= ry= rz=]` or `decal M w h` or `decal M w=.. h=..`
                let (pos, w, h) = if args.len() == 5 {
                    (
                        Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?),
                        eval_num(args[3], env)?,
                        eval_num(args[4], env)?,
                    )
                } else if args.len() == 2 {
                    (Vec3::ZERO, eval_num(args[0], env)?, eval_num(args[1], env)?)
                } else {
                    (Vec3::ZERO, opt_num(opts, "w", 0.1, env)?, opt_num(opts, "h", 0.1, env)?)
                };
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
            "ball" if args.len() == 4 || args.len() == 6 || args.len() == 1 || args.len() == 3 || args.is_empty() => {
                let (pos, rx, ry, rz) = if args.len() == 4 || args.len() == 6 {
                    let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                    let rx = eval_num(args[3], env)?;
                    let (ry, rz) = if args.len() == 6 {
                        (eval_num(args[4], env)?, eval_num(args[5], env)?)
                    } else {
                        (rx, rx)
                    };
                    (pos, rx, ry, rz)
                } else if args.len() == 3 {
                    (Vec3::ZERO, eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?)
                } else if args.len() == 1 {
                    let r = eval_num(args[0], env)?;
                    (Vec3::ZERO, r, r, r)
                } else {
                    let r = opt_num(opts, "r", 0.05, env)?;
                    (Vec3::ZERO, opt_num(opts, "rx_r", r, env)?, opt_num(opts, "ry_r", r, env)?, opt_num(opts, "rz_r", r, env)?)
                };
                let key = format!("ball:{rx:.5}:{ry:.5}:{rz:.5}:{n}");
                let mesh = self
                    .compiler
                    .get_or_build_mesh(&key, self.stats, || make_ball(rx, ry, rz, n))?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "cyl" if args.len() == 5 || args.len() == 6 || args.len() == 2 || args.len() == 3 || args.is_empty() => {
                let (pos, r, h, top) = if args.len() == 5 || args.len() == 6 {
                    let pos = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                    let r = eval_num(args[3], env)?;
                    let h = eval_num(args[4], env)?;
                    let top = if args.len() == 6 { eval_num(args[5], env)? } else { opt_num(opts, "top", r, env)? };
                    (pos, r, h, top)
                } else if args.len() == 2 || args.len() == 3 {
                    let r = eval_num(args[0], env)?;
                    let h = eval_num(args[1], env)?;
                    let top = if args.len() == 3 { eval_num(args[2], env)? } else { opt_num(opts, "top", r, env)? };
                    (Vec3::ZERO, r, h, top)
                } else {
                    let r = opt_num(opts, "r", 0.05, env)?;
                    let h = opt_num(opts, "h", 0.1, env)?;
                    let top = opt_num(opts, "top", r, env)?;
                    (Vec3::ZERO, r, h, top)
                };
                let key = format!("cyl:{r:.5}:{h:.5}:{top:.5}:{bevel:.5}:{n}:{sharp:.1}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_cyl(r, h, top, bevel, n, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "ring" if args.len() == 5 || args.len() == 2 || args.is_empty() => {
                let (pos, major, minor) = if args.len() == 5 {
                    (
                        Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?),
                        eval_num(args[3], env)?,
                        eval_num(args[4], env)?,
                    )
                } else if args.len() == 2 {
                    (Vec3::ZERO, eval_num(args[0], env)?, eval_num(args[1], env)?)
                } else {
                    (Vec3::ZERO, opt_num(opts, "R", 0.1, env)?, opt_num(opts, "r", 0.01, env)?)
                };
                let key = format!("ring:{major:.5}:{minor:.5}:{n}");
                let mesh = self
                    .compiler
                    .get_or_build_mesh(&key, self.stats, || make_ring(major, minor, n))?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "rod" | "beam" if args.len() == 7 || args.len() == 8 || args.len() == 2 || args.len() == 3 => {
                let (frame, len, r, r2) = if args.len() == 7 || args.len() == 8 {
                    let a = Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?);
                    let b = Vec3::new(eval_num(args[3], env)?, eval_num(args[4], env)?, eval_num(args[5], env)?);
                    let (frame, len) = endpoint_frame(a, b)?;
                    let r = eval_num(args[6], env)?;
                    let r2 = if args.len() == 8 { eval_num(args[7], env)? } else { r };
                    (frame, len, r, r2)
                } else {
                    // Concise centered form: `rod M len r [r2]` or `beam M len w [h]`
                    let len = eval_num(args[0], env)?;
                    let r = eval_num(args[1], env)?;
                    let r2 = if args.len() == 3 { eval_num(args[2], env)? } else { r };
                    (Mat4::IDENTITY, len, r, r2)
                };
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
            "disc" if args.len() == 4 || args.len() == 1 || args.is_empty() => {
                // `disc M x y z r [inner_r=0] [h=0.004]` or `disc M r [...]` or `disc M r=.. [...]`
                let (pos, r) = if args.len() == 4 {
                    (
                        Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?),
                        eval_num(args[3], env)?,
                    )
                } else if args.len() == 1 {
                    (Vec3::ZERO, eval_num(args[0], env)?)
                } else {
                    (Vec3::ZERO, opt_num(opts, "r", 0.05, env)?)
                };
                let inner_r = opt_num(opts, "inner_r", 0.0, env)?.max(0.0);
                let h = opt_num(opts, "h", 0.004, env)?.max(1e-4);
                let key = format!("disc:{r:.5}:{inner_r:.5}:{h:.5}:{n}:{sharp:.1}");
                let mesh = self.compiler.get_or_build_mesh(&key, self.stats, || {
                    make_disc(r, inner_r, h, n, sharp)
                })?;
                Ok((mesh, Mat4::from_translation(pos) * rot_scale))
            }
            "band" if args.len() == 5 || args.len() == 2 || args.is_empty() => {
                // `band M x y z r h [thickness=0.01]` or `band M r h [...]` or `band M r=.. h=.. [...]`
                let (pos, r, h) = if args.len() == 5 {
                    (
                        Vec3::new(eval_num(args[0], env)?, eval_num(args[1], env)?, eval_num(args[2], env)?),
                        eval_num(args[3], env)?,
                        eval_num(args[4], env)?,
                    )
                } else if args.len() == 2 {
                    (Vec3::ZERO, eval_num(args[0], env)?, eval_num(args[1], env)?)
                } else {
                    (Vec3::ZERO, opt_num(opts, "r", 0.05, env)?, opt_num(opts, "h", 0.05, env)?)
                };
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

fn parse_rot_scale_scoped(
    opts: &[(&str, &str)],
    state: &ExpandState,
    env: &EvalContext,
    scope: &SpatialScope,
) -> Result<Mat4> {
    let opt_snum = |key: &str, default: f32| -> Result<f32> {
        if let Some((_, v)) = opts.iter().find(|(k, _)| *k == key) {
            state.eval_scoped_num(v, env, scope)
        } else {
            Ok(default)
        }
    };
    let s = opt_snum("s", 1.0)?;
    let sx = s * opt_snum("sx", 1.0)?;
    let sy = s * opt_snum("sy", 1.0)?;
    let sz = s * opt_snum("sz", 1.0)?;
    let rx = opt_snum("rx", 0.0)?.to_radians();
    let ry = opt_snum("ry", 0.0)?.to_radians();
    let rz = opt_snum("rz", 0.0)?.to_radians();
    let rot = Mat4::from_rotation_y(ry) * Mat4::from_rotation_x(rx) * Mat4::from_rotation_z(rz);
    Ok(rot * Mat4::from_scale(Vec3::new(sx, sy, sz)))
}

fn parse_transform_mat_scoped(
    args: &[&str],
    opts: &[(&str, &str)],
    state: &ExpandState,
    env: &EvalContext,
    scope: &SpatialScope,
) -> Result<Mat4> {
    let trans = if args.len() == 3 {
        Mat4::from_translation(Vec3::new(
            state.eval_scoped_num(args[0], env, scope)?,
            state.eval_scoped_num(args[1], env, scope)?,
            state.eval_scoped_num(args[2], env, scope)?,
        ))
    } else if args.len() == 1 {
        let p = state.eval_scoped_vec3(args[0], env, scope)?;
        Mat4::from_translation(p)
    } else if args.is_empty() {
        Mat4::IDENTITY
    } else {
        return Err(IrError::Compile(format!(
            "expected 0, 1 (Vec3), or 3 position coordinates, got {}",
            args.len()
        )));
    };
    Ok(trans * parse_rot_scale_scoped(opts, state, env, scope)?)
}

fn vec3_to_expr(v: Vec3) -> Expr {
    Expr::Tuple3(
        Box::new(Expr::Num(v.x as f64)),
        Box::new(Expr::Num(v.y as f64)),
        Box::new(Expr::Num(v.z as f64)),
    )
}

fn frame_field_expr(frame: &PortFrame, field: &str) -> Option<Expr> {
    match field {
        "p" | "pos" | "origin" => Some(vec3_to_expr(frame.p)),
        "n" | "normal" => Some(vec3_to_expr(frame.n)),
        "t" | "tangent" => Some(vec3_to_expr(frame.t)),
        "b" | "bitangent" => Some(vec3_to_expr(frame.b)),
        _ => None,
    }
}

fn bounds_field_expr(b: Aabb, field: &str) -> Option<Expr> {
    match field {
        "min_x" => Some(Expr::Num(b.min.x as f64)),
        "max_x" => Some(Expr::Num(b.max.x as f64)),
        "min_y" => Some(Expr::Num(b.min.y as f64)),
        "max_y" => Some(Expr::Num(b.max.y as f64)),
        "min_z" => Some(Expr::Num(b.min.z as f64)),
        "max_z" => Some(Expr::Num(b.max.z as f64)),
        "size_x" => Some(Expr::Num((b.max.x - b.min.x) as f64)),
        "size_y" => Some(Expr::Num((b.max.y - b.min.y) as f64)),
        "size_z" => Some(Expr::Num((b.max.z - b.min.z) as f64)),
        "center" => Some(vec3_to_expr(b.center())),
        _ => None,
    }
}

fn rewrite_spatial_expr(expr: Expr, scope: &SpatialScope) -> Expr {
    match expr {
        Expr::Field(base, field) => {
            // 1. Check 2-level `handle.port.{p|n|t|b}` (or `part.port.{p|n|t|b}`)
            if let Expr::Field(ref root, ref port_name) = *base {
                if let Expr::Ident(ref hname) = **root {
                    if let Some(frame) = scope
                        .handles
                        .get(hname.as_str())
                        .and_then(|h| h.ports.get(port_name.as_str()))
                        .or_else(|| {
                            scope
                                .parts
                                .get(hname.as_str())
                                .and_then(|p| p.ports.get(port_name.as_str()))
                        })
                    {
                        if let Some(e) = frame_field_expr(frame, &field) {
                            return e;
                        }
                    }
                }
            }
            // 2. Check 1-level `frame.{p|n|t|b}` or `handle.{bounds_field|port}`
            if let Expr::Ident(ref name) = *base {
                if let Some(fb) = scope.frames.get(name.as_str()) {
                    if let Some(e) = frame_field_expr(&fb.frame, &field) {
                        return e;
                    }
                }
                if let Some(h) = scope.handles.get(name.as_str()) {
                    if let Some(e) = bounds_field_expr(h.bounds, &field) {
                        return e;
                    }
                    if let Some(pf) = h.ports.get(field.as_str()) {
                        return vec3_to_expr(pf.p);
                    }
                }
                if let Some(p) = scope.parts.get(name.as_str()) {
                    if let Some(e) = bounds_field_expr(p.bounds, &field) {
                        return e;
                    }
                    if let Some(pf) = p.ports.get(field.as_str()) {
                        return vec3_to_expr(pf.p);
                    }
                }
            }
            // 3. Recurse (e.g., `handle.top.p.y` -> `Field(Tuple3(...), "y")`)
            Expr::Field(Box::new(rewrite_spatial_expr(*base, scope)), field)
        }
        Expr::Ident(ref name) => {
            if let Some(fb) = scope.frames.get(name.as_str()) {
                vec3_to_expr(fb.frame.p)
            } else {
                expr
            }
        }
        Expr::Tuple3(a, b, c) => Expr::Tuple3(
            Box::new(rewrite_spatial_expr(*a, scope)),
            Box::new(rewrite_spatial_expr(*b, scope)),
            Box::new(rewrite_spatial_expr(*c, scope)),
        ),
        Expr::Unary(op, inner) => Expr::Unary(op, Box::new(rewrite_spatial_expr(*inner, scope))),
        Expr::Binary(op, l, r) => Expr::Binary(
            op,
            Box::new(rewrite_spatial_expr(*l, scope)),
            Box::new(rewrite_spatial_expr(*r, scope)),
        ),
        Expr::Call(name, args) => Expr::Call(
            name,
            args.into_iter()
                .map(|a| rewrite_spatial_expr(a, scope))
                .collect(),
        ),
        other => other,
    }
}

fn path_matches_tag(path: &str, pat: &str) -> bool {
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
