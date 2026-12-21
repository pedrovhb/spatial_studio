//! Layered declarative material compilation, `extends` inheritance, physical presets,
//! sequential coupled weathering (`grime`, `wear`, `dust`, `layer`), and constant literal
//! hoisting into `GpuMatParams` (`mat_params[p_base + k]`).

use std::collections::{BTreeMap, HashMap};

use studio_lang::wgsl::{
    emit_wgsl_expr, emit_wgsl_expr_hoisted, hex_to_linear_rgb, WgslEmitCtx, WgslParamBank,
    WgslType,
};
use studio_lang::{
    eval_expr, parse_expr, parse_layer_header, parse_mat_header, parse_weather_stmt, EvalContext,
    Expr, Statement, Value, WeatherKind,
};

use crate::{IrError, MaterialIr, Result};

const MAX_EXTENDS_DEPTH: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerBlend {
    Over,
    Add,
    Mul,
}

/// CPU-side snapshot of an evaluated material at a specific `(edge, cavity, ny, fbm)` sample.
/// Used by unit tests and static export approximations to verify coupled attenuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialLayerEval {
    pub color: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub coat: f32,
    pub emit: f32,
    pub trans: f32,
}

#[derive(Debug, Clone)]
enum LayerSpec {
    Explicit {
        name: String,
        stmt: Statement,
    },
    Weather {
        name: String,
        kind: WeatherKind,
        amount_expr: String,
        opts: Vec<(String, String)>,
        line: usize,
    },
}

fn apply_base_preset(mat: &mut MaterialIr, preset: &str, mat_name: &str, line: usize) -> Result<()> {
    match preset {
        "matte" => {
            mat.rough = 0.88;
            mat.metal = 0.0;
            mat.coat = 0.0;
            mat.coat_rough = 0.25;
            mat.trans = 0.0;
            mat.ior = 1.5;
            mat.sss = 0.0;
        }
        "painted" => {
            mat.rough = 0.42;
            mat.metal = 0.0;
            mat.coat = 0.35;
            mat.coat_rough = 0.14;
            mat.trans = 0.0;
            mat.ior = 1.5;
            mat.sss = 0.0;
        }
        "ceramic" => {
            mat.rough = 0.22;
            mat.metal = 0.0;
            mat.coat = 0.70;
            mat.coat_rough = 0.08;
            mat.trans = 0.0;
            mat.ior = 1.54;
            mat.sss = 0.0;
        }
        "metal" => {
            mat.rough = 0.26;
            mat.metal = 0.95;
            mat.coat = 0.0;
            mat.coat_rough = 0.12;
            mat.trans = 0.0;
            mat.ior = 1.5;
            mat.sss = 0.0;
        }
        "glass" => {
            mat.rough = 0.06;
            mat.metal = 0.0;
            mat.coat = 0.15;
            mat.coat_rough = 0.05;
            mat.trans = 0.92;
            mat.ior = 1.52;
            mat.sss = 0.0;
        }
        "wood" => {
            mat.rough = 0.58;
            mat.metal = 0.0;
            mat.coat = 0.18;
            mat.coat_rough = 0.25;
            mat.trans = 0.0;
            mat.ior = 1.5;
            mat.sss = 0.0;
        }
        "stone" => {
            mat.rough = 0.82;
            mat.metal = 0.0;
            mat.coat = 0.0;
            mat.coat_rough = 0.30;
            mat.trans = 0.0;
            mat.ior = 1.52;
            mat.sss = 0.0;
        }
        "cloth" => {
            mat.rough = 0.92;
            mat.metal = 0.0;
            mat.coat = 0.0;
            mat.coat_rough = 0.35;
            mat.trans = 0.0;
            mat.ior = 1.45;
            mat.sss = 0.12;
        }
        "skin" => {
            mat.rough = 0.48;
            mat.metal = 0.0;
            mat.coat = 0.08;
            mat.coat_rough = 0.30;
            mat.trans = 0.0;
            mat.ior = 1.40;
            mat.sss = 0.45;
        }
        other => {
            return Err(IrError::Compile(format!(
                "in 'mat {mat_name}' line {line}: unknown base preset '{other}' (expected matte|painted|ceramic|metal|glass|wood|stone|cloth|skin)"
            )));
        }
    }
    Ok(())
}

/// Resolve inheritance chain `[root_ancestor, ..., leaf]` with cycle and depth validation.
fn resolve_mat_chain<'a>(
    name: &str,
    defs: &'a BTreeMap<String, Statement>,
) -> Result<Vec<(String, &'a Statement)>> {
    let mut chain = Vec::new();
    let mut visited = Vec::new();
    let mut cur = name.to_string();
    loop {
        if visited.contains(&cur) {
            return Err(IrError::Compile(format!(
                "cyclic 'mat extends' inheritance detected involving '{cur}'"
            )));
        }
        if visited.len() > MAX_EXTENDS_DEPTH {
            return Err(IrError::Compile(format!(
                "material inheritance depth exceeds max {MAX_EXTENDS_DEPTH} at '{cur}'"
            )));
        }
        let stmt = defs.get(&cur).ok_or_else(|| {
            IrError::Compile(format!("mat '{name}': unknown parent material '{cur}'"))
        })?;
        if stmt.op != "mat" {
            return Err(IrError::Compile(format!(
                "mat '{name}': parent '{cur}' is not a material"
            )));
        }
        visited.push(cur.clone());
        let header = parse_mat_header(stmt)?;
        chain.push((cur, stmt));
        if let Some(parent) = header.parent {
            cur = parent;
        } else {
            break;
        }
    }
    chain.reverse();
    Ok(chain)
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
        Err(IrError::Compile(
            "let/const requires a variable name and expression".into(),
        ))
    }
}

fn parse_channel_stmt(s: &Statement, mat_name: &str) -> Result<(String, String)> {
    if let Some((k, v)) = split_inline_assign(&s.op) {
        let mut rhs = v.to_string();
        if !s.words.is_empty() {
            if !rhs.is_empty() {
                rhs.push(' ');
            }
            rhs.push_str(&s.words.join(" "));
        }
        Ok((k.to_string(), rhs))
    } else if s.words.first().map(|w| w.as_str()) == Some("=") && s.words.len() >= 2 {
        Ok((s.op.clone(), s.words[1..].join(" ")))
    } else if !s.words.is_empty() {
        Ok((s.op.clone(), s.words.join(" ")))
    } else {
        Err(IrError::Compile(format!(
            "in 'mat {mat_name}' line {}: expected channel assignment",
            s.span.line
        )))
    }
}

fn mat_expr_err_hint(expr_str: &str) -> &'static str {
    let bytes = expr_str.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'=' {
            let prev_cmp = i > 0 && matches!(bytes[i - 1], b'=' | b'!' | b'<' | b'>');
            let next_cmp = i + 1 < bytes.len() && bytes[i + 1] == b'=';
            if !prev_cmp && !next_cmp {
                return " (hint: separate multiple statements on one line with ';', e.g. `mat m { color = #ff3020; emit = 4.0 }`)";
            }
        }
    }
    ""
}

fn annotate_err(err: IrError, ctx: &str, line: usize) -> IrError {
    match err {
        IrError::Compile(m) => IrError::Compile(format!("in '{ctx}' line {line}: {m}")),
        other => IrError::Compile(format!("in '{ctx}' line {line}: {other}")),
    }
}

fn collect_hex_colors(expr: &Expr, base_env: &EvalContext, out: &mut Vec<[f32; 3]>) {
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

fn extract_clamp_midpoint(expr: &Expr, base_env: &EvalContext) -> Option<f32> {
    if let Expr::Call(name, args) = expr {
        if name == "clamp" && args.len() == 3 {
            let lo = eval_expr(&args[1], base_env).ok()?.as_num().ok()? as f32;
            let hi = eval_expr(&args[2], base_env).ok()?.as_num().ok()? as f32;
            return Some((lo + hi) * 0.5);
        }
    }
    None
}

fn find_first_sample_tex(expr: &Expr, tex_map: &HashMap<String, u32>) -> Option<u32> {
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

/// Compile a `mat` definition with optional `extends` inheritance, `base` presets,
/// sequential `layer` blocks, coupled `grime`/`wear`/`dust` weathering, and constant literal
/// hoisting into `MaterialIr::param_slots`.
pub fn compile_material_with_inheritance(
    id: u32,
    name: &str,
    defs: &BTreeMap<String, Statement>,
    tex_map: &HashMap<String, u32>,
    base_env: &EvalContext,
) -> Result<MaterialIr> {
    let chain = resolve_mat_chain(name, defs)?;
    let mut mat = MaterialIr::solid_color(id, name.to_string(), [0.7, 0.7, 0.7]);
    let mut bank = WgslParamBank::new();

    let mut wgsl_lines: Vec<String> = Vec::new();
    let mut deform_lines: Vec<String> = Vec::new();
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

    let mut block_hex_colors: Vec<[f32; 3]> = Vec::new();
    let mut color_was_const = false;

    // Collect merged layers (child replaces same-named parent layer, else appends).
    let mut layers: Vec<LayerSpec> = Vec::new();
    let mut push_or_replace_layer = |layer: LayerSpec| {
        let lname = match &layer {
            LayerSpec::Explicit { name, .. } => name.as_str(),
            LayerSpec::Weather { name, .. } => name.as_str(),
        };
        if let Some(existing) = layers.iter_mut().find(|l| match l {
            LayerSpec::Explicit { name, .. } => name == lname,
            LayerSpec::Weather { name, .. } => name == lname,
        }) {
            *existing = layer;
        } else {
            layers.push(layer);
        }
    };

    // Track procedural base channel statements by channel so child overrides cleanly replace parent base channels
    // without emitting dead WGSL or changing topology when a child sets a constant override.
    let mut base_channel_wgsl: Vec<(String, String)> = Vec::new();
    fn set_base_channel_wgsl(list: &mut Vec<(String, String)>, chan: &str, line: String) {
        if let Some(slot) = list.iter_mut().find(|(c, _)| c == chan) {
            slot.1 = line;
        } else {
            list.push((chan.to_string(), line));
        }
    }
    fn clear_base_channel_wgsl(list: &mut Vec<(String, String)>, chan: &str) {
        list.retain(|(c, _)| c != chan);
    }

    for (cur_name, stmt) in &chain {
        let header = parse_mat_header(stmt)?;
        let (args, opts) = stmt.split_fields();

        // 1-line shorthand compatibility (only when not `mat name extends parent` and not parameterized)
        let is_extends = header.parent.is_some();
        let sh_start = if args.get(1).map(|a| a.starts_with('(')).unwrap_or(false) {
            2
        } else {
            1
        };
        let sh_args = if args.len() > sh_start {
            &args[sh_start..]
        } else {
            &[]
        };
        if !is_extends {
            if !sh_args.is_empty() {
                let c_val = eval_expr(&parse_expr(sh_args[0])?, base_env)?;
                mat.base_color =
                    hex_to_linear_rgb(c_val.as_str()?).map_err(studio_lang::LangError::from)?;
                color_was_const = true;
                clear_base_channel_wgsl(&mut base_channel_wgsl, "color");
            }
            if sh_args.len() == 3 {
                let s_val = eval_expr(&parse_expr(sh_args[1])?, base_env)?;
                let sec =
                    hex_to_linear_rgb(s_val.as_str()?).map_err(studio_lang::LangError::from)?;
                let mask_ast = parse_expr(sh_args[2])?;
                let (mask_wgsl, mask_ty) = emit_wgsl_expr_hoisted(&mask_ast, &emit_ctx, &mut bank)
                    .map_err(|e| {
                        annotate_err(
                            studio_lang::LangError::from(e).into(),
                            &format!("mat {cur_name}"),
                            stmt.span.line,
                        )
                    })?;
                if mask_ty != WgslType::F32 {
                    return Err(IrError::Compile(format!(
                        "in 'mat {cur_name}' line {}: shorthand mask expression must evaluate to scalar f32",
                        stmt.span.line
                    )));
                }
                let sec_slot = bank.alloc_vec3(sec);
                wgsl_lines.push(format!("  let l_mask = clamp({mask_wgsl}, 0.0, 1.0);"));
                wgsl_lines.push(format!("  out.color = mix(out.color, {sec_slot}, l_mask);"));
                wgsl_lines.push("  out.bump = l_mask;".into());
            }
        }
        for (k, v) in &opts {
            let num = eval_expr(&parse_expr(v)?, base_env)?.as_num()? as f32;
            match *k {
                "rough" => {
                    mat.rough = num.clamp(0.04, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "rough");
                }
                "metal" => {
                    mat.metal = num.clamp(0.0, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "metal");
                }
                "emit" => {
                    mat.emit = num.clamp(0.0, 50.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "emit");
                }
                "alpha" => {
                    mat.alpha = num.clamp(0.01, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "alpha");
                }
                "coat" => {
                    mat.coat = num.clamp(0.0, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "coat");
                }
                "coat_rough" => {
                    mat.coat_rough = num.clamp(0.02, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "coat_rough");
                }
                "trans" => {
                    mat.trans = num.clamp(0.0, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "trans");
                }
                "ior" => {
                    mat.ior = num.clamp(1.0, 2.6);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "ior");
                }
                "sss" => {
                    mat.sss = num.clamp(0.0, 1.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "sss");
                }
                "bump" => {
                    mat.bump_scale = num;
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "bump_scale");
                }
                "normal_strength" => {
                    mat.normal_strength = num.clamp(0.0, 4.0);
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "normal_strength");
                }
                "alpha_cut" => {
                    mat.alpha_cut = num.clamp(0.0, 1.0);
                    if mat.alpha_cut > 0.0 {
                        mat.has_alpha_cut = true;
                    }
                    clear_base_channel_wgsl(&mut base_channel_wgsl, "alpha_cut");
                }
                other => {
                    return Err(IrError::Compile(format!(
                        "mat '{cur_name}': unknown option '{other}'"
                    )))
                }
            }
        }

        if let Some(block) = &stmt.block {
            for s in &block.statements {
                match s.op.as_str() {
                    "base" => {
                        let preset = s.words.first().ok_or_else(|| {
                            IrError::Compile(format!(
                                "in 'mat {cur_name}' line {}: base requires a preset name",
                                s.span.line
                            ))
                        })?;
                        apply_base_preset(&mut mat, preset, cur_name, s.span.line)?;
                        continue;
                    }
                    "layer" => {
                        let lh = parse_layer_header(s)?;
                        push_or_replace_layer(LayerSpec::Explicit {
                            name: lh.name,
                            stmt: s.clone(),
                        });
                        continue;
                    }
                    "grime" | "wear" | "dust" => {
                        let ws = parse_weather_stmt(s)?;
                        let wname = match ws.kind {
                            WeatherKind::Grime => "__weather_grime",
                            WeatherKind::Wear => "__weather_wear",
                            WeatherKind::Dust => "__weather_dust",
                        };
                        push_or_replace_layer(LayerSpec::Weather {
                            name: wname.to_string(),
                            kind: ws.kind,
                            amount_expr: ws.amount_expr,
                            opts: ws.opts,
                            line: s.span.line,
                        });
                        continue;
                    }
                    "let" => {
                        let (var, expr_str) = parse_let_or_assign_rhs(&s.words)
                            .map_err(|e| annotate_err(e, &format!("mat {cur_name}"), s.span.line))?;
                        let ast = parse_expr(&expr_str).map_err(|e| {
                            let hint = mat_expr_err_hint(&expr_str);
                            annotate_err(
                                IrError::Compile(format!("{e}{hint}")),
                                &format!("mat {cur_name}"),
                                s.span.line,
                            )
                        })?;
                        collect_hex_colors(&ast, base_env, &mut block_hex_colors);
                        if mat.primary_tex.is_none() {
                            if let Some(tid) = find_first_sample_tex(&ast, tex_map) {
                                mat.primary_tex = Some(tid);
                            }
                        }
                        let (w, ty) = emit_wgsl_expr_hoisted(&ast, &emit_ctx, &mut bank).map_err(
                            |e| {
                                annotate_err(
                                    studio_lang::LangError::from(e).into(),
                                    &format!("mat {cur_name}"),
                                    s.span.line,
                                )
                            },
                        )?;
                        let already_declared = emit_ctx.locals.contains_key(&var);
                        emit_ctx.locals.insert(var.clone(), ty);
                        if already_declared {
                            wgsl_lines.push(format!("  l_{var} = {w};"));
                        } else {
                            wgsl_lines.push(format!("  var l_{var} = {w};"));
                        }
                        if let Ok((dw, dty)) = emit_wgsl_expr(&ast, &deform_emit_ctx) {
                            let d_declared = deform_emit_ctx.locals.contains_key(&var);
                            deform_emit_ctx.locals.insert(var.clone(), dty);
                            if d_declared {
                                deform_lines.push(format!("  l_{var} = {dw};"));
                            } else {
                                deform_lines.push(format!("  var l_{var} = {dw};"));
                            }
                        }
                        continue;
                    }
                    _ => {}
                }

                let (chan, expr_str) = parse_channel_stmt(s, cur_name)?;
                let ast = parse_expr(&expr_str).map_err(|e| {
                    let hint = mat_expr_err_hint(&expr_str);
                    annotate_err(
                        IrError::Compile(format!("{e}{hint}")),
                        &format!("mat {cur_name}"),
                        s.span.line,
                    )
                })?;

                // Material-level stylized ink toggle (`ink = 0|1`)
                if chan == "ink" {
                    let val = eval_expr(&ast, base_env).map_err(|e| {
                        annotate_err(e.into(), &format!("mat {cur_name}"), s.span.line)
                    })?;
                    mat.ink_enabled = val.as_num().map_err(|e| {
                        annotate_err(e.into(), &format!("mat {cur_name}"), s.span.line)
                    })? != 0.0;
                    continue;
                }

                // Vertex deformation channels
                if matches!(chan.as_str(), "deform" | "deform_x" | "deform_y" | "deform_z") {
                    let (dw, dty) = emit_wgsl_expr(&ast, &deform_emit_ctx).map_err(|e| {
                        let hint = if expr_str.contains("sample(") {
                            " (texture sample() is not supported inside vertex deform)"
                        } else {
                            ""
                        };
                        IrError::Compile(format!(
                            "in 'mat {cur_name}' line {}: {e}{hint}",
                            s.span.line
                        ))
                    })?;
                    match chan.as_str() {
                        "deform" => match dty {
                            WgslType::F32 => {
                                deform_lines.push(format!("  d_out += in_normal * ({dw});"))
                            }
                            WgslType::Vec3 => deform_lines.push(format!("  d_out += {dw};")),
                        },
                        "deform_x" | "deform_y" | "deform_z" => {
                            if dty != WgslType::F32 {
                                return Err(IrError::Compile(format!(
                                    "in 'mat {cur_name}' line {}: channel '{chan}' expects scalar f32",
                                    s.span.line
                                )));
                            }
                            let axis = &chan[7..];
                            deform_lines.push(format!("  d_out.{axis} += {dw};"));
                        }
                        _ => unreachable!(),
                    }
                    has_deform = true;
                    continue;
                }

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

                // Extract constant fallback values onto MaterialIr (for glTF/USD export & CPU inspection),
                // while still emitting hoisted `mat_params[p_base + k]` WGSL below so shader topology
                // remains invariant on literal edits and explicit block channels (e.g. `ior`) are emitted.
                if let Ok(const_val) = eval_expr(&ast, base_env) {
                    match (chan.as_str(), const_val) {
                        ("color", Value::Str(hex)) => {
                            mat.base_color = hex_to_linear_rgb(&hex)
                                .map_err(studio_lang::LangError::from)?;
                            color_was_const = true;
                        }
                        ("color", Value::Vec3(v)) => {
                            mat.base_color = [v[0] as f32, v[1] as f32, v[2] as f32];
                            color_was_const = true;
                        }
                        ("rough", Value::Num(n)) => mat.rough = (n as f32).clamp(0.04, 1.0),
                        ("metal", Value::Num(n)) => mat.metal = (n as f32).clamp(0.0, 1.0),
                        ("emit", Value::Num(n)) => mat.emit = (n as f32).clamp(0.0, 50.0),
                        ("emit", Value::Str(hex)) => {
                            let rgb = hex_to_linear_rgb(&hex)
                                .map_err(studio_lang::LangError::from)?;
                            mat.emit_color = Some(rgb);
                            if mat.emit <= 0.0 {
                                mat.emit = 1.0;
                            }
                        }
                        ("emit_color", Value::Str(hex)) => {
                            let rgb = hex_to_linear_rgb(&hex)
                                .map_err(studio_lang::LangError::from)?;
                            mat.emit_color = Some(rgb);
                        }
                        ("alpha", Value::Num(n)) => mat.alpha = (n as f32).clamp(0.0, 1.0),
                        ("coat", Value::Num(n)) => mat.coat = (n as f32).clamp(0.0, 1.0),
                        ("coat_rough", Value::Num(n)) => {
                            mat.coat_rough = (n as f32).clamp(0.02, 1.0)
                        }
                        ("trans", Value::Num(n)) => mat.trans = (n as f32).clamp(0.0, 1.0),
                        ("ior", Value::Num(n)) => mat.ior = (n as f32).clamp(1.0, 2.6),
                        ("sss", Value::Num(n)) => mat.sss = (n as f32).clamp(0.0, 1.0),
                        ("bump_scale", Value::Num(n)) => mat.bump_scale = n as f32,
                        ("normal_strength", Value::Num(n)) => {
                            mat.normal_strength = (n as f32).clamp(0.0, 4.0)
                        }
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
                        "rough" => mat.rough = mid.clamp(0.04, 1.0),
                        "metal" => mat.metal = mid.clamp(0.0, 1.0),
                        "coat" => mat.coat = mid.clamp(0.0, 1.0),
                        "sss" => mat.sss = mid.clamp(0.0, 1.0),
                        _ => {}
                    }
                }

                let (w, ty) = emit_wgsl_expr_hoisted(&ast, &emit_ctx, &mut bank).map_err(|e| {
                    annotate_err(
                        studio_lang::LangError::from(e).into(),
                        &format!("mat {cur_name}"),
                        s.span.line,
                    )
                })?;
                let require_f32 = |ch: &str| -> Result<()> {
                    if ty != WgslType::F32 {
                        return Err(IrError::Compile(format!(
                            "in 'mat {cur_name}' line {}: channel '{ch}' expects scalar f32, got color/vec3",
                            s.span.line
                        )));
                    }
                    Ok(())
                };
                match chan.as_str() {
                    "color" => {
                        let expr_v3 = if ty == WgslType::Vec3 {
                            w
                        } else {
                            format!("vec3f({w})")
                        };
                        set_base_channel_wgsl(&mut base_channel_wgsl, "color", format!("  out.color = max({expr_v3}, vec3f(0.0));"));
                    }
                    "rough" => {
                        require_f32("rough")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "rough", format!("  out.rough = clamp({w}, 0.04, 1.0);"));
                    }
                    "metal" => {
                        require_f32("metal")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "metal", format!("  out.metal = clamp({w}, 0.0, 1.0);"));
                    }
                    "emit" => {
                        if ty == WgslType::Vec3 {
                            set_base_channel_wgsl(&mut base_channel_wgsl, 
                                "emit",
                                format!("  out.emit_color = max({w}, vec3f(0.0)); out.emit_has_color = 1.0; out.emit = 1.0;"),
                            );
                        } else {
                            set_base_channel_wgsl(&mut base_channel_wgsl, "emit", format!("  out.emit = clamp({w}, 0.0, 50.0);"));
                        }
                    }
                    "emit_color" => {
                        let expr_v3 = if ty == WgslType::Vec3 {
                            w
                        } else {
                            format!("vec3f({w})")
                        };
                        set_base_channel_wgsl(&mut base_channel_wgsl, 
                            "emit_color",
                            format!("  out.emit_color = max({expr_v3}, vec3f(0.0)); out.emit_has_color = 1.0;"),
                        );
                    }
                    "alpha" => {
                        require_f32("alpha")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "alpha", format!("  out.alpha = clamp({w}, 0.0, 1.0);"));
                    }
                    "coat" => {
                        require_f32("coat")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "coat", format!("  out.coat = clamp({w}, 0.0, 1.0);"));
                    }
                    "coat_rough" => {
                        require_f32("coat_rough")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "coat_rough", format!("  out.coat_rough = clamp({w}, 0.02, 1.0);"));
                    }
                    "trans" => {
                        require_f32("trans")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "trans", format!("  out.trans = clamp({w}, 0.0, 1.0);"));
                    }
                    "ior" => {
                        require_f32("ior")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "ior", format!("  out.ior = clamp({w}, 1.0, 2.6);"));
                    }
                    "sss" => {
                        require_f32("sss")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "sss", format!("  out.sss = clamp({w}, 0.0, 1.0);"));
                    }
                    "bump" => {
                        require_f32("bump")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "bump", format!("  out.bump = {w};"));
                        if mat.bump_scale == 0.0 {
                            mat.bump_scale = 0.015;
                        }
                    }
                    "bump_scale" => {
                        require_f32("bump_scale")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "bump_scale", format!("  out.bump_scale = {w};"));
                    }
                    "normal_map" => {
                        let expr_v3 = if ty == WgslType::Vec3 {
                            w
                        } else {
                            format!("vec3f({w})")
                        };
                        set_base_channel_wgsl(&mut base_channel_wgsl, 
                            "normal_map",
                            format!("  out.normal_map = {expr_v3}; out.has_normal_map = 1.0;"),
                        );
                    }
                    "normal_strength" => {
                        require_f32("normal_strength")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "normal_strength", format!("  out.normal_strength = clamp({w}, 0.0, 4.0);"));
                    }
                    "ao_mul" => {
                        require_f32("ao_mul")?;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "ao_mul", format!("  out.ao_mul = clamp({w}, 0.0, 1.0);"));
                    }
                    "alpha_cut" => {
                        require_f32("alpha_cut")?;
                        mat.has_alpha_cut = true;
                        set_base_channel_wgsl(&mut base_channel_wgsl, "alpha_cut", format!("  out.alpha_cut = clamp({w}, 0.0, 1.0);"));
                    }
                    other => {
                        return Err(IrError::Compile(format!(
                            "in 'mat {cur_name}' line {}: unknown PBR channel '{other}'",
                            s.span.line
                        )));
                    }
                }
            }
        }
    }

    // Flush active base channel procedural assignments before layers
    for (_, line) in base_channel_wgsl {
        wgsl_lines.push(line);
    }

    // Emit sequential layers & weathering shorthands (all literals hoisted into `bank`)
    for layer in &layers {
        match layer {
            LayerSpec::Explicit {
                name: lname,
                stmt: lstmt,
            } => {
                emit_explicit_layer(
                    name,
                    lname,
                    lstmt,
                    &emit_ctx,
                    &mut bank,
                    &mut mat,
                    &mut wgsl_lines,
                )?;
            }
            LayerSpec::Weather {
                kind,
                amount_expr,
                opts,
                line,
                ..
            } => {
                emit_weather_layer(
                    name,
                    *kind,
                    amount_expr,
                    opts,
                    *line,
                    &emit_ctx,
                    &mut bank,
                    &mut wgsl_lines,
                )?;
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

    mat.param_slots = bank.slots;
    mat.wgsl_body = wgsl_lines.join("\n");
    if has_deform {
        deform_lines.push("  is_active = 1.0;".into());
        mat.deform_wgsl_body = deform_lines.join("\n");
    }
    mat.content_hash = blake3::hash(format!("{mat:?}").as_bytes())
        .to_hex()
        .to_string();
    Ok(mat)
}

fn emit_explicit_layer(
    mat_name: &str,
    layer_name: &str,
    stmt: &Statement,
    parent_ctx: &WgslEmitCtx,
    bank: &mut WgslParamBank,
    mat: &mut MaterialIr,
    wgsl_lines: &mut Vec<String>,
) -> Result<()> {
    let body = stmt.block_stmts()?;
    let mut layer_ctx = parent_ctx.clone();
    let mut mask_wgsl: Option<String> = None;
    let mut blend = LayerBlend::Over;

    let mut local_lines: Vec<String> = Vec::new();
    let mut prop_assigns: Vec<(String, String, WgslType, usize)> = Vec::new();
    let mut has_coat = false;
    let mut has_emit = false;
    let mut has_trans = false;

    for s in body {
        match s.op.as_str() {
            "mask" => {
                let expr_str = if s.words.first().map(|w| w.as_str()) == Some("=") {
                    s.words[1..].join(" ")
                } else {
                    s.words.join(" ")
                };
                let ast = parse_expr(&expr_str).map_err(|e| {
                    annotate_err(
                        e.into(),
                        &format!("mat {mat_name} layer {layer_name}"),
                        s.span.line,
                    )
                })?;
                let (w, ty) = emit_wgsl_expr_hoisted(&ast, &layer_ctx, bank).map_err(|e| {
                    annotate_err(
                        studio_lang::LangError::from(e).into(),
                        &format!("mat {mat_name} layer {layer_name}"),
                        s.span.line,
                    )
                })?;
                if ty != WgslType::F32 {
                    return Err(IrError::Compile(format!(
                        "in 'mat {mat_name} layer {layer_name}' line {}: mask must be scalar f32",
                        s.span.line
                    )));
                }
                mask_wgsl = Some(w);
                continue;
            }
            "blend" => {
                let mode = s.words.first().map(|w| w.as_str()).unwrap_or("over");
                blend = match mode {
                    "over" => LayerBlend::Over,
                    "add" => LayerBlend::Add,
                    "mul" => LayerBlend::Mul,
                    other => {
                        return Err(IrError::Compile(format!(
                            "in 'mat {mat_name} layer {layer_name}' line {}: unknown blend '{other}' (expected over|add|mul)",
                            s.span.line
                        )));
                    }
                };
                continue;
            }
            "let" => {
                let (var, expr_str) = parse_let_or_assign_rhs(&s.words).map_err(|e| {
                    annotate_err(
                        e,
                        &format!("mat {mat_name} layer {layer_name}"),
                        s.span.line,
                    )
                })?;
                let ast = parse_expr(&expr_str).map_err(|e| {
                    annotate_err(
                        e.into(),
                        &format!("mat {mat_name} layer {layer_name}"),
                        s.span.line,
                    )
                })?;
                let (w, ty) = emit_wgsl_expr_hoisted(&ast, &layer_ctx, bank).map_err(|e| {
                    annotate_err(
                        studio_lang::LangError::from(e).into(),
                        &format!("mat {mat_name} layer {layer_name}"),
                        s.span.line,
                    )
                })?;
                layer_ctx.locals.insert(var.clone(), ty);
                local_lines.push(format!("    let l_{var} = {w};"));
                continue;
            }
            _ => {}
        }

        let (chan, expr_str) = parse_channel_stmt(s, mat_name)?;
        let ast = parse_expr(&expr_str).map_err(|e| {
            annotate_err(
                e.into(),
                &format!("mat {mat_name} layer {layer_name}"),
                s.span.line,
            )
        })?;
        let (w, ty) = emit_wgsl_expr_hoisted(&ast, &layer_ctx, bank).map_err(|e| {
            annotate_err(
                studio_lang::LangError::from(e).into(),
                &format!("mat {mat_name} layer {layer_name}"),
                s.span.line,
            )
        })?;
        match chan.as_str() {
            "coat" => has_coat = true,
            "emit" | "emit_color" => has_emit = true,
            "trans" => has_trans = true,
            _ => {}
        }
        prop_assigns.push((chan, w, ty, s.span.line));
    }

    let mask_expr = mask_wgsl.unwrap_or_else(|| bank.alloc_f32(1.0));
    wgsl_lines.push("  {".into());
    for l in local_lines {
        wgsl_lines.push(l);
    }
    wgsl_lines.push(format!("    let lm = clamp({mask_expr}, 0.0, 1.0);"));

    for (chan, w, ty, line) in prop_assigns {
        let req_f32 = |ch: &str| -> Result<()> {
            if ty != WgslType::F32 {
                return Err(IrError::Compile(format!(
                    "in 'mat {mat_name} layer {layer_name}' line {line}: '{ch}' expects scalar f32"
                )));
            }
            Ok(())
        };
        match chan.as_str() {
            "color" => {
                let v3 = if ty == WgslType::Vec3 {
                    w
                } else {
                    format!("vec3f({w})")
                };
                match blend {
                    LayerBlend::Over => {
                        wgsl_lines.push(format!("    out.color = mix(out.color, max({v3}, vec3f(0.0)), lm);"));
                    }
                    LayerBlend::Add => {
                        wgsl_lines.push(format!("    out.color = max(out.color + ({v3}) * lm, vec3f(0.0));"));
                    }
                    LayerBlend::Mul => {
                        wgsl_lines.push(format!("    out.color = mix(out.color, out.color * max({v3}, vec3f(0.0)), lm);"));
                    }
                }
            }
            "rough" => {
                req_f32("rough")?;
                wgsl_lines.push(format!("    out.rough = mix(out.rough, clamp({w}, 0.04, 1.0), lm);"));
            }
            "metal" => {
                req_f32("metal")?;
                wgsl_lines.push(format!("    out.metal = mix(out.metal, clamp({w}, 0.0, 1.0), lm);"));
            }
            "coat" => {
                req_f32("coat")?;
                wgsl_lines.push(format!("    out.coat = mix(out.coat, clamp({w}, 0.0, 1.0), lm);"));
            }
            "coat_rough" => {
                req_f32("coat_rough")?;
                wgsl_lines.push(format!("    out.coat_rough = mix(out.coat_rough, clamp({w}, 0.02, 1.0), lm);"));
            }
            "emit" => {
                if ty == WgslType::Vec3 {
                    wgsl_lines.push(format!(
                        "    let prev_ec = select(out.color * out.emit, out.emit_color * out.emit, out.emit_has_color > 0.5);"
                    ));
                    wgsl_lines.push(format!(
                        "    out.emit_color = mix(prev_ec, max({w}, vec3f(0.0)), lm); out.emit_has_color = 1.0; out.emit = 1.0;"
                    ));
                } else {
                    wgsl_lines.push(format!("    out.emit = mix(out.emit, clamp({w}, 0.0, 50.0), lm);"));
                }
            }
            "emit_color" => {
                let v3 = if ty == WgslType::Vec3 {
                    w
                } else {
                    format!("vec3f({w})")
                };
                wgsl_lines.push(format!(
                    "    out.emit_color = mix(out.emit_color, max({v3}, vec3f(0.0)), lm); out.emit_has_color = 1.0;"
                ));
            }
            "trans" => {
                req_f32("trans")?;
                wgsl_lines.push(format!("    out.trans = mix(out.trans, clamp({w}, 0.0, 1.0), lm);"));
            }
            "ior" => {
                req_f32("ior")?;
                wgsl_lines.push(format!("    out.ior = mix(out.ior, clamp({w}, 1.0, 2.6), lm);"));
            }
            "sss" => {
                req_f32("sss")?;
                wgsl_lines.push(format!("    out.sss = mix(out.sss, clamp({w}, 0.0, 1.0), lm);"));
            }
            "bump" => {
                req_f32("bump")?;
                wgsl_lines.push(format!("    out.bump = mix(out.bump, {w}, lm);"));
                if mat.bump_scale == 0.0 {
                    mat.bump_scale = 0.015;
                }
            }
            "alpha" => {
                req_f32("alpha")?;
                wgsl_lines.push(format!("    out.alpha = mix(out.alpha, clamp({w}, 0.0, 1.0), lm);"));
            }
            other => {
                return Err(IrError::Compile(format!(
                    "in 'mat {mat_name} layer {layer_name}' line {line}: unknown channel '{other}'"
                )));
            }
        }
    }

    // Coupled dielectric attenuation for opaque covering layers (unless explicitly overridden)
    if !has_trans {
        if !has_coat {
            wgsl_lines.push("    out.coat = mix(out.coat, 0.0, lm);".into());
        }
        if !has_emit {
            wgsl_lines.push("    out.emit = mix(out.emit, 0.0, lm);".into());
            wgsl_lines.push("    out.emit_color = mix(out.emit_color, vec3f(0.0), lm);".into());
        }
        wgsl_lines.push("    out.trans = mix(out.trans, 0.0, lm);".into());
    }
    wgsl_lines.push("  }".into());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_weather_layer(
    mat_name: &str,
    kind: WeatherKind,
    amount_expr: &str,
    opts: &[(String, String)],
    line: usize,
    ctx: &WgslEmitCtx,
    bank: &mut WgslParamBank,
    wgsl_lines: &mut Vec<String>,
) -> Result<()> {
    let amt_ast = parse_expr(amount_expr)
        .map_err(|e| annotate_err(e.into(), &format!("mat {mat_name}"), line))?;
    let (amt_w, amt_ty) = emit_wgsl_expr_hoisted(&amt_ast, ctx, bank).map_err(|e| {
        annotate_err(
            studio_lang::LangError::from(e).into(),
            &format!("mat {mat_name}"),
            line,
        )
    })?;
    if amt_ty != WgslType::F32 {
        return Err(IrError::Compile(format!(
            "in 'mat {mat_name}' line {line}: weathering amount must be scalar f32"
        )));
    }

    let emit_opt_f32 = |key: &str, default: f32, bank: &mut WgslParamBank| -> Result<String> {
        if let Some((_, v)) = opts.iter().find(|(k, _)| k == key) {
            let ast = parse_expr(v)
                .map_err(|e| annotate_err(e.into(), &format!("mat {mat_name}"), line))?;
            let (w, ty) = emit_wgsl_expr_hoisted(&ast, ctx, bank).map_err(|e| {
                annotate_err(
                    studio_lang::LangError::from(e).into(),
                    &format!("mat {mat_name}"),
                    line,
                )
            })?;
            if ty != WgslType::F32 {
                return Err(IrError::Compile(format!(
                    "in 'mat {mat_name}' line {line}: option '{key}' expects scalar f32"
                )));
            }
            Ok(w)
        } else {
            Ok(bank.alloc_f32(default))
        }
    };

    let emit_opt_color = |key: &str, default_hex: &str, bank: &mut WgslParamBank| -> Result<(String, bool)> {
        if let Some((_, v)) = opts.iter().find(|(k, _)| k == key) {
            let ast = parse_expr(v)
                .map_err(|e| annotate_err(e.into(), &format!("mat {mat_name}"), line))?;
            let (w, ty) = emit_wgsl_expr_hoisted(&ast, ctx, bank).map_err(|e| {
                annotate_err(
                    studio_lang::LangError::from(e).into(),
                    &format!("mat {mat_name}"),
                    line,
                )
            })?;
            let v3 = if ty == WgslType::Vec3 {
                w
            } else {
                format!("vec3f({w})")
            };
            Ok((v3, true))
        } else {
            let rgb = hex_to_linear_rgb(default_hex).map_err(studio_lang::LangError::from)?;
            Ok((bank.alloc_vec3(rgb), false))
        }
    };

    wgsl_lines.push("  {".into());
    match kind {
        WeatherKind::Grime => {
            let (col_w, _) = emit_opt_color("color", "#241e18", bank)?;
            let rough_w = emit_opt_f32("rough", 0.92, bank)?;
            let bias_w = emit_opt_f32("cavity_bias", 1.0, bank)?;
            wgsl_lines.push(format!(
                "    let lm = clamp(({amt_w}) * clamp(in_cavity * ({bias_w}), 0.0, 1.0) * (0.65 + 0.35 * fbm3(in_world.x * 7.0, in_world.y * 7.0, in_world.z * 7.0)), 0.0, 1.0);"
            ));
            wgsl_lines.push(format!("    out.color = mix(out.color, {col_w}, lm);"));
            wgsl_lines.push(format!("    out.rough = mix(out.rough, clamp({rough_w}, 0.04, 1.0), lm);"));
            wgsl_lines.push("    out.metal = mix(out.metal, 0.0, lm);".into());
            wgsl_lines.push("    out.coat = mix(out.coat, 0.0, lm);".into());
            wgsl_lines.push("    out.emit = mix(out.emit, 0.0, lm);".into());
            wgsl_lines.push("    out.emit_color = mix(out.emit_color, vec3f(0.0), lm);".into());
            wgsl_lines.push("    out.trans = mix(out.trans, 0.0, lm);".into());
        }
        WeatherKind::Wear => {
            let (col_w, explicit_col) = emit_opt_color("color", "#b8bec4", bank)?;
            let rough_w = emit_opt_f32("rough", 0.28, bank)?;
            let metal_w = emit_opt_f32("metal", 0.85, bank)?;
            let bias_w = emit_opt_f32("edge_bias", 1.0, bank)?;
            let mix_factor = bank.alloc_f32(if explicit_col { 1.0 } else { 0.75 });
            wgsl_lines.push(format!(
                "    let lm = clamp(({amt_w}) * clamp(in_edge * ({bias_w}), 0.0, 1.0) * (0.60 + 0.40 * fbm3(in_world.x * 11.0, in_world.y * 11.0, in_world.z * 11.0)), 0.0, 1.0);"
            ));
            wgsl_lines.push(format!(
                "    let wear_col = mix(out.color, {col_w}, {mix_factor});"
            ));
            wgsl_lines.push("    out.color = mix(out.color, wear_col, lm);".into());
            wgsl_lines.push(format!("    out.rough = mix(out.rough, clamp({rough_w}, 0.04, 1.0), lm);"));
            wgsl_lines.push(format!("    out.metal = mix(out.metal, clamp({metal_w}, 0.0, 1.0), lm);"));
            wgsl_lines.push("    out.coat = mix(out.coat, 0.0, lm);".into());
            wgsl_lines.push("    out.emit = mix(out.emit, 0.0, lm);".into());
            wgsl_lines.push("    out.emit_color = mix(out.emit_color, vec3f(0.0), lm);".into());
            wgsl_lines.push("    out.trans = mix(out.trans, 0.0, lm);".into());
        }
        WeatherKind::Dust => {
            let (col_w, _) = emit_opt_color("color", "#aba59a", bank)?;
            let rough_w = emit_opt_f32("rough", 0.95, bank)?;
            let bias_w = emit_opt_f32("up_bias", 1.0, bank)?;
            wgsl_lines.push(format!(
                "    let dust_up = smoothstep(0.35, 0.85, clamp(in_normal.y * ({bias_w}), -1.0, 1.0));"
            ));
            wgsl_lines.push(format!(
                "    let lm = clamp(({amt_w}) * dust_up * (0.50 + 0.50 * (0.50 * in_cavity + 0.50 * fbm3(in_world.x * 5.0, in_world.y * 5.0, in_world.z * 5.0))), 0.0, 1.0);"
            ));
            wgsl_lines.push(format!("    out.color = mix(out.color, {col_w}, lm);"));
            wgsl_lines.push(format!("    out.rough = mix(out.rough, clamp({rough_w}, 0.04, 1.0), lm);"));
            wgsl_lines.push("    out.metal = mix(out.metal, 0.0, lm);".into());
            wgsl_lines.push("    out.coat = mix(out.coat, 0.0, lm);".into());
            wgsl_lines.push("    out.emit = mix(out.emit, 0.0, lm);".into());
            wgsl_lines.push("    out.emit_color = mix(out.emit_color, vec3f(0.0), lm);".into());
            wgsl_lines.push("    out.trans = mix(out.trans, 0.0, lm);".into());
        }
    }
    wgsl_lines.push("  }".into());
    Ok(())
}

/// Evaluate a material's coupled weathering layers on CPU at a given `(edge, cavity, ny, fbm_sample)`
/// (matching the exact WGSL math in `emit_weather_layer`) for deterministic verification and export.
pub fn eval_weather_layers_cpu(
    defs: &BTreeMap<String, Statement>,
    name: &str,
    base_env: &EvalContext,
    base_mat: &MaterialIr,
    edge: f32,
    cavity: f32,
    ny: f32,
    fbm_val: f32,
) -> Result<MaterialLayerEval> {
    let chain = resolve_mat_chain(name, defs)?;
    let mut out = MaterialLayerEval {
        color: base_mat.base_color,
        rough: base_mat.rough,
        metal: base_mat.metal,
        coat: base_mat.coat,
        emit: base_mat.emit,
        trans: base_mat.trans,
    };

    let mix_f = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let mix_c = |a: [f32; 3], b: [f32; 3], t: f32| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let smoothstep = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let mut layers: Vec<LayerSpec> = Vec::new();
    for (_, stmt) in &chain {
        if let Some(block) = &stmt.block {
            for s in &block.statements {
                if matches!(s.op.as_str(), "grime" | "wear" | "dust") {
                    let ws = parse_weather_stmt(s)?;
                    let wname = match ws.kind {
                        WeatherKind::Grime => "__weather_grime",
                        WeatherKind::Wear => "__weather_wear",
                        WeatherKind::Dust => "__weather_dust",
                    };
                    let spec = LayerSpec::Weather {
                        name: wname.to_string(),
                        kind: ws.kind,
                        amount_expr: ws.amount_expr,
                        opts: ws.opts,
                        line: s.span.line,
                    };
                    if let Some(existing) = layers.iter_mut().find(|l| match l {
                        LayerSpec::Weather { name, .. } => name == wname,
                        _ => false,
                    }) {
                        *existing = spec;
                    } else {
                        layers.push(spec);
                    }
                }
            }
        }
    }

    for l in layers {
        if let LayerSpec::Weather {
            kind,
            amount_expr,
            opts,
            ..
        } = l
        {
            let amt = eval_expr(&parse_expr(&amount_expr)?, base_env)
                .ok()
                .and_then(|v| v.as_num().ok())
                .unwrap_or(0.0) as f32;
            let opt_f = |k: &str, d: f32| -> f32 {
                opts.iter()
                    .find(|(ok, _)| ok == k)
                    .and_then(|(_, ov)| parse_expr(ov).ok())
                    .and_then(|ast| eval_expr(&ast, base_env).ok())
                    .and_then(|v| v.as_num().ok())
                    .map(|n| n as f32)
                    .unwrap_or(d)
            };
            let opt_c = |k: &str, d_hex: &str| -> ([f32; 3], bool) {
                if let Some((_, ov)) = opts.iter().find(|(ok, _)| ok == k) {
                    if let Ok(rgb) = hex_to_linear_rgb(ov) {
                        return (rgb, true);
                    }
                }
                (hex_to_linear_rgb(d_hex).unwrap_or([0.2, 0.2, 0.2]), false)
            };
            match kind {
                WeatherKind::Grime => {
                    let (col, _) = opt_c("color", "#241e18");
                    let rough = opt_f("rough", 0.92).clamp(0.04, 1.0);
                    let bias = opt_f("cavity_bias", 1.0);
                    let lm = (amt * (cavity * bias).clamp(0.0, 1.0) * (0.65 + 0.35 * fbm_val))
                        .clamp(0.0, 1.0);
                    out.color = mix_c(out.color, col, lm);
                    out.rough = mix_f(out.rough, rough, lm);
                    out.metal = mix_f(out.metal, 0.0, lm);
                    out.coat = mix_f(out.coat, 0.0, lm);
                    out.emit = mix_f(out.emit, 0.0, lm);
                    out.trans = mix_f(out.trans, 0.0, lm);
                }
                WeatherKind::Wear => {
                    let (col, explicit) = opt_c("color", "#b8bec4");
                    let rough = opt_f("rough", 0.28).clamp(0.04, 1.0);
                    let metal = opt_f("metal", 0.85).clamp(0.0, 1.0);
                    let bias = opt_f("edge_bias", 1.0);
                    let lm = (amt * (edge * bias).clamp(0.0, 1.0) * (0.60 + 0.40 * fbm_val))
                        .clamp(0.0, 1.0);
                    let wc = mix_c(out.color, col, if explicit { 1.0 } else { 0.75 });
                    out.color = mix_c(out.color, wc, lm);
                    out.rough = mix_f(out.rough, rough, lm);
                    out.metal = mix_f(out.metal, metal, lm);
                    out.coat = mix_f(out.coat, 0.0, lm);
                    out.emit = mix_f(out.emit, 0.0, lm);
                    out.trans = mix_f(out.trans, 0.0, lm);
                }
                WeatherKind::Dust => {
                    let (col, _) = opt_c("color", "#aba59a");
                    let rough = opt_f("rough", 0.95).clamp(0.04, 1.0);
                    let bias = opt_f("up_bias", 1.0);
                    let up = smoothstep(0.35, 0.85, (ny * bias).clamp(-1.0, 1.0));
                    let lm = (amt * up * (0.50 + 0.50 * (0.50 * cavity + 0.50 * fbm_val)))
                        .clamp(0.0, 1.0);
                    out.color = mix_c(out.color, col, lm);
                    out.rough = mix_f(out.rough, rough, lm);
                    out.metal = mix_f(out.metal, 0.0, lm);
                    out.coat = mix_f(out.coat, 0.0, lm);
                    out.emit = mix_f(out.emit, 0.0, lm);
                    out.trans = mix_f(out.trans, 0.0, lm);
                }
            }
        }
    }
    Ok(out)
}
