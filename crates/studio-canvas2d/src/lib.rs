//! Deterministic 2D procedural/vector texture and decal rasterizer.
//!
//! Renders `tex name [size | WxH | W H] { ... }` blocks into RGBA8 images for GPU texture arrays and glTF export.
//! Supports: `clear`, `grad`, `rgrad`, `clip_circle`, `clip_rect`, `rect`, `circle`, `ellipse`,
//! `line`, `arc`, `poly`, `ring`, `text` (with `rot=`, `max_w=`), `arc_text`, `checker`, `stripes`,
//! `for` (count, comma list with optional spaces, or `start..end[..step]`), `if` / `else if` / `else`, `let`.

use studio_lang::{eval_expr, parse_expr, EvalContext, Statement, Value};
use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Mask, Paint, PathBuilder,
    Pixmap, Point, RadialGradient, Rect, SpreadMode, Stroke, Transform,
};

#[derive(Debug, thiserror::Error)]
pub enum Canvas2dError {
    #[error("2D texture error: {0}")]
    Invalid(String),
    #[error(transparent)]
    Lang(#[from] studio_lang::LangError),
}

#[derive(Debug, Clone)]
pub struct Texture2d {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub size: u32, // max(width, height) for backwards compatibility
    pub rgba: Vec<u8>, // width * height * 4, unpremultiplied straight RGBA8
    pub is_linear: bool, // true for normal/roughness/height maps (skip sRGB->linear decode)
}

/// Load an external PNG/JPEG image from disk into a `Texture2d`, with optional normalized UV crop `[u0, v0, u1, v1]`
/// (where `(0,0)` is top-left and `(1,1)` is bottom-right), `is_linear` flag, and optional max dimension resize.
pub fn load_image_texture(
    name: String,
    path: &std::path::Path,
    crop: Option<[f32; 4]>,
    is_linear: bool,
    max_size: Option<u32>,
) -> Result<Texture2d, Canvas2dError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (name, crop, is_linear, max_size);
        return Err(Canvas2dError::Invalid(format!(
            "filesystem image loading is unavailable on wasm32 for '{}' (preload asset bytes instead)",
            path.display()
        )));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let dyn_img = image::open(path).map_err(|e| {
            Canvas2dError::Invalid(format!("failed to load image '{}': {e}", path.display()))
        })?;
        Ok(process_loaded_image(name, dyn_img, crop, is_linear, max_size))
    }
}

/// Decode an in-memory PNG/JPEG image buffer into a `Texture2d` with the exact same crop/resize
/// semantics as `load_image_texture`. Works identically on native and `wasm32`.
pub fn load_image_texture_from_bytes(
    name: String,
    bytes: &[u8],
    crop: Option<[f32; 4]>,
    is_linear: bool,
    max_size: Option<u32>,
) -> Result<Texture2d, Canvas2dError> {
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| Canvas2dError::Invalid(format!("failed to decode image '{name}': {e}")))?;
    Ok(process_loaded_image(name, dyn_img, crop, is_linear, max_size))
}

fn process_loaded_image(
    name: String,
    dyn_img: image::DynamicImage,
    crop: Option<[f32; 4]>,
    is_linear: bool,
    max_size: Option<u32>,
) -> Texture2d {
    let mut rgba_img = dyn_img.to_rgba8();
    if let Some([u0, v0, u1, v1]) = crop {
        let (iw, ih) = rgba_img.dimensions();
        let x0 = (u0.clamp(0.0, 1.0) * iw as f32).round() as u32;
        let y0 = (v0.clamp(0.0, 1.0) * ih as f32).round() as u32;
        let x1 = (u1.clamp(0.0, 1.0) * iw as f32).round() as u32;
        let y1 = (v1.clamp(0.0, 1.0) * ih as f32).round() as u32;
        let cw = x1.saturating_sub(x0).max(1).min(iw.saturating_sub(x0).max(1));
        let ch = y1.saturating_sub(y0).max(1).min(ih.saturating_sub(y0).max(1));
        let x0 = x0.min(iw.saturating_sub(1));
        let y0 = y0.min(ih.saturating_sub(1));
        rgba_img = image::imageops::crop_imm(&rgba_img, x0, y0, cw, ch).to_image();
    }
    let cap = max_size.unwrap_or(1024).clamp(16, 1024);
    let (mut width, mut height) = rgba_img.dimensions();
    if width > cap || height > cap {
        let scale = (cap as f32 / width.max(height) as f32).min(1.0);
        let nw = ((width as f32 * scale).round() as u32).clamp(16, cap);
        let nh = ((height as f32 * scale).round() as u32).clamp(16, cap);
        let filter = if is_linear {
            image::imageops::FilterType::Triangle
        } else {
            image::imageops::FilterType::CatmullRom
        };
        rgba_img = image::imageops::resize(&rgba_img, nw, nh, filter);
        width = nw;
        height = nh;
    }
    let size = width.max(height);
    Texture2d {
        name,
        width,
        height,
        size,
        rgba: rgba_img.into_raw(),
        is_linear,
    }
}

fn parse_color_rgba(s: &str) -> Result<Color, Canvas2dError> {
    let hex = s
        .strip_prefix('#')
        .ok_or_else(|| Canvas2dError::Invalid(format!("expected #rgb/#rrggbb/#rrggbbaa, got '{s}'")))?;
    let (r, g, b, a) = match hex.len() {
        3 => {
            let p = |i| u8::from_str_radix(&hex[i..i + 1], 16).map(|v| v * 17);
            (p(0), p(1), p(2), Ok(255))
        }
        6 => {
            let p = |i| u8::from_str_radix(&hex[i..i + 2], 16);
            (p(0), p(2), p(4), Ok(255))
        }
        8 => {
            let p = |i| u8::from_str_radix(&hex[i..i + 2], 16);
            (p(0), p(2), p(4), p(6))
        }
        _ => return Err(Canvas2dError::Invalid(format!("invalid hex color '{s}'"))),
    };
    let (r, g, b, a) = (
        r.map_err(|_| Canvas2dError::Invalid(format!("bad hex '{s}'")))?,
        g.map_err(|_| Canvas2dError::Invalid(format!("bad hex '{s}'")))?,
        b.map_err(|_| Canvas2dError::Invalid(format!("bad hex '{s}'")))?,
        a.map_err(|_| Canvas2dError::Invalid(format!("bad hex '{s}'")))?,
    );
    Ok(Color::from_rgba8(r, g, b, a))
}

fn eval_num(s: &str, ctx: &EvalContext) -> Result<f32, Canvas2dError> {
    Ok(eval_expr(&parse_expr(s)?, ctx)?.as_num()? as f32)
}

fn eval_color(s: &str, ctx: &EvalContext) -> Result<Color, Canvas2dError> {
    let val = eval_expr(&parse_expr(s)?, ctx)?;
    parse_color_rgba(val.as_str()?)
}

fn parse_tex_dims(
    args: &[&str],
    opts: &[(&str, &str)],
    ctx: &EvalContext,
) -> Result<(u32, u32), Canvas2dError> {
    let mut w: Option<u32> = None;
    let mut h: Option<u32> = None;
    if args.len() >= 3 {
        w = Some(eval_num(args[1], ctx)?.round() as u32);
        h = Some(eval_num(args[2], ctx)?.round() as u32);
    } else if args.len() == 2 {
        let spec = args[1];
        if let Some((ws, hs)) = spec.split_once('x').or_else(|| spec.split_once('X')) {
            if !ws.is_empty() && !hs.is_empty() {
                w = Some(eval_num(ws, ctx)?.round() as u32);
                h = Some(eval_num(hs, ctx)?.round() as u32);
            }
        }
        if w.is_none() {
            let s = eval_num(spec, ctx)?.round() as u32;
            w = Some(s);
            h = Some(s);
        }
    }
    if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "size") {
        let s = eval_num(v, ctx)?.round() as u32;
        w = Some(s);
        h = Some(s);
    }
    if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "width" || *k == "w") {
        w = Some(eval_num(v, ctx)?.round() as u32);
    }
    if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "height" || *k == "h") {
        h = Some(eval_num(v, ctx)?.round() as u32);
    }
    let width = w.unwrap_or(256);
    let height = h.unwrap_or(width);
    if !(16..=1024).contains(&width) || !(16..=1024).contains(&height) {
        return Err(Canvas2dError::Invalid(format!(
            "tex dimensions must be between 16 and 1024; got {width}x{height}"
        )));
    }
    Ok((width, height))
}

/// Render a `tex name [size | WxH | W H] { ... }` statement into a deterministic RGBA8 `Texture2d`.
pub fn render_texture(stmt: &Statement) -> Result<Texture2d, Canvas2dError> {
    render_texture_with_ctx(stmt, &EvalContext::default())
}

/// Render a `tex` statement with inherited global constants and functions.
pub fn render_texture_with_ctx(
    stmt: &Statement,
    base_ctx: &EvalContext,
) -> Result<Texture2d, Canvas2dError> {
    let (args, opts) = stmt.split_fields();
    let name = args
        .first()
        .ok_or_else(|| Canvas2dError::Invalid("tex requires a name".into()))?
        .to_string();
    let (width, height) = parse_tex_dims(&args, &opts, base_ctx)?;
    let size = width.max(height);
    let mut pixmap = Pixmap::new(width, height)
        .ok_or_else(|| Canvas2dError::Invalid("failed to allocate pixmap".into()))?;
    let mut ctx = base_ctx.clone();
    ctx.set("width", Value::Num(width as f64));
    ctx.set("height", Value::Num(height as f64));
    ctx.set("aspect", Value::Num(width as f64 / height as f64));
    ctx.set("size", Value::Num(size as f64));
    exec_block(
        &mut pixmap,
        stmt.block_stmts()?,
        &mut ctx,
        width as f32,
        height as f32,
        None,
        &name,
    )?;

    // Convert premultiplied RGBA -> straight RGBA8 for standard GPU/PNG sampling.
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for px in pixmap.pixels() {
        let a = px.alpha();
        if a == 0 {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let af = a as f32 / 255.0;
            let unpre = |c: u8| ((c as f32 / af).round().clamp(0.0, 255.0)) as u8;
            rgba.extend_from_slice(&[unpre(px.red()), unpre(px.green()), unpre(px.blue()), a]);
        }
    }
    Ok(Texture2d {
        name,
        width,
        height,
        size,
        rgba,
        is_linear: false,
    })
}

fn coalesce_for_spec<'a>(args: &[&'a str]) -> Result<(&'a str, String), Canvas2dError> {
    if args.len() < 2 {
        return Err(Canvas2dError::Invalid("tex for requires `for var spec { ... }`".into()));
    }
    let var = args[0];
    let spec = args[1..].join(" ");
    Ok((var, spec))
}

fn eval_for_values(spec: &str, ctx: &EvalContext) -> Result<Vec<Value>, Canvas2dError> {
    let spec = spec.trim();
    // Support `start..end` or `start..end..step`
    if let Some(parts) = split_range_outside_parens(spec) {
        if parts.len() == 2 || parts.len() == 3 {
            let start = eval_expr(&parse_expr(parts[0].trim())?, ctx)?.as_num()?;
            let end = eval_expr(&parse_expr(parts[1].trim())?, ctx)?.as_num()?;
            let step = if parts.len() == 3 {
                eval_expr(&parse_expr(parts[2].trim())?, ctx)?.as_num()?
            } else if end >= start {
                1.0
            } else {
                -1.0
            };
            if step.abs() < 1e-9 {
                return Err(Canvas2dError::Invalid("tex for range step cannot be zero".into()));
            }
            let mut vals = Vec::new();
            let mut cur = start;
            let eps = step.abs() * 1e-6;
            while (step > 0.0 && cur <= end + eps) || (step < 0.0 && cur >= end - eps) {
                vals.push(Value::Num(cur));
                if vals.len() > 2048 {
                    return Err(Canvas2dError::Invalid("tex for range exceeded 2048 steps".into()));
                }
                cur += step;
            }
            return Ok(vals);
        }
    }
    if spec.contains(',') {
        let items = split_top_level(spec, b',');
        return items
            .into_iter()
            .map(|it| it.trim().to_string())
            .filter(|it| !it.is_empty())
            .map(|it| Ok(eval_expr(&parse_expr(&it)?, ctx)?))
            .collect();
    }
    let n = eval_num(spec, ctx)?.round() as i32;
    if !(0..=2048).contains(&n) {
        return Err(Canvas2dError::Invalid("tex for loop count out of range".into()));
    }
    Ok((0..n).map(|i| Value::Num(i as f64)).collect())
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

fn unquote_string(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
    } else {
        trimmed.to_string()
    }
}

fn combine_masks(existing: Option<&Mask>, new_mask: Mask) -> Mask {
    if let Some(prev) = existing {
        let mut out = new_mask;
        for (dst, &src) in out.data_mut().iter_mut().zip(prev.data().iter()) {
            *dst = ((*dst as u16 * src as u16 + 127) / 255) as u8;
        }
        out
    } else {
        new_mask
    }
}

fn exec_block(
    pixmap: &mut Pixmap,
    stmts: &[Statement],
    ctx: &mut EvalContext,
    w_px: f32,
    h_px: f32,
    mask: Option<&Mask>,
    tex_name: &str,
) -> Result<(), Canvas2dError> {
    let min_px = w_px.min(h_px);
    let mut prev_if: Option<bool> = None;
    for stmt in stmts {
        let (args, opts) = stmt.split_fields();
        let opt_num = |key: &str, default: f32, c: &EvalContext| -> Result<f32, Canvas2dError> {
            if let Some((_, v)) = opts.iter().find(|(k, _)| *k == key) {
                eval_num(v, c)
            } else {
                Ok(default)
            }
        };
        let alpha = opt_num("alpha", 1.0, ctx)?.clamp(0.0, 1.0);
        if stmt.op == "if" {
            if stmt.words.is_empty() {
                return Err(Canvas2dError::Invalid(format!(
                    "tex '{tex_name}' line {}: if needs condition",
                    stmt.span.line
                )));
            }
            let cond_str = stmt.words.join(" ");
            let cond = eval_num(&cond_str, ctx)?;
            if cond != 0.0 {
                let mut child = ctx.clone();
                exec_block(pixmap, stmt.block_stmts()?, &mut child, w_px, h_px, mask, tex_name)?;
                prev_if = Some(true);
            } else {
                prev_if = Some(false);
            }
            continue;
        }
        if stmt.op == "else" && prev_if.is_some() {
            if stmt.words.is_empty() {
                if prev_if == Some(false) {
                    let mut child = ctx.clone();
                    exec_block(pixmap, stmt.block_stmts()?, &mut child, w_px, h_px, mask, tex_name)?;
                }
                prev_if = None;
            } else if stmt.words.first().map(|s| s.as_str()) == Some("if") && stmt.words.len() >= 2 {
                if prev_if == Some(false) {
                    let cond_str = stmt.words[1..].join(" ");
                    let cond = eval_num(&cond_str, ctx)?;
                    if cond != 0.0 {
                        let mut child = ctx.clone();
                        exec_block(pixmap, stmt.block_stmts()?, &mut child, w_px, h_px, mask, tex_name)?;
                        prev_if = Some(true);
                    }
                }
            } else {
                return Err(Canvas2dError::Invalid(format!(
                    "tex '{tex_name}' line {}: invalid else/else if syntax",
                    stmt.span.line
                )));
            }
            continue;
        }
        prev_if = None;

        match stmt.op.as_str() {
            "let" => {
                let (var, rhs) = if stmt.words.len() >= 3 && stmt.words[1] == "=" {
                    (stmt.words[0].as_str(), stmt.words[2..].join(" "))
                } else if stmt.words.len() >= 2 {
                    (stmt.words[0].as_str(), stmt.words[1..].join(" "))
                } else {
                    return Err(Canvas2dError::Invalid(format!(
                        "tex '{tex_name}' line {}: let requires var and expression",
                        stmt.span.line
                    )));
                };
                let v = eval_expr(&parse_expr(&rhs)?, ctx)?;
                ctx.set(var, v);
            }
            "for" if args.len() >= 2 => {
                let (var, spec) = coalesce_for_spec(&args)?;
                let vals = eval_for_values(&spec, ctx)?;
                let body = stmt.block_stmts()?;
                for val in vals {
                    let mut child = ctx.clone();
                    child.set(var, val);
                    exec_block(pixmap, body, &mut child, w_px, h_px, mask, tex_name)?;
                }
            }
            "clip_circle" if args.len() == 3 => {
                // clip_circle cx cy r { ... }
                let cx = eval_num(args[0], ctx)? * w_px;
                let cy = eval_num(args[1], ctx)? * h_px;
                let r = (eval_num(args[2], ctx)? * min_px).max(0.5);
                let mut m = Mask::new(pixmap.width(), pixmap.height())
                    .ok_or_else(|| Canvas2dError::Invalid("failed to allocate clip mask".into()))?;
                if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
                    m.fill_path(&path, FillRule::Winding, true, Transform::identity());
                }
                let combined = combine_masks(mask, m);
                let mut child = ctx.clone();
                exec_block(
                    pixmap,
                    stmt.block_stmts()?,
                    &mut child,
                    w_px,
                    h_px,
                    Some(&combined),
                    tex_name,
                )?;
            }
            "clip_rect" if args.len() == 4 => {
                // clip_rect x y w h { ... }
                let x = eval_num(args[0], ctx)? * w_px;
                let y = eval_num(args[1], ctx)? * h_px;
                let w = (eval_num(args[2], ctx)? * w_px).max(0.5);
                let h = (eval_num(args[3], ctx)? * h_px).max(0.5);
                let mut m = Mask::new(pixmap.width(), pixmap.height())
                    .ok_or_else(|| Canvas2dError::Invalid("failed to allocate clip mask".into()))?;
                if let Some(rect) = Rect::from_xywh(x, y, w, h) {
                    let path = PathBuilder::from_rect(rect);
                    m.fill_path(&path, FillRule::Winding, true, Transform::identity());
                }
                let combined = combine_masks(mask, m);
                let mut child = ctx.clone();
                exec_block(
                    pixmap,
                    stmt.block_stmts()?,
                    &mut child,
                    w_px,
                    h_px,
                    Some(&combined),
                    tex_name,
                )?;
            }
            "clear" if args.len() == 1 => {
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                if let Some(m) = mask {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    if let Some(rect) = Rect::from_xywh(0.0, 0.0, w_px, h_px) {
                        pixmap.fill_rect(rect, &paint, Transform::identity(), Some(m));
                    }
                } else {
                    pixmap.fill(c);
                }
            }
            "grad" if args.len() == 2 || args.len() == 6 => {
                // grad #c0 #c1 [x y w h] [dir=v|h|d]
                let mut c0 = eval_color(args[0], ctx)?;
                let mut c1 = eval_color(args[1], ctx)?;
                c0.set_alpha(c0.alpha() * alpha);
                c1.set_alpha(c1.alpha() * alpha);
                let (rx, ry, rw, rh) = if args.len() == 6 {
                    (
                        eval_num(args[2], ctx)? * w_px,
                        eval_num(args[3], ctx)? * h_px,
                        (eval_num(args[4], ctx)? * w_px).max(1.0),
                        (eval_num(args[5], ctx)? * h_px).max(1.0),
                    )
                } else {
                    (0.0, 0.0, w_px, h_px)
                };
                let dir = opts
                    .iter()
                    .find(|(k, _)| *k == "dir")
                    .map(|(_, v)| *v)
                    .unwrap_or("v");
                let (p0, p1) = match dir {
                    "h" => (Point::from_xy(rx, ry), Point::from_xy(rx + rw, ry)),
                    "d" => (Point::from_xy(rx, ry), Point::from_xy(rx + rw, ry + rh)),
                    _ => (Point::from_xy(rx, ry), Point::from_xy(rx, ry + rh)),
                };
                let stops = vec![GradientStop::new(0.0, c0), GradientStop::new(1.0, c1)];
                if let Some(shader) =
                    LinearGradient::new(p0, p1, stops, SpreadMode::Pad, Transform::identity())
                {
                    let mut paint = Paint::default();
                    paint.shader = shader;
                    paint.anti_alias = true;
                    if let Some(rect) = Rect::from_xywh(rx, ry, rw, rh) {
                        pixmap.fill_rect(rect, &paint, Transform::identity(), mask);
                    }
                }
            }
            "rgrad" if args.len() == 2 || args.len() == 5 => {
                // rgrad #center #edge [cx cy r]
                let mut c0 = eval_color(args[0], ctx)?;
                let mut c1 = eval_color(args[1], ctx)?;
                c0.set_alpha(c0.alpha() * alpha);
                c1.set_alpha(c1.alpha() * alpha);
                let (cx, cy, r) = if args.len() == 5 {
                    (
                        eval_num(args[2], ctx)? * w_px,
                        eval_num(args[3], ctx)? * h_px,
                        (eval_num(args[4], ctx)? * min_px).max(1.0),
                    )
                } else {
                    (w_px * 0.5, h_px * 0.5, min_px * 0.5)
                };
                let center = Point::from_xy(cx, cy);
                let stops = vec![GradientStop::new(0.0, c0), GradientStop::new(1.0, c1)];
                if let Some(shader) = RadialGradient::new(
                    center,
                    center,
                    r,
                    stops,
                    SpreadMode::Pad,
                    Transform::identity(),
                ) {
                    let mut paint = Paint::default();
                    paint.shader = shader;
                    paint.anti_alias = true;
                    if let Some(rect) = Rect::from_xywh(0.0, 0.0, w_px, h_px) {
                        pixmap.fill_rect(rect, &paint, Transform::identity(), mask);
                    }
                }
            }
            "checker" if args.len() == 3 => {
                // checker #a #b cells
                let ca = eval_color(args[0], ctx)?;
                let cb = eval_color(args[1], ctx)?;
                let n = eval_num(args[2], ctx)?.round().max(1.0) as i32;
                let step_x = w_px / n as f32;
                let step_y = h_px / n as f32;
                if let Some(m) = mask {
                    let mut pa = Paint::default();
                    pa.set_color(ca);
                    if let Some(rect) = Rect::from_xywh(0.0, 0.0, w_px, h_px) {
                        pixmap.fill_rect(rect, &pa, Transform::identity(), Some(m));
                    }
                } else {
                    pixmap.fill(ca);
                }
                let mut paint = Paint::default();
                paint.set_color(cb);
                paint.anti_alias = true;
                for y in 0..n {
                    for x in 0..n {
                        if (x + y) % 2 == 1 {
                            if let Some(r) = Rect::from_xywh(
                                x as f32 * step_x,
                                y as f32 * step_y,
                                step_x,
                                step_y,
                            ) {
                                pixmap.fill_rect(r, &paint, Transform::identity(), mask);
                            }
                        }
                    }
                }
            }
            "stripes" if args.len() == 7 => {
                // stripes #color x y w h count gap (normalized 0..1)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x = eval_num(args[1], ctx)? * w_px;
                let y = eval_num(args[2], ctx)? * h_px;
                let w = eval_num(args[3], ctx)? * w_px;
                let h = eval_num(args[4], ctx)? * h_px;
                let count = eval_num(args[5], ctx)?.round().clamp(1.0, 256.0) as i32;
                let gap = eval_num(args[6], ctx)? * h_px;
                let mut paint = Paint::default();
                paint.set_color(c);
                paint.anti_alias = true;
                for i in 0..count {
                    let yi = y + i as f32 * (h + gap);
                    if let Some(r) = Rect::from_xywh(x, yi, w.max(0.5), h.max(0.5)) {
                        pixmap.fill_rect(r, &paint, Transform::identity(), mask);
                    }
                }
            }
            "rect" if args.len() == 5 => {
                // rect #color x y w h  (coordinates in 0..1 normalized UV space)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x = eval_num(args[1], ctx)? * w_px;
                let y = eval_num(args[2], ctx)? * h_px;
                let w = eval_num(args[3], ctx)? * w_px;
                let h = eval_num(args[4], ctx)? * h_px;
                let mut paint = Paint::default();
                paint.set_color(c);
                paint.anti_alias = true;
                if let Some(r) = Rect::from_xywh(x, y, w.max(0.5), h.max(0.5)) {
                    pixmap.fill_rect(r, &paint, Transform::identity(), mask);
                }
            }
            "circle" if args.len() == 4 => {
                // circle #color cx cy r  (r scaled by min(w,h) to stay circular)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * w_px;
                let cy = eval_num(args[2], ctx)? * h_px;
                let r = eval_num(args[3], ctx)? * min_px;
                if let Some(path) = PathBuilder::from_circle(cx, cy, r.max(0.5)) {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), mask);
                }
            }
            "ellipse" if args.len() == 5 => {
                // ellipse #color cx cy rx ry (normalized 0..1)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * w_px;
                let cy = eval_num(args[2], ctx)? * h_px;
                let rx = (eval_num(args[3], ctx)? * w_px).max(0.5);
                let ry = (eval_num(args[4], ctx)? * h_px).max(0.5);
                if let Some(rect) = Rect::from_xywh(cx - rx, cy - ry, 2.0 * rx, 2.0 * ry) {
                    if let Some(path) = PathBuilder::from_oval(rect) {
                        let mut paint = Paint::default();
                        paint.set_color(c);
                        paint.anti_alias = true;
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            mask,
                        );
                    }
                }
            }
            "ring" if args.len() == 5 => {
                // ring #color cx cy r width
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * w_px;
                let cy = eval_num(args[2], ctx)? * h_px;
                let r = eval_num(args[3], ctx)? * min_px;
                let width = eval_num(args[4], ctx)? * min_px;
                if let Some(path) = PathBuilder::from_circle(cx, cy, r.max(0.5)) {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    let stroke = Stroke {
                        width: width.max(1.0),
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
                }
            }
            "arc" if args.len() == 7 => {
                // arc #color cx cy r start_deg end_deg width
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * w_px;
                let cy = eval_num(args[2], ctx)? * h_px;
                let r = (eval_num(args[3], ctx)? * min_px).max(0.5);
                let a0 = eval_num(args[4], ctx)?;
                let a1 = eval_num(args[5], ctx)?;
                let width = eval_num(args[6], ctx)? * min_px;
                let segs = ((a1 - a0).abs() / 5.0).ceil().clamp(4.0, 180.0) as usize;
                let mut pb = PathBuilder::new();
                for k in 0..=segs {
                    let ang = (a0 + (a1 - a0) * (k as f32 / segs as f32)).to_radians();
                    let px = cx + r * ang.cos();
                    let py = cy + r * ang.sin();
                    if k == 0 {
                        pb.move_to(px, py);
                    } else {
                        pb.line_to(px, py);
                    }
                }
                if let Some(path) = pb.finish() {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    let stroke = Stroke {
                        width: width.max(1.0),
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
                }
            }
            "line" if args.len() == 6 => {
                // line #color x1 y1 x2 y2 width
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x1 = eval_num(args[1], ctx)? * w_px;
                let y1 = eval_num(args[2], ctx)? * h_px;
                let x2 = eval_num(args[3], ctx)? * w_px;
                let y2 = eval_num(args[4], ctx)? * h_px;
                let width = eval_num(args[5], ctx)? * min_px;
                let mut pb = PathBuilder::new();
                pb.move_to(x1, y1);
                pb.line_to(x2, y2);
                if let Some(path) = pb.finish() {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    let stroke = Stroke {
                        width: width.max(1.0),
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
                }
            }
            "text" if args.len() == 5 => {
                // text #color x y height "STRING" [align=left|center|right] [weight=0.13] [track=0.22] [rot=0] [max_w=0]
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x = eval_num(args[1], ctx)? * w_px;
                let y = eval_num(args[2], ctx)? * h_px;
                let h = (eval_num(args[3], ctx)? * h_px).max(4.0);
                let raw_text = unquote_string(args[4]);
                let align = opts
                    .iter()
                    .find(|(k, _)| *k == "align")
                    .map(|(_, v)| *v)
                    .unwrap_or("left");
                let weight = opt_num("weight", 0.13, ctx)?.clamp(0.04, 0.35);
                let track = opt_num("track", 0.22, ctx)?.clamp(0.05, 0.8);
                let rot = opt_num("rot", 0.0, ctx)?;
                let max_w = opt_num("max_w", 0.0, ctx)?.max(0.0) * w_px;
                draw_vector_text(
                    pixmap, c, x, y, h, &raw_text, align, weight, track, rot, max_w, mask,
                );
            }
            "arc_text" if args.len() == 8 => {
                // arc_text #color cx cy r start_deg end_deg height "STRING" [weight=0.13] [flip=0|1]
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * w_px;
                let cy = eval_num(args[2], ctx)? * h_px;
                let r = (eval_num(args[3], ctx)? * min_px).max(4.0);
                let a0 = eval_num(args[4], ctx)?;
                let a1 = eval_num(args[5], ctx)?;
                let h = (eval_num(args[6], ctx)? * min_px).max(4.0);
                let raw_text = unquote_string(args[7]);
                let weight = opt_num("weight", 0.13, ctx)?.clamp(0.04, 0.35);
                let flip = opt_num("flip", 0.0, ctx)? > 0.5;
                draw_arc_text(pixmap, c, cx, cy, r, a0, a1, h, &raw_text, weight, flip, mask);
            }
            "poly" if args.len() >= 4 => {
                // poly #color x,y x,y x,y ...
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let mut pb = PathBuilder::new();
                for (idx, pt) in args[1..].iter().enumerate() {
                    let parts = split_top_level(pt, b',');
                    if parts.len() != 2 {
                        return Err(Canvas2dError::Invalid(format!(
                            "tex '{tex_name}' line {}: bad poly point '{pt}'",
                            stmt.span.line
                        )));
                    }
                    let px = eval_num(&parts[0], ctx)? * w_px;
                    let py = eval_num(&parts[1], ctx)? * h_px;
                    if idx == 0 {
                        pb.move_to(px, py);
                    } else {
                        pb.line_to(px, py);
                    }
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), mask);
                }
            }
            other => {
                let split_hint = if let Some(pos) = args
                    .iter()
                    .position(|&a| matches!(a, "+" | "-" | "*" | "/" | "**" | "%"))
                {
                    let tok = args[pos];
                    let prev = if pos > 0 { args[pos - 1] } else { "a" };
                    let next = args.get(pos + 1).copied().unwrap_or("b");
                    format!(
                        "\n  hint: positional arguments split on whitespace (saw standalone '{tok}' between '{prev}' and '{next}'); wrap arithmetic expressions in parentheses like ({prev} {tok} {next})"
                    )
                } else {
                    String::new()
                };
                return Err(Canvas2dError::Invalid(format!(
                    "tex '{tex_name}' line {}: unsupported tex operation '{other}' with {} args{split_hint}",
                    stmt.span.line,
                    args.len()
                )))
            }
        }
    }
    Ok(())
}

/// Built-in crisp geometric vector stroke font for decals, signage, gauges, and dials.
/// Coordinates are in glyph cell space: x in [0.0, 0.62], y in [0.0 (top), 1.0 (bottom)].
fn glyph_strokes(ch: char) -> &'static [&'static [(f32, f32)]] {
    match ch.to_ascii_uppercase() {
        'A' => &[&[(0.0, 1.0), (0.31, 0.0), (0.62, 1.0)], &[(0.12, 0.65), (0.50, 0.65)]],
        'B' => &[
            &[(0.05, 0.0), (0.05, 1.0)],
            &[(0.05, 0.0), (0.42, 0.0), (0.56, 0.12), (0.56, 0.36), (0.42, 0.48), (0.05, 0.48)],
            &[(0.42, 0.48), (0.60, 0.60), (0.60, 0.86), (0.44, 1.0), (0.05, 1.0)],
        ],
        'C' => &[&[(0.58, 0.18), (0.44, 0.0), (0.18, 0.0), (0.04, 0.20), (0.04, 0.80), (0.18, 1.0), (0.44, 1.0), (0.58, 0.82)]],
        'D' => &[&[(0.05, 0.0), (0.05, 1.0), (0.38, 1.0), (0.58, 0.80), (0.58, 0.20), (0.38, 0.0), (0.05, 0.0)]],
        'E' => &[&[(0.56, 0.0), (0.06, 0.0), (0.06, 1.0), (0.56, 1.0)], &[(0.06, 0.50), (0.46, 0.50)]],
        'F' => &[&[(0.56, 0.0), (0.06, 0.0), (0.06, 1.0)], &[(0.06, 0.50), (0.46, 0.50)]],
        'G' => &[&[(0.58, 0.18), (0.44, 0.0), (0.18, 0.0), (0.04, 0.20), (0.04, 0.80), (0.18, 1.0), (0.46, 1.0), (0.58, 0.82), (0.58, 0.54), (0.34, 0.54)]],
        'H' => &[&[(0.06, 0.0), (0.06, 1.0)], &[(0.56, 0.0), (0.56, 1.0)], &[(0.06, 0.50), (0.56, 0.50)]],
        'I' => &[&[(0.14, 0.0), (0.48, 0.0)], &[(0.31, 0.0), (0.31, 1.0)], &[(0.14, 1.0), (0.48, 1.0)]],
        'J' => &[&[(0.18, 0.0), (0.54, 0.0)], &[(0.44, 0.0), (0.44, 0.80), (0.30, 1.0), (0.12, 1.0), (0.04, 0.82)]],
        'K' => &[&[(0.06, 0.0), (0.06, 1.0)], &[(0.56, 0.0), (0.06, 0.54), (0.58, 1.0)]],
        'L' => &[&[(0.08, 0.0), (0.08, 1.0), (0.56, 1.0)]],
        'M' => &[&[(0.04, 1.0), (0.04, 0.0), (0.31, 0.54), (0.58, 0.0), (0.58, 1.0)]],
        'N' => &[&[(0.06, 1.0), (0.06, 0.0), (0.56, 1.0), (0.56, 0.0)]],
        'O' => &[&[(0.20, 0.0), (0.42, 0.0), (0.58, 0.20), (0.58, 0.80), (0.42, 1.0), (0.20, 1.0), (0.04, 0.80), (0.04, 0.20), (0.20, 0.0)]],
        'P' => &[&[(0.06, 1.0), (0.06, 0.0), (0.42, 0.0), (0.58, 0.14), (0.58, 0.40), (0.42, 0.54), (0.06, 0.54)]],
        'Q' => &[&[(0.20, 0.0), (0.42, 0.0), (0.58, 0.20), (0.58, 0.80), (0.42, 1.0), (0.20, 1.0), (0.04, 0.80), (0.04, 0.20), (0.20, 0.0)], &[(0.38, 0.74), (0.60, 1.02)]],
        'R' => &[&[(0.06, 1.0), (0.06, 0.0), (0.42, 0.0), (0.58, 0.14), (0.58, 0.40), (0.42, 0.54), (0.06, 0.54)], &[(0.36, 0.54), (0.58, 1.0)]],
        'S' => &[&[(0.56, 0.16), (0.42, 0.0), (0.18, 0.0), (0.04, 0.16), (0.04, 0.34), (0.20, 0.48), (0.44, 0.54), (0.58, 0.68), (0.58, 0.84), (0.42, 1.0), (0.18, 1.0), (0.04, 0.84)]],
        'T' => &[&[(0.02, 0.0), (0.60, 0.0)], &[(0.31, 0.0), (0.31, 1.0)]],
        'U' => &[&[(0.06, 0.0), (0.06, 0.80), (0.20, 1.0), (0.42, 1.0), (0.56, 0.80), (0.56, 0.0)]],
        'V' => &[&[(0.04, 0.0), (0.31, 1.0), (0.58, 0.0)]],
        'W' => &[&[(0.02, 0.0), (0.15, 1.0), (0.31, 0.44), (0.47, 1.0), (0.60, 0.0)]],
        'X' => &[&[(0.06, 0.0), (0.56, 1.0)], &[(0.56, 0.0), (0.06, 1.0)]],
        'Y' => &[&[(0.04, 0.0), (0.31, 0.48), (0.58, 0.0)], &[(0.31, 0.48), (0.31, 1.0)]],
        'Z' => &[&[(0.06, 0.0), (0.56, 0.0), (0.06, 1.0), (0.56, 1.0)]],
        '0' => &[&[(0.20, 0.0), (0.42, 0.0), (0.56, 0.20), (0.56, 0.80), (0.42, 1.0), (0.20, 1.0), (0.06, 0.80), (0.06, 0.20), (0.20, 0.0)], &[(0.12, 0.82), (0.50, 0.18)]],
        '1' => &[&[(0.16, 0.18), (0.34, 0.0), (0.34, 1.0)], &[(0.14, 1.0), (0.52, 1.0)]],
        '2' => &[&[(0.06, 0.20), (0.20, 0.0), (0.44, 0.0), (0.56, 0.16), (0.56, 0.36), (0.06, 1.0), (0.58, 1.0)]],
        '3' => &[&[(0.06, 0.14), (0.20, 0.0), (0.44, 0.0), (0.56, 0.16), (0.56, 0.36), (0.40, 0.48), (0.24, 0.48)], &[(0.40, 0.48), (0.58, 0.62), (0.58, 0.84), (0.44, 1.0), (0.18, 1.0), (0.06, 0.84)]],
        '4' => &[&[(0.46, 1.0), (0.46, 0.0), (0.04, 0.66), (0.60, 0.66)]],
        '5' => &[&[(0.54, 0.0), (0.08, 0.0), (0.08, 0.44), (0.42, 0.44), (0.56, 0.58), (0.56, 0.84), (0.42, 1.0), (0.16, 1.0), (0.06, 0.86)]],
        '6' => &[&[(0.52, 0.12), (0.38, 0.0), (0.20, 0.0), (0.06, 0.22), (0.06, 0.82), (0.20, 1.0), (0.44, 1.0), (0.56, 0.84), (0.56, 0.62), (0.42, 0.48), (0.06, 0.48)]],
        '7' => &[&[(0.06, 0.0), (0.58, 0.0), (0.24, 1.0)]],
        '8' => &[&[(0.20, 0.48), (0.08, 0.36), (0.08, 0.14), (0.20, 0.0), (0.42, 0.0), (0.54, 0.14), (0.54, 0.36), (0.42, 0.48), (0.20, 0.48), (0.06, 0.62), (0.06, 0.84), (0.20, 1.0), (0.42, 1.0), (0.56, 0.84), (0.56, 0.62), (0.42, 0.48)]],
        '9' => &[&[(0.10, 0.88), (0.24, 1.0), (0.42, 1.0), (0.56, 0.78), (0.56, 0.18), (0.42, 0.0), (0.18, 0.0), (0.06, 0.16), (0.06, 0.38), (0.20, 0.52), (0.56, 0.52)]],
        '-' => &[&[(0.10, 0.52), (0.52, 0.52)]],
        '+' => &[&[(0.10, 0.52), (0.52, 0.52)], &[(0.31, 0.28), (0.31, 0.76)]],
        '=' => &[&[(0.10, 0.38), (0.52, 0.38)], &[(0.10, 0.66), (0.52, 0.66)]],
        '.' => &[&[(0.28, 0.92), (0.34, 0.92), (0.34, 0.98), (0.28, 0.98), (0.28, 0.92)]],
        ',' => &[&[(0.34, 0.90), (0.24, 1.10)]],
        ':' => &[&[(0.30, 0.30), (0.32, 0.30)], &[(0.30, 0.78), (0.32, 0.78)]],
        '/' => &[&[(0.08, 1.0), (0.54, 0.0)]],
        '%' => &[&[(0.08, 1.0), (0.54, 0.0)], &[(0.14, 0.14), (0.22, 0.14), (0.22, 0.24), (0.14, 0.24), (0.14, 0.14)], &[(0.40, 0.78), (0.48, 0.78), (0.48, 0.88), (0.40, 0.88), (0.40, 0.78)]],
        '!' => &[&[(0.31, 0.0), (0.31, 0.72)], &[(0.31, 0.94), (0.31, 0.98)]],
        '?' => &[&[(0.10, 0.20), (0.22, 0.0), (0.44, 0.0), (0.54, 0.16), (0.54, 0.34), (0.31, 0.54), (0.31, 0.72)], &[(0.31, 0.94), (0.31, 0.98)]],
        '(' => &[&[(0.44, 0.0), (0.24, 0.24), (0.20, 0.50), (0.24, 0.76), (0.44, 1.0)]],
        ')' => &[&[(0.18, 0.0), (0.38, 0.24), (0.42, 0.50), (0.38, 0.76), (0.18, 1.0)]],
        '[' => &[&[(0.44, 0.0), (0.20, 0.0), (0.20, 1.0), (0.44, 1.0)]],
        ']' => &[&[(0.18, 0.0), (0.42, 0.0), (0.42, 1.0), (0.18, 1.0)]],
        '_' => &[&[(0.04, 1.0), (0.58, 1.0)]],
        '\'' => &[&[(0.31, 0.0), (0.26, 0.24)]],
        '°' | '*' => &[&[(0.22, 0.06), (0.38, 0.06), (0.44, 0.18), (0.38, 0.30), (0.22, 0.30), (0.16, 0.18), (0.22, 0.06)]],
        '#' => &[&[(0.20, 0.04), (0.12, 0.96)], &[(0.48, 0.04), (0.40, 0.96)], &[(0.04, 0.36), (0.58, 0.36)], &[(0.04, 0.68), (0.58, 0.68)]],
        _ => &[],
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_vector_text(
    pixmap: &mut Pixmap,
    color: Color,
    x: f32,
    y: f32,
    mut h: f32,
    text: &str,
    align: &str,
    weight: f32,
    track: f32,
    rot_deg: f32,
    max_w: f32,
    mask: Option<&Mask>,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let unit_total_w = (chars.len().saturating_sub(1) as f32) * (0.62 + track) + 0.62;
    if max_w > 1.0 && unit_total_w * h > max_w {
        h = (max_w / unit_total_w).max(3.0);
    }
    let glyph_w = 0.62 * h;
    let step = (0.62 + track) * h;
    let total_w = (chars.len().saturating_sub(1) as f32) * step + glyph_w;
    let start_x = match align {
        "center" | "c" => x - total_w * 0.5,
        "right" | "r" => x - total_w,
        _ => x,
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width: (h * weight).max(1.2),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let mut pb = PathBuilder::new();
    for (idx, ch) in chars.iter().enumerate() {
        let ox = start_x + idx as f32 * step;
        for poly in glyph_strokes(*ch) {
            if poly.len() == 1 {
                let (gx, gy) = poly[0];
                pb.move_to(ox + gx * h, y + gy * h);
                pb.line_to(ox + gx * h + 0.01, y + gy * h + 0.01);
            } else if let Some((&(gx0, gy0), rest)) = poly.split_first() {
                pb.move_to(ox + gx0 * h, y + gy0 * h);
                for &(gx, gy) in rest {
                    pb.line_to(ox + gx * h, y + gy * h);
                }
            }
        }
    }
    if let Some(path) = pb.finish() {
        let tf = if rot_deg.abs() > 1e-4 {
            Transform::from_rotate_at(rot_deg, x, y + h * 0.5)
        } else {
            Transform::identity()
        };
        pixmap.stroke_path(&path, &paint, &stroke, tf, mask);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_arc_text(
    pixmap: &mut Pixmap,
    color: Color,
    cx: f32,
    cy: f32,
    r: f32,
    a0: f32,
    a1: f32,
    h: f32,
    text: &str,
    weight: f32,
    flip: bool,
    mask: Option<&Mask>,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width: (h * weight).max(1.2),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let n = chars.len();
    // When flip=1 (lower-hemisphere upright text), ensure counter-clockwise left-to-right sweep
    // (higher angle -> lower angle, e.g. 150 deg bottom-left -> 90 deg bottom -> 30 deg bottom-right)
    // regardless of whether the author passed `30 150` or `150 30`.
    let (start_a, end_a) = if flip && a0 < a1 { (a1, a0) } else { (a0, a1) };
    for (idx, ch) in chars.iter().enumerate() {
        let frac = if n == 1 {
            0.5
        } else {
            idx as f32 / (n - 1) as f32
        };
        let ang_deg = start_a + (end_a - start_a) * frac;
        let ang_rad = ang_deg.to_radians();
        let px = cx + r * ang_rad.cos();
        let py = cy + r * ang_rad.sin();
        let mut pb = PathBuilder::new();
        for poly in glyph_strokes(*ch) {
            if poly.len() == 1 {
                let (gx, gy) = poly[0];
                let lx = (gx - 0.31) * h;
                let ly = (gy - 0.5) * h;
                pb.move_to(lx, ly);
                pb.line_to(lx + 0.01, ly + 0.01);
            } else if let Some((&(gx0, gy0), rest)) = poly.split_first() {
                pb.move_to((gx0 - 0.31) * h, (gy0 - 0.5) * h);
                for &(gx, gy) in rest {
                    pb.line_to((gx - 0.31) * h, (gy - 0.5) * h);
                }
            }
        }
        if let Some(path) = pb.finish() {
            // Normal top-arc: at -90 deg (top), rot = 0 (upright).
            // Flipped bottom-arc: at +90 deg (bottom), rot = 0 (upright, top pointing inward).
            let rot = if flip { ang_deg - 90.0 } else { ang_deg + 90.0 };
            let tf = Transform::from_rotate(rot).post_translate(px, py);
            pixmap.stroke_path(&path, &paint, &stroke, tf, mask);
        }
    }
}
