//! Deterministic 2D procedural/vector texture and decal rasterizer.
//!
//! Renders `tex name size { ... }` blocks into RGBA8 images for GPU texture arrays and glTF export.
//! Supports: `clear`, `rect`, `circle`, `ellipse`, `line`, `poly`, `ring`, `checker`, `stripes`, `for`, `let`.

use studio_lang::{eval_expr, parse_expr, EvalContext, Statement, Value};
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform};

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
    pub size: u32,
    pub rgba: Vec<u8>, // size * size * 4, premultiplied -> unpremultiplied straight RGBA8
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

/// Render a `tex name [size] { ... }` statement into a deterministic RGBA8 `Texture2d`.
pub fn render_texture(stmt: &Statement) -> Result<Texture2d, Canvas2dError> {
    let (args, opts) = stmt.split_fields();
    let name = args
        .first()
        .ok_or_else(|| Canvas2dError::Invalid("tex requires a name".into()))?
        .to_string();
    let size = if args.len() >= 2 {
        eval_num(args[1], &EvalContext::default())?.round() as u32
    } else if let Some((_, v)) = opts.iter().find(|(k, _)| *k == "size") {
        eval_num(v, &EvalContext::default())?.round() as u32
    } else {
        256
    };
    if !(16..=1024).contains(&size) {
        return Err(Canvas2dError::Invalid("tex size must be between 16 and 1024".into()));
    }
    let mut pixmap =
        Pixmap::new(size, size).ok_or_else(|| Canvas2dError::Invalid("failed to allocate pixmap".into()))?;
    let mut ctx = EvalContext::default();
    ctx.set("size", Value::Num(size as f64));
    exec_block(&mut pixmap, stmt.block_stmts()?, &mut ctx, size as f32)?;

    // Convert premultiplied RGBA -> straight RGBA8 for standard GPU/PNG sampling.
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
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
    Ok(Texture2d { name, size, rgba })
}

fn exec_block(
    pixmap: &mut Pixmap,
    stmts: &[Statement],
    ctx: &mut EvalContext,
    size: f32,
) -> Result<(), Canvas2dError> {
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
        match stmt.op.as_str() {
            "let" if args.len() == 2 => {
                let v = eval_expr(&parse_expr(args[1])?, ctx)?;
                ctx.set(args[0], v);
            }
            "for" if args.len() == 2 => {
                let n = eval_num(args[1], ctx)?.round() as i32;
                if !(0..=1024).contains(&n) {
                    return Err(Canvas2dError::Invalid("tex for loop count out of range".into()));
                }
                let body = stmt.block_stmts()?;
                for i in 0..n {
                    let mut child = ctx.clone();
                    child.set(args[0], Value::Num(i as f64));
                    exec_block(pixmap, body, &mut child, size)?;
                }
            }
            "clear" if args.len() == 1 => {
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                pixmap.fill(c);
            }
            "checker" if args.len() == 3 => {
                // checker #a #b cells
                let ca = eval_color(args[0], ctx)?;
                let cb = eval_color(args[1], ctx)?;
                let n = eval_num(args[2], ctx)?.round().max(1.0) as i32;
                let step = size / n as f32;
                pixmap.fill(ca);
                let mut paint = Paint::default();
                paint.set_color(cb);
                paint.anti_alias = true;
                for y in 0..n {
                    for x in 0..n {
                        if (x + y) % 2 == 1 {
                            if let Some(r) = Rect::from_xywh(x as f32 * step, y as f32 * step, step, step) {
                                pixmap.fill_rect(r, &paint, Transform::identity(), None);
                            }
                        }
                    }
                }
            }
            "stripes" if args.len() == 7 => {
                // stripes #color x y w h count gap (normalized 0..1)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x = eval_num(args[1], ctx)? * size;
                let y = eval_num(args[2], ctx)? * size;
                let w = eval_num(args[3], ctx)? * size;
                let h = eval_num(args[4], ctx)? * size;
                let count = eval_num(args[5], ctx)?.round().clamp(1.0, 256.0) as i32;
                let gap = eval_num(args[6], ctx)? * size;
                let mut paint = Paint::default();
                paint.set_color(c);
                paint.anti_alias = true;
                for i in 0..count {
                    let yi = y + i as f32 * (h + gap);
                    if let Some(r) = Rect::from_xywh(x, yi, w.max(0.5), h.max(0.5)) {
                        pixmap.fill_rect(r, &paint, Transform::identity(), None);
                    }
                }
            }
            "rect" if args.len() == 5 => {
                // rect #color x y w h  (coordinates in 0..1 normalized UV space!)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x = eval_num(args[1], ctx)? * size;
                let y = eval_num(args[2], ctx)? * size;
                let w = eval_num(args[3], ctx)? * size;
                let h = eval_num(args[4], ctx)? * size;
                let mut paint = Paint::default();
                paint.set_color(c);
                paint.anti_alias = true;
                if let Some(r) = Rect::from_xywh(x, y, w.max(0.5), h.max(0.5)) {
                    pixmap.fill_rect(r, &paint, Transform::identity(), None);
                }
            }
            "circle" if args.len() == 4 => {
                // circle #color cx cy r  (normalized 0..1)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * size;
                let cy = eval_num(args[2], ctx)? * size;
                let r = eval_num(args[3], ctx)? * size;
                if let Some(path) = PathBuilder::from_circle(cx, cy, r.max(0.5)) {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                }
            }
            "ellipse" if args.len() == 5 => {
                // ellipse #color cx cy rx ry (normalized 0..1)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * size;
                let cy = eval_num(args[2], ctx)? * size;
                let rx = (eval_num(args[3], ctx)? * size).max(0.5);
                let ry = (eval_num(args[4], ctx)? * size).max(0.5);
                if let Some(rect) = Rect::from_xywh(cx - rx, cy - ry, 2.0 * rx, 2.0 * ry) {
                    if let Some(path) = PathBuilder::from_oval(rect) {
                        let mut paint = Paint::default();
                        paint.set_color(c);
                        paint.anti_alias = true;
                        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                    }
                }
            }
            "ring" if args.len() == 5 => {
                // ring #color cx cy r width (normalized 0..1)
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let cx = eval_num(args[1], ctx)? * size;
                let cy = eval_num(args[2], ctx)? * size;
                let r = eval_num(args[3], ctx)? * size;
                let width = eval_num(args[4], ctx)? * size;
                if let Some(path) = PathBuilder::from_circle(cx, cy, r.max(0.5)) {
                    let mut paint = Paint::default();
                    paint.set_color(c);
                    paint.anti_alias = true;
                    let stroke = Stroke {
                        width: width.max(1.0),
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
            "line" if args.len() == 6 => {
                // line #color x1 y1 x2 y2 width
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let x1 = eval_num(args[1], ctx)? * size;
                let y1 = eval_num(args[2], ctx)? * size;
                let x2 = eval_num(args[3], ctx)? * size;
                let y2 = eval_num(args[4], ctx)? * size;
                let width = eval_num(args[5], ctx)? * size;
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
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
            "poly" if args.len() >= 4 => {
                // poly #color x,y x,y x,y ...
                let mut c = eval_color(args[0], ctx)?;
                c.set_alpha(c.alpha() * alpha);
                let mut pb = PathBuilder::new();
                for (idx, pt) in args[1..].iter().enumerate() {
                    let mut parts = pt.split(',');
                    let px = eval_num(
                        parts.next().ok_or_else(|| Canvas2dError::Invalid("bad point".into()))?,
                        ctx,
                    )? * size;
                    let py = eval_num(
                        parts.next().ok_or_else(|| Canvas2dError::Invalid("bad point".into()))?,
                        ctx,
                    )? * size;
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
                    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                }
            }
            other => {
                return Err(Canvas2dError::Invalid(format!(
                    "unsupported tex operation '{other}' with {} args",
                    args.len()
                )))
            }
        }
    }
    Ok(())
}
