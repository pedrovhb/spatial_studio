use std::collections::{HashMap, HashSet};

use crate::expr::{substitute_expr, BinOp, Expr, FnLocalBinding, UnaryOp, UserFn, Value};

#[derive(Debug, thiserror::Error)]
pub enum ShaderExprError {
    #[error("unsupported variable '{0}' in shader expression")]
    UnknownVar(String),
    #[error("unsupported function '{0}' with {1} arguments in shader expression")]
    UnknownFunc(String, usize),
    #[error("type mismatch in shader expression: {0}")]
    TypeMismatch(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgslType {
    F32,
    Vec3,
}

#[derive(Debug, Clone, Default)]
pub struct WgslEmitCtx {
    pub locals: HashMap<String, WgslType>,
    pub textures: HashMap<String, u32>,
    pub consts: HashMap<String, Value>,
    pub fns: HashMap<String, UserFn>,
}

impl WgslEmitCtx {
    pub fn builtin_scalar_vars() -> HashSet<&'static str> {
        [
            "x", "y", "z", "wx", "wy", "wz", "nx", "ny", "nz", "vnx", "vny", "vnz", "u", "v", "ao",
            "curv", "edge", "cavity", "t", "pi", "tau",
        ]
        .into_iter()
        .collect()
    }
}

pub fn hex_to_linear_rgb(hex: &str) -> Result<[f32; 3], ShaderExprError> {
    let digits = hex.strip_prefix('#').ok_or_else(|| {
        ShaderExprError::TypeMismatch(format!("expected #rgb or #rrggbb, got '{hex}'"))
    })?;
    let expanded = if digits.len() == 3 {
        digits
            .chars()
            .flat_map(|c| [c, c])
            .collect::<String>()
    } else if digits.len() >= 6 {
        digits[..6].to_string()
    } else {
        return Err(ShaderExprError::TypeMismatch(format!(
            "invalid hex color '{hex}'"
        )));
    };
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let byte = u8::from_str_radix(&expanded[c * 2..c * 2 + 2], 16)
            .map_err(|_| ShaderExprError::TypeMismatch(format!("invalid hex color '{hex}'")))?;
        out[c] = (byte as f32 / 255.0).powf(2.2);
    }
    Ok(out)
}

fn fmt_f32(v: f64) -> String {
    let s = format!("{:.6}", v);
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

/// Parameter slot bank for hoisting constant numeric and color leaves into `mat_params[p_base + k]`.
/// Keeps generated WGSL topology invariant when literal values change.
#[derive(Debug, Clone, Default)]
pub struct WgslParamBank {
    pub slots: Vec<[f32; 4]>,
    scalar_cursor: Option<(usize, usize)>,
}

impl WgslParamBank {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pack a scalar `f32` into the next free `vec4f` lane and return its WGSL expression.
    pub fn alloc_f32(&mut self, val: f32) -> String {
        let v = if val.is_finite() { val } else { 0.0 };
        let (slot_idx, lane) = match self.scalar_cursor {
            Some((idx, lane)) if lane < 4 => {
                self.slots[idx][lane] = v;
                self.scalar_cursor = if lane + 1 < 4 { Some((idx, lane + 1)) } else { None };
                (idx, lane)
            }
            _ => {
                let idx = self.slots.len();
                self.slots.push([v, 0.0, 0.0, 0.0]);
                self.scalar_cursor = Some((idx, 1));
                (idx, 0)
            }
        };
        let comp = ["x", "y", "z", "w"][lane];
        format!("mat_params[p_base + {slot_idx}u].{comp}")
    }

    /// Allocate a dedicated `vec4f` slot for a `vec3f` color/vector constant and return its WGSL `.xyz`.
    pub fn alloc_vec3(&mut self, rgb: [f32; 3]) -> String {
        let idx = self.slots.len();
        self.slots.push([
            if rgb[0].is_finite() { rgb[0] } else { 0.0 },
            if rgb[1].is_finite() { rgb[1] } else { 0.0 },
            if rgb[2].is_finite() { rgb[2] } else { 0.0 },
            0.0,
        ]);
        format!("mat_params[p_base + {idx}u].xyz")
    }
}

/// Emit checked WGSL expression string + its inferred WGSL type (`f32` or `vec3f`).
pub fn emit_wgsl_expr(
    expr: &Expr,
    ctx: &WgslEmitCtx,
) -> Result<(String, WgslType), ShaderExprError> {
    emit_wgsl_expr_inner(expr, ctx, None)
}

/// Emit checked WGSL expression string while hoisting constant numeric/color leaves into `bank`.
pub fn emit_wgsl_expr_hoisted(
    expr: &Expr,
    ctx: &WgslEmitCtx,
    bank: &mut WgslParamBank,
) -> Result<(String, WgslType), ShaderExprError> {
    emit_wgsl_expr_inner(expr, ctx, Some(bank))
}

fn emit_wgsl_expr_inner(
    expr: &Expr,
    ctx: &WgslEmitCtx,
    mut bank: Option<&mut WgslParamBank>,
) -> Result<(String, WgslType), ShaderExprError> {
    match expr {
        Expr::Num(v) => {
            if let Some(b) = bank.as_deref_mut() {
                Ok((b.alloc_f32(*v as f32), WgslType::F32))
            } else {
                Ok((fmt_f32(*v), WgslType::F32))
            }
        }
        Expr::Color(hex) => {
            let rgb = hex_to_linear_rgb(hex)?;
            if let Some(b) = bank.as_deref_mut() {
                Ok((b.alloc_vec3(rgb), WgslType::Vec3))
            } else {
                Ok((
                    format!(
                        "vec3f({},{},{})",
                        fmt_f32(rgb[0] as f64),
                        fmt_f32(rgb[1] as f64),
                        fmt_f32(rgb[2] as f64)
                    ),
                    WgslType::Vec3,
                ))
            }
        }
        Expr::Str(_) => Err(ShaderExprError::TypeMismatch(
            "string literals are not supported in shader expressions".into(),
        )),
        Expr::Tuple2(..) => Err(ShaderExprError::TypeMismatch(
            "2-tuples are not supported directly in shader expressions".into(),
        )),
        Expr::Tuple3(a, b, c) => {
            let x = expect_f32(a, ctx, bank.as_deref_mut())?;
            let y = expect_f32(b, ctx, bank.as_deref_mut())?;
            let z = expect_f32(c, ctx, bank.as_deref_mut())?;
            Ok((format!("vec3f({x},{y},{z})"), WgslType::Vec3))
        }
        Expr::Ident(name) => {
            if let Some(&ty) = ctx.locals.get(name) {
                return Ok((format!("l_{name}"), ty));
            }
            match name.as_str() {
                "x" => return Ok(("in_local.x".into(), WgslType::F32)),
                "y" => return Ok(("in_local.y".into(), WgslType::F32)),
                "z" => return Ok(("in_local.z".into(), WgslType::F32)),
                "wx" => return Ok(("in_world.x".into(), WgslType::F32)),
                "wy" => return Ok(("in_world.y".into(), WgslType::F32)),
                "wz" => return Ok(("in_world.z".into(), WgslType::F32)),
                "nx" => return Ok(("in_normal.x".into(), WgslType::F32)),
                "ny" => return Ok(("in_normal.y".into(), WgslType::F32)),
                "nz" => return Ok(("in_normal.z".into(), WgslType::F32)),
                "vnx" => return Ok(("dot(in_normal, frame.camRight.xyz)".into(), WgslType::F32)),
                "vny" => return Ok(("dot(in_normal, frame.camUp.xyz)".into(), WgslType::F32)),
                "vnz" => return Ok(("dot(in_normal, safeNorm3(frame.eye.xyz - in_world))".into(), WgslType::F32)),
                "u" => return Ok(("in_uv.x".into(), WgslType::F32)),
                "v" => return Ok(("in_uv.y".into(), WgslType::F32)),
                "ao" => return Ok(("in_ao".into(), WgslType::F32)),
                "curv" => return Ok(("in_curv".into(), WgslType::F32)),
                "edge" => return Ok(("in_edge".into(), WgslType::F32)),
                "cavity" => return Ok(("in_cavity".into(), WgslType::F32)),
                "t" => return Ok(("frame.timeParams.x".into(), WgslType::F32)),
                "pi" | "PI" => return Ok(("3.14159265".into(), WgslType::F32)),
                "tau" | "TAU" => return Ok(("6.2831853".into(), WgslType::F32)),
                _ => {}
            }
            if let Some(val) = ctx.consts.get(name) {
                return match val {
                    Value::Num(v) => {
                        if let Some(b) = bank.as_deref_mut() {
                            Ok((b.alloc_f32(*v as f32), WgslType::F32))
                        } else {
                            Ok((fmt_f32(*v), WgslType::F32))
                        }
                    }
                    Value::Vec2(_) => Err(ShaderExprError::TypeMismatch(format!(
                        "vec2 constant '{name}' is not supported directly in shader expressions"
                    ))),
                    Value::Vec3(v) => {
                        if let Some(b) = bank.as_deref_mut() {
                            Ok((b.alloc_vec3([v[0] as f32, v[1] as f32, v[2] as f32]), WgslType::Vec3))
                        } else {
                            Ok((
                                format!(
                                    "vec3f({},{},{})",
                                    fmt_f32(v[0]),
                                    fmt_f32(v[1]),
                                    fmt_f32(v[2])
                                ),
                                WgslType::Vec3,
                            ))
                        }
                    }
                    Value::Str(hex) => {
                        let rgb = hex_to_linear_rgb(hex)?;
                        if let Some(b) = bank.as_deref_mut() {
                            Ok((b.alloc_vec3(rgb), WgslType::Vec3))
                        } else {
                            Ok((
                                format!(
                                    "vec3f({},{},{})",
                                    fmt_f32(rgb[0] as f64),
                                    fmt_f32(rgb[1] as f64),
                                    fmt_f32(rgb[2] as f64)
                                ),
                                WgslType::Vec3,
                            ))
                        }
                    }
                };
            }
            Err(ShaderExprError::UnknownVar(name.clone()))
        }
        Expr::Field(base, field) => {
            let (bs, bt) = emit_wgsl_expr_inner(base, ctx, bank)?;
            if bt == WgslType::Vec3 {
                let comp = match field.as_str() {
                    "x" | "r" | "dist" => "x",
                    "y" | "g" | "edge" => "y",
                    "z" | "b" | "cell" => "z",
                    _ => {
                        return Err(ShaderExprError::TypeMismatch(format!(
                            "invalid vec3 field '.{field}'"
                        )))
                    }
                };
                return Ok((format!("({bs}).{comp}"), WgslType::F32));
            }
            Err(ShaderExprError::TypeMismatch(format!(
                "unsupported field access '.{field}' on scalar f32"
            )))
        }
        Expr::Unary(op, inner) => {
            if matches!(op, UnaryOp::Neg) {
                if let Expr::Num(v) = inner.as_ref() {
                    if let Some(b) = bank.as_deref_mut() {
                        return Ok((b.alloc_f32(-(*v as f32)), WgslType::F32));
                    }
                }
            }
            let (s, ty) = emit_wgsl_expr_inner(inner, ctx, bank)?;
            match op {
                UnaryOp::Neg => Ok((format!("(-({s}))"), ty)),
                UnaryOp::Not => {
                    if ty != WgslType::F32 {
                        return Err(ShaderExprError::TypeMismatch("cannot apply '!' to color".into()));
                    }
                    Ok((format!("select(0.0,1.0,({s})==0.0)"), WgslType::F32))
                }
            }
        }
        Expr::Binary(op, l, r) => {
            let (ls, lt) = emit_wgsl_expr_inner(l, ctx, bank.as_deref_mut())?;
            let (rs, rt) = emit_wgsl_expr_inner(r, ctx, bank)?;
            match op {
                BinOp::Add | BinOp::Sub | BinOp::Mul => {
                    let sym = match op {
                        BinOp::Add => "+",
                        BinOp::Sub => "-",
                        BinOp::Mul => "*",
                        _ => unreachable!(),
                    };
                    match (lt, rt) {
                        (WgslType::F32, WgslType::F32) => {
                            Ok((format!("(({ls}){sym}({rs}))"), WgslType::F32))
                        }
                        (WgslType::Vec3, WgslType::Vec3) => {
                            Ok((format!("(({ls}){sym}({rs}))"), WgslType::Vec3))
                        }
                        (WgslType::Vec3, WgslType::F32) => {
                            Ok((format!("(({ls}){sym}vec3f({rs}))"), WgslType::Vec3))
                        }
                        (WgslType::F32, WgslType::Vec3) => {
                            Ok((format!("(vec3f({ls}){sym}({rs}))"), WgslType::Vec3))
                        }
                    }
                }
                BinOp::Div => match (lt, rt) {
                    (WgslType::F32, WgslType::F32) => {
                        Ok((format!("safeDiv({ls},{rs})"), WgslType::F32))
                    }
                    (WgslType::Vec3, WgslType::Vec3) => {
                        Ok((format!("safeDiv3({ls},{rs})"), WgslType::Vec3))
                    }
                    (WgslType::Vec3, WgslType::F32) => {
                        Ok((format!("safeDiv3({ls},vec3f({rs}))"), WgslType::Vec3))
                    }
                    (WgslType::F32, WgslType::Vec3) => {
                        Ok((format!("safeDiv3(vec3f({ls}),{rs})"), WgslType::Vec3))
                    }
                },
                BinOp::Rem => {
                    ensure_f32(lt, rt)?;
                    Ok((format!("modulo({ls},{rs})"), WgslType::F32))
                }
                BinOp::Pow => {
                    ensure_f32(lt, rt)?;
                    Ok((format!("pow(max(1e-6,{ls}),{rs})"), WgslType::F32))
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    ensure_f32(lt, rt)?;
                    let cmp = match op {
                        BinOp::Eq => "==",
                        BinOp::Ne => "!=",
                        BinOp::Lt => "<",
                        BinOp::Le => "<=",
                        BinOp::Gt => ">",
                        BinOp::Ge => ">=",
                        _ => unreachable!(),
                    };
                    Ok((format!("select(0.0,1.0,({ls}){cmp}({rs}))"), WgslType::F32))
                }
                BinOp::And => {
                    ensure_f32(lt, rt)?;
                    Ok((
                        format!("select(0.0,1.0,(({ls})!=0.0)&&( ({rs})!=0.0 ))"),
                        WgslType::F32,
                    ))
                }
                BinOp::Or => {
                    ensure_f32(lt, rt)?;
                    Ok((
                        format!("select(0.0,1.0,(({ls})!=0.0)||( ({rs})!=0.0 ))"),
                        WgslType::F32,
                    ))
                }
            }
        }
        Expr::Index(..) => Err(ShaderExprError::TypeMismatch(
            "indexing '[...]' is not supported in shader expressions".into(),
        )),
        Expr::MethodCall(..) => Err(ShaderExprError::TypeMismatch(
            "method calls are not supported in shader expressions".into(),
        )),
        Expr::KwArg(_, inner) => emit_wgsl_expr_inner(inner, ctx, bank),
        Expr::Call(name, args) => emit_wgsl_call(name, args, ctx, bank),
    }
}

fn expect_f32(
    expr: &Expr,
    ctx: &WgslEmitCtx,
    bank: Option<&mut WgslParamBank>,
) -> Result<String, ShaderExprError> {
    let (s, ty) = emit_wgsl_expr_inner(expr, ctx, bank)?;
    if ty != WgslType::F32 {
        return Err(ShaderExprError::TypeMismatch("expected scalar f32".into()));
    }
    Ok(s)
}

fn expect_vec3(
    expr: &Expr,
    ctx: &WgslEmitCtx,
    bank: Option<&mut WgslParamBank>,
) -> Result<String, ShaderExprError> {
    let (s, ty) = emit_wgsl_expr_inner(expr, ctx, bank)?;
    match ty {
        WgslType::Vec3 => Ok(s),
        WgslType::F32 => Ok(format!("vec3f({s})")),
    }
}

fn ensure_f32(a: WgslType, b: WgslType) -> Result<(), ShaderExprError> {
    if a == WgslType::F32 && b == WgslType::F32 {
        Ok(())
    } else {
        Err(ShaderExprError::TypeMismatch(
            "comparison/modulo/power require scalar f32 operands".into(),
        ))
    }
}

fn emit_wgsl_call(
    name: &str,
    args: &[Expr],
    ctx: &WgslEmitCtx,
    mut bank: Option<&mut WgslParamBank>,
) -> Result<(String, WgslType), ShaderExprError> {
    if let Some(ufn) = ctx.fns.get(name) {
        if args.len() != ufn.params.len() {
            return Err(ShaderExprError::UnknownFunc(name.to_string(), args.len()));
        }
        let mut bindings = HashMap::new();
        for (p, a) in ufn.params.iter().zip(args.iter()) {
            bindings.insert(p.clone(), a.clone());
        }
        for local in &ufn.locals {
            match local {
                FnLocalBinding::Single(lname, lexpr) => {
                    let sub = substitute_expr(lexpr, &bindings);
                    bindings.insert(lname.clone(), sub);
                }
                FnLocalBinding::Tuple2(a, b, lexpr) => {
                    let sub = substitute_expr(lexpr, &bindings);
                    match sub {
                        Expr::Tuple2(e0, e1) => {
                            bindings.insert(a.clone(), *e0);
                            bindings.insert(b.clone(), *e1);
                        }
                        other => {
                            bindings.insert(a.clone(), Expr::Field(Box::new(other.clone()), "x".into()));
                            bindings.insert(b.clone(), Expr::Field(Box::new(other), "y".into()));
                        }
                    }
                }
                FnLocalBinding::Tuple3(a, b, c, lexpr) => {
                    let sub = substitute_expr(lexpr, &bindings);
                    match sub {
                        Expr::Tuple3(e0, e1, e2) => {
                            bindings.insert(a.clone(), *e0);
                            bindings.insert(b.clone(), *e1);
                            bindings.insert(c.clone(), *e2);
                        }
                        other => {
                            bindings.insert(a.clone(), Expr::Field(Box::new(other.clone()), "x".into()));
                            bindings.insert(b.clone(), Expr::Field(Box::new(other.clone()), "y".into()));
                            bindings.insert(c.clone(), Expr::Field(Box::new(other), "z".into()));
                        }
                    }
                }
            }
        }
        let expanded = substitute_expr(&ufn.body, &bindings);
        let mut next_ctx = ctx.clone();
        next_ctx.fns.remove(name); // prevent infinite WGSL expansion
        return emit_wgsl_expr_inner(&expanded, &next_ctx, bank);
    }
    match name {
        "rgb" | "vec3" if args.len() == 3 => {
            let r = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let g = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let b = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("vec3f({r},{g},{b})"), WgslType::Vec3))
        }
        "hsv" if args.len() == 3 => {
            let h = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let s = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("hsvToLinearRgb({h},{s},{v})"), WgslType::Vec3))
        }
        "luma" if args.len() == 1 => {
            let v = expect_vec3(&args[0], ctx, bank)?;
            Ok((format!("luma3({v})"), WgslType::F32))
        }
        "dot" if args.len() == 2 => {
            let a = expect_vec3(&args[0], ctx, bank.as_deref_mut())?;
            let b = expect_vec3(&args[1], ctx, bank)?;
            Ok((format!("dot({a},{b})"), WgslType::F32))
        }
        "cross" if args.len() == 2 => {
            let a = expect_vec3(&args[0], ctx, bank.as_deref_mut())?;
            let b = expect_vec3(&args[1], ctx, bank)?;
            Ok((format!("cross({a},{b})"), WgslType::Vec3))
        }
        "normalize" if args.len() == 1 => {
            let v = expect_vec3(&args[0], ctx, bank)?;
            Ok((format!("safeNorm3({v})"), WgslType::Vec3))
        }
        "length" if args.len() == 1 => {
            let v = expect_vec3(&args[0], ctx, bank)?;
            Ok((format!("length({v})"), WgslType::F32))
        }
        "saturate" if args.len() == 1 => {
            let (x, tx) = emit_wgsl_expr_inner(&args[0], ctx, bank)?;
            match tx {
                WgslType::F32 => Ok((format!("clamp({x},0.0,1.0)"), WgslType::F32)),
                WgslType::Vec3 => Ok((format!("clamp({x},vec3f(0.0),vec3f(1.0))"), WgslType::Vec3)),
            }
        }
        "mix" | "lerp" if args.len() == 3 => {
            let (a, ta) = emit_wgsl_expr_inner(&args[0], ctx, bank.as_deref_mut())?;
            let (b, tb) = emit_wgsl_expr_inner(&args[1], ctx, bank.as_deref_mut())?;
            let t = expect_f32(&args[2], ctx, bank)?;
            if ta == WgslType::Vec3 || tb == WgslType::Vec3 {
                let va = if ta == WgslType::Vec3 { a } else { format!("vec3f({a})") };
                let vb = if tb == WgslType::Vec3 { b } else { format!("vec3f({b})") };
                Ok((format!("mix({va},{vb},clamp({t},0.0,1.0))"), WgslType::Vec3))
            } else {
                Ok((format!("mix({a},{b},{t})"), WgslType::F32))
            }
        }
        "ramp" if args.len() >= 3 => {
            // ramp(t, c0, c1, [c2, ...])
            let t = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let mut stops = Vec::with_capacity(args.len() - 1);
            for a in &args[1..] {
                stops.push(expect_vec3(a, ctx, bank.as_deref_mut())?);
            }
            let n = stops.len() - 1;
            let mut acc = stops[0].clone();
            for i in 0..n {
                let lo = i as f64 / n as f64;
                let hi = (i + 1) as f64 / n as f64;
                acc = format!(
                    "mix({acc},{},clamp((({t})-{})/{},0.0,1.0))",
                    stops[i + 1],
                    fmt_f32(lo),
                    fmt_f32(hi - lo)
                );
            }
            Ok((acc, WgslType::Vec3))
        }
        "sample" if args.len() == 3 => {
            let tex_name = match &args[0] {
                Expr::Ident(id) => id,
                _ => {
                    return Err(ShaderExprError::TypeMismatch(
                        "sample(texName, u, v) expects texture identifier as first arg".into(),
                    ))
                }
            };
            let &layer = ctx.textures.get(tex_name).ok_or_else(|| {
                ShaderExprError::UnknownVar(format!("texture '{tex_name}'"))
            })?;
            let u = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[2], ctx, bank)?;
            Ok((
                format!("sampleTex({layer}u,vec2f({u},{v})).rgb"),
                WgslType::Vec3,
            ))
        }
        "sample_alpha" if args.len() == 3 => {
            let tex_name = match &args[0] {
                Expr::Ident(id) => id,
                _ => {
                    return Err(ShaderExprError::TypeMismatch(
                        "sample_alpha(texName, u, v) expects texture identifier".into(),
                    ))
                }
            };
            let &layer = ctx.textures.get(tex_name).ok_or_else(|| {
                ShaderExprError::UnknownVar(format!("texture '{tex_name}'"))
            })?;
            let u = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[2], ctx, bank)?;
            Ok((
                format!("sampleTex({layer}u,vec2f({u},{v})).a"),
                WgslType::F32,
            ))
        }
        "sample_clamp" if args.len() == 3 => {
            let tex_name = match &args[0] {
                Expr::Ident(id) => id,
                _ => {
                    return Err(ShaderExprError::TypeMismatch(
                        "sample_clamp(texName, u, v) expects texture identifier".into(),
                    ))
                }
            };
            let &layer = ctx.textures.get(tex_name).ok_or_else(|| {
                ShaderExprError::UnknownVar(format!("texture '{tex_name}'"))
            })?;
            let u = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[2], ctx, bank)?;
            Ok((
                format!("sampleTexClamp({layer}u,vec2f({u},{v})).rgb"),
                WgslType::Vec3,
            ))
        }
        "sample_alpha_clamp" if args.len() == 3 => {
            let tex_name = match &args[0] {
                Expr::Ident(id) => id,
                _ => {
                    return Err(ShaderExprError::TypeMismatch(
                        "sample_alpha_clamp(texName, u, v) expects texture identifier".into(),
                    ))
                }
            };
            let &layer = ctx.textures.get(tex_name).ok_or_else(|| {
                ShaderExprError::UnknownVar(format!("texture '{tex_name}'"))
            })?;
            let u = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[2], ctx, bank)?;
            Ok((
                format!("sampleTexClamp({layer}u,vec2f({u},{v})).a"),
                WgslType::F32,
            ))
        }
        "matcap" if args.len() == 1 || args.len() == 2 => {
            let tex_name = match &args[0] {
                Expr::Ident(id) => id,
                _ => {
                    return Err(ShaderExprError::TypeMismatch(
                        "matcap(texName [, radius]) expects texture identifier".into(),
                    ))
                }
            };
            let &layer = ctx.textures.get(tex_name).ok_or_else(|| {
                ShaderExprError::UnknownVar(format!("texture '{tex_name}'"))
            })?;
            let rad = if args.len() == 2 {
                expect_f32(&args[1], ctx, bank)?
            } else {
                "0.47".to_string()
            };
            Ok((
                format!("sampleMatcap({layer}u,in_normal,{rad})"),
                WgslType::Vec3,
            ))
        }
        "choose" if args.len() == 3 => {
            let cond = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let (yes, ty) = emit_wgsl_expr_inner(&args[1], ctx, bank.as_deref_mut())?;
            let (no, tn) = emit_wgsl_expr_inner(&args[2], ctx, bank)?;
            if ty != tn {
                return Err(ShaderExprError::TypeMismatch(
                    "choose() branches must have matching types".into(),
                ));
            }
            Ok((format!("select({no},{yes},({cond})!=0.0)"), ty))
        }
        "pick" if args.len() >= 2 => {
            let idx = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let mut vals = Vec::with_capacity(args.len() - 1);
            let mut ty_first = None;
            for a in &args[1..] {
                let (s, ty) = emit_wgsl_expr_inner(a, ctx, bank.as_deref_mut())?;
                if let Some(t0) = ty_first {
                    if t0 != ty {
                        return Err(ShaderExprError::TypeMismatch(
                            "pick() options must have matching types".into(),
                        ));
                    }
                } else {
                    ty_first = Some(ty);
                }
                vals.push(s);
            }
            let ty = ty_first.unwrap();
            let n = vals.len();
            let idx_m = format!("modulo(round({idx}),{n}.0)");
            let mut acc = vals[n - 1].clone();
            for k in (0..n - 1).rev() {
                acc = format!("select({acc},{},abs(({idx_m})-{k}.0)<0.5)", vals[k]);
            }
            Ok((acc, ty))
        }
        "sin" | "cos" | "tan" if args.len() == 1 => {
            let x = expect_f32(&args[0], ctx, bank)?;
            Ok((format!("{name}d({x})"), WgslType::F32))
        }
        "sind" | "cosd" | "tand" if args.len() == 1 => {
            let x = expect_f32(&args[0], ctx, bank)?;
            Ok((format!("{name}({x})"), WgslType::F32))
        }
        "sinr" | "cosr" | "tanr" if args.len() == 1 => {
            let x = expect_f32(&args[0], ctx, bank)?;
            let base = &name[..3];
            Ok((format!("{base}({x})"), WgslType::F32))
        }
        "atan2" if args.len() == 2 => {
            let y = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let x = expect_f32(&args[1], ctx, bank)?;
            Ok((format!("atan2d({y},{x})"), WgslType::F32))
        }
        "sqrt" | "abs" | "floor" | "ceil" | "round" | "fract" | "exp" | "sign"
            if args.len() == 1 =>
        {
            let x = expect_f32(&args[0], ctx, bank)?;
            let arg = if name == "sqrt" {
                format!("max(0.0,{x})")
            } else {
                x
            };
            Ok((format!("{name}({arg})"), WgslType::F32))
        }
        "ln" | "log" if args.len() == 1 => {
            let x = expect_f32(&args[0], ctx, bank)?;
            Ok((format!("log(max(1e-6,{x}))"), WgslType::F32))
        }
        "rand" if args.len() == 1 => {
            let x = expect_f32(&args[0], ctx, bank)?;
            Ok((format!("rand1({x})"), WgslType::F32))
        }
        "hypot" if args.len() == 2 => {
            let a = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let b = expect_f32(&args[1], ctx, bank)?;
            Ok((format!("length(vec2f({a},{b}))"), WgslType::F32))
        }
        "hypot3" if args.len() == 3 => {
            let a = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let b = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let c = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("length(vec3f({a},{b},{c}))"), WgslType::F32))
        }
        "mod" if args.len() == 2 => {
            let a = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let b = expect_f32(&args[1], ctx, bank)?;
            Ok((format!("modulo({a},{b})"), WgslType::F32))
        }
        "step" if args.len() == 2 => {
            let e = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let x = expect_f32(&args[1], ctx, bank)?;
            Ok((format!("step({e},{x})"), WgslType::F32))
        }
        "min" | "max" | "pow" if args.len() == 2 => {
            let a = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let b = expect_f32(&args[1], ctx, bank)?;
            if name == "pow" {
                Ok((format!("pow(max(1e-6,{a}),{b})"), WgslType::F32))
            } else {
                Ok((format!("{name}({a},{b})"), WgslType::F32))
            }
        }
        "clamp" if args.len() == 3 => {
            let x = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let lo = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let hi = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("clamp({x},{lo},{hi})"), WgslType::F32))
        }
        "smooth" if args.len() == 3 => {
            let lo = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let hi = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let x = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("smoothstepSafe({lo},{hi},{x})"), WgslType::F32))
        }
        "smoother" if args.len() == 3 => {
            let lo = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let hi = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let x = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("smootherstep({lo},{hi},{x})"), WgslType::F32))
        }
        "remap" if args.len() == 5 => {
            let x = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let a = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let b = expect_f32(&args[2], ctx, bank.as_deref_mut())?;
            let c = expect_f32(&args[3], ctx, bank.as_deref_mut())?;
            let d = expect_f32(&args[4], ctx, bank)?;
            Ok((format!("remap({x},{a},{b},{c},{d})"), WgslType::F32))
        }
        "noise" | "fbm" | "ridged" if args.len() == 3 => {
            let x = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let y = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let z = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("{name}3({x},{y},{z})"), WgslType::F32))
        }
        "voronoi" if args.len() == 3 => {
            let x = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let y = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let z = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("voronoi3({x},{y},{z})"), WgslType::Vec3))
        }
        "voronoi_edge" if args.len() == 3 => {
            let x = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let y = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let z = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("voronoi3({x},{y},{z}).y"), WgslType::F32))
        }
        "voronoi_cell" if args.len() == 3 => {
            let x = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let y = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let z = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("voronoi3({x},{y},{z}).z"), WgslType::F32))
        }
        "brick" if args.len() == 3 => {
            // brick(u, v, mortar) -> 1 inside brick, 0 in mortar
            let u = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[1], ctx, bank.as_deref_mut())?;
            let m = expect_f32(&args[2], ctx, bank)?;
            Ok((format!("brickMask({u},{v},{m})"), WgslType::F32))
        }
        "weave" if args.len() == 2 => {
            let u = expect_f32(&args[0], ctx, bank.as_deref_mut())?;
            let v = expect_f32(&args[1], ctx, bank)?;
            Ok((format!("weaveMask({u},{v})"), WgslType::F32))
        }
        _ => Err(ShaderExprError::UnknownFunc(name.to_string(), args.len())),
    }
}
