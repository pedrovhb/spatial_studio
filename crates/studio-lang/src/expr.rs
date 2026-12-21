use std::collections::HashMap;

use crate::parser::{is_ident, parse_let_binding, Statement};
use crate::{LangError, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(f64),
    Str(String),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
}

impl Value {
    pub fn as_num(&self) -> Result<f64> {
        match self {
            Value::Num(v) => Ok(*v),
            Value::Str(s) => Err(LangError::Expr(format!("expected number, got '{s}'"))),
            Value::Vec2(v) => Err(LangError::Expr(format!(
                "expected number, got vec2({}, {})",
                v[0], v[1]
            ))),
            Value::Vec3(v) => Err(LangError::Expr(format!(
                "expected number, got vec3({}, {}, {})",
                v[0], v[1], v[2]
            ))),
        }
    }

    pub fn as_str(&self) -> Result<&str> {
        match self {
            Value::Str(s) => Ok(s),
            Value::Num(v) => Err(LangError::Expr(format!("expected string/color, got {v}"))),
            Value::Vec2(v) => Err(LangError::Expr(format!(
                "expected string/color, got vec2({}, {})",
                v[0], v[1]
            ))),
            Value::Vec3(v) => Err(LangError::Expr(format!(
                "expected string/color, got vec3({}, {}, {})",
                v[0], v[1], v[2]
            ))),
        }
    }

    pub fn as_vec2(&self) -> Result<[f64; 2]> {
        match self {
            Value::Vec2(v) => Ok(*v),
            Value::Num(v) => Err(LangError::Expr(format!("expected (x, y) vec2, got number {v}"))),
            Value::Str(s) => Err(LangError::Expr(format!("expected (x, y) vec2, got '{s}'"))),
            Value::Vec3(v) => Err(LangError::Expr(format!(
                "expected (x, y) vec2, got vec3({}, {}, {})",
                v[0], v[1], v[2]
            ))),
        }
    }

    pub fn as_vec3(&self) -> Result<[f64; 3]> {
        match self {
            Value::Vec3(v) => Ok(*v),
            Value::Vec2(v) => Err(LangError::Expr(format!(
                "expected (x, y, z) vec3, got vec2({}, {})",
                v[0], v[1]
            ))),
            Value::Num(v) => Err(LangError::Expr(format!("expected (x, y, z) vec3, got number {v}"))),
            Value::Str(s) => Err(LangError::Expr(format!("expected (x, y, z) vec3, got '{s}'"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Color(String),
    Str(String),
    Ident(String),
    Tuple2(Box<Expr>, Box<Expr>),
    Tuple3(Box<Expr>, Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    MethodCall(Box<Expr>, String, Vec<Expr>),
    KwArg(String, Box<Expr>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

/// Local `let` binding inside a multi-statement `fn` block.
#[derive(Debug, Clone, PartialEq)]
pub enum FnLocalBinding {
    Single(String, Expr),
    Tuple2(String, String, Expr),
    Tuple3(String, String, String, Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct UserFn {
    pub params: Vec<String>,
    pub locals: Vec<FnLocalBinding>,
    pub body: Expr,
}

#[derive(Debug, Clone, Default)]
pub struct EvalContext {
    pub vars: HashMap<String, Value>,
    pub fns: HashMap<String, UserFn>,
}

impl EvalContext {
    pub fn with_var(mut self, name: impl Into<String>, value: Value) -> Self {
        self.vars.insert(name.into(), value);
        self
    }

    pub fn set(&mut self, name: impl Into<String>, value: Value) {
        self.vars.insert(name.into(), value);
    }

    pub fn set_fn(&mut self, name: impl Into<String>, func: UserFn) {
        self.fns.insert(name.into(), func);
    }

    pub fn get_num(&self, name: &str) -> Option<f64> {
        match self.vars.get(name) {
            Some(Value::Num(v)) => Some(*v),
            _ => None,
        }
    }
}

/// Parse a destructuring target like `(x, y)` or `(x, y, z)` into component variable names.
pub fn parse_tuple_target(raw: &str) -> Option<Vec<String>> {
    let s = raw.trim();
    let inner = s.strip_prefix('(')?.strip_suffix(')')?;
    let parts: Vec<String> = inner
        .split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    if (parts.len() == 2 || parts.len() == 3) && parts.iter().all(|p| is_ident(p)) {
        Some(parts)
    } else {
        None
    }
}

/// Parse a top-level `fn name(a, b) = expr` (or `fn name(a, b) expr`) from Statement words.
pub fn parse_fn_decl(words: &[String]) -> Result<(String, UserFn)> {
    let joined = words.join(" ");
    let lparen = joined
        .find('(')
        .ok_or_else(|| LangError::Expr("fn declaration requires '(params)'".into()))?;
    let name = joined[..lparen].trim().to_string();
    let after_l = &joined[lparen + 1..];
    let rparen = after_l
        .find(')')
        .ok_or_else(|| LangError::Expr("fn declaration missing ')'".into()))?;
    let params_str = after_l[..rparen].trim();
    let params: Vec<String> = if params_str.is_empty() {
        Vec::new()
    } else {
        params_str
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect()
    };
    let mut rhs = after_l[rparen + 1..].trim();
    if let Some(stripped) = rhs.strip_prefix('=') {
        rhs = stripped.trim();
    }
    if rhs.is_empty() {
        return Err(LangError::Expr(format!("fn '{name}' requires a body expression")));
    }
    let body = parse_expr(rhs)?;
    Ok((
        name,
        UserFn {
            params,
            locals: Vec::new(),
            body,
        },
    ))
}

/// Parse a top-level `fn` statement supporting BOTH single-expression form
/// `fn name(a, b) = expr` AND multi-statement block form
/// `fn name(a, b) = { let c = ...; let (x, y) = ...; expr }`.
pub fn parse_fn_stmt(stmt: &Statement) -> Result<(String, UserFn)> {
    if stmt.block.is_none() {
        return parse_fn_decl(&stmt.words);
    }
    let joined = stmt.words.join(" ");
    let lparen = joined
        .find('(')
        .ok_or_else(|| LangError::Expr("fn declaration requires '(params)'".into()))?;
    let name = joined[..lparen].trim().to_string();
    let after_l = &joined[lparen + 1..];
    let rparen = after_l
        .find(')')
        .ok_or_else(|| LangError::Expr("fn declaration missing ')'".into()))?;
    let params_str = after_l[..rparen].trim();
    let params: Vec<String> = if params_str.is_empty() {
        Vec::new()
    } else {
        params_str
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect()
    };
    let block = stmt.block_stmts()?;
    if block.is_empty() {
        return Err(LangError::Expr(format!("fn '{name}' block cannot be empty")));
    }
    let mut locals = Vec::new();
    let mut body: Option<Expr> = None;
    for (idx, s) in block.iter().enumerate() {
        let is_last = idx + 1 == block.len();
        if s.op == "let" {
            let lb = parse_let_binding(s)?;
            let rhs_expr = parse_expr(&lb.rhs_words.join(" "))?;
            if let Some(tparts) = parse_tuple_target(&lb.name) {
                match tparts.as_slice() {
                    [a, b] => locals.push(FnLocalBinding::Tuple2(a.clone(), b.clone(), rhs_expr)),
                    [a, b, c] => locals.push(FnLocalBinding::Tuple3(
                        a.clone(),
                        b.clone(),
                        c.clone(),
                        rhs_expr,
                    )),
                    _ => unreachable!(),
                }
            } else {
                locals.push(FnLocalBinding::Single(lb.name, rhs_expr));
            }
        } else if s.op == "return" {
            let rhs_str = s.words.join(" ");
            body = Some(parse_expr(&rhs_str)?);
            break;
        } else if is_last {
            let expr_str = if s.words.is_empty() {
                s.op.clone()
            } else {
                format!("{} {}", s.op, s.words.join(" "))
            };
            body = Some(parse_expr(&expr_str)?);
        } else {
            return Err(LangError::Syntax {
                line: s.span.line,
                message: format!(
                    "fn '{name}' block statements before the final return expression must be 'let' bindings (got '{}')",
                    s.op
                ),
            });
        }
    }
    let body = body.ok_or_else(|| {
        LangError::Expr(format!(
            "fn '{name}' block must end with a return expression"
        ))
    })?;
    Ok((name, UserFn { params, locals, body }))
}

/// Substitute parameter names with argument expressions inside an AST (used for WGSL inlining).
pub fn substitute_expr(expr: &Expr, bindings: &HashMap<String, Expr>) -> Expr {
    match expr {
        Expr::Num(v) => Expr::Num(*v),
        Expr::Color(c) => Expr::Color(c.clone()),
        Expr::Str(s) => Expr::Str(s.clone()),
        Expr::Ident(id) => bindings.get(id).cloned().unwrap_or_else(|| Expr::Ident(id.clone())),
        Expr::Tuple2(a, b) => Expr::Tuple2(
            Box::new(substitute_expr(a, bindings)),
            Box::new(substitute_expr(b, bindings)),
        ),
        Expr::Tuple3(a, b, c) => Expr::Tuple3(
            Box::new(substitute_expr(a, bindings)),
            Box::new(substitute_expr(b, bindings)),
            Box::new(substitute_expr(c, bindings)),
        ),
        Expr::Field(base, f) => Expr::Field(Box::new(substitute_expr(base, bindings)), f.clone()),
        Expr::Index(base, idx) => Expr::Index(
            Box::new(substitute_expr(base, bindings)),
            Box::new(substitute_expr(idx, bindings)),
        ),
        Expr::MethodCall(base, m, args) => Expr::MethodCall(
            Box::new(substitute_expr(base, bindings)),
            m.clone(),
            args.iter().map(|a| substitute_expr(a, bindings)).collect(),
        ),
        Expr::KwArg(k, v) => Expr::KwArg(k.clone(), Box::new(substitute_expr(v, bindings))),
        Expr::Unary(op, inner) => Expr::Unary(*op, Box::new(substitute_expr(inner, bindings))),
        Expr::Binary(op, l, r) => Expr::Binary(
            *op,
            Box::new(substitute_expr(l, bindings)),
            Box::new(substitute_expr(r, bindings)),
        ),
        Expr::Call(name, args) => Expr::Call(
            name.clone(),
            args.iter().map(|a| substitute_expr(a, bindings)).collect(),
        ),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Color(String),
    Str(String),
    Ident(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    Percent,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Dot,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
}

fn tokenize_expr(input: &str) -> Result<Vec<Tok>> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\\' && i + 1 < bytes.len() {
                    let next = bytes[i + 1] as char;
                    match next {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        '"' => s.push('"'),
                        '\\' => s.push('\\'),
                        other => s.push(other),
                    }
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                let ch = input[i..].chars().next().unwrap();
                s.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(LangError::Expr(format!(
                    "unterminated string literal in expression '{input}'"
                )));
            }
            out.push(Tok::Str(s));
            continue;
        }
        if b == b'#' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            let hex = &input[start..i];
            if hex.len() != 4 && hex.len() != 7 && hex.len() != 9 {
                return Err(LangError::Expr(format!("invalid hex color '{hex}'")));
            }
            out.push(Tok::Color(hex.to_string()));
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let save = i;
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                let exp_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exp_start {
                    i = save;
                }
            }
            let num_end = i;
            let raw: f64 = input[start..num_end]
                .parse()
                .map_err(|_| LangError::Expr(format!("invalid number '{}'", &input[start..num_end])))?;
            // Optional physical unit suffix
            let unit_start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let unit = &input[unit_start..i];
            let scaled = match unit {
                "" | "m" | "s" | "deg" => raw,
                "cm" => raw * 0.01,
                "mm" => raw * 0.001,
                "km" => raw * 1000.0,
                "ms" => raw * 0.001,
                "rad" => raw.to_degrees(),
                _ => {
                    return Err(LangError::Expr(format!(
                        "unknown unit suffix '{unit}' on literal '{}'",
                        &input[start..i]
                    )))
                }
            };
            out.push(Tok::Num(scaled));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(input[start..i].to_string()));
            continue;
        }
        let two = if i + 1 < bytes.len() { &input[i..i + 2] } else { "" };
        match two {
            "**" => {
                out.push(Tok::StarStar);
                i += 2;
                continue;
            }
            "==" => {
                out.push(Tok::EqEq);
                i += 2;
                continue;
            }
            "!=" => {
                out.push(Tok::BangEq);
                i += 2;
                continue;
            }
            "<=" => {
                out.push(Tok::Le);
                i += 2;
                continue;
            }
            ">=" => {
                out.push(Tok::Ge);
                i += 2;
                continue;
            }
            "&&" => {
                out.push(Tok::AndAnd);
                i += 2;
                continue;
            }
            "||" => {
                out.push(Tok::OrOr);
                i += 2;
                continue;
            }
            _ => {}
        }
        match b {
            b'+' => out.push(Tok::Plus),
            b'-' => out.push(Tok::Minus),
            b'*' => out.push(Tok::Star),
            b'/' => out.push(Tok::Slash),
            b'%' => out.push(Tok::Percent),
            b'(' => out.push(Tok::LParen),
            b')' => out.push(Tok::RParen),
            b'[' => out.push(Tok::LBracket),
            b']' => out.push(Tok::RBracket),
            b',' => out.push(Tok::Comma),
            b'.' => out.push(Tok::Dot),
            b'=' => out.push(Tok::Eq),
            b'<' => out.push(Tok::Lt),
            b'>' => out.push(Tok::Gt),
            b'!' => out.push(Tok::Bang),
            _ => {
                return Err(LangError::Expr(format!(
                    "unexpected character '{}' in expression '{input}'",
                    b as char
                )))
            }
        }
        i += 1;
    }
    Ok(out)
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl ExprParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek2(&self) -> Option<&Tok> {
        self.toks.get(self.pos + 1)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_call_args(&mut self, callee: &str) -> Result<Vec<Expr>> {
        let mut args = Vec::new();
        if !matches!(self.peek(), Some(Tok::RParen)) {
            loop {
                if let (Some(Tok::Ident(_)), Some(Tok::Eq)) = (self.peek(), self.peek2()) {
                    let key = match self.next() {
                        Some(Tok::Ident(k)) => k,
                        _ => unreachable!(),
                    };
                    self.next(); // consume '='
                    let val = self.parse_or()?;
                    args.push(Expr::KwArg(key, Box::new(val)));
                } else {
                    args.push(self.parse_or()?);
                }
                if matches!(self.peek(), Some(Tok::Comma)) {
                    self.next();
                    if matches!(self.peek(), Some(Tok::RParen)) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        if !matches!(self.next(), Some(Tok::RParen)) {
            return Err(LangError::Expr(format!("unclosed '(' in call to {callee}")));
        }
        Ok(args)
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(Tok::OrOr)) {
            self.next();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        while matches!(self.peek(), Some(Tok::AndAnd)) {
            self.next();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(Tok::EqEq) => BinOp::Eq,
                Some(Tok::BangEq) => BinOp::Ne,
                Some(Tok::Lt) => BinOp::Lt,
                Some(Tok::Le) => BinOp::Le,
                Some(Tok::Gt) => BinOp::Gt,
                Some(Tok::Ge) => BinOp::Ge,
                _ => break,
            };
            self.next();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => BinOp::Add,
                Some(Tok::Minus) => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => BinOp::Mul,
                Some(Tok::Slash) => BinOp::Div,
                Some(Tok::Percent) => BinOp::Rem,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::Neg, Box::new(self.parse_unary()?)))
            }
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Tok::Bang) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::Not, Box::new(self.parse_unary()?)))
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<Expr> {
        let lhs = self.parse_postfix()?;
        if matches!(self.peek(), Some(Tok::StarStar)) {
            self.next();
            let rhs = self.parse_unary()?;
            return Ok(Expr::Binary(BinOp::Pow, Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Tok::Dot) => {
                    self.next();
                    match self.next() {
                        Some(Tok::Ident(field)) => {
                            if matches!(self.peek(), Some(Tok::LParen)) {
                                self.next();
                                let args = self.parse_call_args(&field)?;
                                expr = Expr::MethodCall(Box::new(expr), field, args);
                            } else {
                                expr = Expr::Field(Box::new(expr), field);
                            }
                        }
                        _ => return Err(LangError::Expr("expected field name after '.'".into())),
                    }
                }
                Some(Tok::LBracket) => {
                    self.next();
                    let idx = self.parse_or()?;
                    if !matches!(self.next(), Some(Tok::RBracket)) {
                        return Err(LangError::Expr("expected ']' after index expression".into()));
                    }
                    expr = Expr::Index(Box::new(expr), Box::new(idx));
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Expr::Num(v)),
            Some(Tok::Color(c)) => Ok(Expr::Color(c)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let args = self.parse_call_args(&name)?;
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            Some(Tok::LParen) => {
                let first = self.parse_or()?;
                if matches!(self.peek(), Some(Tok::Comma)) {
                    self.next();
                    let second = self.parse_or()?;
                    if matches!(self.peek(), Some(Tok::Comma)) {
                        self.next();
                        let third = self.parse_or()?;
                        if !matches!(self.next(), Some(Tok::RParen)) {
                            return Err(LangError::Expr("expected ')' after vector literal".into()));
                        }
                        Ok(Expr::Tuple3(
                            Box::new(first),
                            Box::new(second),
                            Box::new(third),
                        ))
                    } else {
                        if !matches!(self.next(), Some(Tok::RParen)) {
                            return Err(LangError::Expr("expected ')' after 2-tuple literal".into()));
                        }
                        Ok(Expr::Tuple2(Box::new(first), Box::new(second)))
                    }
                } else {
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err(LangError::Expr("expected ')'".into()));
                    }
                    Ok(first)
                }
            }
            other => Err(LangError::Expr(format!("unexpected token {other:?}"))),
        }
    }
}

pub fn parse_expr(input: &str) -> Result<Expr> {
    let toks = tokenize_expr(input)?;
    if toks.is_empty() {
        return Err(LangError::Expr("empty expression".into()));
    }
    let mut parser = ExprParser { toks, pos: 0 };
    let expr = parser.parse_or()?;
    if parser.pos != parser.toks.len() {
        return Err(LangError::Expr(format!(
            "trailing tokens in expression '{input}'"
        )));
    }
    Ok(expr)
}

pub fn hash3(x: f64, y: f64, z: f64) -> f64 {
    let mut qx = (x * 0.1031).fract();
    let mut qy = (y * 0.1030).fract();
    let mut qz = (z * 0.0973).fract();
    if qx < 0.0 { qx += 1.0; }
    if qy < 0.0 { qy += 1.0; }
    if qz < 0.0 { qz += 1.0; }
    let d = qx * (qy + 33.33) + qy * (qx + 33.33) + qz * (qz + 33.33);
    qx += d;
    qy += d;
    qz += d;
    ((qx + qy) * qz).fract().abs()
}

pub fn value_noise3(x: f64, y: f64, z: f64) -> f64 {
    let ix = x.floor();
    let iy = y.floor();
    let iz = z.floor();
    let fx = x - ix;
    let fy = y - iy;
    let fz = z - iz;
    let tx = fx * fx * (3.0 - 2.0 * fx);
    let ty = fy * fy * (3.0 - 2.0 * fy);
    let tz = fz * fz * (3.0 - 2.0 * fz);
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let n000 = hash3(ix, iy, iz);
    let n100 = hash3(ix + 1.0, iy, iz);
    let n010 = hash3(ix, iy + 1.0, iz);
    let n110 = hash3(ix + 1.0, iy + 1.0, iz);
    let n001 = hash3(ix, iy, iz + 1.0);
    let n101 = hash3(ix + 1.0, iy, iz + 1.0);
    let n011 = hash3(ix, iy + 1.0, iz + 1.0);
    let n111 = hash3(ix + 1.0, iy + 1.0, iz + 1.0);
    let nx00 = mix(n000, n100, tx);
    let nx10 = mix(n010, n110, tx);
    let nx01 = mix(n001, n101, tx);
    let nx11 = mix(n011, n111, tx);
    let nxy0 = mix(nx00, nx10, ty);
    let nxy1 = mix(nx01, nx11, ty);
    mix(nxy0, nxy1, tz)
}

pub fn fbm3(x: f64, y: f64, z: f64) -> f64 {
    0.55 * value_noise3(x, y, z)
        + 0.30 * value_noise3(2.1 * x, 2.1 * y, 2.1 * z)
        + 0.15 * value_noise3(4.3 * x, 4.3 * y, 4.3 * z)
}

pub fn ridged3(x: f64, y: f64, z: f64) -> f64 {
    let f = |a, b, c| 1.0 - (2.0 * value_noise3(a, b, c) - 1.0).abs();
    0.55 * f(x, y, z) + 0.30 * f(2.1 * x, 2.1 * y, 2.1 * z) + 0.15 * f(4.3 * x, 4.3 * y, 4.3 * z)
}

/// Returns `(min_dist, edge_dist, cell_id)` in 3D Worley/Voronoi space.
pub fn voronoi3(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let ix = x.floor();
    let iy = y.floor();
    let iz = z.floor();
    let mut f1 = 1e9_f64;
    let mut f2 = 1e9_f64;
    let mut cell = 0.0;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cx = ix + dx as f64;
                let cy = iy + dy as f64;
                let cz = iz + dz as f64;
                let jx = hash3(cx + 1.1, cy + 2.3, cz + 3.7);
                let jy = hash3(cx + 5.9, cy + 7.1, cz + 11.3);
                let jz = hash3(cx + 13.7, cy + 17.3, cz + 19.1);
                let px = cx + jx - x;
                let py = cy + jy - y;
                let pz = cz + jz - z;
                let d = (px * px + py * py + pz * pz).sqrt();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                    cell = hash3(cx + 31.1, cy + 47.7, cz + 61.3);
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    (f1, (f2 - f1).max(0.0), cell)
}

pub fn eval_expr(expr: &Expr, ctx: &EvalContext) -> Result<Value> {
    let mut locals = Vec::new();
    eval_expr_inner(expr, ctx, &mut locals, 0)
}

/// Evaluate an expression with caller-provided stack-frame local bindings (zero HashMap cloning).
pub fn eval_expr_with_locals<'a>(
    expr: &Expr,
    ctx: &'a EvalContext,
    locals: &mut Vec<(&'a str, Value)>,
) -> Result<Value> {
    eval_expr_inner(expr, ctx, locals, 0)
}

fn eval_expr_inner<'a>(
    expr: &Expr,
    ctx: &'a EvalContext,
    locals: &mut Vec<(&'a str, Value)>,
    depth: usize,
) -> Result<Value> {
    if depth > 16 {
        return Err(LangError::Expr("function recursion depth limit (16) exceeded".into()));
    }
    match expr {
        Expr::Num(v) => Ok(Value::Num(*v)),
        Expr::Color(c) => Ok(Value::Str(c.clone())),
        Expr::Str(s) => Ok(Value::Str(s.clone())),
        Expr::Tuple2(a, b) => {
            let x = eval_expr_inner(a, ctx, locals, depth)?.as_num()?;
            let y = eval_expr_inner(b, ctx, locals, depth)?.as_num()?;
            Ok(Value::Vec2([x, y]))
        }
        Expr::Tuple3(a, b, c) => {
            let x = eval_expr_inner(a, ctx, locals, depth)?.as_num()?;
            let y = eval_expr_inner(b, ctx, locals, depth)?.as_num()?;
            let z = eval_expr_inner(c, ctx, locals, depth)?.as_num()?;
            Ok(Value::Vec3([x, y, z]))
        }
        Expr::Ident(name) => {
            for (k, v) in locals.iter().rev() {
                if *k == name.as_str() {
                    return Ok(v.clone());
                }
            }
            if let Some(v) = ctx.vars.get(name) {
                Ok(v.clone())
            } else if name == "pi" || name == "PI" {
                Ok(Value::Num(std::f64::consts::PI))
            } else if name == "tau" || name == "TAU" {
                Ok(Value::Num(std::f64::consts::TAU))
            } else if name == "true" {
                Ok(Value::Num(1.0))
            } else if name == "false" {
                Ok(Value::Num(0.0))
            } else {
                Err(LangError::Expr(format!("unknown variable '{name}'")))
            }
        }
        Expr::Field(base, field) => {
            if let Expr::Call(name, args) = base.as_ref() {
                if name == "voronoi" && args.len() == 3 {
                    let x = eval_expr_inner(&args[0], ctx, locals, depth)?.as_num()?;
                    let y = eval_expr_inner(&args[1], ctx, locals, depth)?.as_num()?;
                    let z = eval_expr_inner(&args[2], ctx, locals, depth)?.as_num()?;
                    let (dist, edge, cell) = voronoi3(x, y, z);
                    return match field.as_str() {
                        "dist" => Ok(Value::Num(dist)),
                        "edge" => Ok(Value::Num(edge)),
                        "cell" => Ok(Value::Num(cell)),
                        _ => Err(LangError::Expr(format!("unknown voronoi field '.{field}'"))),
                    };
                }
            }
            match eval_expr_inner(base, ctx, locals, depth) {
                Ok(Value::Vec3(v)) => match field.as_str() {
                    "x" | "r" => Ok(Value::Num(v[0])),
                    "y" | "g" => Ok(Value::Num(v[1])),
                    "z" | "b" => Ok(Value::Num(v[2])),
                    _ => Err(LangError::Expr(format!("unknown vec3 field '.{field}'"))),
                },
                Ok(Value::Vec2(v)) => match field.as_str() {
                    "x" | "u" => Ok(Value::Num(v[0])),
                    "y" | "v" => Ok(Value::Num(v[1])),
                    _ => Err(LangError::Expr(format!("unknown vec2 field '.{field}'"))),
                },
                _ => Err(LangError::Expr(format!("unsupported field access '.{field}'"))),
            }
        }
        Expr::Index(base, idx) => {
            let i = eval_expr_inner(idx, ctx, locals, depth)?.as_num()?.floor() as isize;
            match eval_expr_inner(base, ctx, locals, depth)? {
                Value::Vec2(v) => {
                    if (0..2).contains(&i) {
                        Ok(Value::Num(v[i as usize]))
                    } else {
                        Err(LangError::Expr(format!("vec2 index {i} out of bounds (0..2)")))
                    }
                }
                Value::Vec3(v) => {
                    if (0..3).contains(&i) {
                        Ok(Value::Num(v[i as usize]))
                    } else {
                        Err(LangError::Expr(format!("vec3 index {i} out of bounds (0..3)")))
                    }
                }
                _ => Err(LangError::Expr(
                    "indexing '[...]' is only supported on handle lists, indexed ports, or vectors".into(),
                )),
            }
        }
        Expr::MethodCall(_, method, _) => Err(LangError::Expr(format!(
            "unsupported method call '.{method}(...)' in pure scalar expression"
        ))),
        Expr::KwArg(k, _) => Err(LangError::Expr(format!(
            "unexpected keyword argument '{k}=...' outside material/template call"
        ))),
        Expr::Unary(op, inner) => {
            let val = eval_expr_inner(inner, ctx, locals, depth)?;
            match (op, val) {
                (UnaryOp::Neg, Value::Num(v)) => Ok(Value::Num(-v)),
                (UnaryOp::Neg, Value::Vec2(v)) => Ok(Value::Vec2([-v[0], -v[1]])),
                (UnaryOp::Neg, Value::Vec3(v)) => Ok(Value::Vec3([-v[0], -v[1], -v[2]])),
                (UnaryOp::Not, Value::Num(v)) => Ok(Value::Num(if v == 0.0 { 1.0 } else { 0.0 })),
                _ => Err(LangError::Expr("invalid unary operand type".into())),
            }
        }
        Expr::Binary(op, l, r) => {
            if matches!(op, BinOp::And) {
                let lv = eval_expr_inner(l, ctx, locals, depth)?.as_num()?;
                if lv == 0.0 {
                    return Ok(Value::Num(0.0));
                }
                let rv = eval_expr_inner(r, ctx, locals, depth)?.as_num()?;
                return Ok(Value::Num(if rv != 0.0 { 1.0 } else { 0.0 }));
            }
            if matches!(op, BinOp::Or) {
                let lv = eval_expr_inner(l, ctx, locals, depth)?.as_num()?;
                if lv != 0.0 {
                    return Ok(Value::Num(1.0));
                }
                let rv = eval_expr_inner(r, ctx, locals, depth)?.as_num()?;
                return Ok(Value::Num(if rv != 0.0 { 1.0 } else { 0.0 }));
            }
            let lv = eval_expr_inner(l, ctx, locals, depth)?;
            let rv = eval_expr_inner(r, ctx, locals, depth)?;
            if let (Value::Str(a), Value::Str(b)) = (&lv, &rv) {
                return match op {
                    BinOp::Eq => Ok(Value::Num(if a == b { 1.0 } else { 0.0 })),
                    BinOp::Ne => Ok(Value::Num(if a != b { 1.0 } else { 0.0 })),
                    _ => Err(LangError::Expr("unsupported string binary operation".into())),
                };
            }
            if matches!((&lv, &rv), (Value::Vec2(_), _) | (_, Value::Vec2(_))) {
                let res = match (op, lv, rv) {
                    (BinOp::Add, Value::Vec2(a), Value::Vec2(b)) => [a[0] + b[0], a[1] + b[1]],
                    (BinOp::Sub, Value::Vec2(a), Value::Vec2(b)) => [a[0] - b[0], a[1] - b[1]],
                    (BinOp::Mul, Value::Vec2(a), Value::Num(s))
                    | (BinOp::Mul, Value::Num(s), Value::Vec2(a)) => [a[0] * s, a[1] * s],
                    (BinOp::Div, Value::Vec2(a), Value::Num(s)) => {
                        if s == 0.0 {
                            return Err(LangError::Expr("division by zero".into()));
                        }
                        [a[0] / s, a[1] / s]
                    }
                    _ => {
                        return Err(LangError::Expr(
                            "unsupported vec2 binary operation".into(),
                        ))
                    }
                };
                if !res.iter().all(|c| c.is_finite()) {
                    return Err(LangError::Expr("non-finite vec2 arithmetic result".into()));
                }
                return Ok(Value::Vec2(res));
            }
            if matches!((&lv, &rv), (Value::Vec3(_), _) | (_, Value::Vec3(_))) {
                let res = match (op, lv, rv) {
                    (BinOp::Add, Value::Vec3(a), Value::Vec3(b)) => {
                        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
                    }
                    (BinOp::Sub, Value::Vec3(a), Value::Vec3(b)) => {
                        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
                    }
                    (BinOp::Mul, Value::Vec3(a), Value::Num(s))
                    | (BinOp::Mul, Value::Num(s), Value::Vec3(a)) => [a[0] * s, a[1] * s, a[2] * s],
                    (BinOp::Div, Value::Vec3(a), Value::Num(s)) => {
                        if s == 0.0 {
                            return Err(LangError::Expr("division by zero".into()));
                        }
                        [a[0] / s, a[1] / s, a[2] / s]
                    }
                    _ => {
                        return Err(LangError::Expr(
                            "unsupported vector binary operation".into(),
                        ))
                    }
                };
                if !res.iter().all(|c| c.is_finite()) {
                    return Err(LangError::Expr("non-finite vector arithmetic result".into()));
                }
                return Ok(Value::Vec3(res));
            }
            let a = lv.as_num()?;
            let b = rv.as_num()?;
            let res = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => {
                    if b == 0.0 {
                        return Err(LangError::Expr("division by zero".into()));
                    }
                    a / b
                }
                BinOp::Rem => {
                    if b == 0.0 {
                        return Err(LangError::Expr("modulo by zero".into()));
                    }
                    a - b * (a / b).floor()
                }
                BinOp::Pow => a.powf(b),
                BinOp::Eq => if (a - b).abs() < 1e-12 { 1.0 } else { 0.0 },
                BinOp::Ne => if (a - b).abs() >= 1e-12 { 1.0 } else { 0.0 },
                BinOp::Lt => if a < b { 1.0 } else { 0.0 },
                BinOp::Le => if a <= b { 1.0 } else { 0.0 },
                BinOp::Gt => if a > b { 1.0 } else { 0.0 },
                BinOp::Ge => if a >= b { 1.0 } else { 0.0 },
                BinOp::And | BinOp::Or => unreachable!(),
            };
            if !res.is_finite() {
                return Err(LangError::Expr("non-finite arithmetic result".into()));
            }
            Ok(Value::Num(res))
        }
        Expr::Call(name, args) => eval_call(name, args, ctx, locals, depth),
    }
}

fn eval_call<'a>(
    name: &str,
    args: &[Expr],
    ctx: &'a EvalContext,
    locals: &mut Vec<(&'a str, Value)>,
    depth: usize,
) -> Result<Value> {
    if name == "choose" && args.len() == 3 {
        let cond = eval_expr_inner(&args[0], ctx, locals, depth)?.as_num()?;
        return eval_expr_inner(
            if cond != 0.0 { &args[1] } else { &args[2] },
            ctx,
            locals,
            depth,
        );
    }
    if name == "pick" && args.len() >= 2 {
        let idx = eval_expr_inner(&args[0], ctx, locals, depth)?.as_num()?.floor() as isize;
        let choices = &args[1..];
        let k = idx.rem_euclid(choices.len() as isize) as usize;
        return eval_expr_inner(&choices[k], ctx, locals, depth);
    }
    if name == "vec2" && args.len() == 2 {
        let x = eval_expr_inner(&args[0], ctx, locals, depth)?.as_num()?;
        let y = eval_expr_inner(&args[1], ctx, locals, depth)?.as_num()?;
        return Ok(Value::Vec2([x, y]));
    }
    if name == "vec3" && args.len() == 3 {
        let x = eval_expr_inner(&args[0], ctx, locals, depth)?.as_num()?;
        let y = eval_expr_inner(&args[1], ctx, locals, depth)?.as_num()?;
        let z = eval_expr_inner(&args[2], ctx, locals, depth)?.as_num()?;
        return Ok(Value::Vec3([x, y, z]));
    }
    if name == "normalize" && args.len() == 1 {
        return match eval_expr_inner(&args[0], ctx, locals, depth)? {
            Value::Vec3(v) => {
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if len < 1e-12 {
                    Ok(Value::Vec3([0.0, 1.0, 0.0]))
                } else {
                    Ok(Value::Vec3([v[0] / len, v[1] / len, v[2] / len]))
                }
            }
            Value::Vec2(v) => {
                let len = (v[0] * v[0] + v[1] * v[1]).sqrt();
                if len < 1e-12 {
                    Ok(Value::Vec2([1.0, 0.0]))
                } else {
                    Ok(Value::Vec2([v[0] / len, v[1] / len]))
                }
            }
            other => Err(LangError::Expr(format!(
                "normalize() expects vec2 or vec3, got {other:?}"
            ))),
        };
    }
    if name == "length" && args.len() == 1 {
        return match eval_expr_inner(&args[0], ctx, locals, depth)? {
            Value::Vec3(v) => Ok(Value::Num((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())),
            Value::Vec2(v) => Ok(Value::Num((v[0] * v[0] + v[1] * v[1]).sqrt())),
            other => Err(LangError::Expr(format!(
                "length() expects vec2 or vec3, got {other:?}"
            ))),
        };
    }
    if name == "dot" && args.len() == 2 {
        let a = eval_expr_inner(&args[0], ctx, locals, depth)?;
        let b = eval_expr_inner(&args[1], ctx, locals, depth)?;
        return match (a, b) {
            (Value::Vec3(a), Value::Vec3(b)) => {
                Ok(Value::Num(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
            }
            (Value::Vec2(a), Value::Vec2(b)) => Ok(Value::Num(a[0] * b[0] + a[1] * b[1])),
            _ => Err(LangError::Expr(
                "dot() expects two matching vec2 or vec3 arguments".into(),
            )),
        };
    }
    if name == "cross" && args.len() == 2 {
        let a = eval_expr_inner(&args[0], ctx, locals, depth)?.as_vec3()?;
        let b = eval_expr_inner(&args[1], ctx, locals, depth)?.as_vec3()?;
        return Ok(Value::Vec3([
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]));
    }
    // Check user-defined pure functions first: strict call-by-value on a zero-clone local frame stack
    if let Some(ufn) = ctx.fns.get(name) {
        if args.len() != ufn.params.len() {
            return Err(LangError::Expr(format!(
                "fn '{name}' expects {} arguments, got {}",
                ufn.params.len(),
                args.len()
            )));
        }
        // Evaluate arguments ONCE in caller scope before pushing callee frame
        let mut evaluated_args = Vec::with_capacity(args.len());
        for a in args {
            evaluated_args.push(eval_expr_inner(a, ctx, locals, depth)?);
        }
        let frame_base = locals.len();
        for (p, v) in ufn.params.iter().zip(evaluated_args.into_iter()) {
            locals.push((p.as_str(), v));
        }
        let mut res = Ok(Value::Num(0.0));
        let mut locals_ok = true;
        for lb in &ufn.locals {
            match lb {
                FnLocalBinding::Single(lname, lexpr) => {
                    match eval_expr_inner(lexpr, ctx, locals, depth + 1) {
                        Ok(v) => locals.push((lname.as_str(), v)),
                        Err(e) => {
                            res = Err(e);
                            locals_ok = false;
                            break;
                        }
                    }
                }
                FnLocalBinding::Tuple2(a, b, lexpr) => {
                    match eval_expr_inner(lexpr, ctx, locals, depth + 1)
                        .and_then(|v| v.as_vec2())
                    {
                        Ok([vx, vy]) => {
                            locals.push((a.as_str(), Value::Num(vx)));
                            locals.push((b.as_str(), Value::Num(vy)));
                        }
                        Err(e) => {
                            res = Err(e);
                            locals_ok = false;
                            break;
                        }
                    }
                }
                FnLocalBinding::Tuple3(a, b, c, lexpr) => {
                    match eval_expr_inner(lexpr, ctx, locals, depth + 1)
                        .and_then(|v| v.as_vec3())
                    {
                        Ok([vx, vy, vz]) => {
                            locals.push((a.as_str(), Value::Num(vx)));
                            locals.push((b.as_str(), Value::Num(vy)));
                            locals.push((c.as_str(), Value::Num(vz)));
                        }
                        Err(e) => {
                            res = Err(e);
                            locals_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if locals_ok {
            res = eval_expr_inner(&ufn.body, ctx, locals, depth + 1);
        }
        locals.truncate(frame_base);
        return res;
    }

    let mut nums = [0.0f64; 6];
    if args.len() > nums.len() {
        return Err(LangError::Expr(format!(
            "unknown function '{name}' or wrong arity ({})",
            args.len()
        )));
    }
    for (idx, a) in args.iter().enumerate() {
        nums[idx] = eval_expr_inner(a, ctx, locals, depth)?.as_num()?;
    }
    let val = match (name, &nums[..args.len()]) {
        ("sin" | "sind", [x]) => x.to_radians().sin(),
        ("cos" | "cosd", [x]) => x.to_radians().cos(),
        ("tan" | "tand", [x]) => x.to_radians().tan(),
        ("sinr", [x]) => x.sin(),
        ("cosr", [x]) => x.cos(),
        ("tanr", [x]) => x.tan(),
        ("asin", [x]) => x.clamp(-1.0, 1.0).asin().to_degrees(),
        ("acos", [x]) => x.clamp(-1.0, 1.0).acos().to_degrees(),
        ("atan", [x]) => x.atan().to_degrees(),
        ("atan2", [y, x]) => y.atan2(*x).to_degrees(),
        ("sqrt", [x]) => {
            if *x < 0.0 {
                return Err(LangError::Expr("sqrt of negative number".into()));
            }
            x.sqrt()
        }
        ("hypot", [a, b]) => (a * a + b * b).sqrt(),
        ("hypot3", [a, b, c]) => (a * a + b * b + c * c).sqrt(),
        ("abs", [x]) => x.abs(),
        ("sign", [x]) => if *x > 0.0 { 1.0 } else if *x < 0.0 { -1.0 } else { 0.0 },
        ("floor", [x]) => x.floor(),
        ("ceil", [x]) => x.ceil(),
        ("round", [x]) => x.round(),
        ("fract", [x]) => x - x.floor(),
        ("exp", [x]) => x.exp(),
        ("ln" | "log", [x]) => x.ln(),
        ("saturate", [x]) => x.clamp(0.0, 1.0),
        ("min", [a, b]) => a.min(*b),
        ("max", [a, b]) => a.max(*b),
        ("pow", [a, b]) => a.powf(*b),
        ("mod", [a, b]) => {
            if *b == 0.0 {
                return Err(LangError::Expr("mod by zero".into()));
            }
            a - b * (a / b).floor()
        }
        ("mix" | "lerp", [a, b, t]) => a + (b - a) * t,
        ("clamp", [x, lo, hi]) => x.clamp(*lo, *hi),
        ("step", [edge, x]) => if *x < *edge { 0.0 } else { 1.0 },
        ("smooth", [lo, hi, x]) => {
            let diff = hi - lo;
            if diff.abs() < 1e-12 {
                if *x < *lo { 0.0 } else { 1.0 }
            } else {
                let t = ((x - lo) / diff).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            }
        }
        ("smoother", [lo, hi, x]) => {
            let diff = hi - lo;
            if diff.abs() < 1e-12 {
                if *x < *lo { 0.0 } else { 1.0 }
            } else {
                let t = ((x - lo) / diff).clamp(0.0, 1.0);
                t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
            }
        }
        ("remap", [x, a, b, c, d]) => {
            let den = if (b - a).abs() < 1e-12 { 1e-12 } else { b - a };
            c + (d - c) * ((x - a) / den)
        }
        ("rand", [seed]) => ((seed * 12.9898 + 1.7).sin() * 43758.5453).fract().abs(),
        ("noise", [x, y, z]) => value_noise3(*x, *y, *z),
        ("fbm", [x, y, z]) => fbm3(*x, *y, *z),
        ("ridged", [x, y, z]) => ridged3(*x, *y, *z),
        ("voronoi", [x, y, z]) => voronoi3(*x, *y, *z).0,
        ("voronoi_edge", [x, y, z]) => voronoi3(*x, *y, *z).1,
        ("voronoi_cell", [x, y, z]) => voronoi3(*x, *y, *z).2,
        _ => {
            return Err(LangError::Expr(format!(
                "unknown function '{name}' or wrong arity ({})",
                args.len()
            )))
        }
    };
    if !val.is_finite() {
        return Err(LangError::Expr(format!("non-finite result in {name}()")));
    }
    Ok(Value::Num(val))
}
