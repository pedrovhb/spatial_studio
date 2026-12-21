use serde::{Deserialize, Serialize};

use crate::{LangError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    pub statements: Vec<Statement>,
    pub open_brace: usize,
    pub close_brace: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Statement {
    pub op: String,
    pub words: Vec<String>,
    pub block: Option<Block>,
    pub span: Span,
}

impl Statement {
    /// Split `words` into positional args and `key=value` options (preserving order via Vec).
    pub fn split_fields(&self) -> (Vec<&str>, Vec<(&str, &str)>) {
        let mut args = Vec::new();
        let mut opts = Vec::new();
        for w in &self.words {
            if let Some((k, v)) = split_kv(w) {
                opts.push((k, v));
            } else {
                args.push(w.as_str());
            }
        }
        (args, opts)
    }

    pub fn block_stmts(&self) -> Result<&[Statement]> {
        self.block
            .as_ref()
            .map(|b| b.statements.as_slice())
            .ok_or_else(|| LangError::Syntax {
                line: self.span.line,
                message: format!("expected '{{ ... }}' block for '{}'", self.op),
            })
    }
}

fn split_kv(word: &str) -> Option<(&str, &str)> {
    // Only treat as key=value if there is an '=' outside quotes/parens/brackets and the left side is a valid identifier.
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let bytes = word.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b'"' => break,
            b'=' if paren_depth == 0 && bracket_depth == 0 => {
                // Avoid ==, !=, <=, >=
                if i == 0 {
                    return None;
                }
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    return None;
                }
                if matches!(bytes[i - 1], b'!' | b'<' | b'>' | b'=') {
                    return None;
                }
                let key = &word[..i];
                if is_ident(key) {
                    return Some((key, &word[i + 1..]));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

pub fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopLevel {
    pub kind: String, // "tex" | "mat" | "def" | "scene"
    pub name: String,
    pub stmt: Statement,
    pub source: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum RawTok {
    Word(String, usize, usize, usize),
    LBrace(usize, usize),
    RBrace(usize, usize),
    Sep(usize, usize),
}

fn lex_with_base_line(src: &str, base_line: usize) -> Result<Vec<RawTok>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut line = base_line.max(1);
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        // Backslash line continuation: `\` followed by optional horizontal whitespace and `\n`
        if b == b'\\' {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\n' {
                line += 1;
                i = j + 1;
                continue;
            }
        }
        if b == b'\n' {
            out.push(RawTok::Sep(i, line));
            line += 1;
            i += 1;
            continue;
        }
        if b == b';' {
            out.push(RawTok::Sep(i, line));
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'{' {
            out.push(RawTok::LBrace(i, line));
            i += 1;
            continue;
        }
        if b == b'}' {
            out.push(RawTok::RBrace(i, line));
            i += 1;
            continue;
        }
        // Read a word token, keeping (...), [...], and "..." intact across newlines
        let start = i;
        let start_line = line;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut in_str = false;
        let mut word_buf = String::new();
        while i < bytes.len() {
            let c = bytes[i];
            if in_str {
                if c == b'\\' && i + 1 < bytes.len() {
                    word_buf.push('\\');
                    word_buf.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    in_str = false;
                }
                if c == b'\n' {
                    return Err(LangError::Syntax {
                        line,
                        message: "unterminated string literal".into(),
                    });
                }
                word_buf.push(c as char);
                i += 1;
                continue;
            }
            // Stop before a trailing line-continuation backslash when outside parens/brackets
            if paren_depth == 0 && bracket_depth == 0 && c == b'\\' {
                let mut j = i + 1;
                while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\n' {
                    break;
                }
            }
            match c {
                b'"' => {
                    in_str = true;
                    word_buf.push('"');
                    i += 1;
                }
                b'(' => {
                    paren_depth += 1;
                    word_buf.push('(');
                    i += 1;
                }
                b')' => {
                    if paren_depth == 0 {
                        return Err(LangError::Syntax {
                            line,
                            message: "unmatched ')'".into(),
                        });
                    }
                    paren_depth -= 1;
                    word_buf.push(')');
                    i += 1;
                }
                b'[' => {
                    bracket_depth += 1;
                    word_buf.push('[');
                    i += 1;
                }
                b']' => {
                    if bracket_depth == 0 {
                        return Err(LangError::Syntax {
                            line,
                            message: "unmatched ']'".into(),
                        });
                    }
                    bracket_depth -= 1;
                    word_buf.push(']');
                    i += 1;
                }
                b' ' | b'\t' | b'\r' | b'\n' | b';' | b'{' | b'}'
                    if paren_depth == 0 && bracket_depth == 0 =>
                {
                    break
                }
                b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                    if paren_depth == 0 && bracket_depth == 0 {
                        break;
                    }
                    // Strip inline `//` comments inside multiline parenthesized/bracketed expressions
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                }
                b'\\' if paren_depth > 0 || bracket_depth > 0 => {
                    let mut j = i + 1;
                    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'\n' {
                        line += 1;
                        i = j + 1;
                        word_buf.push(' ');
                    } else {
                        word_buf.push('\\');
                        i += 1;
                    }
                }
                b'\n' => {
                    line += 1;
                    word_buf.push(' ');
                    i += 1;
                }
                b'\r' => {
                    i += 1;
                }
                _ => {
                    let ch = src[i..].chars().next().unwrap();
                    word_buf.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
        if in_str || paren_depth > 0 || bracket_depth > 0 {
            return Err(LangError::Syntax {
                line: start_line,
                message: "unclosed string, parenthesis, or bracket".into(),
            });
        }
        out.push(RawTok::Word(word_buf, start, i, start_line));
    }
    Ok(out)
}

fn parse_seq(toks: &[RawTok], pos: &mut usize, stop_rbrace: bool) -> Result<Vec<Statement>> {
    let mut stmts = Vec::new();
    while *pos < toks.len() {
        match &toks[*pos] {
            RawTok::Sep(_, _) => {
                *pos += 1;
            }
            RawTok::RBrace(_, line) => {
                if stop_rbrace {
                    return Ok(stmts);
                }
                return Err(LangError::Syntax {
                    line: *line,
                    message: "unexpected '}'".into(),
                });
            }
            RawTok::LBrace(_, line) => {
                return Err(LangError::Syntax {
                    line: *line,
                    message: "unexpected '{' without statement header".into(),
                });
            }
            RawTok::Word(op, start, mut end, line) => {
                let op = op.clone();
                let start = *start;
                let line = *line;
                *pos += 1;
                let mut words = Vec::new();
                let mut block = None;
                while *pos < toks.len() {
                    match &toks[*pos] {
                        RawTok::Word(w, _, w_end, _) => {
                            words.push(w.clone());
                            end = *w_end;
                            *pos += 1;
                        }
                        RawTok::LBrace(open_brace, b_line) => {
                            let open_brace = *open_brace;
                            let b_line = *b_line;
                            *pos += 1;
                            let inner = parse_seq(toks, pos, true)?;
                            let close_brace = match toks.get(*pos) {
                                Some(RawTok::RBrace(cb, _)) => {
                                    *pos += 1;
                                    *cb
                                }
                                _ => {
                                    return Err(LangError::Syntax {
                                        line: b_line,
                                        message: format!("unclosed '{{' for '{op}'"),
                                    });
                                }
                            };
                            end = close_brace + 1;
                            block = Some(Block {
                                statements: inner,
                                open_brace,
                                close_brace,
                            });
                            break;
                        }
                        RawTok::Sep(_, _) => {
                            *pos += 1;
                            break;
                        }
                        RawTok::RBrace(_, _) => {
                            break;
                        }
                    }
                }
                stmts.push(Statement {
                    op,
                    words,
                    block,
                    span: Span { start, end, line },
                });
            }
        }
    }
    Ok(stmts)
}

pub fn parse_statements(src: &str) -> Result<Vec<Statement>> {
    parse_statements_with_line_offset(src, 1)
}

pub fn parse_statements_with_line_offset(src: &str, base_line: usize) -> Result<Vec<Statement>> {
    let toks = lex_with_base_line(src, base_line)?;
    let mut pos = 0;
    parse_seq(&toks, &mut pos, false)
}

pub fn parse_program(src: &str) -> Result<Vec<TopLevel>> {
    parse_program_with_line_offset(src, 1)
}

pub fn parse_program_with_line_offset(src: &str, base_line: usize) -> Result<Vec<TopLevel>> {
    let stmts = parse_statements_with_line_offset(src, base_line)?;
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let (kind, name) = match stmt.op.as_str() {
            "scene" => {
                if stmt.block.is_none()
                    || !(stmt.words.is_empty()
                        || stmt.words.len() == 1
                        || (stmt.words.len() == 3 && stmt.words[1] == "extends"))
                {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: "scene requires an optional name (and optional 'extends <parent>') and a '{ ... }' block".into(),
                    });
                }
                let sname = if let Some(n) = stmt.words.first() {
                    if !is_ident(n) {
                        return Err(LangError::Syntax {
                            line: stmt.span.line,
                            message: format!("invalid scene name '{n}'"),
                        });
                    }
                    if stmt.words.len() == 3 && !is_ident(&stmt.words[2]) {
                        return Err(LangError::Syntax {
                            line: stmt.span.line,
                            message: format!("invalid parent scene name '{}'", stmt.words[2]),
                        });
                    }
                    n.clone()
                } else {
                    "scene".to_string()
                };
                ("scene".to_string(), sname)
            }
            "mat" | "def" | "tex" | "image" => {
                let first = stmt.words.first().cloned().ok_or_else(|| LangError::Syntax {
                    line: stmt.span.line,
                    message: format!("'{}' requires a name", stmt.op),
                })?;
                let name = if stmt.op == "def" || stmt.op == "mat" {
                    first.split('(').next().unwrap_or("").to_string()
                } else {
                    first
                };
                if !is_ident(&name)
                    || matches!(
                        name.as_str(),
                        "scene" | "mat" | "def" | "tex" | "image" | "const" | "let" | "fn" | "verify"
                    )
                {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: format!("invalid top-level name '{name}'"),
                    });
                }
                (stmt.op.clone(), name)
            }
            "verify" => {
                if stmt.block.is_none() {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: "verify requires a '{ ... }' block".into(),
                    });
                }
                ("verify".to_string(), "verify".to_string())
            }
            "const" | "let" => {
                let first = stmt.words.first().ok_or_else(|| LangError::Syntax {
                    line: stmt.span.line,
                    message: format!("'{}' requires a variable name and expression", stmt.op),
                })?;
                let name = first.split('=').next().unwrap_or("").to_string();
                if !is_ident(&name)
                    || matches!(
                        name.as_str(),
                        "scene" | "mat" | "def" | "tex" | "const" | "let" | "fn" | "verify"
                    )
                {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: format!("invalid constant name '{name}'"),
                    });
                }
                ("const".to_string(), name)
            }
            "fn" => {
                let first = stmt.words.first().ok_or_else(|| LangError::Syntax {
                    line: stmt.span.line,
                    message: "fn requires signature: fn name(p1, p2) = expr".into(),
                })?;
                let name = first.split('(').next().unwrap_or("").to_string();
                if !is_ident(&name)
                    || matches!(
                        name.as_str(),
                        "scene" | "mat" | "def" | "tex" | "const" | "let" | "fn" | "verify"
                    )
                {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: format!("invalid function name '{name}'"),
                    });
                }
                ("fn".to_string(), name)
            }
            "rig" => {
                let first_pos = stmt
                    .words
                    .iter()
                    .find(|w| split_kv(w).is_none())
                    .cloned();
                let rname = if let Some(n) = first_pos {
                    if !is_ident(&n) {
                        return Err(LangError::Syntax {
                            line: stmt.span.line,
                            message: format!("invalid rig name '{n}'"),
                        });
                    }
                    n
                } else {
                    if stmt.block.is_none() {
                        return Err(LangError::Syntax {
                            line: stmt.span.line,
                            message: "rig requires a name or '{ ... }' block".into(),
                        });
                    }
                    "rig".to_string()
                };
                ("rig".to_string(), rname)
            }
            "response" => {
                let first = stmt.words.first().ok_or_else(|| LangError::Syntax {
                    line: stmt.span.line,
                    message: "response requires a mode (pbr|toon|cel|hatch|stipple|posterize|ink)".into(),
                })?;
                if !is_response_mode(first) {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: format!(
                            "unknown response mode '{first}'; expected pbr, toon, cel, hatch, stipple, posterize, or ink"
                        ),
                    });
                }
                ("response".to_string(), "response".to_string())
            }
            other => {
                return Err(LangError::Syntax {
                    line: stmt.span.line,
                    message: format!(
                        "top-level statement must be const, let, fn, tex, image, mat, def, rig, response, verify, or scene; got '{other}'"
                    ),
                });
            }
        };
        let slice = src[stmt.span.start..stmt.span.end].trim().to_string();
        out.push(TopLevel {
            kind,
            name,
            stmt,
            source: slice,
        });
    }
    Ok(out)
}

/// Parsed `let name = <rhs...>` or `let name=<rhs...>` binding decomposition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LetBinding {
    pub name: String,
    pub rhs_words: Vec<String>,
    pub block: Option<Block>,
}

fn is_valid_binding_target(s: &str) -> bool {
    if is_ident(s) {
        return true;
    }
    // Tuple destructuring target: `(x, y)` or `(x, y, z)`
    if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let parts: Vec<&str> = inner
            .split(',')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();
        if (parts.len() == 2 || parts.len() == 3) && parts.iter().all(|p| is_ident(p)) {
            return true;
        }
    }
    // Indexed port target: `jack[k]`
    if let Some(lb) = s.find('[') {
        if s.ends_with(']') && lb > 0 && is_ident(&s[..lb]) && lb + 1 < s.len() - 1 {
            return true;
        }
    }
    false
}

fn split_binding_eq(word: &str) -> Option<(&str, &str)> {
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let bytes = word.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b'"' => break,
            b'=' if paren_depth == 0 && bracket_depth == 0 => {
                if i == 0 {
                    return None;
                }
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    return None;
                }
                if matches!(bytes[i - 1], b'!' | b'<' | b'>' | b'=') {
                    return None;
                }
                let lhs = &word[..i];
                if is_valid_binding_target(lhs) {
                    return Some((lhs, &word[i + 1..]));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

/// Decompose a `let` or `port` statement into `(name, rhs_words, block)`.
pub fn parse_let_binding(stmt: &Statement) -> Result<LetBinding> {
    if stmt.words.is_empty() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("'{}' requires a name and '= <value>'", stmt.op),
        });
    }
    let w0 = &stmt.words[0];
    if let Some((k, v)) = split_binding_eq(w0) {
        let mut rhs_words = Vec::new();
        if !v.is_empty() {
            rhs_words.push(v.to_string());
        }
        rhs_words.extend(stmt.words[1..].iter().cloned());
        if rhs_words.is_empty() && stmt.block.is_none() {
            return Err(LangError::Syntax {
                line: stmt.span.line,
                message: format!("'{} {k}' requires a right-hand side", stmt.op),
            });
        }
        return Ok(LetBinding {
            name: k.to_string(),
            rhs_words,
            block: stmt.block.clone(),
        });
    }
    let name = w0.clone();
    if !is_valid_binding_target(&name) {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("invalid binding name '{name}'"),
        });
    }
    if stmt.words.len() < 2 {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("'{} {name}' requires '= <value>'", stmt.op),
        });
    }
    let mut rhs_words = Vec::new();
    if stmt.words[1] == "=" {
        rhs_words.extend(stmt.words[2..].iter().cloned());
    } else if let Some(rest) = stmt.words[1].strip_prefix('=') {
        if !rest.is_empty() {
            rhs_words.push(rest.to_string());
        }
        rhs_words.extend(stmt.words[2..].iter().cloned());
    } else {
        // Also support v1 `let x expr` shorthand without `=`
        rhs_words.extend(stmt.words[1..].iter().cloned());
    }
    if rhs_words.is_empty() && stmt.block.is_none() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("'{} {name}' requires a right-hand side", stmt.op),
        });
    }
    Ok(LetBinding {
        name,
        rhs_words,
        block: stmt.block.clone(),
    })
}

/// Parsed `project(origin, on=target, dir=(dx,dy,dz))` expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectCall {
    pub origin_expr: String,
    pub target_expr: String,
    pub dir_expr: String,
}

/// Split comma-separated arguments respecting nested parentheses, brackets, and strings.
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '(' => paren_depth += 1,
            ')' => paren_depth = paren_depth.saturating_sub(1),
            '[' => bracket_depth += 1,
            ']' => bracket_depth = bracket_depth.saturating_sub(1),
            ',' if paren_depth == 0 && bracket_depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Parse `project(origin, on=target, dir=(dx,dy,dz))` (also accepting `origin=...` or positional `(origin, target, dir)`).
pub fn parse_project_call(input: &str) -> Result<ProjectCall> {
    let s = input.trim();
    let inner = s
        .strip_prefix("project(")
        .and_then(|r| r.strip_suffix(')'))
        .ok_or_else(|| {
            LangError::Expr(format!(
                "expected project(origin, on=target, dir=(dx,dy,dz)), got '{input}'"
            ))
        })?;
    let parts = split_top_level_commas(inner);
    let mut origin: Option<String> = None;
    let mut target: Option<String> = None;
    let mut dir: Option<String> = None;
    let mut positional = Vec::new();
    for part in parts {
        if let Some((k, v)) = split_kv(part) {
            match k {
                "origin" | "from" | "p" => origin = Some(v.trim().to_string()),
                "on" | "target" => target = Some(v.trim().to_string()),
                "dir" => dir = Some(v.trim().to_string()),
                other => {
                    return Err(LangError::Expr(format!(
                        "unknown project() argument '{other}'"
                    )))
                }
            }
        } else {
            positional.push(part.to_string());
        }
    }
    let mut p_iter = positional.into_iter();
    let origin_expr = origin
        .or_else(|| p_iter.next())
        .ok_or_else(|| LangError::Expr("project() missing origin point".into()))?;
    let target_expr = target
        .or_else(|| p_iter.next())
        .ok_or_else(|| LangError::Expr("project() missing on=<target>".into()))?;
    let dir_expr = dir
        .or_else(|| p_iter.next())
        .unwrap_or_else(|| "(0, -1, 0)".to_string());
    Ok(ProjectCall {
        origin_expr,
        target_expr,
        dir_expr,
    })
}

/// Parsed `place <part> [x y z] [rx=... ry=... rz=... s=...]` statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceSpec {
    pub part_expr: String,
    pub pos_words: Vec<String>,
    pub opts: Vec<(String, String)>,
}

pub fn parse_place_words(words: &[String], line: usize) -> Result<PlaceSpec> {
    let mut pos = Vec::new();
    let mut opts = Vec::new();
    for w in words {
        if let Some((k, v)) = split_kv(w) {
            opts.push((k.to_string(), v.to_string()));
        } else {
            pos.push(w.clone());
        }
    }
    if pos.is_empty() {
        return Err(LangError::Syntax {
            line,
            message: "place requires a part name or expression".into(),
        });
    }
    let part_expr = pos.remove(0);
    Ok(PlaceSpec {
        part_expr,
        pos_words: pos,
        opts,
    })
}

/// Parsed `attach <part>.<port> to <target>.<port> [align=oppose|coalign] [spin=deg] [offset=(x,y,z)] [inherit_scale=0|1]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachSpec {
    pub part_port: String,
    pub target_port: String,
    pub opts: Vec<(String, String)>,
}

pub fn parse_attach_words(words: &[String], line: usize) -> Result<AttachSpec> {
    let mut pos = Vec::new();
    let mut opts = Vec::new();
    for w in words {
        if let Some((k, v)) = split_kv(w) {
            opts.push((k.to_string(), v.to_string()));
        } else {
            pos.push(w.clone());
        }
    }
    // Support `<part>.<port> to <target>.<port>` (or `<part>.<port> <target>.<port>`)
    let (part_port, target_port) = if pos.len() >= 3 && pos[1] == "to" {
        (pos[0].clone(), pos[2].clone())
    } else if pos.len() >= 2 && pos[1] != "to" {
        (pos[0].clone(), pos[1].clone())
    } else {
        return Err(LangError::Syntax {
            line,
            message: "attach expects: attach <part>.<port> to <target>.<port> [opts...]".into(),
        });
    };
    Ok(AttachSpec {
        part_port,
        target_port,
        opts,
    })
}

/// Parsed `span <kind> <mat> from <frame_a> to <frame_b> [r=... w=... h=... segs=... sag=...]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanSpec {
    pub kind: String,
    pub mat: String,
    pub from_frame: String,
    pub to_frame: String,
    pub opts: Vec<(String, String)>,
}

pub fn parse_span_words(words: &[String], line: usize) -> Result<SpanSpec> {
    let mut pos = Vec::new();
    let mut opts = Vec::new();
    for w in words {
        if let Some((k, v)) = split_kv(w) {
            opts.push((k.to_string(), v.to_string()));
        } else {
            pos.push(w.clone());
        }
    }
    if pos.len() >= 6 && pos[2] == "from" && pos[4] == "to" {
        Ok(SpanSpec {
            kind: pos[0].clone(),
            mat: pos[1].clone(),
            from_frame: pos[3].clone(),
            to_frame: pos[5].clone(),
            opts,
        })
    } else if pos.len() >= 4 && pos[1] == "from" && pos[3] == "to" && pos.len() >= 5 {
        // Optional material omitted: default to active paint material
        Ok(SpanSpec {
            kind: pos[0].clone(),
            mat: String::new(),
            from_frame: pos[2].clone(),
            to_frame: pos[4].clone(),
            opts,
        })
    } else {
        Err(LangError::Syntax {
            line,
            message: "span expects: span <rod|beam|catenary|tube> <mat> from <frameA> to <frameB> [opts...]".into(),
        })
    }
}

/// Parsed `seat <part> on <target> [dir=(dx,dy,dz)] [align=none|normal] [max_tilt=deg] [recess=m]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeatSpec {
    pub part_expr: String,
    pub target_expr: String,
    pub pos_words: Vec<String>,
    pub opts: Vec<(String, String)>,
}

pub fn parse_seat_words(words: &[String], line: usize) -> Result<SeatSpec> {
    let mut pos = Vec::new();
    let mut opts = Vec::new();
    for w in words {
        if let Some((k, v)) = split_kv(w) {
            opts.push((k.to_string(), v.to_string()));
        } else {
            pos.push(w.clone());
        }
    }
    if let Some(on_idx) = pos.iter().position(|w| w == "on") {
        if on_idx == 0 || on_idx + 1 >= pos.len() {
            return Err(LangError::Syntax {
                line,
                message: "seat expects: seat <part> on <target> [opts...]".into(),
            });
        }
        let part_expr = pos[0].clone();
        let target_expr = pos[on_idx + 1].clone();
        let mut extra = Vec::new();
        extra.extend(pos[1..on_idx].iter().cloned());
        extra.extend(pos[on_idx + 2..].iter().cloned());
        Ok(SeatSpec {
            part_expr,
            target_expr,
            pos_words: extra,
            opts,
        })
    } else if pos.len() >= 2 {
        Ok(SeatSpec {
            part_expr: pos[0].clone(),
            target_expr: pos[1].clone(),
            pos_words: pos[2..].to_vec(),
            opts,
        })
    } else {
        Err(LangError::Syntax {
            line,
            message: "seat expects: seat <part> on <target> [opts...]".into(),
        })
    }
}

pub fn is_response_mode(s: &str) -> bool {
    matches!(
        s,
        "pbr" | "toon" | "cel" | "hatch" | "stipple" | "posterize" | "ink"
    )
}

/// Parsed `scene [<name>] [extends <parent>] { ... }` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneHeader {
    pub name: String,
    pub parent: Option<String>,
}

pub fn parse_scene_header(stmt: &Statement) -> Result<SceneHeader> {
    if stmt.block.is_none() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: "scene requires a '{ ... }' block".into(),
        });
    }
    match stmt.words.len() {
        0 => Ok(SceneHeader {
            name: "scene".to_string(),
            parent: None,
        }),
        1 => {
            let name = stmt.words[0].clone();
            if !is_ident(&name) {
                return Err(LangError::Syntax {
                    line: stmt.span.line,
                    message: format!("invalid scene name '{name}'"),
                });
            }
            Ok(SceneHeader { name, parent: None })
        }
        3 if stmt.words[1] == "extends" => {
            let name = stmt.words[0].clone();
            let parent = stmt.words[2].clone();
            if !is_ident(&name) {
                return Err(LangError::Syntax {
                    line: stmt.span.line,
                    message: format!("invalid scene name '{name}'"),
                });
            }
            if !is_ident(&parent) {
                return Err(LangError::Syntax {
                    line: stmt.span.line,
                    message: format!("invalid parent scene name '{parent}'"),
                });
            }
            Ok(SceneHeader {
                name,
                parent: Some(parent),
            })
        }
        _ => Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!(
                "invalid scene header: expected 'scene [<name>] [extends <parent>] {{ ... }}', got '{}'",
                stmt.words.join(" ")
            ),
        }),
    }
}

/// Formal parameter of a parameterized material `mat name(c0, c1, r=0.5)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatParam {
    pub name: String,
    pub default: Option<String>,
}

/// Parsed `mat <name>[(params)] [extends <parent>] { ... }` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatHeader {
    pub name: String,
    pub params: Vec<MatParam>,
    pub parent: Option<String>,
}

pub fn parse_mat_header(stmt: &Statement) -> Result<MatHeader> {
    if stmt.words.is_empty() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: "mat requires a name".into(),
        });
    }
    let first = &stmt.words[0];
    let (name, params, next_idx) = if let Some(lp) = first.find('(') {
        if !first.ends_with(')') {
            return Err(LangError::Syntax {
                line: stmt.span.line,
                message: format!("malformed material parameter list '{first}'"),
            });
        }
        let n = first[..lp].to_string();
        let inner = &first[lp + 1..first.len() - 1];
        let params = parse_mat_params(inner, stmt.span.line)?;
        (n, params, 1usize)
    } else if stmt
        .words
        .get(1)
        .map(|w| w.starts_with('(') && w.ends_with(')'))
        .unwrap_or(false)
    {
        let inner = &stmt.words[1][1..stmt.words[1].len() - 1];
        let params = parse_mat_params(inner, stmt.span.line)?;
        (first.clone(), params, 2usize)
    } else {
        (first.clone(), Vec::new(), 1usize)
    };
    if !is_ident(&name) {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("invalid material name '{name}'"),
        });
    }
    let parent = if stmt.words.get(next_idx).map(|w| w.as_str()) == Some("extends") {
        if stmt.words.len() != next_idx + 2 {
            return Err(LangError::Syntax {
                line: stmt.span.line,
                message: format!(
                    "invalid mat extends header: expected 'mat <name>[(params)] extends <parent> {{ ... }}', got '{}'",
                    stmt.words.join(" ")
                ),
            });
        }
        let p = stmt.words[next_idx + 1].clone();
        if !is_ident(&p) {
            return Err(LangError::Syntax {
                line: stmt.span.line,
                message: format!("invalid parent material name '{p}'"),
            });
        }
        Some(p)
    } else {
        None
    };
    Ok(MatHeader {
        name,
        params,
        parent,
    })
}

fn parse_mat_params(inner: &str, line: usize) -> Result<Vec<MatParam>> {
    let mut out = Vec::new();
    for raw in split_top_level_commas(inner) {
        if raw.is_empty() {
            continue;
        }
        if let Some((k, v)) = split_kv(raw) {
            out.push(MatParam {
                name: k.to_string(),
                default: Some(v.trim().to_string()),
            });
        } else if is_ident(raw) {
            out.push(MatParam {
                name: raw.to_string(),
                default: None,
            });
        } else {
            return Err(LangError::Syntax {
                line,
                message: format!("invalid material parameter '{raw}'"),
            });
        }
    }
    Ok(out)
}

/// Parsed `layer <name> { ... }` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerHeader {
    pub name: String,
}

pub fn parse_layer_header(stmt: &Statement) -> Result<LayerHeader> {
    if stmt.block.is_none() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: "layer requires a '{ ... }' block".into(),
        });
    }
    let name = stmt
        .words
        .first()
        .cloned()
        .unwrap_or_else(|| "layer".to_string());
    if !is_ident(&name) {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("invalid layer name '{name}'"),
        });
    }
    Ok(LayerHeader { name })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherKind {
    Grime,
    Wear,
    Dust,
}

/// Parsed `grime|wear|dust <amount_expr> [color=... rough=... metal=... cavity_bias=... edge_bias=... up_bias=...]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeatherStmt {
    pub kind: WeatherKind,
    pub amount_expr: String,
    pub opts: Vec<(String, String)>,
}

pub fn parse_weather_stmt(stmt: &Statement) -> Result<WeatherStmt> {
    let kind = match stmt.op.as_str() {
        "grime" => WeatherKind::Grime,
        "wear" => WeatherKind::Wear,
        "dust" => WeatherKind::Dust,
        other => {
            return Err(LangError::Syntax {
                line: stmt.span.line,
                message: format!("unknown weathering operator '{other}'"),
            });
        }
    };
    let (args, opts) = stmt.split_fields();
    if args.is_empty() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!("'{}' requires an amount expression", stmt.op),
        });
    }
    Ok(WeatherStmt {
        kind,
        amount_expr: args.join(" "),
        opts: opts
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    })
}

/// Parsed `rig [<name>] [subject=...] [frame=...] [{ ... }]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigUseSpec {
    pub name: Option<String>,
    pub opts: Vec<(String, String)>,
    pub has_block: bool,
}

pub fn parse_rig_stmt(stmt: &Statement) -> Result<RigUseSpec> {
    let (args, opts) = stmt.split_fields();
    if args.len() > 1 {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!(
                "rig accepts at most one name before options, got '{}'",
                args.join(" ")
            ),
        });
    }
    let name = args.first().map(|s| (*s).to_string());
    if let Some(ref n) = name {
        if !is_ident(n) {
            return Err(LangError::Syntax {
                line: stmt.span.line,
                message: format!("invalid rig name '{n}'"),
            });
        }
    }
    if name.is_none() && stmt.block.is_none() {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: "rig requires a name or a '{ ... }' block".into(),
        });
    }
    Ok(RigUseSpec {
        name,
        opts: opts
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        has_block: stmt.block.is_some(),
    })
}

/// Parsed `response <mode> [opt=val ...] [{ ... }]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponseHeader {
    pub mode: String,
    pub opts: Vec<(String, String)>,
}

pub fn parse_response_stmt(stmt: &Statement) -> Result<ResponseHeader> {
    let (args, opts) = stmt.split_fields();
    let mode = args.first().copied().ok_or_else(|| LangError::Syntax {
        line: stmt.span.line,
        message: "response requires a mode (pbr|toon|cel|hatch|stipple|posterize|ink)".into(),
    })?;
    if !is_response_mode(mode) {
        return Err(LangError::Syntax {
            line: stmt.span.line,
            message: format!(
                "unknown response mode '{mode}'; expected pbr, toon, cel, hatch, stipple, posterize, or ink"
            ),
        });
    }
    Ok(ResponseHeader {
        mode: mode.to_string(),
        opts: opts
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{eval_expr, parse_expr, EvalContext, Value};
    use crate::wgsl::{emit_wgsl_expr, emit_wgsl_expr_hoisted, WgslEmitCtx, WgslParamBank};

    #[test]
    fn test_v2_spatial_statements_parse_roundtrip() {
        let src = r#"
def Transit(arm_len=0.26) {
    let base_mesh = sdf brass res=36 {
        cyl 0 0 0 0.08 0.04
    }
    let rod_part = cyl steel r=0.01 h=arm_len
    let base = place base_mesh 0 0 0 ry=15
    let post = attach rod_part.bottom to base.top align=oppose spin=30 offset=(0, 0.002, 0) inherit_scale=0
    let plaque_anchor = project((0, 0.02, 0.15), on=base, dir=(0, 0, -1))
    let brace = span rod brass from base.right to post.top r=0.004
    port tip = post.top
}

verify {
    overlap_tol 0.002
    float_tol 0.005
}

scene {
    let board = place box_oak 0 0 0
    let unit = seat Transit on board dir=(0, -1, 0) align=normal max_tilt=35 recess=0.001
}
"#;
        let top = parse_program(src).expect("v2 scene must parse cleanly");
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].kind, "def");
        assert_eq!(top[0].name, "Transit");
        assert_eq!(top[1].kind, "verify");
        assert_eq!(top[2].kind, "scene");

        let def_stmts = top[0].stmt.block_stmts().unwrap();
        assert_eq!(def_stmts.len(), 7);

        let b0 = parse_let_binding(&def_stmts[0]).unwrap();
        assert_eq!(b0.name, "base_mesh");
        assert_eq!(b0.rhs_words[0], "sdf");
        assert!(b0.block.is_some());

        let b2 = parse_let_binding(&def_stmts[2]).unwrap();
        assert_eq!(b2.name, "base");
        assert_eq!(b2.rhs_words[0], "place");
        let ps = parse_place_words(&b2.rhs_words[1..], def_stmts[2].span.line).unwrap();
        assert_eq!(ps.part_expr, "base_mesh");
        assert_eq!(ps.pos_words, vec!["0", "0", "0"]);
        assert_eq!(ps.opts, vec![("ry".into(), "15".into())]);

        let b3 = parse_let_binding(&def_stmts[3]).unwrap();
        let att = parse_attach_words(&b3.rhs_words[1..], def_stmts[3].span.line).unwrap();
        assert_eq!(att.part_port, "rod_part.bottom");
        assert_eq!(att.target_port, "base.top");
        assert!(att.opts.contains(&("offset".into(), "(0, 0.002, 0)".into())));
        assert!(att.opts.contains(&("inherit_scale".into(), "0".into())));

        let b4 = parse_let_binding(&def_stmts[4]).unwrap();
        let proj = parse_project_call(&b4.rhs_words.join(" ")).unwrap();
        assert_eq!(proj.origin_expr, "(0, 0.02, 0.15)");
        assert_eq!(proj.target_expr, "base");
        assert_eq!(proj.dir_expr, "(0, 0, -1)");

        let b5 = parse_let_binding(&def_stmts[5]).unwrap();
        let sp = parse_span_words(&b5.rhs_words[1..], def_stmts[5].span.line).unwrap();
        assert_eq!(sp.kind, "rod");
        assert_eq!(sp.mat, "brass");
        assert_eq!(sp.from_frame, "base.right");
        assert_eq!(sp.to_frame, "post.top");

        let p6 = parse_let_binding(&def_stmts[6]).unwrap();
        assert_eq!(p6.name, "tip");
        assert_eq!(p6.rhs_words, vec!["post.top"]);

        let scene_stmts = top[2].stmt.block_stmts().unwrap();
        let s1 = parse_let_binding(&scene_stmts[1]).unwrap();
        let seat = parse_seat_words(&s1.rhs_words[1..], scene_stmts[1].span.line).unwrap();
        assert_eq!(seat.part_expr, "Transit");
        assert_eq!(seat.target_expr, "board");
        assert!(seat.opts.contains(&("align".into(), "normal".into())));
        assert!(seat.opts.contains(&("max_tilt".into(), "35".into())));
    }

    #[test]
    fn test_tuple3_vec3_and_wgsl_safe_math_builtins() {
        let ctx = EvalContext::default();
        let v = eval_expr(&parse_expr("(1.5, -2.0, 3.0)").unwrap(), &ctx).unwrap();
        assert_eq!(v, Value::Vec3([1.5, -2.0, 3.0]));
        let vy = eval_expr(&parse_expr("((1, 2, 3) + (4, 5, 6)).y").unwrap(), &ctx).unwrap();
        assert_eq!(vy, Value::Num(7.0));

        let wctx = WgslEmitCtx::default();
        let (div_code, _) = emit_wgsl_expr(&parse_expr("x / y").unwrap(), &wctx).unwrap();
        assert!(div_code.contains("safeDiv("), "expected safeDiv, got {div_code}");

        let (norm_code, _) =
            emit_wgsl_expr(&parse_expr("normalize(vec3(nx, ny, nz))").unwrap(), &wctx).unwrap();
        assert!(
            norm_code.contains("safeNorm3("),
            "expected safeNorm3, got {norm_code}"
        );

        let (ec_code, _) =
            emit_wgsl_expr(&parse_expr("mix(edge, cavity, 0.5)").unwrap(), &wctx).unwrap();
        assert!(ec_code.contains("in_edge") && ec_code.contains("in_cavity"), "got {ec_code}");
    }

    #[test]
    fn test_wave2a_mat_rig_response_parse_and_hoist() {
        let src = r#"
mat brass_clean {
    base metal
    color #c89d4c
    rough 0.28
    coat 0.4
}

mat brass_aged extends brass_clean {
    grime 0.65 color=#261e16 rough=0.92 cavity_bias=1.2
    wear 0.45 color=#e0c078 rough=0.18 metal=0.95
    dust 0.25 up_bias=0.8
    layer patina {
        mask clamp(cavity * 0.8 + fbm(wx*6, wy*6, wz*6) * 0.2, 0, 1)
        blend over
        color #3a6b58
        rough 0.72
        metal 0.1
    }
}

rig studio_three_point {
    subject transit
    frame camera
    auto_clear 1 margin=0.25
    key az=35 elev=42 dist=2.8 ev=0.5 color=#fff3e0
    fill az=-55 elev=18 dist=3.2 ratio=0.28 color=#c8dcff
    rim az=150 elev=30 dist=2.6 ratio=0.45 color=#ffe4b8
    ambient 0.18 color=#dbe6ff
}

response toon {
    bands 4
    softness 0.03
    shadow_tint #1d2238
    spec_band 0.55
    ink_width 1.5
    ink_color #141210
    ink_depth_tol 0.02
    ink_normal_tol 35
    hatch_scale 18
    gi_weight 0.75
}

scene lookdev {
    rig studio_three_point subject=transit frame=camera
    response ink { ink_width 2.0 }
}
"#;
        let top = parse_program(src).expect("wave 2A syntax must parse");
        assert_eq!(top.len(), 5);
        assert_eq!(top[0].kind, "mat");
        assert_eq!(top[1].kind, "mat");
        assert_eq!(top[2].kind, "rig");
        assert_eq!(top[2].name, "studio_three_point");
        assert_eq!(top[3].kind, "response");
        assert_eq!(top[4].kind, "scene");

        let mh0 = parse_mat_header(&top[0].stmt).unwrap();
        assert_eq!(mh0.name, "brass_clean");
        assert_eq!(mh0.parent, None);

        let mh1 = parse_mat_header(&top[1].stmt).unwrap();
        assert_eq!(mh1.name, "brass_aged");
        assert_eq!(mh1.parent.as_deref(), Some("brass_clean"));

        let aged_stmts = top[1].stmt.block_stmts().unwrap();
        let w0 = parse_weather_stmt(&aged_stmts[0]).unwrap();
        assert_eq!(w0.kind, WeatherKind::Grime);
        assert_eq!(w0.amount_expr, "0.65");
        assert!(w0.opts.contains(&("color".into(), "#261e16".into())));

        let w1 = parse_weather_stmt(&aged_stmts[1]).unwrap();
        assert_eq!(w1.kind, WeatherKind::Wear);
        let w2 = parse_weather_stmt(&aged_stmts[2]).unwrap();
        assert_eq!(w2.kind, WeatherKind::Dust);

        let lh = parse_layer_header(&aged_stmts[3]).unwrap();
        assert_eq!(lh.name, "patina");

        let rig_spec = parse_rig_stmt(&top[2].stmt).unwrap();
        assert_eq!(rig_spec.name.as_deref(), Some("studio_three_point"));
        assert!(rig_spec.has_block);

        let resp = parse_response_stmt(&top[3].stmt).unwrap();
        assert_eq!(resp.mode, "toon");

        // Verify WGSL literal hoisting keeps topology byte-for-byte identical when literals change
        let wctx = WgslEmitCtx::default();
        let mut bank_a = WgslParamBank::new();
        let (code_a, _) = emit_wgsl_expr_hoisted(
            &parse_expr("mix(#c89d4c, #261e16, clamp(0.45 * cavity, 0, 1))").unwrap(),
            &wctx,
            &mut bank_a,
        )
        .unwrap();
        let mut bank_b = WgslParamBank::new();
        let (code_b, _) = emit_wgsl_expr_hoisted(
            &parse_expr("mix(#a11122, #101010, clamp(0.88 * cavity, 0, 1))").unwrap(),
            &wctx,
            &mut bank_b,
        )
        .unwrap();
        assert_eq!(code_a, code_b, "hoisted WGSL topology must not depend on literals");
        assert_ne!(bank_a.slots, bank_b.slots, "param slots must reflect edited literals");
    }

    #[test]
    fn test_r3a_unary_minus_pow_precedence_and_reversed_smooth() {
        let env = EvalContext::default();
        // B1: `-x ** n` parses as `-(x ** n)` while `x ** -n` parses as `x ** (-n)`
        let v1 = eval_expr(&parse_expr("10 + -2 ** 2").unwrap(), &env).unwrap().as_num().unwrap();
        let v2 = eval_expr(&parse_expr("10 - 2 ** 2").unwrap(), &env).unwrap().as_num().unwrap();
        let v3 = eval_expr(&parse_expr("2 ** -2").unwrap(), &env).unwrap().as_num().unwrap();
        let v4 = eval_expr(&parse_expr("-2 ** 2").unwrap(), &env).unwrap().as_num().unwrap();
        let v5 = eval_expr(&parse_expr("(-2) ** 2").unwrap(), &env).unwrap().as_num().unwrap();
        let v6 = eval_expr(&parse_expr("2 ** -3 ** 2").unwrap(), &env).unwrap().as_num().unwrap();
        assert!((v1 - 6.0).abs() < 1e-6, "10+-2**2 should be 6, got {v1}");
        assert!((v2 - 6.0).abs() < 1e-6, "10-2**2 should be 6, got {v2}");
        assert!((v3 - 0.25).abs() < 1e-6, "2**-2 should be 0.25, got {v3}");
        assert!((v4 + 4.0).abs() < 1e-6, "-2**2 should be -4, got {v4}");
        assert!((v5 - 4.0).abs() < 1e-6, "(-2)**2 should be 4, got {v5}");
        assert!(
            (v6 - 2.0f64.powf(-9.0)).abs() < 1e-9,
            "2**-3**2 should be 2^-9, got {v6}"
        );

        // Gaussian repro from glass: exp(-((v - c) / w) ** 2)
        let mut g_env = EvalContext::default();
        g_env.vars.insert("v".into(), crate::Value::Num(1.5));
        g_env.vars.insert("c".into(), crate::Value::Num(0.5));
        g_env.vars.insert("w".into(), crate::Value::Num(0.5));
        let gauss = eval_expr(&parse_expr("exp(-((v - c) / w) ** 2)").unwrap(), &g_env)
            .unwrap()
            .as_num()
            .unwrap();
        let expected_gauss = (-4.0f64).exp();
        assert!(
            (gauss - expected_gauss).abs() < 1e-6,
            "exp(-((v-c)/w)**2) should be {expected_gauss}, got {gauss}"
        );

        // WGSL emission must also group `-(powSafe(...))` and use `smoothstepSafe`
        let wctx = WgslEmitCtx::default();
        let (pow_wgsl, _) = emit_wgsl_expr(&parse_expr("-x ** 2").unwrap(), &wctx).unwrap();
        assert!(
            pow_wgsl.starts_with("(-(") || pow_wgsl.starts_with("(-powSafe("),
            "WGSL for -x**2 must negate powSafe, got {pow_wgsl}"
        );
        let (sm_wgsl, _) = emit_wgsl_expr(&parse_expr("smooth(1.0, 0.0, u)").unwrap(), &wctx).unwrap();
        assert!(
            sm_wgsl.contains("smoothstepSafe("),
            "WGSL for smooth() must emit smoothstepSafe, got {sm_wgsl}"
        );

        // Reversed-edge smooth and smoother on CPU
        let sm_fwd = eval_expr(&parse_expr("smooth(0, 1, 0.25)").unwrap(), &env).unwrap().as_num().unwrap();
        let sm_rev = eval_expr(&parse_expr("smooth(1, 0, 0.25)").unwrap(), &env).unwrap().as_num().unwrap();
        assert!((sm_fwd + sm_rev - 1.0).abs() < 1e-6, "smooth(1,0,0.25) should complement smooth(0,1,0.25)");
        let sm_mid = eval_expr(&parse_expr("smooth(10, 2, 6)").unwrap(), &env).unwrap().as_num().unwrap();
        let sm_hi = eval_expr(&parse_expr("smooth(10, 2, 12)").unwrap(), &env).unwrap().as_num().unwrap();
        let sm_lo = eval_expr(&parse_expr("smooth(10, 2, 0)").unwrap(), &env).unwrap().as_num().unwrap();
        assert!((sm_mid - 0.5).abs() < 1e-6, "smooth(10,2,6) = {sm_mid}");
        assert!((sm_hi - 0.0).abs() < 1e-6, "smooth(10,2,12) = {sm_hi}");
        assert!((sm_lo - 1.0).abs() < 1e-6, "smooth(10,2,0) = {sm_lo}");

        let smr_mid = eval_expr(&parse_expr("smoother(10, 2, 6)").unwrap(), &env).unwrap().as_num().unwrap();
        let smr_hi = eval_expr(&parse_expr("smoother(10, 2, 12)").unwrap(), &env).unwrap().as_num().unwrap();
        let smr_lo = eval_expr(&parse_expr("smoother(10, 2, 0)").unwrap(), &env).unwrap().as_num().unwrap();
        assert!((smr_mid - 0.5).abs() < 1e-6, "smoother(10,2,6) = {smr_mid}");
        assert!((smr_hi - 0.0).abs() < 1e-6, "smoother(10,2,12) = {smr_hi}");
        assert!((smr_lo - 1.0).abs() < 1e-6, "smoother(10,2,0) = {smr_lo}");

        // pi, tau, and % modulo
        let pi_v = eval_expr(&parse_expr("pi").unwrap(), &env).unwrap().as_num().unwrap();
        let rem_v = eval_expr(&parse_expr("7 % 3").unwrap(), &env).unwrap().as_num().unwrap();
        assert!((pi_v - std::f64::consts::PI).abs() < 1e-9);
        assert!((rem_v - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_r3a_default_screen_and_file_line_numbers() {
        // main before detail -> main
        let p1 = crate::Project::from_source(
            "mat a #888888\nscene main { box a 0 0 0 1 1 1 }\nscene detail { box a 0 0 0 1 1 1 }\n",
        )
        .unwrap();
        assert_eq!(p1.screen, "main");
        assert_eq!(p1.start_lines.get("main").copied(), Some(2));
        assert_eq!(p1.start_lines.get("detail").copied(), Some(3));

        // first before main -> main wins
        let p2 = crate::Project::from_source(
            "mat a #888888\nscene first { box a 0 0 0 1 1 1 }\nscene main { box a 0 0 0 1 1 1 }\n",
        )
        .unwrap();
        assert_eq!(p2.screen, "main");

        // no main -> first scene wins (not last!)
        let p3 = crate::Project::from_source(
            "mat a #888888\nscene hero { box a 0 0 0 1 1 1 }\nscene closeup { box a 0 0 0 1 1 1 }\n",
        )
        .unwrap();
        assert_eq!(p3.screen, "hero");

        // name collision reports file line numbers
        let err = crate::Project::from_source(
            "mat foo #888888\n\n\ndef foo { box bar 0 0 0 1 1 1 }\n",
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("line 4"), "expected line 4 in collision error, got: {msg}");
        assert!(msg.contains("line 1"), "expected previous line 1 in collision error, got: {msg}");
    }
}



