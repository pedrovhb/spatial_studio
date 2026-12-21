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
    // Only treat as key=value if there is an '=' outside quotes/parens and the left side is a valid identifier.
    let mut depth = 0usize;
    let bytes = word.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'"' => break,
            b'=' if depth == 0 => {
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
enum RawTok {
    Word(String, usize, usize, usize),
    LBrace(usize, usize),
    RBrace(usize, usize),
    Sep(usize, usize),
}

fn lex(src: &str) -> Result<Vec<RawTok>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut line = 1usize;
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
        // Read a word token, keeping (...) and "..." intact across newlines
        let start = i;
        let start_line = line;
        let mut paren_depth = 0usize;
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
            // Stop before a trailing line-continuation backslash when outside parens
            if paren_depth == 0 && c == b'\\' {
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
                b' ' | b'\t' | b'\r' | b'\n' | b';' | b'{' | b'}' if paren_depth == 0 => break,
                b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                    if paren_depth == 0 {
                        break;
                    }
                    // Strip inline `//` comments inside multiline parenthesized expressions
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                }
                b'\\' if paren_depth > 0 => {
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
        if in_str || paren_depth > 0 {
            return Err(LangError::Syntax {
                line: start_line,
                message: "unclosed string or parenthesis".into(),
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
    let toks = lex(src)?;
    let mut pos = 0;
    parse_seq(&toks, &mut pos, false)
}

pub fn parse_program(src: &str) -> Result<Vec<TopLevel>> {
    let stmts = parse_statements(src)?;
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let (kind, name) = match stmt.op.as_str() {
            "scene" => {
                if stmt.block.is_none() || stmt.words.len() > 1 {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: "scene requires an optional name and a '{ ... }' block".into(),
                    });
                }
                let sname = if let Some(n) = stmt.words.first() {
                    if !is_ident(n) {
                        return Err(LangError::Syntax {
                            line: stmt.span.line,
                            message: format!("invalid scene name '{n}'"),
                        });
                    }
                    n.clone()
                } else {
                    "scene".to_string()
                };
                ("scene".to_string(), sname)
            }
            "mat" | "def" | "tex" | "image" => {
                let name = stmt.words.first().cloned().ok_or_else(|| LangError::Syntax {
                    line: stmt.span.line,
                    message: format!("'{}' requires a name", stmt.op),
                })?;
                if !is_ident(&name)
                    || matches!(
                        name.as_str(),
                        "scene" | "mat" | "def" | "tex" | "image" | "const" | "let" | "fn"
                    )
                {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: format!("invalid top-level name '{name}'"),
                    });
                }
                (stmt.op.clone(), name)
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
                        "scene" | "mat" | "def" | "tex" | "const" | "let" | "fn"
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
                        "scene" | "mat" | "def" | "tex" | "const" | "let" | "fn"
                    )
                {
                    return Err(LangError::Syntax {
                        line: stmt.span.line,
                        message: format!("invalid function name '{name}'"),
                    });
                }
                ("fn".to_string(), name)
            }
            other => {
                return Err(LangError::Syntax {
                    line: stmt.span.line,
                    message: format!(
                        "top-level statement must be const, let, fn, tex, mat, def, or scene; got '{other}'"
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
