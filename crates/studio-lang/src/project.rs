use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{parse_program, parse_statements, LangError, Result, TopLevel};

/// Editable, deterministic `.studio` project holding named top-level entries (`tex`, `mat`, `def`, `scene`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Project {
    /// Ordered map for deterministic serialization & replay.
    pub sources: BTreeMap<String, String>,
    pub order: Vec<String>,
    pub screen: String,
    pub inspection: String,
    /// Original 1-based starting line number of each top-level entry for file-relative diagnostics.
    #[serde(default)]
    pub start_lines: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectChange {
    pub project: Project,
    pub touched: Vec<String>,
}

impl Project {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_source(code: &str) -> Result<Self> {
        let mut proj = Self::new();
        proj.apply_build(code)?;
        Ok(proj)
    }

    /// Return the default screen for this project:
    /// `scene main` if a scene named `main` exists, otherwise the FIRST `scene` declared
    /// in the project; if no `scene` exists, falls back to the last renderable `tex|image|mat|def`.
    pub fn default_screen(&self) -> Option<String> {
        let mut first_scene: Option<String> = None;
        let mut last_renderable: Option<String> = None;
        for name in &self.order {
            let Some(src) = self.sources.get(name) else {
                continue;
            };
            let first_tok = src.split_whitespace().next().unwrap_or("");
            if first_tok == "scene" {
                if name == "main" {
                    return Some(name.clone());
                }
                if first_scene.is_none() {
                    first_scene = Some(name.clone());
                }
            } else if matches!(first_tok, "tex" | "image" | "mat" | "def") {
                last_renderable = Some(name.clone());
            }
        }
        first_scene.or(last_renderable)
    }

    pub fn full_source(&self) -> String {
        self.order
            .iter()
            .filter_map(|k| self.sources.get(k).map(|s| s.as_str()))
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// `build(code)`: define or replace one or more top-level `const`, `fn`, `tex`, `mat`, `def`, or `scene` blocks.
    /// Selects `scene main` if present, else the first `scene` declared, else the last renderable entry.
    pub fn apply_build(&mut self, code: &str) -> Result<Vec<String>> {
        if code.len() > 131_072 {
            return Err(LangError::Edit("build payload exceeds 128 KiB limit".into()));
        }
        let entries = parse_program(code)?;
        if entries.is_empty() {
            return Err(LangError::Edit("build requires at least one top-level definition".into()));
        }
        let mut touched = Vec::new();
        for entry in entries {
            let ename = entry.name.clone();
            self.upsert(entry)?;
            touched.push(ename);
        }
        if let Some(def_screen) = self.default_screen() {
            self.screen = def_screen;
        }
        self.check_limits()?;
        Ok(touched)
    }

    fn normalize_kind(op: &str) -> &str {
        match op {
            "let" => "const",
            "image" => "tex",
            other => other,
        }
    }

    fn upsert(&mut self, entry: TopLevel) -> Result<()> {
        if let Some(existing) = self.sources.get(&entry.name) {
            if let Some(first) = existing.split_whitespace().next() {
                let existing_kind = Self::normalize_kind(first);
                let new_kind = Self::normalize_kind(&entry.kind);
                if existing_kind != new_kind {
                    let prev_loc = self
                        .start_lines
                        .get(&entry.name)
                        .map(|l| format!(" (previously defined at line {l})"))
                        .unwrap_or_default();
                    return Err(LangError::Edit(format!(
                        "line {}: name collision: '{}' is already defined as '{}'{}; cannot redefine as '{}'",
                        entry.stmt.span.line, entry.name, existing_kind, prev_loc, new_kind
                    )));
                }
            }
        } else {
            self.order.push(entry.name.clone());
        }
        self.start_lines.insert(entry.name.clone(), entry.stmt.span.line);
        self.sources.insert(entry.name.clone(), entry.source);
        if matches!(entry.kind.as_str(), "tex" | "image" | "mat" | "def" | "scene") {
            self.screen = entry.name;
        }
        self.inspection.clear();
        Ok(())
    }

    /// `add(name, code)`: append statements inside an existing block definition (`def`, `scene`, `mat`, `tex`).
    pub fn apply_add(&mut self, name: &str, code: &str) -> Result<()> {
        let existing = self
            .sources
            .get(name)
            .ok_or_else(|| LangError::Edit(format!("unknown definition '{name}'")))?
            .clone();
        // Validate the appended statements parse cleanly on their own.
        let added = parse_statements(code)?;
        if added.is_empty() {
            return Err(LangError::Edit("add requires at least one statement".into()));
        }
        let parsed = parse_program(&existing)?;
        let block = parsed
            .first()
            .and_then(|t| t.stmt.block.as_ref())
            .ok_or_else(|| LangError::Edit(format!("'{name}' does not have a '{{ ... }}' block")))?;
        let insert_at = block.close_brace;
        let mut updated = String::with_capacity(existing.len() + code.len() + 4);
        let prefix = existing[..insert_at].trim_end();
        updated.push_str(prefix);
        updated.push('\n');
        for line in code.trim().lines() {
            updated.push_str("  ");
            updated.push_str(line.trim());
            updated.push('\n');
        }
        updated.push_str(&existing[insert_at..]);

        // Re-parse to guarantee syntactic validity.
        let reparsed = parse_program(&updated)?;
        if reparsed.len() != 1 || reparsed[0].name != name {
            return Err(LangError::Edit(format!("add corrupted definition '{name}'")));
        }
        self.sources.insert(name.to_string(), reparsed[0].source.clone());
        if matches!(reparsed[0].kind.as_str(), "tex" | "image" | "mat" | "def" | "scene") {
            self.screen = name.to_string();
        }
        self.inspection.clear();
        self.check_limits()
    }

    /// `edit(name, find, replace)`: replace a unique exact literal substring in a named definition.
    pub fn apply_edit(&mut self, name: &str, find: &str, replace: &str) -> Result<()> {
        if find.is_empty() {
            return Err(LangError::Edit("find string must not be empty".into()));
        }
        let existing = self
            .sources
            .get(name)
            .ok_or_else(|| LangError::Edit(format!("unknown definition '{name}'")))?;
        let matches: Vec<_> = existing.match_indices(find).collect();
        if matches.is_empty() {
            return Err(LangError::Edit(format!(
                "substring not found in '{name}'"
            )));
        }
        if matches.len() > 1 {
            return Err(LangError::Edit(format!(
                "substring matched {} times in '{name}'; supply a unique snippet",
                matches.len()
            )));
        }
        let (idx, _) = matches[0];
        let mut updated = String::with_capacity(existing.len() - find.len() + replace.len());
        updated.push_str(&existing[..idx]);
        updated.push_str(replace);
        updated.push_str(&existing[idx + find.len()..]);

        let reparsed = parse_program(&updated)?;
        if reparsed.len() != 1 || reparsed[0].name != name {
            return Err(LangError::Edit(format!(
                "edit must keep definition name '{name}' and produce a single top-level block"
            )));
        }
        self.sources.insert(name.to_string(), reparsed[0].source.clone());
        if matches!(reparsed[0].kind.as_str(), "tex" | "image" | "mat" | "def" | "scene") {
            self.screen = name.to_string();
        }
        self.inspection.clear();
        self.check_limits()
    }

    pub fn set_view(&mut self, name: &str, inspection: &str) -> Result<()> {
        if !self.sources.contains_key(name) {
            return Err(LangError::Edit(format!("unknown definition '{name}'")));
        }
        self.screen = name.to_string();
        self.inspection = inspection.to_string();
        Ok(())
    }

    fn check_limits(&self) -> Result<()> {
        if self.sources.len() > 512 {
            return Err(LangError::Edit("project exceeds 512 definitions".into()));
        }
        let total: usize = self.sources.values().map(|s| s.len()).sum();
        if total > 524_288 {
            return Err(LangError::Edit("project exceeds 512 KiB total source".into()));
        }
        Ok(())
    }
}
