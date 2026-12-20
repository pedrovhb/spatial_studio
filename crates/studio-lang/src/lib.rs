//! Lossless `.studio` DSL parser, unit-aware expression evaluator, and WGSL shader emitter.
//!
//! Coordinates are right-handed, Y-up, meters. Numeric literals support explicit unit suffixes
//! (`mm`, `cm`, `m`, `deg`, `rad`, `s`) so models can author at any physical scale cleanly.

pub mod expr;
pub mod parser;
pub mod project;
pub mod wgsl;

pub use expr::{eval_expr, parse_expr, parse_fn_decl, substitute_expr, EvalContext, Expr, UserFn, Value};
pub use parser::{parse_program, parse_statements, Block, Span, Statement, TopLevel};
pub use project::{Project, ProjectChange};
pub use wgsl::{emit_wgsl_expr, ShaderExprError};

#[derive(Debug, thiserror::Error)]
pub enum LangError {
    #[error("Syntax error at line {line}: {message}")]
    Syntax { line: usize, message: String },
    #[error("Expression error: {0}")]
    Expr(String),
    #[error("Project edit error: {0}")]
    Edit(String),
    #[error("Shader expression error: {0}")]
    Shader(#[from] ShaderExprError),
}

pub type Result<T> = std::result::Result<T, LangError>;
