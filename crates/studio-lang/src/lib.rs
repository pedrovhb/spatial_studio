//! Lossless `.studio` DSL parser, unit-aware expression evaluator, and WGSL shader emitter.
//!
//! Coordinates are right-handed, Y-up, meters. Numeric literals support explicit unit suffixes
//! (`mm`, `cm`, `m`, `deg`, `rad`, `s`) so models can author at any physical scale cleanly.

pub mod expr;
pub mod parser;
pub mod project;
pub mod wgsl;

pub use expr::{
    eval_expr, eval_expr_with_locals, parse_expr, parse_fn_decl, parse_fn_stmt,
    parse_tuple_target, substitute_expr, EvalContext, Expr, FnLocalBinding, UserFn, Value,
};
pub use parser::{
    is_ident, is_response_mode, parse_attach_words, parse_layer_header, parse_let_binding,
    parse_mat_header, parse_place_words, parse_program, parse_program_with_line_offset,
    parse_project_call, parse_response_stmt, parse_rig_stmt, parse_scene_header, parse_seat_words,
    parse_span_words, parse_statements, parse_statements_with_line_offset, parse_weather_stmt,
    AttachSpec, Block, LayerHeader, LetBinding, MatHeader, MatParam, PlaceSpec, ProjectCall,
    ResponseHeader, RigUseSpec, SceneHeader, SeatSpec, Span, SpanSpec, Statement, TopLevel,
    WeatherKind, WeatherStmt,
};
pub use project::{Project, ProjectChange};
pub use wgsl::{emit_wgsl_expr, emit_wgsl_expr_hoisted, ShaderExprError, WgslParamBank};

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
