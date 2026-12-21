use glam::Vec3;
use image::{ImageFormat, RgbImage};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::io::Cursor;
use std::path::Path;
use studio_export::{export_glb, export_html, export_usda};
use studio_ir::{CameraSpec, CompiledWorld, SceneCompiler, SpaceIndex, View};
use studio_lang::Project;
use studio_pathtrace::PathTracer;
use studio_render::{RenderMode, WgpuRenderer};

fn encode_png(img: &RgbImage) -> PyResult<Vec<u8>> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .map_err(|e| PyRuntimeError::new_err(format!("PNG encode failed: {e}")))?;
    Ok(buf)
}

fn encode_jpeg(img: &RgbImage, quality: u8) -> PyResult<Vec<u8>> {
    let mut buf = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality.clamp(30, 98));
    enc.encode_image(img)
        .map_err(|e| PyRuntimeError::new_err(format!("JPEG encode failed: {e}")))?;
    Ok(buf)
}

fn default_view(world: &CompiledWorld) -> View {
    if let Some(cam) = world.camera {
        return View::perspective(cam, world.bounds);
    }
    let dir = View::direction(35.0, 22.0);
    let c = world.bounds.center();
    let diag = world.bounds.extent().length().max(0.25);
    View::perspective(
        CameraSpec {
            eye: (c + dir * (diag * 1.45)).to_array(),
            target: c.to_array(),
            fov: 45.0,
        },
        world.bounds,
    )
}

#[pyclass(unsendable)]
pub struct StudioEngine {
    project: Project,
    compiler: SceneCompiler,
    renderer: Option<WgpuRenderer>,
    pathtracer: Option<PathTracer>,
    world: Option<CompiledWorld>,
    space: Option<SpaceIndex>,
    view: Option<View>,
    cuts: Vec3,
    cuts_min: Vec3,
    mode: RenderMode,
    time: f32,
    width: u32,
    height: u32,
}

impl StudioEngine {
    fn ensure_renderer(&mut self) -> PyResult<&mut WgpuRenderer> {
        if self.renderer.is_none() {
            let r = WgpuRenderer::new(self.width, self.height)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            self.renderer = Some(r);
        }
        Ok(self.renderer.as_mut().unwrap())
    }

    fn recompile(&mut self) -> PyResult<()> {
        if self.project.screen.is_empty() {
            return Err(PyValueError::new_err("no screen defined yet; call build() first"));
        }
        let world = self
            .compiler
            .compile(&self.project, &self.project.screen, self.time)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let space = world.build_space();
        if self.view.is_none() {
            self.view = Some(default_view(&world));
        }
        self.world = Some(world);
        self.space = Some(space);
        Ok(())
    }

    fn stats_dict<'py>(&self, py: Python<'py>, extra_ms: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("screen", &self.project.screen)?;
        d.set_item("time", self.time)?;
        d.set_item("width", self.width)?;
        d.set_item("height", self.height)?;
        if let Some(ref w) = self.world {
            d.set_item("parts", w.instances.len())?;
            d.set_item("unique_meshes", w.meshes.len())?;
            d.set_item("triangles", w.triangle_count)?;
            d.set_item("materials", w.materials.len())?;
            d.set_item("textures", w.textures.len())?;
            d.set_item("lights", w.lights.len())?;
            d.set_item("compile_ms", w.stats.compile_ms)?;
            d.set_item("mesh_cache_hits", w.stats.mesh_cache_hits)?;
            d.set_item("mesh_cache_misses", w.stats.mesh_cache_misses)?;
            d.set_item("tex_cache_hits", w.stats.tex_cache_hits)?;
            d.set_item("tex_cache_misses", w.stats.tex_cache_misses)?;
            d.set_item("ir_hash", &w.ir_hash)?;
            d.set_item("bounds_min", w.bounds.min.to_array())?;
            d.set_item("bounds_max", w.bounds.max.to_array())?;
            d.set_item("timeline_duration", w.timeline.duration)?;
            d.set_item("timeline_fps", w.timeline.fps)?;
        }
        if let Some(ref r) = self.renderer {
            d.set_item("adapter", &r.ctx.adapter_name)?;
        }
        if let Some(ms) = extra_ms {
            d.set_item("gpu_ms", ms)?;
        }
        Ok(d)
    }
}

#[pymethods]
impl StudioEngine {
    #[new]
    #[pyo3(signature = (width=768, height=768, bake_ao_rays=12))]
    pub fn new(width: u32, height: u32, bake_ao_rays: usize) -> Self {
        let mut compiler = SceneCompiler::new();
        compiler.bake_ao_rays = bake_ao_rays;
        Self {
            project: Project::new(),
            compiler,
            renderer: None,
            pathtracer: None,
            world: None,
            space: None,
            view: None,
            cuts: Vec3::splat(1.0e6),
            cuts_min: Vec3::splat(-1.0e6),
            mode: RenderMode::Lit,
            time: 0.0,
            width: width.clamp(64, 2048),
            height: height.clamp(64, 2048),
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width.clamp(64, 2048);
        self.height = height.clamp(64, 2048);
        if let Some(ref mut r) = self.renderer {
            r.resize(self.width, self.height);
        }
    }

    pub fn set_base_dir(&mut self, dir: &str) {
        if dir.is_empty() {
            self.compiler.base_dir = None;
        } else {
            self.compiler.base_dir = Some(std::path::PathBuf::from(dir));
        }
    }

    pub fn build<'py>(&mut self, py: Python<'py>, code: &str) -> PyResult<Bound<'py, PyDict>> {
        let prev = self.project.clone();
        let touched = self
            .project
            .apply_build(code)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.view = None;
        if let Err(err) = self.recompile() {
            self.project = prev;
            return Err(err);
        }
        let d = self.stats_dict(py, None)?;
        d.set_item("touched", touched)?;
        Ok(d)
    }

    pub fn add<'py>(&mut self, py: Python<'py>, name: &str, code: &str) -> PyResult<Bound<'py, PyDict>> {
        let prev = self.project.clone();
        self.project
            .apply_add(name, code)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Err(err) = self.recompile() {
            self.project = prev;
            return Err(err);
        }
        self.stats_dict(py, None)
    }

    pub fn edit<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        find: &str,
        replace: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let prev = self.project.clone();
        self.project
            .apply_edit(name, find, replace)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Err(err) = self.recompile() {
            self.project = prev;
            return Err(err);
        }
        self.stats_dict(py, None)
    }

    #[pyo3(signature = (name, inspection=""))]
    pub fn set_screen<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        inspection: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.project
            .set_view(name, inspection)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.view = None;
        self.recompile()?;
        self.stats_dict(py, None)
    }

    #[pyo3(signature = (az=None, el=None, eye=None, target=None, fov=None, ortho=false, path=None, mode=None, cuts=None, cuts_min=None, time=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_view<'py>(
        &mut self,
        py: Python<'py>,
        az: Option<f32>,
        el: Option<f32>,
        eye: Option<[f32; 3]>,
        target: Option<[f32; 3]>,
        fov: Option<f32>,
        ortho: bool,
        path: Option<&str>,
        mode: Option<&str>,
        cuts: Option<[f32; 3]>,
        cuts_min: Option<[f32; 3]>,
        time: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if let Some(m) = mode {
            self.mode = RenderMode::from_name(m)
                .ok_or_else(|| PyValueError::new_err(format!("unknown render mode '{m}'")))?;
        }
        if let Some(c) = cuts {
            self.cuts = Vec3::from(c);
        }
        if let Some(cm) = cuts_min {
            self.cuts_min = Vec3::from(cm);
        }
        if let Some(t) = time {
            if (t - self.time).abs() > 1e-6 {
                self.time = t;
                self.recompile()?;
            }
        }
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        if let Some(p) = path {
            let space = self.space.as_ref().unwrap();
            let (v, info) = space
                .focus_view(p, az.unwrap_or(35.0), el.unwrap_or(22.0))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            self.view = Some(v);
            let d = self.stats_dict(py, None)?;
            d.set_item("focus_info", info)?;
            return Ok(d);
        }
        if let (Some(e), Some(tgt)) = (eye, target) {
            self.view = Some(View::perspective(
                CameraSpec {
                    eye: e,
                    target: tgt,
                    fov: fov.unwrap_or(45.0),
                },
                world.bounds,
            ));
        } else if az.is_some() || el.is_some() || ortho {
            let dir = View::direction(az.unwrap_or(35.0), el.unwrap_or(22.0));
            if ortho {
                self.view = Some(View::ortho(world.bounds, dir, 1.15));
            } else {
                let c = world.bounds.center();
                let diag = world.bounds.extent().length().max(0.25);
                self.view = Some(View::perspective(
                    CameraSpec {
                        eye: (c + dir * (diag * 1.45)).to_array(),
                        target: c.to_array(),
                        fov: fov.unwrap_or(45.0),
                    },
                    world.bounds,
                ));
            }
        }
        self.stats_dict(py, None)
    }

    pub fn render_rgb<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyBytes>, u32, u32, Bound<'py, PyDict>)> {
        let world = self
            .world
            .clone()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let view = self.view.unwrap_or_else(|| default_view(&world));
        let cuts = (self.cuts_min, self.cuts);
        let mode = self.mode;
        let renderer = self.ensure_renderer()?;
        let (img, gpu_ms) = renderer
            .render(&world, view, cuts, mode)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let (w, h) = (img.width(), img.height());
        let bytes = PyBytes::new(py, img.as_raw());
        let d = self.stats_dict(py, Some(gpu_ms))?;
        Ok((bytes, w, h, d))
    }

    pub fn render_png<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
        let world = self
            .world
            .clone()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let view = self.view.unwrap_or_else(|| default_view(&world));
        let cuts = (self.cuts_min, self.cuts);
        let mode = self.mode;
        let renderer = self.ensure_renderer()?;
        let (img, gpu_ms) = renderer
            .render(&world, view, cuts, mode)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let png = encode_png(&img)?;
        let d = self.stats_dict(py, Some(gpu_ms))?;
        Ok((PyBytes::new(py, &png), d))
    }

    #[pyo3(signature = (mode=None))]
    pub fn render_sheet_png<'py>(
        &mut self,
        py: Python<'py>,
        mode: Option<&str>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
        let world = self
            .world
            .clone()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let rmode = match mode {
            Some(m) => RenderMode::from_name(m)
                .ok_or_else(|| PyValueError::new_err(format!("unknown render mode '{m}'")))?,
            None => self.mode,
        };
        let cuts = (self.cuts_min, self.cuts);
        let renderer = self.ensure_renderer()?;
        let (img, gpu_ms) = renderer
            .render_sheet(&world, cuts, rmode)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let png = encode_png(&img)?;
        let d = self.stats_dict(py, Some(gpu_ms))?;
        Ok((PyBytes::new(py, &png), d))
    }

    #[pyo3(signature = (frames=12, elevation_deg=22.0, mode=None))]
    pub fn render_turntable_rgb<'py>(
        &mut self,
        py: Python<'py>,
        frames: usize,
        elevation_deg: f32,
        mode: Option<&str>,
    ) -> PyResult<(Bound<'py, PyList>, u32, u32, Bound<'py, PyDict>)> {
        let world = self
            .world
            .clone()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let rmode = match mode {
            Some(m) => RenderMode::from_name(m)
                .ok_or_else(|| PyValueError::new_err(format!("unknown render mode '{m}'")))?,
            None => self.mode,
        };
        let cuts = (self.cuts_min, self.cuts);
        let renderer = self.ensure_renderer()?;
        let (imgs, gpu_ms) = renderer
            .render_turntable(&world, frames, elevation_deg, cuts, rmode)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let w = imgs.first().map(|i| i.width()).unwrap_or(self.width);
        let h = imgs.first().map(|i| i.height()).unwrap_or(self.height);
        let list = PyList::empty(py);
        for img in imgs {
            list.append(PyBytes::new(py, img.as_raw()))?;
        }
        let d = self.stats_dict(py, Some(gpu_ms))?;
        Ok((list, w, h, d))
    }

    #[pyo3(signature = (t0=0.0, t1=None, frames=12, mode=None))]
    pub fn render_play_rgb<'py>(
        &mut self,
        py: Python<'py>,
        t0: f32,
        t1: Option<f32>,
        frames: usize,
        mode: Option<&str>,
    ) -> PyResult<(Bound<'py, PyList>, u32, u32, Bound<'py, PyDict>)> {
        if self.project.screen.is_empty() {
            return Err(PyValueError::new_err("no screen defined"));
        }
        let end_t = t1.unwrap_or_else(|| {
            self.world
                .as_ref()
                .map(|w| w.timeline.duration)
                .unwrap_or(6.0)
        });
        let rmode = match mode {
            Some(m) => RenderMode::from_name(m)
                .ok_or_else(|| PyValueError::new_err(format!("unknown render mode '{m}'")))?,
            None => self.mode,
        };
        let n = frames.clamp(2, 120);
        let cuts = (self.cuts_min, self.cuts);
        let saved_view = self.view;
        let _ = self.ensure_renderer()?;
        let list = PyList::empty(py);
        let mut total_ms = 0.0;
        let mut w_out = self.width;
        let mut h_out = self.height;
        for i in 0..n {
            let frac = i as f32 / (n - 1).max(1) as f32;
            let t = t0 + (end_t - t0) * frac;
            let world = self
                .compiler
                .compile(&self.project, &self.project.screen, t)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let view = saved_view.unwrap_or_else(|| default_view(&world));
            let (img, ms) = self
                .renderer
                .as_mut()
                .unwrap()
                .render(&world, view, cuts, rmode)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            w_out = img.width();
            h_out = img.height();
            total_ms += ms;
            list.append((t, PyBytes::new(py, img.as_raw())))?;
        }
        let d = self.stats_dict(py, Some(total_ms))?;
        Ok((list, w_out, h_out, d))
    }

    #[pyo3(signature = (width=384, height=384, spp=16, bounces=5))]
    pub fn pathtrace_png<'py>(
        &mut self,
        py: Python<'py>,
        width: u32,
        height: u32,
        spp: u32,
        bounces: u32,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
        let world = self
            .world
            .clone()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let view = self.view.unwrap_or_else(|| default_view(&world));
        let _ = self.ensure_renderer()?;
        let r = self.renderer.as_ref().unwrap();
        if self.pathtracer.is_none() {
            self.pathtracer = Some(PathTracer::new(&r.ctx));
        }
        let pt = self.pathtracer.as_ref().unwrap();
        let space = self.space.as_ref().unwrap();
        let (img, pt_ms) = pt
            .render(&r.ctx, &world, space, view, width, height, spp, bounces)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let png = encode_png(&img)?;
        let d = self.stats_dict(py, Some(pt_ms))?;
        d.set_item("spp", spp)?;
        d.set_item("bounces", bounces)?;
        Ok((PyBytes::new(py, &png), d))
    }

    #[pyo3(signature = (path=""))]
    pub fn query_measure(&self, path: &str) -> PyResult<String> {
        let space = self
            .space
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        space
            .measure(path)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn query_pick(&self, px: f32, py_coord: f32) -> PyResult<String> {
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let space = self.space.as_ref().unwrap();
        let view = self.view.unwrap_or_else(|| default_view(world));
        space
            .pick(view, (self.cuts_min, self.cuts), px, py_coord, self.width, self.height)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (out_path, format=None))]
    pub fn export<'py>(
        &self,
        py: Python<'py>,
        out_path: &str,
        format: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let p = Path::new(out_path);
        let fmt = format
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("glb")
                    .to_lowercase()
            });
        let bytes = match fmt.as_str() {
            "glb" | "gltf" => export_glb(world, p),
            "usda" | "usd" => export_usda(world, p),
            "html" | "htm" => export_html(world, &world.screen, p),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported export format '{other}'"
                )))
            }
        }
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("path", out_path)?;
        d.set_item("format", fmt)?;
        d.set_item("bytes", bytes)?;
        d.set_item("triangles", world.triangle_count)?;
        d.set_item("parts", world.instances.len())?;
        Ok(d)
    }

    #[pyo3(signature = (name=None))]
    pub fn source(&self, name: Option<&str>) -> PyResult<String> {
        match name {
            Some(n) => self
                .project
                .sources
                .get(n)
                .cloned()
                .ok_or_else(|| PyValueError::new_err(format!("unknown definition '{n}'"))),
            None => Ok(self.project.full_source()),
        }
    }

    pub fn definitions(&self) -> Vec<String> {
        self.project.order.clone()
    }

    pub fn screen(&self) -> String {
        self.project.screen.clone()
    }

    pub fn snapshot_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.project)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub fn load_snapshot_json<'py>(
        &mut self,
        py: Python<'py>,
        json_str: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let proj: Project = serde_json::from_str(json_str)
            .map_err(|e| PyValueError::new_err(format!("invalid snapshot JSON: {e}")))?;
        self.project = proj;
        self.view = None;
        if !self.project.screen.is_empty() {
            self.recompile()?;
        }
        self.stats_dict(py, None)
    }

    #[pyo3(signature = (format="jpeg", quality=85))]
    pub fn render_frame<'py>(
        &mut self,
        py: Python<'py>,
        format: &str,
        quality: u8,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
        let world = self
            .world
            .clone()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let view = self.view.unwrap_or_else(|| default_view(&world));
        let cuts = (self.cuts_min, self.cuts);
        let mode = self.mode;
        let renderer = self.ensure_renderer()?;
        let (img, gpu_ms) = renderer
            .render(&world, view, cuts, mode)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let fmt = format.to_lowercase();
        let bytes = match fmt.as_str() {
            "png" => encode_png(&img)?,
            "jpg" | "jpeg" => encode_jpeg(&img, quality)?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported frame format '{other}'"
                )))
            }
        };
        let d = self.stats_dict(py, Some(gpu_ms))?;
        d.set_item("format", fmt)?;
        Ok((PyBytes::new(py, &bytes), d))
    }

    pub fn camera_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("mode", self.mode.name())?;
        d.set_item("time", self.time)?;
        d.set_item("width", self.width)?;
        d.set_item("height", self.height)?;
        d.set_item("cuts_min", self.cuts_min.to_array())?;
        d.set_item("cuts_max", self.cuts.to_array())?;
        if let Some(ref w) = self.world {
            let v = self.view.unwrap_or_else(|| default_view(w));
            d.set_item("eye", v.eye.to_array())?;
            d.set_item("target", v.target.to_array())?;
            d.set_item("fov", if v.fov > 0.0 { v.fov } else { 45.0 })?;
            d.set_item("ortho", v.fov <= 0.0)?;
            d.set_item("span", v.span)?;
            d.set_item("duration", w.timeline.duration)?;
            d.set_item("fps", w.timeline.fps)?;
            d.set_item("looping", w.timeline.looping)?;
            d.set_item("bounds_min", w.bounds.min.to_array())?;
            d.set_item("bounds_max", w.bounds.max.to_array())?;
        }
        Ok(d)
    }

    pub fn scene_tree<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        let Some(ref world) = self.world else {
            return Ok(list);
        };
        for inst in &world.instances {
            let row = PyDict::new(py);
            let mat_name = world
                .materials
                .get(inst.material_id as usize)
                .map(|m| m.name.as_str())
                .unwrap_or("unknown");
            row.set_item("path", &inst.path)?;
            row.set_item("material", mat_name)?;
            row.set_item("triangles", inst.mesh.indices.len() / 3)?;
            row.set_item("bounds_min", inst.world_bounds.min.to_array())?;
            row.set_item("bounds_max", inst.world_bounds.max.to_array())?;
            row.set_item("include_in_bounds", inst.include_in_bounds)?;
            list.append(row)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (format="glb"))]
    pub fn export_bytes<'py>(&self, py: Python<'py>, format: &str) -> PyResult<Bound<'py, PyBytes>> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);

        let world = self
            .world
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no compiled world"))?;
        let fmt = format.to_lowercase();
        let ext = match fmt.as_str() {
            "glb" | "gltf" => "glb",
            "usda" | "usd" => "usda",
            "html" | "htm" => "html",
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported export format '{other}'"
                )))
            }
        };
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!(
            "spatial_studio_export_{}_{}.{ext}",
            std::process::id(),
            n
        ));
        let res = match ext {
            "glb" => export_glb(world, &tmp),
            "usda" => export_usda(world, &tmp),
            "html" => export_html(world, &world.screen, &tmp),
            _ => unreachable!(),
        };
        let bytes = match res {
            Ok(_) => {
                let data = std::fs::read(&tmp)
                    .map_err(|e| PyRuntimeError::new_err(format!("export read failed: {e}")));
                let _ = std::fs::remove_file(&tmp);
                data?
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(PyRuntimeError::new_err(e.to_string()));
            }
        };
        Ok(PyBytes::new(py, &bytes))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StudioEngine>()?;
    Ok(())
}
