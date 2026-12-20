use studio_ir::SceneCompiler;
use studio_lang::Project;

const SAMPLE_SCENE: &str = r#"
tex label 64 {
  clear #efe3c8
  rect #2b2118 0.1 0.1 0.8 0.8
  circle #8c2d23 0.5 0.5 0.2
}

mat painted {
  color = sample(label, u, v)
  rough = 0.45
}

mat bronze {
  let e = smooth(0.1, 0.6, curv)
  color = mix(#5a432b, #d8b058, e)
  rough = clamp(0.35 - e * 0.1, 0.1, 0.9)
  metal = 0.9
}

def sculpture {
  sdf bronze res=20 0 0.4 0 {
    smin 0.05 {
      ball 0 0 0 0.15
      capsule 0 -0.1 0 0 0.2 0 0.08
    }
  }
  subd bronze levels=1 0 0.1 0 {
    v -0.2 0 -0.2
    v  0.2 0 -0.2
    v  0.2 0  0.2
    v -0.2 0  0.2
    v -0.2 0.2 -0.2
    v  0.2 0.2 -0.2
    v  0.2 0.2  0.2
    v -0.2 0.2  0.2
    f 0 1 2 3
    f 7 6 5 4
    f 0 4 5 1
    f 1 5 6 2
    f 2 6 7 3
    f 3 7 4 0
  }
}

scene demo {
  timeline duration=4 fps=24 loop=1
  sky #182030 0.6 0.0 studio=1
  sun #fff2dc 2.5 -0.5 0.8 0.4
  box #444 0 -0.05 0 2 0.1 2 bevel=0.01
  decal painted 0 0.5 0.5 0.3 0.3
  joint arm 0 0.2 0 0 1 0 t*90 {
    sculpture
  }
}
"#;

#[test]
fn test_incremental_dag_and_spatial_queries() {
    let mut project = Project::from_source(SAMPLE_SCENE).expect("parse sample");
    let mut compiler = SceneCompiler::new();
    compiler.bake_ao_rays = 4;

    let w0 = compiler.compile(&project, "demo", 0.0).expect("cold compile");
    assert!(w0.triangle_count > 100);
    assert_eq!(w0.textures.len(), 1);
    assert_eq!(w0.stats.mesh_cache_hits, 0);
    assert!(w0.stats.mesh_cache_misses >= 4);

    // Recompile at a different time t=1.5s: meshes & textures must be 100% cache hits!
    let w1 = compiler.compile(&project, "demo", 1.5).expect("time scrub");
    assert_eq!(w1.stats.mesh_cache_misses, 0);
    assert!(w1.stats.mesh_cache_hits >= 4);
    assert_eq!(w1.stats.tex_cache_hits, 1);
    assert_ne!(w0.ir_hash, w1.ir_hash);

    // Surgical edit on decal position preserves all unrelated mesh/texture caches
    project
        .apply_edit("demo", "decal painted 0 0.5 0.5 0.3 0.3", "decal painted 0.2 0.5 0.5 0.3 0.3")
        .expect("surgical edit");
    let w2 = compiler.compile(&project, "demo", 0.0).expect("warm edit compile");
    assert_eq!(w2.stats.mesh_cache_misses, 0);
    assert_eq!(w2.stats.tex_cache_hits, 1);

    // BVH spatial query
    let space = w2.build_space();
    let report = space.measure("").expect("root measure");
    assert!(report.contains("root"));
    let sub = space.measure("arm:1").expect("sub measure");
    assert!(sub.contains("Support:"));
    assert!(sub.contains("Overlap:"));
}

const EXPRESSIVE_SCENE: &str = r#"
const ACCENT = #d9a441
const BASE_R = 0.25
fn wave(v) = 0.5 + 0.5 * sin(v * 360)
fn shrink(r, d) = r * (0.72 ** d)

tex gauge 128 {
  grad #111824 #06090f dir=v
  ring ACCENT 0.5 0.5 0.44 0.02
  arc #40d0ff 0.5 0.5 0.34 -120 60 0.025
  for a 0..330..30 {
    let c = cos(a)
    let s = sin(a)
    line #e8e0cf (0.5 + 0.37 * c) (0.5 + 0.37 * s) (0.5 + 0.42 * c) (0.5 + 0.42 * s) 0.01
  }
  text #ffffff 0.5 0.25 0.09 "STUDIO 4D" align=center
  text ACCENT 0.5 0.70 0.10 "OK-100%" align=center
}

mat dial_mat {
  color = sample(gauge, u, v)
  rough = remap(wave(u), 0, 1, 0.2, 0.45)
  emit = step(0.5, u) * 0.2
}

mat gold_accent ACCENT rough=0.25 metal=0.92
mat blue_paint #2a5d8a rough=0.35 metal=0.3

def twig depth=2 len=0.18 r=0.022 {
  cyl gold_accent 0 (len * 0.5) 0 r len (r * 0.7)
  if depth > 0 {
    at 0 len 0 rx=32 ry=40 {
      twig depth=(depth - 1) len=(len * 0.72) r=(shrink(r, 1))
    }
    at 0 len 0 rx=-28 ry=165 {
      twig depth=(depth - 1) len=(len * 0.72) r=(shrink(r, 1))
    }
  }
}

scene expressive_demo {
  sky #151c28 0.6 0.0 studio=1
  sun #fff2dc 2.5 -0.4 0.8 0.4
  camera 1.5 1.1 1.6 0 0.3 0 40

  group plinth {
    sdf gold_accent res=22 0 0.12 0 {
      sdiff 0.015 {
        cyl 0 0 0 BASE_R 0.16
        for a 0..300..60 {
          ball (BASE_R * cos(a)) 0.0 (BASE_R * sin(a)) 0.045
        }
      }
    }
  }

  radial 6 r=0.45 {
    box gold_accent 0 0.06 0 0.05 0.12 0.03 bevel=0.005
  }

  mirror x keep=1 {
    box gold_accent 0.32 0.20 0 0.08 0.08 0.08
  }

  paint blue_paint {
    grid 2 2 dx=0.22 dz=0.22 {
      cyl gold_accent 0 0.04 0 0.025 0.08
    }
  }

  at 0 0.20 0 {
    twig depth=2 len=0.16 r=0.02
  }

  decal dial_mat 0 0.30 0.35 0.24 0.24
}
"#;

#[test]
fn test_expressiveness_upgrades() {
    let project = Project::from_source(EXPRESSIVE_SCENE).expect("parse expressive scene");
    assert_eq!(project.screen, "expressive_demo");
    let mut compiler = SceneCompiler::new();
    compiler.bake_ao_rays = 4;

    let w0 = compiler.compile(&project, "expressive_demo", 0.0).expect("compile expressive scene");
    // Ensure texture rendered non-blank pixels (text + grad + arc)
    assert_eq!(w0.textures.len(), 1);
    let non_zero_alpha = w0.textures[0].rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
    assert_eq!(non_zero_alpha, 128 * 128);
    // Ensure recursive twig (1 + 2 + 4 = 7), radial (6), mirror (2), grid (4), plinth (1), decal (1) = 21 instances
    assert_eq!(w0.instances.len(), 21);
    // Verify warm compile keeps 0 mesh cache misses (including mirrored cached meshes!)
    let w1 = compiler.compile(&project, "expressive_demo", 0.5).expect("warm recompile");
    assert_eq!(w1.stats.mesh_cache_misses, 0);
    assert_eq!(w1.stats.tex_cache_hits, 1);
}

