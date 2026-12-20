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
