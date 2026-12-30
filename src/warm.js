import * as T from "three";

const pause = (ms) => new Promise((done) => setTimeout(done, ms));

// Compiles an object's shaders off the main thread before it joins the scene.
// The program key depends on the render target, the lights and the fog, so each
// material is compiled against what it will really be drawn into.
export function warmer(renderer, scene, camera, target, painted) {
  const shadow = new T.WebGLRenderTarget(1, 1),
    kept = new WeakSet();
  function compile(object, into, fog) {
    const before = renderer.getRenderTarget(),
      air = scene.fog;
    scene.fog = fog;
    renderer.setRenderTarget(into);
    renderer.compile(object, camera, object === scene ? null : scene);
    renderer.setRenderTarget(before);
    scene.fog = air;
  }
  // Stand-ins that select the same depth programs as the shadow pass.
  function depths(object) {
    const group = new T.Group(),
      seen = new Set();
    object.traverse((mesh) => {
      if (!mesh.isMesh || !mesh.castShadow) return;
      const { geometry, material } = mesh;
      const shapes = geometry.morphAttributes.position?.length || 0;
      const side =
        material.shadowSide ??
        [T.BackSide, T.FrontSide, T.DoubleSide][material.side];
      const key = [mesh.isSkinnedMesh, shapes, side].join();
      if (seen.has(key)) return;
      seen.add(key);
      const stand = mesh.clone(false);
      stand.material = new T.MeshDepthMaterial({ side });
      group.add(stand);
    });
    return group;
  }
  return async (object) => {
    await painted;
    compile(object, target, scene.fog);
    compile(depths(object), shadow, null);
    const limit = performance.now() + 20000;
    while (
      !renderer.info.programs.every((p) => p.isReady()) &&
      performance.now() < limit
    )
      await pause(8);
    // One extra reference keeps a program when the last person using it leaves.
    for (const p of renderer.info.programs)
      if (!kept.has(p)) {
        kept.add(p);
        p.usedTimes++;
      }
  };
}
