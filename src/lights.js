import * as T from "three";

// The night light of the balcony: a warm key from the hall, a cool rim over the lake and a little fill.
export function lights(scene) {
  scene.add(new T.HemisphereLight(0xfff3ef, 0xc0caff, 0.81));
  function light(color, power, x, y, z) {
    const l = new T.DirectionalLight(color, power);
    l.position.set(x, y, z);
    l.target.position.z = -5;
    scene.add(l, l.target);
    return l;
  }
  const key = light(0xffe5c5, 2.6, 6, 6, 2);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  Object.assign(key.shadow.camera, {
    left: -7,
    right: 7,
    top: 8,
    bottom: -8,
    near: 0.1,
    far: 29,
  });
  key.shadow.normalBias = 0.009;
  key.shadow.bias = -0.00025;
  light(0xb4d5ff, 2.35, -4, 4, -11);
  light(0xfff3df, 0.65, -3, 2, 4);
}
