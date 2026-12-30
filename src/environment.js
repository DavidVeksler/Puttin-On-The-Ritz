import { contactShader, soles } from "./contact";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { Reflector } from "three/addons/objects/Reflector.js";

const R = 42;
const TAU = Math.PI * 2;
// ImageBitmap decodes off the main thread. An <img> would decode during the upload.
const pictures = [];
function picture(file, width) {
  const tex = new THREE.Texture();
  tex.colorSpace = THREE.SRGBColorSpace;
  const load = async () => {
    const url = "/environment/" + file;
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(file + " " + response.status);
      tex.image = await createImageBitmap(await response.blob(), {
        imageOrientation: "flipY",
        premultiplyAlpha: "none",
        ...(width && { resizeWidth: width, resizeQuality: "high" }),
      });
      tex.flipY = false;
      tex.onUpdate = () => tex.image.close();
    } catch {
      // Older browsers lack some of these options.
      tex.image = await new THREE.ImageLoader().loadAsync(url);
    }
    tex.needsUpdate = true;
  };
  pictures.push(load());
  return tex;
}

// Concordia rotor one's azimuthal projection, tilted down to the lake.
function night(scene, width) {
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(82, 48, 24),
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: { uDeep: { value: picture("night-1.avif", width) } },
      vertexShader: `
      varying vec3 face;
      void main(){
        face = position;
        gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * position,1.);
        gl_Position.z = gl_Position.w;
      }`,
      fragmentShader: `
      varying vec3 face;
      uniform sampler2D uDeep;
      float hash31(vec3 p) {
        p = fract(p * vec3(443.897, 441.423, 437.195));
        p += dot(p, p.yzx + 19.19);
        return fract((p.x + p.y) * p.z);
      }
      void main() {
        vec3 f=normalize(face);
        vec3 sd=vec3(.952334*f.z-.305059*f.y,.952334*f.y+.305059*f.z,f.x);
        float th = acos(clamp(-sd.x, -1.0, 1.0));
        vec2 q = vec2(sd.z, sd.y) * (th / max(sin(th), 1e-4));
        vec2 duv = q / vec2(1.25,1.) * 0.5 + 0.5;
        vec2 e = smoothstep(vec2(0.0), vec2(0.12), min(duv,1.-duv));
        float deepEdge = e.x * e.y * step(-0.5, -sd.x);
        vec3 sky=vec3(.0016,.0032,.0085)*(1.+3.*exp(-6.*abs(f.y)));
        sky += texture2D(uDeep, duv).rgb * vec3(.16,.19,.32)*deepEdge;
        vec3 p = sd * 155.;
        vec3 ip = floor(p);
        vec3 fp = p - ip - 0.5;
        float h = hash31(ip);
        vec3 jitter = vec3(hash31(ip + 3.1), hash31(ip + 7.7), hash31(ip + 11.3)) - 0.5;
        float dist = length(fp - jitter * 0.55);
        float star = (1.-smoothstep(0., .19, dist))*pow(max(0.,(h-.75)*4.),4.);
        sky += vec3(.85,.92,1.1)*star*2.;
        gl_FragColor=vec4(sky,1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
    }),
  );
  dome.frustumCulled = false;
  dome.renderOrder = 10;
  scene.add(dome);
}

// Stable bay, floor and apartment IDs from end-wall-windows.ts.
function mix32(a, b) {
  let h = (Math.imul(a, 0x9e3779b1) ^ Math.imul(b, 0x85ebca77)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) >>> 0;
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39) >>> 0;
  return (h ^ (h >>> 15)) >>> 0;
}

function architecture(scene) {
  const batches = new Map();
  const frame = new THREE.Object3D();
  const local = new THREE.Object3D();
  const solid = (color) => new THREE.MeshBasicMaterial({ color });
  const amber = solid(new THREE.Color(3.5, 1.8, 0.56));
  const bronze = solid(0xb0814b),
    edge = solid(0x756249);
  const liner = solid(0x253046),
    recess = solid(0x0c1223),
    stone = solid(0x37445b);
  const basalt = new THREE.MeshStandardMaterial({
    color: 0x191f2c,
    metalness: 0.52,
    roughness: 0.27,
  });
  const brass = new THREE.MeshStandardMaterial({
    color: 0xd0a363,
    metalness: 0.66,
    roughness: 0.29,
  });
  function box(m, x, y, z, w, h, d, angle = 0) {
    local.position.set(x, y, z);
    local.rotation.z = angle;
    local.scale.set(w, h, d);
    local.updateMatrix();
    if (!batches.has(m)) batches.set(m, []);
    batches
      .get(m)
      .push(new THREE.Matrix4().multiplyMatrices(frame.matrix, local.matrix));
  }
  // Six slabs per bay. Every fourth pilaster carries the larger hanger.
  const N = 32,
    span = 2 * R * Math.tan(Math.PI / N);
  const windows = [],
    tones = [];
  for (let i = 0; i < N; i++) {
    const yaw = (TAU * i) / N;
    frame.position.set(-Math.sin(yaw) * R, 0, -Math.cos(yaw) * R);
    frame.rotation.y = yaw;
    frame.updateMatrix();
    box(liner, 0, 3, -0.32, span + 0.24, 8.6, 0.6);
    box(recess, 0, -0.39, 0.15, span, 0.91, 0.45);
    for (const y of [0.08, 0.16, 3.91, 3.99])
      box(bronze, 0, y, 0.42, span, 0.04, 0.05);
    for (const y of [0, 3.8]) box(stone, 0, y, 0.21, span, 0.14, 0.36);
    for (let j = 0; j < 3; j++) {
      box(stone, 0, 7.27 + j * 0.115, 0.15, span, 0.12, 0.31 + j * 0.19);
      box(edge, 0, 7.32 + j * 0.115, 0.31 + j * 0.095, span, 0.027, 0.04);
    }
    const heavy = i % 4 === 2;
    const w = heavy ? 0.76 : 0.39;
    box(recess, -span / 2, 3.42, 0.27, w + 0.22, 8.35, 0.65);
    box(stone, -span / 2, 3.5, 0.64, w, 7.93, 0.15);
    for (const s of [-1, 1]) {
      box(edge, -span / 2 + s * w * 0.35, 3.6, 0.73, 0.038, 7.67, 0.05);
      if (heavy)
        box(amber, -span / 2 + s * 0.09, 3.65, 0.74, 0.056, 6.93, 0.04);
    }
    for (let row = 0; row < 4; row++) {
      const y = 0.99 + row * 1.76;
      box(recess, 0, y, 0.01, span - 0.48, 1.44, 0.09);
      box(stone, 0, y - 0.69, 0.14, span - 0.58, 0.12, 0.31);
      for (let col = 0; col < 3; col++) {
        const id = mix32(i + 4096, row * 16 + col);
        const light = mix32(id, 4) / 4294967296;
        const x = (col - 1) * 2.49;
        const g = new THREE.PlaneGeometry(2.24, 1.26);
        const uv = g.attributes.uv;
        const tile = mix32(id, 2) % 16;
        for (let k = 0; k < 4; k++)
          uv.setXY(
            k,
            ((tile % 4) + 0.025 + 0.95 * uv.getX(k)) / 4,
            (3 - Math.floor(tile / 4) + 0.02 + 0.96 * uv.getY(k)) / 4,
          );
        g.translate(x, y, 0.072).applyMatrix4(frame.matrix);
        windows.push(g);
        const warm = mix32(id, 9) % 6 !== 0;
        const lamp = warm
          ? new THREE.Color(1, 0.59, 0.27)
          : new THREE.Color(0.46, 0.7, 1);
        tones.push(
          lamp.multiplyScalar(light < 0.36 ? 0.016 : 0.093 + light ** 6 * 0.8),
        );
        for (const side of [-1, 1]) {
          box(liner, x + side * 1.19, y, 0.17, 0.15, 1.34, 0.2);
          box(recess, x + side * 0.37, y, 0.09, 0.032, 1.27, 0.03);
        }
        box(recess, x, y + 0.32, 0.09, 2.24, 0.035, 0.03);
      }
    }
  }
  const vertices = [],
    uvs = [],
    rgb = [];
  windows.forEach((g, i) => {
    for (const j of g.index.array) {
      vertices.push(
        ...new THREE.Vector3()
          .fromBufferAttribute(g.attributes.position, j)
          .toArray(),
      );
      uvs.push(
        ...new THREE.Vector2()
          .fromBufferAttribute(g.attributes.uv, j)
          .toArray(),
      );
      rgb.push(...tones[i].toArray());
    }
  });
  const glazing = new THREE.BufferGeometry();
  glazing.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  glazing.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  glazing.setAttribute("color", new THREE.Float32BufferAttribute(rgb, 3));
  scene.add(
    new THREE.Mesh(
      glazing,
      new THREE.MeshBasicMaterial({
        map: picture("rooms.webp"),
        vertexColors: true,
      }),
    ),
  );

  frame.matrix.identity();
  box(basalt, 0, -0.137, -6, 3.3, 0.27, 12);
  const stage = new THREE.MeshStandardMaterial({
    color: 0x171c2a,
    metalness: 0.34,
    roughness: 0.56,
  });
  stage.onBeforeCompile = (p) => {
    p.uniforms.uSoles = { value: soles };
    p.vertexShader =
      "varying vec3 vFloor;\n" +
      p.vertexShader.replace(
        "#include <begin_vertex>",
        `
      #include <begin_vertex>
      vFloor=(modelMatrix*instanceMatrix*vec4(position,1.)).xyz;
    `,
      );
    p.fragmentShader =
      "varying vec3 vFloor;\n" +
      contactShader +
      p.fragmentShader.replace(
        "#include <opaque_fragment>",
        "outgoingLight*=underSoles(vFloor.xz);\n#include <opaque_fragment>",
      );
  };
  box(stage, 0, -0.078, -18.08, 20, 0.156, 12.16);
  // The high back of the shell screens the busy rooms behind the faces.
  const shell = new THREE.Mesh(
    new THREE.CircleGeometry(3.05, 96, 0, Math.PI),
    recess.clone(),
  );
  shell.material.side = THREE.DoubleSide;
  shell.position.set(0, 1.33, -15.8);
  scene.add(shell);
  box(recess, 0, 0.665, -15.88, 6.1, 1.33, 0.16);
  // Instanced and single meshes need different programs, so they do not share a material.
  const rings = [bronze.clone(), brass.clone()];
  for (let j = 0; j < 4; j++) {
    const radius = 3.05 - j * 0.087;
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(radius, j < 2 ? 0.018 : 0.034, 6, 96, Math.PI),
      rings[j < 2 ? 0 : 1],
    );
    ring.position.set(0, 1.33, -15.76);
    scene.add(ring);
    for (const s of [-1, 1])
      box(
        j < 2 ? bronze : brass,
        s * radius,
        0.665,
        -15.76,
        j < 2 ? 0.036 : 0.068,
        1.33,
        0.06,
      );
  }
  for (const s of [-1, 1]) {
    for (let j = 0; j < 24; j++) {
      const h = 1.33 + Math.sqrt(2.65 ** 2 - (j * 0.11) ** 2);
      box(basalt, s * (0.055 + j * 0.11), h / 2, -15.77, 0.052, h, 0.035);
    }
    for (let j = 0; j < 4; j++) {
      const x = s * (3.25 + j * 0.46),
        h = 2.93 - 0.37 * j;
      box(basalt, x, h / 2, -15.86, 0.45, h, 0.25);
      for (const a of [-1, 1])
        box(bronze, x + a * 0.105, h / 2, -15.714, 0.026, h, 0.027);
    }
    // Twin service walks tie the balcony's back corners to the wall.
    box(basalt, s * 8.2, -0.29, -32.97, 2.78, 0.56, 18.66);
    for (const a of [-1, 1]) {
      box(edge, s * 8.2 + a * 1.32, 1, -32.97, 0.062, 0.05, 18.66);
      for (let i = 0; i < 12; i++)
        box(stone, s * 8.2 + a * 1.32, 0.5, -24.22 - i * 1.5, 0.064, 1, 0.064);
    }
  }
  // A pair of recessed entrances conceal the change of cast at either wing.
  for (const s of [-1, 1]) {
    box(basalt, s * 8.45, 1.79, -12.08, 3.09, 3.58, 0.16);
    box(basalt, s * 8.45, 1.79, -14.91, 3.09, 3.58, 0.16);
    box(basalt, s * 8.45, 3.53, -13.5, 3.09, 0.1, 2.86);
    box(basalt, s * 9.8, 1.79, -13.5, 0.23, 3.58, 2.86);
    for (let i = 0; i < 8; i++)
      box(edge, s * (7.8 + i * 0.25), 1.8, -11.97, 0.045, 3.53, 0.08);
    for (const z of [-0.54, -5.5, -10.8]) {
      box(basalt, s * 1.23, -0.55, z, 0.34, 0.7, 0.35);
      box(brass, s * 1.23, -0.31, z, 0.44, 0.16, 0.46);
    }
    box(basalt, s * 1.25, -0.32, -6, 0.26, 0.19, 11.6);
    box(bronze, s * 1.649, -0.218, -6, 0.01, 0.011, 12);
    box(basalt, s * 9.67, 1.79, -12.14, 0.64, 3.58, 1.03);
    for (let j = 0; j < 3; j++) {
      const x = s * (6.87 + j * 0.27);
      const h = 2.85 + j * 0.3;
      box(brass, x, h / 2, -12.08, 0.22, h, 0.23);
      box(amber, x, h / 2, -11.947, 0.045, h, 0.026);
    }
    for (const offset of [0, 0.048]) {
      box(amber, s * (1.598 - offset), 0.002, -6, 0.024, 0.006, 11.98);
      box(bronze, s * 1.645, -0.076 - offset, -6, 0.016, 0.024, 12);
      box(amber, 0, -0.076 - offset, 0.002, 3.29, 0.024, 0.015);
      box(amber, s * 5.801, -0.115 - offset, -11.993, 8.3, 0.024, 0.016);
    }
    for (let j = 0; j < 12; j++) {
      const z = -(j + 0.5);
      box(brass, s * 1.621, 0.008, z, 0.06, 0.025, 0.13);
      box(amber, s * 1.621, 0.022, z, 0.036, 0.006, 0.08);
    }
  }
  for (const [m, parts] of batches) {
    const set = new THREE.InstancedMesh(
      new THREE.BoxGeometry(),
      m,
      parts.length,
    );
    set.receiveShadow = m === stage;
    parts.forEach((matrix, i) => set.setMatrixAt(i, matrix));
    scene.add(set);
  }
}

// Soft glow centred on the actual lamp globes. The Sprite material depth
// tests against the performers and the balcony railings.
function lanterns(scene) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(255,242,191,1)");
  g.addColorStop(0.16, "rgba(255,192,98,.42)");
  g.addColorStop(0.48, "rgba(255,165,71,.088)");
  g.addColorStop(1, "rgba(255,149,19,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const light = new THREE.SpriteMaterial({
    map,
    // Blended in linear light, so less of it gives the same glow.
    color: new THREE.Color().setScalar(0.6),
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  for (const s of [-1, 1])
    for (const x of [-1, -12.8]) {
      const flare = new THREE.Sprite(light);
      flare.position.set(s * 6.9 * 1.33, 3.2, -12 + ((x - 1) * 12) / 14.8);
      flare.scale.setScalar(3.35);
      scene.add(flare);
    }
}

function balcony(scene) {
  lanterns(scene);
  return new GLTFLoader()
    .setMeshoptDecoder(MeshoptDecoder)
    .loadAsync("/environment/balcony.glb")
    .then(({ scene: kit }) => {
      // Widen only the platform and preserve the neck of the cantilever.
      kit.traverse((o) => {
        if (!o.isMesh) return;
        const m = o.material;
        if (m.name === "lamp")
          o.material = new THREE.MeshBasicMaterial({
            color: new THREE.Color(5, 3.3, 1.56),
          });
        else if (m.name === "glass") {
          m.transparent = true;
          m.opacity = 0.035;
          m.depthWrite = false;
          m.forceSinglePass = true;
        } else m.color.multiplyScalar(0.23);
      });
      kit.rotation.y = -Math.PI / 2;
      kit.scale.set(12 / 14.8, 1, 1.33);
      kit.position.set(0, -0.85, -12 - 12 / 14.8);
      scene.add(kit);
    });
}
// Gravity waves from Concordia src/water/waves.ts, in metres and seconds.
const waves = `
#ifndef LAKE_WAVES
#define LAKE_WAVES
vec3 lakeWave(vec2 uv, float t, float shore, float px, vec2 k, float omega, float amp, float phase, float bend) {
  float kl = length(k);
  float a = amp * smoothstep(0.0, 9.0, shore * kl) * (1.0 - smoothstep(0.7, 2.2, px * kl));
  if (a <= 0.0) return vec3(0.0);
  float p = dot(k, uv) - omega * t + phase + bend;
  return a * vec3(cos(p), -k * sin(p));
}
vec3 lakeWaves(vec2 uv, float t, float shore, float px, vec2 bend) {
  return lakeWave(uv, t, shore, px, vec2(0.5092816, 0.6933593), 2.9022917, 0.0120000, 0.4000000, bend.x * 1.0000000)
    + lakeWave(uv, t, shore, px, vec2(1.3683109, -0.0245437), 3.6631461, 0.0115000, 2.1000000, bend.y * 1.5000000)
    + lakeWave(uv, t, shore, px, vec2(0.1840777, 2.0187187), 4.4608161, 0.0090000, 4.4000000, bend.x * 2.0000000)
    + lakeWave(uv, t, shore, px, vec2(2.6936703, 1.1351458), 5.3566609, 0.0070000, 1.2000000, bend.y * 2.5000000)
    + lakeWave(uv, t, shore, px, vec2(-0.7731263, 4.2644666), 6.5224863, 0.0040000, 5.3000000, bend.x * 3.0000000)
    + lakeWave(uv, t, shore, px, vec2(5.7861755, -2.1107576), 7.7742146, 0.0026000, 3.3000000, bend.y * 3.5000000);
}
#endif`;

// The lake and the polished deck share one reflection pass. The lake surface
// sits below the optical plane and its waves break up the reflected image.
function lake(
  scene,
  [textureWidth, textureHeight, multisample] = [768, 512, 0],
) {
  const uniforms = {
    ...Reflector.ReflectorShader.uniforms,
    clock: { value: 0 },
  };
  const water = new Reflector(new THREE.CircleGeometry(R + 1, 96), {
    textureWidth,
    textureHeight,
    multisample,
    shader: {
      uniforms,
      vertexShader: `
        uniform mat4 textureMatrix;
        varying vec3 world;
        varying vec4 projected;
        void main(){
          world=(modelMatrix*vec4(position,1.)).xyz;
          projected=textureMatrix*vec4(position,1.);
          gl_Position=projectionMatrix*modelViewMatrix*vec4(position.xy,-.62,1.);
        }`,
      fragmentShader: `
        varying vec4 projected;
        varying vec3 world;
        uniform sampler2D tDiffuse;
        uniform float clock;
        ${waves}
        void main(){
          vec2 uv=world.xz;
          float px=max(length(dFdx(uv)),length(dFdy(uv)));
          vec2 warp=sin(uv.yx*2.25+clock*.6626797)*.33;
          vec3 sw=lakeWaves(uv,clock,42.-length(uv),px,warp);
          vec3 small=lakeWaves(uv.yx*5.,clock*2.,10.,px*4.,warp);
          vec2 slope=sw.yz+small.zy*.65;
          vec3 n=normalize(vec3(slope.x,1.,slope.y));
          vec3 v=normalize(cameraPosition-world+vec3(0.,.62,0.));
          float facing=clamp(dot(n,v),0.,1.);
          vec2 sampleAt=projected.xy/projected.w+slope*vec2(.27,.94);
          vec3 env=texture2D(tDiffuse,clamp(sampleAt,.001,.999)).rgb;
          vec3 body=vec3(.003,.018,.029)*(1.+sw.x*5.);
          float fresnel=.075+.81*pow(1.-facing,4.);
          gl_FragColor=vec4(mix(body,env*vec3(.81,.88,1.),fresnel),1.);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    },
  });
  water.rotation.x = -Math.PI / 2;
  water.renderOrder = -10;
  scene.add(water);
  const runway = new THREE.MeshStandardMaterial({
    color: 0x202432,
    metalness: 0.38,
    roughness: 0.41,
  });
  runway.onBeforeCompile = (p) => {
    p.uniforms.uSoles = { value: soles };
    p.uniforms.reflected = water.material.uniforms.tDiffuse;
    p.uniforms.deckMatrix = water.material.uniforms.textureMatrix;
    p.vertexShader =
      "uniform mat4 deckMatrix; varying vec4 reflectedUV; varying vec3 wp;\n" +
      p.vertexShader.replace(
        "#include <begin_vertex>",
        `
      #include <begin_vertex>
      wp=(modelMatrix * vec4(position,1.)).xyz;
      reflectedUV=deckMatrix*vec4(wp.x,-wp.z,0.,1.);
    `,
      );
    p.fragmentShader =
      "uniform sampler2D reflected; varying vec4 reflectedUV; varying vec3 wp;\n" +
      contactShader +
      p.fragmentShader.replace(
        "#include <opaque_fragment>",
        `
      outgoingLight*=underSoles(wp.xz);
      vec2 uv=reflectedUV.xy/reflectedUV.w;
      vec3 ray=normalize(cameraPosition-wp);
      float grazing=pow(1.-max(ray.y,0.),4.);
      float blur=.0015+.002*grazing;
      vec3 reflection=texture2D(reflected,uv).rgb*0.4;
      reflection+=.15*(texture2D(reflected,uv+vec2(blur,0.)).rgb+texture2D(reflected,uv-vec2(blur,0.)).rgb+
        texture2D(reflected,uv+vec2(0.,blur)).rgb+texture2D(reflected,uv-vec2(0.,blur)).rgb);
      outgoingLight+=min(vec3(1.),reflection)*(.095+.19*grazing);
      outgoingLight+=vec3(.21,.081,.024)*exp(-max(0.,1.54-abs(wp.x))*13.);
      float seam=abs(fract(wp.z/1.5+.5)-.5);
      outgoingLight*=mix(.74,1.,smoothstep(0.,.002+fwidth(seam),seam));
      #include <opaque_fragment>
    `,
      );
  };
  const deck = new THREE.Mesh(new THREE.PlaneGeometry(3.29, 12), runway);
  deck.rotation.x = -Math.PI / 2;
  deck.position.z = -6;
  deck.receiveShadow = true;
  scene.add(deck);
  // The caller draws the reflection before the frame, not inside it.
  const mirror = water.onBeforeRender;
  water.onBeforeRender = () => {};
  function reflect(renderer, camera) {
    deck.visible = false;
    try {
      mirror.call(water, renderer, scene, camera);
    } finally {
      deck.visible = true;
    }
  }
  // Ignore timeline seeks and loop resets so the lake never jumps.
  let last;
  return {
    reflect,
    at(time) {
      water.material.uniforms.clock.value = time;
    },
    tick(time) {
      const dt = time - last;
      last = time;
      if (dt > 0 && dt < 0.5) {
        const clock = water.material.uniforms.clock;
        clock.value = (clock.value + dt) % 1024;
      }
    },
  };
}

// `ready` settles once the balcony and both pictures are in place.
export function buildEnvironment(scene, { skyWidth, mirror } = {}) {
  night(scene, skyWidth);
  architecture(scene);
  const kit = balcony(scene);
  return { ...lake(scene, mirror), ready: Promise.all([kit, ...pictures]) };
}
