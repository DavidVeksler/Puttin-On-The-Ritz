import * as T from "three";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";

// Every frame is drawn into this linear HDR target and tone mapped in one last pass, so
// the stage, its reflection and the close-ups share one set of shader programs. Only
// close-ups use the depth buffer to blur what lies behind the face.
export function lens(renderer, scene, camera) {
  const size = new T.Vector2();
  const target = new T.WebGLRenderTarget(1, 1, {
    type: T.HalfFloatType,
    samples: 4,
    depthTexture: new T.DepthTexture(1, 1),
  });
  const material = new T.ShaderMaterial({
    uniforms: {
      strength: { value: 1 },
      frame: { value: target.texture },
      depth: { value: target.depthTexture },
      size: { value: size },
      focus: { value: 1 },
      near: { value: camera.near },
      far: { value: camera.far },
    },
    vertexShader: `varying vec2 coord;
 void main(){coord=uv;gl_Position=vec4(position.xy,0.,1.);}`,
    fragmentShader: `
 varying vec2 coord;
 uniform sampler2D frame,depth;
 uniform vec2 size;
 uniform float focus,near,far,strength;
 float distanceAt(vec2 p){
   float z=texture2D(depth,p).r;
   return near*far/(far-z*(far-near));
 }
 void main(){
   vec3 color=texture2D(frame,coord).rgb;
   float radius=strength>0.?strength*smoothstep(focus+.15,focus+3.,distanceAt(coord)):0.;
   if(radius>.01){
     float samples=1.;
     vec2 dir=vec2(1.,0.);
     for(int i=1;i<=28;i++){
       dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
       vec2 p=coord+dir*sqrt(float(i)/28.)*radius*.010*size.y/size;
       float weight=smoothstep(focus+.12,focus+.45,distanceAt(p));
       color+=weight*texture2D(frame,p).rgb;
       samples+=weight;
     }
     color*=mix(1.,.55,radius)/samples;
   }
   gl_FragColor=vec4(color,1.);
   #include <tonemapping_fragment>
   #include <colorspace_fragment>
 }`,
  });
  const quad = new FullScreenQuad(material);
  function draw(focus, strength, scale) {
    material.uniforms.strength.value = strength;
    renderer.getDrawingBufferSize(size).multiplyScalar(scale).floor();
    target.setSize(size.x, size.y);
    material.uniforms.focus.value = focus;
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    quad.render(renderer);
  }
  return { target, draw };
}
