"""Blender: a fitted head seen by its solved cameras, lit from N directions one at a time.
  blender -b --factory-startup -P tools/light_set.py -- <person> [lights] [pixels]
Writes out/<person>/<view>-lights.npz: `set` (N, H, W, 3: diffuse red scatter, shine, diffuse blue), `dirs`, `position`. The head is plain: a wrong light cannot hide in a texture."""
import bpy, sys, json, time, math, os
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix, Vector
arg = sys.argv[sys.argv.index('--')+1:]; who = arg[0]; n = int(arg[1]) if len(arg) > 1 else 96; res = int(arg[2]) if len(arg) > 2 else 512
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src, out = f'{ROOT}/inputs/people/{who}', f'{ROOT}/out/{who}'; os.makedirs(out, exist_ok=True)
fit = np.load(src+'/fit.npz', allow_pickle=False); cams = json.load(open(src+'/cameras.json'))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; tmp = f'{out}/_shot.exr'
m = bpy.data.meshes.new('h'); m.from_pydata(fit['verts'].tolist(), [], fit['faces'].tolist()); m.shade_smooth()
o = bpy.data.objects.new('h', m); sc.collection.objects.link(o)
c = bpy.data.cameras.new('c'); c.sensor_width = 36; c.clip_start = .01; co = bpy.data.objects.new('c', c); sc.collection.objects.link(co); sc.camera = co
sc.render.engine = 'CYCLES'; p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = os.environ.get('CYCLES_BACKEND', 'OPTIX'); p.get_devices()
for d in p.devices: d.use = d.type == p.compute_device_type
sc.cycles.device = 'GPU'; sc.render.use_persistent_data = True; sc.render.resolution_x = sc.render.resolution_y = res; sc.render.filepath = tmp
f = sc.render.image_settings; f.file_format = 'OPEN_EXR'; f.color_mode = 'RGB'; f.color_depth = '16'; f.exr_codec = 'NONE'; sc.view_settings.view_transform = 'Raw'
w = bpy.data.worlds.new('w'); sc.world = w; w.color = (0, 0, 0)
def mat(name):
    a = bpy.data.materials.new(name); a.use_nodes = True; a.node_tree.nodes.clear(); return a, a.node_tree.nodes, a.node_tree.links, a.node_tree.nodes.new('ShaderNodeOutputMaterial')
def shot(kind=oiio.HALF): bpy.ops.render.render(write_still=True); i = oiio.ImageInput.open(tmp); a = i.read_image(0, 0, 0, 3, oiio.FLOAT); i.close(); return np.asarray(a)[..., :3]
place, N, L, O = mat('place'); g = N.new('ShaderNodeNewGeometry'); e = N.new('ShaderNodeEmission'); L.new(g.outputs['Position'], e.inputs[0]); L.new(e.outputs[0], O.inputs[0])
skin, N, L, O = mat('skin'); b = N.new('ShaderNodeBsdfPrincipled'); L.new(b.outputs[0], O.inputs[0])
# red and blue carry the light through the skin, green has none of it: what it shows is shine
for k, v in {'Base Color': (.6, 0, .3, 1), 'Roughness': .5, 'IOR': 1.4, 'Subsurface Weight': 1, 'Subsurface Scale': .001, 'Subsurface Radius': (2.5, .9, .5)}.items(): b.inputs[k].default_value = v
s = bpy.data.lights.new('s', 'SUN'); s.energy = math.pi; s.angle = math.radians(24); so = bpy.data.objects.new('s', s); sc.collection.objects.link(so); so.rotation_mode = 'QUATERNION'
i = np.arange(n)+.5; z = 1-2*i/n; ph = math.pi*(1+5**.5)*i; r = np.sqrt(1-z*z); dirs = np.c_[r*np.cos(ph), r*np.sin(ph), z]
for view, cam in cams.items():
    T = time.time(); R, t, K = (np.array(cam[k]) for k in 'RtK'); c.lens = 36*K[0, 0]/cam['width']
    M = np.eye(4); M[:3, :3] = R.T@np.diag([1, -1, -1]); M[:3, 3] = -R.T@t; co.matrix_world = Matrix(M.tolist())
    f.color_depth = '32'; m.materials.clear(); m.materials.append(place); sc.cycles.samples = 1; sc.cycles.use_denoising = False; sc.cycles.filter_width = .01; pos = shot()
    f.color_depth = '16'; m.materials.clear(); m.materials.append(skin); sc.cycles.samples = 24; sc.cycles.use_adaptive_sampling = False; sc.cycles.filter_width = 1.5; sc.cycles.max_bounces = 3; got = []
    for d in dirs: so.rotation_quaternion = Vector(d).to_track_quat('Z', 'Y'); got.append(shot().astype(np.float16))
    np.savez(f'{out}/{view}-lights.npz', set=np.stack(got), dirs=dirs, position=pos.astype(np.float32)); print('SET', who, view, f'{time.time()-T:.0f} s', flush=True)
os.remove(tmp)
