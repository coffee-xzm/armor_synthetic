"""blender -b -Y blender/rmuc.blend --python-exit-code 1 -P tools/blender_clean_rmuc.py"""
import bpy, json, sys
from pathlib import Path
from mathutils import Vector, Matrix
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'tmp/rmuc_audit'
renders=out/'renders'
renders.mkdir(exist_ok=True,parents=True)
d=bpy.data
s=bpy.context.scene
assert Path(d.filepath).resolve()==root/'blender/rmuc.blend'
s.world=d.worlds.new('Arena')
s.world.use_nodes=True
next(n for n in s.world.node_tree.nodes if n.type=='BACKGROUND').inputs[0].default_value=(.55,.61,.7,1)
sun=d.objects.new('Key',d.lights.new('Key','SUN'))
s.collection.objects.link(sun)
sun.data.energy=2.3
sun.data.angle=.28
sun.rotation_euler=(.45,-.35,0)
cam=d.objects.new('Inspection',d.cameras.new('Inspection'))
s.collection.objects.link(cam)
s.camera=cam
s.render.engine='CYCLES'
s.cycles.device='CPU'
s.cycles.samples=3
s.cycles.max_bounces=2
s.cycles.use_denoising=True
s.render.resolution_percentage=100
s.render.resolution_x=960
s.render.resolution_y=540
s.render.image_settings.file_format='PNG'
s.render.film_transparent=False
cam.data.clip_start=.01

def view(name,pos,target,lens=30):
    cam.location=pos
    cam.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
    cam.data.lens=lens
    s.render.filepath=str(renders/(name+'.png'))
    bpy.ops.render.render(write_still=True)

audit=json.loads((out/'rmuc_audit.json').read_text())
raw=d.collections.new('Armor_Base_Outpost_Raw')
s.collection.children.link(raw)
anchors=[r for r in audit['meshes'] if 'plate' in r]
originals={r['name']:d.objects[r['name']] for r in anchors}
seen=set()
for r in anchors:
    name=r['name']
    src=originals[name]
    if name not in seen:
        o=src
        for col in list(o.users_collection): col.objects.unlink(o)
        seen.add(name)
    else: o=src.copy()
    raw.objects.link(o)
    o.parent=None
    o.rotation_mode='QUATERNION'
    o.matrix_world=Matrix(r['matrix'])
    o['assembly']=r['plate']
    o['classification']=r['classification']
    r['clean_object']=o.name
bpy.context.view_layer.update()
err=max(np.max(np.abs(np.array(d.objects[r['clean_object']].matrix_world)-r['matrix'])) for r in anchors)
assert err<2e-6 and len(raw.objects)==len(anchors)
assert sum(i.object.type=='MESH' for i in bpy.context.evaluated_depsgraph_get().object_instances)==len(audit['meshes'])
import bmesh
def subset(mesh,ids,keep):
    bm=bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if (v.index in ids)!=keep],context='VERTS')
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

body=d.objects['Mesh_6.007']
total=len(body.data.polygons)
removed=set()
faces=0
covers=d.collections.new('Armor_Slot_Covers')
s.collection.children.link(covers)
mat=d.materials.new('Slot matte')
mat.use_nodes=True
shader=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
shader.inputs[0].default_value=(.04,.048,.058,1)
shader.inputs['Roughness'].default_value=.85
for plate in audit['plates']:
    if 'embedded' in plate:
        e=plate['embedded']
        ids=set(e['vertices'])
        o=body.copy()
        o.data=body.data.copy()
        subset(o.data,ids,True)
        raw.objects.link(o)
        o.rotation_mode='QUATERNION'
        o.matrix_world=Matrix(e['matrix'])
        o['assembly']=plate['id']
        o['classification']=plate['classification']
        e['clean_object']=o.name
        removed.update(ids)
        faces+=len(o.data.polygons)
        continue
    mesh=d.meshes.new('Slot')
    bm=bmesh.new()
    bmesh.ops.create_cube(bm,size=1)
    for v in bm.verts:
        v.co=Vector([v.co.x*.139,v.co.y*(.135 if plate['classification']=='base_small_candidate' else .127),v.co.z*.011])
    bm.to_mesh(mesh)
    bm.free()
    cap=d.objects.new('Cover',mesh)
    covers.objects.link(cap)
    mesh.materials.append(mat)
    cap.matrix_world=Matrix(plate['axes_whn']).transposed().to_4x4()
    cap.location=plate['center']
    cap.modifiers.new('Soft edge','BEVEL').width=.003
subset(body.data,removed,False)
assert total*2==len(body.data.polygons)*2+faces
bpy.context.view_layer.update()
for plate in audit['plates']:
    if 'embedded' in plate:
        e=plate['embedded']
        err=max(err,np.max(np.abs(np.array(d.objects[e['clean_object']].matrix_world)-e['matrix'])))
assert err<2e-6
(out/'armor_anchors.json').write_text(json.dumps(dict(max_matrix_error=err,assemblies=audit['plates'],parts=anchors),indent=2))

# Copy flat CAD paints only for arena users. Keep the original slots on the plates.
paints={}
for o in list(d.objects):
    if o.type!='MESH' or 'assembly' in o: continue
    for slot in o.material_slots:
        m=slot.material
        if not m.name.startswith('Color_') or m.name not in audit['untextured']: continue
        if m.name not in paints:
            mat=m.copy()
            paints[m.name]=mat
            mat.name='Arena.'+m.name
            b=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
            rgb=np.array(b.inputs[0].default_value[:3])
            code=m.name[6:12]
            metal=code in ('C0C0C0','999999','6B6B6B')
            b.inputs['Metallic'].default_value=.63 if metal else .02
            b.inputs['Roughness'].default_value=.36 if metal else .76
            b.inputs[0].default_value=(*np.maximum(.008,rgb**1.85),1)
            if code in ('FF0000','FF0707','11FA10','00FFFF','0000FF'):
                b.inputs['Emission Color'].default_value=(*rgb,1)
                b.inputs['Emission Strength'].default_value=.24
            if code in ('333333','414141','C8C8B4'):
                tree=mat.node_tree
                noise=tree.nodes.new('ShaderNodeTexNoise')
                noise.inputs['Scale'].default_value=350
                bump=tree.nodes.new('ShaderNodeBump')
                bump.inputs['Strength'].default_value=.18
                bump.inputs['Distance'].default_value=.0004
                tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
                tree.links.new(bump.outputs[0],b.inputs['Normal'])
        slot.material=paints[m.name]

shots=[('Base',(11.13,1.54,-.01),(11.52,1.62,-.475),26),
       ('Outpost',(2.54,4.58,-.26),(3.04,5.47,-.1),37),
       ('BaseWest',(-11.23,1.52,.15),(-11.55,1.62,-.45),32),
       ('OutpostWest',(-2.59,-1.54,.47),(-3.05,-2.24,-.08),26)]
for mode in ('B','A'):
    raw.hide_render=mode=='B'
    covers.hide_render=mode=='A'
    for name,*args in shots: view(mode+'_'+name,*args)
    if mode=='B':
        for idx,args in enumerate([((0,1.624,26),(0,1.624,0),30),((7,2,-1.12),(11.6,1.62,-.84),32),
            ((5.6,6,-.86),(3.1,5.49,-.5),27),((4,-1.8,-.92),(0,1.62,.12),24),
            ((-8,0,-1.07),(-13,-1,-1.1),24),((7,-3,-.93),(12.7,-4.9,-.54),31),
            ((-4,6.6,-.9),(1,8.2,-1.15),26),((8,3.7,-1.15),(3,3.1,-1.21),24),
            ((-7,2,-1.1),(-11.6,1.62,-.9),31),((-5,-2.6,-.86),(-3.1,-2.24,-.56),23)]):
            view(f'B_{idx:02}',*args)
s.render.filepath='//rmuc_inspection.png'
cam.location=(0,1.624,26)
cam.rotation_euler=(0,0,0)
cam.data.lens=30
covers.hide_viewport=True
s['Modes']='A: Armor_Base_Outpost_Raw.hide_render=False; B: True. Invert for Armor_Slot_Covers. Match hide_viewport for viewport.'
dest=root/'blender/rmuc_arena_clean.blend'
assert not dest.is_symlink() and (not dest.exists() or not dest.samefile(d.filepath))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(dest))
