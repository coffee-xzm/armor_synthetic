"""Run with blender -b -Y blender/rmuc.blend -P tools/blender_audit_rmuc.py."""
import json, re
from collections import Counter
from pathlib import Path
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'tmp/rmuc_audit'
OUT.mkdir(exist_ok=True, parents=True)
d = bpy.data
s = bpy.context.scene
assert Path(d.filepath).resolve() == ROOT/'blender/rmuc.blend'

def hierarchy(o):
    return hierarchy(o.parent)+[o.name] if o else []

def inspect(i):
    o = i.object.original
    m = np.array(i.matrix_world)
    p = np.empty(len(o.data.vertices)*3, 'f')
    o.data.vertices.foreach_get('co',p)
    p = p.reshape(-1,3)
    a = m[:3,:3]
    scale = np.linalg.norm(a,axis=0)
    q = p@a.T+m[:3,3]
    lo,hi = q.min(0),q.max(0)
    dims = np.ptp(p.astype(float),axis=0)*scale
    h = hierarchy(i.parent) if i.is_instance else []
    return dict(name=o.name,collection=[c.name for c in o.users_collection],parent=o.parent.name if o.parent else None,
                hierarchy=h+hierarchy(o),instance=h[-1] if h else None,vertices=len(p),matrix=m.tolist(),
                location=m[:3,3].tolist(),rotation_xyz_rad=list(i.matrix_world.to_euler()),axes=(a/scale).T.tolist(),
                center=((lo+hi)/2).tolist(),bbox=[lo.tolist(),hi.tolist()],world_dims=(hi-lo).tolist(),
                oriented=dims.tolist(),sorted_dims=sorted(dims,reverse=True),materials=[x.name for x in o.material_slots])

rows=[inspect(i) for i in bpy.context.evaluated_depsgraph_get().object_instances if i.object.type=='MESH']
box=np.array([r['bbox'] for r in rows])
lo,hi=box[:,0].min(0),box[:,1].max(0)
report=dict(version=bpy.app.version_string,units=s.unit_settings.system,scale=s.unit_settings.scale_length,
            types=Counter(o.type for o in d.objects),collections={c.name:len(c.objects) for c in d.collections},
            cameras=list(d.cameras.keys()),lights=list(d.lights.keys()),bbox=[lo.tolist(),hi.tolist()],size=(hi-lo).tolist(),meshes=rows)
zones={'003':'Outpost, green indicator, pedestal','017':'Base, status lights and housing',
       '009':'Central energy mechanism / rune','011':'Central mechanism support and electronics',
       '012':'Floor mats, stripes and markings','013':'Corner towers / logo panels',
       '019':'Lane wall, barriers and accents','023':'Opposite lane wall and accents',
       '015':'Raised lane / ramp','025':'Opposite raised lane / ramp','024':'Central deck markings',
       '010':'End structures / supply zone candidate','022':'Corner posts','016':'Base bunker pad',
       '006':'Corner platform','031':'Opposite corner platform','026':'Central approach','030':'Opposite central approach'}
groups={'003':[[48,*range(7,12)],[49,*range(12,17)],[50,*range(17,22)],[55,27,28,29,30]],
        '017':[[286,2,23,*range(282,286),*range(287,293)],
               [275,3,22,*range(271,275),*range(276,282)],
               [264,4,21,*range(260,264),*range(265,271)], [311,1,24,25]]}
def unit(x): return x/np.linalg.norm(x)
def points(r):
    v=d.objects[r['name']].data.vertices
    p=np.empty(len(v)*3,'f')
    v.foreach_get('co',p)
    m=np.array(r['matrix'])
    return p.reshape(-1,3)@m[:3,:3].T+m[:3,3]

plates=[]
pattern=re.compile(r'armor|armour|outpost|base|装甲|前哨|基地',re.I)
for r in rows:
    c=r['collection'][0][-3:]
    r['zone']=zones.get(c,'unassigned')
    r['name_hit']=bool(pattern.search(' '.join(r['hierarchy']+r['collection'])))
    # Include tilted plates by scanning PCA extents as well as CAD and world axes.
    p=points(r)
    r['pca_dims']=sorted(np.ptp(p@np.linalg.eigh(np.cov(p.T))[1],axis=0),reverse=True)
    r['near']=[]
    for key,w,h in [('small',.135,.055591),('large',.23,.127)]:
        if any(abs(a/w-1)<.25 and abs(b/h-1)<.3 and t<.085 for a,b,t in
               (r['sorted_dims'],sorted(r['world_dims'],reverse=True),r['pca_dims'])): r['near'].append(key)
    r['classification']='structural_candidate' if r['near'] or r['name_hit'] or c in groups else 'arena'
for c,sets in groups.items():
    for inst in sorted({r['instance'] for r in rows if r['collection']==['proto.'+c]}):
        parts={int(r['name'].split('.')[0][5:] or 0):r for r in rows if r['instance']==inst}
        for k,ids in enumerate(sets):
            shell=parts[ids[0]]
            mesh=d.objects[shell['name']].data
            a=np.array(shell['matrix'])[:3,:3]
            n=unit(np.linalg.inv(a).T@max(mesh.polygons,key=lambda f:f.area).normal)
            if (n[2] if c=='017' or k==3 else -n[2])<0: n=-n
            width=unit(np.cross(unit(a[:,1]),n))
            basis=np.array([width,np.cross(n,width),n])
            v=np.vstack([points(parts[i]) for i in ids])@basis.T
            label=('base' if c=='017' else 'outpost')+('_top_unknown_armor' if k==3 else '_small_candidate')
            key=shell['name']+'@'+inst
            plates.append(dict(id=key,classification=label,normal=n.tolist(),axes_whn=basis.tolist(),
                               center=(((v.min(0)+v.max(0))/2)@basis).tolist(),dims_whd=np.ptp(v,axis=0).tolist(),
                               members=[parts[i]['name'] for i in ids]))
            for i in ids:
                parts[i].update(plate=key,classification=label,normal=n.tolist(),plate_frame_dims=np.ptp(points(parts[i])@basis.T,axis=0).tolist())
def missing(im):
    return im and im.source=='FILE' and not im.packed_file and not Path(bpy.path.abspath(im.filepath)).is_file()
issues={}
for o in d.objects:
    if o.type!='MESH': continue
    bad=[] if o.material_slots else ['empty slots']
    for sl in o.material_slots:
        m=sl.material
        if not m or m.name.split('.')[0] in ('Material','Default','') or not m.node_tree: bad.append(sl.name or 'blank')
        elif any(n.type=='TEX_IMAGE' and (not n.image or missing(n.image)) for n in m.node_tree.nodes): bad.append('broken image: '+m.name)
    if bad: issues[o.name]=bad
report.update(plates=plates,material_issues=issues,missing_images=[i.name for i in d.images if missing(i)],
              untextured=[m.name for m in d.materials if m.node_tree and not any(n.type=='TEX_IMAGE' for n in m.node_tree.nodes)],zones=zones)
def islands(mesh):
    parent=list(range(len(mesh.vertices)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for e in mesh.edges:
        a,b=e.vertices
        parent[find(a)]=find(b)
    groups={}
    for i in range(len(parent)): groups.setdefault(find(i),[]).append(i)
    return list(groups.values())
chunks=islands(d.objects['Mesh_6.007'].data)
for r in rows:
    if r['name']!='Mesh_6.007': continue
    r['classification']='outpost_with_embedded_faces'
    for plate in plates:
        if plate['classification']!='outpost_small_candidate' or not plate['id'].endswith('@'+r['instance']): continue
        basis=np.array(plate['axes_whn'])
        v=(points(r)-plate['center'])@basis.T
        inside=(np.abs(v)<[.0711,.0641,.0151]).all(axis=1)
        # Thin perimeter gasket extends below the main plate at its cable tab.
        gasket=(np.abs(v)<[.0711,.077,.0151]).all(axis=1)
        ids=[i for chunk in chunks if inside[chunk].all() or (gasket[chunk].all() and np.ptp(v[chunk,0])>.14) for i in chunk]
        plate['embedded']={'source':r['name'],'vertices':ids,'matrix':r['matrix'],'dims':np.ptp(v[ids],axis=0).tolist()}
        plate['original_shell_dims']=plate['dims_whd']
        half=np.array(plate['dims_whd'])/2
        low=np.minimum(-half,v[ids].min(0))
        high=np.maximum(half,v[ids].max(0))
        plate['center']=(np.array(plate['center'])+(low+high)/2@basis).tolist()
        plate['dims_whd']=(high-low).tolist()
(OUT/'rmuc_audit.json').write_text(json.dumps(report,ensure_ascii=False))
def fmt(v): return ' × '.join(f'{x:.6f}' for x in v)
md=[f'# RMUC arena | Blender {report["version"]}',
    f'\n{report["units"]}, scale {report["scale"]}. World extent **{fmt(hi-lo)} m**. Min {fmt(lo)}, max {fmt(hi)}.',
    f'\n{len(d.objects)} source objects ({dict(report["types"])}); {len(rows)} evaluated meshes, {len(d.collections)} collections. Cameras {report["cameras"]}, lights {report["lights"]}.',
    f'\n{len(issues)} mesh material issues; missing images {report["missing_images"]}. {len(report["untextured"])} materials without image textures, including unused data. CAD colors are flat Principled paints.',
    '\n## Plate review',
    f'\n{sum(r["name_hit"] for r in rows)} hierarchy/name matches. Generic mesh IDs; reviewed proto.003 and .017 using paired bars, repeating housings, visual inspection and placement. Full instance records in rmuc_audit.json.',
    '\nDimensions below are assembly envelopes projected onto the shell face axes (largest facet normal, outward sign, CAD up). The 0.135000 × 0.055591 m small KP rectangle describes a different region. Width and paired lights suggest small-family side modules; no exact KP calibration or verified large (0.230 × 0.127 m) module. Top units resemble the same hardware; keep unlabeled pending confirmation.',
    '\n|Shell|Class|World center XYZ (m)|W × H × depth (m)|Parts|','|---|---|---|---|---|']
for p in plates:
    md.append(f'|{p["members"][0]}|{p["classification"]}|{fmt(p["center"])}|{fmt(p["dims_whd"])}|{len(p["members"])}|')
md.extend(['\n## Other geometric hits',
    '\nBroad pass: sorted world, CAD or PCA axes within 25% width, 30% height and under 85 mm thickness. Outside isolated groups, hits by collection: '+str(dict(Counter(r['collection'][0] for r in rows if r['near'] and 'plate' not in r)))+'.',
    '\nRetained as structural candidates: Outpost 4/5 on lower mast, Base 14/15 lower supports, 17–19 intervening wedges, 330/331 side guards. Central mechanism and corner hardware also overlap size thresholds. No paired armor signature confirmed there. Merged subgeometry remains a source of uncertainty.',
    '\n## Hard negatives / collection map (inferred)',
    '\nNo separate health bar, acrylic material, sponsor board or supply LED identity confirmed from names. Preserve lane stripes, green indicators, logo reliefs and colored barrier panels.', ''])
md.extend(f'- proto.{c}: {label}' for c,label in zones.items())
md.extend(['\n## Master file', '\nMode A (saved): Armor_Base_Outpost_Raw.hide_render=False. Mode B: True. Match hide_viewport for interactive inspection. Raw objects are placed at the source instance transforms; move their anchors too if repositioning structures.',
           '\nThe first hide test exposed pale Outpost faces inside Mesh_6.007. Split fully enclosed CAD islands per side slot (indices in embedded; additional to whole parts in table). Deep Base openings and exposed top hardware warranted matte caps. Armor_Slot_Covers.hide_render=True in A, False in B; match hide_viewport.',
           '\nLocal v3b_8000 scan skipped: installed Ultralytics lacks DualPoseModel. No inference results.'])
(OUT/'rmuc_audit.md').write_text('\n'.join(md)+'\n')
