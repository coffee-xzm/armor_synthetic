"""Run in Blender on armor_A_B1_red.blend to create/reset the four anchors."""

import bpy
from mathutils import Matrix


def main():
    part = bpy.context.scene.objects['Part']
    mesh = part.data
    slot = part.material_slots.find('A_B1 | 半光塑料贴纸')
    if slot < 0:
        raise ValueError('Missing A_B1 sticker')
    vertices = [mesh.vertices[i].co for face in mesh.polygons
                if face.material_index == slot for i in face.vertices]
    xs, ys, zs = zip(*vertices)
    width, height = max(ys) - min(ys), max(zs) - min(zs)
    if abs(width - .135) > .0001 or abs(height - .125) > .0001:
        raise ValueError('Expected a 135 x 125 mm small sticker facing +X')

    # Small armor: ATLabelMaster svg_constants.cpp and LabelRoboMaster drawonpic.cpp.
    anchors = [('TL', 0, 143.26), ('BL', 0, 372.74),
               ('BR', 557, 372.74), ('TR', 557, 143.26)]
    for corner, u, v in anchors:
        name = 'Armor.KP.' + corner
        obj = bpy.data.objects.get(name)
        if obj is None:
            obj = bpy.data.objects.new(name, None)
            part.users_collection[0].objects.link(obj)
        elif obj.type != 'EMPTY' or obj.parent != part:
            raise ValueError(f'Unexpected existing object: {name}')
        obj.parent = part
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.location = (max(xs), min(ys) + width * u / 557, max(zs) - height * v / 516)
        obj.empty_display_type = 'SPHERE'
        obj.empty_display_size = .002
        obj.show_in_front = True
        obj.hide_render = True
        print(name, obj.location)
    bpy.context.view_layer.update()


if __name__ == '__main__':
    main()
