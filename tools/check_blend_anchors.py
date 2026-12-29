"""对比 blender/armor_A_B1_red.blend 中 4 个 Armor.KP.* 空物体与 get_diffuser_3d_corners 的坐标与尺寸差异。"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import blender_render_3d_backfill as br  # noqa: E402


def main():
    part = bpy.data.objects["Part"]
    empties = [o for o in bpy.data.objects if o.type == "EMPTY"]
    print("EMPTY objects:", [o.name for o in empties])

    diff_corners, diff_center = br.get_diffuser_3d_corners(part)
    print("\nget_diffuser_3d_corners (Part local):")
    for nm, c in zip(("TL", "BL", "BR", "TR"), diff_corners):
        print(f"  {nm}: ({c.x:.6f}, {c.y:.6f}, {c.z:.6f})")
    dw = abs(diff_corners[3].y - diff_corners[0].y)
    dh = abs(diff_corners[0].z - diff_corners[1].z)
    print(f"  size: W={dw:.6f} m, H={dh:.6f} m, W/H={dw / dh:.4f}")

    inv_part = part.matrix_world.inverted()
    anchor_local = []
    print("\nArmor.KP.* anchors (Part local):")
    for nm in ("TL", "BL", "BR", "TR"):
        obj = bpy.data.objects.get(f"Armor.KP.{nm}")
        if obj is None:
            print(f"  {nm}: MISSING")
            continue
        p_loc = inv_part @ obj.matrix_world.translation
        anchor_local.append(p_loc)
        print(f"  {nm}: ({p_loc.x:.6f}, {p_loc.y:.6f}, {p_loc.z:.6f})  parent={obj.parent.name if obj.parent else None}")

    if len(anchor_local) == 4:
        aw = 0.5 * ((anchor_local[3] - anchor_local[0]).length + (anchor_local[2] - anchor_local[1]).length)
        ah = 0.5 * ((anchor_local[1] - anchor_local[0]).length + (anchor_local[2] - anchor_local[3]).length)
        print(f"  size: W={aw:.6f} m, H={ah:.6f} m, W/H={aw / ah:.4f}")
        print("\nDelta (Anchor - get_diffuser_3d_corners) in mm:")
        for nm, a, d in zip(("TL", "BL", "BR", "TR"), anchor_local, diff_corners):
            delta = (a - d) * 1000.0
            print(f"  {nm}: dx={delta.x:+.3f}mm, dy={delta.y:+.3f}mm, dz={delta.z:+.3f}mm, |d|={delta.length:.3f}mm")


if __name__ == "__main__":
    main()
