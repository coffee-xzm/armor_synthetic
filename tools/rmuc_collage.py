"""Run with local Python + Pillow after blender_clean_rmuc.py."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageStat

out=Path(__file__).resolve().parents[1]/'tmp/rmuc_audit'
font=ImageFont.truetype('DejaVuSans.ttf',17)
def sheet(name,items):
    canvas=Image.new('RGB',(1024,318*(len(items)//2)),'#132133')
    draw=ImageDraw.Draw(canvas)
    for i,(stem,title) in enumerate(items):
        x,y=512*(i%2),318*(i//2)
        im=Image.open(out/'renders'/(stem+'.png')).convert('RGB')
        assert im.size==(960,540)
        stats=ImageStat.Stat(im.convert('L'))
        print(stem,round(stats.mean[0],1),round(stats.stddev[0],1))
        canvas.paste(im.resize((512,288),Image.Resampling.LANCZOS),(x,y+30))
        draw.text((x+10,y+4),title,font=font,fill='#98e3ee' if stem.startswith('B') else '#ffc78e')
    canvas.save(out/(name+'.jpg'),quality=94)

sheet('rmuc_modeB_overview',[(f'B_{i:02}',f'B  /  {i:02}    {label}') for i,label in enumerate([
    'Full arena','East base','North outpost','Central energy mechanism','West end / supply zone',
    'Corner tower','Perimeter barriers','Approach / ramps','West base','South outpost'])])
sheet('rmuc_armor_toggle_check',[(mode+'_'+key,mode+'   /   '+title+'   /   '+state)
      for key,title in [('Base','East base'),('Outpost','North outpost'),('BaseWest','West base'),('OutpostWest','South outpost')]
      for mode,state in [('A','Raw plates'),('B','Hidden')]])
