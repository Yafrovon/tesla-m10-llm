"""Regenerate the two Q8 bar charts and self-contained HTML from q8-current.csv. Requires Pillow."""
import csv, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parents[1] / "results"
with (out / "q8-current.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
colors = ["#8897AC", "#3264CF", "#008576"]
names = ["CPU / RAM", "1 M10", "2 M10s"]
ink, muted = "#132940", "#51647C"

def font(size, bold=False):
    for path in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise RuntimeError("Install Segoe UI or DejaVu Sans")

def series(row, concurrent):
    if concurrent:
        return [(i, row[n+"_concurrent"], "  ·  "+row[n+"_requests"]+" req") for i,n in enumerate(("one","two"),1)]
    return [(i,row[n],"") for i,n in enumerate(("baseline","one_m10","two_m10s"))]

def render(concurrent):
    pitch = 145 if concurrent else 166
    height = 240 + len(rows)*pitch
    im = Image.new("RGB",(1800,height),"white")
    d = ImageDraw.Draw(im)
    def label(x,y,text,size,bold=False,fill=ink,anchor="lm"):
        d.text((x,y),text,font=font(size,bold),fill=fill,anchor=anchor)
    title = "Concurrent throughput" if concurrent else "Single-stream generation"
    label(48,57,title,44,True)
    label(48,113,"Qwen4-35B-A3B   /   Q8   /   tokens per second",27,False,muted)
    for i in range(int(concurrent),3):
        x = [1090,1365,1570][i]
        d.rounded_rectangle((x,63,x+26,89),5,fill=colors[i])
        label(x+40,74,names[i],28,True)
    left, width, limit = 365, (1310 if concurrent else 1290), (300 if concurrent else 210)
    for t in range(0,limit+1,50):
        x = left+width*t/limit
        d.line((x,162,x,height-73),fill="#DFE6EE",width=2)
        label(x,height-40,str(t),25,False,muted,"mm")
    for j,row in enumerate(rows):
        top = 162+j*pitch
        mid = top+pitch/2
        if j:
            d.line((48,top,1752,top),fill="#E6EBF1",width=2)
        label(48,mid,row["gpu"],31,True)
        for i,v,suffix in series(row,concurrent):
            y = mid+((i-1.5)*48 if concurrent else (i-1)*43)
            if not v:
                label(left+8,y,"No baseline",24,False,muted)
                continue
            x = round(left+width*float(v)/limit)
            d.rounded_rectangle((left,y-15,x,y+15),5,fill=colors[i])
            label(x+15,y-1,v+suffix,26,True)
    im.save(out/("q8-concurrent.png" if concurrent else "q8-gpu-comparison.png"),optimize=True)

for mode in (False, True):
    render(mode)

page = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>Tesla M10 · Q8 benchmarks</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#132940;font:16px system-ui,sans-serif}main{max-width:960px;margin:3vw auto;padding:clamp(16px,4vw,48px);background:white;border-radius:16px}
h1{margin:0;font-size:clamp(23px,4vw,36px)}p{color:#51647c;line-height:1.5}nav{display:flex;gap:8px;flex-wrap:wrap;margin:24px 0}button,select{background:white;color:#132940;border:1px solid #c8d3df;padding:10px 13px;border-radius:8px;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#132940;color:white}select{margin-left:auto}section{display:grid;grid-template-columns:165px 1fr;align-items:center;gap:10px;border-top:1px solid #dce4ed;padding:15px 0}
.row{display:grid;align-items:center;grid-template-columns:88px 1fr 125px;margin:5px 0;gap:10px;font-size:14px;font-variant-numeric:tabular-nums}
i{height:20px;display:block;border-radius:3px}small{color:#51647c}b{font-weight:650}
@media(max-width:640px){section{display:block}.row{grid-template-columns:73px 1fr 98px;font-size:13px;gap:5px}select{margin:0}button,select{font-size:14px}}
</style><main><h1>Tesla M10 benchmarks</h1><p>Qwen4-35B-A3B · Q8 · tokens per second</p>
<nav><button id=single>Single stream</button><button id=multi>Concurrent</button><select aria-label="Main GPU" id=gpu><option value="">All GPUs</option></select></nav>
<div id=chart aria-live=polite></div><p id=note></p><small>GTX 1080 used B450 for zero and one M10, WRX80 for two. All other runs used WRX80. The P4000 has no recorded baseline.</small></main>
<script>
const rows=DATA, colors=COLORS, names=NAMES, byId=id=>document.getElementById(id), gpu=byId('gpu');
let concurrent=false;
for(const r of rows)gpu.add(new Option(r.gpu,r.gpu));
function draw(){
 byId('single').setAttribute('aria-pressed',!concurrent);
 byId('multi').setAttribute('aria-pressed',concurrent);
 byId('note').textContent=concurrent?'Aggregate throughput includes prompt processing. Each rate shows the active request count.':'Harmonic mean across Python, TypeScript and 8K SQL. The P4000 scored 85.2 with VRAM experts and 85.0 with RAM backing.';
 const keys=concurrent?['one_concurrent','two_concurrent']:['baseline','one_m10','two_m10s'];
 byId('chart').innerHTML=rows.filter(r=>!gpu.value||gpu.value===r.gpu).map(r=>'<section><b>'+r.gpu+'</b><div>'+keys.map((k,j)=>{
 let i=j+Number(concurrent),v=r[k],w=100*Number(v)/(concurrent?300:210);
 return '<div class=row><span>'+names[i]+'</span><div><i style="background:'+colors[i]+';width:'+w+'%"></i></div><b>'+(v||'—')+(concurrent?' · '+r[k.replace('concurrent','requests')]+' req':'')+'</b></div>';
 }).join('')+'</div></section>').join('');
}
byId('single').onclick=()=>{concurrent=false;draw()};
byId('multi').onclick=()=>{concurrent=true;draw()};
gpu.onchange=draw;draw();
</script></html>
"""
(out/"q8-gpu-comparison.html").write_text(page.replace("DATA",json.dumps(rows)).replace("COLORS",json.dumps(colors)).replace("NAMES",json.dumps(names)),encoding="utf-8")
