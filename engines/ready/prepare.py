"""Build packs from local files only. Never replace existing outputs."""
import argparse,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("build",choices=["pascal","turing","vega","blackwell"])
p.add_argument("--models",type=Path,default=ROOT/"models")
opts=p.parse_args()
folder=opts.models.resolve()
src=ROOT/"build"/opts.build/"src"
gguf=folder/"Qwen4-35B-A3B-Q8_0.gguf"
def need(path):
    if not path.is_file() or not path.stat().st_size:raise SystemExit(f"Missing {path}")
def convert(tool,output,*args):
    if output.exists():
        print("Reusing",output)
        return
    need(tool)
    tmp=output.with_name("partial-"+output.name)
    if tmp.exists():raise SystemExit(f"Inspect unfinished {tmp} before retrying")
    subprocess.run([sys.executable,str(tool),*map(str,args),str(tmp)],check=True,cwd=tool.parent)
    if not tmp.is_dir():need(tmp)
    tmp.rename(output)
need(gguf)
if opts.build=="blackwell":
    base=folder/"Qwen4-35B-A3B-NVFP4.basalt"
    need(base)
    convert(src/"tools/convert/convert.py",folder/"Qwen4-35B-A3B-Q8_0.basalt","--gguf",gguf,"--compat-bf16","--sections-from",base,"--name","Qwen4-35B-A3B Q8_0 (ggml-org GGUF)","--out")
else:
    tools=src/"terminal/tools"
    trunk=folder/"trunk.gguf"
    pack=folder/"gguf-pack"
    draft=folder/"qwen4-dflash2.q4_0-selq4.pack"
    if not draft.exists():
        st=folder/"draft/model.safetensors"
        cfg=folder/"draft/config.json"
        need(st)
        need(cfg)
        convert(tools/"dflash2_pack.py",draft,"--q4_0","--q4_0-selector",st,cfg)
    need(draft)
    if draft.stat().st_size!=222655488:raise SystemExit("Unexpected DFlash2 selector pack size")
    convert(tools/"qwen4_split_gguf.py",trunk,"--gguf",gguf,"--out")
    need(trunk)
    convert(tools/"iq_pack.py",pack,"--gguf",trunk,"--compat-bf16","--out")
    for f in ["tokenizer/vocab.json","dense.bin","native_experts.txt","index.txt"]:need(pack/f)
print("Model preparation finished",folder)
