"""Relink the original host prefill on Pascal/Turing, reusing the existing CUDA kernels."""
from pathlib import Path
import shlex,subprocess as sp,sys
root=Path(sys.argv[1]).resolve()
out=root/"out"
src=root/"src/engine/src"
legacy=root/"one"
legacy.mkdir(exist_ok=True)
sp.run(["tar","-xzf",str(Path(__file__).with_name("one-board.tar.gz")),"-C",str(legacy)],check=True)
def command(target):
    line=sp.check_output(["ninja","-t","commands",target],cwd=out,text=True).splitlines()[-1]
    return shlex.split(line.split(" && ")[1] if line.startswith(": && ") else line)
objs=[]
for target,f in [("strata_engine","core/remote_experts.cpp"),("strata_engine","core/expert_source.cpp"),("strata_prefill","prefill/prefill.cpp")]:
    obj=f"CMakeFiles/{target}.dir/src/{f}.o"
    new=str(legacy/(Path(f).name+".o"))
    args=[a.replace(obj,new) for a in command(obj)]
    args[args.index("-c")+1]=str(legacy/f)
    args+=["-I"+str((src/f).parent)]
    sp.run(args,cwd=out,check=True)
    objs.append(new)
args=command("strata")
i=args.index("-o")
assert args[i+1]=="strata" and "libstrata_engine.a" in args
args[i+1]=str(root/"engine-one")
sp.run(args[:i]+objs+args[i:],cwd=out,check=True)
print("Built",root/"engine-one")
