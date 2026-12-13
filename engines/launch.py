"""Local single-primary launcher. All device ordinals are supplied by the operator."""
import argparse,json,os,re,secrets,shutil,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PRESETS={}
for family in ("pascal","turing","blackwell","vega"):
    for key,record in json.loads((ROOT/family/"presets.json").read_text()).items():
        if key in PRESETS or record["build"] != family:
            raise ValueError(f"Invalid or duplicate preset {key} in {family}")
        PRESETS[key]=record
def require(condition,message):
    if not condition:raise SystemExit(message)

def stop(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()

def serve():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("preset",choices=[*PRESETS,"list"])
    p.add_argument("--main",help="primary ordinal in its driver namespace")
    p.add_argument("--dies",default="",help="four consecutive entries per physical board, comma separated")
    p.add_argument("--models",type=Path,default=ROOT/"models")
    p.add_argument("--port",type=int,default=8094)
    p.add_argument("--wrapper",type=Path,help="5070 driver wrapper executable")
    p.add_argument("--plan",action="store_true",help="print resolved configuration without starting any processes")
    opt=p.parse_args()
    if opt.preset=="list":
        for name,r in PRESETS.items():
            print(f"{name:20} {r['build']:10} {r['boards']} M10   {r['parallel']} slot(s)   {r['source']}")
        return
    rec=PRESETS[opt.preset].copy()
    arch=rec.pop("build")
    n=rec.pop("boards")
    rec.pop("source")
    visible=opt.dies.split(",") if opt.dies else []
    require(len(visible)==4*n and len(set(visible))==4*n,f"Expected {4*n} distinct M10 die ordinals")
    require(all(re.fullmatch(r"0|[1-9]\d*",i or "") for i in [opt.main,*visible]),"Supply --main and numeric --dies in PCI_BUS_ID order")
    require(1<=opt.port<=65535,"Invalid port")
    separate=arch in ("blackwell","vega")
    if not separate: require(opt.main not in visible,"Main GPU is also listed as a helper")
    if opt.wrapper:require(arch=="blackwell","Only the blackwell build uses --wrapper")
    build=ROOT/"build"
    exe=build/arch/("engine-one" if rec.pop("original_prefill",False) else "engine")
    models=opt.models.resolve()
    profile=ROOT/"shared/profile-measured.bin"
    paths={"@profile":profile,"@gguf":models/"Qwen4-35B-A3B-Q8_0.gguf","@trunk":models/"trunk.gguf","@pack":models/"gguf-pack"}
    tag="m10"+secrets.token_hex(8)
    run=build/"sessions"/tag
    env=rec["env"]
    env["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    cuda12=Path(os.getenv("CUDA12","/usr/local/cuda-12"))
    cuda13=Path(os.getenv("CUDA13","/usr/local/cuda-13"))
    rocm=Path(os.getenv("ROCM_PATH","/opt/rocm-6.3.4"))
    needed=[exe,profile]
    helper_env={}
    helper=None
    if separate and n:
        helper=build/("dispatch" if arch=="blackwell" else "helper")/"engine"
        needed.append(helper)
        helper_env=dict(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=opt.dies,STRATA_REMOTE_SERVER=tag,
            STRATA_REMOTE_Q8P="1",STRATA_REMOTE_Q8S="4",STRATA_REMOTE_Q8G=str(n),
            STRATA_REMOTE_MAX_T=env.get("BASALT_HELPER_MAXT","64"),LD_LIBRARY_PATH=str(cuda12/"lib64"))
    if arch=="blackwell":
        helper_env["S20_MODE"]=rec["mode"]
        env.update(CUDA_VISIBLE_DEVICES=opt.main,BASALT_HELPER_IPC=tag,BASALT_HELPER_PROFILE=str(profile),
                   LD_LIBRARY_PATH=str(cuda13/"lib64")+":"+os.environ.get("LD_LIBRARY_PATH",""))
        pack=models/"Qwen4-35B-A3B-Q8_0.basalt"
        needed.append(pack)
        cmd=[str(exe),"serve",str(pack),*[s.replace("{port}",str(opt.port)) for s in rec["serve"]]]
        if opt.wrapper:
            needed.append(opt.wrapper.resolve())
            cmd.insert(0,str(opt.wrapper.resolve()))
        cwd=build/arch/"src"
    else:
        cwd=build/arch/"src/terminal"
        if arch=="vega":
            env.update(HIP_VISIBLE_DEVICES=opt.main,ROCM_PATH=str(rocm),HIP_PATH=str(rocm),ROCBLAS_TENSILE_LIBPATH=str(rocm/"lib/rocblas/library"))
            if n:env["STRATA_REMOTE_IPC"]=tag
            libs=[rocm/"lib",rocm/"llvm/lib"]
        else:
            env["CUDA_VISIBLE_DEVICES"]=",".join([opt.main,*visible])
            libs=[cuda12/"lib64"]
        rec["args"]=[str(paths.get(s,s)) for s in rec["args"]]
        tok=paths["@pack"]/"tokenizer"
        rec.update(exe=str(exe),cwd=str(cwd),tokenizer=str(tok),gpu=0,aliases=["qwen4"],name="Qwen4 35B A3B Q8",lib_dirs=list(map(str,libs)),log=str(run/"engine.log"))
        needed.extend([paths["@gguf"],paths["@trunk"],paths["@pack"]/"native_experts.txt",paths["@pack"]/"dense.bin",tok/"vocab.json",cwd/"serve/server.py"])
        if rec["drafting"]=="dflash2":
            draft=models/"qwen4-dflash2.q4_0-selq4.pack"
            needed.append(draft)
            rec["dflash2"]=dict(pack=str(draft),family="qwen4",tap="block-input")
        else:rec["dflash2"]=None
        cmd=[sys.executable,"-u","serve/server.py","--engine","strata","--config",str(run/"config.json"),"--host","127.0.0.1","--port",str(opt.port),"--no-api-key"]
    if opt.plan:
        print(json.dumps(dict(main=cmd,settings=rec,helper=str(helper) if helper else None,helper_env=helper_env,inputs=list(map(str,needed))),indent=2))
        return
    missing=[str(f) for f in needed if not f.is_file() or not f.stat().st_size]
    require(not missing,"Missing build or model inputs\n"+"\n".join(missing))
    require(all(os.access(f,os.X_OK) for f in (exe,helper,opt.wrapper) if f),"Executable permission missing")
    if helper:require(shutil.disk_usage("/dev/shm").free>=len(visible)*64*1024**2,"Insufficient /dev/shm for helper segments")
    run.mkdir(mode=0o700,parents=True)
    print("Session",run,flush=True)
    base={k:v for k,v in os.environ.items() if not k.startswith(("STRATA_","BASALT_","S19_","S20_","S21_","S22_","S23_","S24_","S26_"))}
    main=worker=None
    segments=[Path("/dev/shm")/f"strata-ripc-{tag}-{i}" for i in range(len(visible))] if helper else []
    require(not any(x.exists() for x in segments),"IPC name collision")
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:
        if helper:
            log=run/"helper.log"
            with log.open("wb") as f:
                worker=subprocess.Popen([str(helper)],env=base|helper_env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            for _ in range(600):
                require(worker.poll() is None,f"Helper exited. Check {log}")
                if f"{len(visible)} helper GPU(s) ready" in log.read_text(errors="replace"):break
                time.sleep(.1)
            else:raise SystemExit(f"Helper readiness timeout. Check {log}")
        (run/"config.json").write_text(json.dumps(rec,indent=2))
        main=subprocess.Popen(cmd,cwd=cwd,env=base|env,start_new_session=True)
        while main.poll() is None:
            if worker:require(worker.poll() is None,"Helper exited unexpectedly")
            time.sleep(.3)
        return main.returncode
    finally:
        stop(main)
        stop(worker)
        if worker:
            for segment in segments:segment.unlink(missing_ok=True)
if __name__=="__main__":
    try:sys.exit(serve())
    except KeyboardInterrupt:sys.exit(130)
