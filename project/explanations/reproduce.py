"""Rebuild, attribute and audit both frozen forests on Windows with .NET Framework 4.x."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from prepare import HERE, prepare
from finish import finish
from threadpoolctl import threadpool_limits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("--workers must be positive")
    compiler=Path(os.environ.get("SystemRoot",r"C:\Windows"))/"Microsoft.NET"/"Framework64"/"v4.0.30319"/"csc.exe"
    if not compiler.exists():
        raise RuntimeError(f"Windows .NET Framework compiler unavailable at {compiler}")
    with tempfile.TemporaryDirectory(prefix="seoul-rf-shap-") as folder:
        work=Path(folder)
        sensitivity=work/"eight_refs"
        sensitivity.mkdir()
        with threadpool_limits(limits=4):
            prepare(work)
        executable=work/"contributions.exe"
        subprocess.run([str(compiler),"/nologo","/optimize+","/platform:x64",
                        "/out:"+str(executable),str(HERE/"TreeContributions.cs")],check=True)
        for split in ("test","validation"):
            for path,refs in [(work,32),(sensitivity,8)]:
                subprocess.run([str(executable),str(work/f"{split}.bin"),str(path/f"{split}.phi"),"0",str(args.workers),str(refs)],check=True)
        finish(work,sensitivity,args.out)


if __name__=="__main__":
    main()
