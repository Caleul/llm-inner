"""Serialize goal model validation processes on the shared Apple GPU."""
import fcntl,time
from pathlib import Path


def acquire():
    path=Path('artifacts/qwen-self-contained-goal/gpu-validation.lock');path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+b');start=time.monotonic();fcntl.flock(handle,fcntl.LOCK_EX)
    return handle,{'path':str(path.resolve()),'waitSeconds':time.monotonic()-start,'scope':'Goal model execution serialized; compiler jobs may still run'}
