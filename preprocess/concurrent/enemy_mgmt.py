import os, signal, subprocess, time
try:
    from preprocess.config import CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY, ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP
except ImportError:
    from config import CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY, ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP



def start_enemy(enemy_binary: str, warmup_sleep: int) -> subprocess.Popen:
    """
    The enemy binary is started with:
      argv[1] = 0          → infinite mode (runs until d_stop_flag is set)
      argv[2] = 1          → use green context (2 SMs)
    MPS env-vars are forwarded explicitly so the daemon socket is found even
    when the pipeline is launched by a different shell than setup_mps.sh.
    Returns the Popen object so the caller can kill it later
    """
    if not os.path.isfile(enemy_binary):
        raise FileNotFoundError(
            f"[ENEMY] Binary not found: {enemy_binary}\n"
            f"        Run build_enemy.sh first.")
 
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = CUDA_MPS_PIPE_DIRECTORY
    env["CUDA_MPS_LOG_DIRECTORY"]  = CUDA_MPS_LOG_DIRECTORY
 
    cmd = [enemy_binary, "0", "1"]  
    proc = subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,preexec_fn=os.setpgrp  )
    print(f"[ENEMY] Launched PID={proc.pid} , waiting {warmup_sleep}s ")
    time.sleep(warmup_sleep)
 
    if proc.poll() is not None:
        out, err = proc.communicate()
        raise RuntimeError(
            f"[ENEMY] Process exited immediately (rc={proc.returncode}).\n"
            f"  stdout: {out.decode()[:400]}\n"
            f"  stderr: {err.decode()[:400]}")
 
    print(f"[ENEMY] Running : PID={proc.pid}")
    return proc
 
 
def stop_enemy(proc: subprocess.Popen):
    if proc is None:
        return
    pid = proc.pid
    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(3)
    except ProcessLookupError:
        pass
    try:
        if proc.poll() is None:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    print(f"[ENEMY] Stopped PID={pid}")