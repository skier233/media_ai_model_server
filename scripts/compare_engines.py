"""Time licensed models through the real runner and compare their outputs (TensorRT-RTX test, 2027-01).

Run from the server folder, in the environment to test, with the server stopped (nothing else on the GPU):

    python scripts/compare_engines.py models/actions_40.pt2.enc:licenseV1.1.2 models/actions_40_trtrtx171_win.ep.enc:licenseV2.2.1

Each MODEL:LICENSE runs in its own fresh process (so load and first-call times are real starts), twice: the second start
shows the effect of caches (TensorRT-RTX runtime cache, TensorRT engine cache). The first model is the reference; every
other model is compared with it on the same 12 image-like inputs as the runner's own TensorRT check.
Writes compare_engines_<time>.json in the server folder; send that file back.
"""
import json
import os
import subprocess
import sys
import time

CHW = (3, 512, 512)
BATCHES = (1, 8, 24, 32)


def check_input():
    """The runner's TensorRT build check input: low-resolution noise upsampled to full size, unit variance per image."""
    import torch
    x = torch.randn(12, CHW[0], 16, 16, generator=torch.Generator().manual_seed(0))
    x = torch.nn.functional.interpolate(x, size=CHW[1:], mode="bilinear", align_corners=False)
    return (x / x.flatten(1).std(1).view(-1, 1, 1, 1)).half()


def one_run(model_file, license_name, out_npy):
    import numpy as np
    import torch
    t0 = time.time()
    from ai_processing import ModelRunner
    t_import = time.time() - t0
    dev = torch.device("cuda:0")
    t0 = time.time()
    runner = ModelRunner(model_file, f"./models/{license_name}.lic", 32, dev, False, False)
    torch.cuda.synchronize()
    t_load = time.time() - t0
    g = torch.Generator().manual_seed(1)
    first, speed = {}, {}
    for n in BATCHES:
        x = torch.randn((n,) + CHW, generator=g).half()
        torch.cuda.synchronize(); t = time.time(); runner.process_images(x, True); torch.cuda.synchronize()
        first[n] = round(time.time() - t, 3)
    for n in BATCHES:
        x = torch.randn((n,) + CHW, generator=g).half()
        it = max(5, 96 // n)
        for _ in range(3):
            runner.process_images(x, True)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(it):
            runner.process_images(x, True)
        torch.cuda.synchronize()
        speed[n] = round(n * it / (time.perf_counter() - t), 1)
    free, total = torch.cuda.mem_get_info()
    out = runner.process_images(check_input(), True).float().cpu().numpy()
    np.save(out_npy, out)
    return dict(import_s=round(t_import, 1), load_s=round(t_load, 1), first_call_s=first, img_per_s=speed,
                card_used_mib=(total - free) // 2**20)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--one":
        print("RESULT " + json.dumps(one_run(sys.argv[2], sys.argv[3], sys.argv[4])))
        return
    import numpy as np
    import torch
    pairs = [a.rsplit(":", 1) for a in sys.argv[1:]]
    if not pairs or any(len(p) != 2 for p in pairs):
        sys.exit(__doc__)
    env = {}
    try:
        import torch_tensorrt
        env["torch_tensorrt"] = torch_tensorrt.__version__
    except Exception as e:
        env["torch_tensorrt"] = f"not available ({e})"
    for name in ("tensorrt_rtx", "tensorrt"):
        try:
            env[name] = __import__(name).__version__
        except Exception:
            pass
    env.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0],
               driver=subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    results = []
    for model_file, license_name in pairs:
        for start in (1, 2):
            npy = f"compare_engines_{stamp}_{len(results)}.npy"
            print(f"== {model_file} ({license_name}), start {start}", flush=True)
            p = subprocess.run([sys.executable, __file__, "--one", model_file, license_name, npy],
                               capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if p.returncode != 0 or not line:
                err = (p.stderr or p.stdout).strip().splitlines()[-5:]
                print("   FAILED: " + " | ".join(err), flush=True)
                results.append(dict(model=model_file, license=license_name, start=start, error=err))
                continue
            r = dict(model=model_file, license=license_name, start=start, **json.loads(line[0][7:]), npy=npy)
            print(f"   load {r['load_s']} s, first call {r['first_call_s']}, img/s {r['img_per_s']}", flush=True)
            results.append(r)
    ref = next((r for r in results if "npy" in r), None)
    if ref is not None:
        a = np.load(ref["npy"])
        for r in results:
            if "npy" not in r or r is ref:
                continue
            b = np.load(r["npy"])
            cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
            ac, bc = a - a.mean(0), b - b.mean(0)
            centered = float((ac * bc).sum() / (np.linalg.norm(ac) * np.linalg.norm(bc)))
            r["vs_reference"] = dict(cos=round(cos, 5), centered_cos=round(centered, 5),
                                     decisions_differ=int(((a > 0.5) != (b > 0.5)).sum()), decisions=int(a.size),
                                     max_abs_diff=round(float(np.abs(a - b).max()), 4))
            print(f"   {r['model']} start {r['start']} vs {ref['model']}: {r['vs_reference']}")
    for r in results:
        if "npy" in r:
            os.remove(r["npy"])
            del r["npy"]
    out = f"compare_engines_{stamp}.json"
    with open(out, "w") as f:
        json.dump(dict(env=env, results=results), f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
