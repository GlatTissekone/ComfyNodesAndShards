#!/usr/bin/env python3
"""
Comfy NodesAndShards — two tools in one, standard library only.

1) Merge:  paste a Hugging Face URL -> download the .safetensors shards ->
   re-index the raw byte buffers into one coherently-named file -> clean up.
   Works for any dtype (bf16/fp16/fp8) and never loads the model into RAM.

2) Install node:  paste a GitHub URL -> clone into custom_nodes -> install its
   requirements WITHOUT ever changing or overwriting an existing package
   (pins the env, skips branch-duplicates), and update existing nodes safely.
"""

import os
import re
import sys
import glob
import json
import time
import shutil
import struct
import hashlib
import zipfile
import tempfile
import subprocess
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
RESTORE_DIR = os.path.join(HERE, "restore")  # pre-install env snapshots (for Undo)
HF = "https://huggingface.co"

LAST_RESTORE = None  # path to the most recent restore point saved this session

# ---------------------------------------------------------------- colours ----
def _enable_ansi():
    if os.name == "nt":
        os.system("")  # turns on VT100 processing in modern Windows terminals
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
_enable_ansi()

class C:
    R = "\033[0m"; B = "\033[1m"; DIM = "\033[2m"
    CYAN = "\033[36m"; GREEN = "\033[32m"; YEL = "\033[33m"
    RED = "\033[31m"; MAG = "\033[35m"; GREY = "\033[90m"

def cls():
    os.system("cls" if os.name == "nt" else "clear")

def hr():
    print(C.GREY + "-" * 60 + C.R)

def read_key():
    """Read a single keypress without requiring Enter (Windows console)."""
    try:
        import msvcrt
    except ImportError:
        s = input().strip().lower()
        return s[:1] if s else "\r"
    ch = msvcrt.getch()
    if ch in (b"\x00", b"\xe0"):   # arrow / function-key prefix
        msvcrt.getch()
        return ""
    if ch == b"\r":
        return "\r"
    if ch == b"\x1b":
        return "\x1b"
    try:
        return ch.decode("utf-8", "ignore").lower()
    except Exception:
        return ""

def confirm(prompt, default_yes=True):
    """Single-key Y/N. Enter = default. Returns True (yes) / False (no)."""
    print(prompt)
    while True:
        k = read_key()
        if k == "y":
            return True
        if k in ("n", "\x1b", "q"):
            return False
        if k == "\r":
            return default_yes
        # any other key: keep waiting

def rmtree(path):
    """rmtree that survives Windows read-only files (e.g. inside .git)."""
    def _onerror(func, p, _exc):
        try:
            os.chmod(p, 0o777)
            func(p)
        except Exception:
            pass
    shutil.rmtree(path, onerror=_onerror)

# Python interpreters a ComfyUI install can use, and where to look for installs.
PYTHON_SUBS = (
    os.path.join("python_embeded", "python.exe"),
    os.path.join("venv", "Scripts", "python.exe"),
    os.path.join(".venv", "Scripts", "python.exe"),
)

def _scan_roots():
    """Drive roots + common user folders to scan for ComfyUI installs."""
    roots = [f"{d}:\\" for d in "CDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{d}:\\")]
    home = os.path.expanduser("~")
    for sub in ("Downloads", "Desktop", "Documents", ""):
        roots.append(os.path.join(home, sub) + os.sep)
    return roots

def _glob_roots(subpaths):
    """Find `subpaths` up to two levels under every scan root; de-duped paths."""
    out = []
    for r in _scan_roots():
        for depth in ("", "*" + os.sep, "*" + os.sep + "*" + os.sep):
            for s in subpaths:
                try:
                    out += glob.glob(os.path.join(r, depth + s))
                except Exception:
                    pass
    return sorted(set(os.path.normpath(x) for x in out))

def _pip(python_exe, *args, **kw):
    """Run `<python_exe> -m pip <args>`."""
    return subprocess.run([python_exe, "-m", "pip", *args], **kw)

# ---------------------------------------------------------------- config -----
DEFAULTS = {
    "output_dir": os.path.join(HERE, "output"),  # <project>\output by default
    "download_method": "auto",  # auto | hf | git | direct
    "python_exe": "",       # interpreter for the hf method (blank = the running one)
    "keep_config": False,   # also save config/tokenizer .json files next to the model
    "keep_raw": False,      # keep the raw downloaded shards after merging
    "beep": False,          # play a sound when a job finishes
    "scanned_python": False,  # have we already auto-scanned for ComfyUI's Python?
    "node_python": "",      # ComfyUI's Python, for installing node requirements
    "node_custom_nodes": "",  # ComfyUI's custom_nodes folder
}

METHODS = ("auto", "hf", "git", "direct")
METHOD_LABELS = {
    "auto":   "Auto (recommended)",
    "hf":     "Fastest (Hugging Face)",
    "git":    "Git LFS",
    "direct": "Basic (no extras needed)",
}

def load_config():
    cfg = dict(DEFAULTS)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    return cfg

def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception as e:
        print(C.RED + f"Could not save settings: {e}" + C.R)

# ------------------------------------------------------------ url parsing ----
def parse_repo(text):
    """Return (repo_id, revision) from a pasted URL or 'org/model' string."""
    text = text.strip().strip('"').strip("'").strip()
    if not text:
        return None, "main"
    for p in ("https://", "http://"):
        if text.lower().startswith(p):
            text = text[len(p):]
    for dom in ("huggingface.co/", "hf.co/", "www.huggingface.co/"):
        if text.lower().startswith(dom):
            text = text[len(dom):]
    text = text.split("?")[0].split("#")[0]
    parts = [p for p in text.split("/") if p]
    if len(parts) < 2:
        return None, "main"
    repo = parts[0] + "/" + parts[1]
    revision = "main"
    # .../tree/<rev>/... or .../blob/<rev>/... or .../resolve/<rev>/...
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        revision = parts[3]
    return repo, revision

def coherent_name(repo_id):
    return repo_id.split("/")[-1]

# -------------------------------------------------------------- http ---------
def _request(url):
    headers = {"User-Agent": "llm-merge-tool/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)

def list_repo_files(repo_id, revision):
    """Return [(path, size, sha256_or_None), ...] from the HF tree API."""
    url = f"{HF}/api/models/{repo_id}/tree/{revision}?recursive=true"
    with urllib.request.urlopen(_request(url), timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    files = []
    for item in data:
        if item.get("type") == "file":
            lfs = item.get("lfs") or {}
            size = item.get("size") or lfs.get("size")
            sha = lfs.get("oid")  # sha256 for LFS files (the big shards)
            files.append((item["path"], size, sha))
    return files

def fetch_json(repo_id, revision, rfilename):
    url = f"{HF}/{repo_id}/resolve/{revision}/{rfilename}"
    with urllib.request.urlopen(_request(url), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

def select_shards(repo_id, revision, files):
    """Pick exactly the safetensors shards to merge using the index when present.

    Returns (shard_filenames, note) where note flags a no-index fallback.
    """
    st = [f for f, s, h in files if f.endswith(".safetensors") and "/" not in f]
    idx = [f for f, s, h in files
           if f.endswith(".safetensors.index.json") and "/" not in f]
    if idx:
        try:
            data = fetch_json(repo_id, revision, idx[0])
            wmap = data.get("weight_map", {})
            chosen = sorted(set(wmap.values()))
            if chosen:
                return chosen, None
        except Exception:
            pass
    if len(st) <= 1:
        return st, None
    return st, "no index file — merging all .safetensors found"

def _human(n):
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"

def _fmt_eta(seconds):
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(repo_id, revision, rfilename, dest, expected_size=None,
                  expected_sha=None, retries=4):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if expected_size and os.path.exists(dest) and os.path.getsize(dest) == expected_size:
        print(f"  {C.GREEN}cached{C.R}  {rfilename}  ({_human(expected_size)})")
        return
    url = f"{HF}/{repo_id}/resolve/{revision}/{rfilename}"
    tmp = dest + ".part"

    for attempt in range(1, retries + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if expected_size and have >= expected_size:  # stale/over-long part
            os.remove(tmp); have = 0
        try:
            req = _request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            start = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp:
                # If the server ignored Range (200 not 206), restart clean.
                if have and resp.status != 206:
                    have = 0
                mode = "ab" if have else "wb"
                total = (expected_size
                         or (have + int(resp.headers.get("Content-Length") or 0)))
                done = have
                last = 0.0
                with open(tmp, mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last > 0.1:
                            last = now
                            speed = (done - have) / max(now - start, 1e-6)
                            if total:
                                pct = done / total * 100
                                bar = int(pct / 4)
                                eta = _fmt_eta((total - done) / max(speed, 1e-6))
                                print(f"\r  [{('#'*bar).ljust(25)}] {pct:5.1f}%  "
                                      f"{_human(done)}/{_human(total)}  {_human(speed)}/s  "
                                      f"ETA {eta}   ", end="", flush=True)
                            else:
                                print(f"\r  {_human(done)}  {_human(speed)}/s   ",
                                      end="", flush=True)
            break  # finished without exception
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if attempt == retries:
                raise
            print(f"\r  {C.YEL}network error ({e}); retry {attempt}/{retries - 1} "
                  f"(resuming)...{C.R}" + " " * 20)
            time.sleep(min(2 ** attempt, 15))

    if expected_size and os.path.getsize(tmp) != expected_size:
        raise RuntimeError(f"size mismatch on {rfilename} after download")
    if expected_sha:
        print(f"\r  verifying {rfilename} ...{' ' * 30}", end="", flush=True)
        if _sha256_file(tmp) != expected_sha:
            os.remove(tmp)
            raise RuntimeError(f"checksum mismatch on {rfilename} (download corrupt)")
    os.replace(tmp, dest)
    tag = f"{C.GREEN}verified{C.R}" if expected_sha else f"{C.GREEN}done{C.R}"
    print(f"\r  {tag}  {rfilename}  ({_human(os.path.getsize(dest))})" + " " * 30)

# ----------------------------------- huggingface_hub (hf_xet) method ---------
def resolve_python(cfg):
    """The interpreter used for the hf method (default: the running one)."""
    p = (cfg.get("python_exe") or "").strip().strip('"')
    if p and os.path.exists(p):
        return p
    return sys.executable

def find_fast_downloaders():
    """Interpreters that can import huggingface_hub, best (non-backup, portable,
    ComfyUI-looking) first. Only working ones are returned."""
    bad = ("backup", "bak", "old", "copy", "preupdate", "archive", "_old")
    def rank(p):
        low = p.lower()
        return (any(b in low for b in bad),     # backups last
                "comfy" not in low,             # ComfyUI installs first
                "python_embeded" not in low,    # prefer portable embed
                len(p))                         # then shortest path
    ordered = sorted(_glob_roots(PYTHON_SUBS), key=rank)
    return [p for p in ordered[:15] if hf_available(p)]

_HF_CACHE = {}
def hf_available(python_exe):
    """True if huggingface_hub can be imported by the given interpreter."""
    if python_exe in _HF_CACHE:
        return _HF_CACHE[python_exe]
    try:
        r = subprocess.run([python_exe, "-c", "import huggingface_hub"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        ok = r.returncode == 0
    except Exception:
        ok = False
    _HF_CACHE[python_exe] = ok
    return ok

def download_via_hf(python_exe, repo_id, revision, cache, patterns):
    """Run huggingface_hub.snapshot_download in the target interpreter.

    Inherits stdio so the user sees the native (Xet-accelerated) progress bars.
    """
    args = {
        "repo_id": repo_id,
        "revision": revision,
        "local_dir": cache,
        "allow_patterns": patterns,
    }
    script = (
        "import sys, json\n"
        "from huggingface_hub import snapshot_download\n"
        "snapshot_download(**json.loads(sys.argv[1]))\n"
    )
    subprocess.run([python_exe, "-c", script, json.dumps(args)], check=True)

def env_name(py):
    """Short, friendly name for an interpreter's install folder."""
    parts = os.path.normpath(py).split(os.sep)
    low = [p.lower() for p in parts]
    for marker in ("python_embeded", "venv", ".venv"):
        if marker in low:
            i = low.index(marker)
            if i > 0:
                return parts[i - 1]
    return os.path.basename(os.path.dirname(py)) or py

def resolve_method(cfg):
    """Turn 'auto' into a concrete method based on what's available."""
    m = cfg.get("download_method", "auto")
    if m in ("hf", "git", "direct"):
        return m
    if hf_available(resolve_python(cfg)):
        return "hf"
    if have_git_lfs():
        return "git"
    return "direct"

# ----------------------------------------------------------- git clone -------
def have_git_lfs():
    try:
        subprocess.run(["git", "lfs", "version"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def download_via_git(repo_id, revision, cache):
    """Clone the repo with git-lfs (the user's proven path). Returns clone dir."""
    if os.path.isdir(cache):
        rmtree(cache)
    url = f"{HF}/{repo_id}"
    cmd = ["git", "clone", "--depth", "1"]
    if revision and revision != "main":
        cmd += ["-b", revision]
    cmd += [url, cache]
    print(f"  {C.DIM}$ {' '.join(cmd)}{C.R}")
    subprocess.run(cmd, check=True)
    return cache

# ----------------------------------------------------------- merge core ------
def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n

def merge_safetensors(shard_paths, out_path):
    """Stream raw tensor bytes from each shard into a single re-indexed file."""
    tensors = []   # (name, dtype, shape, src_path, data_start, begin, end)
    metadata = {}
    for p in shard_paths:
        header, data_start = read_safetensors_header(p)
        for name, info in header.items():
            if name == "__metadata__":
                if isinstance(info, dict):
                    metadata.update(info)
                continue
            b, e = info["data_offsets"]
            tensors.append((name, info["dtype"], info["shape"], p, data_start, b, e))

    if not tensors:
        raise RuntimeError("No tensors found in the downloaded safetensors files.")

    # Build the combined header with sequential offsets.
    combined = {}
    if metadata:
        combined["__metadata__"] = metadata
    offset = 0
    for name, dtype, shape, p, ds, b, e in tensors:
        length = e - b
        combined[name] = {"dtype": dtype, "shape": shape,
                          "data_offsets": [offset, offset + length]}
        offset += length

    header_bytes = json.dumps(combined, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)
        cur_path, fh = None, None
        try:
            for i, (name, dtype, shape, p, ds, b, e) in enumerate(tensors, 1):
                if p != cur_path:
                    if fh:
                        fh.close()
                    fh = open(p, "rb")
                    cur_path = p
                fh.seek(ds + b)
                remaining = e - b
                while remaining > 0:
                    chunk = fh.read(min(remaining, 16 * 1024 * 1024))
                    if not chunk:
                        raise RuntimeError(f"Unexpected EOF reading tensor '{name}'.")
                    out.write(chunk)
                    remaining -= len(chunk)
                if i % 50 == 0 or i == len(tensors):
                    print(f"\r  merging tensors  {i}/{len(tensors)}   ",
                          end="", flush=True)
        finally:
            if fh:
                fh.close()
    print()

# --------------------------------------------------------------- flow --------
CONFIG_EXTS = (".json", ".txt", ".model")

def verify_safetensors(path):
    """Confirm our own merge wrote a structurally valid file."""
    header, data_start = read_safetensors_header(path)
    end = 0
    for k, v in header.items():
        if k == "__metadata__":
            continue
        end = max(end, v["data_offsets"][1])
    expected = data_start + end
    actual = os.path.getsize(path)
    return actual == expected, expected, actual

def reveal_in_explorer(path):
    if os.name == "nt":
        os.system(f'explorer /select,"{os.path.abspath(path)}"')

def beep():
    try:
        import winsound
        winsound.MessageBeep()
    except Exception:
        print("\a", end="", flush=True)

def read_clipboard():
    if os.name != "nt":
        return ""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
                             capture_output=True, text=True, timeout=5)
        return (out.stdout or "").strip()
    except Exception:
        return ""

def log_merge(name, size, path):
    try:
        with open(os.path.join(HERE, "merges.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {name}  {_human(size)}  {path}\n")
    except Exception:
        pass

def process(url_text, cfg):
    repo_id, revision = parse_repo(url_text)
    if not repo_id:
        print(C.RED + "That doesn't look like a Hugging Face model link." + C.R)
        return
    name = coherent_name(repo_id)
    method = resolve_method(cfg)
    method_label = method
    if cfg.get("download_method", "auto") == "auto":
        method_label = f"auto -> {method}"
    print(f"\n{C.B}Model:{C.R} {C.CYAN}{repo_id}{C.R}  ({C.DIM}{revision}{C.R})")

    # --- metadata (always via the API: sizes, sha256, shard list, gguf check) ---
    try:
        files = list_repo_files(repo_id, revision)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            print(C.RED + "Access denied — model may be gated/private. "
                  "Set HF_TOKEN and retry (or use the git method with your credentials)." + C.R)
        elif e.code == 404:
            print(C.RED + "Model or revision not found. Check the URL." + C.R)
        else:
            print(C.RED + f"HTTP error {e.code}: {e.reason}" + C.R)
        return
    except Exception as e:
        print(C.RED + f"Could not reach Hugging Face: {e}" + C.R)
        return

    size_of = {f: (s or 0) for f, s, h in files}
    sha_of = {f: h for f, s, h in files}

    # GGUF-only repos: there's nothing to merge — point the user the right way.
    has_gguf = any(f.endswith(".gguf") for f, s, h in files)
    shard_names, note = select_shards(repo_id, revision, files)
    if not shard_names:
        if has_gguf:
            print(C.YEL + "This repo ships GGUF files, which are already single-file.\n"
                  "Just download the quant you want directly from Hugging Face — "
                  "nothing to merge here." + C.R)
        else:
            print(C.RED + "No .safetensors files in this repo — nothing to merge.\n"
                  "(The model may only ship .bin weights.)" + C.R)
        return
    if note:
        print(C.YEL + f"Note: {note}." + C.R)

    config_names = [f for f, s, h in files
                    if f.lower().endswith(CONFIG_EXTS) and "/" not in f]
    shard_total = sum(size_of.get(f, 0) for f in shard_names)

    # --- confirmation summary + disk-space check ---
    out_file = os.path.join(cfg["output_dir"], f"{name}.safetensors")
    os.makedirs(cfg["output_dir"], exist_ok=True)
    if method == "git":
        dl_est = sum(size_of.values())  # git clones the whole repo
    else:
        dl_est = shard_total + (sum(size_of.get(f, 0) for f in config_names)
                                if cfg["keep_config"] else 0)
    peak_needed = dl_est + shard_total  # raw files + merged output before cleanup
    try:
        free = shutil.disk_usage(cfg["output_dir"]).free
    except Exception:
        free = None

    print(f"{C.B}Method:{C.R} {method_label}    "
          f"{C.B}Shards:{C.R} {len(shard_names)}    "
          f"{C.B}Download:{C.R} ~{_human(dl_est)}")
    print(f"{C.B}Output:{C.R} {C.CYAN}{out_file}{C.R}")
    if free is not None:
        warn = free < peak_needed
        col = C.RED if warn else C.GREEN
        print(f"{C.B}Disk:{C.R} {col}{_human(free)} free{C.R}  "
              f"{C.DIM}(needs ~{_human(peak_needed)} peak){C.R}")
        if warn:
            print(C.RED + "  Warning: this may not fit on the target drive." + C.R)

    if os.path.exists(out_file):
        print(C.YEL + f"  {name}.safetensors already exists and will be overwritten." + C.R)
    if not confirm(f"\n  Proceed?  {C.GREEN}[Y]{C.R} yes   {C.B}[N]{C.R} no   "
                   f"{C.DIM}(just press one key){C.R}"):
        print("  Cancelled.")
        return

    # --- download ---
    cache = os.path.join(cfg["output_dir"], f".cache_{name}")
    print(f"\n{C.B}Downloading...{C.R}")
    try:
        if method == "git":
            if not have_git_lfs():
                print(C.RED + "git or git-lfs not found. Install Git LFS, or switch the "
                      "download method to 'direct' / 'hf' in Settings." + C.R)
                return
            download_via_git(repo_id, revision, cache)
        elif method == "hf":
            py = resolve_python(cfg)
            if not hf_available(py):
                print(C.RED + "huggingface_hub not found for the selected Python.\n"
                      f"  Interpreter: {py}\n"
                      "  Point Settings -> Python interpreter at ComfyUI's python "
                      "(where huggingface_hub lives), or switch method to git/direct." + C.R)
                return
            patterns = list(shard_names)
            if cfg["keep_config"]:
                patterns += ["*.json", "*.txt", "*.model"]
            download_via_hf(py, repo_id, revision, cache, patterns)
        else:  # direct
            to_get = list(shard_names)
            if cfg["keep_config"]:
                to_get += config_names
            for fname in to_get:
                download_file(repo_id, revision, fname, os.path.join(cache, fname),
                              size_of.get(fname), sha_of.get(fname))
    except subprocess.CalledProcessError as e:
        print(C.RED + f"\nDownload failed (exit {e.returncode}). Check the URL/branch." + C.R)
        return
    except KeyboardInterrupt:
        print(C.YEL + "\n  Cancelled — cleaning up." + C.R)
        rmtree(cache)
        return
    except Exception as e:
        print(C.RED + f"\nDownload failed: {e}" + C.R)
        return

    # Resolve the chosen shards to actual paths on disk (both methods).
    want = set(shard_names)
    shard_paths = []
    for root, _dirs, fnames in os.walk(cache):
        if os.path.basename(root) == ".git":
            continue
        for fn in fnames:
            if fn in want:
                shard_paths.append(os.path.join(root, fn))
    shard_paths.sort()
    if not shard_paths:
        print(C.RED + "Downloaded files don't contain the expected shards." + C.R)
        if not cfg["keep_raw"]:
            rmtree(cache)
        return

    print(f"\n{C.B}Merging into{C.R} {C.CYAN}{name}.safetensors{C.R} ... "
          f"({len(shard_paths)} shard(s))")
    t0 = time.time()
    try:
        merge_safetensors(shard_paths, out_file)
    except Exception as e:
        print(C.RED + f"Merge failed: {e}" + C.R)
        return

    # self-verify our own output
    ok, expected, actual = verify_safetensors(out_file)
    if not ok:
        print(C.RED + f"  Verify FAILED: expected {expected} bytes, got {actual}. "
              "The merged file may be corrupt." + C.R)
    else:
        print(f"  {C.GREEN}verified{C.R} {C.DIM}(structure + size OK){C.R}")

    # keep config files if requested
    if cfg["keep_config"]:
        srcs = []
        for root, _dirs, fnames in os.walk(cache):
            if os.path.basename(root) == ".git":
                continue
            for fn in fnames:
                if fn.lower().endswith(CONFIG_EXTS):
                    srcs.append(os.path.join(root, fn))
        if srcs:
            cfgdir = os.path.join(cfg["output_dir"], f"{name}_config")
            os.makedirs(cfgdir, exist_ok=True)
            for src in srcs:
                shutil.copy2(src, os.path.join(cfgdir, os.path.basename(src)))
            print(f"  config files -> {C.CYAN}{name}_config\\{C.R}")

    # cleanup
    if not cfg["keep_raw"]:
        rmtree(cache)
    else:
        print(f"  raw shards kept in {C.CYAN}{os.path.basename(cache)}\\{C.R}")

    size = os.path.getsize(out_file)
    dt = time.time() - t0
    print(f"\n{C.GREEN}{C.B}Done!{C.R} -> {C.CYAN}{out_file}{C.R}")
    print(f"{C.DIM}  {_human(size)} in {dt:.0f}s of merging{C.R}")
    log_merge(name, size, out_file)
    if cfg.get("beep"):
        beep()
    reveal_in_explorer(out_file)

# ================================================================ NODES =======
# ComfyUI custom-node installer. Safety model (the "lean core"):
#   * pin every currently-installed package (pip freeze) into a constraints
#     file, so pip CANNOT change/downgrade/remove anything existing;
#   * dry-run preview + confirm before touching the env;
#   * never auto-run install.py (warn only);
#   * verify with pip check + a freeze diff afterwards, offer undo.

def parse_git_repo(text):
    """Return (clone_url, repo_name) from a pasted repo URL, or (None, None).

    Accepts full https/git@/ssh URLs, scheme-less 'github.com/owner/repo',
    and bare 'owner/repo' shorthand (assumed GitHub).
    """
    t = text.strip().strip('"').strip("'").strip()
    t = t.replace("<", "").replace(">", "").strip().rstrip("/")
    if not t:
        return None, None
    low = t.lower()
    if not (low.startswith("http") or low.startswith("git@") or low.startswith("ssh://")):
        if "github.com" in low:
            t = "https://" + t[low.index("github.com"):]
        elif t.count("/") == 1 and " " not in t:
            t = "https://github.com/" + t          # owner/repo shorthand
        else:
            return None, None
    name = t.split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    if not name:
        return None, None
    return t, name

def _norm_remote(u):
    u = (u or "").strip().lower().rstrip("/")
    for p in ("https://", "http://", "git@", "ssh://"):
        if u.startswith(p):
            u = u[len(p):]
    u = u.replace(":", "/")  # git@github.com:owner/repo -> github.com/owner/repo
    if u.endswith(".git"):
        u = u[:-4]
    return u

def pip_freeze(python_exe):
    """Clean name==version lines only (drop editable / URL / @ installs)."""
    try:
        r = _pip(python_exe, "freeze", capture_output=True, text=True, timeout=120)
    except Exception:
        return []
    out = []
    for ln in r.stdout.splitlines():
        ln = ln.strip()
        if "==" in ln and not ln.startswith("-e") and " @ " not in ln:
            out.append(ln)
    return out

def vcs_editable_pins(python_exe):
    """name -> version for packages installed from a VCS or editable/local-dir
    source (detected via PEP 610 direct_url.json). These are the ONLY packages
    pip can't reproduce, so a forced install must never silently replace them.
    Pinning them by version during a force protects exactly the irreplaceable
    set while leaving everything else free to change. Returns {} if none."""
    script = (
        "import json\n"
        "try:\n"
        "    import importlib.metadata as m\n"
        "except Exception:\n"
        "    import importlib_metadata as m\n"
        "out = {}\n"
        "for d in m.distributions():\n"
        "    try:\n"
        "        name = (d.metadata['Name'] or '').strip()\n"
        "        raw = d.read_text('direct_url.json')\n"
        "        info = json.loads(raw) if raw else {}\n"
        "    except Exception:\n"
        "        continue\n"
        "    if name and isinstance(info, dict) and ('vcs_info' in info or 'dir_info' in info):\n"
        "        out[name] = d.version\n"
        "print(json.dumps(out))\n"
    )
    try:
        r = subprocess.run([python_exe, "-c", script],
                           capture_output=True, text=True, timeout=60)
        data = json.loads(r.stdout or "{}")
    except Exception:
        return {}
    return {k: v for k, v in data.items() if k and v}

def _freeze_map(lines):
    m = {}
    for ln in lines:
        if "==" in ln:
            n, v = ln.split("==", 1)
            m[n.strip().lower()] = v.strip()
    return m

def pip_ok(python_exe):
    try:
        r = _pip(python_exe, "--version", capture_output=True, text=True, timeout=30)
        return r.returncode == 0
    except Exception:
        return False

def pip_check(python_exe):
    try:
        r = _pip(python_exe, "check", capture_output=True, text=True, timeout=120)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    except Exception as e:
        return True, f"(could not run pip check: {e})"

def validate_node_setup(cfg):
    py = cfg.get("node_python", "")
    cn = cfg.get("node_custom_nodes", "")
    ok_py = bool(py) and os.path.exists(py) and pip_ok(py)
    ok_cn = bool(cn) and os.path.isdir(cn)
    return ok_py, ok_cn

def detect_comfy_installs():
    """Find (python, custom_nodes) pairs by anchoring on custom_nodes folders."""
    pairs = []
    for cn in _glob_roots(["custom_nodes"]):
        if not os.path.isdir(cn):
            continue
        comfy_root = os.path.dirname(cn)
        for base in (comfy_root, os.path.dirname(comfy_root)):
            for sp in PYTHON_SUBS:
                py = os.path.join(base, sp)
                if os.path.exists(py):
                    pairs.append((os.path.normpath(py), cn))
    # de-dupe, keep order
    seen, out = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p); out.append(p)
    return out

def same_install(py, cn):
    """Heuristic: do the Python and custom_nodes belong to the same ComfyUI?"""
    a = os.path.normpath(py).lower().split(os.sep)
    b = os.path.normpath(cn).lower().split(os.sep)
    if not a or not b or a[0] != b[0]:   # different drive
        return False
    # share at least the drive + first folder
    return len(a) > 1 and len(b) > 1 and a[1] == b[1]

def find_existing_node(custom_nodes, clone_url):
    """Return the path of an already-installed folder for this repo, by remote."""
    target = _norm_remote(clone_url)
    try:
        entries = os.listdir(custom_nodes)
    except Exception:
        return None
    for d in entries:
        gitcfg = os.path.join(custom_nodes, d, ".git", "config")
        if os.path.isfile(gitcfg):
            try:
                with open(gitcfg, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if line.lower().startswith("url"):
                            remote = _norm_remote(line.split("=", 1)[-1])
                            if remote == target:
                                return os.path.join(custom_nodes, d)
            except Exception:
                pass
    return None

def have_git():
    try:
        subprocess.run(["git", "--version"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def git_sync_submodules(path):
    """Init/update any git submodules (no-op if the node has none)."""
    if not os.path.isfile(os.path.join(path, ".gitmodules")):
        return
    print("  Fetching bundled sub-repositories (submodules)...")
    subprocess.run(["git", "-C", path, "submodule", "update", "--init", "--recursive"])

def git_update(path):
    """Update a node. Try a clean fast-forward first and let git decide whether
    local changes actually matter — so noise (pycache, line-endings, untracked
    files) never blocks or clutters. Only prompt on a real conflict."""
    # Is there a normal upstream to pull from? (pinned/detached has none.)
    up = subprocess.run(["git", "-C", path, "rev-parse", "--abbrev-ref", "@{u}"],
                        capture_output=True, text=True)
    if up.returncode != 0:
        print(C.YEL + "  This node isn't on a normal tracking branch (it may be pinned to a\n"
              "  specific version). Skipping update rather than guessing." + C.R)
        return False

    # Try the clean update. Untracked pycache etc. won't block a fast-forward.
    r = subprocess.run(["git", "-C", path, "pull", "--ff-only"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        out = (r.stdout + r.stderr).lower()
        print(C.GREEN + ("  Already up to date." if "up to date" in out
                         else "  Updated to the latest version.") + C.R)
        return True

    # Fast-forward failed -> genuine local changes are in the way. Show only the
    # real culprits (tracked modifications; untracked files never block a ff).
    st = subprocess.run(["git", "-C", path, "status", "--porcelain"],
                        capture_output=True, text=True)
    changes = [l for l in st.stdout.splitlines()
               if l.strip() and not l.startswith("??")]
    if not changes:   # blocked by something odd; show git's own reason
        print(C.YEL + "  Couldn't auto-update:" + C.R)
        print(C.DIM + "  " + (r.stderr or r.stdout).strip() + C.R)
        return False

    print(C.YEL + "  Can't auto-update — you've changed these tracked files:" + C.R)
    for l in changes[:15]:
        print("    " + l)
    if len(changes) > 15:
        print(f"    ...and {len(changes) - 15} more")
    print()
    print(f"  {C.B}[U]{C.R}  Update and KEEP my changes  {C.DIM}(stash, pull, reapply){C.R}")
    print(f"  {C.B}[D]{C.R}  DISCARD my changes and update to latest")
    print(f"  {C.B}[C]{C.R}  Cancel (leave it as-is)")
    while True:
        k = read_key()
        if k == "u":
            subprocess.run(["git", "-C", path, "stash", "push", "-u",
                            "-m", "mergetool-autostash"], capture_output=True)
            pr = subprocess.run(["git", "-C", path, "pull", "--ff-only"])
            pop = subprocess.run(["git", "-C", path, "stash", "pop"],
                                 capture_output=True, text=True)
            if pop.returncode != 0:
                print(C.YEL + "  Updated, but your edits clash with the new version and\n"
                      "  couldn't be auto-reapplied. They're safe in 'git stash' —\n"
                      "  run 'git stash pop' in the node folder to recover them." + C.R)
            else:
                print(C.GREEN + "  Updated, and your changes were reapplied." + C.R)
            return pr.returncode == 0
        if k == "d":
            if not confirm(f"\n  Permanently discard the changes above and update? "
                           f"{C.GREEN}[Y]{C.R} yes  {C.B}[N]{C.R} no"):
                print("  Cancelled — nothing changed.")
                return False
            subprocess.run(["git", "-C", path, "fetch"], capture_output=True)
            r = subprocess.run(["git", "-C", path, "reset", "--hard", "@{u}"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(C.RED + "  Couldn't reset to the latest version:" + C.R)
                print(C.DIM + "  " + (r.stderr or r.stdout).strip() + C.R)
                return False
            print(C.GREEN + "  Updated to latest (local changes discarded)." + C.R)
            return True
        if k in ("c", "\x1b", "n"):
            print("  Left as-is.")
            return False

def _parse_would_install(text):
    for ln in text.splitlines():
        s = ln.strip()
        if s.lower().startswith("would install "):
            return s[len("Would install "):].split()
    return []

def _norm_path(p):
    return p.replace("\\", "/").strip().lower()

def _norm_name(n):
    return re.sub(r"[-_.]+", "-", n.strip().lower())

def _collision_skip(path):
    """Files that aren't real overwrites worth flagging."""
    return (".dist-info/" in path or ".data/" in path
            or path.endswith("__init__.py") or path.endswith(".pth"))

def _site_packages(python_exe):
    try:
        r = subprocess.run([python_exe, "-c",
                            "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout or "").strip() or None
    except Exception:
        return None

def _existing_file_owners(site_dir):
    """Map every installed file -> (dist_name, version) via each RECORD."""
    owners = {}
    for rec in glob.glob(os.path.join(site_dir, "*.dist-info", "RECORD")):
        dist = os.path.basename(os.path.dirname(rec))[:-len(".dist-info")]
        name, _, ver = dist.rpartition("-")
        if not name:
            name, ver = dist, ""
        try:
            with open(rec, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.split(",")[0].strip()
                    if p:
                        np = _norm_path(p)
                        if not _collision_skip(np):
                            owners[np] = (name, ver)
        except Exception:
            pass
    return owners

def _wheel_files(whl):
    out = []
    try:
        with zipfile.ZipFile(whl) as z:
            recs = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")]
            if recs:
                lines = z.read(recs[0]).decode("utf-8", "ignore").splitlines()
                paths = (l.split(",")[0].strip() for l in lines)
            else:
                paths = z.namelist()
            for p in paths:
                np = _norm_path(p)
                if np and not _collision_skip(np):
                    out.append(np)
    except Exception:
        pass
    return out

def scan_file_collisions(python_exe, would_install):
    """For each would-be-installed package, detect files that already belong to
    a DIFFERENT installed distribution. Returns list of
    (new_name, new_ver, owner_name, owner_ver, count)."""
    site = _site_packages(python_exe)
    if not site or not os.path.isdir(site):
        # Don't fail silently: the user should know the duplicate-file check
        # didn't run (version-safety via constraints still applies).
        print(C.YEL + "  Note: couldn't inspect installed packages, so the duplicate-file\n"
              "  overwrite check was skipped this time. Version-safety still applies." + C.R)
        return []
    owners = _existing_file_owners(site)
    tmp = tempfile.mkdtemp(prefix="mt_whl_")
    results = {}
    try:
        for item in would_install:
            name, _, ver = item.rpartition("-")
            if not name:
                continue
            try:
                _pip(python_exe, "download", "--no-deps", "-q", f"{name}=={ver}",
                     "-d", tmp, capture_output=True, text=True, timeout=60)
            except Exception:
                # Couldn't fetch this one fast (timeout/network/sdist) — skip its
                # overlap check. The version-lock still protects you regardless.
                pass
        for whl in glob.glob(os.path.join(tmp, "*.whl")):
            parts = os.path.basename(whl).split("-")
            new_name = _norm_name(parts[0])
            new_ver = parts[1] if len(parts) > 1 else ""
            for f in _wheel_files(whl):
                owner = owners.get(f)
                if owner and _norm_name(owner[0]) != new_name:
                    key = (parts[0], new_ver, owner[0], owner[1])
                    results[key] = results.get(key, 0) + 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return [(k[0], k[1], k[2], k[3], v) for k, v in results.items()]

def _verify_no_change(python_exe, before, chk_ok, restore=True):
    """After an install, report whether any existing package changed.

    restore=True  (the default-safe path): silently roll any changed/removed
                  existing package back to its prior version.
    restore=False (the user pressed [F] and accepted the risk): only REPORT the
                  change — a restore point was saved first, so Undo can revert it.
    """
    after = _freeze_map(pip_freeze(python_exe))
    changed = [(n, before[n], after[n]) for n in before
               if n in after and before[n] != after[n]]
    removed = [n for n in before if n not in after]
    if changed or removed:
        if restore:
            print(C.RED + "\n  WARNING: an existing package changed (this should not happen):" + C.R)
            for n, a, b in changed:
                print(C.RED + f"    {n}: {a} -> {b}" + C.R)
                _pip(python_exe, "install", f"{n}=={a}", "--no-deps", capture_output=True)
            for n in removed:
                print(C.RED + f"    {n}: removed" + C.R)
                _pip(python_exe, "install", f"{n}=={before[n]}", "--no-deps", capture_output=True)
            print(C.YEL + "  Restored the original versions." + C.R)
        else:
            print(C.YEL + "\n  These existing packages changed (you allowed this):" + C.R)
            for n, a, b in changed:
                print(C.YEL + f"    {n}: {a} -> {b}" + C.R)
            for n in removed:
                print(C.YEL + f"    {n}: removed" + C.R)
            print(C.DIM + "  Use [U] Undo last install from the node menu to roll this back." + C.R)
    else:
        print(C.GREEN + "\n  Verified: no existing package was changed." + C.R)
    now_ok, chk_out = pip_check(python_exe)
    if chk_ok and not now_ok:
        print(C.YEL + "  Note: pip now reports dependency warnings:" + C.R)
        print(C.DIM + "  " + chk_out.replace("\n", "\n  ") + C.R)


# ----------------------------------------------------------- restore points --
# A restore point is a pre-install snapshot of `pip freeze`, written BEFORE any
# env mutation. It lets the user fully undo an install: remove what was added,
# put back anything that changed, and (for forced file-overwrites) re-extract
# the package whose files were replaced. This is what makes the [F] force paths
# safe to offer — protection by reversibility, not by refusal.

def _save_restore_point(meta, freeze_lines):
    """Persist a pre-install snapshot. `meta` carries node/dest/python_exe and,
    for forced overwrites, a `force_reinstall` list of clobbered owners."""
    global LAST_RESTORE
    try:
        os.makedirs(RESTORE_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(meta.get("node", "node")))
        path = os.path.join(RESTORE_DIR, f"{stamp}_{slug}.json")
        data = dict(meta)
        data["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        data["freeze"] = freeze_lines
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        LAST_RESTORE = path
        return path
    except Exception as e:
        print(C.YEL + f"  (Couldn't save a restore point: {e})" + C.R)
        return None

def _list_restore_points():
    try:
        files = [os.path.join(RESTORE_DIR, f) for f in os.listdir(RESTORE_DIR)
                 if f.endswith(".json")]
    except Exception:
        return []
    return sorted(files, key=os.path.getmtime, reverse=True)

def _apply_restore(rp_path):
    """Roll the environment back to a saved snapshot, with a preview + confirm."""
    try:
        with open(rp_path, "r", encoding="utf-8") as f:
            rp = json.load(f)
    except Exception as e:
        print(C.RED + f"  Couldn't read that restore point: {e}" + C.R)
        return
    py = rp.get("python_exe") or sys.executable
    if not (py and os.path.exists(py) and pip_ok(py)):
        print(C.RED + "  The Python for this restore point isn't usable anymore." + C.R)
        return

    before = _freeze_map(rp.get("freeze", []))
    after = _freeze_map(pip_freeze(py))
    added = [n for n in after if n not in before]
    changed = [(n, before[n], after[n]) for n in before
               if n in after and before[n] != after[n]]
    removed = [n for n in before if n not in after]
    forced = [fr for fr in rp.get("force_reinstall", []) if fr.get("name")]

    print(f"\n  Restore point: {C.CYAN}{rp.get('node', '?')}{C.R}  "
          f"{C.DIM}({rp.get('time', '')}){C.R}")
    if not (added or changed or removed or forced):
        print(C.GREEN + "  The environment already matches this snapshot — nothing to undo." + C.R)
    else:
        if added:
            print(C.YEL + f"  REMOVE {len(added)} added package(s):" + C.R)
            for n in added[:20]:
                print(f"    - {n}=={after[n]}")
        if changed:
            print(C.YEL + f"  RESTORE {len(changed)} changed package(s):" + C.R)
            for n, a, b in changed[:20]:
                print(f"    {n}: {b} -> {a}")
        if removed:
            print(C.YEL + f"  REINSTALL {len(removed)} removed package(s):" + C.R)
            for n in removed[:20]:
                print(f"    + {n}=={before[n]}")
        if forced:
            print(C.YEL + f"  REPAIR {len(forced)} package(s) whose files were overwritten:" + C.R)
            for fr in forced[:20]:
                print(f"    ~ {fr['name']}{('==' + fr['ver']) if fr.get('ver') else ''}")
        if not confirm(f"\n  Apply this rollback?  {C.GREEN}[Y]{C.R} yes  {C.B}[N]{C.R} no"):
            print("  Cancelled — nothing changed.")
            return
        if added:
            _pip(py, "uninstall", "-y", *added)
        for n, a, b in changed:
            _pip(py, "install", f"{n}=={a}", "--no-deps", capture_output=True)
        for n in removed:
            _pip(py, "install", f"{n}=={before[n]}", "--no-deps", capture_output=True)
        for fr in forced:
            spec = f"{fr['name']}=={fr['ver']}" if fr.get("ver") else fr["name"]
            _pip(py, "install", "--force-reinstall", "--no-deps", spec, capture_output=True)
        print(C.GREEN + "  Environment rolled back to the snapshot." + C.R)

    dest = rp.get("dest")
    if rp.get("newly_cloned") and dest and os.path.isdir(dest):
        if confirm(f"\n  Also delete the freshly-cloned node folder?\n"
                   f"    {C.CYAN}{dest}{C.R}\n"
                   f"  {C.GREEN}[Y]{C.R} yes  {C.B}[N]{C.R} no", default_yes=False):
            rmtree(dest)
            print(C.GREEN + "  Folder removed." + C.R)
    try:
        os.remove(rp_path)
    except Exception:
        pass

def safe_install_requirements(python_exe, req_path, restore_meta=None):
    """Install a node's requirements without ever CHANGING or OVERWRITING an
    existing package. New modules are added; anything that would overwrite files
    of something you already have (a 'branch-duplicate', e.g. a second opencv)
    is skipped — never installed. Returns True if the node's deps are in order
    (installed or already met), False if they couldn't be satisfied safely."""
    # Per-run temp dir (unique, auto-removed): avoids predictable shared paths and
    # lets two runs work side by side without clobbering each other's files.
    tmpdir = tempfile.mkdtemp(prefix="cnas_")
    try:
        return _safe_install_impl(python_exe, req_path, restore_meta, tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

def _safe_install_impl(python_exe, req_path, restore_meta, tmpdir):
    freeze = pip_freeze(python_exe)
    if not freeze:
        print(C.YEL + "  Couldn't read the environment (pip freeze) — aborting to be safe." + C.R)
        return False
    before = _freeze_map(freeze)
    chk_ok, _ = pip_check(python_exe)
    con = os.path.join(tmpdir, "constraints.txt")
    with open(con, "w", encoding="utf-8") as f:
        f.write("\n".join(freeze))

    # --- preview what pip would add (writes nothing) ---
    print("  Checking what would change (nothing is installed yet)...")
    dry = _pip(python_exe, "install", "-r", req_path, "-c", con, "--dry-run",
               capture_output=True, text=True)
    if dry.returncode != 0:
        err = ((dry.stderr or "") + (dry.stdout or "")).lower()
        if "--dry-run" in err and ("no such option" in err or "unrecognized" in err):
            # Old pip: no preview/scan. Version-lock still applies, but we can't
            # detect branch-duplicates here — proceed carefully and verify after.
            print(C.YEL + "  (Your pip is too old to preview — version-safety still applies,\n"
                  "  but duplicate-file detection is unavailable.)" + C.R)
            if not confirm(f"\n  Install?  {C.GREEN}[Y]{C.R} yes   {C.B}[N]{C.R} no"):
                print("  Skipped."); return False
            _save_restore_point(restore_meta or {}, freeze)
            print()
            _pip(python_exe, "install", "-r", req_path, "-c", con)
            _verify_no_change(python_exe, before, chk_ok)
            return True
        msg = (dry.stderr or dry.stdout).strip()
        print(C.YEL + "\n  The node's required packages want a version that CONFLICTS with\n"
              "  something you already have. By default we change nothing." + C.R)
        tail = "\n".join(msg.splitlines()[-6:])
        if tail:
            print(C.DIM + "  ---\n  " + tail.replace("\n", "\n  ") + C.R)
        print()
        print(f"  {C.B}[N]{C.R}  Skip the dependencies (safe — default). The node may not work.")
        print(f"  {C.B}[F]{C.R}  Force-install exactly what the node asks for.")
        print(C.DIM + "       This MAY upgrade/downgrade existing packages. A restore point\n"
              "       is saved first, so [U] Undo can put everything back." + C.R)
        if read_key() != "f":
            print("  Skipped — nothing changed.")
            return False

        # Protect the only things that can't be undone: git/editable installs.
        # Pin those by version so the force can change anything reproducible but
        # can never silently destroy something we couldn't restore.
        pins = vcs_editable_pins(python_exe)
        con_vcs = os.path.join(tmpdir, "vcs_pins.txt")
        with open(con_vcs, "w", encoding="utf-8") as f:
            f.write("\n".join(f"{n}=={v}" for n, v in pins.items()))

        _save_restore_point(restore_meta or {}, freeze)
        print(C.DIM + "  Restore point saved. Installing per the node's requirements...\n" + C.R)
        proc = _pip(python_exe, "install", "-r", req_path, "-c", con_vcs,
                    capture_output=True, text=True)
        out = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            print(C.RED + "\n  Force-install failed — nothing was changed." + C.R)
            tail = "\n".join(out.strip().splitlines()[-6:])
            if tail:
                print(C.DIM + "  ---\n  " + tail.replace("\n", "\n  ") + C.R)
            clash = [n for n in pins if n.lower() in out.lower()]
            if clash:
                print(C.YEL + "\n  The conflict is with a package you installed from a git/editable\n"
                      f"  source ({', '.join(clash)}). That can't be auto-restored, so it was\n"
                      "  left untouched. If you accept losing your custom build, install the\n"
                      "  node's requirements yourself." + C.R)
            return False
        succ = [l.strip() for l in out.splitlines()
                if l.strip().startswith("Successfully installed")]
        if succ:
            print(C.GREEN + "  " + succ[-1] + C.R)
        else:
            print(C.GREEN + "  Installed per the node's requirements." + C.R)
        _verify_no_change(python_exe, before, chk_ok, restore=False)
        return True

    would = _parse_would_install(dry.stdout)
    if not would:
        print(C.GREEN + "  Requirements already met — no dependencies needed. The node is ready." + C.R)
        return True

    # --- split into pure additions vs branch-duplicates (would overwrite) ---
    print(C.DIM + "  Checking for file overlaps with what you already have..." + C.R)
    cols = scan_file_collisions(python_exe, would)
    dup_names = set(_norm_name(c[0]) for c in cols)
    safe = [it for it in would if _norm_name(it.rpartition("-")[0]) not in dup_names]
    skipped = [it for it in would if _norm_name(it.rpartition("-")[0]) in dup_names]

    if safe:
        print(f"\n  These NEW packages will be ADDED "
              f"({C.GREEN}pure additions — nothing existing touched{C.R}):")
        for it in safe:
            print(f"    {C.GREEN}+{C.R} {it}")
    if skipped:
        print(C.YEL + "\n  These would OVERWRITE files of something already installed\n"
              "  (a duplicate of a package you have). Skipped by default:" + C.R)
        for nn, nv, on, ov, cnt in cols:
            print(f"    {C.RED}-{C.R} {nn} {nv}  "
                  f"{C.DIM}(would replace {cnt} file(s) of {on} {ov}){C.R}")

    if not safe and not skipped:
        print(C.GREEN + "\n  Nothing to add — the needed modules are already present. The node is ready." + C.R)
        return True

    # --- the choice (Enter always stays on the safe path) ---
    print()
    line = "  "
    if safe:
        line += f"{C.B}[Y]{C.R} add the new package(s)    "
    if skipped:
        line += f"{C.B}[F]{C.R} also add the skipped one(s)    "
    line += f"{C.B}[N]{C.R} skip"
    print(line)
    if skipped:
        print(C.DIM + "  [F] may replace files of a package you have; a restore point is saved\n"
              "  first so [U] Undo can repair it. Without it, the node may not work." + C.R)

    k = read_key()
    if k == "\r":
        k = "y" if safe else "n"
    if k not in ("y", "f"):
        print("  Skipped — nothing installed.")
        return False
    do_forced = (k == "f" and bool(skipped))
    to_install = list(safe) + (list(skipped) if do_forced else [])
    if not to_install:
        print("  Nothing added.")
        return False

    # --- snapshot, then install pinned + no-deps under constraints ---
    meta = dict(restore_meta or {})
    if do_forced:
        meta["force_reinstall"] = [{"name": on, "ver": ov}
                                   for (nn, nv, on, ov, cnt) in cols]
    _save_restore_point(meta, freeze)

    print()
    specs = []
    for it in to_install:
        nm, _, vr = it.rpartition("-")
        specs.append(f"{nm}=={vr}" if vr else nm)
    _pip(python_exe, "install", "--no-deps", "-c", con, *specs)

    _verify_no_change(python_exe, before, chk_ok, restore=not do_forced)
    note = f"   |   skipped {len(skipped)} duplicate(s)" if (skipped and not do_forced) else ""
    print(C.DIM + f"  Added: {', '.join(it.rpartition('-')[0] for it in to_install)}{note}" + C.R)
    return True

def _toml_deps_fallback(text):
    """Best-effort read of [project].dependencies without a TOML parser.
    Returns a list, or None if dependencies are declared dynamically."""
    if re.search(r'(?m)^\s*dynamic\s*=\s*\[[^\]]*dependencies', text):
        return None
    m = re.search(r'(?ms)^\[project\][ \t]*\r?\n(.*?)(?=^\[|\Z)', text)
    if not m:
        return []  # no [project] table -> no PEP 621 dependencies here
    dm = re.search(r'(?s)\bdependencies\s*=\s*\[(.*?)\]', m.group(1))
    if not dm:
        return []
    return [a or b for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', dm.group(1))]

def read_pyproject_deps(path):
    """Return (deps, note) for a node's pyproject.toml.

    deps  = list of requirement strings from [project].dependencies
            ([] means the file declares no dependencies).
    deps is None when they can't be read (declared dynamically); note explains.
    """
    try:
        import tomllib
        with open(path, "rb") as f:
            data = tomllib.load(f)
        proj = data.get("project", {}) if isinstance(data, dict) else {}
        if "dependencies" in (proj.get("dynamic") or []):
            return None, "they're generated dynamically, so this tool can't read them"
        return [d for d in proj.get("dependencies", []) if isinstance(d, str)], None
    except ImportError:
        pass  # Python < 3.11: fall back to a text scan
    except Exception:
        return None, "its pyproject.toml couldn't be parsed"
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            deps = _toml_deps_fallback(f.read())
    except Exception:
        return None, "its pyproject.toml couldn't be read"
    if deps is None:
        return None, "they're generated dynamically, so this tool can't read them"
    return deps, None

def install_node(url, cfg):
    clone_url, name = parse_git_repo(url)
    if not clone_url:
        print(C.RED + "  That doesn't look like a GitHub repo URL." + C.R)
        return
    if not have_git():
        print(C.RED + "  Git isn't installed (or not on PATH). Install Git to add nodes." + C.R)
        return
    py = cfg["node_python"]
    cn = cfg["node_custom_nodes"]
    print(f"\n  {C.B}Node:{C.R} {C.CYAN}{name}{C.R}")

    # Footgun guard: deps and the node folder must belong to the SAME ComfyUI.
    if not same_install(py, cn):
        print(C.YEL + "\n  Heads up — these look like DIFFERENT ComfyUI installs:" + C.R)
        print(f"    deps go to : {C.CYAN}{py}{C.R}")
        print(f"    node goes to: {C.CYAN}{cn}{C.R}")
        print(C.YEL + "  If so, the node likely won't load. Best fix: use [D] auto-detect in Setup." + C.R)
        if not confirm(f"\n  Continue anyway?  {C.GREEN}[Y]{C.R} yes   {C.B}[N]{C.R} no"):
            print("  Cancelled.")
            return

    existing = find_existing_node(cn, clone_url)
    dest = existing or os.path.join(cn, name)

    if existing:
        print(C.YEL + f"  '{os.path.basename(existing)}' already exists in custom_nodes." + C.R)
        if not confirm(f"  Update it to the latest version?  {C.GREEN}[Y]{C.R} yes   {C.B}[N]{C.R} no"):
            print("  Left as-is.")
            return
        print("\n  Updating...")
        if not git_update(existing):
            return
    else:
        if os.path.isdir(dest):
            print(C.YEL + f"  A folder '{name}' already exists but isn't this repo. "
                  "Not touching it." + C.R)
            return
        print("\n  Cloning...")
        r = subprocess.run(["git", "clone", "--recurse-submodules", clone_url, dest])
        if r.returncode != 0:
            print(C.RED + "  git clone failed. Check the URL." + C.R)
            return

    # Make sure any bundled submodules are present/updated (clone or update path).
    git_sync_submodules(dest)

    req = os.path.join(dest, "requirements.txt")
    pyproject = os.path.join(dest, "pyproject.toml")
    restore_meta = {"node": name, "dest": dest,
                    "newly_cloned": existing is None, "python_exe": py}
    deps_ok = True
    if os.path.isfile(req):
        print()
        deps_ok = safe_install_requirements(py, req, restore_meta)
    elif os.path.isfile(pyproject):
        deps, note = read_pyproject_deps(pyproject)
        if deps is None:
            print(C.YEL + "  This node lists its dependencies in pyproject.toml, but "
                  f"{note}.\n  Install them yourself if the node fails to load." + C.R)
        elif not deps:
            print(C.DIM + "  No dependencies listed in pyproject.toml — nothing to install." + C.R)
        else:
            word = "dependency" if len(deps) == 1 else "dependencies"
            print(C.DIM + f"  Found {len(deps)} {word} listed in pyproject.toml." + C.R)
            pp_tmp = tempfile.mkdtemp(prefix="cnas_pp_")
            tmp_req = os.path.join(pp_tmp, "requirements.txt")
            with open(tmp_req, "w", encoding="utf-8") as f:
                f.write("\n".join(deps) + "\n")
            print()
            try:
                deps_ok = safe_install_requirements(py, tmp_req, restore_meta)
            finally:
                shutil.rmtree(pp_tmp, ignore_errors=True)
    else:
        print(C.DIM + "  No requirements.txt or pyproject.toml — no dependencies needed." + C.R)

    if os.path.isfile(os.path.join(dest, "install.py")):
        print(C.YEL + "\n  Note: this node ships an install.py, which we do NOT run\n"
              "  automatically (it could change your environment). If you trust it,\n"
              f"  run it yourself:  \"{py}\" \"{os.path.join(dest, 'install.py')}\"" + C.R)

    action = "updated" if existing else "installed"
    if deps_ok:
        print(C.GREEN + f"\n  {name} {action}. Restart ComfyUI to load it." + C.R)
    else:
        print(C.YEL + f"\n  {name} is in place, but its dependencies weren't installed (see\n"
              "  above). Restart ComfyUI — the node may not work until you resolve that\n"
              "  yourself." + C.R)
    if cfg.get("beep"):
        beep()

# ----------------------------------------------------- node installer UI -----
def node_setup(cfg):
    """Forced, validated setup: must have a working Python + custom_nodes."""
    while True:
        cls()
        ok_py, ok_cn = validate_node_setup(cfg)
        print(C.B + C.MAG + "  NODE INSTALLER — SETUP" + C.R)
        hr()
        if ok_py and ok_cn:
            print(C.GREEN + "  Ready. The installer will use ComfyUI's own Python." + C.R)
        else:
            print(C.RED + "  LOCKED — you MUST set both of these yourself before installing." + C.R)
        print(C.DIM + "  (This is separate from the merge tool's downloader — by design.)" + C.R)
        print()
        mark = (C.GREEN + "set ✓" + C.R) if ok_py else (C.RED + "REQUIRED" + C.R)
        print(f"  {C.B}[1]{C.R}  ComfyUI's Python       {mark}")
        print(f"       {C.CYAN}{cfg.get('node_python') or '(not set)'}{C.R}")
        mark = (C.GREEN + "set ✓" + C.R) if ok_cn else (C.RED + "REQUIRED" + C.R)
        print(f"  {C.B}[2]{C.R}  custom_nodes folder    {mark}")
        print(f"       {C.CYAN}{cfg.get('node_custom_nodes') or '(not set)'}{C.R}")
        print()
        print(f"  {C.B}[D]{C.R}  Help me find it (lists installs, you pick the right one)")
        if ok_py and ok_cn and not same_install(cfg["node_python"], cfg["node_custom_nodes"]):
            print(C.YEL + "  ! Python and custom_nodes look like DIFFERENT installs — double-check!" + C.R)
        print(f"  {C.B}[B]{C.R}  Back")
        hr()
        k = read_key()
        if k == "1":
            cls()
            print(C.B + "  Set ComfyUI's Python" + C.R)
            print(C.DIM + "  Your ComfyUI uses ONE of these (depends on your setup):" + C.R)
            print(C.DIM + "    portable :  ...\\ComfyUI\\python_embeded\\python.exe" + C.R)
            print(C.DIM + "    venv     :  ...\\ComfyUI\\.venv\\Scripts\\python.exe" + C.R)
            print(C.DIM + "    (older venv may be  ...\\venv\\Scripts\\python.exe)" + C.R)
            new = input("\n  Paste the full path to your ComfyUI Python: ").strip().strip('"')
            if new:
                if not os.path.exists(new):
                    print(C.RED + "  That file doesn't exist." + C.R); time.sleep(1.5)
                elif pip_ok(new):
                    cfg["node_python"] = os.path.abspath(new); save_config(cfg)
                else:
                    print(C.RED + "  That Python has no working pip." + C.R)
                    print(C.DIM + "  (A uv-created venv often has no pip — add it with:\n"
                          f"   \"{new}\" -m ensurepip )" + C.R)
                    time.sleep(2.5)
        elif k == "2":
            cls()
            print(C.B + "  Set the custom_nodes folder" + C.R)
            print(C.DIM + "  Example:  ...\\ComfyUI\\custom_nodes" + C.R)
            new = input("\n  Paste the full path to your custom_nodes folder: ").strip().strip('"')
            if new:
                if os.path.isdir(new):
                    cfg["node_custom_nodes"] = os.path.abspath(new); save_config(cfg)
                else:
                    print(C.RED + "  That folder doesn't exist." + C.R); time.sleep(1.5)
        elif k == "d":
            cls(); print("\n  Searching for ComfyUI installs...")
            installs = detect_comfy_installs()
            if not installs:
                print(C.YEL + "  None found. Set the paths manually with [1] and [2]." + C.R)
                time.sleep(2.0)
            else:
                print(f"\n  Found {len(installs)}. Pick one (press the number):\n")
                for i, (py, c) in enumerate(installs, 1):
                    print(f"    {C.B}{i}{C.R}  {os.path.dirname(os.path.dirname(c))}")
                    print(f"        {C.DIM}py: {py}{C.R}")
                    print(f"        {C.DIM}nodes: {c}{C.R}")
                pick = input("\n  > ").strip()
                if pick.isdigit() and 1 <= int(pick) <= len(installs):
                    py, c = installs[int(pick) - 1]
                    cfg["node_python"] = py; cfg["node_custom_nodes"] = c; save_config(cfg)
        elif k in ("b", "q", "\x1b", "\r"):
            return

def undo_menu(cfg):
    """Roll back a previous node install from its saved restore point."""
    cls()
    print(C.B + C.MAG + "  UNDO A NODE INSTALL" + C.R)
    hr()
    points = _list_restore_points()
    if not points:
        print(C.DIM + "  No restore points yet. One is saved automatically whenever an\n"
              "  install adds, changes, or replaces a package." + C.R)
        print(); print(C.DIM + "  Press any key..." + C.R); read_key()
        return
    print("  Most recent first — press a number to roll it back:\n")
    shown = points[:9]
    for i, p in enumerate(shown, 1):
        try:
            with open(p, "r", encoding="utf-8") as f:
                rp = json.load(f)
            extra = "  (forced)" if rp.get("force_reinstall") else ""
            print(f"    {C.B}{i}{C.R}  {rp.get('node', '?')}{C.DIM}   "
                  f"{rp.get('time', '')}{extra}{C.R}")
        except Exception:
            print(f"    {C.B}{i}{C.R}  {os.path.basename(p)}")
    hr()
    print(f"  {C.B}[B]{C.R} Back")
    k = read_key()
    if k.isdigit() and 1 <= int(k) <= len(shown):
        _apply_restore(shown[int(k) - 1])
        print(); print(C.DIM + "  Press any key..." + C.R); read_key()

def node_mode(cfg):
    while True:
        ok_py, ok_cn = validate_node_setup(cfg)
        if not (ok_py and ok_cn):
            node_setup(cfg)
            ok_py, ok_cn = validate_node_setup(cfg)
            if not (ok_py and ok_cn):
                return   # user backed out without finishing setup
            continue
        cls()
        print(C.B + C.CYAN + "  INSTALL A COMFYUI CUSTOM NODE" + C.R)
        hr()
        print(f"  {C.B}Python:{C.R} {C.CYAN}{cfg['node_python']}{C.R}")
        print(f"  {C.B}Nodes :{C.R} {C.CYAN}{cfg['node_custom_nodes']}{C.R}")
        hr()
        print(f"  Paste a {C.B}GitHub URL{C.R} of the node and press Enter.")
        clip_url, _ = parse_git_repo(read_clipboard())
        if clip_url:
            print(f"\n  {C.DIM}Clipboard:{C.R} {C.CYAN}{clip_url}{C.R} "
                  f"{C.DIM}— press Enter to use it{C.R}")
        print()
        print(f"  {C.B}[S]{C.R} Setup   {C.B}[U]{C.R} Undo last install   {C.B}[B]{C.R} Back")
        hr()
        raw = input("  > ").strip()
        low = raw.lower()
        if low in ("b", "q", "back"):
            return
        if low in ("s", "setup"):
            node_setup(cfg); continue
        if low in ("u", "undo"):
            undo_menu(cfg); continue
        if not raw:
            if clip_url:
                install_node(clip_url, cfg)
                print(); print(C.DIM + "  Press any key..." + C.R); read_key()
            continue
        install_node(raw, cfg)
        print(); print(C.DIM + "  Press any key..." + C.R); read_key()

# ------------------------------------------------------------ settings ui ----
def _onoff(val):
    return (C.GREEN + "[ ON  ]" + C.R) if val else (C.GREY + "[ OFF ]" + C.R)

def render_settings(cfg):
    cls()
    print(C.B + C.MAG + "  SETTINGS" + C.R + C.DIM +
          "    Just press a number to change it.  Press B when done." + C.R)
    hr()

    print(f"  {C.B}[1]{C.R}  Where to save finished models")
    print(f"       {C.CYAN}{cfg['output_dir']}{C.R}")
    print()

    print(f"  {C.B}[2]{C.R}  Also keep the model's extra files      {_onoff(cfg['keep_config'])}")
    print(f"       {C.DIM}Some programs need them. Not sure? Leave this OFF.{C.R}")
    print()

    print(f"  {C.B}[3]{C.R}  Keep the big leftover downloads        {_onoff(cfg['keep_raw'])}")
    print(f"       {C.DIM}OFF = tidy up afterwards and save disk space.{C.R}")
    print()

    method = cfg.get("download_method", "auto")
    print(f"  {C.B}[4]{C.R}  How to download                        "
          f"{C.CYAN}{METHOD_LABELS.get(method, method)}{C.R}")
    print(f"       {C.DIM}Auto picks the best way for you. You can leave this alone.{C.R}")
    print()

    if hf_available(resolve_python(cfg)):
        status = C.GREEN + "On  ✓" + C.R
        detail = f"Found a faster downloader at:\n       {cfg.get('python_exe') or sys.executable}"
    else:
        status = C.GREY + "Off" + C.R
        detail = ("Downloads work fine without this. Press 5 to switch on the\n"
                  "       optional faster downloader if it's installed.")
    print(f"  {C.B}[5]{C.R}  Faster downloads (optional)            {status}")
    print(f"       {C.DIM}{detail}{C.R}")
    print()

    print(f"  {C.B}[6]{C.R}  Play a sound when finished             {_onoff(cfg.get('beep'))}")
    print()

    ok_py, ok_cn = validate_node_setup(cfg)
    nstat = (C.GREEN + "Ready ✓" + C.R) if (ok_py and ok_cn) else (C.GREY + "Not set up" + C.R)
    print(f"  {C.B}[7]{C.R}  ComfyUI node installer setup           {nstat}")
    print(f"       {C.DIM}ComfyUI's Python + custom_nodes folder (for installing nodes).{C.R}")
    print()
    hr()
    print(f"  {C.B}[B]{C.R}  Back")

def edit_output_dir(cfg):
    cls(); render_settings(cfg)
    print(f"\n  Now saving to: {cfg['output_dir']}")
    new = input("  Type a new folder (or just Enter to keep it): ").strip().strip('"')
    if new:
        try:
            os.makedirs(new, exist_ok=True)
            cfg["output_dir"] = os.path.abspath(new)
            save_config(cfg)
        except Exception as e:
            print(C.RED + f"  That folder can't be used: {e}" + C.R)
            time.sleep(1.2)

def edit_fast_downloader(cfg):
    cls()
    print(C.B + C.MAG + "  FASTER DOWNLOADS" + C.R)
    hr()
    print("  This optional speed-up comes from the 'huggingface_hub' library,")
    print("  which lives inside a Python install (often ComfyUI's own Python).")
    print(f"\n  Right now: {C.CYAN}{cfg.get('python_exe') or 'not set (using normal download)'}{C.R}")
    print(f"\n  {C.B}[D]{C.R}  Find it for me automatically")
    print(f"  {C.B}[X]{C.R}  Turn it off (use normal download)")
    print(f"  {C.B}[B]{C.R}  Back  {C.DIM}(or paste a path to python.exe){C.R}")
    ans = input("\n  > ").strip().strip('"')
    low = ans.lower()
    if low == "d":
        print("\n  Searching...")
        found = find_fast_downloaders()
        if not found:
            print(C.YEL + "  Couldn't find one. You can paste the path yourself." + C.R)
            time.sleep(1.8)
        elif len(found) == 1:
            cfg["python_exe"] = found[0]
            print(C.GREEN + f"  Found it: {found[0]}" + C.R); time.sleep(1.5)
        else:
            print(f"\n  Found {len(found)}. Which one? (press the number)")
            for i, p in enumerate(found, 1):
                print(f"    {C.B}{i}{C.R}  {p}")
            pick = input("\n  > ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(found):
                cfg["python_exe"] = found[int(pick) - 1]
    elif low in ("x",):
        cfg["python_exe"] = ""
    elif low in ("b", ""):
        return
    elif ans:
        if os.path.exists(ans):
            cfg["python_exe"] = os.path.abspath(ans)
        else:
            print(C.RED + "  That file doesn't exist." + C.R); time.sleep(1.2)
    _HF_CACHE.clear()
    save_config(cfg)

def settings_menu(cfg):
    while True:
        render_settings(cfg)
        k = read_key()
        if k in ("b", "q", "\x1b", "\r"):
            return
        elif k == "1":
            edit_output_dir(cfg)
        elif k == "2":
            cfg["keep_config"] = not cfg["keep_config"]; save_config(cfg)
        elif k == "3":
            cfg["keep_raw"] = not cfg["keep_raw"]; save_config(cfg)
        elif k == "4":
            cur = cfg.get("download_method", "auto")
            cfg["download_method"] = METHODS[(METHODS.index(cur) + 1) % len(METHODS)] \
                if cur in METHODS else "auto"
            save_config(cfg)
        elif k == "5":
            edit_fast_downloader(cfg)
        elif k == "6":
            cfg["beep"] = not cfg.get("beep"); save_config(cfg)
        elif k == "7":
            node_setup(cfg)
        # any other key: ignore and redraw

# -------------------------------------------------------------- main ---------
def merge_mode(cfg):
    while True:
        cls()
        print(C.B + C.CYAN + "  MERGE A HUGGING FACE MODEL" + C.R)
        hr()
        print(f"  {C.B}Output:{C.R} {C.CYAN}{cfg['output_dir']}{C.R}")
        method = resolve_method(cfg)
        if method == "hf":
            dl = (C.GREEN + "Fast (Hugging Face) ✓" + C.R
                  + C.DIM + f"  via {env_name(resolve_python(cfg))}" + C.R)
        elif method == "git":
            dl = "Git LFS"
        else:
            dl = "Normal (built-in)"
        print(f"  {C.B}Downloads:{C.R} {dl}")
        hr()
        print(f"  Paste a Hugging Face model {C.B}URL{C.R} (or {C.B}org/model{C.R}) and press Enter.")
        clip_repo, _ = parse_repo(read_clipboard())
        if clip_repo:
            print(f"\n  {C.DIM}Clipboard:{C.R} {C.CYAN}{clip_repo}{C.R} "
                  f"{C.DIM}— press Enter to use it{C.R}")
        print()
        print(f"  {C.B}[B]{C.R} Back")
        hr()
        raw = input("  > ").strip()
        low = raw.lower()
        if low in ("b", "q", "back"):
            return
        if not raw:
            if clip_repo:
                process(clip_repo, cfg)
                print(); print(C.DIM + "  Press any key..." + C.R); read_key()
            continue
        process(raw, cfg)
        print(); print(C.DIM + "  Press any key..." + C.R); read_key()

def main_menu():
    cfg = load_config()

    # Make sure the default output folder exists so it's visibly ready.
    try:
        os.makedirs(cfg["output_dir"], exist_ok=True)
    except Exception:
        pass

    # One-time, behind-the-scenes: look for an optional faster downloader
    # (huggingface_hub). Any install with it downloads equally well, so we
    # auto-pick the best-ranked one; the user can change it in Settings.
    if not cfg.get("python_exe") and not cfg.get("scanned_python") \
            and not hf_available(sys.executable):
        print("  Checking for an optional faster downloader (one-time, a few seconds)...")
        found = find_fast_downloaders()
        cfg["scanned_python"] = True
        if found:
            cfg["python_exe"] = found[0]
        save_config(cfg)

    while True:
        cls()
        title, w = "Comfy NodesAndShards", 44
        pad = (w - len(title)) // 2
        bar = "═" * w
        print(C.B + C.CYAN)
        print("  ╔" + bar + "╗")
        print("  ║" + " " * w + "║")
        print("  ║" + " " * pad + title + " " * (w - pad - len(title)) + "║")
        print("  ║" + " " * w + "║")
        print("  ╚" + bar + "╝" + C.R)
        print(f"  {C.DIM}models & custom nodes — added safely, without overwriting your packages{C.R}")
        hr()
        print(f"  {C.B}[1]{C.R}  Merge a Hugging Face model")
        print(f"  {C.B}[2]{C.R}  Install a ComfyUI custom node")
        print()
        print(f"  {C.B}[S]{C.R}  Settings        {C.B}[Q]{C.R}  Quit")
        hr()
        k = read_key()
        if k in ("q", "\x1b"):
            print("  Bye!")
            return
        elif k == "1":
            merge_mode(cfg)
        elif k == "2":
            node_mode(cfg)
        elif k == "s":
            settings_menu(cfg)
        # any other key: redraw

if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)
