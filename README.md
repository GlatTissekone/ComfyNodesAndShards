# Comfy NodesAndShards

A small, single-file Windows tool for ComfyUI that does two things:

1. **Install / update custom nodes** — by default, without changing or overwriting
   the Python packages your ComfyUI already depends on.
2. **Merge a Hugging Face model** — download a sharded `.safetensors` model and
   combine the pieces into one correctly-named file.

> **Status: early stage.** It works and is tested, but only against synthetic
> environments built for testing — not yet by a crowd of real users. Treat it as
> a useful beta, not a finished product. Back up anything you care about.

## What it tries to do

The whole point is to make both jobs **easy — you paste a link and it does the
rest. No git, pip, or Hugging Face commands to remember.**

- **Custom nodes:** paste a node's GitHub link to install it, or paste it again
  later to update it. The tool handles the cloning, dependencies, and updates for
  you — and, on top of that, never silently breaks your ComfyUI's Python
  environment. Adding new packages is free; *changing or overwriting packages you
  already have* only happens if you explicitly choose it.
- **Models:** paste a Hugging Face link and it downloads the right shards and
  combines them into one correctly-named file — no command line, no manual
  re-assembly.

## How it works

**Installing a node:**
- Clones the node into your `custom_nodes` folder.
- Reads its dependencies from `requirements.txt` **or** `pyproject.toml`.
- Previews the install with pip (nothing is written yet), locks your current
  package versions so nothing can be changed/downgraded, and installs only the
  *new* packages — with no dependency surprises.
- If a dependency would **overwrite files of a package you already have** (e.g. a
  second OpenCV variant), it's **skipped by default** and you're told why.
- Never runs a node's `install.py` automatically (it just warns you it exists).

**Updating a node:** does a clean `git pull`. Your local edits to a node's files
are protected (you're asked to keep or discard them); harmless junk like
`__pycache__` never blocks an update.

**Merging a model:** streams the raw tensor bytes from each shard into one
re-indexed file, then verifies the result. Never loads the model into RAM.

## Your options

- **Default (just press Enter):** the safe path — adds what's safe, skips anything
  that would alter existing packages.
- **`[F]` Force:** install something the tool skipped (a conflicting version, or a
  file-overwriting duplicate). A snapshot is saved first.
- **`[U]` Undo last install:** roll the environment back to a saved snapshot —
  removes what was added and restores what changed.
- **Settings:** output folder, download method, optional faster downloader,
  and the ComfyUI Python + `custom_nodes` paths (auto-detected or set by hand).

## Requirements

- **Windows.**
- A **ComfyUI install with a working Python + pip** (portable `python_embeded`,
  or a `venv` / `.venv`). The tool can find it for you.
- **Git** (for downloading nodes).

## What's uncertain / known limits

- **Windows only.** It will not run on macOS or Linux without changes.
- **Not battle-tested by real users yet.** Tests are thorough but synthetic.
- **The merger only handles shards at the top level of a repo.** Models that split
  their weights across subfolders (common for diffusion models) aren't merged yet.
- **`install.py` is never run** — nodes that rely on it may need a manual step.
- **Packages installed from git/editable sources** are protected from being
  replaced, but that protection has only been lightly tested.
- The honest promise is **"won't change or overwrite your existing packages by
  default,"** not "can never break anything." Forcing, or a node's own
  `install.py`, can still change your environment — by your choice.

## Notes

- Uses only Python's standard library — no packages to install for the tool itself.
- Your settings live in `config.json`, created automatically on first run.
  (`config.example.json` is just a reference of the options.)
