#!/bin/bash
# Usage: ./make_venus_dir.sh /path/to/Realtime-Venus /path/to/venus_audio_vllm
# Builds a vLLM-loadable view of Realtime-Venus-Audio without touching the original: its config.json is only a
# pointer (venus_config_ref, no version), so vLLM would load it as MiniCPM-o 2.6. The view symlinks every file and
# writes config.json from the pointed-to hf_config (models.audio.hf_config in Realtime-Venus/config.yaml, the same
# revision the pointer pins; the local config.yaml must have the pointer's SHA-256), with version "4.5" as a string
# like MiniCPM-o 4.5's own config.json. configuration_minicpmo.py is a copy without the get_config_dict override Venus
# appends (it expands the pointer, a no-op for the expanded config.json here, and calls cls._set_token_in_kwargs, which
# transformers 5.25 no longer has); the rest of the file is MiniCPM-o 4.5's, byte for byte.
set -e
SRC=${1:?Realtime-Venus checkout (with config.yaml and Realtime-Venus-Audio/)}
DST=${2:?output directory}
mkdir -p $DST
for f in $SRC/Realtime-Venus-Audio/*; do b=$(basename $f); [ $b = config.json ] || ln -sfn $f $DST/$b; done
python - "$SRC" "$DST" <<'PY'
import hashlib, json, os, sys, yaml
src, dst = sys.argv[1], sys.argv[2]
pointer = json.load(open(f"{src}/Realtime-Venus-Audio/config.json"))["venus_config_ref"]
assert hashlib.sha256(open(f"{src}/config.yaml", "rb").read()).hexdigest() == pointer["sha256"], "config.yaml sha256"
code = open(f"{src}/Realtime-Venus-Audio/configuration_minicpmo.py").read()
cut = code.index("\n    @classmethod\n    def get_config_dict(")
os.remove(f"{dst}/configuration_minicpmo.py")
open(f"{dst}/configuration_minicpmo.py", "w").write(code[:cut].rstrip("\n") + "\n")
cfg = yaml.safe_load(open(f"{src}/config.yaml"))
assert cfg["models"][pointer["model"]]["path"] == "Realtime-Venus-Audio"
hf = dict(cfg["models"][pointer["model"]]["hf_config"])
hf["version"] = str(hf["version"])
hf.setdefault("torch_dtype", hf.get("dtype", "bfloat16"))
json.dump(hf, open(f"{dst}/config.json", "w"), indent=2)
print("version", hf["version"], "vocab", hf.get("vocab_size"), "archs", hf["architectures"])
PY
