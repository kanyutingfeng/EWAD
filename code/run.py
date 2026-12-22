"""Train or evaluate one EWAD dataset from the archived ten-crop features."""
import argparse, csv, hashlib, json, os, runpy, sys, tempfile
from pathlib import Path

def main():
    code = Path(__file__).resolve().parent
    root = code.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("test", "train", "check"))
    parser.add_argument("dataset", choices=("ucf", "cctv", "ub"))
    parser.add_argument("--features", type=Path, required=True, help="Parent directory of extracted feature folders")
    parser.add_argument("--assets", type=Path, default=root / "training_assets")
    parser.add_argument("--rgb", type=Path, help="UCFClipFeatures directory for UCF training only")
    parser.add_argument("--weights", type=Path, help="Exported state dictionary (best_model.pth)")
    parser.add_argument("--output", type=Path, help="New directory for training outputs")
    opt = parser.parse_args()
    ds = opt.dataset
    training = opt.action != "test"
    assets = opt.assets.resolve()
    features = opt.features.resolve()
    src = code / ds
    lists = code / "lists" / ds
    ref = json.loads((code / "metrics.json").read_text())[ds]
    if training and ds == "ucf" and opt.rgb is None:
        parser.error("Provide --rgb for UCF training")
    if opt.action == "train" and opt.output is None:
        parser.error("Provide a new --output directory")
    def require(p):
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    # The legacy and chronological exports use the same filenames and byte lengths.
    def verify(path, expected):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Use the chronological EWAD release.")
    with (lists.parent / "features.sha256").open(encoding="utf-8") as stream:
        digests = {path: sha for sha, path in (line.strip().split("  ", 1) for line in stream)}
    print(f"Dataset {ds} | seed {ref['seed']} | reference head {ref['branch']}")
    os.environ["EWAD_COUNTS"] = str(assets / "counts" / ds)
    sys.path.insert(0, str(src))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        overrides = {}
        if ds == "cctv" and training:
            with (lists / "overrides.csv").open() as f:
                overrides = {x["file"]: x["sha256"] for x in csv.DictReader(f)}
        for part in (("train", "test") if training else ("test",)):
            with (lists / (part + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            for x in rows:
                rel = Path(x["event_path"])
                p = features / rel
                if rel.name in overrides:
                    p = assets / "cctv_aux_override" / rel.name
                    expected = overrides[rel.name]
                else:
                    expected = digests[rel.as_posix()]
                verify(require(p), expected)
                x["event_path"] = p.as_posix()
                if part == "train" and ds != "ub":
                    v = rel.name.rsplit("_eventCLIP_", 1)[0]
                    require(Path(os.environ["EWAD_COUNTS"]) / (v + "_num.csv"))
                if ds == "ucf" and part == "train":
                    x["path"] = require(opt.rgb.resolve() / Path(x["path"]).relative_to("UCFClipFeatures")).as_posix()
            with (folder / (part + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(part, len(rows), "feature entries")
        teacher = assets / "ucf_teacher.pth"
        if training and ds == "ucf":
            verify(require(teacher), "c4dfb0db4535adbfbdb216ac91afb4d583d09246131f4ba4489cd3cc85d45771")
        if opt.action == "check":
            return
        import torch
        import numpy as np
        import ucf_option
        if not torch.cuda.is_available():
            raise RuntimeError("This EWAD implementation requires CUDA")
        params = ["--seed", str(ref["seed"]), "--gt-path", str(lists / "gt.npy"),
                  "--gt-segment-path", str(lists.parent / "gt_segment_ucf.npy"),
                  "--gt-label-path", str(lists.parent / "gt_label_ucf.npy"),
                  "--test-list", str(folder / "test.csv")]
        if training:
            out = opt.output.resolve()
            out.mkdir(parents=True, exist_ok=False)
            script = src / "ucf_train.py"
            sys.argv = [str(script)] + params + ["--train-list", str(folder / "train.csv"),
                        "--teacher-model-path", str(teacher), "--model-path", str(out / "best_model.pth"),
                        "--checkpoint-path", str(out / "best_checkpoint.pth")]
            runpy.run_path(str(script), run_name="__main__")
            return
        from factory import build, label_map
        from ucf_test import test
        from utils.dataset import UCFDataset
        from utils.tools import get_prompt_text
        from torch.utils.data import DataLoader
        a = ucf_option.parser.parse_args(params)
        model = build(a, "cuda")
        weights = opt.weights or root / "checkpoints" / ds / "best_model.pth"
        if weights.name == "best_checkpoint.pth":
            parser.error("For evaluation use the matching best_model.pth export")
        if opt.weights is None:
            lines = (root / "checksums/models.sha256").read_text().splitlines()
            hashes = {p: h for h, p in (line.split("  ", 1) for line in lines)}
            verify(require(weights), hashes[f"checkpoints/{ds}/best_model.pth"])
        state = torch.load(require(weights), map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
        data = UCFDataset(a.visual_length, a.test_list, True, label_map)
        loader = DataLoader(data, batch_size=1, shuffle=False)
        values = test(model, loader, a.visual_length, get_prompt_text(label_map),
                      np.load(a.gt_path), None, None, "cuda")
        j = (ref["branch"] - 1) * 2
        print(json.dumps(dict(dataset=ds, branch=ref["branch"], auc=float(values[j]),
                              ap=float(values[j+1]), reference_auc=ref["auc"], reference_ap=ref["ap"], seed=ref["seed"])))

if __name__ == "__main__":
    main()

