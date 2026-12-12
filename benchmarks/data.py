from pathlib import Path

import numpy as np
import torch

CACHE = Path(__file__).parent / "data"
TEXTS = {
    "mrpc": ("nyu-mll/glue", "mrpc", ("sentence1", "sentence2")),
    "sst5": ("SetFit/sst5", None, ("text",)),
    "mnli": ("nyu-mll/glue", "mnli", ("premise", "hypothesis")),
    "dbpedia": ("fancyzhx/dbpedia_14", None, ("title", "content")),
    "rte": ("nyu-mll/glue", "rte", ("sentence1", "sentence2")),
    "hellaswag": ("Rowan/hellaswag", None, ("ctx", "activity_label")),
}


def _texts(name, limit):
    from datasets import load_dataset

    path, config, fields = TEXTS[name]
    ds = load_dataset(path, config, split="train")
    ds = ds.select(range(min(limit, len(ds))))
    out = [" ".join(row[f] for f in fields) for row in ds]
    return list(dict.fromkeys(out))


def _embed_texts(texts):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/paraphrase-mpnet-base-v2", device="cuda")
    emb = model.encode(texts, convert_to_numpy=True, batch_size=256, show_progress_bar=False)
    e = torch.as_tensor(np.asarray(emb), dtype=torch.float32)
    del model
    return e


def _images(limit):
    from datasets import load_dataset

    ds = load_dataset("uoft-cs/cifar10", split="test")
    ds = ds.select(range(min(limit, len(ds))))
    return [im.convert("RGB") for im in ds["img"]]


def _embed_images(images):
    from transformers import CLIPImageProcessor, CLIPVisionModel

    name = "openai/clip-vit-large-patch14-336"
    proc = CLIPImageProcessor.from_pretrained(name)
    model = CLIPVisionModel.from_pretrained(name, torch_dtype=torch.float32).cuda().eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(images), 16):
            px = proc(images=images[i : i + 16], return_tensors="pt").pixel_values.cuda()
            feats.append(model(pixel_values=px).last_hidden_state[:, 1:].float().cpu())
    del model
    return torch.cat(feats, 0)


def to_matrix(e):
    e = e.float()
    e = e - e.mean(0, keepdim=True)
    e = e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)
    s = ((e @ e.T).clamp(-1, 1) + 1) * 0.5
    return s.contiguous()


def _cached(key, build):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{key}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    s = build()
    torch.save(s, path)
    return s


def icl(name="mnli", n=3000, seed=0):
    def build():
        texts = _texts(name, max(n * 4, n))
        idx = torch.randperm(len(texts), generator=torch.Generator().manual_seed(seed))[:n].tolist()
        return to_matrix(_embed_texts([texts[i] for i in idx]))

    return _cached(f"icl_{name}_n{n}", build)


def vlm(n=1152, seed=0):
    def build():
        per = 576
        count = max(1, (n + per - 1) // per)
        e = _embed_images(_images(count + seed))
        return to_matrix(e[seed : seed + count].reshape(-1, e.shape[-1])[:n])

    return _cached(f"vlm_n{n}", build)


def suites():
    return {
        "icl3k": lambda: icl("mnli", 3000),
        "icl10k": lambda: icl("dbpedia", 10000),
        "vlm1152": lambda: vlm(1152),
        "vlm2304": lambda: vlm(2304),
    }
