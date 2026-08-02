import json
from pathlib import Path
from tokenizers import Tokenizer

tok = Tokenizer.from_file(str(Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx" / "tokenizer.json"))
tok.no_truncation(); tok.no_padding()

rows = [json.loads(l) for l in Path("data/chunks.jsonl").open(encoding="utf-8") if l.strip()]

covered_words = []
for r in rows:
    words = r["text"].split()
    # how many leading words fit inside 256 tokens
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tok.encode(" ".join(words[:mid])).ids) <= 256:
            lo = mid
        else:
            hi = mid - 1
    covered_words.append(lo)
    if "VFIAX" in r["text"]:
        pos = words.index("VFIAX") if "VFIAX" in words else next(i for i, w in enumerate(words) if "VFIAX" in w)
        print(f"VFIAX in {r['doc_id']} chunk {r['chunk_index']}: word {pos}, embedded cutoff {lo} -> {'INSIDE' if pos < lo else 'OUTSIDE'}")

c = sorted(covered_words)
n = len(c)
print(f"embedded words per chunk min/median/max: {c[0]}/{c[n//2]}/{c[-1]}")
print(f"document coverage: {100*sum(min(w,450) for w in covered_words)/sum(min(len(r['text'].split()),450) for r in rows):.0f}%")