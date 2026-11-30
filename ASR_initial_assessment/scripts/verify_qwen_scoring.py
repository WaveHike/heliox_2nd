"""Emit a deterministic cross-environment scoring corpus; no inference."""
import json
import unicodedata
from pathlib import Path
from benchmark.normalization import normalize
from benchmark.scoring import score
from benchmark.runner import PROJECT


def main():
    pairs = [('繁體，ＡＢＣ １２３ -０.５ −.２','繁体 abc123-0.5-.2'),('氦氧 潛水 ① ² Ⅳ','氦氧潜水1 2 IV'),('今天晴天。',''),('開水','开 气')]
    for p in sorted((PROJECT/'results').glob('*/benchmark/*/*/run_01/utterance_results.jsonl')):
        pairs.extend((r['reference'],r['hypothesis']) for r in map(json.loads,p.read_text().splitlines()))
    result=[]
    for ref,hyp in pairs:
        a,b=normalize(ref),normalize(hyp)
        edits=score(a,b)
        result.append(dict(reference=a,hypothesis=b,**edits,cer=100*sum(edits[k] for k in ('substitutions','deletions','insertions'))/edits['ref_chars']))
    # Enumerate Unicode characters whose category or NFKC form can affect normalization.
    unicode_digest=__import__('hashlib').sha256()
    for i in range(0x110000):
        c=chr(i)
        unicode_digest.update((unicodedata.category(c)+unicodedata.normalize('NFKC',c)).encode('utf8','surrogatepass'))
    print(json.dumps(dict(unicode_behavior_sha256=unicode_digest.hexdigest(),rows=result),ensure_ascii=False,sort_keys=True))

if __name__=='__main__': main()
