"""Batch extraction. Only alert_id and text are passed to the model."""
import argparse, json, zipfile
from pathlib import Path
from contextlib import contextmanager
from baseline import extract_rules

@contextmanager
def open_jsonl(path):
    if str(path).lower().endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('.jsonl') and not n.startswith('__MACOSX/')]
            if len(names)!=1: raise ValueError('ZIP must contain exactly one JSONL')
            with z.open(names[0]) as f: yield f
    else:
        with open(path,encoding='utf-8-sig') as f: yield f

def rows(path):
    with open_jsonl(path) as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def read_ids(path):
    ids=[s.strip() for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate IDs in manifest')
    return set(ids)

def select(path,split,ids=None):
    selected={}
    for r in rows(path):
        if r.get('split')!=split: continue
        aid=r['alert_id']
        if ids is not None and aid not in ids: continue
        if aid in selected: raise ValueError(f'Duplicate {aid}')
        selected[aid]=r
    if ids is not None and set(selected)!=ids: raise ValueError(f'Missing IDs: {sorted(ids-set(selected))[:10]}')
    if not selected: raise ValueError('No matching rows')
    return selected

def write_rows(path,records):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for r in records: f.write(json.dumps(r,ensure_ascii=False)+'\n')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--incidents',required=True); p.add_argument('--split',choices=['dev','test'],default='dev'); p.add_argument('--ids'); p.add_argument('--output',required=True); a=p.parse_args()
    ids=read_ids(a.ids) if a.ids else None
    if a.split=='test' and (ids is None or len(ids)!=150): p.error('Test requires Lucy confirmed 150-ID manifest')
    data=select(a.incidents,a.split,ids)
    results=[extract_rules(k,r['text']).model_dump() for k,r in data.items()]
    write_rows(a.output,results)
    print(f'Wrote {len(results)} predictions; parse errors={sum(r["parse_error"] for r in results)}')
if __name__=='__main__': main()
