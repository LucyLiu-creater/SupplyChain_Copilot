"""Validate repo data against the 2026-12-06 frozen source hashes for Member 3 RAG.
No numpy, sklearn, PyTorch, or full original 120k files required.
Run from repo root: python verify_repo_snapshot.py
"""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
from collections import Counter

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'

def record_id(obj): return str(obj.get('alert_id') or obj.get('incident_id') or '').strip()
def row_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest()
def read_jsonl(path):
    data={}
    with path.open(encoding='utf-8-sig') as f:
        for linenum,line in enumerate(f,1):
            if not line.strip():continue
            obj=json.loads(line)
            rid=record_id(obj)
            if not rid:raise ValueError(f'{path}:{linenum}: no alert_id/incident_id')
            if rid in data:raise ValueError(f'{path}:{linenum}: duplicated ID {rid}')
            data[rid]=obj
    return data

def main():
    manifest=json.loads((BASE/'rag_reference_manifest.json').read_text(encoding='utf-8'))
    files={
      '03_test_incidents':DATA/'sample210_incidents.jsonl',
      '03_test_gold':DATA/'sample210_gold_labels.jsonl',
      '02_hard_incidents':DATA/'hard_incidents.jsonl',
      '02_hard_gold':DATA/'hard_gold_labels.jsonl',
    }
    errors=[]
    freeze=set(manifest['selected_test_ids'])
    ids_path=DATA/'test_alert_ids.txt'
    if not ids_path.exists():
      errors.append(f'MISSING {ids_path}')
    else:
      ids=[x.strip() for x in ids_path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
      if len(ids)!=150 or set(ids)!=freeze or len(ids)!=len(set(ids)):
        errors.append('test_alert_ids.txt not equal original 150 frozen IDs')
      else:
        print('OK frozen test_alert_ids.txt: 150 distinct IDs')
    loaded={}
    for label,path in files.items():
      if not path.is_file():
        errors.append(f'MISSING {path}');continue
      data=read_jsonl(path);loaded[label]=data
      target=manifest['tables'][label]['row_sha256_by_id']
      target_ids=set(target)
      if label.startswith('03_'):
        expected_count=210
        if len(data)!=expected_count:errors.append(f'{path}: expected 210 rows, got {len(data)}')
        splits=Counter(r.get('split') for r in data.values())
        if splits.get('test')!=150 or splits.get('dev')!=60:
          errors.append(f'{path}: expected 150 test/60 dev; got {dict(splits)}')
      else:
        if len(data)!=150: errors.append(f'{path}: expected 150 rows, got {len(data)}')
        if set(data)!=target_ids:
          errors.append(f'{path}: hard test ID set differs from Una original (missing {len(target_ids-set(data))}, extra {len(set(data)-target_ids)})')
      missing=target_ids-set(data)
      mismatched=[k for k in target_ids&set(data) if row_hash(data[k])!=target[k]]
      if missing:errors.append(f'{path}: {len(missing)} test IDs missing: {sorted(missing)[:3]}')
      if mismatched:errors.append(f'{path}: {len(mismatched)} test rows differ from original: {sorted(mismatched)[:3]}')
      if not missing and not mismatched:
        print(f'OK {path}: {len(target_ids)}/150 source rows match by ID/content, file rows={len(data)}')
    if '03_test_incidents' in loaded and '03_test_gold' in loaded:
      if set(loaded['03_test_incidents'])!=set(loaded['03_test_gold']):
        errors.append('sample210 incidents vs gold ID sets differ')
    if '02_hard_incidents' in loaded and '02_hard_gold' in loaded:
      if set(loaded['02_hard_incidents'])!=set(loaded['02_hard_gold']):
        errors.append('hard incidents vs gold ID sets differ')
    doc=DATA/'documents.jsonl'
    if doc.is_file():
      digest=hashlib.sha256(doc.read_bytes()).hexdigest()
      if digest!=manifest['expected_doc_sha256']:
        errors.append('documents.jsonl hash differs from Member 3 original 12-doc corpus')
      else:
        print('OK documents.jsonl: exact file SHA256 matches original 12-doc corpus')
    else:
      errors.append(f'MISSING {doc}')
    if errors:
      print('\nFAIL:')
      for x in errors:print(' -',x)
      sys.exit(1)
    print('\nPASS: Repo dataset matches frozen 150 test events+gold, all 150 hard events+gold, and the 12-doc corpus.')
    print('Note: this does NOT prove RAG code/model runtime is identical or that all 60 dev rows match.')

if __name__=='__main__':main()
