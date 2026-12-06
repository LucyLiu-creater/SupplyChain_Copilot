"""Classical text-only Regex baseline v0.4. No gold, order metadata or RAG input."""
import re
import time
import logging
from datetime import date
from schema import DisruptionEvent, ExtractionResult, failure_result

SUPPLIER = re.compile(r'\bS\d+\b', re.I)
SKU = re.compile(r'\bP\d+\b', re.I)
MAPPING = {'S01': {'P1001','P1002'}, 'S02': {'P1020','P1021'}, 'S03': {'P1014','P1015'}}
# Mapping is used only to associate explicitly mentioned IDs in a shared header.
ISO = r'(\d{4}-\d{2}-\d{2})'
ORIGINAL = re.compile(r'\b(?:original(?:ly)?|initial|previous)\b[^;.!?]{0,160}?'+ISO, re.I)
REVISED = re.compile(r'\b(?:revised|new|updated|rescheduled)\b[^;.!?]{0,100}?'+ISO, re.I)
WORDS = dict(zip('one two three four five six seven eight nine ten'.split(),range(1,11)))
NUM = r'(\d+|one|two|three|four|five|six|seven|eight|nine|ten)'
DURATION = [re.compile(p,re.I) for p in [
    r'\b(\d+)\s*[-–]\s*(\d+)\s*days?\s*(?:late|delayed|delay)\b',
    r'\b(?:delay(?:ed)?|late|postponed)\s*(?:by\s+)?(?:about\s+)?(\d+)\s*[-–]\s*(\d+)\s*days?\b',
    r'\b(?:delay(?:ed)?|late|postponed)\s*(?:by\s+)?(?:about\s+)?'+NUM+r'\s*days?\b',
    r'\b'+NUM+r'\s*(?:-\s*)?days?\s+(?:late|delayed|delay)\b',
]]
CAPACITY = re.compile(r'\b(\d+(?:\.\d+)?)\s*%\s*(?:(?:production[-\s]+)?capacity\s+)?(?:reduction|drop|decrease|less)\b|\b(?:production[-\s]+)?capacity\s+(?:(?:has|been|is|was)\s+)*(?:reduced|dropped|decreased|down)(?:\s+by)?\s*(\d+(?:\.\d+)?)\s*%',re.I)
NEGATED = re.compile(r'\b(?:no|not|without)\s+(?:supplier\s+)?(?:shipping\s+)?(?:disruption|delay|capacity\s+reduction)s?\b',re.I)
SCOPE = re.compile(r'\b(?:delay(?:ed)?|late|postponed|shipping\s+disruption|capacity\s+reduction|reduced\s+capacity|capacity\s+(?:reduced|drop(?:ped)?|decreas(?:e|ed)|down)|production[-\s]+capacity|shutdown|port\s+congestion|strike|total\s+transit\s+time|revised\s+(?:expected\s+)?delivery\s+date)\b',re.I)
CAUSES = [(k,re.compile(p,re.I)) for k,p in [
 ('port_congestion',r'\b(?:port congestion|port backlog|congested port)\b'),('weather',r'\b(?:weather|storm|typhoon|flood)\b'),('supplier_shutdown',r'\b(?:factory shutdown|supplier shutdown|factory closure)\b'),('strike',r'\b(?:strike|labor strike)\b'),('other',r'\b(?:equipment maintenance|raw[- ]material shortage|power interruption|labor shortage)\b')]]

def _ids(pattern,text):
    return list(dict.fromkeys(x.upper() for x in pattern.findall(text)))

def _delay(text):
    a,b = ORIGINAL.search(text), REVISED.search(text)
    if a and b:
        try:
            return max(0,(date.fromisoformat(b[1])-date.fromisoformat(a[1])).days)
        except ValueError:
            return None
    for p in DURATION:
        m=p.search(text)
        if m:
            return max(int(x) if x.isdigit() else WORDS[x.lower()] for x in m.groups())
    if re.search(r'\b(?:a|one)\s+week\s+late\b|\bdelay(?:ed)?\s+(?:by\s+)?(?:about\s+)?(?:a|one)\s+week\b',text,re.I):
        return 7
    return None

def _event(text,supplier=None):
    ids=_ids(SUPPLIER,text)
    m=CAPACITY.search(text)
    cap=float(m[1] or m[2])/100 if m else None
    if cap is not None and not 0<=cap<=1: cap=None
    return DisruptionEvent(supplier_id=supplier or (ids[0] if len(ids)==1 else None),affected_skus=_ids(SKU,text),delay_days=_delay(text),capacity_drop_pct=cap,cause=next((k for k,p in CAUSES if p.search(text)),None))

def _scope(text):
    if re.search(r'\bunrelated to supply chains\b',text,re.I): return False
    clean=NEGATED.sub('',text)
    return bool(SCOPE.search(clean) or CAPACITY.search(clean) or _delay(clean) is not None)

def _segments(text):
    # Keep a capacity preamble with its supplier sentence; split only when both sides name suppliers.
    chunks=re.split(r'(?i)\bSeparately,?\s*|\s+and\s+(?=Supplier\s+S\d+\b)|(?<=[.!?;])\s+(?=(?:Supplier\s+)?S\d+\b)',text)
    out=[]
    for c in chunks:
        if not c.strip(): continue
        if out and not SUPPLIER.search(out[-1]): out[-1]+=' '+c
        else: out.append(c)
    return out

def extract_rules(alert_id: str, incident_text: str) -> ExtractionResult:
    start=time.perf_counter()
    try:
        text=incident_text.strip()
        events=[]
        for segment in _segments(text):
            if not _scope(segment): continue
            ids=_ids(SUPPLIER,segment)
            # Explicit shared supplier header + separate SKU clauses. Never invent missing SKUs.
            if len(ids)>1 and ':' in segment:
                header,body=segment.split(':',1)
                if set(_ids(SUPPLIER,header))==set(ids) and not SKU.search(header):
                    for clause in body.split(';'):
                        skus=set(_ids(SKU,clause))
                        candidates=[s for s in ids if skus and skus<=MAPPING.get(s,set())]
                        events.append(_event(clause,candidates[0] if len(candidates)==1 else None))
                    continue
            events.append(_event(segment))
        return ExtractionResult(alert_id=alert_id,in_scope=bool(events),events=events,evidence_doc_ids=[],parse_error=False,latency_sec=time.perf_counter()-start,model_name='classical_regex_v0.4')
    except Exception:
        logging.exception('Extraction failed for %s',alert_id)
        result=failure_result(alert_id,model_name='classical_regex_v0.4')
        result.latency_sec=time.perf_counter()-start
        return result
