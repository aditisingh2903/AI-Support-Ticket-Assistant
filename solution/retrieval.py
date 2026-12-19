"""Sparse retrieval over historical symptoms, error codes and module notes."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
PAST = ROOT / "data/tickets/past_tickets.json"
NOTES = ROOT / "data/modules"
INDEX = ROOT / "index/knowledge.json"
MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")
PREFIX = {"FIN":"finance", "INV":"inventory", "SAL":"sales", "PRC":"procurement", "HR":"hr_payroll", "SYS":"other"}
STOP = set("a an the and or to of in on is are was were it its this that for with from at by as be been has have had will would can could pls please help check urgent today again now our my me we they their your you do not no but when since after before then still says shows showing issue problem screen page system work working wrong error getting need".split())
# Domain vocabulary, not per-ticket rules; retain original distinctions when possible.
SYNONYMS = {
 "salary":"pay", "wages":"pay", "salaries":"pay", "payroll":"pay", "payslip":"payslip",
 "invoice":"bill", "invoices":"bill", "bills":"bill", "billing":"bill",
 "purchase":"buy", "purchasing":"buy", "procurement":"buy", "buying":"buy",
 "warehouse":"store", "stores":"store", "stocktake":"count", "stocktaking":"count",
 "quantity":"qty", "quantities":"qty", "pieces":"piece", "pcs":"piece",
 "valuation":"value", "valuations":"value", "received":"receipt", "receiving":"receipt",
 "vendor":"supplier", "vendors":"supplier", "suppliers":"supplier",
 "employee":"staff", "employees":"staff", "workers":"staff", "worker":"staff",
 "approval":"approve", "approved":"approve", "approver":"approve", "approvals":"approve",
 "printing":"print", "printed":"print", "printer":"print", "prints":"print",
 "downloaded":"download", "downloading":"download", "exports":"export",
 "cancelled":"cancel", "canceled":"cancel", "cancellation":"cancel",
 "stopped":"stop", "stuck":"block", "blocked":"block", "blocking":"block",
 "failed":"fail", "fails":"fail", "failure":"fail", "refuses":"fail",
 "blank":"empty", "incorrect":"wrong", "duplicated":"duplicate", "duplicates":"duplicate", "doubled":"double",
 "permissions":"permission", "accesses":"access", "licence":"license", "licenses":"license",
 "nahi":"not", "nahin":"not", "nhi":"not", "galat":"wrong", "ruk":"block",
}
DOMAIN = {
 "finance": "account accounting ledger finance financial payment receipt bank cash voucher expense bill trial balance month close accounting period currency rounding audit",
 "inventory": "inventory stock warehouse store goods item count serial pallet valuation batch quality reservation tool loan shelf label transfer",
 "sales": "sales customer delivery quote quotation credit discount packing picking order e-invoice einvoice salesperson",
 "procurement": "procurement buy supplier vendor buying purchase order requisition catalogue approver goods receipt quote request",
 "hr_payroll": "hr payroll employee staff salary pay payslip attendance leave joining department emergency contact badge contract",
 "other": "portal login sign-in attachment pdf profile timezone time zone support ticket vpn scanner license dashboard webshop"
}
CODE_PATTERN = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]+)*-\d{2,5}\b", re.I)

def codes(text):
    return {m.upper() for m in CODE_PATTERN.findall(text)}

def tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    result = []
    for w in words:
        if w in STOP or len(w)<2: continue
        w = SYNONYMS.get(w, w)
        if w.endswith("s") and len(w)>4 and not w.endswith("ss"):
            w = w[:-1]
        result.append(w)
    return result

def grams(words):
    # Character trigrams per word make minor spelling differences less damaging.
    return Counter(g for w in words for g in set("^"+w[i:i+3] for i in range(max(1,len(w)-2))))

def ticket_text(t):
    return " ".join(str(t.get(k) or "") for k in ("subject","description","attachments_text"))

def module_scores(text):
    tok = Counter(tokens(text))
    scores = {m:sum(min(tok[w],3) for w in set(tokens(v))) for m,v in DOMAIN.items()}
    return scores

def infer_module(text, hint=None):
    known = [PREFIX[c.split("-")[0]] for c in sorted(codes(text)) if c.split("-")[0] in PREFIX]
    if known and len(set(known))==1: return known[0]
    sc=module_scores(text)
    # Portal hint is only a tie-breaker when textual evidence exists.
    return max(MODULES,key=lambda m:(sc[m], m==hint)) if max(sc.values()) else "other"

def out_of_scope(text):
    t=text.lower()
    # Requests rather than failure reports: scope is separate from availability of a fix.
    return bool(re.search(r"\b(training|train (?:our|the|new|staff|team)|training session|workshop|licen[cs]e (?:renewal|price|cost)|renewal (?:price|cost|quote)|pricing|commercial quotation|data migration|migration project|migrate .* (?:records|data)|new (?:dashboard|feature|module|integration|report|screen|project|connection)|build (?:us |a |an |new )|develop (?:a |an |new )|hardware|vpn|scanner .* (?:random|keyboard|outside)|outside erp|client.?s private network|new shop connection)\b", t))

@dataclass
class Doc:
    id: str
    kind: str
    module: str
    text: str
    answer: str
    role: str
    record: dict
    scope: bool

def load_docs(tickets, notes=NOTES):
    docs=[]
    for t in tickets:
        original=ticket_text(t)
        cause=t.get("root_cause","")
        es=" ".join(t.get("error_codes",[]))
        module=infer_module(original+" "+cause+" "+es, t.get("module"))
        private=t.get("resolved_by_role")=="developer" or "assigned developer only" in t.get("solution","").lower()
        docs.append(Doc(t["ticket_id"],"ticket",module,original+" "+cause+" "+es+" "+" ".join(t.get("config_keys",[])),t.get("solution",""),"developer" if private else t.get("resolved_by_role","support"),t,not out_of_scope(original+" "+cause+" "+t.get("solution","")[:150])))
    for p in sorted(notes.glob("*.txt")):
        for line in p.read_text(encoding="utf-8").splitlines():
            # Notes cite actionable passages, not broad topic-only matches.
            line=line.strip()
            if line.startswith("- ") and ":" in line:
                symptom, fix=line[2:].split(":",1)
                docs.append(Doc("MOD-"+p.stem.upper(),"module_note",p.stem,symptom,fix.strip(),"functional",{},True))
            elif line and not line.endswith(":") and len(line.split())>7:
                # General prose supports classification; actionable segments that
                # contain conditional guidance are available as lower-priority evidence.
                if re.search(r"\b(if|needs? to|has to|must|should)\b",line,re.I):
                    docs.append(Doc("MOD-"+p.stem.upper(),"module_note",p.stem,line,line,"functional",{"general":True},True))
    return docs

def build_index(path=PAST):
    path=Path(path)
    tickets=json.loads(path.read_text(encoding="utf-8"))
    # The index is a deterministic snapshot of the specified KB, never practice data.
    if not isinstance(tickets,list) or any("input" in t or "gold" in t or "solution" not in t for t in tickets):
        raise ValueError("Index requires historical tickets, not evaluation examples.")
    INDEX.parent.mkdir(parents=True,exist_ok=True)
    INDEX.write_text(json.dumps(tickets,ensure_ascii=False,sort_keys=True),encoding="utf-8")
    return len(tickets)

class Retriever:
    def __init__(self):
        path=INDEX if INDEX.exists() else PAST
        self.docs=load_docs(json.loads(path.read_text(encoding="utf-8")))
        self.doc_tokens=[Counter(tokens(d.text)) for d in self.docs]
        counts=Counter(w for tc in self.doc_tokens for w in tc)
        self.idf={w:math.log(1+(len(self.docs)-n+.5)/(n+.5)) for w,n in counts.items()}
        self.vecs=[self.vector(tc) for tc in self.doc_tokens]
        self.chars=[grams(tc) for tc in self.doc_tokens]
    def vector(self, tc):
        x={w:(1+math.log(n))*self.idf.get(w,1.0) for w,n in tc.items()}
        norm=math.sqrt(sum(v*v for v in x.values())) or 1
        return {w:v/norm for w,v in x.items()}
    def search(self,text):
        q=Counter(tokens(text))
        qv=self.vector(q)
        qg=grams(q)
        qc=codes(text)
        ranks=[]
        for d,tc,v,cg in zip(self.docs,self.doc_tokens,self.vecs,self.chars):
            cosine=sum(x*v.get(w,0) for w,x in qv.items())
            overlap=sum(self.idf.get(w,1) for w in q.keys() & tc.keys())
            coverage=overlap/(sum(self.idf.get(w,1) for w in tc) or 1)
            dice=2*sum((qg & cg).values())/(sum(qg.values())+sum(cg.values()) or 1)
            score=.65*cosine+.18*coverage+.17*dice
            if d.record.get("general"): score*=.70
            exact=qc.intersection(d.record.get("error_codes",[]))
            if exact: score=.52+.48*score
            ranks.append((min(1.,score),d,exact))
        return sorted(ranks,key=lambda x:x[0],reverse=True)
