"""Official evaluation formulas; practice gold never enters prediction."""
from pathlib import Path
import json
import math
import statistics
import platform
from .assistant import Assistant

def f1(true, predicted):
    tp=sum(t and p for t,p in zip(true,predicted))
    fp=sum(not t and p for t,p in zip(true,predicted))
    fn=sum(t and not p for t,p in zip(true,predicted))
    den=2*tp+fp+fn
    return (2*tp/den) if den else 1.0

def calculate(gold,preds):
    n=len(gold)
    if not n or n!=len(preds): raise ValueError("Evaluation requires equally sized nonempty predictions and gold.")
    eligible=[(g,p) for g,p in zip(gold,preds) if g["relevant_source_ids"]]
    scores={
      "solvability_accuracy":sum(g["solvable_by_ai"]==p["solvable_by_ai"]["value"] for g,p in zip(gold,preds))/n,
      "clarity_f1":f1([not g["is_clear"] for g in gold],[not p["clarity"]["is_clear"] for p in preds]),
      "technical_routing_f1":f1([g["requires_technical_team"] for g in gold],[p["requires_technical_team"] for p in preds]),
      "citation_hit_rate":sum(bool(set(g["relevant_source_ids"]) & {c["id"] for c in p["citations"]}) for g,p in eligible)/len(eligible) if eligible else 0.,
      "avg_cost_usd_per_ticket":statistics.mean(p["telemetry"]["cost_usd"] for p in preds),
    }
    return {k:round(v,4) for k,v in scores.items()}

def evaluate(path,out,name,diagnostics=None):
    samples=json.loads(Path(path).read_text(encoding="utf-8"))
    assistant=Assistant()
    preds=[assistant.predict(s["input"]) for s in samples]
    gold=[s["gold"] for s in samples]
    data={"schema_version":"1.0","candidate_name":name,"dataset":Path(path).name,"n_tickets":len(samples),"metrics":calculate(gold,preds)}
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    lat=sorted(p["telemetry"]["latency_ms"]/1000 for p in preds)
    print(json.dumps(data,indent=2))
    print(f"p95 latency (nearest rank): {lat[math.ceil(.95*len(lat))-1]:.6f} s")
    print(f"Within 15 s: {sum(t<=15 for t in lat)}/{len(lat)}")
    print("Ollama successful rewrites:",sum("(used)" in p["telemetry"]["model"] for p in preds))
    print("Ollama fallback / rejected:",sum("(fallback)" in p["telemetry"]["model"] or "(rejected)" in p["telemetry"]["model"] for p in preds))
    print(f"Module accuracy (additional diagnostic): {sum(g['module']==p['classification']['module'] for g,p in zip(gold,preds))/len(gold):.4f}")
    if diagnostics:
        rows=[]
        for g,p in zip(gold,preds):
            rows.append({"ticket_id":p["ticket_id"],"predicted":{"solvable_by_ai":p["solvable_by_ai"]["value"],"is_clear":p["clarity"]["is_clear"],"requires_technical_team":p["requires_technical_team"],"module":p["classification"]["module"],"citation_ids":[c["id"] for c in p["citations"]],"confidence":p["confidence"]},"gold":{k:g[k] for k in ("solvable_by_ai","is_clear","requires_technical_team","module","relevant_source_ids")},"latency_ms":p["telemetry"]["latency_ms"],"model":p["telemetry"]["model"],"input_tokens":p["telemetry"]["input_tokens"],"output_tokens":p["telemetry"]["output_tokens"]})
        diagnostic={"python":platform.python_version(),"platform":platform.platform(),"p95_latency_seconds":lat[math.ceil(.95*len(lat))-1],"within_15_seconds":sum(t<=15 for t in lat),"module_accuracy":sum(g["module"]==p["classification"]["module"] for g,p in zip(gold,preds))/len(gold),"tickets":rows}
        diagnostic["ollama_used"]=sum("(used)" in p["telemetry"]["model"] for p in preds)
        diagnostic["ollama_fallback"]=sum("(fallback)" in p["telemetry"]["model"] for p in preds)
        diagnostic["ollama_rejected"]=sum("(rejected)" in p["telemetry"]["model"] for p in preds)
        Path(diagnostics).write_text(json.dumps(diagnostic,indent=2)+"\n",encoding="utf-8")
    return data
