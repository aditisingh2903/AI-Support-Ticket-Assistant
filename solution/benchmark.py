"""Reproducible baseline vs advanced trials. Synthetic cases are evaluation only."""
import argparse
import json
import math
from pathlib import Path
from .assistant import Assistant
from .baseline_assistant import Assistant as Original
from .evaluation import calculate

# Independent paraphrases of known historical issues, used solely for test data.
CASES=[
 ("The supplier goods received note has an abandoned unposted draft and the purchase order line stays held.","T-10046"),
 ("The salary slip displays the incorrect company logo but wage amounts are correct.","T-10052"),
 ("Available quantity is low although physical stock is present because a cancelled sales order keeps the reservation.","T-10006"),
 ("A purchase request is released but the buyer cannot convert it to a purchase order.","T-10048"),
 ("Order email goes to the former supplier contact although the buyer confirmed a new address.","MOD-PROCUREMENT"),
 ("Cash voucher preview truncates the reason text; saved reason is intact.","MOD-FINANCE"),
 ("Stock value screen is Waiting while another run is ahead of it.","MOD-INVENTORY"),
 ("Employee page does not show the published pay slip; user selected the wrong year.","MOD-HR_PAYROLL"),
]

def p95(ps):
    lat=sorted(p["telemetry"]["latency_ms"]/1000 for p in ps)
    return round(lat[math.ceil(.95*len(lat))-1],6)

def measure(a,practice,stress):
    pp=[a.predict(s["input"]) for s in practice]
    tests=[]; ps=[]
    for i,(text,expected) in enumerate(CASES):
        ticket={"ticket_id":f"T-{95000+i}","subject":"","description":text}
        p=a.predict(ticket); ps.append(p)
        cites=[x["id"] for x in p["citations"]]
        tests.append({"text":text,"expected_source":expected,"actual_sources":cites,"hit":expected in cites})
    stresses=[a.predict({"ticket_id":f"T-{800000+i}","subject":"","description":CASES[i%len(CASES)][0]}) for i in range(stress)]
    return {"practice_metrics":calculate([s["gold"] for s in practice],pp),"practice_p95_seconds":p95(pp),
            "practice_module_accuracy":sum(p["classification"]["module"]==s["gold"]["module"] for s,p in zip(practice,pp))/len(pp),
            "paraphrase_hits":sum(x["hit"] for x in tests),"paraphrase_total":len(tests),
            "paraphrases":tests,"stress_count":stress,"stress_p95_seconds":p95(stresses),
            "stress_within_15_seconds":sum(p["telemetry"]["latency_ms"]<=15000 for p in stresses)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gold",default="data/tickets/practice_tickets.json")
    ap.add_argument("--out",default="benchmark_results.json")
    ap.add_argument("--stress",type=int,default=100)
    args=ap.parse_args()
    if args.stress<1: ap.error("--stress must be positive")
    practice=json.loads(Path(args.gold).read_text(encoding="utf-8"))
    results={"baseline":measure(Original(),practice,args.stress),"advanced_offline":measure(Assistant("offline"),practice,args.stress)}
    Path(args.out).write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:{q:v for q,v in result.items() if q!="paraphrases"} for k,result in results.items()},indent=2))

if __name__=="__main__":main()
