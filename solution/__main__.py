"""Required command-line contract."""
import argparse
import json
import os
from pathlib import Path
from .retrieval import build_index
from .assistant import Assistant,view
from .evaluation import evaluate

def main():
    parser=argparse.ArgumentParser(prog="python -m solution")
    sub=parser.add_subparsers(dest="command",required=True)
    index=sub.add_parser("index")
    index.add_argument("--tickets",required=True)
    predict=sub.add_parser("predict")
    predict.add_argument("--input",required=True)
    predict.add_argument("--output",required=True)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--gold",required=True)
    ev.add_argument("--out",required=True)
    ev.add_argument("--diagnostics",help="Optional raw evaluation diagnostics JSON outside submission/")
    ev.add_argument("--candidate-name",default=os.environ.get("CANDIDATE_NAME","Aditi Singh"))
    v=sub.add_parser("view")
    v.add_argument("--predictions",required=True)
    v.add_argument("--ticket-id",required=True)
    v.add_argument("--role",required=True,choices=["client","support","functional","developer"])
    v.add_argument("--user")
    v.add_argument("--assigned-to")
    a=parser.parse_args()
    if a.command=="index":
        print(f"Indexed {build_index(a.tickets)} historical tickets.")
    elif a.command=="predict":
        assistant=Assistant()
        with open(a.input,encoding="utf-8") as src,open(a.output,"w",encoding="utf-8") as dst:
            for line in src:
                if line.strip():
                    obj=json.loads(line)
                    dst.write(json.dumps(assistant.predict(obj),ensure_ascii=False)+"\n")
    elif a.command=="evaluate":
        evaluate(a.gold,a.out,a.candidate_name,a.diagnostics)
    elif a.command=="view":
        with open(a.predictions,encoding="utf-8") as src:
            for line in src:
                if not line.strip(): continue
                p=json.loads(line)
                if p["ticket_id"]==a.ticket_id:
                    print(json.dumps(view(p,a.role,a.user,a.assigned_to),indent=2,ensure_ascii=False))
                    return
        parser.error("Ticket not found.")
if __name__=="__main__":
    main()
