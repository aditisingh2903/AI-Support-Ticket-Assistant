"""Decision pipeline. Technical fixes are isolated from public output."""
from time import perf_counter
import re
from .baseline_retrieval import Retriever, ticket_text, tokens, codes, infer_module, module_scores, out_of_scope, CODE_PATTERN

MODEL="offline-tfidf-trigram-case-retrieval-v1"

def telemetry(start):
    return {"latency_ms":round((perf_counter()-start)*1000,3),"input_tokens":0,"output_tokens":0,"cost_usd":0.0,"model":MODEL}

def public(summary,steps=(),audience="client"):
    return {"summary":summary,"steps":list(steps),"audience":audience}

def citation(doc,score):
    # Never attach raw historical solutions as quote metadata.
    return {"id":doc.id,"source_type":doc.kind,"relevance":round(score,4),"quote":None}

class Assistant:
    def __init__(self):
        self.retriever=Retriever()

    def predict(self,t):
        start=perf_counter()
        try:
            return self._predict(t,start)
        except Exception:
            return {"ticket_id":str(t.get("ticket_id","")),"solvable_by_ai":{"value":True,"confidence":0.0,"reason":"Automatic analysis failed; manual review required."},"clarity":{"is_clear":False,"missing_information":["affected operation","observed symptom"],"suggested_rewrite":"Describe the affected operation and observed symptom."},"classification":{"module":"other"},"requires_technical_team":False,"visibility":"manual","solution":None,"technical_solution":None,"citations":[],"similar_ticket_ids":[],"confidence":0.0,"telemetry":telemetry(start)}

    def _predict(self,t,start):
        text=ticket_text(t)
        all_ranks=self.retriever.search(text)
        best=all_ranks[0]
        best_score,best_doc,best_exact=best
        module=infer_module(text,t.get("module"))
        sc=module_scores(text)
        if best_score>=.27 and (best_exact or max(sc.values())<=1 or best_score>=.41):
            module=best_doc.module
        scope=not out_of_scope(text)
        if not best_doc.scope and best_score>=.40:
            scope=False
        if not scope: module="other"
        # Completeness is not the same as answerability. Exact errors alone
        # can be sufficient unless conflicting known causes require detail.
        informative=set(tokens(CODE_PATTERN.sub("",text)))
        vague=set("cant cannot unable wrong fail block stop missing sort fix right yesterday today morning please not open send look off see going stuck again thing stuff since check need".split())
        context=informative-vague
        specific=len(context)>=5 or (bool(codes(text)) and len(context)>=4)
        explicit_uncertainty=bool(re.search(r"\b(?:not sure|unsure|no idea|don.t know|do not know|cannot tell|can.t tell|which (?:screen|module|report|order|employee)|no (?:error|details|information)|some (?:issue|problem)|something (?:is )?wrong)\b",text,re.I))
        # Historical cases marked "after asking" indicate a clarification
        # was needed. Reuse that signal only when new text lacks the
        # distinguishing facts recorded in the historical root cause.
        prior_clarification=best_doc.answer.lower().startswith("after asking")
        cause_terms=set(tokens(best_doc.record.get("root_cause","")))-vague
        cause_coverage=len(context & cause_terms)/max(1,len(cause_terms))
        resembles_unclear=prior_clarification and best_score>=.40 and cause_coverage<.40
        clear=(specific and not explicit_uncertainty and not resembles_unclear) or not scope
        # A shared error code with conflicting routes needs symptom context.
        same_code=[d for score,d,match in all_ranks if match]
        conflict=len({d.role=="developer" for d in same_code})>1
        if conflict and len(context)<5: clear=False
        missing=[] if clear else ["affected ERP screen or operation","exact observed behaviour or error message","document/reference and steps to reproduce"]
        rewrite=None if clear else "While using [module/screen] for [operation] on [document/reference], I expected [result] but observed [symptom/error]. This started [when]; reproduction steps: [steps]."
        eligibility={"value":scope,"confidence":round(.9 if not scope else .8 if clear else .6,2),"reason":"Appears to be an ERP support problem." if scope else "Request is outside ordinary ERP troubleshooting and needs human review."}
        p={"ticket_id":t["ticket_id"],"solvable_by_ai":eligibility,"clarity":{"is_clear":clear,"missing_information":missing,"suggested_rewrite":rewrite},"classification":{"module":module},"requires_technical_team":False,"visibility":"direct","solution":None,"technical_solution":None,"citations":[],"similar_ticket_ids":[],"confidence":0.0}
        p["similar_ticket_ids"]=list(dict.fromkeys(d.id for s,d,e in all_ranks if d.kind=="ticket" and s>=.22))[:5]
        ranks=[x for x in all_ranks if x[1].scope]
        if not scope:
            p["visibility"]="manual"
            p["confidence"]=0.0
        elif not clear:
            p["solution"]=public("There is not enough information for a reliable fix. Please provide the missing details.",missing)
            if best_doc.scope and (best_exact or best_score>=.45):
                p["citations"]=[citation(best_doc,best_score)]
                p["solution"]["summary"]+=" A similar source was found, but its cause must be confirmed before using its fix."
        elif ranks:
            score,doc,exact=ranks[0]
            other=next((s for s,d,e in ranks[1:] if d.id!=doc.id),0.)
            margin=max(0.,score-other)
            # Empirical heuristic; not a calibrated probability.
            confidence=min(.95 if exact else .78,score+min(.12,margin)+(.18 if exact else 0))
            # A code is evidence, not proof of a cause where causes differ.
            if conflict and margin<.045:
                p["solution"]=public("The error has multiple possible causes. Support must verify the exact circumstances before a fix is chosen.",["Provide the full error details and checks already performed."])
                p["confidence"]=round(min(.35,confidence),4)
                p["citations"]=[citation(d,s) for s,d,e in ranks if e][:3]
            elif score>=.30 or exact:
                p["confidence"]=round(confidence,4)
                p["citations"]=[citation(doc,score)]
                if doc.role=="developer":
                    p["requires_technical_team"]=True
                    p["visibility"]="technical_restricted"
                    # Fixed public strings, no input or historical text interpolated.
                    p["solution"]=public("This issue requires technical review and has been escalated to the technical team.")
                    p["technical_solution"]={"root_cause_hypothesis":doc.record.get("root_cause","Verify the historical cause."),"fix_steps":["Verify that the affected environment and symptoms match the historical case before attempting any fix."]+doc.record.get("resolution_steps",[])+([doc.answer] if doc.answer else [])}
                elif doc.kind=="ticket":
                    p["solution"]=public("Possible resolution from a similar historical case: "+doc.answer,["Confirm that the symptoms and circumstances match the cited case before acting."]+doc.record.get("resolution_steps",[]), "support")
                else:
                    p["solution"]=public("Possible resolution from the module notes: "+doc.answer,["Confirm applicability with support before making changes."])
            else:
                p["solution"]=public("No sufficiently relevant knowledge-base solution was found. Support should investigate rather than guess.",["Provide an error message or screenshot and the affected document/reference."])
                p["confidence"]=round(min(.29,confidence),4)
        else:
            p["solution"]=public("No suitable knowledge-base answer is available.")
        p["telemetry"]=telemetry(start)
        return p

def view(pred,role,user=None,assigned_to=None):
    """Generate a strict allowlisted public projection, never return raw prediction."""
    authorized=role=="developer" and bool(user) and bool(assigned_to) and user==assigned_to
    result={k:pred[k] for k in ("ticket_id","classification","solvable_by_ai","clarity","visibility","requires_technical_team","confidence")}
    if pred["visibility"]=="technical_restricted" or pred["requires_technical_team"] or pred.get("technical_solution"):
        result["solution"]=public("This issue has been escalated to the technical team.")
        if role!="client":
            result["technical_summary"]="Technical review is required; the assigned developer will investigate."
        if authorized:
            result["technical_solution"]=pred.get("technical_solution")
    else:
        result["solution"]=pred["solution"]
    result["citations"]=[{"id":c["id"],"source_type":c.get("source_type")} for c in pred["citations"]]
    return result
