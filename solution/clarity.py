"""Ticket completeness using observed evidence and case ambiguity."""
import re
from .retrieval import CODE_PATTERN, codes, tokens, module_scores

VAGUE=set("cant cannot unable wrong fail block stop missing sort fix right yesterday today morning please not open send look off see going stuck again thing stuff since check need issue problem urgent happen happening time help".split())
UNCERTAIN=re.compile(r"\b(?:not sure|unsure|no idea|don.t know|do not know|cannot tell|can.t tell|which (?:screen|module|report|order|employee)|no (?:details|information)|some (?:issue|problem)|something (?:is )?wrong|not (?:specified|mentioned|provided)|no (?:screenshot|error message))\b", re.I)
SYMPTOM=re.compile(r"\b(?:not|cannot|can't|cant|never|missing|incorrect|wrong|empty|blank|failed|fails|blocked|stuck|stopped|repeated|duplicate|error|unavailable|refuses|slow|timeout|greyed|disabled|nahi|nhi)\b",re.I)
DETAIL=re.compile(r"\b(?:after|before|when|while|although|despite|but|only|since|already|instead of|whereas|even though)\b",re.I)
OBJECT=re.compile(r"\b(?:invoice|bill|order|receipt|employee|staff|item|stock|quote|payment|run|report|file|pdf|login|screen|document|ticket|transfer|voucher|payslip|serial|label|contact|company|profile|request|record|account|bank|attendance|leave|export|print|page|menu)\b",re.I)

def assess(text,scope,best_doc,best_score,conflict,conflict_margin=0.):
    content=set(tokens(CODE_PATTERN.sub("",text)))-VAGUE
    exact=bool(codes(text))
    object_present=bool(OBJECT.search(text)) or max(module_scores(text).values())>0
    symptom_present=bool(SYMPTOM.search(text)) or exact
    detail_present=bool(DETAIL.search(text)) or bool(re.search(r"\b\d+\b",CODE_PATTERN.sub("",text)))
    explicit=bool(UNCERTAIN.search(text))
    prior=best_doc.answer.lower().startswith("after asking")
    cause_terms=set(tokens(best_doc.record.get("root_cause","")))-VAGUE
    cause_coverage=len(content & cause_terms)/max(1,len(cause_terms))
    similar_vague=prior and best_score>=.40 and cause_coverage<.40 and not (detail_present and cause_coverage>=.2)
    # Distinguish a concise but specific report from an empty request.
    specific=len(content)>=5 or (exact and len(content)>=4) or (object_present and symptom_present and detail_present and len(content)>=4)
    clear=not scope or (specific and not explicit and not similar_vague)
    if scope and conflict and (len(content)<5 or (not detail_present and conflict_margin<.12)): clear=False
    missing=[]
    if not clear:
        if not object_present: missing.append("affected ERP screen or operation")
        if not symptom_present: missing.append("exact observed behaviour or error message")
        if not detail_present: missing.append("steps to reproduce and the circumstances when the issue occurs")
        if conflict: missing.append("what checks were already performed and what changed before the error")
        if explicit or similar_vague: missing.append("specific document/reference and the missing contextual details")
        if not missing: missing.append("specific document/reference and steps to reproduce")
    return clear,missing
