"""Contrastive sparse reranking over the shared KB; no practice or gold inputs."""
from collections import Counter, defaultdict
import math
import re
from .retrieval import Retriever, tokens, codes, CODE_PATTERN, ticket_text

# Phrase vocabulary describes general ERP operations, not ticket-specific answers.
# Match concepts before tokenization so related terms carry the same signal.
PHRASES = (
    (r"\b(?:on[- ]hand|physical stock|stock on hand)\b", "physical stock"),
    (r"\b(?:available stock|free quantity|available quantity)\b", "free stock"),
    (r"\b(?:goods received note|grn|goods receipt note)\b", "goods receipt"),
    (r"\b(?:purchase requisition|purchase request|buying request)\b", "buy request"),
    (r"\b(?:pay slip|salary slip)\b", "payslip"),
    (r"\b(?:financial year|fiscal year)\b", "account year"),
    (r"\b(?:month end|month-end|month closing)\b", "month close"),
    (r"\b(?:signed off|authorised|authorized)\b", "approved"),
    (r"\b(?:re-try|try again|re-run)\b", "retry"),
    (r"\b(?:sign-in|logged in|log in)\b", "login"),
    (r"\b(?:zeroes|zeros)\b", "zero"),
    (r"\b(?:repeatedly|over and over|twice|two times)\b", "repeat"),
)

def normalize(text):
    text=text.lower()
    for pattern,replacement in PHRASES:
        text=re.sub(pattern,replacement,text)
    return text

def sequence(text):
    return tokens(normalize(CODE_PATTERN.sub("",text)))

def bigrams(seq):
    return set(zip(seq,seq[1:]))

def features(seq):
    return set(seq)

class AdvancedRetriever(Retriever):
    """Retrieve with the sparse baseline then rerank by discriminating evidence.

    Exact known codes/config keys identify graph-like groups of cases; they
    do not prove the same cause. Contrastive evidence breaks ties only when
    the query actually contains a distinguishing symptom.
    """
    def __init__(self):
        super().__init__()
        self.seq=[sequence(d.text) for d in self.docs]
        self.words=[features(s) for s in self.seq]
        self.pairs=[bigrams(s) for s in self.seq]
        self.keys=defaultdict(set)
        for i,d in enumerate(self.docs):
            for key in d.record.get("error_codes",[])+d.record.get("config_keys",[]):
                if key: self.keys[key.upper()].add(i)
        self.loc={id(d):i for i,d in enumerate(self.docs)}
        self.specific=Counter(w for terms in self.words for w in terms)

    def search(self,text):
        # Use original query for robust exact-code detection; normalize both
        # query and document text for the second, independent ranking signal.
        base=super().search(text)
        qseq=sequence(text); qw=features(qseq); qp=bigrams(qseq)
        code_matches=codes(text)
        key_matches={i for k,indices in self.keys.items() if k in code_matches or re.search(r"(?<!\w)"+re.escape(k)+r"(?!\w)",text,re.I) for i in indices}
        rescored=[]
        for score,d,exact in base:
            i=self.loc[id(d)]
            words=self.words[i]; pairs=self.pairs[i]
            shared=qw & words
            # Weight rare evidence more strongly than broad ERP vocabulary.
            support=sum(math.log1p(len(self.docs)/(1+self.specific[w])) for w in shared)
            total=sum(math.log1p(len(self.docs)/(1+self.specific[w])) for w in qw)
            qcoverage=support/max(total,1e-8)
            phrase=len(qp & pairs)/max(1,len(qp))
            # Conservative boost: preserve baseline and don't fabricate a match.
            boost=.08*qcoverage+.05*phrase
            if i in key_matches and not exact: boost+=.12
            improved=min(1.,score+boost*(1-score))
            rescored.append((improved,d,exact))
        return sorted(rescored,key=lambda x:x[0],reverse=True)

    def expand(self, original, rewrite, original_ranks):
        """Bounded rank fusion: never replace original evidence, preserve code matches."""
        if not rewrite: return original_ranks
        secondary={id(d):score for score,d,_ in self.search(rewrite)}
        combined=[]
        for score,d,exact in original_ranks:
            new=secondary.get(id(d),0)
            # Require real original-query evidence before an LLM rewrite can
            # increase a source score. It cannot introduce new exact codes.
            delta=.16*max(0.,new-score) if score>=.12 and not exact else 0.
            combined.append((min(1.,score+delta),d,exact))
        return sorted(combined,key=lambda x:x[0],reverse=True)
