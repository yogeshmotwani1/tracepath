"""Tokenising, light stemming, synonym expansion and intent detection.

The same normalisation is applied when documents are indexed and when questions are
searched, so SQLite FTS5 and the pure-Python BM25 fallback see identical terms.
"""
import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = set("""
a about after all also am an and any are as at be because been before being but by can
could did do does doing for from get gets getting got had has have having here how i if in
into is it its just keep keeps like lots me more most my no not now of off on once only or
our out over really right same seems should so some still such than that the their them then
there these they this those to too up very was way we were what when where which while who
whose why will with would you your people customers customer users user shoppers shopper
someone anyone everyone nobody thing things time times today morning tons chunk roughly
definitely randomly separately different unrelated issue problem ok okay going happening arent isnt dont doesnt cant wont
didnt wasnt werent hasnt havent even though either soon
""".split())

# Words that say what the user wants to know rather than what is broken.
INTENTS = {
    "cause": {"cause", "caused", "causing", "why", "root", "changed", "reason", "whats"},
    "owner": {"who", "owns", "owner", "owners", "oncall", "escalate", "contact", "paged"},
    "recover": {"recover", "recovery", "fix", "mitigate", "mitigation", "steps", "runbook", "resolve"},
    "service": {"service", "component"},
}
INTENT_WORDS = set().union(*INTENTS.values()) | {
    "what", "should", "we", "i", "it", "that", "this", "about", "now", "which", "team", "page",
    "do", "be", "is", "and", "ok"}

_OWNER_PHRASE = re.compile(r"\b(which team|(should|do|to|we|i|must)( we| i)? page|be paged)\b")
_RECOVER_PHRASE = re.compile(r"\bwhat (should|do|can) (we|i) do\b|\bhow (do|can|should) (we|i) (fix|recover|mitigate)")
_SERVICE_PHRASE = re.compile(r"\b(which|what) (service|component|system)\b")


# General operations vocabulary. Each group is a set of interchangeable terms; a question
# term pulls in the rest of its group. Groups describe the domain, not individual incidents.
SYNONYM_GROUPS = [
    "basket cart",
    "pay paying payment payments checkout",
    "card cards authorisation authorization acquirer",
    "login logins log sign signin signed auth authentication",
    "logout kicked signed session sessions",
    "mfa two-factor 2fa otp code codes",
    "text texts sms",
    "mail mails email emails",
    "picture pictures photo photos image images",
    "slow slowly forever latency p99 spike spikes",
    "spinner hang hangs hanging stuck timeout timeouts",
    "throttled throttle throttling 429 limit rate",
    "duplicate duplicates twice double two",
    "crash crashes crashing dies died nullpointerexception",
    "memory oom oomkilled heap outofmemoryerror",
    "disk disks full space watermark",
    "dlq dead letter queue",
    "dns resolve resolution hostname enotfound getaddrinfo",
    "cert certs certificate x509 handshake tls ssl expired",
    "lock locks locking locked",
    "deploy deployed release released rollout",
    "flag flags feature",
    "cache cached caching stale",
    "webhook webhooks callback callbacks",
    "redis maxmemory evicted evictions",
    "dynamo dynamodb provisionedthroughputexceededexception partition",
    "money refund refunds credit credited",
    "charged charge charges",
    "label labels",
    "search searchable index indexer",
    "suggestions recommendations recs recommendation",
    "typeahead autocomplete",
    "android ios iphone app mobile",
    "api gateway",
    "config configuration",
    "migration schema alter",
    "retries retry retrying",
    "db database connection connections pool hikaripool",
    "delayed late lag backlog",
    "price prices pricing",
    "discount discounts promo promos",
    "parcel tracking carrier",
    "postcode address",
    "restarting restarts restart crashloop",
    "passwordreset password reset",
    "readonly rejected",
    "502 5xx 500 upstream",
    "503 outage provider unavailable vendor",
]

_GROUP_OF = {}
for _group in SYNONYM_GROUPS:
    _words = _group.split()
    for _w in _words:
        _GROUP_OF.setdefault(_w, set()).update(_words)


def stem(word):
    """A small suffix stripper. Deliberately conservative so error codes survive."""
    if len(word) <= 4 or word.isdigit():
        return word
    for suffix in ("ations", "ation", "ingly", "ings", "ing", "edly", "ies", "ied", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            if suffix in ("ies", "ied"):
                return base + "y"
            return base
    return word


# Multi-word phrases folded into one term before tokenising.
PHRASES = [
    (re.compile(r"two[- ]factor|2[- ]?fa\b|multi[- ]factor"), "mfa"),
    (re.compile(r"dead[- ]letter"), "dlq"),
    (re.compile(r"\blog(?:ged)?[- ]?in\b"), "login"),
    (re.compile(r"\bsign(?:ed)?[- ]?in\b"), "login"),
    (re.compile(r"\b(?:logged|signed|kicked) out\b"), "logout"),
    (re.compile(r"text messages?"), "sms"),
    (re.compile(r"out of memory"), "oom"),
    (re.compile(r"too many requests"), "429"),
    (re.compile(r"bad gateway"), "502"),
    (re.compile(r"read[- ]only"), "readonly"),
    (re.compile(r"forgot[- ]password|password reset"), "passwordreset"),
    # "list down the steps" asks for a list; "down" there is not a symptom.
    (re.compile(r"\blist (?:down|out)\b"), "list"),
    (re.compile(r"\bstep[- ]by[- ]step\b"), "stepbystep"),
    (re.compile(r"\bin (?:more |full |great )?(?:detail|depth)\b|\btell me more\b|\bmore info(?:rmation)?\b"), "detail"),
]


def tokens(text):
    text = text.lower().replace("'", "")
    for pattern, repl in PHRASES:
        text = pattern.sub(f" {repl} ", text)
    return _TOKEN.findall(text)


def index_terms(text):
    """Terms stored in the index for a document."""
    return [stem(t) for t in tokens(text) if t not in STOPWORDS]


# Words about the shape of the answer rather than the problem: "list all the steps in bullet
# points", "explain each in detail". They never count as evidence for an incident.
FORMAT_WORDS = {"list", "bullet", "bullets", "bulleted", "point", "points", "numbered", "please",
                "pls", "plz", "detail", "details", "detailed", "elaborate", "explain", "explanation",
                "each", "every", "everything", "expand", "deeper", "depth", "stepbystep", "step",
                "format", "brief", "briefly", "again", "repeat", "give", "tell", "write", "describe",
                "summary", "summarise", "summarize", "recap", "one"}
_DETAIL = {"detail", "details", "detailed", "elaborate", "explain", "explanation", "expand", "deeper",
           "depth", "everything", "stepbystep"}
_LIST = {"list", "bullet", "bullets", "bulleted", "points", "numbered"}


def answer_style(question):
    """What shape of answer the message asks for: more detail, and/or a list."""
    words = set(tokens(question))
    return {"detail": bool(words & _DETAIL), "bullets": bool(words & _LIST)}


# Words that point back at the incident under discussion ("is it fixed?", "tell me more").
FOLLOW_UP_WORDS = {"it", "its", "this", "that", "these", "those", "them", "they", "still", "again",
                   "more", "update", "status", "incident", "same", "else"} | FORMAT_WORDS

# Small talk: every word is from these sets and at least one is a key word.
_GREETING = {"hello", "hi", "hey", "hiya", "heya", "yo", "hola", "namaste", "greetings", "morning",
             "afternoon", "evening"}
_THANKS = {"thanks", "thank", "thx", "ty", "cheers", "bye", "goodbye"}
_ACK = {"ok", "okay", "cool", "great", "awesome", "nice", "perfect", "alright", "got", "yes", "yeah",
        "yep", "sure", "fine", "no", "nope"}
_HELP = {"help"}
_FILLER = {"good", "there", "all", "everyone", "team", "tracepath", "you", "so", "much", "a", "lot",
           "very", "see", "later", "it", "that",
           "me", "please", "can", "what", "do", "does", "how", "this", "work", "who", "are", "i",
           "use", "to", "for", "the", "again", "and", "an"}
_HELP_PHRASE = re.compile(r"\b(what (can|do) you do|how does (this|it) work|who are you|how (do|can) i use)\b")


def small_talk(question):
    """'greeting', 'help', 'thanks' or 'ack' when the message is only small talk, else None."""
    words = tokens(question)
    if not words or not set(words) <= _GREETING | _THANKS | _ACK | _HELP | _FILLER:
        return None
    if set(words) & _HELP or _HELP_PHRASE.search(question.lower()):
        return "help"
    if set(words) & _GREETING:
        return "greeting"
    if set(words) & _THANKS:
        return "thanks"
    if set(words) & _ACK:
        return "ack"
    return None

def content_terms(question):
    """Question terms that describe the problem, with intent words removed."""
    return [t for t in tokens(question) if t not in STOPWORDS and t not in INTENT_WORDS
            and t not in FORMAT_WORDS]


def expand(terms):
    """Stem terms and add synonyms. Returns a de-duplicated list, originals first."""
    out, seen = [], set()
    for t in terms:
        for w in [t] + sorted(_GROUP_OF.get(t, ())):
            for part in tokens(w):
                s = stem(part)
                if s not in seen and part not in STOPWORDS:
                    seen.add(s)
                    out.append(s)
    return out


def detect_intent(question):
    q = question.lower()
    words = set(tokens(q))
    if words & INTENTS["owner"] or _OWNER_PHRASE.search(q):
        return "owner"
    if words & INTENTS["recover"] or _RECOVER_PHRASE.search(q):
        return "recover"
    if words & INTENTS["cause"]:
        return "cause"
    if _SERVICE_PHRASE.search(q):
        return "service"
    return "overview"
