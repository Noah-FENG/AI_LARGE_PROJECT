"""Logic-based chatbot: user text -> validated Goal, asking for clarification when needed.

1. normalise   lower-case, number words -> digits ("twelve" -> 12, "ones" -> "1s",
               "one hundred and twenty" -> 120); vague amounts ("a dozen") are rejected
2. intent      keyword rules; strong cues of two different intents = ambiguous
3. parameters  exact_total needs a nonnegative integer, most_copies a digit 0-9
4. clarify     missing / invalid / ambiguous -> ask, remember what we are waiting for
"""
import re

from game import Goal

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
         "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
         "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
VAGUE = r"\b(thousand|million|dozens?|couple|half|several|hundreds)\b"   # no exact number
PLURALS = {"zeros": 0, "zeroes": 0, "ones": 1, "twos": 2, "threes": 3, "fours": 4,
           "fives": 5, "sixes": 6, "sevens": 7, "eights": 8, "nines": 9}

# Keyword rules per intent: (regex, weight). Weight 2 = strong cue, 1 = weak cue.
RULES = {
    "exact_total": [(r"\bexact(ly)?\b", 2), (r"\btotal\b", 2), (r"\bsum\b", 2), (r"\bpoints?\b", 2)],
    "fewest_steps": [(r"\b(few|fewer|fewest|least|minimum|min)( number of)?\s+(steps|moves)\b", 2),
                     (r"\bas few\b", 2), (r"\b(shortest|quickest|fastest)\b", 2),
                     (r"\bas (fast|quickly) as\b", 2), (r"\bquick(ly)?\b", 1)],
    "most_copies": [(r"\bas many\b", 2), (r"\bmost\b", 2), (r"\bmaximi[sz]e\b", 2),
                    (r"\bcop(y|ies)\b", 2), (r"\b\d+'?s\b", 2), (r"\bcollect(ing)?\b", 1)],
}
MENU = ("I can (1) reach the exit with an exact total of points, (2) reach the exit in as "
        "few steps as possible, or (3) collect as many copies of one digit as possible. "
        "Which mission do you want?")
QUESTION = {"exact_total": "What exact total should I reach?",
            "most_copies": "Which digit should I collect?"}


def normalize(text):
    """Lower-case the text and write numbers with digits."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b(" + "|".join(PLURALS) + r")\b", lambda m: f"{PLURALS[m[1]]}s", text)
    text = re.sub(r"\b(" + "|".join(TENS) + r")[\s-]+(" + "|".join(WORDS) + r")\b",
                  lambda m: str(TENS[m[1]] + WORDS[m[2]]), text)
    text = re.sub(r"\b(" + "|".join(TENS) + r")\b", lambda m: str(TENS[m[1]]), text)
    text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: str(WORDS[m[1]]), text)
    text = re.sub(r"\ba hundred\b", "1 hundred", text)
    text = re.sub(r"\b(\d+) hundred(?:\s+and)?(?:\s+(\d+)\b)?",        # "1 hundred and 20" -> 120
                  lambda m: str(int(m[1]) * 100 + int(m[2] or 0)), text)
    return re.sub(r"\b(minus|negative)\s+(\d)", r"-\2", text)


def detect_intent(text):
    """Return (intent, None) or (None, list of competing intents)."""
    hits = {i: [w for p, w in rules if re.search(p, text)] for i, rules in RULES.items()}
    score = {i: sum(weights) for i, weights in hits.items()}
    strong = [i for i, weights in hits.items() if 2 in weights]
    if len(strong) > 1:
        return None, strong
    best = max(score.values())
    winners = [i for i, s in score.items() if s == best]
    if best == 0 or len(winners) > 1:
        return None, winners if best else []
    return winners[0], None


def parse_value(intent, text):
    """Extract and validate the parameter. Returns (value, problem or None)."""
    if re.search(VAGUE, text):
        return None, "I cannot read that amount as one exact number."
    numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\d.])", text)
    if intent == "most_copies":       # prefer "7s" / "digit 7" over any other number
        numbers = re.findall(r"(?<![\w.])(-?\d+(?:\.\d+)?)'?s\b", text) \
            or re.findall(r"\b(?:digit|number)\s+(-?\d+(?:\.\d+)?)", text) or numbers
    numbers = list(dict.fromkeys(numbers))          # unique, keep order
    if not numbers:
        return None, "missing"
    if len(numbers) > 1:
        return None, f"I found several values ({', '.join(numbers)})."
    if "." in numbers[0]:
        return None, f"{numbers[0]} is not an integer."
    value = int(numbers[0])
    if value < 0:
        return None, f"{value} is negative; the target must be a nonnegative integer."
    if intent == "most_copies" and value > 9:
        return None, f"{value} is not a digit; it must be an integer from 0 to 9."
    return value, None


class MissionChatbot:
    """Rule-based dialogue manager; remembers which mission is waiting for a parameter."""

    def __init__(self):
        self.pending = None     # intent waiting for its parameter, or "mission"
        self.context = ""       # earlier text, used after the user picks a mission

    def respond(self, utterance):
        """Returns (reply, goal). goal is None until the mission is complete and valid."""
        text = normalize(utterance)
        if re.search(r"\b(cancel|never ?mind|reset)\b", text):
            self.pending = None
            return "Okay, cancelled. Tell me a new mission.", None
        intent, competitors = detect_intent(text)
        if intent is None and self.pending == "mission" and text.strip() in ("1", "2", "3"):
            intent = ["exact_total", "fewest_steps", "most_copies"][int(text.strip()) - 1]
            text = self.context                        # menu number is not a parameter
        if intent is None and competitors:
            self.pending, self.context = "mission", text
            return f"Your request mixes {' and '.join(competitors)}. {MENU}", None
        if intent is None and self.pending not in (None, "mission"):
            intent = self.pending                      # short answer to our question
        if intent is None:
            self.pending, self.context = "mission", text
            return f"Sorry, I did not recognise a mission. {MENU}", None
        if self.pending == "mission" and not re.search(r"\d", text):
            text = self.context + " " + text           # parameter may be in the first message
        if intent == "fewest_steps":
            return self._ready(Goal("fewest_steps"))
        value, problem = parse_value(intent, text)
        if problem is None:
            goal = Goal(intent, target=value) if intent == "exact_total" else Goal(intent, digit=value)
            return self._ready(goal)
        self.pending = intent
        reply = QUESTION[intent] if problem == "missing" else f"{problem} {QUESTION[intent]}"
        return reply, None

    def _ready(self, goal):
        self.pending = None
        return f"Mission accepted: {goal.describe()}.", goal
