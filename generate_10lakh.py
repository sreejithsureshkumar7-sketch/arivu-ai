"""Generate 10 lakh (1,000,000) Tanglish sentences for Arivu AI.

Combinatorial grammar: many sentence templates x huge slot lists
(subjects, skills, places, people, foods, feelings, times, goals,
objects, jobs, animals, sports, festivals, weather, cities, days...)
plus all existing corpus lines. Honest note: this is synthetic
template data - quantity is huge, but real human text (books, chats,
articles) still teaches better language per sentence. Training the
full 10 lakh on CPU takes very long; train_v12 trains on a large
sample now and the full file stays ready for GPU/future training.
Run: python3 generate_10lakh.py -> corpus_10lakh.txt
"""
import random
from pathlib import Path

from generate_corpus_v5 import (ADJECTIVES, FEELINGS, FOODS, GOALS, OBJECTS,
                                PEOPLE, PLACES, SKILLS, SUBJECTS, TIMES, TOPICS)
from generate_corpus_v8 import ANIMALS, FESTIVALS, JOBS, SPORTS, WEATHER

HERE = Path(__file__).parent
rng = random.Random(101)
TARGET = 1_000_000

CITIES = ["chennai", "madurai", "coimbatore", "trichy", "salem", "vellore",
          "erode", "tirunelveli", "thanjavur", "pondicherry", "bangalore",
          "hyderabad", "mumbai", "delhi", "kolkata", "kerala", "ooty",
          "kodaikanal", "rameswaram", "kanyakumari"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
NUMBERS = ["oru", "rendu", "moonru", "naalu", "anju", "aaru", "ezhu", "ettu",
           "onbadhu", "pathu", "irubadhu", "aimbadhu", "nooru"]
VERBS = ["padikanum", "practice pannanum", "kathukanum", "mudikanum",
         "start pannanum", "try pannanum", "revision pannanum", "plan pannanum"]
REASONS = ["exam ku help aagum", "job ku chance adhigam", "skill strong aagum",
           "confidence varum", "future nalla irukum", "marks adhigam varum",
           "health nalla irukum", "manasu happy aagum", "time save aagum",
           "ellame easy aagidum"]

lines = set((HERE / "corpus_v11.txt").read_text().splitlines())
print(f"Starting lines: {len(lines)}")

def make():
    kind = rng.randrange(22)
    s, sk = rng.choice(SUBJECTS), rng.choice(SKILLS)
    p, person = rng.choice(PLACES), rng.choice(PEOPLE)
    f, feeling = rng.choice(FOODS), rng.choice(FEELINGS)
    t, goal = rng.choice(TIMES), rng.choice(GOALS)
    obj, adj = rng.choice(OBJECTS), rng.choice(ADJECTIVES)
    topic, job = rng.choice(TOPICS), rng.choice(JOBS)
    animal, sport = rng.choice(ANIMALS), rng.choice(SPORTS)
    fest, weather = rng.choice(FESTIVALS), rng.choice(WEATHER)
    city, day, month = rng.choice(CITIES), rng.choice(DAYS), rng.choice(MONTHS)
    num, verb, reason = rng.choice(NUMBERS), rng.choice(VERBS), rng.choice(REASONS)
    if kind == 0:
        return f"{t} {s} {verb} {reason}"
    if kind == 1:
        return f"{person} oda {p} la {topic} pathi pesalam {feeling} ah irukum"
    if kind == 2:
        return f"kelvi {sk} eppadi kathukalam badhil {t} practice pannu {reason}"
    if kind == 3:
        return f"{day} {p} ku ponum {person} oda {f} saapidalam"
    if kind == 4:
        return f"{city} la {weather} adhigam {t} paathu po"
    if kind == 5:
        return f"en goal {goal} adhanala {t} {sk} {verb}"
    if kind == 6:
        return f"{fest} ku {person} {city} la irundhu varuvaanga {f} seiyalam"
    if kind == 7:
        return f"{num} hour {s} padicha {reason} {t} start pannu"
    if kind == 8:
        return f"{animal} paaka {p} ku ponen {adj} ah irundhuchu {feeling} aagiten"
    if kind == 9:
        return f"kelvi {job} aaga mudiyuma badhil {sk} kathukitta kandippa mudiyum"
    if kind == 10:
        return f"{month} la {s} exam varum {t} la irundhe {verb}"
    if kind == 11:
        return f"pudhu {obj} vaanginen {adj} ah iruku {person} ku pudichiruku"
    if kind == 12:
        return f"{sport} vilayada {person} oda {p} ku ponen {feeling} ah irundhuchu"
    if kind == 13:
        return f"{t} {feeling} ah irundhen {person} kitta pesina apram manasu light aagiduchu"
    color = rng.choice(["red", "blue", "green", "yellow", "black", "white", "pink", "orange", "purple", "gold"])
    name = rng.choice(["arun", "priya", "karthik", "divya", "vijay", "anitha", "raj", "meena", "surya", "kavya", "deepak", "nisha"])
    if kind == 14:
        return f"{name} {day} {city} ku poraan {person} oda {f} saapiduvaan"
    if kind == 15:
        return f"{color} colour {obj} enakku pudikum {p} la paathen vaangalam nu iruken"
    if kind == 16:
        return f"kelvi {s} exam {month} la varuma badhil timetable paathu solluren {t} padichidu"
    if kind == 17:
        return f"{name} {sk} kathukitu irukaan {job} aaganum nu goal vechirukaan"
    if kind == 18:
        return f"{t} {animal} ku {f} kuduthen {feeling} ah saaptuchu"
    if kind == 19:
        return f"{person} {num} {obj} vaanginaanga {fest} ku gift kuduka poraanga"
    if kind == 20:
        return f"{city} la {sport} match nadakudhu {name} oda paaka poren"
    return f"{month} {day} {topic} seminar {p} la iruku {person} oda poren {reason}"

attempts = 0
while len(lines) < TARGET and attempts < TARGET * 6:
    lines.add(make())
    attempts += 1
    if attempts % 200000 == 0:
        print(f"  {len(lines)} unique sentences...")

out = sorted(lines)[:TARGET]
(HERE / "corpus_10lakh.txt").write_text("\n".join(out) + "\n")
words = set(" ".join(out[:20000]).split())
print(f"Sentences: {len(out)}")
print(f"Sample unique words (first 20000 lines): {len(words)}")
print(f"Total words approx: {sum(len(x.split()) for x in out)}")
