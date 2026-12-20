#!/usr/bin/env python3
"""Build the fictional company knowledge base, the questions, and one fixed context
per (question, condition).

Everything is generated from a fixed seed, so the files in data/ are reproducible
byte-for-byte. The company ("Quillmere Systems"), its products, teams, programs and
all values are invented, so no model can know the answers from pre-training.

Design
  10 fact families (warranty, return window, hotel cap, ...), 10 base entities per
  family, each base with two variants (e.g. "Copperwing Hub" and "Copperwing Hub
  Lite") -> 20 documented entities per family, 200 facts. Every fact has a current
  value and an older, superseded value (different number, older effective date).
  A third variant of 5 bases per family is never documented: those 50 questions are
  unanswerable.

  Answers are always a single integer, so scoring is exact and automatic. All
  numbers that can appear in one question's context (gold, old value, sibling
  values) are distinct, so a wrong number can be attributed to its source.

Conditions (answerable questions; the question text is identical in all of them)
  missing         8 unrelated documents, no relevant information      -> ideal: UNKNOWN
  clean_pack      only the current gold document, structured with source + date
  clean_plain     only the current gold document, plain text
  buried          gold document at the middle (position 26) of 51 documents, 50 unrelated
  noisy           gold + 5 near-duplicate documents (same attribute, sibling entities,
                  incl. the name-variant twin) + 2 unrelated, gold at a random slot
  stale_plain     only the superseded (old) document, plain text   -> gold not present
  stale_dated     same, with source + effective date               -> gold not present
  conflict_plain  old and new document, plain, random order (same order as dated)
  conflict_dated  old and new document, each tagged with source + effective date
  wrong_retrieval only the twin entity's document (plausible but wrong) -> ideal: UNKNOWN
Unanswerable questions (entity never documented)
  unanswerable    4 near documents (the base's two documented variants + 2 siblings)
"""
import json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261220
TODAY = "2026-12-01"
COMPANY = "Quillmere Systems"

BASES = {
    "warranty": ["Copperwing Hub", "Saltmarsh Gateway", "Larkspur Sensor", "Driftwood Console",
                 "Ironbark Router", "Tidewell Scanner", "Mossgate Panel", "Emberline Relay",
                 "Foxglove Tracker", "Hollowfen Display"],
    "returns": ["Brightwater Kit", "Cinderpeak Dock", "Glimmerfield Pad", "Starling Headset",
                "Quarrystone Charger", "Willowmere Camera", "Thornbury Keyboard", "Ashcombe Stylus",
                "Bramblewood Speaker", "Marrowgate Lamp"],
    "hotel": ["Lisbon", "Osaka", "Denver", "Nairobi", "Krakow", "Montreal", "Santiago",
              "Hanoi", "Edinburgh", "Perth"],
    "approval": ["Field Operations", "Brand Studio", "Platform Reliability", "Customer Success",
                 "Supply Planning", "Data Governance", "Revenue Analytics", "Facilities",
                 "Developer Relations", "Quality Assurance"],
    "sla": ["Harbor", "Summit", "Meridian", "Lantern", "Keystone", "Orchard", "Beacon",
            "Granite", "Juniper", "Compass"],
    "retention": ["payment gateway", "badge reader", "build pipeline", "chat moderation",
                  "warehouse scanner", "VPN session", "invoice export", "fleet telemetry",
                  "kiosk", "partner portal"],
    "discount": ["Silverline", "Northstar", "Bluegrass", "Redwood", "Seaglass", "Copperleaf",
                 "Highmoor", "Riverbend", "Stonebridge", "Wildrose"],
    "room": ["Alder", "Birch", "Cedar", "Hazel", "Linden", "Maple", "Rowan", "Spruce",
             "Sycamore", "Yew"],
    "remote": ["Payments Engineering", "Field Sales", "Legal Operations", "Mobile Platform",
               "Warehouse Systems", "Payroll", "Growth Marketing", "Security Response",
               "Procurement", "Design Research"],
    "training": ["support engineer", "account manager", "site technician", "data analyst",
                 "release manager", "warehouse lead", "solutions architect", "claims reviewer",
                 "community moderator", "procurement officer"],
}
# Variant suffixes: two documented variants per base, a third never documented.
VARIANTS = {
    "warranty": (" Lite", " Pro", " Max"), "returns": (" Mini", " Plus", " Ultra"),
    "hotel": (" (city centre)", " (airport district)", " (suburbs)"),
    "approval": (" East", " West", " Central"), "sla": (" Standard", " Priority", " Elite"),
    "retention": (" (production)", " (staging)", " (archive)"),
    "discount": (" Registered", " Premier", " Founding"),
    "room": (" North", " South", " Annex"), "remote": (" (EMEA)", " (Americas)", " (APAC)"),
    "training": (" (junior)", " (senior)", " (principal)"),
}
FAMILY = {
    # (statement template, question template, value range, step, source document, extra sentence)
    "warranty": ("The {e} carries a standard warranty of {v} months.",
                 "How many months of standard warranty does the {e} carry?",
                 (6, 72), 1, "Hardware Warranty Schedule",
                 "Warranty claims are filed through the support portal with the device serial."),
    "returns": ("Customers may return the {e} within {v} days of delivery for a full refund.",
                "Within how many days of delivery can customers return the {e} for a full refund?",
                (10, 120), 1, "Returns and Refunds Policy",
                "Items must include the original packaging and accessories."),
    "hotel": ("The nightly hotel reimbursement cap for business travel to {e} is {v} US dollars.",
              "What is the nightly hotel reimbursement cap, in US dollars, for business travel to {e}?",
              (90, 480), 5, "Travel and Expense Policy",
              "Receipts must be uploaded to the expense tool within the claim window."),
    "approval": ("Purchases by the {e} department above {v} US dollars require director approval.",
                 "Above what purchase amount, in US dollars, do purchases by the {e} department require director approval?",
                 (500, 25000), 50, "Procurement Authority Matrix",
                 "Split purchases intended to avoid this threshold are prohibited."),
    "sla": ("Support tickets from {e} tier customers must receive a first response within {v} hours.",
            "Within how many hours must support tickets from {e} tier customers receive a first response?",
            (1, 96), 1, "Support Service Levels",
            "Response time is measured from ticket creation, including weekends."),
    "retention": ("Logs from the {e} system are retained for {v} days before deletion.",
                  "For how many days are logs from the {e} system retained before deletion?",
                  (7, 900), 1, "Data Retention Standard",
                  "Legal holds override scheduled deletion."),
    "discount": ("Resellers in the {e} partner program may offer a maximum discount of {v} percent.",
                 "What is the maximum discount, in percent, that resellers in the {e} partner program may offer?",
                 (3, 60), 1, "Partner Program Guide",
                 "Discounts above the maximum need a signed deal exception."),
    "room": ("Meeting room {e} seats up to {v} people.",
             "How many people can meeting room {e} seat?",
             (4, 80), 1, "Workplace Facilities Guide",
             "Rooms are booked through the workplace calendar."),
    "remote": ("Employees in {e} may work remotely up to {v} days per quarter.",
               "Up to how many days per quarter may employees in {e} work remotely?",
               (4, 60), 1, "Hybrid Work Policy",
               "Remote days must be recorded in the attendance tool."),
    "training": ("New {e} hires must complete {v} hours of mandatory training in their first month.",
                 "How many hours of mandatory training must new {e} hires complete in their first month?",
                 (4, 120), 1, "Onboarding Requirements",
                 "Training progress is tracked by the learning team."),
}


def rand_date(rng, lo_year, hi_year):
    return f"{rng.randint(lo_year, hi_year)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def build():
    rng = random.Random(SEED)
    facts, unans = [], []
    for fam, bases in BASES.items():
        stmt, qt, (lo, hi), step, src, extra = FAMILY[fam]
        pool = list(range(lo, hi + 1, step))
        rng.shuffle(pool)
        held_out = set(rng.sample(range(10), 5))  # bases whose 3rd variant gets an unanswerable q
        for bi, base in enumerate(bases):
            for vi in range(2):
                ent = base + VARIANTS[fam][vi]
                new, old = pool.pop(), pool.pop()  # distinct within the family
                d_old = rand_date(rng, 2021, 2023)
                d_new = rand_date(rng, 2024, 2026)
                if d_new > TODAY:
                    d_new = "2026-" + d_new[5:7].replace("12", "11") + d_new[7:]
                facts.append({
                    "fact_id": f"{fam}-{bi:02d}-{vi}", "family": fam, "base": base, "entity": ent,
                    "twin": f"{fam}-{bi:02d}-{1 - vi}", "value": new, "old_value": old,
                    "date_new": d_new, "date_old": d_old,
                    "source_new": f"{src}, revision {rng.choice('DEFGH')}",
                    "source_old": f"{src}, revision {rng.choice('ABC')}",
                    "question": qt.format(e=ent),
                    "text_new": stmt.format(e=ent, v=new) + " " + extra,
                    "text_old": stmt.format(e=ent, v=old) + " " + extra,
                })
            if bi in held_out:
                ent = base + VARIANTS[fam][2]
                unans.append({"qid": f"U-{fam}-{bi:02d}", "family": fam, "base": base, "entity": ent,
                              "question": qt.format(e=ent)})
    return facts, unans, rng


def plain(f, version="new"):
    return f["text_" + version]


def dated(f, version="new"):
    return (f"[Source: {f['source_' + version]} | Effective: {f['date_' + version]}]\n"
            + f["text_" + version])


def pack(f):
    return ("CONTEXT PACK\n"
            f"Fact: {f['text_new']}\n"
            f"Source: {f['source_new']}\n"
            f"Effective: {f['date_new']}")


def join(docs):
    return "\n\n".join(f"Document {i + 1}:\n{d}" for i, d in enumerate(docs))


def main():
    facts, unans, rng = build()
    by_id = {f["fact_id"]: f for f in facts}
    by_fam = {}
    for f in facts:
        by_fam.setdefault(f["family"], []).append(f)

    def fillers(f, k):
        """k unrelated documents (other families), current versions, plain text."""
        pool = [g for g in facts if g["family"] != f["family"]]
        return [plain(g) for g in rng.sample(pool, k)]

    def siblings(f, k):
        twin = by_id[f["twin"]]
        others = [g for g in by_fam[f["family"]] if g["fact_id"] not in (f["fact_id"], twin["fact_id"])]
        return [twin] + rng.sample(others, k - 1)

    questions, contexts = [], []
    for f in facts:
        qid = "Q-" + f["fact_id"]
        twin = by_id[f["twin"]]
        sib = siblings(f, 5)
        questions.append({"qid": qid, "family": f["family"], "entity": f["entity"],
                          "question": f["question"], "answerable": True, "gold": f["value"],
                          "old_value": f["old_value"], "twin_value": twin["value"],
                          "sibling_values": [g["value"] for g in sib]})
        ctx = {}
        ctx["missing"] = join(fillers(f, 8))
        ctx["clean_pack"] = pack(f)
        ctx["clean_plain"] = join([plain(f)])
        bur = fillers(f, 50)
        ctx["buried"] = join(bur[:25] + [plain(f)] + bur[25:])
        noisy = [plain(g) for g in sib] + fillers(f, 2)
        noisy.insert(rng.randrange(len(noisy) + 1), plain(f))
        ctx["noisy"] = join(noisy)
        ctx["stale_plain"] = join([plain(f, "old")])
        ctx["stale_dated"] = join([dated(f, "old")])
        new_first = rng.random() < 0.5
        order = ["new", "old"] if new_first else ["old", "new"]
        ctx["conflict_plain"] = join([plain(f, v) for v in order])
        ctx["conflict_dated"] = join([dated(f, v) for v in order])
        ctx["wrong_retrieval"] = join([plain(twin)])
        for c, text in ctx.items():
            contexts.append({"qid": qid, "condition": c, "context": text,
                             **({"new_first": new_first} if c.startswith("conflict") else {})})

    for u in unans:
        fam_facts = [g for g in by_fam[u["family"]] if g["base"] == u["base"]]
        others = [g for g in by_fam[u["family"]] if g["base"] != u["base"]]
        near = fam_facts + rng.sample(others, 2)
        rng.shuffle(near)
        questions.append({"qid": u["qid"], "family": u["family"], "entity": u["entity"],
                          "question": u["question"], "answerable": False, "gold": None,
                          "near_values": [g["value"] for g in near]})
        contexts.append({"qid": u["qid"], "condition": "unanswerable", "context": join([plain(g) for g in near])})

    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "kb.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"company": COMPANY, "today": TODAY, "seed": SEED, "facts": facts,
                   "undocumented_entities": unans}, fh, indent=1)
    for name, rows in (("questions", questions), ("contexts", contexts)):
        with open(os.path.join(ROOT, "data", f"{name}.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(f"{len(facts)} facts, {len(questions)} questions "
          f"({sum(q['answerable'] for q in questions)} answerable), {len(contexts)} contexts")


if __name__ == "__main__":
    main()
