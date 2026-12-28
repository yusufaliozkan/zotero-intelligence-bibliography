"""Which countries, intelligence agencies, people and places each item mentions.

Run by all_items.ipynb during the nightly full update. It writes item_mentions.csv, one row per
(item, mention), so the home page dashboard can count mentions for whatever items the filters
select, instantly, and list the items behind any bar.

- Countries: from titles, by name or adjective (see country_mentions.py).
- Agencies: a curated list with every name each agency goes by, so MI6, SIS and "Secret
  Intelligence Service" count as one. Edit AGENCIES below to add one.
- People: found automatically by spaCy in titles and abstracts, then cleaned up: surnames merged
  with full names, abbreviations dropped, an item's own authors not counted, and names in
  NOT_PEOPLE never counted.
- Places: cities and regions found by spaCy (countries are left to the country map).
"""
import re
from collections import Counter

import pandas as pd

from country_mentions import count_country_mentions, _pattern as _country_pattern
import pycountry

# ── Agencies: canonical name -> the ways titles and abstracts refer to it ──────────────────
# Acronyms match only in capitals; full names in any capitalisation. Whole words only.
AGENCIES = {
    "CIA": {"acronyms": ["CIA"], "names": ["Central Intelligence Agency"]},
    "NSA": {"acronyms": ["NSA"], "names": ["National Security Agency"]},
    "FBI": {"acronyms": ["FBI"], "names": ["Federal Bureau of Investigation"]},
    "DIA": {"acronyms": ["DIA"], "names": ["Defense Intelligence Agency"]},
    "NRO": {"acronyms": ["NRO"], "names": ["National Reconnaissance Office"]},
    "ODNI": {"acronyms": ["ODNI", "DNI"], "names": ["Office of the Director of National Intelligence", "Director of National Intelligence"]},
    "OSS": {"acronyms": ["OSS"], "names": ["Office of Strategic Services"]},
    "MI6 (SIS)": {"acronyms": ["MI6", "MI-6", "SIS"], "names": ["Secret Intelligence Service"]},
    "MI5": {"acronyms": ["MI5", "MI-5"], "names": ["British Security Service"]},   # not "Security Service" alone: generic
    "GCHQ": {"acronyms": ["GCHQ"], "names": ["Government Communications Headquarters"]},
    "GC&CS / Bletchley Park": {"acronyms": ["GC&CS", "GCCS", "Bletchley"], "names": ["Government Code and Cypher School", "Bletchley Park"]},
    "SOE": {"acronyms": ["SOE"], "names": ["Special Operations Executive"]},
    "Joint Intelligence Committee": {"acronyms": ["JIC"], "names": ["Joint Intelligence Committee"]},
    "Room 40": {"acronyms": [], "names": ["Room 40"]},
    "KGB": {"acronyms": ["KGB"], "names": []},
    "NKVD": {"acronyms": ["NKVD", "NKGB", "MGB"], "names": []},
    "Cheka / OGPU": {"acronyms": ["Cheka", "OGPU", "Vecheka"], "names": []},   # not "GPU": graphics processors
    "GRU": {"acronyms": ["GRU"], "names": []},
    "FSB": {"acronyms": ["FSB"], "names": ["Federal Security Service"]},
    "SVR": {"acronyms": ["SVR"], "names": ["Foreign Intelligence Service of the Russian Federation"]},
    "SMERSH": {"acronyms": ["SMERSH", "Smersh"], "names": []},
    "Okhrana": {"acronyms": ["Okhrana"], "names": []},
    "Stasi": {"acronyms": ["Stasi", "MfS"], "names": ["Ministry for State Security", "Ministerium für Staatssicherheit"]},
    "BND": {"acronyms": ["BND"], "names": ["Bundesnachrichtendienst"]},
    "BfV": {"acronyms": ["BfV"], "names": ["Bundesamt für Verfassungsschutz", "Federal Office for the Protection of the Constitution"]},
    "Abwehr": {"acronyms": ["Abwehr"], "names": []},
    "Gestapo": {"acronyms": ["Gestapo"], "names": []},
    "Sicherheitsdienst (SD)": {"acronyms": [], "names": ["Sicherheitsdienst"]},
    "DGSE / SDECE": {"acronyms": ["DGSE", "SDECE"], "names": []},
    "Mossad": {"acronyms": ["Mossad"], "names": []},
    "Shin Bet": {"acronyms": ["Shabak"], "names": ["Shin Bet", "Israel Security Agency"]},
        "Unit 8200": {"acronyms": [], "names": ["Unit 8200"]},
    "ISI": {"acronyms": ["ISI"], "names": ["Inter-Services Intelligence"]},
    "R&AW": {"acronyms": ["R&AW", "RAW"], "names": ["Research and Analysis Wing"]},
    "MSS (China)": {"acronyms": ["MSS"], "names": []},   # the full name also translates the Stasi's
    "ASIO": {"acronyms": ["ASIO"], "names": ["Australian Security Intelligence Organisation"]},
    "ASIS": {"acronyms": ["ASIS"], "names": ["Australian Secret Intelligence Service"]},
    "CSIS (Canada)": {"acronyms": [], "names": ["Canadian Security Intelligence Service"]},   # "CSIS" alone is also a think tank
    "AIVD": {"acronyms": ["AIVD"], "names": []},
    "SAVAK": {"acronyms": ["SAVAK"], "names": []},
    "Securitate": {"acronyms": ["Securitate"], "names": []},
    "StB": {"acronyms": ["StB"], "names": []},
    "Kempeitai": {"acronyms": ["Kempeitai"], "names": []},
    "MİT (Turkey)": {"acronyms": ["MİT"], "names": ["Milli İstihbarat Teşkilatı", "Turkish National Intelligence Organization"]},
    "DINA (Chile)": {"acronyms": ["DINA"], "names": []},
    "PIDE (Portugal)": {"acronyms": ["PIDE"], "names": []},
}

# Never counted as people (podcast hosts named in every episode description, abbreviations, etc.)
NOT_PEOPLE = {"Andrew Hammond", "Harry Kemsley", "Sean Corbett", "David McCloskey", "Gordon Corera", "Gordon",
              "Andrew", "David", "Harry", "Join Intohistory", "Tony Pastor", "Dom Johnson", "Becki Hills", "Alfie Rowe", "Emma Jackson", "Joe Pettit",
              "IC", "Twitter", "MI6", "GRU", "Allied", "Congress", "Brexit", "Covid", "COVID",
              "Cold War", "God", "Lenin's", "Bond"}

# Spellings of the same person (checked before any automatic merging)
PERSON_NAMES = {"Stalin": "Joseph Stalin", "Josef Stalin": "Joseph Stalin", "Hitler": "Adolf Hitler",
                "Putin": "Vladimir Putin", "Churchill": "Winston Churchill", "John le Carré’s": "John le Carré",
                "Le Carré": "John le Carré", "Snowden": "Edward Snowden", "Philby": "Kim Philby",
                "Harold Philby": "Kim Philby", "Biden": "Joe Biden", "Obama": "Barack Obama", "Trump": "Donald Trump",
                "Eisenhower": "Dwight D. Eisenhower", "Dwight Eisenhower": "Dwight D. Eisenhower",
                "JFK": "John F. Kennedy", "John Kennedy": "John F. Kennedy", "Reagan": "Ronald Reagan",
                "Nixon": "Richard Nixon", "Truman": "Harry S. Truman", "Harry Truman": "Harry S. Truman",
                "Lenin": "Vladimir Lenin", "Mao": "Mao Zedong", "Mao Tse-tung": "Mao Zedong", "Thatcher": "Margaret Thatcher"}
# Surnames shared by several well-known people: never merged automatically ("Bush" could be either President Bush)
SHARED_SURNAMES = {"Bush", "Kennedy", "Roosevelt", "Johnson", "Clinton", "Adams", "Chamberlain", "Gandhi",
                   "Castro", "Bhutto", "Kim", "Lee", "Smith", "Brown", "Jones", "Wilson", "Taylor"}

# Spellings of the same place
PLACE_NAMES = {"Washington, D.C.": "Washington", "Washington DC": "Washington", "Washington D.C.": "Washington",
               "the Middle East": "Middle East", "the Balkans": "Balkans", "the Gulf": "Gulf", "the Caucasus": "Caucasus",
               "the Arctic": "Arctic", "the West": "West", "the Far East": "Far East", "the Pacific": "Pacific",
               "the Baltic": "Baltic", "the Indo-Pacific": "Indo-Pacific", "the Horn of Africa": "Horn of Africa",
               "Petrograd": "St Petersburg", "Leningrad": "St Petersburg", "St. Petersburg": "St Petersburg",
               "Saint Petersburg": "St Petersburg"}
NOT_PLACES = {"West", "East", "North", "South", "Earth", "World", "Commonwealth", "Empire", "Allied",
              "U.S.", "US", "U.S.A.", "USA", "U.K.", "UK", "USSR", "U.S.S.R."}   # countries, in forms spaCy keeps


def _agency_patterns():
    out = {}
    for name, spec in AGENCIES.items():
        parts = [re.escape(a) for a in spec["acronyms"]]
        if spec["names"]:
            parts.append("(?i:" + "|".join(re.escape(n) for n in spec["names"]) + ")")
        out[name] = re.compile(r"(?<![\w&])(?:" + "|".join(parts) + r")(?![\w&])")
    return out


NAME_PARTICLES = {"le", "la", "de", "du", "da", "di", "del", "van", "von", "der", "den", "bin", "ibn", "al", "el", "ben"}


def _clean_person(text):
    t = re.sub(r"[’']s$", "", text.strip())                  # Stalin's -> Stalin
    t = re.sub(r"^(the|The)\s+", "", t)
    t = re.sub(r"\s+", " ", t).strip(" ,.;:()[]\"“”")
    if len(t) < 3 or any(ch.isdigit() for ch in t) or t.isupper() or t in NOT_PEOPLE:
        return None
    if not t[0].isupper():
        return None
    # real names have no ordinary lowercase words, apart from particles like "le" in John le Carré
    if any(w.islower() and w not in NAME_PARTICLES for w in t.split()):
        return None
    return PERSON_NAMES.get(t, t)


def _is_country(text, country_patterns):
    return any(p.fullmatch(text) for p in country_patterns)


# ── Podcast descriptions: adverts and production credits are not about the episode ──────────
# Everything from these points on is left out
END_OF_DESCRIPTION = re.compile(
    r"-{5,}|_{5,}|\*{5,}"
    r"|Learn more about your ad choices|Hosted on Acast|Become a supporter of this podcast"
    r"|(?:Video Editor|Social Producer|Assistant Producer|Series Producer|Senior Producer|Exec(?:utive)? Producer"
    r"|Head of History|Producers?)\s*:|Produced by\s")
SEGMENT = re.compile(r"(?<=[.!?])\s+|\n+")
REPEATED = 4        # a sentence found in this many episodes is boilerplate


def clean_podcast_abstracts(abstracts):
    """Cut adverts and credits, then drop sentences that many episodes share."""
    cut = []
    for text in abstracts:
        end = END_OF_DESCRIPTION.search(text)
        cut.append([x.strip() for x in SEGMENT.split(text[:end.start()] if end else text) if x.strip()])
    seen = Counter(x for parts in cut for x in set(parts) if len(x) > 25)
    return [" ".join(x for x in parts if seen[x] < REPEATED) for parts in cut]


def extract_mentions(df, nlp=None, progress=None):
    """df: the items (needs 'Zotero link', 'Title', 'Abstract', 'FirstName2').
    nlp: a loaded spaCy model (for people and places); None skips them.
    Returns a table: Item, Type (Country/Agency/Person/Place), Name, ISO3."""
    df = df.drop_duplicates(subset="Zotero link").reset_index(drop=True)
    items = df["Zotero link"].astype(str).str.rstrip("/").str.split("/").str[-1]
    titles = df["Title"].fillna("").astype(str)
    abstracts = df["Abstract"].fillna("").astype(str)
    if "Publication type" in df:
        podcasts = df["Publication type"] == "Podcast"
        abstracts.loc[podcasts] = clean_podcast_abstracts(abstracts[podcasts])
    texts = (titles + ". " + abstracts).str.strip()
    rows = []

    # Countries (titles, as on the map)
    country_patterns = {c.alpha_3: _country_pattern(c.alpha_3, c) for c in pycountry.countries}
    country_patterns = {k: v for k, v in country_patterns.items() if v is not None}
    from country_mentions import DISPLAY
    display = {c.alpha_3: DISPLAY.get(c.alpha_3, getattr(c, "common_name", None) or c.name) for c in pycountry.countries}
    for item, title in zip(items, titles):
        for code, p in country_patterns.items():
            if p.search(title):
                rows.append((item, "Country", display[code], code))

    # Agencies (titles and abstracts)
    agency_patterns = _agency_patterns()
    for name, p in agency_patterns.items():
        hits = texts.str.contains(p)
        rows.extend((item, "Agency", name, "") for item in items[hits])

    if nlp is not None:
        own_authors = [set(n.strip() for n in str(a).split(",") if n.strip()) for a in df["FirstName2"]]
        found_people, found_places = [], []
        disable = [p for p in ("parser", "lemmatizer", "tagger", "attribute_ruler") if p in nlp.pipe_names]
        for i, doc in enumerate(nlp.pipe(texts.tolist(), batch_size=64, disable=disable)):
            people, places = set(), set()
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    name = _clean_person(ent.text)
                    if name and name not in own_authors[i]:
                        people.add(name)
                elif ent.label_ in ("GPE", "LOC"):
                    raw = re.sub(r"[’']s?$", "", ent.text.strip()).strip(" ,.;:/-–()[]\"“”")   # possessives, stray punctuation
                    place = PLACE_NAMES.get(raw, re.sub(r"^the\s+", "", raw))
                    place = PLACE_NAMES.get(place, re.sub(r"^The\s+", "", place))
                    if (len(place) > 2 and place[0].isupper() and place not in NOT_PLACES
                            and place.replace(".", "") not in {"US", "USA", "UK", "USSR"} and place != "Korea"
                            and not any(p.search(place) for p in country_patterns.values())   # countries, or names built on one
                            and not any(p.fullmatch(place) for p in agency_patterns.values())):
                        places.add(place)
            found_people.append(people)
            found_places.append(places)
            if progress and i % 1000 == 0:
                progress(i, len(texts))

        # Merge surnames with the full name they belong to ("Stalin" -> "Joseph Stalin"), when one
        # full name clearly dominates; drop lone first names ("Andrew") that are never a surname.
        counts = Counter(n for s in found_people for n in s)
        full = [n for n in counts if " " in n]
        by_surname, by_first = {}, Counter()
        for n in full:
            parts = n.split()
            by_surname.setdefault(parts[-1], []).append(n)
            by_first[parts[0]] += counts[n]
        merge = {}
        for n in counts:
            if " " in n or n in SHARED_SURNAMES:
                continue
            options = by_surname.get(n, [])
            if options:
                best = max(options, key=lambda x: counts[x])
                if counts[best] >= 0.8 * sum(counts[o] for o in options):
                    merge[n] = best
            elif by_first.get(n):
                merge[n] = None                                    # a first name on its own
        for item, people in zip(items, found_people):
            cleaned = {merge.get(n, n) for n in people} - {None}
            rows.extend((item, "Person", n, "") for n in cleaned)
        for item, places in zip(items, found_places):
            rows.extend((item, "Place", p, "") for p in places)

    return pd.DataFrame(rows, columns=["Item", "Type", "Name", "ISO3"]).drop_duplicates()
