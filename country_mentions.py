"""Count how many titles mention each country, for the home page map (countries.csv).

Used by all_items.ipynb. A title counts once per country if it mentions the country by name
or by its adjective ("Turkey", "Türkiye" or "Turkish"), matching whole words only, so
"Oman" no longer matches inside "Ottoman" or "woman".

- Names match in any capitalisation; adjectives only when capitalised, so "polish" (the verb)
  doesn't count for Poland.
- Adjectives shared by two countries are left out ("Congolese", "Dominican"), as is
  "Georgian", which in this library usually means the Georgian era.
- The adjective list comes from the countryinfo package, with a few gaps filled by hand.
  Edit ADJECTIVES below to add or change one.
"""
import re

import pandas as pd
import pycountry

# Names shown on the map, where pycountry's name isn't the everyday one
DISPLAY = {
    "GBR": "UK", "USA": "United States", "RUS": "Russia", "IRN": "Iran", "SYR": "Syria",
    "KOR": "South Korea", "PRK": "North Korea", "VNM": "Vietnam", "VEN": "Venezuela",
    "BOL": "Bolivia", "TZA": "Tanzania", "MDA": "Moldova", "LAO": "Laos", "TWN": "Taiwan",
    "PSE": "Palestine", "CZE": "Czech Republic", "TUR": "Turkey", "COD": "Democratic Republic of the Congo",
    "COG": "Republic of the Congo", "BRN": "Brunei", "FSM": "Micronesia", "VAT": "Vatican",
    "MKD": "North Macedonia", "CIV": "Ivory Coast", "CPV": "Cape Verde", "SWZ": "Eswatini",
}

# Other names titles use for a country (whole words, any capitalisation)
OTHER_NAMES = {
    "GBR": ["united kingdom", "great britain", "britain", "uk", "northern ireland"],
    "USA": ["united states", "united states of america", "usa",
            "(?<!latin )(?<!south )(?<!north )(?<!central )america"],   # not Latin/South America
    "RUS": ["russia", "soviet union", "ussr"],
    "KOR": ["south korea"], "PRK": ["north korea"], "CZE": ["czech republic", "czechia"],
    "TUR": ["turkey", "türkiye", "turkiye"], "MKD": ["north macedonia", "macedonia"],
    "CIV": ["ivory coast", "côte d'ivoire"], "VAT": ["vatican", "holy see"], "PSE": ["palestine"],
}

# A name or adjective inside a longer place name doesn't count for this country
NOT_AFTER = {   # words just before the match
    "IRL": ["Northern ", "northern "],          # Northern Ireland / Northern Irish -> UK
    "SDN": ["South ", "south "], "GIN": ["New ", "Equatorial ", "Papua New "], "JEY": ["New "],
}
NOT_BEFORE = {"GIN": ["-Bissau", " Bissau"]}   # text just after the match

# Countries whose name is also an ordinary word: the name only counts when capitalised
CAPITALISED_NAMES = {"TUR", "TCD", "JEY", "GUY", "POL"}

# Adjectives (matched only when capitalised; plural "s" allowed, e.g. "Israelis")
ADJECTIVES = {
    "ABW": ["Aruban"],
    "AFG": ["Afghan"],
    "AGO": ["Angolan"],
    "AIA": ["Anguillian"],
    "ALB": ["Albanian"],
    "AND": ["Andorran"],
    "ARE": ["Emirati"],
    "ARG": ["Argentinean"],
    "ARM": ["Armenian"],
    "ASM": ["American Samoan"],
    "ATG": ["Antiguan", "Barbudan"],
    "AUS": ["Australian"],
    "AUT": ["Austrian"],
    "AZE": ["Azerbaijani"],
    "BDI": ["Burundian"],
    "BEL": ["Belgian"],
    "BEN": ["Beninese"],
    "BFA": ["Burkinabe"],
    "BGD": ["Bangladeshi"],
    "BGR": ["Bulgarian"],
    "BHR": ["Bahraini"],
    "BHS": ["Bahamian"],
    "BIH": ["Bosnian", "Herzegovinian"],
    "BLR": ["Belarusian"],
    "BLZ": ["Belizean"],
    "BMU": ["Bermudian"],
    "BOL": ["Bolivian"],
    "BRA": ["Brazilian"],
    "BRB": ["Barbadian"],
    "BRN": ["Bruneian"],
    "BTN": ["Bhutanese"],
    "BWA": ["Motswana"],
    "CAF": ["Central African"],
    "CAN": ["Canadian"],
    "CCK": ["Cocos Islander"],
    "CHE": ["Swiss"],
    "CHL": ["Chilean"],
    "CHN": ["Chinese"],
    "CIV": ["Ivorian"],
    "CMR": ["Cameroonian"],
    "COK": ["Cook Islander"],
    "COL": ["Colombian"],
    "COM": ["Comoran"],
    "CPV": ["Cape Verdian"],
    "CRI": ["Costa Rican"],
    "CUB": ["Cuban"],
    "CXR": ["Christmas Island"],
    "CYM": ["Caymanian"],
    "CYP": ["Cypriot"],
    "CZE": ["Czech"],
    "DEU": ["German"],
    "DJI": ["Djibouti"],
    "DNK": ["Danish"],
    "DZA": ["Algerian"],
    "ECU": ["Ecuadorean"],
    "EGY": ["Egyptian"],
    "ERI": ["Eritrean"],
    "ESH": ["Sahrawi"],
    "ESP": ["Spanish"],
    "EST": ["Estonian"],
    "ETH": ["Ethiopian"],
    "FIN": ["Finnish"],
    "FJI": ["Fijian"],
    "FLK": ["Falkland Islander"],
    "FRA": ["French"],
    "FRO": ["Faroese"],
    "FSM": ["Micronesian"],
    "GAB": ["Gabonese"],
    "GBR": ["British", "Northern Irish"],
    "GHA": ["Ghanaian"],
    "GIB": ["Gibraltar"],
    "GIN": ["Guinean"],
    "GLP": ["Guadeloupian"],
    "GMB": ["Gambian"],
    "GNB": ["Guinea-Bissauan"],
    "GNQ": ["Equatorial Guinean"],
    "GRC": ["Greek"],
    "GRD": ["Grenadian"],
    "GRL": ["Greenlandic"],
    "GTM": ["Guatemalan"],
    "GUM": ["Guamanian"],
    "GUY": ["Guyanese"],
    "HMD": ["Heard and McDonald Islander"],
    "HND": ["Honduran"],
    "HRV": ["Croatian"],
    "HTI": ["Haitian"],
    "HUN": ["Hungarian"],
    "IDN": ["Indonesian"],
    "IMN": ["Manx"],
    "IND": ["Indian"],
    "IRL": ["Irish"],
    "IRN": ["Iranian"],
    "IRQ": ["Iraqi"],
    "ISL": ["Icelander"],
    "ISR": ["Israeli"],
    "ITA": ["Italian"],
    "JAM": ["Jamaican"],
    "JOR": ["Jordanian"],
    "JPN": ["Japanese"],
    "KAZ": ["Kazakhstani"],
    "KEN": ["Kenyan"],
    "KGZ": ["Kirghiz"],
    "KHM": ["Cambodian"],
    "KIR": ["I-Kiribati"],
    "KNA": ["Kittian and Nevisian"],
    "KOR": ["South Korean"],
    "KWT": ["Kuwaiti"],
    "LAO": ["Laotian"],
    "LBN": ["Lebanese"],
    "LBR": ["Liberian"],
    "LBY": ["Libyan"],
    "LCA": ["Saint Lucian"],
    "LIE": ["Liechtensteiner"],
    "LKA": ["Sri Lankan"],
    "LSO": ["Mosotho"],
    "LTU": ["Lithuanian"],
    "LUX": ["Luxembourger"],
    "LVA": ["Latvian"],
    "MAR": ["Moroccan"],
    "MCO": ["Monegasque"],
    "MDA": ["Moldovan"],
    "MDG": ["Malagasy"],
    "MDV": ["Maldivan"],
    "MEX": ["Mexican"],
    "MHL": ["Marshallese"],
    "MKD": ["Macedonian"],
    "MLI": ["Malian"],
    "MLT": ["Maltese"],
    "MMR": ["Burmese"],
    "MNE": ["Montenegrin"],
    "MNG": ["Mongolian"],
    "MOZ": ["Mozambican"],
    "MRT": ["Mauritanian"],
    "MSR": ["Montserratian"],
    "MUS": ["Mauritian"],
    "MWI": ["Malawian"],
    "MYS": ["Malaysian"],
    "NAM": ["Namibian"],
    "NCL": ["New Caledonian"],
    "NER": ["Nigerien"],
    "NFK": ["Norfolk Islander"],
    "NGA": ["Nigerian"],
    "NIC": ["Nicaraguan"],
    "NIU": ["Niuean"],
    "NLD": ["Dutch"],
    "NOR": ["Norwegian"],
    "NPL": ["Nepalese"],
    "NRU": ["Nauruan"],
    "NZL": ["New Zealander"],
    "OMN": ["Omani"],
    "PAK": ["Pakistani"],
    "PAN": ["Panamanian"],
    "PCN": ["Pitcairn Islander"],
    "PER": ["Peruvian"],
    "PHL": ["Filipino"],
    "PLW": ["Palauan"],
    "PNG": ["Papua New Guinean"],
    "POL": ["Polish"],
    "PRI": ["Puerto Rican"],
    "PRK": ["North Korean"],
    "PRT": ["Portuguese"],
    "PRY": ["Paraguayan"],
    "PSE": ["Palestinian"],
    "PYF": ["French Polynesian"],
    "QAT": ["Qatari"],
    "ROU": ["Romanian"],
    "RUS": ["Russian", "Soviet"],
    "RWA": ["Rwandan"],
    "SAU": ["Saudi Arabian", "Saudi"],
    "SDN": ["Sudanese"],
    "SEN": ["Senegalese"],
    "SGP": ["Singaporean"],
    "SGS": ["South Georgia and the South Sandwich Islander"],
    "SHN": ["Saint Helenian"],
    "SLB": ["Solomon Islander"],
    "SLE": ["Sierra Leonean"],
    "SLV": ["Salvadoran"],
    "SMR": ["Sammarinese"],
    "SOM": ["Somali"],
    "SRB": ["Serbian"],
    "SSD": ["South Sudanese"],
    "STP": ["Sao Tomean"],
    "SUR": ["Surinamer"],
    "SVK": ["Slovak"],
    "SVN": ["Slovene"],
    "SWE": ["Swedish"],
    "SWZ": ["Swazi"],
    "SYC": ["Seychellois"],
    "SYR": ["Syrian"],
    "TCD": ["Chadian"],
    "TGO": ["Togolese"],
    "THA": ["Thai"],
    "TJK": ["Tadzhik"],
    "TKL": ["Tokelauan"],
    "TKM": ["Turkmen"],
    "TLS": ["East Timorese"],
    "TON": ["Tongan"],
    "TTO": ["Trinidadian"],
    "TUN": ["Tunisian"],
    "TUR": ["Turkish"],
    "TUV": ["Tuvaluan"],
    "TWN": ["Taiwanese"],
    "TZA": ["Tanzanian"],
    "UGA": ["Ugandan"],
    "UKR": ["Ukrainian"],
    "URY": ["Uruguayan"],
    "USA": ["American"],
    "UZB": ["Uzbekistani"],
    "VAT": ["Vatican"],
    "VCT": ["Saint Vincentian"],
    "VEN": ["Venezuelan"],
    "VNM": ["Vietnamese"],
    "VUT": ["Ni-Vanuatu"],
    "WLF": ["Wallis and Futuna Islander"],
    "WSM": ["Samoan"],
    "YEM": ["Yemeni"],
    "ZAF": ["South African"],
    "ZMB": ["Zambian"],
    "ZWE": ["Zimbabwean"]
}


def _pattern(code, country):
    names = {country.name} | ({country.common_name} if getattr(country, "common_name", None) else set())
    names = {n for n in names if "," not in n}                 # skip "Korea, Republic of" style names
    name_terms = [re.escape(n.lower()) for n in names] + OTHER_NAMES.get(code, [])
    if code in DISPLAY:
        name_terms.append(re.escape(DISPLAY[code].lower()))
    name_terms = sorted(set(name_terms), key=len, reverse=True)
    if not name_terms and not ADJECTIVES.get(code):
        return None                                         # nothing safe to match for this country
    if not name_terms:
        name_part = None
    elif code in CAPITALISED_NAMES:
        name_part = "|".join(t[:1].upper() + t[1:] if t[:1].isalpha() else t for t in name_terms)
    else:
        name_part = "(?i:" + "|".join(name_terms) + ")"
    adjectives = sorted((re.escape(a) for a in ADJECTIVES.get(code, [])), key=len, reverse=True)
    if code == "USA":    # "American" but not "Latin/South/North/Central American"
        adjectives = ["(?<!Latin )(?<!South )(?<!North )(?<!Central )" + a for a in adjectives]
    parts = ([name_part] if name_part else []) + (["|".join(adjectives)] if adjectives else [])
    before = "".join(f"(?<!{re.escape(w)})" for w in NOT_AFTER.get(code, []))
    after = "".join(f"(?!{re.escape(w)})" for w in NOT_BEFORE.get(code, []))
    return re.compile(r"(?<!\w)" + before + "(?:" + "|".join(parts) + r")s?(?!\w)" + after)


def count_country_mentions(titles):
    """titles: an iterable of title strings. Returns a table of Country and Count
    (the number of titles mentioning each country), most mentioned first."""
    patterns = {c.alpha_3: _pattern(c.alpha_3, c) for c in pycountry.countries}
    patterns = {code: p for code, p in patterns.items() if p is not None}
    counts = {}
    for title in titles:
        if not isinstance(title, str):
            continue
        for code, pattern in patterns.items():
            if pattern.search(title):
                counts[code] = counts.get(code, 0) + 1
    rows = []
    for code, n in counts.items():
        country = pycountry.countries.get(alpha_3=code)
        rows.append({"Country": DISPLAY.get(code, getattr(country, "common_name", None) or country.name),
                     "ISO3": code, "Count": n})
    out = pd.DataFrame(rows, columns=["Country", "ISO3", "Count"])
    return out.sort_values("Count", ascending=False).reset_index(drop=True)
