"""
Travel Destination & Budget Recommender
Based on: Stravl_Travel_Preference_Data.csv (80k+ user form responses + swipe history)
          destination_ids.txt (index -> "City, Country")
Outputs exactly:
    destination   = "City, Country"
    travel_dates  = "Month DD-DD, YYYY"
    budget        = <int USD>
"""

import ast
import random
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── PATHS ──────────────────────────────────────────────────────
DATA_DIR  = ""   # change if running locally
PREFS_CSV = f"{DATA_DIR}Stravl_Travel_Preference_Data.csv"
DEST_FILE = f"{DATA_DIR}destination_ids.txt"

RANDOM_STATE    = 42
MAX_TRAIN_PAIRS = 200_000   # cap exploded (user, destination) training rows for speed

# ── SEASON → MONTH RANGES ──────────────────────────────────────
SEASON_MONTHS = {
    "Winter": (12, 2),
    "Spring": (3,  5),
    "Summer": (6,  8),
    "Fall":   (9,  11),
}

DIVIDER  = "═" * 56
THIN_DIV = "─" * 56

# ── FORM OPTIONS (mirrors Stravl dataset's README form definitions) ─
AGE_OPTIONS         = ["0-19", "20-39", "40-59", "60+"]
BUDGET_OPTIONS       = ["$0-$49 / night", "$50-$99 / night", "$100-$249 / night", "$300+ / night"]
BUDGET_MIDPOINT_USD  = {0: 25, 1: 75, 2: 175, 3: 400}   # representative per-person, per-night $
SEASON_OPTIONS       = ["Winter", "Spring", "Summer", "Fall"]
EXPERIENCE_OPTIONS   = ["Beach", "Adventure", "Nature", "Culture", "Nightlife", "History", "Shopping", "Cuisine"]
SCENERY_OPTIONS      = ["Urban", "Rural", "Sea", "Mountain", "Lake", "Desert", "Plains", "Jungle"]
ACTIVITY_OPTIONS     = ["Chill & Relaxed", "Balanced", "Active"]
SAFETY_OPTIONS       = ["Very Safety Conscious", "Balanced", "Ready for Anything"]
POPULARITY_OPTIONS   = ["Off the Beaten Path", "Classic Spot", "Mainstream & Trendy"]
REGION_CODES         = ["e", "n", "c", "a", "s", "m", "f", "o"]
REGION_LABELS = {
    "e": "Europe", "n": "N. America", "c": "Caribbean", "a": "Asia",
    "s": "S. America", "m": "Mid. East", "f": "Africa", "o": "Oceania",
}

# Country -> region code, covering every country present in destination_ids.txt.
# Used to hard-filter recommendations to the region(s) a user actually picked
# (the model alone only treats region as a soft learned signal, which let
# off-region destinations slip into results).
COUNTRY_TO_REGION = {
    # Europe
    "Albania": "e", "Andorra": "e", "Austria": "e", "Belarus": "e", "Belgium": "e",
    "Bosnia and Herzegovina": "e", "Bulgaria": "e", "Croatia": "e", "Cyprus": "e",
    "Czech Republic": "e", "Denmark": "e", "Estonia": "e", "Finland": "e", "France": "e",
    "Germany": "e", "Greece": "e", "Hungary": "e", "Iceland": "e", "Ireland": "e",
    "Italy": "e", "Latvia": "e", "Liechtenstein": "e", "Lithuania": "e", "Luxembourg": "e",
    "Malta": "e", "Moldova": "e", "Monaco": "e", "Montenegro": "e", "Netherlands": "e",
    "Norway": "e", "Poland": "e", "Portugal": "e", "Romania": "e", "Russia": "e",
    "San Marino": "e", "Serbia": "e", "Slovakia": "e", "Slovenia": "e", "Spain": "e",
    "Sweden": "e", "Switzerland": "e", "Ukraine": "e", "United Kingdom": "e",

    # North America (incl. Central America and Greenland)
    "Belize": "n", "Canada": "n", "Costa Rica": "n", "El Salvador": "n",
    "Greenland (Denmark)": "n", "Guatemala": "n", "Honduras": "n", "Mexico": "n",
    "Nicaragua": "n", "Panama": "n", "United States": "n",

    # Caribbean
    "Antigua and Barbuda": "c", "Bahamas": "c", "Barbados": "c", "Cuba": "c",
    "Dominica": "c", "Dominican Republic": "c", "Grenada": "c", "Jamaica": "c",
    "St. Kitts and Nevis": "c", "St. Lucia": "c", "St. Vincent and the Grenadines": "c",
    "Trinidad and Tobago": "c",

    # Asia (incl. Caucasus)
    "Armenia": "a", "Azerbaijan": "a", "Brunei": "a", "China": "a", "Georgia": "a",
    "India": "a", "Indonesia": "a", "Japan": "a", "Kazakhstan": "a", "Kyrgyzstan": "a",
    "Laos": "a", "Malaysia": "a", "Maldives": "a", "Myanmar": "a", "Nepal": "a",
    "Philippines": "a", "Singapore": "a", "South Korea": "a", "Sri Lanka": "a",
    "Taiwan": "a", "Tajikistan": "a", "Thailand": "a", "Uzbekistan": "a", "Vietnam": "a",

    # Middle East
    "Bahrain": "m", "Egypt": "m", "Israel": "m", "Jordan": "m", "Kuwait": "m",
    "Lebanon": "m", "Oman": "m", "Palestine": "m", "Qatar": "m", "Saudi Arabia": "m",
    "Turkey": "m", "United Arab Emirates": "m",

    # South America
    "Argentina": "s", "Bolivia": "s", "Brazil": "s", "Chile": "s", "Colombia": "s",
    "Ecuador": "s", "Guyana": "s", "Paraguay": "s", "Peru": "s", "Suriname": "s",
    "Uruguay": "s",

    # Africa
    "Algeria": "f", "Botswana": "f", "Cape Verde": "f", "Ethiopia": "f", "Kenya": "f",
    "Madagascar": "f", "Mauritius": "f", "Morocco": "f", "Mozambique": "f",
    "Namibia": "f", "Sao Tome and Principe": "f", "Senegal": "f", "Seychelles": "f",
    "South Africa": "f", "Tanzania": "f", "Tunisia": "f", "Uganda": "f", "Zambia": "f",
    "Zimbabwe": "f",

    # Oceania
    "Australia": "o", "Fiji": "o", "Marshall Islands": "o", "Micronesia": "o",
    "Nauru": "o", "New Zealand": "o", "Palau": "o", "Papua New Guinea": "o",
    "Samoa": "o", "Solomon Islands": "o", "Vanuatu": "o",
}

USER_FEATURE_COLS = (
    [f"age_{i}" for i in range(4)]
    + ["n_travelers_est", "budget_bucket", "season"]
    + [f"exp_{i}" for i in range(8)]
    + [f"scenery_{i}" for i in range(8)]
    + ["activity_level", "safety_level", "popularity_pref", "form_k", "region_mode"]
    + [f"region_{c}" for c in REGION_CODES]
)
DEST_FEATURE_COLS = ["country_enc", "yes_rate", "popularity_norm", "dest_idx"]


# ══════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════
def load_destinations():
    with open(DEST_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_data():
    df = pd.read_csv(PREFS_CSV)
    return df


def _parse_list(cell):
    if pd.isna(cell):
        return []
    try:
        val = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return []
    return val if isinstance(val, list) else [val]


def _parse_int_list(cell):
    out = []
    for x in _parse_list(cell):
        try:
            out.append(int(x))
        except (ValueError, TypeError):
            continue
    return out


def _parse_single(cell, default=0):
    vals = _parse_int_list(cell)
    return vals[0] if vals else default


# ══════════════════════════════════════════════════════════════
# 2. DESTINATION FEATURES (derived from swipe history)
# ══════════════════════════════════════════════════════════════
def build_destination_features(df, destinations):
    n_dest = len(destinations)
    yes_counts   = np.zeros(n_dest, dtype=np.int64)
    no_counts    = np.zeros(n_dest, dtype=np.int64)
    maybe_counts = np.zeros(n_dest, dtype=np.int64)

    for lst in df["_yes"]:
        for idx in lst:
            if 0 <= idx < n_dest:
                yes_counts[idx] += 1
    for lst in df["_no"]:
        for idx in lst:
            if 0 <= idx < n_dest:
                no_counts[idx] += 1
    for lst in df["_maybe"]:
        for idx in lst:
            if 0 <= idx < n_dest:
                maybe_counts[idx] += 1

    decided  = yes_counts + no_counts
    yes_rate = np.where(decided > 0, yes_counts / np.maximum(decided, 1), 0.5)

    popularity = yes_counts + no_counts + maybe_counts
    max_pop    = popularity.max() if popularity.max() > 0 else 1
    popularity_norm = np.log1p(popularity) / np.log1p(max_pop)

    countries = [
        d.rsplit(",", 1)[-1].strip() if "," in d else "Unknown"
        for d in destinations
    ]
    le_country   = LabelEncoder().fit(countries)
    country_enc  = le_country.transform(countries)
    regions      = [COUNTRY_TO_REGION.get(c, "") for c in countries]

    dest_feats = pd.DataFrame({
        "dest_idx":         np.arange(n_dest),
        "city_country":     destinations,
        "country":          countries,
        "country_enc":      country_enc,
        "region":           regions,
        "yes_count":        yes_counts,
        "no_count":         no_counts,
        "maybe_count":      maybe_counts,
        "yes_rate":         yes_rate,
        "popularity_norm":  popularity_norm,
    })
    return dest_feats


# ══════════════════════════════════════════════════════════════
# 3. USER FEATURES (from form responses)
# ══════════════════════════════════════════════════════════════
def encode_user_row(row):
    feat = {}
    ages = set(_parse_int_list(row["form_a"]))
    for i in range(4):
        feat[f"age_{i}"] = 1 if i in ages else 0
    feat["n_travelers_est"] = max(1, len(ages))

    feat["budget_bucket"] = _parse_single(row["form_b"], default=1)
    feat["season"]        = _parse_single(row["form_c"], default=2)

    exp = set(_parse_int_list(row["form_f"]))
    for i in range(8):
        feat[f"exp_{i}"] = 1 if i in exp else 0

    scenery = set(_parse_int_list(row["form_g"]))
    for i in range(8):
        feat[f"scenery_{i}"] = 1 if i in scenery else 0

    feat["activity_level"]  = _parse_single(row["form_h"], default=1)
    feat["safety_level"]    = _parse_single(row["form_i"], default=1)
    feat["popularity_pref"] = _parse_single(row["form_j"], default=1)
    feat["form_k"]          = _parse_single(row["form_k"], default=1)   # undocumented field in dataset README
    feat["region_mode"]     = _parse_single(row["form_r"], default=0)

    regions = set(_parse_list(row["form_rr"]))
    for code in REGION_CODES:
        feat[f"region_{code}"] = 1 if code in regions else 0

    return feat


def build_user_features(df):
    records = df.apply(encode_user_row, axis=1)
    feat_df = pd.DataFrame(list(records))
    return feat_df[USER_FEATURE_COLS]


# ══════════════════════════════════════════════════════════════
# 4. BUILD TRAINING PAIRS & TRAIN MODEL
# ══════════════════════════════════════════════════════════════
def build_training_pairs(df, user_feats, dest_feats, max_pairs=MAX_TRAIN_PAIRS):
    pairs = []  # (user_row_idx, dest_idx, label, weight)
    n_dest = len(dest_feats)

    for i, (yes, no, maybe) in enumerate(zip(df["_yes"], df["_no"], df["_maybe"])):
        for d in yes:
            if 0 <= d < n_dest:
                pairs.append((i, d, 1, 1.0))
        for d in no:
            if 0 <= d < n_dest:
                pairs.append((i, d, 0, 1.0))
        for d in maybe:
            if 0 <= d < n_dest:
                pairs.append((i, d, 1, 0.3))   # "maybe" = weak positive

    rng = random.Random(RANDOM_STATE)
    if len(pairs) > max_pairs:
        pairs = rng.sample(pairs, max_pairs)

    user_idx = np.array([p[0] for p in pairs])
    dest_idx = np.array([p[1] for p in pairs])
    y        = np.array([p[2] for p in pairs])
    w        = np.array([p[3] for p in pairs])

    X_user = user_feats.values[user_idx]
    X_dest = dest_feats[DEST_FEATURE_COLS].values[dest_idx]
    X      = np.hstack([X_user, X_dest])
    return X, y, w


def train_model(X, y, w):
    X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(
        X, y, w, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=150, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    return clf


# ══════════════════════════════════════════════════════════════
# 5. RECOMMEND TOP-N DESTINATIONS FOR A USER
# ══════════════════════════════════════════════════════════════
def recommend(clf, user_feat_row, dest_feats, top_n=5, region_codes=None):
    """Ranks destinations for a user. If region_codes is a non-empty set/list of
    REGION_CODES, results are hard-filtered to those regions first — the model's
    region_* features are only a soft learned signal and don't reliably keep
    predictions inside the region the user actually asked for.
    """
    candidates = dest_feats
    if region_codes:
        filtered = dest_feats[dest_feats["region"].isin(region_codes)]
        if len(filtered) > 0:
            candidates = filtered

    n_cand    = len(candidates)
    X_user    = np.tile(user_feat_row, (n_cand, 1))
    X_dest    = candidates[DEST_FEATURE_COLS].values
    X         = np.hstack([X_user, X_dest])
    probs     = clf.predict_proba(X)[:, 1]

    combined = (
        0.70 * probs
        + 0.20 * candidates["yes_rate"].values
        + 0.10 * candidates["popularity_norm"].values
    )
    order = np.argsort(-combined)[:top_n]

    results = []
    for pos in order:
        row = candidates.iloc[pos]
        results.append({
            "dest_idx":          int(row["dest_idx"]),
            "city_country":      row["city_country"],
            "country":           row["country"],
            "model_confidence":  float(probs[pos]),
            "yes_rate":          float(row["yes_rate"]),
            "popularity_norm":   float(row["popularity_norm"]),
        })
    return results


# ══════════════════════════════════════════════════════════════
# 6. DATE GENERATOR (from chosen season)
# ══════════════════════════════════════════════════════════════
def make_travel_dates(season, trip_days):
    m_start, m_end = SEASON_MONTHS.get(season, (1, 12))
    year = datetime.today().year

    if m_start <= m_end:
        month = random.randint(m_start, m_end)
    else:                          # Winter wraps Dec-Feb
        month = random.choice(list(range(m_start, 13)) + list(range(1, m_end + 1)))

    if month < datetime.today().month:
        year += 1

    max_day = 28 - trip_days if trip_days <= 20 else 1
    max_day = max(max_day, 1)
    start_day = random.randint(1, max_day)
    end_day   = start_day + trip_days - 1

    month_name = datetime(year, month, 1).strftime("%B")

    if end_day <= 28:
        return f"{month_name} {start_day}-{end_day}, {year}"
    else:
        end_date  = datetime(year, month, start_day) + timedelta(days=trip_days - 1)
        end_month = end_date.strftime("%B")
        return f"{month_name} {start_day} - {end_month} {end_date.day}, {year}"


# ══════════════════════════════════════════════════════════════
# 7. DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════
def pick_numbered(label, options):
    print(f"\n  {label}")
    print(f"  {THIN_DIV[:42]}")
    for i, opt in enumerate(options, 1):
        print(f"    [{i}]  {opt}")
    valid = [str(i) for i in range(1, len(options) + 1)]
    while True:
        raw = input(f"  → Enter number (1-{len(options)}): ").strip()
        if raw in valid:
            return options[int(raw) - 1]
        print(f"  ❌  Please enter a number between 1 and {len(options)}")


def pick_multi(label, options):
    print(f"\n  {label}")
    print(f"  {THIN_DIV[:42]}")
    for i, opt in enumerate(options, 1):
        print(f"    [{i}]  {opt}")
    valid = {str(i) for i in range(1, len(options) + 1)}
    while True:
        raw = input(f"  → Enter number(s), comma-separated (e.g. 1,3): ").strip()
        picks = [p.strip() for p in raw.split(",") if p.strip()]
        if picks and all(p in valid for p in picks):
            return sorted({int(p) - 1 for p in picks})
        print(f"  ❌  Enter one or more numbers between 1 and {len(options)}, separated by commas")


def ask_number(label, min_val=1, max_val=999999):
    while True:
        raw = input(f"  → {label}: ").strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  ❌  Must be between {min_val} and {max_val}")
        except ValueError:
            print("  ❌  Please enter a whole number")


def print_header():
    print(f"\n{DIVIDER}")
    print("    ✈️   TRAVEL DESTINATION RECOMMENDER")
    print(f"{DIVIDER}")
    print("    Powered by the Stravl travel preference dataset + ML\n")


def print_suggestions(ranked):
    print(f"\n  {THIN_DIV}")
    print("    🌍  TOP DESTINATIONS FOR YOU")
    print(f"  {THIN_DIV}")
    for i, info in enumerate(ranked, 1):
        approval = info["yes_rate"] * 100
        conf     = info["model_confidence"] * 100
        print(f"    [{i}]  📍 {info['city_country']}")
        print(f"         👍 {approval:.0f}% traveler approval  |  Match confidence: {conf:.0f}%")
        print()


def print_result(destination, travel_dates, budget):
    print(f"\n  {DIVIDER}")
    print("    🎉  YOUR TRIP PLAN")
    print(f"  {DIVIDER}\n")
    print(f'    destination  = "{destination}"')
    print(f'    travel_dates = "{travel_dates}"')
    print(f'    budget       = {budget}')
    print(f"\n  {DIVIDER}\n")


# ══════════════════════════════════════════════════════════════
# 8. TRAIN (shared by the interactive CLI and get_trip_plan)
# ══════════════════════════════════════════════════════════════
def train():
    """Loads the Stravl dataset and trains the recommender model once.

    Returns (clf, dest_feats) for use with recommend()/_run_one_round().
    """
    print("\n  🔄  Loading Stravl travel preference dataset ...")
    df = load_data()
    destinations = load_destinations()

    print("  🔄  Parsing swipe history ...")
    df["_yes"]   = df["yes_swipes"].apply(_parse_int_list)
    df["_no"]    = df["no_swipes"].apply(_parse_int_list)
    df["_maybe"] = df["maybe_swipes"].apply(_parse_int_list)

    print("  🔄  Building destination features from swipe history ...")
    dest_feats = build_destination_features(df, destinations)

    print("  🔄  Building user features from form responses ...")
    user_feats = build_user_features(df)

    print("  🔄  Building training pairs & training model (may take a minute) ...")
    X, y, w = build_training_pairs(df, user_feats, dest_feats)
    clf = train_model(X, y, w)
    print("  ✅  Ready!\n")

    return clf, dest_feats


def get_trip_plan():
    """Runs one interactive Q&A round and returns (destination, travel_dates, budget).

    Used to feed the itinerary agent graph in main.py.
    """
    clf, dest_feats = train()
    print_header()
    return _run_one_round(clf, dest_feats)


def build_user_row(
    age_idxs, budget_idx, season_idx, exp_idxs, scenery_idxs,
    activity_idx, safety_idx, popularity_idx, region_mode_idx, region_codes_selected,
):
    """Builds the numeric feature row (matching USER_FEATURE_COLS) from raw selections.

    Shared by the interactive CLI (_run_one_round) and the web API (server.py).
    """
    feat = {}
    for i in range(4):
        feat[f"age_{i}"] = 1 if i in age_idxs else 0
    feat["n_travelers_est"] = max(1, len(age_idxs))
    feat["budget_bucket"]   = budget_idx
    feat["season"]          = season_idx
    for i in range(8):
        feat[f"exp_{i}"] = 1 if i in exp_idxs else 0
    for i in range(8):
        feat[f"scenery_{i}"] = 1 if i in scenery_idxs else 0
    feat["activity_level"]  = activity_idx
    feat["safety_level"]    = safety_idx
    feat["popularity_pref"] = popularity_idx
    feat["form_k"]          = 1   # undocumented dataset field, default to its most common value
    feat["region_mode"]     = region_mode_idx
    for code in REGION_CODES:
        feat[f"region_{code}"] = 1 if code in region_codes_selected else 0

    return np.array([feat[c] for c in USER_FEATURE_COLS], dtype=float)


def compute_trip_outputs(chosen_city_country, season_idx, budget_idx, duration, n_travelers):
    """Given a chosen destination + form answers, computes (destination, travel_dates, budget)."""
    destination  = chosen_city_country
    travel_dates = make_travel_dates(SEASON_OPTIONS[season_idx], duration)
    per_night    = BUDGET_MIDPOINT_USD[budget_idx]
    final_budget = int(round(per_night * duration * max(1, n_travelers), -1))  # nearest 10
    return destination, travel_dates, final_budget


def _run_one_round(clf, dest_feats):
        # ── User inputs (mirrors the dataset's form_a .. form_rr) ──
        age_idxs = pick_multi("WHAT AGE RANGES ARE IN YOUR TRAVEL GROUP?", AGE_OPTIONS)

        budget_choice = pick_numbered("TRIP BUDGET (per person, per night)", BUDGET_OPTIONS)
        budget_idx    = BUDGET_OPTIONS.index(budget_choice)

        season_choice = pick_numbered("WHAT SEASON ARE YOU PLANNING TO TRAVEL?", SEASON_OPTIONS)
        season_idx    = SEASON_OPTIONS.index(season_choice)

        exp_idxs     = pick_multi("WHAT ARE YOU LOOKING TO EXPERIENCE?", EXPERIENCE_OPTIONS)
        scenery_idxs = pick_multi("WHAT SCENERY ARE YOU SEEKING?", SCENERY_OPTIONS)

        activity_choice = pick_numbered("ACTIVITY LEVEL", ACTIVITY_OPTIONS)
        activity_idx    = ACTIVITY_OPTIONS.index(activity_choice)

        safety_choice = pick_numbered("SAFETY CONSCIOUSNESS", SAFETY_OPTIONS)
        safety_idx    = SAFETY_OPTIONS.index(safety_choice)

        popularity_choice = pick_numbered("DESTINATION POPULARITY PREFERENCE", POPULARITY_OPTIONS)
        popularity_idx    = POPULARITY_OPTIONS.index(popularity_choice)

        region_choice = pick_numbered("WHERE DO YOU WANT TO GO?", ["Anywhere", "Specific Region(s)"])
        if region_choice == "Specific Region(s)":
            region_mode_idx = 1
            region_label_idxs = pick_multi("WHICH REGIONS?", [REGION_LABELS[c] for c in REGION_CODES])
            region_codes_selected = {REGION_CODES[i] for i in region_label_idxs}
        else:
            region_mode_idx = 0
            region_codes_selected = set()

        print(f"\n  TRIP DURATION  (nights)")
        print(f"  {THIN_DIV[:42]}")
        duration = ask_number("Enter number of nights e.g. 7", min_val=1, max_val=365)

        user_row = build_user_row(
            age_idxs, budget_idx, season_idx, exp_idxs, scenery_idxs,
            activity_idx, safety_idx, popularity_idx, region_mode_idx, region_codes_selected,
        )

        # ── Recommend ──
        print(f"\n  🔍  Finding best destinations from swipe history", end="", flush=True)
        ranked = recommend(clf, user_row, dest_feats, top_n=5, region_codes=region_codes_selected)
        print("  ✓")

        print_suggestions(ranked)

        # ── Pick one ──
        valid = [str(i) for i in range(1, len(ranked) + 1)]
        while True:
            raw = input(f"  Select a destination [1-{len(ranked)}]: ").strip()
            if raw in valid:
                chosen = ranked[int(raw) - 1]
                break
            print(f"  ❌  Enter a number between 1 and {len(ranked)}")

        # ── Build 3 outputs ──
        destination, travel_dates, final_budget = compute_trip_outputs(
            chosen["city_country"], season_idx, budget_idx, duration, len(age_idxs)
        )

        # ── Print ──
        print_result(destination, travel_dates, final_budget)

        return destination, travel_dates, final_budget


def main():
    """Standalone CLI: repeatedly plan trips (recommender only, no itinerary)."""
    clf, dest_feats = train()
    print_header()
    while True:
        _run_one_round(clf, dest_feats)
        again = input("  🔁  Plan another trip? (yes / no): ").strip().lower()
        if again not in ("yes", "y"):
            print("\n  🌟  Happy travels! Goodbye.\n")
            break
        print(f"\n  {THIN_DIV}\n")


if __name__ == "__main__":
    main()
