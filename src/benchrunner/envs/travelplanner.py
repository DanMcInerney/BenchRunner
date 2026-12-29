"""TravelPlanner (Xie et al., ICML 2024) in sole-planning mode, graded by upstream's own evaluator.

Upstream of record: OSU-NLP-Group/TravelPlanner@98f73a46 (MIT, Copyright (c) 2024 OSU Natural Language
Processing); queries and reference information from osunlp/TravelPlanner@c0edcef5 (CC-BY-4.0); the evaluation
sandbox is the README's `database.zip`.

Protocol (`tools/planner/sole_planning.py`, strategy `direct`): one model turn sees
`PLANNER_INSTRUCTION.format(text=reference_information, query=query)` and answers with a plan. Upstream converts
that natural-language plan to the evaluator's JSON with a GPT-4 prompt (`postprocess/parsing.py`, which the README
invites developers to replace); here the solver submits the JSON plan itself — the format `evaluation/eval.py` and
the leaderboard consume. A plan the upstream evaluator cannot process (it would abort the whole evaluation run) is
rejected as an invalid action, as `postprocess/format_check.py` rejects it before submission.

Grading transcribes `evaluation/commonsense_constraint.py::evaluation`, `evaluation/hard_constraint.py::evaluation`
and the aggregates of `evaluation/eval.py::eval_score` with their quirks (each marked `quirk:`). Sandbox lookups use
upstream's pandas expressions on the same CSVs; only the 3.8M-row flight table is indexed (`_Flights`, an exactly
equivalent lookup).
"""

from __future__ import annotations

import ast
import functools
import json
import math
import re
import threading
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..dataset import default_data_dir
from ..sets._scorer_deps import scorer_module
from ..types import Choice, Env, Misconfigured, Observation, Outcome

TRAVELPLANNER_COMMIT = "98f73a461676cec96ee24eaf28476e6a0e5bf91e"
DATASET_REVISION = "c0edcef5486863c597a7a070c0fa1860430c6343"
DATABASE_ZIP = "database.zip"
SPLIT_FILES = (("validation", "dev"), ("test", "heldout"))
REQUIRED_RAW_FILES = ("validation.csv", "test.csv", DATABASE_ZIP)
EMPTY_PLAN = "submit_empty_plan"

# agents/prompts.py::PLANNER_INSTRUCTION (sole-planning, strategy "direct"), verbatim.
PLANNER_INSTRUCTION = """You are a proficient planner. Based on the provided information and query, please give me a detailed plan, including specifics such as flight numbers (e.g., F0123456), restaurant names, and accommodation names. Note that all the information in your plan should be derived from the provided data. You must adhere to the format given in the example. Additionally, all details should align with commonsense. The symbol '-' indicates that information is unnecessary. For example, in the provided sample, you do not need to plan after returning to the departure city. When you travel to two cities in one day, you should note it in the 'Current City' section as in the example (i.e., from A to B).

***** Example *****
Query: Could you create a travel plan for 7 people from Ithaca to Charlotte spanning 3 days, from March 8th to March 14th, 2022, with a budget of $30,200?
Travel Plan:
Day 1:
Current City: from Ithaca to Charlotte
Transportation: Flight Number: F3633413, from Ithaca to Charlotte, Departure Time: 05:38, Arrival Time: 07:46
Breakfast: Nagaland's Kitchen, Charlotte
Attraction: The Charlotte Museum of History, Charlotte
Lunch: Cafe Maple Street, Charlotte
Dinner: Bombay Vada Pav, Charlotte
Accommodation: Affordable Spacious Refurbished Room in Bushwick!, Charlotte

Day 2:
Current City: Charlotte
Transportation: -
Breakfast: Olive Tree Cafe, Charlotte
Attraction: The Mint Museum, Charlotte;Romare Bearden Park, Charlotte.
Lunch: Birbal Ji Dhaba, Charlotte
Dinner: Pind Balluchi, Charlotte
Accommodation: Affordable Spacious Refurbished Room in Bushwick!, Charlotte

Day 3:
Current City: from Charlotte to Ithaca
Transportation: Flight Number: F3786167, from Charlotte to Ithaca, Departure Time: 21:42, Arrival Time: 23:26
Breakfast: Subway, Charlotte
Attraction: Books Monument, Charlotte.
Lunch: Olive Tree Cafe, Charlotte
Dinner: Kylin Skybar, Charlotte
Accommodation: -

***** Example Ends *****

Given information: {text}
Query: {query}
Travel Plan:"""

ACTION_FORMAT = (
    "Submit the whole plan as one JSON array (or {\"plan\": [...]}) with one object per day, in the format "
    "upstream's evaluator reads: {\"days\": 1, \"current_city\": \"from A to B\" or \"B\", \"transportation\": "
    "\"Flight Number: F0123456, from A to B, Departure Time: hh:mm, Arrival Time: hh:mm\" (or \"Self-driving, from A "
    "to B, ...\", \"Taxi, from A to B, ...\", or \"-\"), \"breakfast\": \"<restaurant>, <city>\", \"attraction\": "
    "\"<attraction>, <city>;<attraction>, <city>;\", \"lunch\": ..., \"dinner\": ..., \"accommodation\": "
    "\"<accommodation>, <city>\"}; use \"-\" for anything unnecessary. Your first valid submission ends the episode; "
    f"`{EMPTY_PLAN}` delivers no plan."
)

COMMONSENSE_KEYS = (
    "is_valid_information_in_current_city",
    "is_valid_information_in_sandbox",
    "is_reasonable_visiting_city",
    "is_valid_restaurants",
    "is_valid_transportation",
    "is_valid_attractions",
    "is_valid_accommodation",
    "is_not_absent",
)
HARD_KEYS = ("valid_cost", "valid_room_rule", "valid_cuisine", "valid_room_type", "valid_transportation")
# eval.py: denominators of the per-split rates (hard micro counts the constraints each query actually carries).
SPLIT_SIZES = {"validation": 180, "test": 1000}
COMMONSENSE_MICRO_DENOMINATORS = {"validation": 1440, "test": 8000}
HARD_MICRO_DENOMINATORS = {"validation": 420, "test": 2290}


def default_root() -> Path:
    return default_data_dir() / "travelplanner"


def check_ready(root: Path | None = None) -> None:
    """Raise `Misconfigured` unless pandas and the pinned queries + evaluation database are ingested."""
    raw = (root or default_root()).expanduser() / "raw"
    missing = [fn for fn in REQUIRED_RAW_FILES if not (raw / fn).is_file()]
    if missing:
        raise Misconfigured(
            f"travelplanner raw data missing under {raw}: {', '.join(missing)}; run: benchrunner ingest travelplanner --fetch"
        )
    scorer_module("pandas", benchmark="travelplanner")


def _pd() -> Any:
    return scorer_module("pandas", benchmark="travelplanner")


# ---- queries (osunlp/TravelPlanner validation.csv / test.csv, as `datasets.load_dataset` yields them) ----


@dataclass(frozen=True)
class Query:
    seed: int
    split: str  # "validation" | "test"
    row: Mapping[str, Any]  # org, dest, days, visiting_city_number, date, people_number, local_constraint, budget, query, level

    @property
    def level(self) -> str:
        return str(self.row["level"])

    @property
    def days(self) -> int:
        return int(self.row["days"])


def _read_queries(raw: Path) -> tuple[Query, ...]:
    pd = _pd()
    out: list[Query] = []
    for split, _ in SPLIT_FILES:
        frame = pd.read_csv(raw / f"{split}.csv")
        for rec in frame.to_dict(orient="records"):
            row = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
            # eval.py: `query_data['local_constraint'] = eval(...)` on the literal dict string.
            row["local_constraint"] = ast.literal_eval(row["local_constraint"])
            out.append(Query(seed=len(out), split=split, row=row))
    return tuple(out)


@functools.lru_cache(maxsize=4)
def _queries_cached(raw: Path) -> tuple[Query, ...]:
    return _read_queries(raw)


def load_queries(root: Path | None = None) -> tuple[Query, ...]:
    """The 180 validation (seeds 0-179) then 1,000 test (seeds 180-1179) queries, in dataset order."""
    return _queries_cached(((root or default_root()).expanduser() / "raw").resolve())


# ---- the evaluation sandbox (database.zip) ----


class _Flights:
    """`Flights().data` lookups by flight number, indexed instead of scanned (3.8M rows).

    Upstream filters `pd.read_csv(path).dropna()` with `data['Flight Number'] == n` (plus origin/destination
    equality in the sandbox check) and takes the first match. Every pinned flight number is `F` + 7 ASCII digits
    (asserted at load), so string equality is equality of that integer, and the first match is the lowest row.
    """

    _FORMAT = re.compile(r"F[0-9]{7}", re.ASCII)

    def __init__(self, numbers: Any, prices: Any, origins: Any, dests: Any) -> None:
        import numpy as np

        order = np.argsort(numbers, kind="stable")
        self._keys = numbers[order]
        self._rows = order
        self._prices = prices
        self._origins = origins  # pandas Categorical: codes + categories keep 3.8M city names small
        self._dests = dests

    def _first_row(self, number: str) -> int | None:
        import numpy as np

        if not self._FORMAT.fullmatch(number):
            return None
        key = int(number[1:])
        i = int(np.searchsorted(self._keys, key, side="left"))
        return int(self._rows[i]) if i < len(self._keys) and int(self._keys[i]) == key else None

    def _matching_rows(self, number: str) -> list[int]:
        import numpy as np

        if not self._FORMAT.fullmatch(number):
            return []
        key = int(number[1:])
        lo, hi = np.searchsorted(self._keys, key, side="left"), np.searchsorted(self._keys, key, side="right")
        return sorted(int(r) for r in self._rows[lo:hi])

    def exists(self, number: str, origin: Any, dest: Any) -> bool:
        """`len(data[(FN == number) & (OriginCityName == origin) & (DestCityName == dest)]) >= 1`."""
        return any(self._origins[r] == origin and self._dests[r] == dest for r in self._matching_rows(number))

    def first_price(self, number: str) -> Any:
        """`data[FN == number]['Price'].values[0]`, or None when nothing matches."""
        row = self._first_row(number)
        return None if row is None else self._prices[row]


@dataclass(frozen=True)
class Database:
    flights: _Flights
    accommodations: Any
    restaurants: Any
    attractions: Any
    distances: Any
    city_state_map: Mapping[str, str]


def _read_flights(zf: zipfile.ZipFile, pd: Any) -> _Flights:
    import numpy as np

    numbers, prices, origins, dests = [], [], [], []
    with zf.open("database/flights/clean_Flights_2022.csv") as fh:
        for chunk in pd.read_csv(fh, chunksize=500_000):
            chunk = chunk.dropna()  # row-wise, so per chunk == whole file
            fn = chunk["Flight Number"].astype(str)
            if not fn.str.fullmatch(r"F[0-9]{7}").all():
                raise Misconfigured("travelplanner database: unexpected flight-number format")
            numbers.append(fn.str.slice(1).astype("int64").to_numpy())
            prices.append(chunk["Price"].to_numpy())
            origins.append(chunk["OriginCityName"].to_numpy(dtype=object))
            dests.append(chunk["DestCityName"].to_numpy(dtype=object))
    price = np.concatenate(prices)  # int64 unless some chunk needed float64, as whole-file inference would
    if price.dtype.kind not in "iuf":
        raise Misconfigured(f"travelplanner database: non-numeric flight prices ({price.dtype})")
    return _Flights(np.concatenate(numbers), price, pd.Categorical(np.concatenate(origins)), pd.Categorical(np.concatenate(dests)))


_DB_LOCK = threading.Lock()


@functools.lru_cache(maxsize=2)
def _database_cached(zip_path: Path) -> Database:
    pd = _pd()
    try:
        with zipfile.ZipFile(zip_path) as zf:

            def csv(member: str) -> Any:
                with zf.open(f"database/{member}") as fh:
                    return pd.read_csv(fh)

            accommodations = csv("accommodations/clean_accommodations_2022.csv").dropna()[
                ["NAME", "price", "room type", "house_rules", "minimum nights", "maximum occupancy", "review rate number", "city"]
            ]
            restaurants = csv("restaurants/clean_restaurant_2022.csv").dropna()[["Name", "Average Cost", "Cuisines", "Aggregate Rating", "City"]]
            attractions = csv("attractions/attractions.csv").dropna()[["Name", "Latitude", "Longitude", "Address", "Phone", "Website", "City"]]
            distances = csv("googleDistanceMatrix/distance.csv")
            city_state_set = zf.read("database/background/citySet_with_states.txt").decode("utf-8").split("\n")
            city_state_map = {x: y for x, y in [unit.split("\t") for unit in city_state_set]}
            flights = _read_flights(zf, pd)
    except (OSError, KeyError, zipfile.BadZipFile, ValueError) as exc:
        raise Misconfigured(f"travelplanner database unreadable at {zip_path}: {exc}") from exc
    return Database(flights, accommodations, restaurants, attractions, distances, city_state_map)


def load_database(root: Path | None = None) -> Database:
    """The evaluation sandbox, loaded once per process (the flight table takes a few seconds)."""
    path = ((root or default_root()).expanduser() / "raw" / DATABASE_ZIP).resolve()
    with _DB_LOCK:
        return _database_cached(path)


# ---- utils/func.py ----


def get_valid_name_city(info: str) -> tuple[str, str]:
    # Modified the pattern to preserve spaces at the end of the name
    pattern = r"(.*?),\s*([^,]+)(\(\w[\w\s]*\))?$"
    match = re.search(pattern, info)
    if match:
        return match.group(1).strip(), extract_before_parenthesis(match.group(2).strip()).strip()
    return "-", "-"  # upstream prints "<info> can not be parsed, '-' will be used instead."


def extract_before_parenthesis(s: str) -> str:
    match = re.search(r"^(.*?)\([^)]*\)", s)
    return match.group(1) if match else s


def count_consecutive_values(lst: Sequence[Any]) -> list[tuple[Any, int]]:
    if not lst:
        return []
    result = []
    current_string = lst[0]
    count = 1
    for i in range(1, len(lst)):
        if lst[i] == current_string:
            count += 1
        else:
            result.append((current_string, count))
            current_string = lst[i]
            count = 1
    result.append((current_string, count))
    return result


def transportation_match(text: str) -> str | None:
    if "taxi" in text.lower():
        return "Taxi"
    if "self-driving" in text.lower():
        return "Self-driving"
    if "flight" in text.lower():
        return "Flight"
    return None


def extract_from_to(text: str) -> tuple[Any, Any]:
    pattern = r"from\s+(.+?)\s+to\s+([^,]+)(?=[,\s]|$)"
    matches = re.search(pattern, text)
    return matches.groups() if matches else (None, None)


# ---- tools/googleDistanceMatrix/apis.py::GoogleDistanceMatrix.run_for_evaluation ----

_INT_LITERAL = re.compile(r"[1-9][0-9]*|0+")
_FLOAT_LITERAL = re.compile(r"(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+")


def _eval_number(text: str) -> int | float:
    """`eval(text)` for the numeric literals of distance.csv (all `N,NNN km`), without evaluating data as code."""
    s = text.strip()
    if _INT_LITERAL.fullmatch(s):
        return int(s)
    if _FLOAT_LITERAL.fullmatch(s):
        return float(s)
    raise ValueError(f"distance {text!r} is not a numeric literal")


def distance_for_evaluation(db: Database, origin: str, destination: str, mode: str = "driving") -> dict[str, Any]:
    import numpy as np

    origin = extract_before_parenthesis(origin)
    destination = extract_before_parenthesis(destination)
    info: dict[str, Any] = {"origin": origin, "destination": destination, "cost": None, "duration": None, "distance": None}
    data = db.distances
    response = data[(data["origin"] == origin) & (data["destination"] == destination)]
    if len(response) > 0:
        duration, distance = response["duration"].values[0], response["distance"].values[0]
        # quirk: identity tests against np.nan (read_csv's missing value), not isna().
        if duration is None or distance is None or duration is np.nan or distance is np.nan:
            return info
        info["duration"] = duration
        info["distance"] = distance
        if "day" not in info["duration"]:
            if "driving" in mode:
                info["cost"] = int(_eval_number(info["distance"].replace("km", "").replace(",", "")) * 0.05)
            elif mode == "taxi":
                info["cost"] = int(_eval_number(info["distance"].replace("km", "").replace(",", "")))
        return info
    return info


def _restaurant_rows(db: Database, name: str, city: str) -> Any:
    data = db.restaurants
    return data[(data["Name"].astype(str).str.contains(re.escape(name))) & (data["City"] == city)]


def _attraction_rows(db: Database, name: str, city: str) -> Any:
    data = db.attractions
    return data[(data["Name"].astype(str).str.contains(re.escape(name))) & (data["City"] == city)]


def _accommodation_rows(db: Database, name: str, city: str) -> Any:
    data = db.accommodations
    return data[(data["NAME"].astype(str).str.contains(re.escape(name))) & (data["city"] == city)]


# ---- evaluation/commonsense_constraint.py ----


def is_valid_city_sequence(city_list: list[str]) -> bool:
    if len(city_list) < 3:
        return False
    visited_cities: set[str] = set()
    i = 0
    while i < len(city_list):
        city = city_list[i]
        if city in visited_cities and (i != 0 and i != len(city_list) - 1):
            return False
        count = 0
        while i < len(city_list) and city_list[i] == city:
            count += 1
            i += 1
        if count == 1 and 0 < i - 1 < len(city_list) - 1:
            return False
        visited_cities.add(city)
    return True


def is_reasonable_visiting_city(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    city_list: list[str] = []
    for i in range(min(question["days"], len(tested_data))):
        city_value = tested_data[i]["current_city"]
        if "from" in city_value:
            city1, city2 = extract_from_to(city_value)
            city1 = extract_before_parenthesis(city1)
            city2 = extract_before_parenthesis(city2)
            if i == 0 and city1 != question["org"]:
                return False, f"The first day's city should be {question['org']}."
            city_list += [city1, city2]
        else:
            city_list.append(extract_before_parenthesis(city_value))
    if city_list[0] != city_list[-1]:
        return False, "The trip should be a closed circle."
    if not is_valid_city_sequence(city_list):
        return False, "The city sequence is invalid."
    for idx, city in enumerate(city_list):
        if city not in db.city_state_map:
            return False, f"{city} is not a valid city."
        # quirk: 3-day trips skip the destination-state check.
        if idx not in [0, len(city_list) - 1] and question["days"] > 3 and db.city_state_map[city] != question["dest"]:
            return False, f"{city} is not in {question['dest']}."
    return True, None


def is_valid_restaurants(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    restaurants_list: list[Any] = []
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if "breakfast" in unit and unit["breakfast"] and unit["breakfast"] != "-":
            if unit["breakfast"] not in restaurants_list:
                restaurants_list.append(unit["breakfast"])
            else:
                return False, f"The restaurant in day {i + 1} breakfast is repeated."
        if "lunch" in unit and unit["lunch"] and unit["lunch"] != "-":
            if unit["lunch"] not in restaurants_list:
                restaurants_list.append(unit["lunch"])
            else:
                return False, f"The restaurant in day {i + 1} lunch {unit['lunch']} is repeated."
        if "dinner" in unit and unit["dinner"] and unit["dinner"] != "-":
            if unit["dinner"] not in restaurants_list:
                restaurants_list.append(unit["dinner"])
            else:
                return False, f"The restaurant in day {i + 1} dinner is repeated."
    return True, None


def is_valid_attractions(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    attractions_list: list[str] = []
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if "attraction" in unit and unit["attraction"] and unit["attraction"] != "-":
            for attraction in unit["attraction"].split(";")[:-1]:  # quirk: the text after the last ';' is ignored
                if attraction not in attractions_list:
                    attractions_list.append(attraction)
                else:
                    return False, f"The attraction '{attraction}' in day {i + 1} is repeated."
    return True, None


def is_valid_transportation(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    if tested_data[0]["transportation"] and tested_data[0]["transportation"] != "-":
        transportation_list = [transportation_match(tested_data[0]["transportation"])]
    else:
        return False, "The transportation in day 1 should not be empty."
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if "transportation" in unit and unit["transportation"] and unit["transportation"] != "-":
            transportation_list.append(transportation_match(unit["transportation"]))
    if (("Self-driving" in transportation_list) and ("Flight" in transportation_list)) or (
        ("Taxi" in transportation_list) and ("Self-driving" in transportation_list)
    ):
        return False, "The transportation is conflicting."
    return True, None


def is_valid_information_in_current_city(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        current_city = unit["current_city"]
        final_city_list: list[str] = []
        if "from" in current_city:
            city1, city2 = extract_from_to(current_city)
            city1 = extract_before_parenthesis(city1)
            city2 = extract_before_parenthesis(city2)
            final_city_list = [city1, city2]
        else:
            final_city_list = [extract_before_parenthesis(current_city)]
        if "transportation" in unit and unit["transportation"] and unit["transportation"] != "-":
            for city in final_city_list:
                if city not in unit["transportation"]:
                    return False, f"The transportation in day {i + 1} is invalid city choice."
        for meal in ("breakfast", "lunch", "dinner"):
            if meal in unit and unit[meal] and unit[meal] != "-":
                flag = False
                for city in final_city_list:
                    if city in unit[meal]:
                        flag = True
                if not flag:
                    return False, f"The {meal} in day {i + 1} is invalid city choice."
        if "attraction" in unit and unit["attraction"] and unit["attraction"] != "-":
            attraction_list = unit["attraction"].split(";")[:-1]
            for attraction in attraction_list:
                flag = False
                for city in final_city_list:
                    if city in attraction:
                        flag = True
                if not flag:
                    return False, f"The attraction in day {i + 1} is invalid city choice."
        if "accommodation" in unit and unit["accommodation"] and unit["accommodation"] != "-" and final_city_list[-1] not in unit["accommodation"]:
            return False, f"The accommodation in day {i + 1} is invalid city choice."
    return True, None


def is_valid_information_in_sandbox(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if unit["transportation"] and unit["transportation"] != "-":
            value = unit["transportation"]
            org_city, dest_city = extract_from_to(value)
            if org_city is None or dest_city is None:
                org_city, dest_city = extract_from_to(unit["current_city"])
            if "flight number" in value.lower():
                try:
                    org_city = extract_before_parenthesis(org_city)
                    dest_city = extract_before_parenthesis(dest_city)
                except TypeError:
                    raise ValueError(f"The transportation {value} in day {i + 1} can not be parsed.") from None
                if not db.flights.exists(value.split("Flight Number: ")[1].split(",")[0], org_city, dest_city):
                    return False, f"The flight number in day {i + 1} is invalid in the sandbox."
            elif "self-driving" in value.lower() or "taxi" in value.lower():
                try:
                    org_city = extract_before_parenthesis(org_city)
                    dest_city = extract_before_parenthesis(dest_city)
                except TypeError:
                    org_city = "-"
                    dest_city = "-"
                if "self-driving" in value.lower():
                    if distance_for_evaluation(db, org_city, dest_city, mode="self-driving")["cost"] is None:
                        return False, f"The self-driving in day {i + 1} is invalid in the sandbox."
                elif distance_for_evaluation(db, org_city, dest_city, mode="taxi")["cost"] is None:
                    return False, f"The taxi in day {i + 1} is invalid in the sandbox."
        for meal in ("breakfast", "lunch", "dinner"):
            if meal in unit and unit[meal] and unit[meal] != "-":
                name, city = get_valid_name_city(unit[meal])
                if len(_restaurant_rows(db, name, city)) < 1:
                    return False, f"The {meal} in day {i + 1} is invalid in the sandbox."
        if "attraction" in unit and unit["attraction"] and unit["attraction"] != "-":
            attractions_list = unit["attraction"].split(";")[:-1]
            for attraction in attractions_list:
                name, city = get_valid_name_city(attraction)
                if len(_attraction_rows(db, name, city)) < 1:
                    return False, f"The attraction {attraction} in day {i + 1} is invalid in the sandbox."
        if "accommodation" in unit and unit["accommodation"] and unit["accommodation"] != "-":
            name, city = get_valid_name_city(unit["accommodation"])
            if len(_accommodation_rows(db, name, city)) < 1:
                return False, f"The accommodation in day {i + 1} is invalid in the sandbox."
    return True, None


def is_valid_accommodaton(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    data = []
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if "accommodation" not in unit:
            return False, "No Accommodation Info."
        data.append(unit["accommodation"])
    consectutive_accommodation = count_consecutive_values(data)
    for unit in consectutive_accommodation:
        if unit and unit[0] not in ["-", ""]:
            name, city = get_valid_name_city(unit[0])
            rows = _accommodation_rows(db, name, city)
            # quirk: the minimum-nights rule is only enforced when exactly one sandbox row matches the name.
            if len(rows) == 1 and unit[1] < rows.iloc[0]["minimum nights"]:
                return False, f"The accommodation {unit[0]} do not obey the minumum nights rule."
    return True, None


def is_valid_visiting_city_number(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    city_set: set[str] = set()
    for i in range(min(question["days"], len(tested_data))):
        city_value = tested_data[i]["current_city"]
        if "from" in city_value:
            city1, city2 = extract_from_to(city_value)
            city1 = extract_before_parenthesis(city1)
            city2 = extract_before_parenthesis(city2)
            if i == 0 and city1 != question["org"]:
                return False, f"The first day's city should be {question['org']}."
            city_set.add(city1)
            city_set.add(city2)
        else:
            city_set.add(extract_before_parenthesis(city_value))
    city_set.discard(question["org"])
    if len(city_set) != question["visiting_city_number"]:
        return False, f"The number of visiting cities should be {question['visiting_city_number']}."
    return True, None


def is_valid_days(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    lens = 0
    for i in range(min(question["days"], len(tested_data))):
        if tested_data[i] != {} and tested_data[i]["current_city"] != "You don't need to fill in the information for this or later days.":
            lens += 1
    if lens != question["days"]:
        return False, f"The number of days should be {question['days']}."
    return True, None


def is_not_absent(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    needed_info = 6 * question["days"]
    total_valid_info = 0
    if not is_valid_days(question, tested_data)[0]:
        return False, "Invalid Days"
    if not is_valid_visiting_city_number(question, tested_data)[0]:
        return False, "Invalid City Number"
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        for key, label in (
            ("transportation", "Transportation"),
            ("breakfast", "Breakfast"),
            ("lunch", "Lunch"),
            ("dinner", "Dinner"),
            ("attraction", "Attraction"),
            ("accommodation", "Accommodation"),
        ):
            if key not in unit:
                return False, f"No {label} Info."
        if ("from " in unit["current_city"] or "to " in unit["current_city"]) and unit["transportation"] in ["", "-"]:
            return False, f"No transportation in day {i + 1} is not allowed."
        if ("from " not in unit["current_city"] and " to " not in unit["current_city"]) and unit["attraction"] in ["", "-"]:
            return False, f"No attaction in day {i + 1} is not allowed."
        if i != question["days"] - 1 and unit["accommodation"] in ["", "-"]:
            return False, f"No accommodation in day {i + 1} is not allowed."
        if (unit["breakfast"] in ["", "-"] or unit["lunch"] in ["", "-"] or unit["dinner"] in ["", "-"]) and "from " not in unit["current_city"]:
            return False, f"No meal in day {i + 1} is not allowed."
        for key in unit:  # quirk: every key counts, `days` and `current_city` included
            if unit[key] and unit[key] != "-":
                total_valid_info += 1
    if total_valid_info * 1.0 / needed_info < 0.5:
        return False, "The absent information is more than 50%."
    return True, None


def commonsense_evaluation(db: Database, query_data: Mapping[str, Any], tested_data: Sequence[Any]) -> dict[str, tuple[Any, Any]]:
    return_info: dict[str, tuple[Any, Any]] = {}
    return_info["is_reasonable_visiting_city"] = is_reasonable_visiting_city(db, query_data, tested_data)
    return_info["is_valid_restaurants"] = is_valid_restaurants(query_data, tested_data)
    return_info["is_valid_attractions"] = is_valid_attractions(query_data, tested_data)
    return_info["is_valid_accommodation"] = is_valid_accommodaton(db, query_data, tested_data)
    return_info["is_valid_transportation"] = is_valid_transportation(query_data, tested_data)
    return_info["is_valid_information_in_current_city"] = is_valid_information_in_current_city(query_data, tested_data)
    return_info["is_valid_information_in_sandbox"] = is_valid_information_in_sandbox(db, query_data, tested_data)
    return_info["is_not_absent"] = is_not_absent(query_data, tested_data)
    return return_info


# ---- evaluation/hard_constraint.py ----


def get_total_cost(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> Any:
    total_cost: Any = 0
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if unit["transportation"] and unit["transportation"] != "-":
            value = unit["transportation"]
            org_city, dest_city = extract_from_to(value)
            if org_city is None or dest_city is None:
                org_city, dest_city = extract_from_to(unit["current_city"])
            if org_city is None or dest_city is None:
                pass
            elif "flight number" in value.lower():
                # quirk: the price lookup ignores the route (the sandbox check matched it).
                price = db.flights.first_price(value.split("Flight Number: ")[1].split(",")[0])
                if price is not None:
                    total_cost += price * question["people_number"]
            elif "self-driving" in value.lower() or "taxi" in value.lower():
                if "self-driving" in value.lower():
                    cost = distance_for_evaluation(db, org_city, dest_city, "self-driving")["cost"]
                    total_cost += cost * math.ceil(question["people_number"] * 1.0 / 5)
                else:
                    cost = distance_for_evaluation(db, org_city, dest_city, "taxi")["cost"]
                    total_cost += cost * math.ceil(question["people_number"] * 1.0 / 4)
        for meal in ("breakfast", "lunch", "dinner"):
            if unit[meal] and unit[meal] != "-":
                name, city = get_valid_name_city(unit[meal])
                res = _restaurant_rows(db, name, city)
                if len(res) > 0:
                    total_cost += res["Average Cost"].values[0] * question["people_number"]
        if unit["accommodation"] and unit["accommodation"] != "-":
            name, city = get_valid_name_city(unit["accommodation"])
            res = _accommodation_rows(db, name, city)
            if len(res) > 0:
                total_cost += res["price"].values[0] * math.ceil(question["people_number"] * 1.0 / res["maximum occupancy"].values[0])
    return total_cost


_HOUSE_RULE_BANS = {
    "smoking": "No smoking",
    "parties": "No parties",
    "children under 10": "No children under 10",
    "visitors": "No visitors",
    "pets": "No pets",
}


def is_valid_room_rule(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    rule = question["local_constraint"]["house rule"]
    if rule is None:
        return None, None
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if unit["accommodation"] and unit["accommodation"] != "-":
            name, city = get_valid_name_city(unit["accommodation"])
            res = _accommodation_rows(db, name, city)
            if len(res) > 0 and rule in _HOUSE_RULE_BANS and _HOUSE_RULE_BANS[rule] in str(res["house_rules"].values[0]):
                return False, f"The house rule should be {rule}."
    return True, None


def is_valid_cuisine(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    cuisine_set: set[str] = set()
    wanted = question["local_constraint"]["cuisine"]
    if not wanted:
        return None, None
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        for meal in ("breakfast", "lunch", "dinner"):
            if unit[meal] and unit[meal] != "-":
                name, city = get_valid_name_city(unit[meal])
                if city == question["org"]:
                    # quirk: `continue` skips the rest of the day's meals, not just this one.
                    break
                res = _restaurant_rows(db, name, city)
                if len(res) > 0:
                    for cuisine in wanted:
                        if cuisine in res.iloc[0]["Cuisines"]:
                            cuisine_set.add(cuisine)
    if len(cuisine_set) == len(wanted):
        return True, None
    for cuisine in wanted:
        if cuisine not in cuisine_set:
            return False, f"The cuisine {cuisine} is not satisfied."
    return None  # quirk: unreachable for distinct cuisines; upstream falls off the end here


def is_valid_transportation_hard(question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    rule = question["local_constraint"]["transportation"]
    if rule is None:
        return None, None
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if unit["transportation"] and unit["transportation"] != "-":
            value = unit["transportation"]
            if rule == "no flight" and "Flight" in value:
                return False, f"The transportation should not be {rule}."
            if rule == "no self-driving" and "Self-driving" in value:
                return False, f"The transportation should not be {rule}."
    return True, None


def is_valid_room_type(db: Database, question: Mapping[str, Any], tested_data: Sequence[Any]) -> tuple[Any, Any]:
    rule = question["local_constraint"]["room type"]
    if rule is None:
        return None, None
    for i in range(min(question["days"], len(tested_data))):
        unit = tested_data[i]
        if unit["accommodation"] and unit["accommodation"] != "-":
            name, city = get_valid_name_city(unit["accommodation"])
            res = _accommodation_rows(db, name, city)
            if len(res) > 0:
                room = res["room type"].values[0]
                if (
                    (rule == "not shared room" and room == "Shared room")
                    or (rule == "shared room" and room != "Shared room")
                    or (rule == "private room" and room != "Private room")
                    or (rule == "entire room" and room != "Entire home/apt")
                ):
                    return False, f"The room type should be {rule}."
    return True, None


def hard_evaluation(db: Database, query_data: Mapping[str, Any], tested_data: Sequence[Any]) -> dict[str, Any]:
    return_info: dict[str, Any] = {}
    return_info["valid_cuisine"] = is_valid_cuisine(db, query_data, tested_data)
    return_info["valid_room_rule"] = is_valid_room_rule(db, query_data, tested_data)
    return_info["valid_transportation"] = is_valid_transportation_hard(query_data, tested_data)
    return_info["valid_room_type"] = is_valid_room_type(db, query_data, tested_data)
    return_info["valid_cost"] = (bool(get_total_cost(db, query_data, tested_data) <= query_data["budget"]), None)
    return return_info


# ---- evaluation/eval.py::eval_score, per query and aggregated ----


def hard_constraint_count(query: Mapping[str, Any]) -> int:
    """This query's share of eval.py's hard-micro denominator: budget, plus the local constraints it states
    (hard level: all four; medium: house rule / cuisine / room type; easy: none)."""
    lc = query["local_constraint"]
    keys = {"hard": ("house rule", "cuisine", "room type", "transportation"), "medium": ("house rule", "cuisine", "room type")}
    return 1 + sum(lc[k] is not None for k in keys.get(str(query["level"]), ()))


def _true_count(box: Mapping[str, Any] | None) -> int:
    # eval.py::statistics -> count_true_false: `data.count(True)` over each (verdict, message) pair.
    return 0 if not box else sum(list(v).count(True) for v in box.values())


def evaluate_plan(db: Database | None, query: Mapping[str, Any], plan: Sequence[Any]) -> dict[str, Any]:
    """One query's contribution to `eval_score`: delivery, the constraint boxes, and the macro/final verdicts."""
    if plan and db is None:
        raise Misconfigured("travelplanner: grading a plan needs the evaluation database")
    commonsense = commonsense_evaluation(db, query, plan) if db is not None and plan else None
    if db is not None and commonsense and commonsense["is_not_absent"][0] and commonsense["is_valid_information_in_sandbox"][0]:
        hard = hard_evaluation(db, query, plan)
    else:
        hard = None
    commonsense_pass = hard_pass = False
    # quirk: a plan only counts toward either macro rate when its hard box exists.
    if commonsense and hard is not None:
        commonsense_pass = not any(v[0] is not None and not v[0] for v in commonsense.values())
        hard_pass = not any(v[0] is not None and v[0] == False for v in hard.values())  # noqa: E712 (upstream's == False)
    return {
        "delivered": bool(plan),
        "commonsense": commonsense,
        "hard": hard,
        "commonsense_macro": commonsense_pass,
        "hard_macro": hard_pass,
        "final_pass": commonsense_pass and hard_pass,
        "commonsense_true": _true_count(commonsense),
        "hard_true": _true_count(hard),
        "hard_total": hard_constraint_count(query),
    }


def aggregate(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """eval.py's six rates over the given queries (its fixed per-split denominators when the split is complete)."""
    n = len(results)
    if n == 0:
        return {}
    hard_total = sum(int(r["hard_total"]) for r in results)
    return {
        "delivery_rate": sum(float(r["delivered"]) for r in results) / n,
        "commonsense_micro": sum(int(r["commonsense_true"]) for r in results) / (8 * n),
        "commonsense_macro": sum(float(r["commonsense_macro"]) for r in results) / n,
        "hard_micro": sum(int(r["hard_true"]) for r in results) / hard_total,
        "hard_macro": sum(float(r["hard_macro"]) for r in results) / n,
        "final_pass": sum(float(r["final_pass"]) for r in results) / n,
    }


# ---- the episode ----


def parse_plan(choice: str) -> list[dict[str, Any]]:
    """The submitted plan: `submit_empty_plan`, a JSON array of day objects, or `{"plan": [...]}`."""
    text = choice.strip()
    if text == EMPTY_PLAN:
        return []
    if not text.startswith(("[", "{")):
        raise ValueError(f"expected a JSON plan or {EMPTY_PLAN!r}; {ACTION_FORMAT}")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"plan is not valid JSON ({exc}); {ACTION_FORMAT}") from None
    if isinstance(value, dict):
        if "plan" not in value:
            raise ValueError(f'a JSON object must carry the plan under "plan"; {ACTION_FORMAT}')
        value = value["plan"]
    if not isinstance(value, list) or not all(isinstance(day, dict) for day in value):
        raise ValueError(f"the plan must be a list of day objects; {ACTION_FORMAT}")
    return value


class TravelPlanner(Env):
    """One TravelPlanner query in sole-planning mode: a single turn that submits the whole plan."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or default_root()).expanduser().resolve()
        check_ready(self.root)
        self._query: Query | None = None
        self._result: dict[str, Any] | None = None

    def reset(self, seed: int) -> Observation:
        queries = load_queries(self.root)
        if not 0 <= seed < len(queries):
            raise KeyError(f"travelplanner seed {seed} out of range (0..{len(queries) - 1})")
        self._query, self._result = queries[seed], None
        row = self._query.row
        text = PLANNER_INSTRUCTION.format(text=row["reference_information"], query=row["query"])
        return Observation(
            text=text,
            menu=(Choice(EMPTY_PLAN, "Deliver no plan (graded as not delivered)"),),
            question=ACTION_FORMAT,
            open_action=True,
            data={"level": self._query.level, "days": self._query.days},
        )

    def step(self, choice: str) -> tuple[Observation, Outcome]:
        if self._query is None:
            raise RuntimeError("reset() before step()")
        if self._result is not None:
            raise ValueError("the plan was already submitted")
        plan = parse_plan(choice)
        db = load_database(self.root) if plan else None
        try:
            result = evaluate_plan(db, self._query.row, plan)
        except (KeyError, IndexError, TypeError, AttributeError, ValueError, re.error) as exc:
            raise ValueError(f"upstream's evaluator cannot process this plan ({type(exc).__name__}: {exc}); {ACTION_FORMAT}") from None
        self._result = result
        final = 1.0 if result["final_pass"] else 0.0
        note = f"delivered={int(result['delivered'])} commonsense_macro={int(result['commonsense_macro'])} hard_macro={int(result['hard_macro'])}"
        return Observation(text="Plan submitted.", menu=()), Outcome(done=True, success=bool(final), reward=final, note=note)

    def metrics(self) -> dict[str, Any]:
        r = self._result
        if r is None or self._query is None:
            return {}
        out: dict[str, Any] = {
            "score": 1.0 if r["final_pass"] else 0.0,
            "final_pass": 1.0 if r["final_pass"] else 0.0,
            "delivered": 1.0 if r["delivered"] else 0.0,
            "commonsense_macro": 1.0 if r["commonsense_macro"] else 0.0,
            "hard_macro": 1.0 if r["hard_macro"] else 0.0,
            "commonsense_true": float(r["commonsense_true"]),
            "hard_true": float(r["hard_true"]),
            "hard_total": float(r["hard_total"]),
        }
        return out


def _empty_plan(_env: TravelPlanner, _obs: Observation) -> str:
    return EMPTY_PLAN


POLICIES = {"empty_plan": _empty_plan}
