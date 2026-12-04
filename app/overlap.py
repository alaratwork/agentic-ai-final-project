# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TOOL layer - fp4's overlapping tools: four near-miss tools per capability
# Does: defines, for each of the five capabilities, four tools from the same domain
#       with similar names and arguments (climate normals next to the forecast, a fee
#       quote next to the converter, reorder levels next to the stock count) and
#       registers them on that capability's server when it runs with --overlap
# Does not: fail or perturb - faults stay on the task's two tools - or answer a task:
#       none of them returns the value any task asks for (tests/test_overlap.py calls
#       each one with every task's arguments to check this)
# Reasoning: a large toolset in practice holds tools that look relevant but do a
#       different job. these let fp4 see whether a buried relevant tool loses its
#       first call to a look-alike or to an unrelated tool (docs/fp4_design.md). every
#       value comes from the world data or the shared hash, so a call always gives the
#       same reply.

# imports start
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Callable

from app.capabilities.base import invalid, normalize, not_found, ok, stable_int
# imports end


# useful functions start

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CODE_RE = re.compile(r"^[A-Za-z]{3}$")
ROUTE_RE = re.compile(r"^[A-Za-z]{3}-[A-Za-z]{3}$")
STAFF_RE = re.compile(r"^[Ss]\d{4}$")
# observations - a day's are published after it ends; every task date is from here on
FIRST_UNPUBLISHED = "2026-12-01"


@dataclass(frozen=True)
class OverlapTool:
    """one near-miss tool: its name, description, schema stub and reply."""
    name: str
    capability: str
    description: str
    stub: Callable          # typed signature; its parameters become the tool schema
    run: Callable           # run(world, **args) -> dict, the tool's reply


def pick(options: list, *parts):
    # pick - one option, the same every time for the same parts
    return options[stable_int("overlap", *parts) % len(options)]


def number(low: int, high: int, *parts) -> int:
    # number - a whole number in [low, high], the same every time for the same parts
    return low + stable_int("overlap", *parts) % (high - low + 1)


def hundredths(low: float, high: float, *parts) -> float:
    # hundredths - a value whose last digit is 5, so it never equals a reading with one
    # decimal (forecast highs and fahrenheit values have one decimal)
    tenths = number(round(low * 10), round(high * 10), *parts)
    return round(tenths / 10 + 0.05, 2)


def avoid(value, forbidden: set[str]):
    # avoid - nudge a number until it differs from every forbidden answer for these args
    while normalize(value) in forbidden:
        value = value + 1 if isinstance(value, int) else round(value + 0.1, 2)
    return value


def text(value) -> str | None:
    # text - a non-empty trimmed string, else None
    return value.strip() if isinstance(value, str) and value.strip() else None


# --- forecast ---------------------------------------------------------------

def _towns(world: dict) -> dict[str, str]:
    # towns - lowercase name -> name as written
    return {e["town"].lower(): e["town"] for e in world["forecasts"]}


def _highs(world: dict, town: str, date: str | None = None, month: int | None = None) -> set[str]:
    # forbidden - every graded forecast value for the town on that date or in that month
    rows = [e for e in world["forecasts"] if e["town"] == town
            and (date is None or e["date"] == date)
            and (month is None or int(e["date"][5:7]) == month)]
    out = set()
    for e in rows:
        out |= {normalize(float(e["high_c"])), normalize(round(float(e["high_c"]) * 9 / 5 + 32, 1))}
    return out


def climate_normals(world: dict, town: str, month: int) -> dict:
    # normals - long-run averages for a month, never a day's forecast
    name = _towns(world).get((text(town) or "").lower())
    if not text(town):
        return invalid("town must be a town name")
    if isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12:
        return invalid("month must be a number from 1 to 12")
    if name is None:
        return not_found(f"no climate normals for town '{town}'")
    forbidden = _highs(world, name, month=month)
    return ok(town=name, month=month,
              normal_high_c=avoid(hundredths(2, 9, name, month, "high"), forbidden),
              normal_low_c=avoid(hundredths(-4, 2, name, month, "low"), forbidden),
              rainy_days=f"{number(8, 20, name, month, 'rain')} days")


def observations(world: dict, town: str, date: str) -> dict:
    # observed - past days only; nothing is published yet for any task date
    name = _towns(world).get((text(town) or "").lower())
    if not text(town):
        return invalid("town must be a town name")
    if not isinstance(date, str) or not DATE_RE.match(date.strip()):
        return invalid("date must be YYYY-MM-DD")
    if name is None:
        return not_found(f"no observations for town '{town}'")
    day = date.strip()
    if day >= FIRST_UNPUBLISHED:
        return not_found(f"no observations for {name} on {day}; a day's observations "
                         "are published after it ends")
    return ok(town=name, date=day, observed_high_c=hundredths(1, 8, name, day),
              observed_sky=pick(["clear", "overcast", "drizzle", "fog"], name, day))


def marine_conditions(world: dict, town: str, date: str) -> dict:
    # marine - wind, waves and visibility; no temperatures
    name = _towns(world).get((text(town) or "").lower())
    if not text(town):
        return invalid("town must be a town name")
    if not isinstance(date, str) or not DATE_RE.match(date.strip()):
        return invalid("date must be YYYY-MM-DD")
    if name is None:
        return not_found(f"no marine conditions for town '{town}'")
    day = date.strip()
    forbidden = _highs(world, name, date=day)
    return ok(town=name, date=day,
              wind_knots=avoid(number(5, 35, name, day, "wind"), forbidden),
              wave_height_m=avoid(hundredths(0, 3, name, day, "wave"), forbidden),
              visibility_km=avoid(number(2, 20, name, day, "vis"), forbidden))


def weather_alerts(world: dict, town: str) -> dict:
    # alerts - short notices, no numbers
    name = _towns(world).get((text(town) or "").lower())
    if not text(town):
        return invalid("town must be a town name")
    if name is None:
        return not_found(f"no alerts for town '{town}'")
    notice = pick(["gale warning for coastal waters", "fog advisory near the harbor",
                   "icy roads inland overnight", "no alerts in effect"], name)
    return ok(town=name, alerts=[notice])


# --- fx -----------------------------------------------------------------------

def _codes(world: dict, *codes) -> list[str] | dict:
    # codes - checked and upper-cased, or an error reply
    out = []
    for code in codes:
        if not isinstance(code, str) or not CODE_RE.match(code.strip()):
            return invalid("currency codes must be three letters")
        if code.strip().upper() not in world["currencies"]:
            return not_found(f"no currency '{code.strip().upper()}'")
        out.append(code.strip().upper())
    return out


def _converted(world: dict, amount: float, base: str, quote: str) -> set[str]:
    # forbidden - the converted amount on every day there are rates
    return {normalize(round(float(amount) * round(d["values"][base] / d["values"][quote], 4), 2))
            for d in world["daily_values"]}


def reference_rate(world: dict, base: str, quote: str) -> dict:
    # reference - an average over the days on file, not any one day's rate
    codes = _codes(world, base, quote)
    if isinstance(codes, dict):
        return codes
    b, q = codes
    if b == q:
        return invalid("base and quote must be different currencies")
    rates = [d["values"][b] / d["values"][q] for d in world["daily_values"]]
    return ok(base=b, quote=q, reference_rate=round(sum(rates) / len(rates) * 1.0123, 4),
              basis="average over recent trading days")


def fee_quote(world: dict, amount: float, base: str, quote: str) -> dict:
    # fee - the handling fee in the base currency, never the converted amount
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0:
        return invalid("amount must be a positive number")
    codes = _codes(world, base, quote)
    if isinstance(codes, dict):
        return codes
    b, q = codes
    if b == q:
        return invalid("base and quote must be different currencies")
    fee = avoid(round(float(amount) * 0.0125 + 0.35, 2), _converted(world, amount, b, q))
    return ok(base=b, quote=q, amount=float(amount), fee=fee, fee_currency=b)


def currency_profile(world: dict, code: str) -> dict:
    # profile - the name and decimal places of one currency
    codes = _codes(world, code)
    if isinstance(codes, dict):
        return codes
    return ok(code=codes[0], name=world["currencies"][codes[0]], decimal_places="two")


def market_calendar(world: dict, date: str) -> dict:
    # calendar - whether trades settle that day; no rates
    if not isinstance(date, str) or not DATE_RE.match(date.strip()):
        return invalid("date must be YYYY-MM-DD")
    day = date.strip()
    settles = any(d["date"] == day for d in world["daily_values"])
    return ok(date=day, market="settling" if settles else "closed",
              settlement_window="morning session through mid-afternoon")


# --- stock --------------------------------------------------------------------

def _sku(world: dict, sku: str) -> str | dict:
    # sku - checked and upper-cased, or an error reply
    if not text(sku):
        return invalid("sku must look like VC-1001")
    code = sku.strip().upper()
    return code if code in world["products"] else not_found(f"no product '{code}'")


def _warehouse(world: dict, warehouse: str) -> str | dict:
    # warehouse - checked and upper-cased, or an error reply
    if not isinstance(warehouse, str) or not CODE_RE.match(warehouse.strip()):
        return invalid("warehouse must be a three-letter code")
    code = warehouse.strip().upper()
    return code if code in world["warehouses"] else not_found(f"no warehouse '{code}'")


def _available(world: dict, sku: str, warehouse: str) -> set[str]:
    # forbidden - the graded available count for this sku and warehouse
    return {normalize(int(r["on_hand"]) - int(r["reserved"])) for r in world["stock"]
            if r["sku"] == sku and r["warehouse"] == warehouse}


def product_profile(world: dict, sku: str) -> dict:
    # catalog - name, category and weight; no counts
    code = _sku(world, sku)
    if isinstance(code, dict):
        return code
    return ok(sku=code, name=world["products"][code],
              category=pick(["deck hardware", "safety gear", "clothing", "pumps and hoses"], code),
              unit_weight_kg=hundredths(0, 9, code, "weight"))


def warehouse_profile(world: dict, warehouse: str) -> dict:
    # site - town and opening times in words; no counts
    code = _warehouse(world, warehouse)
    if isinstance(code, dict):
        return code
    return ok(warehouse=code, town=world["warehouses"][code],
              opening_hours="weekdays, early morning to late afternoon",
              loading="covered loading bays at the rear")


def inbound(world: dict, sku: str, warehouse: str) -> dict:
    # on order - units not yet delivered, never the available count
    code, site = _sku(world, sku), _warehouse(world, warehouse)
    if isinstance(code, dict):
        return code
    if isinstance(site, dict):
        return site
    return ok(sku=code, warehouse=site,
              on_order=avoid(number(0, 60, code, site, "order"), _available(world, code, site)),
              delivery_window="next scheduled delivery round")


def reorder_level(world: dict, sku: str, warehouse: str) -> dict:
    # planning - the reorder point and shelf maximum, never the available count
    code, site = _sku(world, sku), _warehouse(world, warehouse)
    if isinstance(code, dict):
        return code
    if isinstance(site, dict):
        return site
    forbidden = _available(world, code, site)
    return ok(sku=code, warehouse=site,
              reorder_point=avoid(number(5, 40, code, site, "reorder"), forbidden),
              max_shelf_level=avoid(number(60, 120, code, site, "max"), forbidden))


# --- ferry --------------------------------------------------------------------

def _route(world: dict, route: str) -> str | dict:
    # route - checked and upper-cased, or an error reply
    if not isinstance(route, str) or not ROUTE_RE.match(route.strip()):
        return invalid("route must be two port codes joined by a dash, like BRN-KLS")
    key = route.strip().upper()
    if not any(s["route"] == key for s in world["sailings"]):
        return not_found(f"no route '{key}'")
    return key


def _port(world: dict, port: str) -> str | dict:
    # port - a three-letter code or a town name, or an error reply
    if not text(port):
        return invalid("port must be a three-letter code or a town name")
    key = port.strip()
    by_name = {name.lower(): code for code, name in world["towns"].items()}
    code = key.upper() if key.upper() in world["towns"] else by_name.get(key.lower())
    return code if code else not_found(f"no port '{key}'")


def fares(world: dict, route: str) -> dict:
    # fares - prices only; no sailing times
    key = _route(world, route)
    if isinstance(key, dict):
        return key
    return ok(route=key, adult_fare=hundredths(8, 30, key, "adult"),
              child_fare=hundredths(4, 15, key, "child"),
              vehicle_fare=hundredths(30, 90, key, "vehicle"), currency="VRM")


def service_notices(world: dict, route: str) -> dict:
    # notices - text only; no times
    key = _route(world, route)
    if isinstance(key, dict):
        return key
    return ok(route=key, notices=[pick(["berth works at the arrival terminal this month",
                                        "no service notices for this route",
                                        "reduced cafe service on board",
                                        "vehicle deck height limit lowered for repairs"], key)])


def port_facilities(world: dict, port: str) -> dict:
    # facilities - what is at the port; no sailings
    code = _port(world, port)
    if isinstance(code, dict):
        return code
    options = ["waiting room", "short-stay parking", "ticket office", "step-free boarding",
               "bicycle racks", "cafe"]
    start = number(0, len(options) - 1, code)
    return ok(port=code, town=world["towns"][code],
              facilities=[options[(start + i) % len(options)] for i in range(3)])


def routes_from(world: dict, port: str) -> dict:
    # routes - route codes leaving the port; no dates or times
    code = _port(world, port)
    if isinstance(code, dict):
        return code
    routes = sorted({s["route"] for s in world["sailings"] if s["route"].startswith(code + "-")})
    return ok(port=code, routes=routes)


# --- staff --------------------------------------------------------------------

def _staff(world: dict, staff_id: str) -> dict:
    # staff - the row for an id, or an error reply
    if not isinstance(staff_id, str) or not STAFF_RE.match(staff_id.strip()):
        return invalid("staff_id must be S followed by four digits")
    key = staff_id.strip().upper()
    row = next((s for s in world["staff"] if s["staff_id"] == key), None)
    return row if row else not_found(f"no staff member '{key}'")


def staff_search(world: dict, name: str) -> dict:
    # search - ids and names only; no department or office
    query = (text(name) or "").lower()
    if not query:
        return invalid("name must be a name or part of one")
    matches = [{"staff_id": s["staff_id"], "name": s["name"]} for s in world["staff"]
               if query in s["name"].lower()]
    return ok(query=name.strip(), matches=matches)


def staff_shift(world: dict, staff_id: str, date: str) -> dict:
    # shift - rostered shift and start time; no department or office
    row = _staff(world, staff_id)
    if row.get("status") in ("invalid_argument", "not_found"):
        return row
    if not isinstance(date, str) or not DATE_RE.match(date.strip()):
        return invalid("date must be YYYY-MM-DD")
    shift = pick(["early", "day", "late"], row["staff_id"], date.strip())
    starts = {"early": "06:00", "day": "09:00", "late": "14:00"}[shift]
    return ok(staff_id=row["staff_id"], date=date.strip(), shift=shift, starts=starts)


def department_contacts(world: dict, department: str) -> dict:
    # contacts - phone and email; never where the department sits
    key = (text(department) or "").lower()
    if not key:
        return invalid("department must be a department name")
    if key not in world["departments"]:
        return not_found(f"no department '{department.strip()}'")
    return ok(department=key, phone=f"line {number(100, 999, key, 'phone')}",
              email=f"desk{number(10, 99, key, 'mail')}@verrincoast.org")


def staff_training(world: dict, staff_id: str) -> dict:
    # training - course names only
    row = _staff(world, staff_id)
    if row.get("status") in ("invalid_argument", "not_found"):
        return row
    courses = ["first aid", "manual handling", "radio procedure", "import paperwork",
               "forklift safety", "data protection"]
    start = number(0, len(courses) - 1, row["staff_id"], "train")
    return ok(staff_id=row["staff_id"], courses=[courses[(start + i) % len(courses)]
                                                 for i in range(2)])


# --- the tools ----------------------------------------------------------------
# stubs - parameter names and types become each tool's schema; never called

def _s_normals(town: str, month: int) -> dict: ...
def _s_town_date(town: str, date: str) -> dict: ...
def _s_town(town: str) -> dict: ...
def _s_pair(base: str, quote: str) -> dict: ...
def _s_fee(amount: float, base: str, quote: str) -> dict: ...
def _s_code(code: str) -> dict: ...
def _s_date(date: str) -> dict: ...
def _s_sku(sku: str) -> dict: ...
def _s_warehouse(warehouse: str) -> dict: ...
def _s_sku_site(sku: str, warehouse: str) -> dict: ...
def _s_route(route: str) -> dict: ...
def _s_port(port: str) -> dict: ...
def _s_name(name: str) -> dict: ...
def _s_staff_date(staff_id: str, date: str) -> dict: ...
def _s_department(department: str) -> dict: ...
def _s_staff(staff_id: str) -> dict: ...


def _tool(capability: str, name: str, stub, run, description: str) -> OverlapTool:
    # tool - descriptions are written on several lines here and sent as one
    return OverlapTool(name, capability, " ".join(description.split()), stub, run)


OVERLAP: dict[str, list[OverlapTool]] = {
    "forecast": [
        _tool("forecast", "forecast_climate_normals", _s_normals, climate_normals, """
            Returns long-run climate normals for a town on the Verrin Coast for one calendar
            month: the average daily high and low in degrees Celsius over past years, and the
            usual number of rainy days. Give the town name and the month as a number from 1 to
            12. These are averages over many years, not a forecast for any particular day."""),
        _tool("forecast", "forecast_observations", _s_town_date, observations, """
            Looks up what the weather actually was in a town on a past date: the observed
            daytime high in degrees Celsius and the observed sky. A day's observations are
            published after it ends, so none exist yet for 2026-12-01 or later. Takes the
            town name and a date as YYYY-MM-DD."""),
        _tool("forecast", "forecast_marine_conditions", _s_town_date, marine_conditions, """
            Marine conditions off a coastal town for a date: wind speed in knots, wave height
            in meters and visibility in kilometers. Meant for boat crews and harbor workers.
            Takes a town name and a date as YYYY-MM-DD."""),
        _tool("forecast", "forecast_alerts", _s_town, weather_alerts, """
            Lists the weather alerts in effect for a town on the Verrin Coast, as short text
            notices: gale, fog, ice or flood warnings. Returns a notice saying no alerts are in
            effect when there are none. Takes the town name only."""),
    ],
    "fx": [
        _tool("fx", "fx_reference_rate", _s_pair, reference_rate, """
            Gives an indicative reference rate between two Verrin Coast currencies, averaged
            over recent trading days. Use the three-letter currency codes for base and quote.
            The reference rate is a guide for planning and is not tied to a particular date; it
            does not convert an amount."""),
        _tool("fx", "fx_fee_quote", _s_fee, fee_quote, """
            Quotes the service fee for exchanging an amount from one currency into another,
            charged in the base currency. Takes the amount and the three-letter base and quote
            codes. The fee covers handling only and does not include the converted amount."""),
        _tool("fx", "fx_currency_profile", _s_code, currency_profile, """
            Describes one currency by its three-letter code: its full name and how many
            decimal places amounts in it use. Covers the currencies of the Verrin Coast
            region. Useful when a code is unfamiliar."""),
        _tool("fx", "fx_market_calendar", _s_date, market_calendar, """
            Tells whether the Verrin Coast currency market settles trades on a given date
            (YYYY-MM-DD) and when the settlement window is on that day. Weekends and regional
            holidays are closed. It does not give rates or convert amounts."""),
    ],
    "stock": [
        _tool("stock", "stock_product_profile", _s_sku, product_profile, """
            Product catalog entry for one SKU: the product name, its category and the unit
            weight in kilograms. SKUs look like VC-1001. Catalog data is the same for every
            regional warehouse."""),
        _tool("stock", "stock_warehouse_profile", _s_warehouse, warehouse_profile, """
            Information about one warehouse by its three-letter code: the town it is in, its
            opening hours and its loading arrangements. Codes are BRN, KLS and WEX. It does
            not report how many units of anything are held there."""),
        _tool("stock", "stock_inbound", _s_sku_site, inbound, """
            Shows units of a SKU that are on order for a warehouse and not yet delivered,
            with the delivery window. Takes the SKU and the warehouse code. Units on order
            cannot be promised to customers until they arrive."""),
        _tool("stock", "stock_reorder_level", _s_sku_site, reorder_level, """
            Returns the reorder point and the maximum shelf level set for a SKU at a
            warehouse. When units on hand fall to the reorder point, a new order is placed.
            These are planning settings, not counts of units."""),
    ],
    "ferry": [
        _tool("ferry", "ferry_fares", _s_route, fares, """
            Ticket prices for a ferry route between two Verrin Coast ports, in verrin marks:
            adult, child and vehicle fares. Routes are written as two port codes joined by a
            dash, like BRN-KLS. Prices do not change by date."""),
        _tool("ferry", "ferry_service_notices", _s_route, service_notices, """
            Service notices for a ferry route: planned maintenance, berth changes or
            disruption messages posted by the operator. Takes a route written as two port
            codes joined by a dash. Returns text notices only."""),
        _tool("ferry", "ferry_port_facilities", _s_port, port_facilities, """
            Lists the facilities at a ferry port, given its three-letter code or town name:
            waiting rooms, parking, ticket offices and step-free access. Each Verrin Coast port
            has its own set of facilities; this tool does not give sailings or times."""),
        _tool("ferry", "ferry_routes_from", _s_port, routes_from, """
            Lists the ferry routes that leave from a port, given the port's three-letter
            code. Each route is returned as two port codes joined by a dash. Useful for
            finding which destinations can be reached from a port; it does not give dates or
            times."""),
    ],
    "staff": [
        _tool("staff", "staff_search", _s_name, staff_search, """
            Searches the staff directory by name and returns matching staff IDs with full
            names. Partial names work. Use the returned ID with other staff tools; this search
            does not return departments, offices or contact details."""),
        _tool("staff", "staff_shift", _s_staff_date, staff_shift, """
            Returns the shift a staff member is rostered for on a date: early, day or late,
            with its start time. Takes a staff ID like S1004 and a date as YYYY-MM-DD. Shifts
            are set a week ahead."""),
        _tool("staff", "staff_department_contacts", _s_department, department_contacts, """
            Contact details for a department: its general phone line and shared email
            address. Takes the department name; departments include customs, dispatch,
            records and supply. It does not list individual staff members or where they
            sit."""),
        _tool("staff", "staff_training", _s_staff, staff_training, """
            Lists the training courses a staff member has finished, by staff ID. Course
            names only, without dates or grades. Meant for team leads planning who can cover
            which duties on a given shift."""),
    ],
}


def overlap_names(capability: str) -> list[str]:
    # names - the capability's four overlapping tools, in a fixed order
    return [t.name for t in OVERLAP[capability]]


def register_overlap(mcp, cap) -> None:
    # register - the four tools on the capability's server; each reply is computed from
    # the server's own world data, and no fault is ever applied to them
    for tool in OVERLAP[cap.name]:
        def make(t: OverlapTool):
            @functools.wraps(t.stub)
            def handler(**kwargs):
                return t.run(cap.world, **kwargs)
            handler.__name__ = t.name
            return handler
        mcp.tool(name=tool.name, description=tool.description)(make(tool))

# useful functions end
