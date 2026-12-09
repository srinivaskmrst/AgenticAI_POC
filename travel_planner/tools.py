"""TOOLS: functions the agents can call.

@tool (from LangChain) turns a normal function into a tool the LLM can see and ask to call:
  - the function NAME   = the tool's name
  - the DOCSTRING       = what the tool does (the LLM reads this to decide when to use it)
  - the TYPE HINTS      = the inputs the LLM must provide

Static sample data for now; later these functions can call real flight / hotel APIs.
"""

from langchain_core.tools import tool

FLIGHTS = [
    {"flight_no": "6E 2131", "from": "Bengaluru", "to": "Delhi",     "time": "07:00", "price": 5900},
    {"flight_no": "AI 503",  "from": "Bengaluru", "to": "Delhi",     "time": "08:45", "price": 7800},
    {"flight_no": "6E 2178", "from": "Delhi",     "to": "Bengaluru", "time": "19:00", "price": 5600},
    {"flight_no": "AI 504",  "from": "Delhi",     "to": "Bengaluru", "time": "15:30", "price": 6800},
]

HOTELS = [
    {"name": "The Connaught Grand",  "city": "Delhi", "rating": 4.6, "km_from_office": 0.2, "price_per_night": 10500},
    {"name": "CP Business Inn",      "city": "Delhi", "rating": 4.1, "km_from_office": 0.8, "price_per_night": 6200},
    {"name": "Karol Bagh Residency", "city": "Delhi", "rating": 3.8, "km_from_office": 5.0, "price_per_night": 3500},
]


@tool
def search_flights(from_city: str, to_city: str) -> list:
    """Find flights from one city to another. Returns flight number, departure time and price in rupees."""
    return [f for f in FLIGHTS if f["from"] == from_city and f["to"] == to_city]


@tool
def search_hotels(city: str) -> list:
    """Find hotels in a city. Returns name, rating, distance from the office and price per night in rupees."""
    return [h for h in HOTELS if h["city"] == city]


@tool
def calculate_trip_cost(flight_total: int, hotel_price_per_night: int, days: int) -> dict:
    """Calculate the exact trip cost: flights + hotel for (days - 1) nights + ₹2,000 per day for food and taxis."""
    hotel = hotel_price_per_night * (days - 1)
    food_and_taxis = 2000 * days
    return {"flights": flight_total, "hotel": hotel, "food_and_taxis": food_and_taxis,
            "total": flight_total + hotel + food_and_taxis}


