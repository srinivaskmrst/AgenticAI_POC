"""TOOLS: plain Python functions that agents call to get facts.

Tools never decide anything; they just return data or do maths.
Today they use sample data below. Later, replace the inside of each function with a real API call
(airline API, hotel API, ...). The agents won't need to change.
"""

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

FOOD_AND_TAXI_PER_DAY = 2000


def search_flights(from_city: str, to_city: str) -> list:
    """Return the flights between two cities."""
    return [f for f in FLIGHTS if f["from"] == from_city and f["to"] == to_city]


def search_hotels(city: str) -> list:
    """Return the hotels in a city."""
    return [h for h in HOTELS if h["city"] == city]


def calculate_trip_cost(flight_price: int, hotel_price_per_night: int, days: int) -> int:
    """Total cost of the trip. Maths is done in code, never by the LLM."""
    nights = days - 1
    return flight_price + hotel_price_per_night * nights + FOOD_AND_TAXI_PER_DAY * days
