"""TOOLS: plain Python functions that get facts or do maths.

Right now the agents call these functions DIRECTLY from their code.
(Next level: add @tool and let the LLM decide when to call them.)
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


def search_flights(from_city: str, to_city: str) -> list:
    """Find flights from one city to another."""
    return [f for f in FLIGHTS if f["from"] == from_city and f["to"] == to_city]


def search_hotels(city: str) -> list:
    """Find hotels in a city."""
    return [h for h in HOTELS if h["city"] == city]


def calculate_trip_cost(flight_total: int, hotel_price_per_night: int, days: int) -> dict:
    """Total trip cost: flights + hotel (days - 1 nights) + ₹2,000 per day for food and taxis."""
    hotel = hotel_price_per_night * (days - 1)
    food_and_taxis = 2000 * days
    return {"flights": flight_total, "hotel": hotel, "food_and_taxis": food_and_taxis,
            "total": flight_total + hotel + food_and_taxis}
