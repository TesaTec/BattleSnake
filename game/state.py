def create_state(request):
    """
    Creates an internal game state for the monte carlo algorithm from the Battlesnake API request.
    """

    board = request["board"]
    you = request["you"]
    settings = request["game"].get("ruleset", {}).get("settings", {})

    return {
        "game_id": request["game"]["id"],

        "turn": request["turn"],

        "width": board["width"],
        "height": board["height"],

        "you": you["id"],

        "snakes": [
            {
                "id": snake["id"],
                "health": snake["health"],
                "body": [
                    (segment["x"], segment["y"])
                    for segment in snake["body"]
                ],
                "length": len(snake["body"]),
                "alive": True,
            }
            for snake in board["snakes"]
        ],

        "food": [
            (food["x"], food["y"])
            for food in board["food"]
        ],

        "hazards": [ 
            (hazard["x"], hazard["y"])
            for hazard in board.get("hazards", [])
        ],

        "hazard_damage": settings.get("hazardDamagePerTurn", 14),
    }