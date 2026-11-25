from multi_tools import *
g = new_multi_game(0)
print(g.players_at_turn(), g.num_players_alive())
for _ in range(60):
    r, term, ate = step_vs_astar(g, 0)
    print(g.turns_played, r, term, g.players_alive())
    if term: break