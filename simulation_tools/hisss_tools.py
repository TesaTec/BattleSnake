"""Shared constants and seeding for the HISSS simulator."""

# HISSS order: up, right, down, left. All four moves are allowed, including collisions.
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))
TURN_LIMIT = 1000


def seed_native(seed):
    from hisss.cpp.lib import CPP_LIB
    CPP_LIB.lib.set_seed(int(seed) % (2**31 - 1))  # Process-wide RNG in HISSS 1.3.0.
