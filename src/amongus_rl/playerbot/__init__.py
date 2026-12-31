"""PlayerBot: scripted players that play the normal game, crewmate and impostor, at three levels.

    from amongus_rl.botapi import make_bot
    bot = make_bot("player:normal", env.layout, seed=0, index=3)
    bot.bind(geometry=MapGeometry.load("Skeld"), map_size=env.map_size)
"""

from .bot import PlayerBot
from .levels import LEVELS, Level

__all__ = ["PlayerBot", "Level", "LEVELS"]
