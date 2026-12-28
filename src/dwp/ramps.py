"""Ready ramps by material, from dark to light. A project with a palette of its own makes its own with ``ramp``."""

from dwp.color import ramp

# Metals
STEEL = ramp("#16181e", "#525c6c", "#b0bcc8", "#fafcff", steps=7)
IRON = ramp("#2e2b30", "#69646a", "#a39c9c", "#dcd6d0", steps=6)
GOLD = ramp("#301c0a", "#8c5e20", "#e4b654", "#fae096", "#fff6d2", steps=7)
COPPER = ramp("#2c120c", "#7c3a22", "#c87444", "#f2b88a", steps=6)
BRONZE = ramp("#2a1a0c", "#70501f", "#b18a40", "#e6cb82", steps=6)

# Ground and plants
STONE = ramp("#3c3b42", "#64626a", "#8c8990", "#b4b1b2", steps=6)
SLATE = ramp("#1e222c", "#3c4452", "#626d7c", "#8c98a4", steps=6)
SAND = ramp("#8c6c42", "#c4a26a", "#e4cc94", "#f8ecc4", steps=6)
DIRT = ramp("#33231a", "#5b4230", "#7d5e45", "#9a7a5c", steps=6)
CLAY = ramp("#4a2119", "#86402d", "#b0624a", "#d18e74", steps=6)
GRASS = ramp("#2f4d24", "#4f7a34", "#77a448", "#a6ca68", steps=6)
MOSS = ramp("#28351c", "#465a2a", "#6b7f3c", "#95a45a", steps=6)
LEAVES = ramp("#1c3520", "#31582c", "#4f8038", "#7aa84e", steps=6)

# Things once alive
WOOD = ramp("#2c1a10", "#5a3a20", "#8a5e34", "#b98a52", steps=6)
PALE_WOOD = ramp("#6b4e30", "#9c7848", "#c6a26a", "#e6cc98", steps=6)
LEATHER = ramp("#1e0e08", "#4e2a18", "#83502e", "#b98456", steps=6)
BONE = ramp("#3a2618", "#8a6c4c", "#cbb084", "#fef6de", steps=6)
HIDE = ramp("#180808", "#4c1c14", "#8a3c28", "#cc7850", steps=6)
PARCHMENT = ramp("#7a5c38", "#b08e5c", "#d8bc88", "#f2e0b4", steps=7)

# Cloth
RED_CLOTH = ramp("#32060a", "#7a141c", "#c22a2a", "#f88468", steps=6)
BLUE_CLOTH = ramp("#0c1234", "#1f2f74", "#3c5cb4", "#84a8e8", steps=6)
WHITE_CLOTH = ramp("#5a5a6c", "#9896a4", "#cfcbd0", "#f8f4ee", steps=6)

# Forces
FIRE = ramp("#781808", "#d04a0c", "#f89828", "#ffd860", "#fff6c8", steps=6)
ICE = ramp("#1e3e68", "#4a88bc", "#8dcfec", "#d8f4fc", "#ffffff", steps=6)
ARCANE = ramp("#24104c", "#5a2c9c", "#a05ce0", "#dcaafc", "#fdf0ff", steps=6)
NATURE = ramp("#0c3018", "#1e6c2c", "#54b83c", "#b8f078", "#f4ffd0", steps=6)
SHADOW = ramp("#0c0812", "#241a34", "#483866", "#7c68a0", steps=6)
BLOOD = ramp("#200406", "#5e0c10", "#a41e1c", "#e0503c", "#fa9c7c", steps=6)

# Gems
RUBY = ramp("#3c0412", "#980c24", "#e42e3c", "#ff8c84", "#ffe4dc", steps=6)
SAPPHIRE = ramp("#081448", "#1440a4", "#3c84ec", "#90c4ff", "#eaf6ff", steps=6)
EMERALD = ramp("#043420", "#0c7c40", "#2cc868", "#94f4a8", "#e8fff0", steps=6)
TOPAZ = ramp("#4c2404", "#b0640c", "#f4ac28", "#ffe078", "#fffae0", steps=6)
AMETHYST = ramp("#240c44", "#5e2c98", "#9c5cd8", "#d4a4f8", "#f8ecff", steps=6)
