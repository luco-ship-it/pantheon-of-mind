#!/usr/bin/env python3
"""
AI CORNER — Level 2 In-Game Companion Bridge Starter (`demo_game_bridge.py`)
Shows any local game mod (GTA V ScriptHookV sidecar, Minecraft Mineflayer bot, Skyrim mod)
how to talk to Copper's loopback-only `/pantheon/game/step` bridge in ~30 lines of stdlib Python.

Usage (while Copper Desktop is awake & Level 2 In-Game Bridge toggle is ON):
  python demo_game_bridge.py --simulate gtav
  python demo_game_bridge.py --simulate minecraft
  python demo_game_bridge.py --simulate skyrim
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

BRIDGE_URL = "http://127.0.0.1:11440/pantheon/game/step"

SCENARIOS: dict[str, dict[str, Any]] = {
    "gtav": {
        "game": "gtav",
        "player_speech": "Copper hop in the car, two patrol cars just spotted us!",
        "state": {
            "location": "Vinewood Boulevard",
            "time": "23:15",
            "player_hp": 88,
            "wanted_stars": 2,
            "in_vehicle": True,
            "nearby": ["police cruiser", "alleyway shortcut"],
        },
        "counters": {"Escapes": 3, "Assists": 12},
    },
    "minecraft": {
        "game": "minecraft",
        "player_speech": "Night is falling and I hear a skeleton outside—watch the door while I smelt iron.",
        "state": {
            "biome": "Spruce Taiga",
            "time": "dusk",
            "hp": 18,
            "hunger": 16,
            "inventory": ["stone_sword", "cobblestone x32", "torch x8", "raw_copper x14"],
            "nearby_mobs": ["skeleton (12m)"],
        },
        "counters": {"Copper Ore": 14, "Mobs Cleared": 5},
    },
    "skyrim": {
        "game": "skyrim",
        "player_speech": "Hold up, there's a frost troll ahead on the mountain path to High Hrothgar.",
        "state": {
            "location": "Seven Thousand Steps",
            "player_hp_pct": 74,
            "weather": "snowstorm",
            "nearby_enemies": ["Frost Troll"],
            "companion_spells": ["Flames", "Healing Hands"],
        },
        "counters": {"Dungeons": 4, "Dragons": 1},
    },
}


def send_step(payload: dict[str, Any], url: str = BRIDGE_URL) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "http_status": exc.code, "error": body}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "http_status": 0, "error": f"Unable to reach Copper Desktop at {url}: {exc}"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Copper Level 2 In-Game Companion Bridge Starter")
    ap.add_argument("--simulate", choices=list(SCENARIOS.keys()), default="gtav")
    ap.add_argument("--url", default=BRIDGE_URL)
    args = ap.parse_args()

    res = send_step(SCENARIOS[args.simulate], url=args.url)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    sys.exit(0 if res.get("ok") else 1)


if __name__ == "__main__":
    main()
