#!/usr/bin/env python3
"""
fetch_data.py — Task 1: pull Pokémon data from the PokéAPI (no API key needed).

The list endpoint (https://pokeapi.co/api/v2/pokemon) is
paginated: it returns a page of {name, url} pairs plus a `next` URL. The
script follows that `next` link until it is null, which collects every
Pokémon resource known to the API (about 1,350 entries, including
alternate forms). For each entry it makes two extra calls:
  1. the detail URL, for base stats, height, weight, and types
  2. the species URL, for color, generation, and legendary status
Both calls are combined into one flat row per Pokémon.

Usage : python fetch_data.py
Output: data/raw_data.csv — fully reproducible by re-running this script,
        never edit it by hand.

Note: fetching the full list makes ~2,700 API calls. With the polite
0.2s pause between calls, this script takes roughly 10-15 minutes to run.
"""
import os
import time

import requests
import pandas as pd

POKEMON_URL = "https://pokeapi.co/api/v2/pokemon?limit=1000"
SLEEP = 0.2  # small pause between calls to be polite with the free API


def fetch_all_pokemon():
    """Follow the paginated list endpoint and fetch each Pokémon's details."""
    records = []
    url = POKEMON_URL

    while url:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()

        for pokemon in data["results"]:
            # --- Pokémon detail: stats, height, weight, types ---
            pokemon_response = requests.get(pokemon["url"], timeout=30)
            pokemon_response.raise_for_status()
            pokemon_data = pokemon_response.json()

            stats = {s["stat"]["name"]: s["base_stat"] for s in pokemon_data["stats"]}

            # --- Species info: color, generation, legendary status ---
            species_response = requests.get(
                pokemon_data["species"]["url"], timeout=30
            )
            species_response.raise_for_status()
            species_data = species_response.json()

            record = {
                "id": pokemon_data["id"],
                "name": pokemon_data["name"],
                "height": pokemon_data["height"],
                "weight": pokemon_data["weight"],
                "hp": stats["hp"],
                "attack": stats["attack"],
                "defense": stats["defense"],
                "special_attack": stats["special-attack"],
                "special_defense": stats["special-defense"],
                "speed": stats["speed"],
                "color": species_data["color"]["name"],
                "generation": species_data["generation"]["name"],
                "is_legendary": species_data["is_legendary"],
                "number_of_types": len(pokemon_data["types"]),
                # target
                "primary_type": pokemon_data["types"][0]["type"]["name"],
            }
            records.append(record)
            print(f"Collected {len(records)} Pokémon")
            time.sleep(SLEEP)

        # pagination: None once the last page is reached
        url = data["next"]

    return records


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    records = fetch_all_pokemon()
    df = pd.DataFrame(records)
    df.to_csv("data/raw_data.csv", index=False)
    print(f"Saved {len(df)} Pokémon to data/raw_data.csv")
