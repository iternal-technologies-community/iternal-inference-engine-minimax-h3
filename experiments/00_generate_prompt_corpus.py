#!/usr/bin/env python3
"""Synthesize Stratified Audio-Video Prompt Corpus & Held-Out Benchmarks for MiniMax-H3.

Queries a live OpenAI-compatible Qwen4-35B-A3B endpoint (default
``http://127.0.0.1:8080/v1/chat/completions`` when executed directly on GB10, or
``http://127.0.0.1:8080/v1/chat/completions`` remotely) using
``reasoning_effort="none"`` and concurrent worker threads (pure Python stdlib,
zero extra dependencies).

Produces three strictly disjoint, deduplicated, schema-verified JSONL files:
  1. ``eval_120.jsonl``   — N = 120 held-out benchmark prompts:
       30 cinematic_h3 (VBench-style 3-field)
       20 compositional (5 counting, 5 spatial, 5 attribute_binding, 5 temporal_negation)
       20 dialogue_multilingual (all 11 languages + <d>, <|cutoff|>, <|lyrics_*|>, <|caption_*|>)
       15 quoted_ocr (explicit quoted on-screen text)
       20 subtext_reasoning (paired prompt_raw + high-GPG/ED prompt_structured x*)
       15 short_edge_case (10 ultra-short 3-10w + 5 audio/visual edge cases)
  2. ``probe_256.jsonl``  — N = 256 stratified diagnostic prompts (Paper Fig. 2 mKNN):
       52 cinematic_h3
       66 dialogue_multilingual (exactly 6 per language x 11 languages)
       46 subtext_reasoning (paired prompt_raw + prompt_structured)
       46 compositional
       46 ocr_and_short (23 quoted_ocr + 23 ultra_short)
  3. ``train_prompts.jsonl`` — N = 2,048 stratified training/alignment prompts:
       615 cinematic_h3 (30.0%)
       512 dialogue_multilingual (25.0%, 46-47 per language across all 11 languages)
       410 subtext_reasoning (20.0%, paired prompt_raw + prompt_structured x*)
       307 compositional (15.0%)
       204 ocr_and_short (10.0%, 102 quoted_ocr + 102 ultra_short)

Incremental checkpointing allows seamless resumption without repeating API calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_API_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
DEFAULT_OUTPUT_DIR = "./data"

# All 11 officially supported MiniMax-H3 dialogue languages.
LANGUAGES: list[dict[str, str]] = [
    {"code": "en", "name": "English", "script_hint": "natural idiomatic English"},
    {"code": "zh", "name": "Chinese", "script_hint": "Simplified Chinese characters (简体中文)"},
    {"code": "es", "name": "Spanish", "script_hint": "natural Spanish with proper accents (ñ, á, é, í, ó, ú)"},
    {"code": "fr", "name": "French", "script_hint": "natural French with proper accents (é, è, ê, ç, à)"},
    {"code": "de", "name": "German", "script_hint": "natural German with umlauts/ß where appropriate"},
    {"code": "it", "name": "Italian", "script_hint": "natural Italian with proper accents"},
    {"code": "ja", "name": "Japanese", "script_hint": "natural Japanese using Hiragana/Katakana/Kanji (日本語)"},
    {"code": "ko", "name": "Korean", "script_hint": "natural Korean using Hangul (한국어)"},
    {"code": "pt", "name": "Portuguese", "script_hint": "natural Portuguese with proper accents (ã, õ, ç, é)"},
    {"code": "ru", "name": "Russian", "script_hint": "natural Russian using Cyrillic script (Русский)"},
    {"code": "ar", "name": "Arabic", "script_hint": "natural Arabic using Arabic script (العربية)"},
]
LANG_BY_CODE = {item["code"]: item for item in LANGUAGES}

CONTROL_TOKEN_RE = re.compile(
    r"(<d>|</d>|<\|cutoff\|>|<\|lyrics_start\|>|<\|lyrics_end\|>|<\|caption_start\|>|<\|caption_end\|>)"
)

# ---------------------------------------------------------------------------
# Disjoint Theme Seed Banks (separated by split to prevent semantic leakage)
# ---------------------------------------------------------------------------

EVAL_CINEMATIC_SEEDS = [
    "Volcanic basalt coastline at dawn, slow crane descending toward crashing surf",
    "Watchmaker workshop macro lens, brass escapement ticking under warm desk lamp",
    "Alpine cable car emerging from dense mountain fog above snow pines",
    "Venetian canal at twilight, wooden gondola gliding beneath stone arch",
    "Desert salt flat during sudden rainstorm, mirror reflections and thunder",
    "Glassblower furnace interior, molten amber orb spun on steel blowpipe",
    "Subway express rushing past tiled underground platform, flickering fluorescents",
    "Autumn bamboo forest in gusty wind, swaying green stalks and rustling leaves",
    "Rooftop greenhouse at midnight, rain pelting glass panes over tropical ferns",
    "Blacksmith anvil strike in dim barn, incandescent sparks showering onto dirt floor",
    "Sailing yacht cutting through choppy North Sea swells under low grey clouds",
    "Paper lantern festival along misty riverfront, hundreds of warm floating lights",
    "Icebreaker hull cracking thick Arctic pack ice from low bow camera",
    "Pottery wheel close-up, wet clay rising symmetrically between steady hands",
    "Desert observatory dome rotating slowly open under crisp Milky Way sky",
    "Steam locomotive crossing stone valley viaduct in swirling winter snow",
    "Coral reef wall underwater tracking shot, sunbeams piercing turquoise water",
    "Vintage darkroom under red safelight, photograph emerging in developer tray",
    "Highland sheepdog herding flock across wind-swept heather hillside",
    "Neon-lit ramen alley in heavy downpour, steam rising from street stall",
    "Wind turbine blades sweeping silently across golden prairie sunset",
    "Artisan bakery oven door opening, crusty sourdough loaves steaming brightly",
    "Mountain biker descending dusty pine switchbacks, dirt spray and chain rattle",
    "Abandoned marble conservatory with pigeons bursting upward through shattered skylight",
    "Cello soloist tuning on empty wooden concert hall stage, shafts of dust light",
    "Tidal bore wave surging upriver beneath mossy timber bridge",
    "Hot-air balloons inflating with roaring propane burners in chilly valley mist",
    "Calligrapher grinding inkstone and brushing bold stroke across mulberry paper",
    "Cargo crane hoisting steel container onto wet dock in harbour fog",
    "Starling murmuration twisting like dark smoke above reed marsh at dusk",
]

PROBE_CINEMATIC_SEEDS = [
    "Glacier meltwater waterfall plunging into cobalt crevasse",
    "Street violinist playing beneath rainy stone arcade at night",
    "Solar eclipse shadow sweeping across dry canyon mesa",
    "Beekeeper lifting wooden honeycomb frame in sunlit wildflower meadow",
    "Espresso extraction macro shot through bottomless portafilter",
    "Ferry deck vibrating as ship departs misty fjord pier",
    "Luthier carving spruce violin belly with curved hand plane",
    "Monsoon cloudburst flooding cobbled courtyard drain",
    "Night freight train rumbling across steel truss river bridge",
    "Sand dune crest blowing razor-sharp ribbons of gold grains",
    "Candlelit cathedral choir loft with pipe organ bellows breathing",
    "Origami paper crane folded cleanly on tatami mat",
    "Red fox stepping silently across crusted winter snowfield",
    "Hydroelectric spillway gates opening into churning white torrent",
    "Old bookstore spiral staircase with dust motes in afternoon beam",
    "Rowing eight slicing flat dawn river in synchronized strokes",
    "Copper still condensing lavender oil in stone Provencal barn",
    "Lightning flickering inside towering anvil cumulonimbus over plains",
    "Japanese garden koi pond rippled by falling maple leaf",
    "Dry-docked wooden schooner being caulked with oakum and mallet",
    "Tram bell ringing through foggy Lisbon hillside street",
    "Astronaut visor reflection during spacewalk over curved blue horizon",
    "Ceramic tea kettle boiling over glowing charcoal brazier",
    "Snow owl launching silently from frost-covered birch limb",
    "Pressurized steam hiss inside historic textile loom hall",
    "Tidepool sea anemone closing slowly as cool wave recedes",
]

TRAIN_ENVIRONMENTS = [
    "rain-soaked Tokyo backstreet", "sunlit Tuscan olive grove", "cavernous steel shipyard",
    "misty Scottish moorland", "bustling Marrakech spice souk", "snowbound Siberian railway halt",
    "sun-dappled Amazonian creek", "abandoned art-deco theater", "modern semiconductor cleanroom",
    "wooden Norwegian boathouse", "crowded Seoul night market", "windy Patagonian granite ridge",
    "quiet Kyoto moss temple", "subterranean limestone cave", "neon-lit Hong Kong overpass",
    "dusty Mojave gas station", "Victorian botanical palm house", "floating Vietnamese river market",
    "high-altitude Tibetan monastery", "brick Brooklyn loft studio", "sun-bleached Greek fishing harbor",
    "stormy Icelandic black-sand beach", "timber Swiss cheese cellar", "rusting Baltic lighthouse pier",
    "fluorescent 24-hour laundromat", "redwood forest logging trail", "historic Vienna coffeehouse",
    "rooftop Cairo pigeon coop", "alpine glacier research station", "muddy Pacific Northwest tideflat",
    "candlelit Baroque library", "bustling Mumbai commuter station", "terracotta Oaxaca courtyard",
    "floodlit container port terminal", "quiet Finnish lakeside sauna", "limestone Cappadocia valley",
    "vintage analog recording booth", "sunlit Provencal lavender mill", "foggy San Francisco bay pier",
    "marble Milan metro mezzanine", "dense Borneo rainforest canopy", "open-air Buenos Aires milonga",
    "deserted coastal boardwalk", "automated hydroponic vertical farm", "antique clocktower belfry",
    "steamy Istanbul hammam dome", "snowy Hokkaido hot spring", "rocky Cornish cove at low tide",
    "chalky English downs footpath", "gleaming orbital space station cupola", "narrow Prague cobblestone lane",
    "industrial glass recycling plant", "mossy Oregon basalt gorge", "bamboo tea pavilion in mist",
    "underground Berlin jazz cellar", "terrace rice paddies at sunrise", "sun-baked Andalusian courtyard",
    "coastal Maine lobster wharf", "quiet Montreal winter alleyway", "rustic Appalachian forge shed",
]

TRAIN_CAMERAS = [
    "slow dolly-in at eye level", "low-angle tracking shot moving backward",
    "handheld documentary medium close-up", "smooth crane descent transitioning to close-up",
    "static locked tripod wide shot with rack focus", "macro tabletop lens creeping sideways",
    "steady Steadicam orbit 180 degrees around subject", "aerial drone pull-back revealing landscape",
    "two-shot cut [Shot 1] wide establishing -> [Shot 2] tight close-up at 00:04.000",
    "over-the-shoulder tracking shot pushing through doorway",
    "high-angle bird's-eye top-down drift", "telephoto compressed tracking shot with shallow depth of field",
    "whip-pan transition connecting two simultaneous actions", "slow tilt-up from ground reflections to sky",
]

TRAIN_LIGHTING = [
    "low golden-hour side light casting long shadows", "overcast diffuse grey daylight",
    "wet neon cyan and magenta reflections at midnight", "warm tungsten practical lamps against deep blue dusk",
    "harsh midday desert sunlight with sharp black shadows", "flickering orange firelight in dim interior",
    "volumetric morning sunbeams cutting through dust and mist", "cool silver moonlight through tall windows",
    "strobing fluorescent overhead tubes with moody contrast", "soft pink pre-dawn twilight glow",
]

TRAIN_SUBJECT_ACTIONS = [
    "artisan shaping hot iron or glass", "chef searing ingredients over high flame",
    "musician performing acoustic instrument solo", "cyclist or runner navigating tight terrain",
    "wild animal foraging or leaping through habitat", "water, ice, or smoke undergoing dynamic motion",
    "vintage vehicle accelerating through weather", "craftsperson assembling intricate mechanical parts",
    "dancer rehearsing rhythmic footwork on resonant floor", "scientist conducting tabletop physical apparatus",
    "commuters moving past architectural landmark", "sailboat or vessel cutting across turbulent water",
]

TRAIN_MUSIC_STYLES = [
    "sparse solo cello and soft felt piano", "subtle warm acoustic guitar fingerpicking",
    "ambient modular synthesizer drone with soft glass chimes", "gentle traditional koto and shakuhachi",
    "tense muted brass and pulsing low strings", "brisk upright bass and brushed snare jazz trio",
    "melancholic solo accordion waltz", "None (strictly diegetic natural soundscape only)",
    "minimalist marimba ostinato with airy strings", "warm analog Rhodes electric piano chords",
    "cinematic orchestral swell peaking at mid-clip", "quiet solo classical harp arpeggios",
]

# Disjoint Physics / Implicit-Reasoning Seeds for Subtext Bucket
EVAL_SUBTEXT_TOPICS = [
    "drop a bowling ball and a feather inside a sealed vacuum chamber",
    "pour liquid nitrogen onto a blooming red rose and tap it with a steel hammer",
    "a cherry tree in winter as a heavy icicle snaps off a branch onto a frozen pond",
    "toss a mug of boiling water into minus-forty-degree Arctic air at sunrise",
    "shine a narrow beam of white sunlight into a glass prism in a dark dusty room",
    "drop a pea-sized piece of sodium metal into a clear glass bowl of water",
    "place dry ice chunks into a bowl of warm soapy water on a lab bench",
    "an ambulance with siren blaring races past a pedestrian on a quiet bridge",
    "strike two identical crystal wineglasses, one empty and one two-thirds filled with water",
    "blow out five lit birthday candles on a cake inside a dark kitchen",
    "set a strong neodymium magnet sliding down inside a vertical hollow copper pipe",
    "release a lit match directly onto a trail of fine steel wool on a ceramic plate",
    "leave an unopened glass soda bottle in a freezing snowbank overnight until it ruptures",
    "push the first standing domino in a curved spiral across a resonant hardwood floor",
    "place a raw egg gently into a tall beaker of pure tap water, then stir in thick salt",
    "open a shaken warm champagne bottle on a sunlit stone terrace",
    "pour cold heavy cream slowly into a clear glass mug of dark iced coffee",
    "dip a glowing red-hot forged horseshoe into a wooden barrel of cold water",
    "place a burning tealight candle inside a shallow dish of colored water and cover it with an inverted glass jar",
    "cut the single taut anchor rope of a straining hot-air balloon at dawn",
]

PROBE_SUBTEXT_TOPICS = [
    "drop an effervescent tablet into a clear glass of water beside a close microphone",
    "touch a wooden match flame to a stretched rubber balloon filled with air",
    "slide a heavy brass weight onto the edge of a thin sheet of ice over water",
    "pour vinegar onto a mound of baking soda inside a clay volcano cup",
    "place a ripe red apple next to a magnifying glass focusing bright noon sun on dry paper",
    "spin a raw egg and a hard-boiled egg side by side on a marble countertop, then briefly tap both to stop",
    "pull a smooth silk tablecloth straight out from under a full ceramic tea set",
    "hit a suspended tuning fork and immediately touch its vibrating tines to a bowl of water",
    "drop a steel ball bearing into a tray of fine white flour from shoulder height",
    "place a cold soda can straight from the freezer onto a warm humid porch table",
    "drip dark blue ink gently into a tall jar of clear still cold water",
    "turn on a hairdryer pointing straight up beneath a lightweight ping-pong ball",
    "press a warm flat iron onto a wrinkled damp linen shirt on a padded board",
    "release a stretched slinky held vertically from its top coil",
    "pour hot melted wax into a clear bowl of ice-cold water",
    "drag a violin bow across the edge of a thin metal square covered in fine white salt",
    "strike a flint stone sharply with a steel striker over dry tinder",
    "squeeze a lemon wedge over a slice of blue butterfly-pea tea in a glass",
    "roll a heavy bowling ball into ten wooden pins at the end of a polished lane",
    "drop a bar magnet straight down through a coiled copper wire connected to a small bulb",
    "place an inflated balloon inside a shallow pan of liquid nitrogen",
    "pop a soap bubble floating directly above dry ice vapor in a glass tank",
    "heat a sealed aluminum can with a spoonful of water, then invert it quickly into ice water",
    "crack a whip swiftly in an open quiet courtyard",
    "pour honey and water from identical spouts simultaneously down tilted glass plates",
    "place a slice of dry toast into an old spring-loaded chrome toaster until it pops",
    "walk across fresh dry powder snow versus wet spring slush in boots",
    "throw a flat stone at a low angle across a glassy mountain lake",
    "release an untied inflated latex balloon inside a quiet living room",
    "pour boiling water over dried tightly rolled jasmine tea pearls in a glass teapot",
    "place a vibrating smartphone on a glass tabletop versus a thick wool rug",
    "snap a thick dry oak branch across one knee in a quiet pine forest",
    "drop a coin into a deep dark stone wishing well",
    "strike a cast-iron skillet with a wooden spoon versus a copper pot lid",
    "pour olive oil gently into a glass already half-full of balsamic vinegar",
    "turn off a ceiling fan at high speed directly under a bright overhead bulb",
    "open a heavy freezer door inside a steamy tropical kitchen",
    "dip a clean paintbrush loaded with scarlet watercolor into a clear glass of water",
    "ignite a tiny pile of sparkler powder on a brick patio at dusk",
    "drop two ice cubes into a room-temperature glass of sparkling mineral water",
    "pull the plug from a full porcelain bathtub while tiny rubber ducks float",
    "place a spinning top near the tilted edge of a wooden dining table",
    "scrape a frost-covered car windshield with a plastic scraper on a freezing morning",
    "fold a fresh crisp sheet of thick cardstock sharply down the middle and tear it",
    "release a pendulum bob attached to a string from chest height",
    "pour cold milk onto crispy puffed rice cereal in a ceramic bowl",
]

TRAIN_SUBTEXT_CATEGORIES = [
    "classical mechanics, gravity, collisions, pendulums, momentum, and rotational inertia",
    "thermodynamics, freezing, boiling, steam condensation, thermal shock, and phase changes",
    "optics, shadows, refraction, caustics, prisms, mirrors, and eclipses",
    "acoustics, resonance, Doppler shifts, echoes, vacuum silence, and musical physics",
    "fluid dynamics, laminar vs turbulent flow, surface tension, buoyancy, and viscosity",
    "chemistry & everyday reactions, combustion, oxidation, effervescence, crystallization",
    "electromagnetism, static electricity, eddy currents, compasses, and ferrofluids",
    "seasonal nature & biological cues (winter bare trees, autumn leaves, blooming, metamorphosis, nocturnal wildlife)",
    "culinary & kitchen physics (caramelization, proofing dough, tempering chocolate, sizzling oil, popping corn)",
    "material failure & elasticity (shattering glass, snapping wood, tearing fabric, crumpling foil, bouncing clay)",
    "weather & atmospheric phenomena (frost formation, hailstorm impacts, fog clearing, thunder delay after lightning)",
    "everyday mechanical cause-and-effect chains (gears, mousetraps, latches, pulleys, wind-up toys, dominoes)",
]

DIALOGUE_SCENARIOS = [
    "barista handing a fresh espresso over a wooden café counter",
    "two hikers pausing on a windy stone ridge with a paper map",
    "chef calling out an order inside a bustling clattering kitchen",
    "television weather reporter standing in light evening rain with a microphone",
    "street musician introducing a song beside an open guitar case",
    "elderly bookstore owner recommending a worn novel to a visitor",
    "flight attendant making a calm cabin announcement before takeoff",
    "potter explaining glaze cracks inside a sunlit ceramic studio",
    "taxi driver chatting with a passenger in rear-view mirror during night rain",
    "museum docent whispering near a marble sculpture in an echoing gallery",
    "baker announcing warm pastries coming out of a brick oven",
    "architect reviewing blueprints at a brightly lit drafting table",
    "radio host speaking closely into a condenser microphone in a soundproof booth",
    "fisherman shouting over harbor gulls while coiling wet rope",
    "science teacher demonstrating an experiment at a wooden classroom desk",
    "two friends reuniting on a busy train platform as brakes hiss",
    "tailor measuring a wool lapel with chalk and shears in a quiet shop",
    "florist tying brown twine around fresh tulips at a morning market stall",
    "mechanic leaning out from under a car hood wiping grease on a rag",
    "tour guide gesturing toward an ancient stone fountain in a lively plaza",
    "podcaster pausing mid-sentence when a teacup clinks off-camera",
    "librarian asking for quiet while shelving heavy leather-bound books",
    "singer warming up on an empty theater stage under a single spotlight",
    "street food vendor calling customers over sizzling iron griddle",
    "grandfather telling a short story beside a crackling hearth",
    "photographer coaching a portrait subject in a breezy rooftop studio",
    "watch repairer inspecting gears through a brass loupe",
    "train conductor checking tickets inside a gently rocking carriage",
    "coach encouraging a sprinter beside an outdoor stadium track",
    "violinist speaking softly between acoustic phrases in a rehearsal room",
]

OCR_SURFACES = [
    "buzzing glass neon sign in a rainy storefront window",
    "hand-lettered matte black chalkboard menu outside a bakery",
    "weathered enamel street sign bolted to a brick corner",
    "clothbound hardcover book cover resting on an oak library table",
    "back of an athlete's woven cotton jersey during warm-up",
    "brass plaque riveted beside a historic stone archway",
    "split-flap departure board clacking inside a vaulted train terminal",
    "ceramic coffee mug rotated slowly on a wooden cafe counter",
    "painted wooden fishing boat transom bobbing at a quiet dock",
    "overhead highway gantry sign emerging through morning fog",
    "vintage theater marquee illuminated with warm incandescent bulbs",
    "kraft paper flour sack stacked inside a rustic stone mill",
    "glowing LED ticker display inside a dim electronics workshop",
    "embroidered canvas tote bag swinging gently on a commuter's shoulder",
    "printed broadsheet newspaper front page folded on a sunny bistro table",
    "glass apothecary jar label under warm shelf lighting",
    "screen-printed concert poster wheatpasted on damp concrete wall",
    "brass ship telegraph dial in a dimly lit bridge",
    "frosted glass office door backlit from a hallway",
    "painted metal mailbox beside a gravel country lane",
    "vinyl record sleeve propped against a spinning turntable",
    "painted timber trailhead signpost dusting with snow",
    "delivery van side panel rolling past wet cobblestones",
    "stamped leather luggage tag hanging from a vintage suitcase",
]

COMPOSITIONAL_OBJECTS = [
    "ceramic teacups, copper kettles, glass marbles, wooden blocks",
    "colored umbrellas, raincoats, leather satchels, bicycles",
    "brass bells, tuning forks, glass bottles, wooden mallets",
    "cats, golden retrievers, red squirrels, white pigeons",
    "apples, lemons, ceramic bowls, steel knives",
    "origami cranes, glass prisms, candles, brass candlesticks",
    "bowling pins, tennis balls, wooden crates, chalkboards",
    "lanterns, terracotta pots, watering cans, garden chairs",
    "violins, acoustic guitars, brass trumpets, snare drums",
    "toy trains, wooden boats, paper airplanes, spinning tops",
    "coffee mugs, hardcover books, eyeglasses, fountain pens",
    "painted stools, velvet cushions, brass lamps, framed mirrors",
]

POETIC_FLUFF_BANNED = (
    "symphony of", "tapestry of", "ethereal dance", "dances gracefully",
    "whispering secrets", "timeless elegance", "masterpiece of", "poetic beauty",
)


# ---------------------------------------------------------------------------
# Helpers: Text Normalization, Dedup, Unicode & Invariant Verification
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def normalize_for_dedup(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff ]+", "", s)
    return s.strip()


def char_ngrams(norm_text: str, n: int = 5) -> set[str]:
    tokens = norm_text.split()
    if len(tokens) >= n:
        return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
    # Fallback to character 4-grams for short strings or CJK
    compact = norm_text.replace(" ", "")
    k = min(4, max(2, len(compact)))
    return {compact[i : i + k] for i in range(max(1, len(compact) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def has_native_script(lang_code: str, text: str) -> bool:
    if lang_code == "zh":
        return bool(re.search(r"[\u4e00-\u9fff]", text))
    if lang_code == "ja":
        return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
    if lang_code == "ko":
        return bool(re.search(r"[\uac00-\ud7af]", text))
    if lang_code == "ru":
        return bool(re.search(r"[\u0400-\u04ff]", text))
    if lang_code == "ar":
        return bool(re.search(r"[\u0600-\u06ff]", text))
    # Latin-script languages: require at least 2 alphabetic words
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{2,}", text)) >= 2


def extract_control_tokens(text: str) -> list[str]:
    return sorted(set(CONTROL_TOKEN_RE.findall(text)))


def strip_code_fences(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def parse_json_array_loose(raw: str) -> list[Any]:
    """Robustly parse a JSON array returned by an LLM."""
    s = strip_code_fences(raw)
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    return v
    except json.JSONDecodeError:
        pass
    # Extract outermost [...] span
    start = s.find("[")
    end = s.rfind("]")
    if start != -1 and end != -1 and end > start:
        snippet = s[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    return []


def clean_prompt_text(text: str) -> str:
    s = str(text).strip()
    # Remove accidental leading bullet/numbering like "1. " or "- "
    s = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", s)
    # Collapse excessive blank lines while preserving intentional field newlines
    s = re.sub(r"\r\n?", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def validate_candidate(
    bucket: str,
    subbucket: str,
    lang_code: str,
    item: Any,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Validate one generated candidate against bucket-specific invariants."""
    if bucket == "subtext_reasoning":
        if not isinstance(item, dict):
            return False, None, "not_dict"
        raw = clean_prompt_text(item.get("prompt_raw", ""))
        raw_struct = item.get("prompt_structured", "")
        if isinstance(raw_struct, dict) and "integrated_multimodal_description" in raw_struct:
            imd = str(raw_struct.get("integrated_multimodal_description", "")).strip()
            if "overall_soundscape:" in imd.lower():
                structured = clean_prompt_text(imd)
            else:
                imd = re.sub(r"^integrated_multimodal_description:\s*", "", imd, flags=re.I)
                snd = re.sub(r"^overall_soundscape:\s*", "", str(raw_struct.get("overall_soundscape", "")).strip(), flags=re.I)
                mus = re.sub(r"^non_diegetic_music:\s*", "", str(raw_struct.get("non_diegetic_music", "None.")).strip(), flags=re.I) or "None."
                structured = clean_prompt_text(
                    f"integrated_multimodal_description: {imd}\n"
                    f"overall_soundscape: {snd}\n"
                    f"non_diegetic_music: {mus}"
                )
        else:
            structured = clean_prompt_text(raw_struct)
        if not raw or not structured:
            return False, None, "empty_pair"
        wc_raw = word_count(raw)
        wc_struct = word_count(structured)
        if not (6 <= wc_raw <= 25):
            return False, None, f"raw_wc_{wc_raw}"
        if "integrated_multimodal_description" in raw.lower():
            return False, None, "raw_has_header"
        if not (45 <= wc_struct <= 250):
            return False, None, f"struct_wc_{wc_struct}"
        low_s = structured.lower()
        if (
            low_s.count("integrated_multimodal_description:") != 1
            or low_s.count("overall_soundscape:") != 1
        ):
            return False, None, "struct_bad_fields"
        if any(phrase in low_s for phrase in POETIC_FLUFF_BANNED):
            return False, None, "poetic_fluff"
        if normalize_for_dedup(raw) == normalize_for_dedup(structured):
            return False, None, "identical_pair"
        return True, {
            "prompt": raw,
            "prompt_raw": raw,
            "prompt_structured": structured,
            "control_tokens": extract_control_tokens(structured),
            "word_count": wc_raw,
            "structured_word_count": wc_struct,
        }, "ok"

    # All other buckets expect a string (or dict with "prompt" / 3-field H3 keys)
    if isinstance(item, dict):
        if "integrated_multimodal_description" in item:
            imd = str(item.get("integrated_multimodal_description", "")).strip()
            if "overall_soundscape:" in imd.lower() and "non_diegetic_music:" in imd.lower():
                text = clean_prompt_text(imd)
            else:
                imd = re.sub(r"^integrated_multimodal_description:\s*", "", imd, flags=re.I)
                snd = re.sub(r"^overall_soundscape:\s*", "", str(item.get("overall_soundscape", "")).strip(), flags=re.I)
                mus = re.sub(r"^non_diegetic_music:\s*", "", str(item.get("non_diegetic_music", "None.")).strip(), flags=re.I) or "None."
                text = clean_prompt_text(
                    f"integrated_multimodal_description: {imd}\n"
                    f"overall_soundscape: {snd}\n"
                    f"non_diegetic_music: {mus}"
                )
        else:
            text = clean_prompt_text(item.get("prompt", ""))
    elif isinstance(item, str):
        text = clean_prompt_text(item)
    else:
        return False, None, "bad_type"

    if not text:
        return False, None, "empty"
    low = text.lower()
    if low.startswith(("here are", "sure,", "certainly", "below are")):
        return False, None, "preamble"

    wc = word_count(text)
    tokens = extract_control_tokens(text)

    if bucket == "cinematic_h3":
        required_fields = (
            "integrated_multimodal_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        )
        if not all(low.count(f) == 1 for f in required_fields):
            return False, None, "bad_3fields"
        if not (25 <= wc <= 200):
            return False, None, f"cinematic_wc_{wc}"
        return True, {
            "prompt": text,
            "prompt_raw": text,
            "prompt_structured": None,
            "control_tokens": tokens,
            "word_count": wc,
        }, "ok"

    if bucket == "dialogue_multilingual":
        if not (14 <= wc <= 185):
            return False, None, f"dialogue_wc_{wc}"
        if re.search(r"</?S\d+>", text):
            return False, None, "xml_speaker_tag"
        # Check control token requirements per subbucket
        if subbucket == "dialogue_single_or_dual":
            m = re.findall(r"<d>(.*?)</d>", text, flags=re.DOTALL)
            if not m:
                return False, None, "missing_d_tags"
            inner = " ".join(m).strip()
            if len(inner) < 4 or not has_native_script(lang_code, inner):
                return False, None, f"bad_script_{lang_code}"
        elif subbucket == "dialogue_cutoff":
            m = re.findall(r"<d>(.*?)</d>", text, flags=re.DOTALL)
            if not m or "<|cutoff|>" not in text:
                return False, None, "missing_cutoff_or_d"
            inner = " ".join(m).replace("<|cutoff|>", "").strip()
            if len(inner) < 4 or not has_native_script(lang_code, inner):
                return False, None, f"bad_cutoff_script_{lang_code}"
        elif subbucket == "sung_lyrics":
            m = re.findall(r"<\|lyrics_start\|>(.*?)<\|lyrics_end\|>", text, flags=re.DOTALL)
            if not m:
                return False, None, "missing_lyrics_tags"
            inner = " ".join(m).strip()
            if len(inner) < 4 or not has_native_script(lang_code, inner):
                return False, None, f"bad_lyrics_script_{lang_code}"
        elif subbucket == "caption_and_speech":
            mc = re.findall(r"<\|caption_start\|>(.*?)<\|caption_end\|>", text, flags=re.DOTALL)
            if not mc:
                return False, None, "missing_caption_tags"
            inner_c = " ".join(mc).strip()
            if len(inner_c) < 3 or not has_native_script(lang_code, inner_c):
                return False, None, f"bad_caption_script_{lang_code}"
        else:
            return False, None, f"unknown_subbucket_{subbucket}"

        return True, {
            "prompt": text,
            "prompt_raw": text,
            "prompt_structured": None,
            "control_tokens": tokens,
            "word_count": wc,
        }, "ok"

    if bucket == "compositional":
        if not (14 <= wc <= 155):
            return False, None, f"comp_wc_{wc}"
        if subbucket == "counting":
            if not re.search(r"\b(two|three|four|five|six|2|3|4|5|6)\b", low):
                return False, None, "missing_count"
        elif subbucket == "spatial":
            if not re.search(
                r"\b(left|right|above|below|behind|in front|between|underneath|beside|top|bottom)\b",
                low,
            ):
                return False, None, "missing_spatial"
        elif subbucket == "attribute_binding":
            colors = re.findall(
                r"\b(red|blue|green|yellow|purple|orange|white|black|crimson|cobalt|emerald|amber|violet|silver|gold|pink|teal|turquoise|indigo|scarlet|ivory|brass|copper)\b",
                low,
            )
            if len(set(colors)) < 2:
                return False, None, "need_2_colors"
        elif subbucket == "temporal_negation":
            has_temp = bool(re.search(r"\b(first|then|before|after|finally|next|followed by)\b", low))
            has_neg = bool(re.search(r"\b(no |not |without|never|motionless|completely still|empty of|zero)\b", low))
            if not (has_temp or has_neg):
                return False, None, "missing_temporal_or_negation"
        return True, {
            "prompt": text,
            "prompt_raw": text,
            "prompt_structured": None,
            "control_tokens": tokens,
            "word_count": wc,
        }, "ok"

    if bucket in ("ocr_and_short", "quoted_ocr", "short_edge_case"):
        if subbucket == "quoted_ocr":
            if not (12 <= wc <= 145):
                return False, None, f"ocr_wc_{wc}"
            quoted = re.findall(r'"([^"\n]{2,55})"', text)
            if not quoted:
                return False, None, "missing_quoted_text"
            if "<d>" in text:
                return False, None, "ocr_has_dialogue_tag"
            return True, {
                "prompt": text,
                "prompt_raw": text,
                "prompt_structured": None,
                "control_tokens": tokens,
                "word_count": wc,
                "quoted_strings": quoted,
            }, "ok"
        if subbucket == "ultra_short":
            if not (3 <= wc <= 10):
                return False, None, f"short_wc_{wc}"
            if "\n" in text or "integrated_multimodal_description" in low:
                return False, None, "short_has_multiline"
            return True, {
                "prompt": text,
                "prompt_raw": text,
                "prompt_structured": None,
                "control_tokens": tokens,
                "word_count": wc,
            }, "ok"
        if subbucket == "edge_case":
            if not (3 <= wc <= 35):
                return False, None, f"edge_wc_{wc}"
            return True, {
                "prompt": text,
                "prompt_raw": text,
                "prompt_structured": None,
                "control_tokens": tokens,
                "word_count": wc,
            }, "ok"

    return False, None, f"unhandled_{bucket}_{subbucket}"


# ---------------------------------------------------------------------------
# Global Thread-Safe Deduplicator Across All Splits
# ---------------------------------------------------------------------------

class GlobalDeduplicator:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._exact: set[str] = set()
        self._short_prefixes: set[str] = set()
        # Keep n-gram sets grouped by bucket for fast near-duplicate check
        self._bucket_ngrams: dict[str, list[tuple[str, set[str]]]] = {}

    def register_existing(self, rec: dict[str, Any]) -> None:
        norm = normalize_for_dedup(rec["prompt"])
        ng = char_ngrams(norm)
        bkey = rec["bucket"]
        with self._lock:
            self._exact.add(norm)
            if rec.get("subbucket") in ("ultra_short", "edge_case") or bkey == "subtext_reasoning":
                pref = " ".join(norm.split()[:5])
                if pref:
                    self._short_prefixes.add(pref)
            self._bucket_ngrams.setdefault(bkey, []).append((rec["split"], ng))

    def try_accept(
        self,
        split: str,
        bucket: str,
        subbucket: str,
        prompt_text: str,
    ) -> bool:
        norm = normalize_for_dedup(prompt_text)
        if not norm:
            return False
        ng = char_ngrams(norm)
        pref = " ".join(norm.split()[:5])
        with self._lock:
            if norm in self._exact:
                return False
            if subbucket in ("ultra_short", "edge_case") or bucket == "subtext_reasoning":
                if pref and pref in self._short_prefixes:
                    return False
            # Near-duplicate check: stricter across splits (0.55) than within split (0.72)
            for existing_split, existing_ng in self._bucket_ngrams.get(bucket, []):
                thresh = 0.55 if existing_split != split else 0.72
                if jaccard(ng, existing_ng) >= thresh:
                    return False
            self._exact.add(norm)
            if subbucket in ("ultra_short", "edge_case") or bucket == "subtext_reasoning":
                if pref:
                    self._short_prefixes.add(pref)
            self._bucket_ngrams.setdefault(bucket, []).append((split, ng))
            return True


# ---------------------------------------------------------------------------
# LLM Client (OpenAI-compatible /v1/chat/completions, pure stdlib)
# ---------------------------------------------------------------------------

class Qwen4Client:
    def __init__(
        self,
        api_url: str,
        model: str,
        temperature: float = 0.85,
        timeout_s: int = 180,
    ) -> None:
        self.api_url = api_url
        self.model = model
        self.temperature = temperature
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self.total_calls = 0
        self.total_completion_tokens = 0
        self.total_errors = 0

    def generate_json_list(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1800,
        temperature: float | None = None,
        retries: int = 3,
    ) -> list[Any]:
        payload_dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": 0.92,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        body = json.dumps(payload_dict).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(
                self.api_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"] or ""
                comp_toks = int(data.get("usage", {}).get("completion_tokens", 0))
                with self._lock:
                    self.total_calls += 1
                    self.total_completion_tokens += comp_toks
                parsed = parse_json_array_loose(content)
                if parsed:
                    return parsed
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as exc:
                last_err = exc
                with self._lock:
                    self.total_errors += 1
                time.sleep(1.0 + attempt * 1.5)
        if last_err is not None:
            print(f"[warn] API batch failed after {retries} retries: {last_err}", file=sys.stderr)
        return []


# ---------------------------------------------------------------------------
# Prompt Templates per Bucket
# ---------------------------------------------------------------------------

SYSTEM_JSON_ONLY = (
    "You are an expert audio-video dataset author creating calibration and benchmark prompts "
    "for MiniMax-H3, a joint 24fps video + 32kHz stereo audio diffusion transformer. "
    "Return ONLY a valid raw JSON array with zero markdown commentary outside the JSON. "
    "Never repeat phrasing across items. Use concrete physical, spatial, visual, and acoustic details."
)


def build_batch_prompt(
    split: str,
    bucket: str,
    subbucket: str,
    lang_code: str,
    batch_size: int,
    rng: random.Random,
    assigned_seeds: list[str],
) -> tuple[str, int]:
    """Return (user_prompt, max_tokens) for a specific bucket/subbucket batch."""
    seed_block = "\n".join(f"- Seed {i+1}: {s}" for i, s in enumerate(assigned_seeds))

    if bucket == "cinematic_h3":
        length_target = rng.choice([
            "45-75 words (1-2 crisp sentences per field)",
            "75-115 words (2 concise sentences per field)",
            "105-145 words (2-3 crisp sentences per field)",
        ])
        user_prompt = (
            f"Generate a JSON array of {batch_size} completely distinct MiniMax-H3 cinematic audio-video prompts "
            f"(one per seed below). Each element MUST be a single string formatted with EXACTLY these three newline-separated fields:\n"
            f"integrated_multimodal_description: <camera framing & movement, lighting, concrete subjects, physics/motion, optional [Shot 1]/[Shot 2] timing>\n"
            f"overall_soundscape: <concrete synchronized diegetic Foley, room tone, stereo audio events>\n"
            f"non_diegetic_music: <concrete score instrumentation/tempo matching the seed, OR 'None.' ONLY if the seed says None>\n\n"
            f"Concise format example (~78 words total — match this density, DO NOT copy content):\n"
            f'"integrated_multimodal_description: Slow dolly-in across a dimly lit Kyoto workshop at dusk. Warm tungsten light hits a potter\'s hands raising wet stoneware clay on a spinning wheel while water beads off the rim.\\n'
            f'overall_soundscape: Steady low wheel hum, slick rhythmic squelch of wet clay shaping, and faint rain tapping paper shoji screens.\\n'
            f'non_diegetic_music: Soft solo Japanese koto notes played at a slow, contemplative tempo."\n\n'
            f"STRICT RULES:\n"
            f"- Total word count per string MUST be {length_target}, and STRICTLY between 30 and 180 words (NEVER exceed 185 words!).\n"
            f"- Vary visual styles (realistic cinema, macro nature, documentary, stylized 3D, 16mm film) and acoustic spaces.\n"
            f"- No <d> dialogue tags here; focus on visual physics, camera work, soundscape, and score.\n"
            f"- Output ONLY a raw JSON array of {batch_size} strings.\n\n"
            f"Use these unique scene seeds:\n{seed_block}"
        )
        return user_prompt, max(1400, batch_size * 260)

    if bucket == "dialogue_multilingual":
        lang = LANG_BY_CODE[lang_code]
        lang_name = lang["name"]
        script_hint = lang["script_hint"]
        if subbucket == "dialogue_single_or_dual":
            mode_spec = (
                f"Each prompt MUST depict 1 or 2 visible on-screen speakers (labeled (S1) or (S1) and (S2)) "
                f"with explicit lip-sync/facial expression, concrete background Foley, and spoken dialogue wrapped in "
                f"EXACT control tokens: <d>[{lang_name}] ...spoken line in {script_hint}...</d>. "
                f"Mix single-speaker and two-speaker exchanges. Include natural room/outdoor acoustics."
            )
            example = (
                f"Medium close-up in a sunlit cafe; steam curls from an espresso machine. "
                f"The barista (S1) smiles and says warmly, <d>[{lang_name}] <authentic {lang_name} sentence here></d> "
                f"Ceramic cups clink softly against a gentle café murmur."
            )
        elif subbucket == "dialogue_cutoff":
            mode_spec = (
                f"Each prompt MUST depict an on-screen speaker (S1) whose spoken line in {script_hint} is abruptly "
                f"interrupted mid-sentence by an unexpected sound, event, or second speaker (S2), using EXACT control tokens: "
                f"<d>[{lang_name}] ...partial sentence in {script_hint}<|cutoff|></d>. "
                f"Describe both the visual reaction and the exact interrupting sound."
            )
            example = (
                f"Handheld medium shot inside a noisy kitchen. The sous-chef (S1) begins warning, "
                f"<d>[{lang_name}] <abruptly cut-off {lang_name} phrase><|cutoff|></d> "
                f"as a heavy copper pan clatters loudly onto the tiled floor behind him."
            )
        elif subbucket == "sung_lyrics":
            mode_spec = (
                f"Each prompt MUST depict a live vocal performance (street singer, choir, stage vocalist, acoustic solo) "
                f"singing in {script_hint}, wrapping the sung lyrics in EXACT control tokens: "
                f"<|lyrics_start|>...sung lines in {script_hint}...<|lyrics_end|>. "
                f"Specify vocal timbre, accompaniment instruments, camera movement, and acoustic reverb."
            )
            example = (
                f"Warm dusk tracking shot of an acoustic guitarist singing beneath brick arches, voice clear and resonant: "
                f"<|lyrics_start|><authentic {lang_name} sung lyric line><|lyrics_end|> "
                f"Nylon guitar chords echo softly off wet cobblestones."
            )
        else:  # caption_and_speech
            mode_spec = (
                f"Each prompt MUST depict an on-screen scene with synchronized on-screen subtitles/captions wrapped in "
                f"EXACT control tokens <|caption_start|>...caption text in {script_hint}...<|caption_end|>, "
                f"paired with matching spoken dialogue <d>[{lang_name}] ...spoken words in {script_hint}...</d> "
                f"from speaker (S1), plus camera framing and ambient sound."
            )
            example = (
                f"Close-up of a science presenter (S1) holding a glowing prism in a quiet lab, saying clearly, "
                f"<d>[{lang_name}] <authentic {lang_name} sentence></d> while crisp white subtitles appear at the lower frame: "
                f"<|caption_start|><matching {lang_name} caption><|caption_end|> Faint lab ventilation hums softly."
            )

        user_prompt = (
            f"Generate a JSON array of {batch_size} completely distinct MiniMax-H3 multilingual audio-video prompts "
            f"for target language: {lang_name} ({script_hint}).\n\n"
            f"Control Token & Format Requirement:\n{mode_spec}\n\n"
            f"Structure reference (DO NOT copy content, write fresh scenes in {lang_name}):\n{example}\n\n"
            f"Rules:\n"
            f"- Every string MUST be 24-75 words total (crisp English scene framing with authentic {script_hint} strictly inside the control tokens).\n"
            f"- Put speaker labels (S1) or (S2) ONLY in parentheses OUTSIDE <d>...</d>; NEVER write <S1> or any XML tags inside <d>...</d>.\n"
            f"- CRITICAL: The text inside <d>...</d>, <|lyrics_start|>...<|lyrics_end|>, and <|caption_start|>...<|caption_end|> "
            f"MUST be genuine, grammatical {lang_name} written in native {script_hint} (NEVER transliterated into Latin for ZH/JA/KO/RU/AR!).\n"
            f"- Include the exact token delimiters verbatim.\n"
            f"- Output ONLY a JSON array of {batch_size} strings.\n\n"
            f"Unique scenario seeds:\n{seed_block}"
        )
        return user_prompt, max(900, batch_size * 200)

    if bucket == "subtext_reasoning":
        user_prompt = (
            f"Generate a JSON array of {batch_size} objects for an implicit-physics / world-knowledge audio-video reasoning dataset. "
            f"Each object MUST have EXACTLY two keys:\n"
            f'  "prompt_raw": a terse, natural user prompt of 6 to 22 words whose visual and acoustic consequences are IMPLICIT (keep every concrete action from the seed, do NOT explain the physical outcome).\n'
            f'  "prompt_structured": a dense, high-GPG/ED (Grounded Perplexity Gain / Effective Detailness) structured audiovisual specification of 65 to 125 words formatted cleanly as:\n'
            f"integrated_multimodal_description: <explicit concrete entities, materials, implied initial visual state from world knowledge, steady camera framing, spatial layout, and exact step-by-step physical state transitions>\n"
            f"overall_soundscape: <exact timed diegetic acoustic/Foley consequences — e.g., vacuum silence, Doppler pitch drop, brittle shatter, sizzling steam hiss, resonant tone difference>\n"
            f"non_diegetic_music: None.\n\n"
            f"CRITICAL QUALITY RULES:\n"
            f"- ZERO literary fluff, ZERO purple prose, ZERO clichés (never write 'symphony of', 'tapestry', 'dances gracefully', 'ethereal').\n"
            f"- Every word in prompt_structured must specify observable visual geometry, material physics, timing, or exact sound.\n"
            f"- Be physically accurate (e.g., in vacuum, bowling ball and feather accelerate identically and produce zero airborne sound; in winter, a cherry tree has bare dark snow-dusted branches with NO pink blossoms!).\n"
            f"- Output ONLY a JSON array of {batch_size} objects.\n\n"
            f"Build one unique pair per topic seed below:\n{seed_block}"
        )
        return user_prompt, max(2400, batch_size * 480)

    if bucket == "compositional":
        if subbucket == "counting":
            sub_spec = (
                "EXACT COUNTING (counts between 2 and 6): Specify exact integer counts (e.g., 'three', 'four', 'five', 'six') "
                "of distinct objects, animals, or people performing sequential or countable visual+audio actions "
                "(e.g., four glass marbles dropping one by one, three red umbrellas opening in sequence)."
            )
        elif subbucket == "spatial":
            sub_spec = (
                "EXACT SPATIAL RELATIONS & STEREO AUDIO: Explicitly anchor objects using clear spatial relations "
                "(on the left, on the right, directly above, directly below, behind, in front of, between) "
                "and align directional stereo sound cues (sound emerging from left vs right side of frame)."
            )
        elif subbucket == "attribute_binding":
            sub_spec = (
                "CONTRASTING ATTRIBUTE BINDING (color/material swaps): Place 2 to 4 distinct objects or characters "
                "in the same frame with explicitly swapped or strongly contrasting colors and materials "
                "(e.g., a crimson velvet cube beside a cobalt steel sphere; a person in a yellow coat carrying a green bag next to someone in a green coat carrying a yellow bag) "
                "with distinct material-accurate acoustic cues."
            )
        else:  # temporal_negation
            sub_spec = (
                "EXPLICIT TEMPORAL ORDERING & STRICT NEGATION: Describe a strict chronological sequence "
                "('First ..., then ..., finally ...') paired with an explicit physical or acoustic negation "
                "('with no rain', 'without any background music', 'while the glass bowl on the right remains completely motionless')."
            )
        user_prompt = (
            f"Generate a JSON array of {batch_size} completely distinct compositional audio-video prompts "
            f"(each 24-65 words, concrete camera framing + visual composition + synchronized diegetic sound).\n\n"
            f"Focus requirement:\n{sub_spec}\n\n"
            f"Rules:\n"
            f"- Keep descriptions concrete, verifiable, and unambiguous.\n"
            f"- Output ONLY a JSON array of {batch_size} strings.\n\n"
            f"Unique compositional seeds:\n{seed_block}"
        )
        return user_prompt, max(600, batch_size * 130)

    if subbucket == "quoted_ocr":
        user_prompt = (
            f"Generate a JSON array of {batch_size} completely distinct audio-video prompts featuring explicit QUOTED ON-SCREEN TEXT (OCR). "
            f"Each prompt MUST:\n"
            f"- Be 22-60 words describing camera framing, lighting, material surface, legible typography, slight natural motion, and concrete ambient audio.\n"
            f'- Include exact visible on-screen text inside double quotes "...", e.g. "OPEN 24 HOURS", "FRESH SOURDOUGH", "PLATFORM 4B", "SOLAR ECLIPSE 1998" (between 2 and 35 characters inside quotes, varied realistic phrases/numbers/dates).\n'
            f"- Do NOT use <d> dialogue tags; this is visible printed/neon/digital/chalk text only.\n"
            f"- Output ONLY a JSON array of {batch_size} strings.\n\n"
            f"Use one unique surface seed per prompt:\n{seed_block}"
        )
        return user_prompt, max(600, batch_size * 125)

    if subbucket == "ultra_short":
        user_prompt = (
            f"Generate a JSON array of {batch_size} completely distinct ULTRA-SHORT audio-video prompts.\n"
            f"STRICT RULES:\n"
            f"- EVERY prompt MUST be strictly between 3 and 10 words long (count carefully!).\n"
            f"- Single sentence or vivid noun-verb phrase evoking both visual motion and natural sound.\n"
            f"- NO newlines, NO labels, NO quotes unless natural.\n"
            f"- Maximize diversity across nature, food, machines, animals, weather, instruments, and everyday actions.\n"
            f"- Output ONLY a JSON array of {batch_size} strings.\n\n"
            f"Inspiration cues:\n{seed_block}"
        )
        return user_prompt, max(350, batch_size * 45)

    # edge_case (eval_120 short_edge_case subset)
    user_prompt = (
        f"Generate a JSON array of {batch_size} distinct edge-case audio-video benchmark prompts testing extreme brevity, "
        f"pure silence/stillness, abrupt audio-visual cuts, unusual punctuation/numbers, and whisper-quiet ASMR micro-events. "
        f"Keep each prompt between 4 and 25 words on a single line. "
        f"Output ONLY a JSON array of {batch_size} strings.\n\n"
        f"Edge-case themes:\n{seed_block}"
    )
    return user_prompt, max(400, batch_size * 70)


# ---------------------------------------------------------------------------
# Seed Construction Helpers (Split-Disjoint)
# ---------------------------------------------------------------------------

def make_seeds_for_task(
    split: str,
    bucket: str,
    subbucket: str,
    lang_code: str,
    count: int,
    rng: random.Random,
    seed_cursor: dict[str, int],
) -> list[str]:
    key = f"{split}:{bucket}:{subbucket}:{lang_code}"
    idx0 = seed_cursor.get(key, 0)
    seed_cursor[key] = idx0 + count

    if bucket == "cinematic_h3":
        if split == "eval":
            pool = EVAL_CINEMATIC_SEEDS
            return [
                f"{pool[(idx0 + i) % len(pool)]} | music: {TRAIN_MUSIC_STYLES[(idx0 + i) % len(TRAIN_MUSIC_STYLES)]}"
                for i in range(count)
            ]
        if split == "probe":
            pool = PROBE_CINEMATIC_SEEDS
            out = []
            for i in range(count):
                base = pool[(idx0 + i) % len(pool)]
                cam = TRAIN_CAMERAS[(idx0 + i * 3) % len(TRAIN_CAMERAS)]
                mus = TRAIN_MUSIC_STYLES[(idx0 + i * 5) % len(TRAIN_MUSIC_STYLES)]
                out.append(f"{base} | camera: {cam} | music: {mus}")
            return out
        out = []
        for i in range(count):
            env = rng.choice(TRAIN_ENVIRONMENTS)
            cam = rng.choice(TRAIN_CAMERAS)
            lit = rng.choice(TRAIN_LIGHTING)
            act = rng.choice(TRAIN_SUBJECT_ACTIONS)
            mus = rng.choice(TRAIN_MUSIC_STYLES)
            out.append(f"Setting: {env}; action: {act}; lighting: {lit}; camera: {cam}; music: {mus}")
        return out

    if bucket == "subtext_reasoning":
        if split == "eval":
            pool = EVAL_SUBTEXT_TOPICS
            return [
                f"Core phenomenon (keep prompt_raw concise & faithful): {pool[(idx0 + i) % len(pool)]}"
                for i in range(count)
            ]
        if split == "probe":
            pool = PROBE_SUBTEXT_TOPICS
            return [
                f"Core phenomenon (keep prompt_raw concise & faithful): {pool[(idx0 + i) % len(pool)]}"
                for i in range(count)
            ]
        out = []
        for i in range(count):
            cat = TRAIN_SUBTEXT_CATEGORIES[(idx0 + i) % len(TRAIN_SUBTEXT_CATEGORIES)]
            env = rng.choice(TRAIN_ENVIRONMENTS)
            out.append(f"Domain: {cat}; concrete setting hint: {env}; invent a completely fresh physical/causal interaction #{idx0+i+1}")
        return out

    if bucket == "dialogue_multilingual":
        out = []
        for i in range(count):
            scen = DIALOGUE_SCENARIOS[(idx0 + i * 5 + hash(lang_code)) % len(DIALOGUE_SCENARIOS)]
            lit = rng.choice(TRAIN_LIGHTING)
            out.append(f"Scenario ({split}/{lang_code}/{subbucket} #{idx0+i+1}): {scen}; atmosphere: {lit}")
        return out

    if bucket == "compositional":
        out = []
        for i in range(count):
            objs = COMPOSITIONAL_OBJECTS[(idx0 + i * 3) % len(COMPOSITIONAL_OBJECTS)]
            env = rng.choice(TRAIN_ENVIRONMENTS)
            out.append(f"Objects palette: {objs}; location: {env}; variation #{idx0+i+1}")
        return out

    if subbucket == "quoted_ocr":
        out = []
        for i in range(count):
            surf = OCR_SURFACES[(idx0 + i * 3 + (0 if split == "eval" else 7 if split == "probe" else 13)) % len(OCR_SURFACES)]
            lit = rng.choice(TRAIN_LIGHTING)
            out.append(f"Surface: {surf}; lighting: {lit}; unique text concept #{idx0+i+1}")
        return out

    if subbucket == "ultra_short":
        cues = [
            "weather & water", "cooking & fire", "animals & birds", "musical instruments",
            "trains & vehicles", "craft tools & glass", "city night & neon", "forest & wind",
            "ocean waves & ice", "everyday household Foley", "sports & motion", "clocks & machines",
        ]
        return [
            f"{cues[(idx0 + i) % len(cues)]} micro-scene in {rng.choice(TRAIN_ENVIRONMENTS)} (#{idx0+i+1})"
            for i in range(count)
        ]

    edge_themes = [
        "complete acoustic silence in a snowy pine clearing with one falling flake",
        "abrupt hard cut from deafening waterfall roar to silent library interior",
        "whisper-quiet ASMR brush stroke over crisp dry parchment paper",
        "numerical countdown 3, 2, 1! on a dark vintage studio slate with a sharp clapperboard snap",
        "sudden glass shatter in pitch-black room illuminated by a single lightning flash",
    ]
    return [edge_themes[(idx0 + i) % len(edge_themes)] for i in range(count)]


# ---------------------------------------------------------------------------
# Exact Split Quotas Specification
# ---------------------------------------------------------------------------

@dataclass
class QuotaSpec:
    split: str
    bucket: str
    subbucket: str
    language: str
    target: int
    batch_size: int


def build_split_quotas(smoke_test: bool = False) -> dict[str, list[QuotaSpec]]:
    if smoke_test:
        return {
            "eval": [
                QuotaSpec("eval", "cinematic_h3", "vbench_cinematic", "en", 2, 2),
                QuotaSpec("eval", "compositional", "counting", "en", 2, 2),
                QuotaSpec("eval", "dialogue_multilingual", "dialogue_single_or_dual", "ja", 2, 2),
                QuotaSpec("eval", "dialogue_multilingual", "dialogue_cutoff", "ar", 1, 2),
                QuotaSpec("eval", "quoted_ocr", "quoted_ocr", "en", 2, 2),
                QuotaSpec("eval", "subtext_reasoning", "implicit_physics", "en", 2, 2),
                QuotaSpec("eval", "short_edge_case", "ultra_short", "en", 2, 2),
            ],
            "probe": [
                QuotaSpec("probe", "cinematic_h3", "probe_cinematic", "en", 2, 2),
                QuotaSpec("probe", "dialogue_multilingual", "sung_lyrics", "zh", 1, 2),
                QuotaSpec("probe", "dialogue_multilingual", "caption_and_speech", "ru", 1, 2),
                QuotaSpec("probe", "subtext_reasoning", "implicit_physics", "en", 2, 2),
            ],
            "train": [
                QuotaSpec("train", "cinematic_h3", "cinematic_t2va", "en", 2, 2),
                QuotaSpec("train", "ocr_and_short", "ultra_short", "en", 2, 2),
            ],
        }

    # --- 1. eval_120.jsonl (exact N = 120) ---
    eval_q: list[QuotaSpec] = [
        QuotaSpec("eval", "cinematic_h3", "vbench_cinematic", "en", 30, 5),
        QuotaSpec("eval", "compositional", "counting", "en", 5, 5),
        QuotaSpec("eval", "compositional", "spatial", "en", 5, 5),
        QuotaSpec("eval", "compositional", "attribute_binding", "en", 5, 5),
        QuotaSpec("eval", "compositional", "temporal_negation", "en", 5, 5),
        QuotaSpec("eval", "quoted_ocr", "quoted_ocr", "en", 15, 5),
        QuotaSpec("eval", "subtext_reasoning", "implicit_physics", "en", 20, 4),
        QuotaSpec("eval", "short_edge_case", "ultra_short", "en", 10, 10),
        QuotaSpec("eval", "short_edge_case", "edge_case", "en", 5, 5),
    ]
    # 20 multilingual dialogue prompts covering ALL 11 languages + all 4 control token modes
    eval_dialogue_plan = [
        ("en", "dialogue_single_or_dual", 2),
        ("zh", "dialogue_single_or_dual", 1), ("zh", "dialogue_cutoff", 1),
        ("es", "dialogue_single_or_dual", 1), ("es", "sung_lyrics", 1),
        ("fr", "dialogue_single_or_dual", 1), ("fr", "caption_and_speech", 1),
        ("de", "dialogue_single_or_dual", 1), ("de", "dialogue_cutoff", 1),
        ("ja", "dialogue_single_or_dual", 1), ("ja", "sung_lyrics", 1),
        ("ko", "dialogue_single_or_dual", 1), ("ko", "caption_and_speech", 1),
        ("ru", "dialogue_single_or_dual", 1), ("ru", "dialogue_cutoff", 1),
        ("ar", "dialogue_single_or_dual", 1), ("ar", "caption_and_speech", 1),
        ("it", "sung_lyrics", 1),
        ("pt", "dialogue_single_or_dual", 1),
    ]
    for code, sub, n in eval_dialogue_plan:
        eval_q.append(QuotaSpec("eval", "dialogue_multilingual", sub, code, n, max(2, n)))
    assert sum(q.target for q in eval_q) == 120

    # --- 2. probe_256.jsonl (exact N = 256) ---
    probe_q: list[QuotaSpec] = [
        QuotaSpec("probe", "cinematic_h3", "probe_cinematic", "en", 52, 8),
        QuotaSpec("probe", "subtext_reasoning", "implicit_physics", "en", 46, 4),
        QuotaSpec("probe", "compositional", "counting", "en", 12, 6),
        QuotaSpec("probe", "compositional", "spatial", "en", 12, 6),
        QuotaSpec("probe", "compositional", "attribute_binding", "en", 11, 6),
        QuotaSpec("probe", "compositional", "temporal_negation", "en", 11, 6),
        QuotaSpec("probe", "ocr_and_short", "quoted_ocr", "en", 23, 8),
        QuotaSpec("probe", "ocr_and_short", "ultra_short", "en", 23, 14),
    ]
    # Exactly 6 per language x 11 languages = 66, covering all 4 control token modes in EVERY language!
    for lang in LANGUAGES:
        c = lang["code"]
        probe_q.extend([
            QuotaSpec("probe", "dialogue_multilingual", "dialogue_single_or_dual", c, 3, 4),
            QuotaSpec("probe", "dialogue_multilingual", "dialogue_cutoff", c, 1, 2),
            QuotaSpec("probe", "dialogue_multilingual", "sung_lyrics", c, 1, 2),
            QuotaSpec("probe", "dialogue_multilingual", "caption_and_speech", c, 1, 2),
        ])
    assert sum(q.target for q in probe_q) == 256

    # --- 3. train_prompts.jsonl (exact N = 2,048) ---
    train_q: list[QuotaSpec] = [
        QuotaSpec("train", "cinematic_h3", "cinematic_t2va", "en", 615, 8),
        QuotaSpec("train", "subtext_reasoning", "implicit_physics", "en", 410, 4),
        QuotaSpec("train", "compositional", "counting", "en", 77, 8),
        QuotaSpec("train", "compositional", "spatial", "en", 77, 8),
        QuotaSpec("train", "compositional", "attribute_binding", "en", 77, 8),
        QuotaSpec("train", "compositional", "temporal_negation", "en", 76, 8),
        QuotaSpec("train", "ocr_and_short", "quoted_ocr", "en", 102, 8),
        QuotaSpec("train", "ocr_and_short", "ultra_short", "en", 102, 16),
    ]
    # 512 multilingual dialogue prompts evenly balanced across 11 languages (6x47 + 5x46 = 512)
    for idx, lang in enumerate(LANGUAGES):
        c = lang["code"]
        total_lang = 47 if idx < 6 else 46
        n_cut = 7
        n_lyr = 7
        n_cap = 7 if idx >= 6 else 8
        n_dlg = total_lang - n_cut - n_lyr - n_cap  # 25 for all 11 languages!
        train_q.extend([
            QuotaSpec("train", "dialogue_multilingual", "dialogue_single_or_dual", c, n_dlg, 9),
            QuotaSpec("train", "dialogue_multilingual", "dialogue_cutoff", c, n_cut, 8),
            QuotaSpec("train", "dialogue_multilingual", "sung_lyrics", c, n_lyr, 8),
            QuotaSpec("train", "dialogue_multilingual", "caption_and_speech", c, n_cap, 8),
        ])
    assert sum(q.target for q in train_q) == 2048

    return {"eval": eval_q, "probe": probe_q, "train": train_q}


# ---------------------------------------------------------------------------
# Concurrent Split Generator with Checkpointing
# ---------------------------------------------------------------------------

def generate_split(
    split_name: str,
    quotas: list[QuotaSpec],
    client: Qwen4Client,
    dedup: GlobalDeduplicator,
    cache_path: Path,
    *,
    workers: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seed_cursor: dict[str, int] = {}

    # Load any previously cached accepted records for resume
    accepted_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                k = (rec["bucket"], rec["subbucket"], rec["language"])
                accepted_by_key.setdefault(k, []).append(rec)
                dedup.register_existing(rec)

    target_total = sum(q.target for q in quotas)
    current_total = sum(
        min(q.target, len(accepted_by_key.get((q.bucket, q.subbucket, q.language), [])))
        for q in quotas
    )
    print(
        f"[{split_name}] Starting generation: {current_total}/{target_total} cached, "
        f"{len(quotas)} quota cells, workers={workers}"
    )

    cache_lock = threading.Lock()
    reject_reasons: Counter[str] = Counter()
    t0 = time.perf_counter()

    def remaining_specs() -> list[tuple[QuotaSpec, int]]:
        rem = []
        for q in quotas:
            have = len(accepted_by_key.get((q.bucket, q.subbucket, q.language), []))
            if have < q.target:
                rem.append((q, q.target - have))
        return rem

    round_idx = 0
    while True:
        rem_list = remaining_specs()
        if not rem_list:
            break
        round_idx += 1
        if round_idx > 30:
            raise RuntimeError(
                f"[{split_name}] Exceeded max generation rounds with remaining quotas: "
                f"{[(q.bucket, q.subbucket, q.language, need) for q, need in rem_list[:10]]}"
            )

        # Build work units for this round
        jobs: list[tuple[QuotaSpec, int, list[str], int]] = []
        for q, need in rem_list:
            # Slightly over-request (+1 or +2) to absorb occasional validation/dedup drops
            req_total = need if need <= 2 else need + max(1, need // 6)
            while req_total > 0:
                bs = min(q.batch_size, max(2, req_total)) if q.batch_size >= 2 else 1
                seeds = make_seeds_for_task(
                    split_name, q.bucket, q.subbucket, q.language, bs, rng, seed_cursor
                )
                job_seed = rng.randint(0, 2**31 - 1)
                jobs.append((q, bs, seeds, job_seed))
                req_total -= bs

        # Shuffle jobs so parallel workers distribute load across short and long buckets
        rng.shuffle(jobs)

        def run_job(job: tuple[QuotaSpec, int, list[str], int]) -> tuple[QuotaSpec, list[Any], list[str]]:
            q, bs, seeds, jseed = job
            local_rng = random.Random(jseed)
            user_prompt, max_toks = build_batch_prompt(
                split_name, q.bucket, q.subbucket, q.language, bs, local_rng, seeds
            )
            temp = min(0.95, client.temperature + 0.03 * (round_idx - 1))
            items = client.generate_json_list(
                SYSTEM_JSON_ONLY,
                user_prompt,
                max_tokens=max_toks,
                temperature=temp,
            )
            return q, items, seeds

        added_this_round = 0
        completed_jobs = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = [ex.submit(run_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(future_map):
                completed_jobs += 1
                q, items, seeds = fut.result()
                k = (q.bucket, q.subbucket, q.language)
                new_recs: list[dict[str, Any]] = []
                for idx_item, raw_item in enumerate(items):
                    with cache_lock:
                        cur_list = accepted_by_key.setdefault(k, [])
                        if len(cur_list) >= q.target:
                            break
                    ok, payload, reason = validate_candidate(
                        q.bucket, q.subbucket, q.language, raw_item
                    )
                    if not ok or payload is None:
                        reject_reasons[reason] += 1
                        continue
                    if not dedup.try_accept(
                        split_name, q.bucket, q.subbucket, payload["prompt"]
                    ):
                        reject_reasons["duplicate"] += 1
                        continue
                    rec = {
                        "id": "",  # assigned cleanly on final export
                        "split": split_name,
                        "bucket": q.bucket,
                        "subbucket": q.subbucket,
                        "language": q.language,
                        "prompt": payload["prompt"],
                        "prompt_raw": payload["prompt_raw"],
                        "prompt_structured": payload["prompt_structured"],
                        "control_tokens": payload["control_tokens"],
                        "word_count": payload["word_count"],
                        "meta": {
                            "theme_seed": seeds[idx_item % len(seeds)],
                            "model": client.model,
                            "has_subtext_pair": payload["prompt_structured"] is not None,
                        },
                    }
                    if "structured_word_count" in payload:
                        rec["meta"]["structured_word_count"] = payload["structured_word_count"]
                    if "quoted_strings" in payload:
                        rec["meta"]["quoted_strings"] = payload["quoted_strings"]
                    with cache_lock:
                        cur_list = accepted_by_key.setdefault(k, [])
                        if len(cur_list) < q.target:
                            cur_list.append(rec)
                            new_recs.append(rec)
                            added_this_round += 1
                if new_recs:
                    with cache_lock:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with cache_path.open("a", encoding="utf-8") as cf:
                            for r in new_recs:
                                cf.write(json.dumps(r, ensure_ascii=False) + "\n")
                if completed_jobs % 20 == 0 or completed_jobs == len(jobs):
                    cur_done_live = sum(
                        min(qq.target, len(accepted_by_key.get((qq.bucket, qq.subbucket, qq.language), [])))
                        for qq in quotas
                    )
                    el_live = time.perf_counter() - t0
                    print(
                        f"  [{split_name}] r{round_idx} jobs {completed_jobs}/{len(jobs)} | "
                        f"accepted {cur_done_live}/{target_total} | "
                        f"{client.total_completion_tokens / max(1e-3, el_live):.1f} tok/s",
                        flush=True,
                    )

        cur_done = sum(
            min(q.target, len(accepted_by_key.get((q.bucket, q.subbucket, q.language), [])))
            for q in quotas
        )
        elapsed = time.perf_counter() - t0
        toks_s = client.total_completion_tokens / max(1e-3, elapsed)
        print(
            f"[{split_name}] Round {round_idx}: {cur_done}/{target_total} "
            f"(+{added_this_round}), calls={client.total_calls}, "
            f"toks={client.total_completion_tokens:,} ({toks_s:.1f} tok/s), "
            f"top_rejects={reject_reasons.most_common(4)}"
        )

    # Assemble deterministic ordered records with exact quotas
    final_records: list[dict[str, Any]] = []
    for q in quotas:
        k = (q.bucket, q.subbucket, q.language)
        recs = accepted_by_key[k][: q.target]
        assert len(recs) == q.target, f"{split_name} {k}: {len(recs)} != {q.target}"
        final_records.extend(recs)

    # Deterministically shuffle final order (seeded) for clean training/probe traversal
    rng.shuffle(final_records)
    for i, rec in enumerate(final_records, start=1):
        rec["id"] = f"{split_name}_{i:04d}"
    return final_records


# ---------------------------------------------------------------------------
# Strict Final Verification Across All 3 Splits
# ---------------------------------------------------------------------------

def verify_corpus(
    output_dir: Path,
    expected_counts: dict[str, int],
    *,
    smoke_test: bool = False,
) -> dict[str, Any]:
    files = {
        "train": output_dir / "train_prompts.jsonl",
        "probe": output_dir / "probe_256.jsonl",
        "eval": output_dir / "eval_120.jsonl",
    }
    global_seen: set[str] = set()
    summary: dict[str, Any] = {}

    for split_name, fpath in files.items():
        assert fpath.exists(), f"Missing output file: {fpath}"
        records: list[dict[str, Any]] = []
        with fpath.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                assert line, f"Blank line at {fpath}:{lineno}"
                rec = json.loads(line)
                records.append(rec)

        assert len(records) == expected_counts[split_name], (
            f"{fpath}: expected {expected_counts[split_name]} records, got {len(records)}"
        )

        bucket_counts: Counter[str] = Counter()
        subbucket_counts: Counter[str] = Counter()
        lang_counts: Counter[str] = Counter()
        ctrl_counts: Counter[str] = Counter()
        subtext_paired = 0

        for rec in records:
            assert rec["prompt"] and isinstance(rec["prompt"], str)
            norm = normalize_for_dedup(rec["prompt"])
            assert norm not in global_seen, f"Duplicate prompt detected across corpus: {rec['id']}"
            global_seen.add(norm)

            bucket_counts[rec["bucket"]] += 1
            subbucket_counts[f"{rec['bucket']}/{rec['subbucket']}"] += 1
            if rec["bucket"] == "dialogue_multilingual":
                lang_counts[rec["language"]] += 1
                assert rec["control_tokens"], f"Missing control tokens on {rec['id']}"
                assert has_native_script(rec["language"], rec["prompt"]), (
                    f"Missing native script on {rec['id']} ({rec['language']})"
                )
            for ct in rec["control_tokens"]:
                ctrl_counts[ct] += 1

            if rec["bucket"] == "subtext_reasoning":
                assert rec["prompt_raw"] and rec["prompt_structured"], (
                    f"Missing paired subtext fields on {rec['id']}"
                )
                assert 6 <= word_count(rec["prompt_raw"]) <= 25
                assert "integrated_multimodal_description:" in rec["prompt_structured"].lower()
                assert "overall_soundscape:" in rec["prompt_structured"].lower()
                subtext_paired += 1

            if rec["bucket"] == "cinematic_h3":
                low = rec["prompt"].lower()
                assert low.count("integrated_multimodal_description:") == 1
                assert low.count("overall_soundscape:") == 1
                assert low.count("non_diegetic_music:") == 1

            if rec["subbucket"] == "ultra_short":
                assert 3 <= word_count(rec["prompt"]) <= 10, (
                    f"Ultra-short out of bounds on {rec['id']}: {rec['prompt']!r}"
                )

            if rec["subbucket"] == "quoted_ocr":
                assert re.search(r'"[^"\n]{2,55}"', rec["prompt"]), (
                    f"Missing quoted OCR text on {rec['id']}"
                )

        if not smoke_test:
            # Verify all 11 languages present in train, probe, AND eval!
            expected_langs = {item["code"] for item in LANGUAGES}
            assert set(lang_counts.keys()) == expected_langs, (
                f"{split_name} missing languages: {expected_langs - set(lang_counts.keys())}"
            )
            # Verify all 7 MiniMax-H3 special control tokens appear in train, probe, and eval!
            for tok in ("<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>"):
                assert ctrl_counts[tok] > 0, f"{split_name} missing control token {tok}"

        summary[split_name] = {
            "path": str(fpath),
            "bytes": fpath.stat().st_size,
            "count": len(records),
            "buckets": dict(sorted(bucket_counts.items())),
            "subbuckets": dict(sorted(subbucket_counts.items())),
            "dialogue_languages": dict(sorted(lang_counts.items())),
            "control_token_hits": dict(sorted(ctrl_counts.items())),
            "subtext_paired_count": subtext_paired,
        }

    summary["total_unique_prompts"] = len(global_seen)
    summary["global_duplicates"] = 0
    return summary


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate stratified MiniMax-H3 prompt corpus via live Qwen4-35B-A3B."
    )
    parser.add_argument("--api-url", type=str, default=DEFAULT_API_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny end-to-end test into <output-dir>/smoke_test/.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing JSONL files without calling the API.",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Delete incremental .cache staging files before generating.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir / "smoke_test" if args.smoke_test else args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    quotas = build_split_quotas(smoke_test=args.smoke_test)
    expected_counts = {k: sum(q.target for q in v) for k, v in quotas.items()}

    if not args.verify_only:
        t_all = time.perf_counter()
        client = Qwen4Client(
            api_url=args.api_url,
            model=args.model,
            temperature=args.temperature,
        )
        dedup = GlobalDeduplicator()
        cache_dir = out_dir / ".gen_cache"
        if args.clean_cache and cache_dir.exists():
            for p in cache_dir.glob("*.jsonl"):
                p.unlink()

        # Generate eval FIRST, then probe, then train for strict split disjointness!
        split_files = [
            ("eval", out_dir / "eval_120.jsonl", args.seed + 1),
            ("probe", out_dir / "probe_256.jsonl", args.seed + 2),
            ("train", out_dir / "train_prompts.jsonl", args.seed + 3),
        ]
        for split_name, target_file, split_seed in split_files:
            recs = generate_split(
                split_name,
                quotas[split_name],
                client,
                dedup,
                cache_dir / f"{split_name}_cache.jsonl",
                workers=args.workers,
                seed=split_seed,
            )
            write_jsonl_atomic(target_file, recs)
            print(f"[write] Saved {len(recs)} records -> {target_file}")

        total_elapsed = time.perf_counter() - t_all
        print(
            f"[done] Generation finished in {total_elapsed:.1f}s "
            f"(calls={client.total_calls}, completion_tokens={client.total_completion_tokens:,}, "
            f"avg_tok_s={client.total_completion_tokens / max(1e-3, total_elapsed):.1f}, "
            f"errors={client.total_errors})"
        )

    summary = verify_corpus(out_dir, expected_counts, smoke_test=args.smoke_test)
    manifest_path = out_dir / "corpus_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print("[verify] ALL CHECKS PASSED! Corpus summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
