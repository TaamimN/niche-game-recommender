"""Proposed cross-game frame vocabulary (v2).

Drop-in structure for gameplay_feature_pipeline/schema.py, but NOT compatible
with v1 annotations, cached prompt margins, or trained classifiers.
Annotation values: 1 visible, 0 absent when assessable, blank unknown.
Only use gameplay frames (including in-game menus); exclude edited title cards,
loading screens and other non-gameplay material. See notes in the chat for
sampling and evaluation. Prompts are unvalidated zero-shot baselines.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))


SCHEMA_VERSION = '2.0'
KEYS = ['game_id', 'session_id', 'frame_id']

# Each entry is (annotation definition, positive CLIP prompt, contrast prompt).
# Camera/style labels describe presentation; activity labels describe evidence
# in the sampled frame, NOT a capability of the entire game.
LABELS = {
    # Camera
    'camera_first_person': (
        'View through the controlled character or vehicle occupant viewpoint; do not infer from genre.',
        'a video game screenshot from a first person viewpoint looking through the player eyes',
        'a video game screenshot viewed from an external camera showing the player or game world'),
    'camera_third_person_3d': (
        'External non-overhead camera within a 3D scene, centered on or following a controllable character or vehicle; excludes side-view and overhead cameras.',
        'a 3D video game screenshot with an external camera behind or beside the controlled character or vehicle',
        'a video game screenshot with first person, side view or overhead camera perspective'),
    'camera_side_view': (
        'Side-on gameplay view, including 2D and 2.5D games; movement is primarily presented along a side-view plane.',
        'a video game screenshot with a side-on view of a character and horizontal platforms',
        'a video game screenshot from first person or an overhead or behind-character 3D camera'),
    'camera_overhead': (
        'Top-down or elevated angled/isometric gameplay camera looking down on the play area; not a temporary map overlay.',
        'a top-down or isometric video game screenshot looking down on a game world',
        'a video game screenshot with a first person, side-on or behind-character camera'),
    # Rendering style
    'style_pixel_art': (
        'Deliberately visible pixel-art sprites or pixel-art world rendering; compression artifacts do not count.',
        'a video game screenshot rendered in deliberate pixel art with pixelated sprites and tiles',
        'a video game screenshot with smooth non-pixel-art graphics'),
    'style_realistic_3d': (
        '3D rendering with predominantly realistic proportions, materials and lighting, even if the setting is fictional.',
        'a video game screenshot with realistic 3D materials lighting and character proportions',
        'a video game screenshot with pixel art or exaggerated cartoon graphics'),
    'style_stylized_nonpixel': (
        'Predominantly non-pixel stylized graphics, such as cel shading, hand-drawn art, exaggerated cartoon or low-poly art; not merely a fantasy setting.',
        'a video game screenshot with stylized cartoon cel shaded or hand drawn graphics',
        'a video game screenshot with realistic 3D graphics or pixel art sprites'),
    # Activities
    'combat_present': (
        'Visible active fighting or immediate hostile encounter; a held weapon alone is insufficient.',
        'a video game screenshot showing an active battle against enemies',
        'a video game screenshot showing peaceful scenery or noncombat interaction'),
    'noncombat_traversal': (
        'Visible evidence of noncombat movement through an environment, e.g. running or climbing pose; stillness or a landscape alone is insufficient. Use unknown when motion is unclear.',
        'a video game screenshot showing a character traveling running or climbing through a world outside combat',
        'a video game screenshot showing a battle or a stationary menu interaction'),
    'construction_activity': (
        'Visible building or object placement in progress, such as a placement preview or construction interaction; existing structures alone do not count.',
        'a video game screenshot showing a player placing building blocks or constructing a structure',
        'a video game screenshot showing an existing structure without a building interaction'),
    'resource_gathering_activity': (
        'Visible mining, harvesting, chopping, or comparable resource extraction; a resource icon or equipped tool alone is insufficient.',
        'a video game screenshot showing mining chopping trees or harvesting resources',
        'a video game screenshot showing ordinary travel or combat rather than resource extraction'),
    'vehicle_operation': (
        'Visible evidence the controlled entity is a vehicle or the player is operating one; background vehicles alone do not count.',
        'a driving flying or vehicle simulation gameplay screenshot from the controlled vehicle perspective',
        'a video game screenshot focused on a character on foot or a static nonvehicle interface'),
    'tactical_command_interface': (
        'Visible interface for selecting or issuing orders to units, managing territory, or strategic command; camera angle alone is insufficient.',
        'a strategy video game screenshot with selectable units command controls or territory management',
        'a video game screenshot focused on direct character control or a simple inventory'),
    'dialogue_interaction': (
        'Visible in-game conversation, dialogue choices, or NPC conversation interface; unrelated subtitles alone do not count.',
        'a video game screenshot showing a dialogue conversation with a character and dialogue options',
        'a video game screenshot showing ordinary gameplay without a conversation interface'),
    # Combat and effects
    'close_range_attack': (
        'Visible close-range physical attack by any combatant; proximity or a held melee weapon alone is insufficient.',
        'a video game screenshot showing a close-range sword punch or physical attack on an enemy',
        'a video game screenshot showing distant projectile attacks or noncombat activity'),
    'ranged_projectile_attack': (
        'Visible attack by any combatant delivered at range using a projectile, beam or ranged weapon; an equipped weapon alone is insufficient. Can overlap with supernatural effects.',
        'a video game screenshot showing bullets arrows beams or projectiles attacking a distant enemy',
        'a video game screenshot showing close-range physical attacks or peaceful activity'),
    'boss_or_elite_encounter': (
        'Evidence of a major enemy encounter, e.g. a dedicated boss bar or clear encounter-specific cues; enemy size alone is insufficient. Unknown if evidence is ambiguous.',
        'a video game screenshot of a major boss encounter with a dedicated boss health bar',
        'a video game screenshot showing ordinary enemies or noncombat gameplay'),
    'supernatural_visual_effects': (
        'Visible clearly supernatural-looking effects such as spell circles, spectral energy, or magical shields; ordinary gunfire, sparks, lighting or explosions do not suffice.',
        'a video game screenshot with magical spell circles spectral energy or supernatural shields',
        'a video game screenshot with ordinary lighting gunfire sparks or natural scenery'),
    # Environment (not logical complements: abstract or ambiguous scenes exist)
    'environment_outdoor': (
        'Main gameplay area visibly exposed to open sky or exterior terrain; outdoor ruins count. Unknown if the exterior cannot be established.',
        'a video game screenshot in an exterior outdoor landscape under open sky',
        'a video game screenshot inside an enclosed room tunnel or underground cavern'),
    'environment_enclosed': (
        'Main gameplay area visibly inside an enclosed building, cave, tunnel or other interior; open-air ruins do not count.',
        'a video game screenshot inside an enclosed building cave tunnel or spaceship interior',
        'a video game screenshot in an open exterior landscape'),
    # Interfaces and social evidence
    'large_map_interface': (
        'Large map panel or full map interface open; persistent small minimaps or compasses alone do not count.',
        'a video game screenshot with a large map panel or full screen world map open',
        'a video game screenshot with normal gameplay HUD and no large map panel'),
    'inventory_management_interface': (
        'Open inventory, equipment, shop, crafting or character-stat panel; a quickbar alone or pickup tooltip does not count.',
        'a video game screenshot with an open inventory equipment crafting shop or character statistics panel',
        'a video game screenshot with only a normal gameplay HUD or quickbar'),
    'party_or_teammate_evidence': (
        'Visible identifiable party teammates or explicit party member indicators; does not establish whether teammates are human or whether online multiplayer is supported.',
        'a video game screenshot with identifiable teammates or multiple party member health indicators',
        'a video game screenshot focused on a single character without visible party member indicators'),
}

GROUPS = {
    'camera': tuple(list(LABELS)[0:4]),
    'style': tuple(list(LABELS)[4:7]),
    'activity': tuple(list(LABELS)[7:14]),
    'combat_and_effects': tuple(list(LABELS)[14:18]),
    'environment': tuple(list(LABELS)[18:20]),
    'interfaces_and_party': tuple(list(LABELS)[20:23]),
}

# Include definitions AND prompt text in the fingerprint, not just label names.
import hashlib
import json
SCHEMA_ID = hashlib.sha256(json.dumps([SCHEMA_VERSION, list(LABELS.items())], ensure_ascii=True).encode()).hexdigest()
