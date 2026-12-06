"""Conservative seed migration for the two supplied recordings only.
Not a full human reannotation. New/ambiguous activity labels remain blank.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

from pathlib import Path
import pandas as pd
from schema import LABELS, KEYS
from config.workspace_paths import ROOT
MAP={'combat_present':'combat_present','close_range_attack':'melee_combat','ranged_projectile_attack':'ranged_combat','boss_or_elite_encounter':'boss_or_elite_encounter','supernatural_visual_effects':'magic_or_spell_effects','noncombat_traversal':'exploration','environment_outdoor':'outdoor_environment','environment_enclosed':'indoor_dungeon_or_ruins','large_map_interface':'map_screen_visible','inventory_management_interface':'inventory_or_shop_screen','party_or_teammate_evidence':'co_op_party_visible'}

def migrate(game):
    old=pd.read_csv(ROOT/'legacy'/f'{game}_v1.csv',dtype=str,keep_default_na=False)
    # v1 may have been written by pandas as 0.0/1.0.
    clean=lambda x: {'0.0':'0','1.0':'1','0':'0','1':'1','':''}[x]
    new=old[KEYS+['timestamp_s','include','review_status','notes']].copy()
    new['review_status']='provisional'
    for label in LABELS:new[label]=''
    for dst,src in MAP.items():new[dst]=old[src].map(clean)
    for i,r in new.iterrows():
        if r['include']!='1':
            new.loc[i,list(LABELS)]='';continue
        t=int(r.timestamp_s)
        camera=['camera_first_person','camera_third_person_3d','camera_side_view','camera_overhead']
        style=['style_pixel_art','style_realistic_3d','style_stylized_nonpixel']
        if game=='terraria' or clean(old.at[i,'third_person_perspective'])=='1':
            new.loc[i,camera]=['0','0','1','0'] if game=='terraria' else ['0','1','0','0']
            new.loc[i,style]=['1','0','0'] if game=='terraria' else ['0','1','0']
        # No new negative labels just from absence of evidence in prior annotations.
        if game=='terraria':
            # v1 weapon/effect labels used overbroad assumptions; clear rather than propagate.
            new.loc[i,['close_range_attack','ranged_projectile_attack','supernatural_visual_effects','noncombat_traversal']]=''
            # Visible boss bars, including several previously mislabeled as exploration.
            if t in {930,960,1320,2070,2100}:
                new.loc[i,['combat_present','boss_or_elite_encounter','noncombat_traversal']]=['1','1','0']
                new.at[i,'notes']='Boss bar visible; ongoing encounter; exact attack uncertain.'
            # Clear post-defeat or pre-fight frames.
            if t in {180,300,660}:
                new.loc[i,['combat_present','boss_or_elite_encounter']]=['0','0']
                new.at[i,'notes']='No active boss bar; post-defeat or pre-fight frame.'
            # Only mark ranged attack with clear visible projectile trails and ranged weapon cues.
            if t in {120,150,330,360,390,810,840,870,1020,1050,1170,1200,1230,1260,1410,1620,1650,1830,1860,1890,1950,1980,2070,2100}:
                new.at[i,'ranged_projectile_attack']='1'
            # Visibly magical rather than ordinary weapons/projectiles; uncertain elsewhere.
            if t in {1950,1980,2010,2130,2190,2220,2250,2280}:new.at[i,'supernatural_visual_effects']='1'
            if t in {90,450,990,1110,1350,1590,1710,2040,2160,2310}:
                new.loc[i,['close_range_attack','ranged_projectile_attack']]=['0','0']
            if t in {1140,1170,1200,1230,2010,2040,2190,2220,2250,2280}:
                new.loc[i,['environment_outdoor','environment_enclosed']]=''
            # Minimap is not a full map; existing buildings aren't construction.
            if t in {300,450,990,1110,1350,1590,1710,2040,2160,2310}:
                new.at[i,'inventory_management_interface']='1'
        # Clear temporal inference where old exploration label is not reliable.
        if game=='nightreign' and new.at[i,'noncombat_traversal']=='1':
            new.at[i,'noncombat_traversal']='' # conservative: re-review posture/motion
        new.at[i,'notes']=str(new.at[i,'notes'])+' [v2 seed migration; review against frame.]'
    path=ROOT/'annotations'/f'{game}.csv'
    new[KEYS+['timestamp_s','include','review_status']+list(LABELS)+['notes']].to_csv(path,index=False,mode='x')
    print(path,len(new),'rows')

if __name__=='__main__':
    for game in ('nightreign','terraria'):migrate(game)
