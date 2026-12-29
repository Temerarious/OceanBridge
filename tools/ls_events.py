"""Places that GTA V keeps in two or more states (before / during / after a mission): leaves one state, as much everyday scenery as possible.

usage: ls_events.py <placed.json> <ls6work> <ybn folder> <out folder>
Writes <out>/blocks_*.json (without the left out places) and <out>/leave_ybn.txt (collision files that belong to them)."""
import glob
import json
import os
import re
import sys

OUT = {  # map file: why it goes (what stays)
    'hw1_02_oldbill': 'posters twice (the premiere\'s stay)', 'dt1_17_oldbill': 'billboard twice', 'sc1_01_oldbill': 'billboard twice', 'sc1_14_oldbill': 'billboard twice',
    'bh1_16_refurb': 'boarded up jewel shop (the open one stays)', 'bh1_47_joshhse_burnt': 'burnt house (the whole one stays)', 'bh1_47_joshhse_firevfx': 'fire helpers',
    'carshowroom_broken': 'broken door', 'fakeint_boards': 'boarded up showroom (the glass stays)',
    'dt1_05_hc_end': 'helicopter crash', 'dt1_05_hc_req': 'helicopter crash (the whole plaza stays)', 'dt1_05_rubble': 'rubble', 'fib_heist_dmg': 'broken windows', 'fib_heist_lights': 'blackout windows',
    'rc12b_destroyed': 'broken hospital window', 'rc12b_fixed': 'boarded hospital window and doors (the normal ones stay)',
    'des_smash2_endimap': 'smashed wall (the whole one stays)', 'jetsteal_ipl_grp1': 'helper block', 'jetsteal_ipl_grp2': 'helper block', 'jetstealtunnel': 'helper block',
    'id2_14_during_door': 'helper', 'id2_14_on_fire': 'fire', 'id2_14_post_no_int': 'burnt factory (the whole one stays)',
    'kt_carwash_nobrush': 'car wash twice (the one with brushes stays)', 'carwash_without_spinners': 'car wash twice (the one with brushes stays)',
    'sunkcargoship': 'sunken ship (the floating one stays)', 'sunk_ship_fire': 'ship fire', 'scafendimap': 'collapsed scaffold (the standing one stays)',
    'vb_29_night': 'closed market shutters (the open market stays)', 'hut05_closed': 'beach hut twice (the open one stays)', 'hut06_closed': 'beach hut twice (the open one stays)',
    'vb_30_crimetape': 'murder scene', 'vb_30_murder': 'murder scene', 'spacetable': 'a table 837 m up in the sky'}

if __name__ == '__main__':
    placed, work, ybn, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    key = lambda s, p: (s, *[round(x, 2) for x in p[:3]])
    gone, stay = {}, set()
    for d, y, s, t, p, l in json.load(open(placed)):
        y = re.sub('_lod$', '', y[:-5].lower())
        if y in OUT:
            gone[key(s, p)] = y
        else:
            stay.add(key(s, p))
    n = {}
    for f in glob.glob(work + '/blocks_*.json'):
        b = json.load(open(f))
        for k, v in b.items():
            new = []
            for s, a, pl in v:
                keep = []
                for p in pl:
                    g = gone.get(key(s, p))
                    if g and key(s, p) not in stay:
                        n.setdefault(g, set()).add(key(s, p))
                    else:
                        keep.append(p)
                if keep:
                    new.append([s, a, keep])
            b[k] = new
        json.dump(b, open(f'{out}/{os.path.basename(f)}', 'w'))
    y = [f.replace('\\', '/') for f in glob.glob(ybn + '/*/*/*.ybn') if re.sub(r'(_\d+)?\.ybn$', '', os.path.basename(f).lower()) in OUT]
    open(out + '/leave_ybn.txt', 'w').write('\n'.join(y))
    for g in OUT:
        print(f'{g:26s} {len(n.get(g, ())):3d} places  {OUT[g]}')
    print(sum(map(len, n.values())), 'places left out;', len(y), 'collision files:', ' '.join(sorted(os.path.basename(f) for f in y)))
