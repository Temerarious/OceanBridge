"""Freezes which key each of our own pictures has, read back from finished material tables: {picture: [key, name]}.
ls_own_keys.py <folder of .bin> <classes.json> <out.json> <match_own.json> ..."""
import glob, json, os, sys
folder, classes, out = sys.argv[1:4]
kinds = json.load(open(classes)); cuts = {k for k, v in kinds.items() if v in ('cut', 'lift')}
keys = {}
for m in map(lambda f: json.load(open(f)), sys.argv[4:]):
    for k, i in m['use'].items():
        if i != -1 and m['table'][i].get('own'):
            t = m['table'][i]; n = 'a_' + k if t.get('cut') else k
            assert keys.setdefault(n, t['dif']) == t['dif'], n
assert len({v[0] for v in keys.values()}) == len(keys) == len({v[1] for v in keys.values()})
have = {os.path.basename(f).split('.')[0] for f in glob.glob(folder + '/*.bin')}
print(len(keys), 'keys;', len(set(keys) - have), 'without a file;', len(have - set(keys)), 'files not in use')
json.dump(keys, open(out, 'w'))
