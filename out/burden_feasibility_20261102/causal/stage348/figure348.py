"""Compact group values for a figure, from out/result.json and synthetic.json. Nothing is scored here."""
import json
r = json.load(open('out/result.json')); s = json.load(open('synthetic.json'))
R = lambda v: [R(x) for x in v] if isinstance(v, (list, tuple)) else {k: R(x) for k, x in v.items()} if isinstance(v, dict) else round(v, 3)
B = ['1-20', '1-5', '6-10', '11-20', '21-50', '51-100']
out = {'note': 'NOT RULED (check 3 failed). [median, lowest, highest] over ordered run pairs; bands in order ' + ', '.join(B), 'codes': {}}
for c in ['Se', 'Qe', 'R1e', 'P1e', 'R6', 'P6', 'U2', 'U1']:
    d = r['codes'][c]
    row = {'agree': [R(d[b]['kernel']) for b in B], 'share': [R(d[b]['share'][0]) for b in B],
           'heldout': [R(d[b]['train'][0]) for b in B], 'new': [R(d[b]['new'][0]) for b in B],
           'other_scan': [R(d['scans']['other scan, another run'][k]) for k in ('1-20', 'train', 'new')]}
    if len(d['runs']) == 3: row['pairs_1-20'] = R(d['1-20']['values'])
    row['measures_r'] = {k: R(r['outputs'][c][k]['alike']) for k in ('one scan', 'both scans')}
    out['codes'][c] = row
out['gap_1-20'] = {k: R(v['1-20']) if isinstance(v['1-20'], list) else v['1-20'] for k, v in r['gaps'].items()}
out['synthetic'] = {w: {'bands': {b: {m: R(d['bands'][b][m]['kernel']) for m in 'CA'} for b in d['bands']},
    'own_median_SD_lost': {m: {f: R([v['median'], v['SD']]) + [v['lost in']] for f, v in d['own'][m].items()} for m in 'CA'}} for w, d in s.items()}
json.dump(out, open('out/figure.json', 'w'), separators=(',', ':'))
print(json.dumps(out, separators=(',', ':')))
