"""Package the archived B_test predictions for offline playback."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def build():
    archive = ROOT/'experiments/real_t4/B_test/demo.html'
    raw = archive.read_text(encoding='utf8')
    data = json.loads(re.search(r'application/json">(.*?)</script>', raw, re.S)[1])
    cases = data['cases']
    assert data['run']=='VideoSenti / B_test'
    assert len({c['video'] for c in cases})==len(cases)==99
    assert sum('rank' not in i for c in cases for i in c['items'])==584
    for c in cases:
        assert re.fullmatch(r'[a-zA-Z0-9_.-]+', c['video'])
        for i in c['items']:
            i['segment']=list(map(float,i['segment']))
            assert i['label'] in ('n','p') and 0<=i['segment'][0]<i['segment'][1]
    cases.sort(key=lambda c:int(c['video'].split('_')[0]))
    film=json.loads((ROOT/'tools/film_case.json').read_text(encoding='utf8'))
    assert film['external_demo'] and film['video']=='TearsOfSteel_DualPolarity_Demo'
    cases.insert(0,film)
    page=(ROOT/'tools/viewer.html').read_text(encoding='utf8')
    payload=json.dumps(cases,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (ROOT/'VideoSenti.html').write_text(page.replace('<!--CASES-->',payload),encoding='utf8')


if __name__=='__main__':
    build()
