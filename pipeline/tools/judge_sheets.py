"""Sheets for blind judges who must not find the key: numbered rows of A, B and the photograph.   python tools/judge_sheets.py <empty folder>
Judge 2 gets A and B the other way round and the rows in another order.   score: python tools/judge_sheets.py score votes1.json votes2.json  ({"01": {"real": "A", "like": "B"}, ...})"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; key = json.loads((ROOT/'out/blind-key.json').read_text()); S = 470; other = {'A': 'B', 'B': 'A'}
maps = json.loads((ROOT/'out/judge-map.json').read_text()) if (ROOT/'out/judge-map.json').exists() else {}
if sys.argv[1] != 'score':
    for judge in ('1', '2'):
        order = sorted(key); random.Random(int(judge)*7+100).shuffle(order); d = Path(sys.argv[1])/f'judge{judge}'; d.mkdir(parents=True, exist_ok=True); maps[judge] = {f'{i+1:02d}': n for i, n in enumerate(order)}
        for k in range(0, len(order), 4):
            rows = []
            for i in range(k, k+4):
                n = order[i]; im = cv2.imread(str(ROOT/f'out/blind/pair-{n}.jpg')); h = im.shape[0]; two = [im[:, :h], im[:, -h:]]
                if key[n]['shot'] == 'far': two = [x[int(h*.18):int(h*.62), int(h*.28):int(h*.72)] for x in two]
                if judge == '2': two.reverse()
                photo = cv2.imread(str(ROOT/f"inputs/people/{key[n]['person']}/front.png")); cells = [cv2.resize(x, (S, S), interpolation=cv2.INTER_AREA) for x in (*two, photo)]
                if key[n]['kind'] == 'hair': cells[2][:] = 200          # the cuts were designed from these photographs: they would lead the vote
                for c, t in zip(cells, (f'{i+1:02d} A', f'{i+1:02d} B', 'no photo' if key[n]['kind'] == 'hair' else 'photo')): cv2.rectangle(c, (0, 0), (118, 34), (255, 255, 255), -1); cv2.putText(c, t, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
                rows.append(np.hstack(cells))
            cv2.imwrite(str(d/f'sheet-{k//4+1}.jpg'), np.vstack(rows), [1, 92])
    (ROOT/'out/judge-map.json').write_text(json.dumps(maps))
else:
    votes = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]
    for kind in ('hair', 'whole'):
        for q in ('real',) if kind == 'hair' else ('real', 'like'):
            got = {n: [] for n in key if key[n]['kind'] == kind}
            for j, v in enumerate(votes):
                for i, n in maps[str(j+1)].items():
                    if n in got: x = v[i][q]; got[n].append((x if j == 0 else other[x]) == key[n]['new'])
            print(kind, q, 'new wins', sum(sum(g) for g in got.values()), 'of', sum(len(g) for g in got.values()), '| not won by both:', [(key[n]['person'], key[n]['shot'], sum(g)) for n, g in got.items() if not all(g)])
        for w in sorted({entry['person'] for entry in key.values()}):
            c = [(v[i]['real'] if j == 0 else other[v[i]['real']]) == key[n]['new'] for j, v in enumerate(votes) for i, n in maps[str(j+1)].items() if key[n]['kind'] == kind and key[n]['person'] == w]; print('   ', kind, 'real', w, sum(c), 'of', len(c))
    print('A chosen', [sum(x['real'] == 'A' for x in v.values()) for v in votes], 'of', len(key), 'each')
