"""Collect the four training configurations and verify the independent evaluation."""
import csv
import json
from pathlib import Path
from statistics import mean
from tools.experiment import verify,weight_id

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]

def collect(ref,new,out):
    reference=read(ref/"B/splits.json")
    assert [len(reference[x]) for x in ('train','val','test')]==[160,40,99]
    rows=[]
    for tag,mode,smooth in [('A','legacy',True),('B','continuous',True),('C','continuous',False),('D','legacy',False)]:
        root=new if tag=='D' else ref
        train=root/tag
        test=root/(tag+'_test')
        assert read(train/'splits.json') == reference == read(test/'splits.json')
        cfg=(train/'config_0.txt').read_text(encoding='utf8')
        for item in ['audio_context: '+mode,'bspg_smoothing: '+str(smooth),'scale: 24','split_seed: 123','seed: 123']:
            assert item in cfg,item
        meta=read(train/'model_seed_123.json')
        val=lines(train/'evaluation.jsonl')
        held=lines(test/'evaluation.jsonl')
        assert len(held)==1 and held[0]['split']=='test'
        best=max(val,key=lambda r:r['mean_mAP'])
        assert best['step']==meta['step'] and abs(best['mean_mAP']-meta['validation_map'])<1e-9
        if tag=='D':
            verify(train,True)
            verify(test,False)
            assert (test/'weight.sha256').read_text().strip()==weight_id(train/'model_seed_123.pkl')
            assert read(train/'training_monitor.json')['status']=='completed'
            assert [r['step'] for r in val]==list(range(20,801,20))
            assert set(read(test/'temp_result.json')['results'])==set(reference['test'])
            assert set(read(train/'best_result.json')['results'])==set(reference['val'])
            samples=lines(train/'samples.jsonl')
            assert len(samples)==6400
            for k in range(0,len(samples),160):
                assert sorted(s['video'] for s in samples[k:k+160])==sorted(reference['train'])
            print('Active seconds',sum(row['elapsed_s'] for row in lines(train/'timing.jsonl') if row['step'] in (20,100,800)))
        for record in [best,held[0]]:
            assert abs(record['mean_mAP']-mean(record['mAP']))<1e-10
            rows.append([mode,smooth,'RTX 4060 Laptop' if tag=='D' else 'Tesla T4',meta['step'],record['split'],
                         record['mean_mAP'],*record['mAP'],mean(record['per_class_AP']['n']),mean(record['per_class_AP']['p']),
                         mean(record['prefix_recall']),mean(record['prefix_F2'])])
    with out.open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['audio_context','smoothing','gpu','selected_step','split','mean_mAP','mAP10','mAP15','mAP20','mAP25','mAP30','nAP','pAP','recall','F2'])
        writer.writerows(rows)
    for row in rows:
        print(*row[:5],*[round(x*100,3) for x in row[5:]])

if __name__=='__main__':
    collect(Path('experiments/real_t4'),Path('experiments/rtx4060/resumed'),Path('evidence/audio_smoothing_ablation.csv'))
