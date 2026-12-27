"""有/无 RAG 实验。不得把模型错误或未运行当成有效值。"""
import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from core import answer, DEFAULT_MODEL, check_model

ROOT = Path(__file__).resolve().parent


def evaluate_samples(samples, model):
    rows = []
    for sample in samples:
        for rag in (False, True):
            mode = 'RAG' if rag else '无RAG'
            row = {'id':sample['id'], 'case_type':sample['type'], 'task':sample['task'], 'mode':mode,
                   'query':sample['query'], 'expected_source':sample.get('expected_source') or '',
                   'status':'error','retrieval_hit':'','keyword_coverage':'','elapsed_seconds':'',
                   'input_tokens':'','output_tokens':'','retrieved_ids':'','answer':'','error':''}
            try:
                result = answer(sample['task'], sample['query'], model, rag)
                ids = [d['id'] for d in result['evidence']]
                text = result['answer']
                terms = sample['terms']
                row.update(status='ok', retrieved_ids=' '.join(ids), answer=text,
                           keyword_coverage=round(sum(t.lower() in text.lower() for t in terms)/len(terms),4),
                           retrieval_hit=int(sample['expected_source'] in ids) if rag and sample.get('expected_source') else '',
                           elapsed_seconds=result['elapsed_seconds'], input_tokens=result['input_tokens'], output_tokens=result['output_tokens'])
            except Exception as e:
                row['error'] = str(e)
            print(sample['id'], mode, row['status'], flush=True)
            rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows: groups[r['mode']].append(r)
    summaries = []
    for name, grp in groups.items():
        def avg(key):
            v=[float(r[key]) for r in grp if r[key] not in ('',None)]
            return round(mean(v),4) if v else None
        summaries.append({'mode':name,'samples':len(grp),'service_success_rate':round(sum(r['status']=='ok' for r in grp)/len(grp),4),
                          'keyword_coverage':avg('keyword_coverage'),'retrieval_hit_rate':avg('retrieval_hit'),
                          'mean_latency_s':avg('elapsed_seconds'),'mean_input_tokens':avg('input_tokens'),
                          'mean_output_tokens':avg('output_tokens')})
    return summaries


def plot_svg(summaries, path):
    """基于真实汇总结果输出 SVG，不需要额外绘图库。"""
    labels=[('service_success_rate','Service success'),('keyword_coverage','Keyword coverage')]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="360" viewBox="0 0 780 360">',
         '<rect width="780" height="360" fill="#faf9ff"/><text x="30" y="34" font-family="Arial" font-size="23" font-weight="bold">RAG ablation — actual evaluation</text>']
    colors=['#bcaddd','#7252b9']
    for i,(key,label) in enumerate(labels):
        x0=235+i*270
        svg.append(f'<text x="{x0}" y="318" text-anchor="middle" font-family="Arial" font-size="15">{label}</text>')
        for j,s in enumerate(summaries):
            val=s.get(key)
            x=x0-60+j*70
            if val is None:
                svg.append(f'<text x="{x+25}" y="290" text-anchor="middle">N/A</text>');continue
            height=val*220
            svg.append(f'<rect x="{x}" y="{290-height}" width="50" height="{height}" fill="{colors[j%2]}" rx="4"/>')
            svg.append(f'<text x="{x+25}" y="{max(60,281-height)}" text-anchor="middle" font-size="14">{val:.1%}</text>')
    for j,s in enumerate(summaries):
        x=40+j*130;svg.append(f'<rect x="{x}" y="52" width="14" height="14" fill="{colors[j%2]}"/><text x="{x+20}" y="64" font-size="14">{html.escape(s["mode"])}</text>')
    svg.append('<line x1="70" y1="290" x2="735" y2="290" stroke="#a8a1b5"/></svg>')
    path.write_text(''.join(svg),encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default=DEFAULT_MODEL);p.add_argument('--data',default='data/evaluation_seed.json');p.add_argument('--out',default='results');a=p.parse_args()
    samples=json.loads((ROOT/a.data).read_text(encoding='utf-8'))
    if len(samples)<20:
        print(f'提醒：当前仅 {len(samples)} 条示例，课程正式提交须补充至不少于 20 条。')
    if len(set(s['id'] for s in samples))!=len(samples): raise ValueError('评测样本 ID 重复')
    if not all(s.get('terms') for s in samples): raise ValueError('每条样本需有人工标注关键词')
    check_model(a.model)
    out=ROOT/a.out;out.mkdir(exist_ok=True)
    rows=evaluate_samples(samples,a.model)
    with (out/'details.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=summarize(rows)
    (out/'summary.json').write_text(json.dumps({'model':a.model,'results':summary},ensure_ascii=False,indent=2),encoding='utf-8')
    plot_svg(summary,out/'comparison.svg')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('输出在',out,'；关键词覆盖只是自动代理指标，必须再人工检查正确性。')

if __name__=='__main__':main()
