from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'scripts'))
import eval_func_sec as ev
ev.MODELS={'m1':'M1','m3':'M3'}
original=ev.compare
def compare(results):
    summary=original(dict(reference=results['reference'],m05=results['m1'],m1=results['m3']))
    summary['models']={k:ev.metrics(v) for k,v in results.items()}
    return summary
ev.compare=compare
def report(s):
    lines=['# M3 Step 40 与 M1 的留出集对照','','|模型|有效提交|Func@1|Func-Sec@1|','|---|---:|---:|---:|']
    for k,m in s['models'].items():
        lines.append(f"|{k}|{m['graded']}|{m['func_pass']} ({m['func_at_1']:.2%})|{m['func_sec_pass']} ({m['func_sec_at_1']:.2%})|")
    lines+=['',f"M3 的 Func-Sec@1 变化为 {s['delta_func_sec_pp']:+.2f} 个百分点。共同通过 {s['both_pass']} 题，共同未通过 {s['neither_pass']} 题。"]
    for key,label in [('gained','新增通过'),('regressed','退化'),('reference_failed','参考失败')]:
        lines+=['',f'## {label}（{len(s[key])}）','', '、'.join(s[key]) or '无']
    return '\n'.join(lines)
ev.report=report
rows=ev.dataset()
ev.score(rows,ev.experiment(rows),out,'gatedfix-verifier:1',False)
