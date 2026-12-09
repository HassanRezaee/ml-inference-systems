import json
from inference_lab.benchmark import ARMS, generation_benchmark, load_trial, rows, summarize, workload


def test_paired_workload(assets):
    data=rows(assets/'requests.jsonl')
    a=workload(data,1000,99); b=workload(data,1000,99)
    assert a==b and len(a)==1000 and len({r['id'] for r in a})<=144
    assert a!=workload(data,1000,100)


def test_all_offered_requests_are_denominator():
    rows=[{'status':200,'latency_ms':10,'cached':True,'queue_ms':0,'dispatch_lag_ms':1,'predicted':'a','label':'a'},
          {'status':200,'latency_ms':60,'cached':False,'queue_ms':50,'dispatch_lag_ms':1,'predicted':'b','label':'a'},
          {'status':429,'latency_ms':1,'dispatch_lag_ms':1}]
    s=summarize(rows,1,{'model_items':1,'batches':1,'queue_peak':2},30)
    assert s['slo_fraction_all']==1/3 and s['success_fraction']==2/3
    assert s['throughput_rps']==2 and s['goodput_rps']==1
    assert s['rejected']==1 and s['p95_ms']==57.5


async def test_real_load_smoke(assets,router):
    r,s=await load_trial(router,ARMS[1],rows(assets/'requests.jsonl'),20,0,.25,100,1000)
    assert len(r)==s['requests']==5
    assert s['successes']==5
    assert all(x['input_tokens']>0 for x in r)


def test_generation_smoke(assets,router):
    result=generation_benchmark(assets,router,rows(assets/'requests.jsonl'),1)
    assert len(result)==6
    for k in (16,32,64):
        a,b=[x for x in result if x['prompt_tokens']==k]
        assert a['tokens']==b['tokens']
