#!/usr/bin/env python3
"""PY//NOVA RLOO-001: audited one-step GROUPED policy-gradient SURROGATE.

This is an experimental policy-gradient pilot, not verified unbiased on-policy
RLOO: original generation used top-k/top-p/temperature/repetition-penalty
sampling, whereas the loss below uses the unwarped model token likelihood.
The original rollout did not preserve the actual prompt token IDs or old
sampling logprobs. Do not claim that this reproduces the behavior distribution.

`audit` is CPU-only and does not import/execute any candidate code.
`token-audit` loads only the pinned tokenizer to validate recorded response IDs.
`train` uses the RTX 5080 to load the *frozen* original NF4/LoRA model and
save a NEW adapter after one conservative optimizer step. Never overwrites.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import re
from pathlib import Path

VERSION = 'pynova_rloo_001_execution_reward_policy_surrogate_v2'
MODEL = 'hkust-nlp/drkernel-8b'
REVISION = '990fe42cd4970686b50d9e84f25043270618ed7f'
EXPECTED_PROTOCOL = 'v2_explicit_attention_eos_topk20_rep1.06_whitespace_stop'
PASS = {'evaluated', 'correctness_verified_benchmark_failed'}
FAILED = {'correctness_failed'}
INVALID_SOURCE = {'missing_or_duplicate_ModelNew_class','top_level_executable_assignment','python_ast_parse_failed:SyntaxError'}
WEIGHTS = {'static': .10, 'semantic': .40, 'gpu': .50}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Not a JSON object: {path}')
    return value


def write_once(path: Path, obj: dict):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def load_evidence(generation: Path, evaluations: Path, reviews_csv: Path):
    g = read_json(generation/'manifest.json')
    if (g.get('model') != MODEL or g.get('model_revision') != REVISION
        or g.get('rollouts_per_task') != 4 or g.get('generation_do_sample') is not True
        or g.get('generation_protocol') != EXPECTED_PROTOCOL):
        raise ValueError('Generation/model/sampler provenance differs from frozen pilot')
    adapter = Path(g['adapter']).expanduser().resolve()
    adapter_file = adapter/'adapter_model.safetensors'
    if not adapter_file.is_file() or file_hash(adapter_file) != g['adapter_sha256']:
        raise ValueError('Frozen original adapter hash mismatch')
    if file_hash(generation/'tasks.jsonl') != g['tasks_sha256']:
        raise ValueError('Task catalog hash mismatch')
    tasks={}
    for line in (generation/'tasks.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        t=json.loads(line)
        tid=t['task_id']
        if tid in tasks or digest(t['prompt'].encode())!=t['prompt_sha256'] or digest(t['reference_source'].encode())!=t['reference_sha256']:
            raise ValueError('Task identity/hash violation: '+str(tid))
        tasks[tid]=t
    with reviews_csv.open(encoding='utf-8-sig', newline='') as f:
        reviews=list(csv.DictReader(f))
    if len(reviews)!=150 or len({x['candidate_id'] for x in reviews})!=150:
        raise ValueError('Expected 150 unique semantic-review records')
    artifacts = {p.stem for p in (generation/'responses').glob('*.json')}
    statics = {p.stem for p in (generation/'static').glob('*.json')}
    executions = {p.stem for p in (evaluations/'records').glob('*.json')}
    ids={x['candidate_id'] for x in reviews}
    # tasks.jsonl is the full immutable *source catalog*. The generation
    # manifest declares a larger planned budget, of which only 150 samples
    # were materialized and independently reviewed. Requiring len(tasks)==150
    # incorrectly rejects this valid pilot; instead bind every reviewed ID
    # to exactly one existing task below, with its hashes checked.
    if ids!=artifacts or ids!=statics or ids!=executions:
        def diff(observed):
            return {'count':len(observed),
                    'missing':sorted(ids-observed)[:12],
                    'unexpected':sorted(observed-ids)[:12]}
        raise ValueError('Candidate ID sets disagree: '+str({
            'reviewed':len(ids),
            'responses':diff(artifacts),
            'static':diff(statics),
            'gpu_results':diff(executions),
        }))
    if len(tasks)<len(ids):
        raise ValueError(f'Task catalog too small: {len(tasks)} for {len(ids)} reviewed candidates')
    rows=[]
    for r in sorted(reviews,key=lambda d:d['candidate_id']):
        cid=r['candidate_id']
        response=read_json(generation/'responses'/f'{cid}.json')
        static=read_json(generation/'static'/f'{cid}.json')
        ev=read_json(evaluations/'records'/f'{cid}.json')
        tid=str(response['task_id'])
        if tid not in tasks:
            raise ValueError(f'Reviewed candidate {cid} references missing catalog task {tid}')
        t=tasks[tid]
        if (ev.get('task_id')!=tid or static.get('task_id')!=tid or
            r['parent_task_id']!=t['parent_task_id'] or
            static.get('reference_sha256')!=t['reference_sha256'] or
            response.get('prompt_sha256')!=t['prompt_sha256'] or
            response.get('model_adapter_sha256')!=g['adapter_sha256'] or
            response.get('generation_protocol')!=EXPECTED_PROTOCOL or
            response.get('response_sha256')!=digest(response['response'].encode()) or
            static.get('response_sha256')!=response['response_sha256'] or
            ev.get('response_file_sha256')!=file_hash(generation/'responses'/f'{cid}.json') or
            ev.get('review_sha256')!=r['candidate_sha256']):
            raise ValueError('Candidate source/prompt/execution identity mismatch: '+cid)
        # Reviewed code hash must refer to the evaluator's exact staged source.
        if (not re.fullmatch('[a-f0-9]{64}', r['candidate_sha256']) or
            (ev.get('hash_check',{}).get('exact_review_sha_match') is not True)):
            raise ValueError('Candidate hash failed review binding: '+cid)
        ids_out=response.get('generated_token_ids')
        if (not isinstance(ids_out,list) or not ids_out or
            any(type(x) is not int or x<0 for x in ids_out)):
            raise ValueError('Invalid generated token trace: '+cid)
        if type(response.get('generated_tokens')) is int and len(ids_out)!=response['generated_tokens']:
            raise ValueError('Generated token count mismatch: '+cid)
        state=ev.get('status')
        worker=ev.get('worker_result') or {}
        if state in PASS:
            if (not ev.get('local_gpu_correctness_verified') or
                worker.get('correctness_passed') is not True or
                ev.get('evaluation_attempted') is not True):
                raise ValueError('Unsupported claimed correctness: '+cid)
            gpu_reward=1.0
        elif state in FAILED:
            if (ev.get('local_gpu_correctness_verified') or
                ev.get('evaluation_attempted') is not True or
                worker.get('correctness_passed') is True):
                raise ValueError('Contradictory failure evidence: '+cid)
            gpu_reward=0.0
        elif state=='policy_blocked':
            if (ev.get('reference_policy_error') or
                str(ev.get('policy_reason','')).startswith('reference_')):
                gpu_reward=None  # Failure to authorize/reference-evaluate is NOT candidate error.
            elif ev.get('policy_reason') in INVALID_SOURCE:
                gpu_reward=0.0
            else:
                gpu_reward=None
        else:
            gpu_reward=None  # Environmental or unsupported result is UNSCORED.
        st=float(static['score'])
        if not 0<=st<=1 or not math.isfinite(st):
            raise ValueError('Invalid static score: '+cid)
        try:
            sem=float(r['weighted_review_score_0_to_10'])
        except (TypeError,ValueError):
            sem=None
        if sem is not None and (not math.isfinite(sem) or not 0<=sem<=10):
            raise ValueError('Invalid semantic score: '+cid)
        group=(t['parent_ast_sha256'], t['prompt_sha256'])
        rows.append({'id':cid,'group':group,'task':t,'response':response,
                     'status':state,'gpu':gpu_reward,'static':st,
                     'semantic':sem,'review_risk':r['risk_triage'],
                     'response_sha256':response['response_sha256'],
                     'source_sha256':r['candidate_sha256']})
    return g,rows


def grouping(rows, reward_type='gpu'):
    groups=defaultdict(list)
    for r in rows: groups[r['group']].append(r)
    if not groups or any(len(v)>4 for v in groups.values()):
        raise ValueError('Invalid within-prompt grouping')
    active=[]; report=[]; excluded=[]
    for key,members in sorted(groups.items()):
        vals=[]
        for r in members:
            gpu=r['gpu']
            if gpu is None or (reward_type=='blend' and r['semantic'] is None):
                v=None
            elif reward_type=='gpu':v=gpu
            elif reward_type=='blend':v=WEIGHTS['static']*r['static']+WEIGHTS['semantic']*(r['semantic']/10)+WEIGHTS['gpu']*gpu
            else:raise ValueError('Unknown reward type')
            vals.append(v)
        good=[(r,v) for r,v in zip(members,vals) if v is not None]
        distinct=len({round(v,9) for _,v in good})
        if len(good)>=2 and distinct>1:
            for r,v in good:
                other=(sum(w for _,w in good)-v)/(len(good)-1)
                active.append({**r,'reward':v,'advantage':v-other})
        else:
            excluded.extend((r['id'],'no_eligible_within_group_contrast') for r in members)
        report.append({'parent':members[0]['task']['parent_task_id'],
                       'size':len(members),'eligible':len(good),
                       'contrast':len(good)>=2 and distinct>1,
                       'passes':sum(r['gpu']==1 for r in members),
                       'unscored':sum(r['gpu'] is None for r in members)})
    return active, report, excluded


def tokenizer_from_pin():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    root=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
    if root.name!=REVISION:raise ValueError('Frozen HF revision mismatch')
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    return root,tokenizer


def audit_tokens(tokenizer, active, cap, thinking):
    valid={}; issues=[]
    for r in active:
        cid=r['id']
        try:
            kw={'enable_thinking': thinking=='on'}
            prompt=tokenizer.apply_chat_template(
                [{'role':'user','content':r['task']['prompt']}],
                tokenize=True,add_generation_prompt=True,**kw)
            if isinstance(prompt,dict):prompt=prompt['input_ids']
            if not isinstance(prompt,list) or not prompt or any(type(x) is not int for x in prompt):
                raise ValueError('Tokenizer did not return prompt IDs')
            out=r['response']['generated_token_ids']
            decoded=tokenizer.decode(out,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            raw=r['response']['response']
            if decoded!=raw:
                # The generation routine may strip whitespace or EOS. Fail closed.
                raise ValueError(f'response_token_decode_mismatch decoded={len(decoded)} raw={len(raw)}')
            total=len(prompt)+len(out)
            if total>cap:
                raise ValueError(f'sequence_exceeds_cap_{total}_gt_{cap}')
            valid[cid]={**r,'prefix':len(prompt),'tokens':prompt+out}
        except Exception as e:
            issues.append({'candidate_id':cid,'issue':str(e)[:180]})
    # Group baseline must be recomputed after filtering. Exclude incomplete groups;
    # otherwise dropping a bad/truncated trace distorts the predeclared baseline.
    all_by_group=defaultdict(list)
    kept_by_group=defaultdict(list)
    for r in active:all_by_group[r['group']].append(r)
    for r in valid.values():kept_by_group[r['group']].append(r)
    accepted=[]
    for group, original in all_by_group.items():
        kept=kept_by_group[group]
        if len(kept)!=len(original):
            issues.append({'group':original[0]['task']['parent_task_id'],
                           'issue':'entire_contrast_group_excluded_due_to_missing_token_trace'})
            continue
        accepted.extend(kept)
    return accepted,issues


def public_info(r):
    return {k:r[k] for k in ('id','status','gpu','static','semantic','reward','advantage','source_sha256')}


def build_plan(args, *, include_tokens):
    generation=Path(args.generation).expanduser().resolve()
    evals=Path(args.evaluations).expanduser().resolve()
    reviews=Path(args.reviews).expanduser().resolve()
    g, rows=load_evidence(generation,evals,reviews)
    active, groups, excluded=grouping(rows,args.reward)
    data={'version':VERSION,'reward_arm':args.reward,'total_candidates':len(rows),
          'total_prompt_groups':len(groups),
          'source_catalog_task_count':len({t['task_id'] for t in [r['task'] for r in rows]}),
          'GPU_status_counts':dict(Counter(r['status'] for r in rows)),
          'unscored_reference_policy_blocked':sum(r['gpu'] is None for r in rows),
          'contrasting_groups_before_token_audit':sum(x['contrast'] for x in groups),
          'active_samples_before_token_audit':len(active),
          'reward_weights':WEIGHTS if args.reward=='blend' else {'gpu_correctness':1.0},
          'sampling_protocol':g['generation_protocol'],
          'policy_gradient_estimator':'group_RLOO_with_unwarped_logprob_surrogate',
          'on_policy_unbiased_claim':False,
          'prompt_token_ids_saved_in_original_rollout':False,
          'source_execution_performed_by_this_script':False,
          'original_adapter_sha256':g['adapter_sha256'],
          'generation_manifest_sha256':file_hash(generation/'manifest.json'),
          'GPU_progress_sha256':file_hash(evals/'progress.json'),
          'review_csv_sha256':file_hash(reviews),
          'active_groups':[x for x in groups if x['contrast']],
          'excluded_count':len(excluded)}
    if include_tokens:
        root,tok=tokenizer_from_pin()
        good, problems=audit_tokens(tok,active,args.max_total_tokens,args.chat_thinking)
        data.update({'tokenizer_revision':root.name,
                     'chat_thinking_assumed':args.chat_thinking,
                     'active_samples_after_token_audit':len(good),
                     'active_groups_after_token_audit':len({r['group'] for r in good}),
                     'token_audit_issues':problems[:120],
                     'token_audit_issue_count':len(problems),
                     'active': [public_info(r) for r in good]})
        return g,data,good,tok,root
    return g,data,active,None,None


def train(args):
    if not args.acknowledge_training:
        raise ValueError('Training requires --acknowledge-training')
    if args.reward not in ('gpu','blend') or not 1e-7<=args.lr<=3e-6:
        raise ValueError('Out-of-bounds reward or learning rate')
    out=Path(args.out).expanduser().resolve()
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise FileExistsError('Use a NEW output directory; original checkpoint is immutable')
    g,plan,active,tok,model_root=build_plan(args,include_tokens=True)
    if len({r['group'] for r in active})<3 or len(active)<8:
        raise ValueError('Insufficient independently contrasted, exact-token replay groups')
    # We do not claim the prompt prefix exactly matches historical generation;
    # original prefix IDs were not recorded. A future rollout must record them.
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if torch.cuda.get_device_capability(0)!=(12,0) or 'RTX 5080' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Unexpected training GPU')
    free,total=torch.cuda.mem_get_info(0)
    if free<args.free_vram_gib*2**30:
        raise RuntimeError(f'Free VRAM {free/2**30:.2f} GiB below {args.free_vram_gib} GiB')
    out.mkdir()
    write_once(out/'initial_plan.json',{**plan,'status':'training_started',
                                      'learning_rate':args.lr,'max_total_tokens':args.max_total_tokens})
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    base=AutoModelForCausalLM.from_pretrained(
        model_root,local_files_only=True,trust_remote_code=False,
        quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,
        attn_implementation='sdpa')
    base.config.use_cache=False
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,
                                         gradient_checkpointing_kwargs={'use_reentrant':False})
    model=PeftModel.from_pretrained(base,Path(g['adapter']),is_trainable=True,
                                  local_files_only=True)
    model.train()
    model.config.use_cache=False
    # Original rollout was generated in eval mode. Disable dropout while
    # retaining gradient checkpointing and gradients for the LoRA parameters.
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):
            module.p=0.0
    params=[p for p in model.parameters() if p.requires_grad]
    if not params:raise RuntimeError('No trainable adapter weights')
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    # Group-balanced: give each prompt equal mass regardless of sampled token count.
    groups=defaultdict(list)
    for r in active:groups[r['group']].append(r)
    if any(abs(sum(x['advantage'] for x in v))>1e-5 for v in groups.values()):
        raise ValueError('RLOO advantages do not sum to zero within a prompt group')
    count=0; running_loss=0.0
    num_groups=len(groups)
    for group,items in sorted(groups.items()):
        for r in sorted(items,key=lambda x:x['id']):
            ids=r['tokens']; prefix=r['prefix']
            if not 0<prefix<len(ids):raise RuntimeError('Bad prompt/response boundaries')
            x=torch.tensor(ids,device='cuda',dtype=torch.long).unsqueeze(0)
            # Qwen3 in Transformers 4.57 supports logits_to_keep; the response
            # suffix needs one extra logit for the first generated token.
            response_length=len(ids)-prefix
            try:
                output=model(input_ids=x,attention_mask=torch.ones_like(x),
                             use_cache=False,logits_to_keep=response_length+1)
            except TypeError:
                output=model(input_ids=x,attention_mask=torch.ones_like(x),
                             use_cache=False)
            returned=output.logits
            if returned.size(1)==response_length+1:
                logits=returned[:,:-1,:]
            elif returned.size(1)==len(ids):
                logits=returned[:,prefix-1:-1,:]
            else:
                raise RuntimeError('Unrecognized model logits_to_keep behavior')
            gold=x[:,prefix:]
            if logits.size(1)!=gold.size(1):raise RuntimeError('Shifted target length mismatch')
            loss=torch.nn.functional.cross_entropy(
                logits.float().reshape(-1,logits.shape[-1]),gold.reshape(-1),reduction='mean')
            # Equivalent to maximizing positive-advantage likelihood and lowering
            # negative-advantage likelihood (per-completion length normalized).
            scale=r['advantage']/(num_groups*len(items))
            objective=scale*loss
            if not torch.isfinite(objective):raise RuntimeError('Nonfinite loss')
            objective.backward()
            running_loss+=float(objective.detach())
            count+=1
            if count%4==0:
                print(f'Backpropagated {count}/{len(active)} completions',flush=True)
            del output,logits,gold,x,loss,objective
    gradnorm=float(torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
    if not math.isfinite(gradnorm) or gradnorm<=0:
        raise RuntimeError('Gradient norm is zero/nonfinite; no update saved')
    optimizer.step()
    folder=out/'final_adapter'
    model.save_pretrained(folder,safe_serialization=True)
    tok.save_pretrained(folder)
    weight=folder/'adapter_model.safetensors'
    report={**plan,'status':'one_experimental_grouped_policy_gradient_step_complete',
            'optimizer_steps':1,'used_groups':len(groups),'used_completions':count,
            'learning_rate':args.lr,'loss_objective_sum':running_loss,
            'grad_norm_before_clipping':gradnorm,
            'new_adapter_sha256':file_hash(weight),
            'new_adapter_path':str(folder),
            'heldout_model_improvement_established':False,
            'independently_verified_RL_advantage':False}
    write_once(out/'training_report.json',report)
    print(json.dumps({'status':report['status'],'used_groups':len(groups),
                      'used_completions':count,'grad_norm':gradnorm,
                      'adapter':str(folder),'sha256':report['new_adapter_sha256']},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','token-audit','train'])
    home=Path.home()/'pynova-training-runs'
    p.add_argument('--generation',default=str(home/'rl500-decoding-v2-pilot'))
    p.add_argument('--evaluations',default=str(home/'rl-gpu-001-full150'))
    p.add_argument('--reviews',default='/mnt/c/Users/marle/Downloads/semantic_reviews_000001-000150_merged.csv')
    p.add_argument('--reward',choices=['gpu','blend'],default='gpu')
    p.add_argument('--chat-thinking',choices=['on','off'],default='off')
    p.add_argument('--max-total-tokens',type=int,default=4096)
    p.add_argument('--lr',type=float,default=1e-6)
    p.add_argument('--seed',type=int,default=20261123)
    p.add_argument('--free-vram-gib',type=float,default=12.0)
    p.add_argument('--out',default=str(home/'rloo-001-gpu-correctness'))
    p.add_argument('--acknowledge-training',action='store_true')
    a=p.parse_args()
    if not 512<=a.max_total_tokens<=8192:
        p.error('Training context cap must be 512-8192')
    if a.action=='train':train(a);return
    g,plan,active,_,_=build_plan(a,include_tokens=a.action=='token-audit')
    print(json.dumps({k:v for k,v in plan.items() if k not in ('active','active_groups')},indent=2))
    if a.action=='audit':
        print('First contrast groups:',[(x['parent'],x['passes'],x['size']) for x in plan['active_groups'][:15]])
        print('No generated code executed; no model weights changed.')
    else:
        print('Token audit only. Historical prompt IDs were not preserved, so exact on-policy reconstruction is NOT established.')


if __name__=='__main__':main()
