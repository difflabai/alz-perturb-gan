import json, time, glob, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
WORK="/srv/scratch/cellgemma"
snap=sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--cellgemma-e4b/snapshots/*")))[-1]
print("snapshot:", snap, flush=True)
t0=time.time()
tok=AutoTokenizer.from_pretrained(snap)
model=AutoModelForCausalLM.from_pretrained(snap, device_map="auto", dtype=torch.bfloat16).eval()
load_s=time.time()-t0
print(f"LOAD_SECONDS {load_s:.1f}", flush=True)
cases=json.load(open(f"{WORK}/prompts_ordered.json"))
done=set()
out_path=f"{WORK}/outputs.jsonl"
if os.path.exists(out_path):
    for line in open(out_path):
        if line.strip(): done.add(json.loads(line)["case_id"])
eot_id=tok.convert_tokens_to_ids("<turn|>")
gen_total=0.0
with open(out_path,"a") as out:
    for c in cases:
        if c["case_id"] in done: continue
        if load_s+gen_total>2300:
            print("BUDGET_STOP cumulative would exceed cap", flush=True); break
        torch.manual_seed(0)
        text_in=f"<bos><|turn>user\n{c['prompt']}<turn|>\n<|turn>model\n"
        inputs=tok(text_in, return_tensors="pt", add_special_tokens=False).to(model.device)
        ts=time.time()
        with torch.no_grad():
            o=model.generate(**inputs, max_new_tokens=768, do_sample=True, temperature=0.7,
                             pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot_id])
        dt=time.time()-ts; gen_total+=dt
        new=o[0, inputs["input_ids"].shape[1]:]
        txt=tok.decode(new, skip_special_tokens=True).strip()
        rec=dict(case_id=c["case_id"], seconds=round(dt,1), n_tokens=int(new.shape[0]),
                 hit_cap=int(new.shape[0])>=768, text=txt)
        out.write(json.dumps(rec)+"\n"); out.flush()
        print(f"DONE {c['case_id']} {dt:.1f}s tokens={rec['n_tokens']} cum_gen={gen_total:.0f}s", flush=True)
print(f"TOTAL load={load_s:.0f}s gen={gen_total:.0f}s gpu_wall={load_s+gen_total:.0f}s", flush=True)
