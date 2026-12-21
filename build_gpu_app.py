import base64, json
import numpy as np
W=np.load("gpu_weights_v17.npz")
vocab=json.load(open("gpu_vocab.json"))["vocab"]
bpe=json.load(open("bpe_gpu.json"))
P={}
P["tok_emb"]=W["tok.weight"]; P["pos_emb"]=W["pos.weight"]
for i in range(6):
    p=f"blocks.{i}."
    P[f"l{i}_ln1_g"]=W[p+"ln1.weight"]; P[f"l{i}_ln1_b"]=W[p+"ln1.bias"]
    qkv=W[p+"attn.in_proj_weight"]; bias=W[p+"attn.in_proj_bias"]
    P[f"l{i}_wq"]=qkv[:256].T; P[f"l{i}_wq_b"]=bias[:256]
    P[f"l{i}_wk"]=qkv[256:512].T; P[f"l{i}_wk_b"]=bias[256:512]
    P[f"l{i}_wv"]=qkv[512:].T; P[f"l{i}_wv_b"]=bias[512:]
    P[f"l{i}_wo"]=W[p+"attn.out_proj.weight"].T; P[f"l{i}_wo_b"]=W[p+"attn.out_proj.bias"]
    P[f"l{i}_ln2_g"]=W[p+"ln2.weight"]; P[f"l{i}_ln2_b"]=W[p+"ln2.bias"]
    P[f"l{i}_w1"]=W[p+"mlp.0.weight"].T; P[f"l{i}_b1"]=W[p+"mlp.0.bias"]
    P[f"l{i}_w2"]=W[p+"mlp.2.weight"].T; P[f"l{i}_b2"]=W[p+"mlp.2.bias"]
P["lnf_g"]=W["lnf.weight"]; P["lnf_b"]=W["lnf.bias"]
P["lm_head"]=W["head.weight"].T; P["lm_b"]=W["head.bias"]
weights,shapes,scales={},{},{}
for name,arr in P.items():
    arr=np.asarray(arr,dtype=np.float32)
    scale=float(np.max(np.abs(arr))/127) if arr.size and np.max(np.abs(arr))>0 else 1.0
    q=np.clip(np.round(arr/scale),-127,127).astype(np.int8)
    weights[name]=base64.b64encode(q.tobytes()).decode()
    shapes[name]=list(arr.shape); scales[name]=scale
data={"vocab":vocab,"merges":bpe["merges"],
 "config":{"d":256,"heads":8,"layers":6,"block":64,"ffn":1024},
 "shapes":shapes,"weights":weights,"scales":scales,"quant":"int8"}
html=open("app_template.html").read()
html=html.replace("/*__ARIVU_DATA__*/null",json.dumps(data))
open("arivu-app.html","w").write(html)
print("built MB",len(html)/1e6)
