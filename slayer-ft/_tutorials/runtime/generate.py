"""Generate a continuation with the native base plus a trusted poetry adapter."""
import argparse,contextlib,hashlib,json,pathlib,sys
import torch
from tokenizers import Tokenizer
from common import load_base,attach
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from sampling import penalize_repetition
p=argparse.ArgumentParser();p.add_argument('--adapter',required=True);p.add_argument('--tokenizer',default=str(pathlib.Path(__file__).with_name('tokenizer.json')));p.add_argument('--opening',default='The night');p.add_argument('--tokens',type=int,default=256);p.add_argument('--temperature',type=float,default=1.0);p.add_argument('--repetition-penalty',type=float,default=1.1);p.add_argument('--seed',type=int,default=1234);a=p.parse_args()
assert a.temperature>0 and a.tokens>0
ck=torch.load(a.adapter,map_location='cpu',weights_only=True)
assert hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest()==ck['tokenizer_sha256']
device='cuda' if torch.cuda.is_available() else 'cpu';model,_=load_base(ck['recipe'],device);attach(model,ck['recipe'])
expected={n for n,p in model.named_parameters() if p.requires_grad};assert set(ck['adapters'])==expected
model.load_state_dict(ck['adapters'],strict=False);model.eval();t=Tokenizer.from_file(a.tokenizer);torch.manual_seed(a.seed)
seq=[0]+t.encode(a.opening,add_special_tokens=False).ids;generated=[]
for i in range(a.tokens):
 with torch.no_grad(),torch.autocast(device,dtype=torch.bfloat16):logits,_=model(torch.tensor([seq[-1024:]],device=device))
 logits=logits[:,-1].float()/a.temperature;penalize_repetition(logits,seq,a.repetition_penalty,first_text_id=1)
 if i<16:logits[:,0]=-float('inf')
 logits[logits<logits.topk(50).values[:,-1:]]=-float('inf');n=int(torch.multinomial(logits.softmax(-1),1))
 if n==0:break
 seq.append(n);generated.append(n)
print(a.opening+t.decode(generated))
