"""Train on MNIST, export fixed-point ROMs and one golden simulation sample."""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
RTL = ROOT / 'rtl'
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,8,3,padding=1)
        self.conv2=nn.Conv2d(8,16,3,padding=1)
        self.fc=nn.Linear(784,10)
    def forward(self,x):
        x=F.max_pool2d(F.relu(self.conv1(x)),2)
        x=F.max_pool2d(F.relu(self.conv2(x)),2)
        return self.fc(x.flatten(1))

def exponent(x):
    return max(-20,min(20,math.floor(math.log2(127/max(float(x),1e-12)))))
def quant(x,e):
    return torch.round(x*(2.0**e)).clamp(-127,127).to(torch.int64)
def write_mem(name,x,bits):
    mask=(1<<bits)-1
    (RTL/name).write_text(''.join(f'{int(v)&mask:0{bits//4}x}\n' for v in x.flatten().tolist()))
def params(layer,ei):
    ew=exponent(layer.weight.detach().abs().max())
    w=quant(layer.weight.detach(),ew)
    b=torch.round(layer.bias.detach()*(2.0**(ei+ew))).to(torch.int64)
    if b.abs().max()>=2**31: raise ValueError('bias overflow')
    return w,b,ew

def relu_quant(x,shift):
    x=x.clamp_min(0)
    if shift>0: x=(x+(1<<(shift-1)))>>shift
    elif shift<0: x=x<<(-shift)
    return x.clamp_max(127)

def golden(x,weights,biases,shifts):
    x=quant(x,7)
    for w,b,s in zip(weights[:2],biases[:2],shifts):
        # float64 represents these small integer sums exactly; cast back before rounding.
        a=F.conv2d(x.double(),w.double(),b.double(),padding=1).to(torch.int64)
        a=relu_quant(a,s)
        x=F.max_pool2d(a.double(),2).to(torch.int64)
    return F.linear(x.flatten(1).double(),weights[2].double(),biases[2].double()).to(torch.int64)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--epochs',type=int,default=3)
    args=parser.parse_args(); torch.manual_seed(1)
    train=datasets.MNIST(ROOT/'data',train=True,download=True,transform=transforms.ToTensor())
    test=datasets.MNIST(ROOT/'data',train=False,download=True,transform=transforms.ToTensor())
    loader=torch.utils.data.DataLoader(train,batch_size=128,shuffle=True)
    model=Model(); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for ep in range(args.epochs):
        model.train(); total=0; correct=0
        for x,y in loader:
            opt.zero_grad(); out=model(x); loss=F.cross_entropy(out,y); loss.backward(); opt.step()
            total+=len(y); correct+=int((out.argmax(1)==y).sum())
        print(f'epoch {ep+1}: train accuracy {correct/total:.4f}')
    model.eval(); torch.save(model.state_dict(),ROOT/'mnist_cnn.pt')
    with torch.no_grad():
        cal=train.data[:2048].unsqueeze(1).float()/255
        a1=F.max_pool2d(F.relu(model.conv1(cal)),2)
        a2=F.max_pool2d(F.relu(model.conv2(a1)),2)
        e1,e2=exponent(a1.max()),exponent(a2.max())
        w1,b1,ew1=params(model.conv1,7)
        w2,b2,ew2=params(model.conv2,e1)
        wf,bf,ewf=params(model.fc,e2)
        shifts=[7+ew1-e1,e1+ew2-e2]
        if any(abs(s)>30 for s in shifts): raise ValueError('unsupported shift')
        # Worst-case bound checks ensure the signed int32 accumulators cannot overflow.
        for w,b in [(w1,b1),(w2,b2),(wf,bf)]:
            bound=w.abs().reshape(w.shape[0],-1).sum(1)*127+b.abs()
            if bound.max()>=2**31: raise ValueError('accumulator overflow')
        for prefix,w,b in [('conv1',w1,b1),('conv2',w2,b2),('fc',wf,bf)]:
            write_mem(prefix+'_weight.mem',w,8); write_mem(prefix+'_bias.mem',b,32)
        (RTL/'mnist_params.vh').write_text(f'`ifndef MNIST_PARAMS_VH\n`define MNIST_PARAMS_VH\n`define MNIST_C1_SHIFT ({shifts[0]})\n`define MNIST_C2_SHIFT ({shifts[1]})\n`endif\n')
        weights=[w1,w2,wf]; biases=[b1,b2,bf]
        x=test.data[:128].unsqueeze(1).float()/255; y=test.targets[:128]
        pred=golden(x,weights,biases,shifts).argmax(1)
        print('FP32 accuracy (first 128):',float((model(x).argmax(1)==y).float().mean()))
        print('INT8 accuracy (first 128):',float((pred==y).float().mean()))
        write_mem('sample_image.mem',quant(x[:1],7),8)
        write_mem('sample_expected.mem',pred[:1],8)
        notebook=json.loads((ROOT/'mnist_inference.ipynb').read_text(encoding='utf-8'))
        sample=[f'SAMPLE_PIXELS = {test.data[0].flatten().tolist()}\n',f'SAMPLE_LABEL = {int(y[0])}\n',f'GOLDEN_PREDICTION = {int(pred[0])}\n']
        notebook['cells'][3]['source']=sample
        (ROOT/'mnist_inference.ipynb').write_text(json.dumps(notebook,indent=1),encoding='utf-8')
        print('Export finished. Golden prediction:',int(pred[0]),'true label:',int(y[0]))
if __name__=='__main__': main()
