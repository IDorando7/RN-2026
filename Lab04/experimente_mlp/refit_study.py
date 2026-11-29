"""Comparație fixată: selecție pe inner-val, evaluare refit pe outer-val.

Nu folosește test.npz sau etichete externe. Modelul este 784-100-10 în NumPy.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--noise', type=float, required=True)
    parser.add_argument('--split', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--nested', action='store_true')
    parser.add_argument('--extra-rates', action='store_true')
    parser.add_argument('--refit-rate', type=float, default=.005)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    limiter = threadpool_limits(1, user_api='blas')
    started = time.perf_counter()
    base = Path(__file__).resolve().parents[1]
    with np.load(base/'train.npz') as data:
        images, labels = data['data'], data['labels']
    outer_train, outer_val = train_test_split(np.arange(len(labels)), test_size=.2,
                                             random_state=args.split, stratify=labels)
    if args.nested:
        ti, vi = train_test_split(outer_train, test_size=.2, random_state=1,
                                 stratify=labels[outer_train])
    else:
        ti, vi = outer_train, outer_val

    def preprocess(rows):
        x = (rows.astype(np.float32)/255.0)**.5
        x *= 10.0/(np.linalg.norm(x, axis=1, keepdims=True)+1e-8)
        return x

    xt, xv = preprocess(images[ti]), preprocess(images[vi])
    mean = xt.mean(0)
    xt -= mean
    xv -= mean
    yt, yv = labels[ti], labels[vi]
    rng = np.random.default_rng(42)
    params = [(rng.standard_normal((784,100))*np.sqrt(2/784)).astype(np.float32),
              np.zeros(100,np.float32),
              (rng.standard_normal((100,10))*np.sqrt(2/110)).astype(np.float32),
              np.zeros(10,np.float32)]
    nb = json.loads((base/'homework3-Savarina-Kaggle.ipynb').read_text())
    scope = {'np':np, 'params':params, 'l2':.0001}
    for cell in (8,10,12):
        exec(''.join(nb['cells'][cell]['source']), scope)
    forward, backward, evaluate = (scope[k] for k in ('forward','backward','evaluate'))
    velocity = [np.zeros_like(p) for p in params]
    ema = [p.copy() for p in params]

    def train_epoch(x, y, rate, random):
        order = random.permutation(len(y))
        for start in range(0,len(y),128):
            ix = order[start:start+128]
            xb = x[ix] + random.standard_normal((len(ix),784),dtype=np.float32)*args.noise
            h,_,probs = forward(xb)
            grads = backward(xb,y[ix],h,probs)
            for p,g,v,a in zip(scope['params'],grads,velocity,ema):
                v *= .9
                v += g
                p -= rate*v
                a *= .995
                a += .005*p

    best = (-1., -float('inf'))
    for epoch in range(1,args.epochs+1):
        rate = .05*(.02+.98*.5*(1+np.cos(np.pi*(epoch-1)/args.epochs)))
        train_epoch(xt,yt,rate,rng)
        if epoch==1 or epoch%5==0 or epoch==args.epochs:
            for source,candidate in [('raw',scope['params']),('ema',ema)]:
                loss,acc = evaluate(xv,yv,candidate)
                if (acc,-loss)>best:
                    best = acc,-loss
                    chosen = [p.copy() for p in candidate]
                    chosen_epoch,chosen_source = epoch,source
        if epoch==1 or epoch%50==0 or epoch==args.epochs:
            print(args.noise,args.nested,epoch,'best',best,'seconds',round(time.perf_counter()-started,1),flush=True)
    tl,ta = evaluate(xt,yt,chosen)
    result = dict(noise=args.noise,split=args.split,nested=args.nested,epochs=args.epochs,
                  refit_rate=args.refit_rate,selection_accuracy=best[0],selection_loss=-best[1],best_epoch=chosen_epoch,
                  best_source=chosen_source,train_accuracy=ta,train_loss=tl)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.output.with_name(args.output.stem+'_checkpoint.npz'),
             **dict(zip(('W1','b1','W2','b2'),chosen)),pixel_mean=mean,
             train_indices=ti,selection_indices=vi,outer_indices=outer_val)
    if args.nested:
        xo = preprocess(images[outer_val])-mean
        yo = labels[outer_val]
        loss,acc = evaluate(xo,yo,chosen)
        result['outer_before'] = dict(accuracy=acc,loss=loss)
        predictions = {'before':np.concatenate([forward(xo[s:s+1024],chosen)[2].argmax(1) for s in range(0,len(yo),1024)])}
        branches = [('control',ti,args.refit_rate),('refit',outer_train,args.refit_rate)]
        if args.extra_rates:
            branches += [('refit_lr010',outer_train,.01),('refit_lr020',outer_train,.02)]
        for name,ids,initial_rate in branches:
            x = preprocess(images[ids])-mean
            y = labels[ids]
            scope['params'] = [p.copy() for p in chosen]
            velocity = [np.zeros_like(p) for p in chosen]
            ema = [p.copy() for p in chosen]
            random = np.random.default_rng(123)
            for epoch in range(1,21):
                rate = .001+(initial_rate-.001)*.5*(1+np.cos(np.pi*(epoch-1)/19))
                train_epoch(x,y,rate,random)
            loss,acc = evaluate(xo,yo,ema)
            result['outer_'+name] = dict(accuracy=acc,loss=loss)
            predictions[name] = np.concatenate([forward(xo[s:s+1024],ema)[2].argmax(1) for s in range(0,len(yo),1024)])
            print(name,result['outer_'+name],flush=True)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        np.savez(args.output.with_suffix('.npz'),indices=outer_val,labels=yo,**predictions)
    result['seconds'] = time.perf_counter()-started
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT',result,flush=True)


if __name__=='__main__':
    main()
