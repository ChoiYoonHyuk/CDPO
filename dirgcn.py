"""Certify the paper's marked-contact three-layer Dir-GCN on ogbn-arxiv."""
import argparse
from collections import deque
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components, maximum_flow

def matrix(n,l,r):
    return sp.csr_matrix((np.ones(len(l)),(l,r)),shape=(n,n))


def witness(n,l,r,out):
    """Match each unilateral edge to its tail, after forced assignments."""
    m=len(l)
    sizes=np.bincount(np.r_[l,r],minlength=n)
    ptr=np.r_[0,np.cumsum(sizes)]
    order=np.argsort(np.r_[l,r],kind="stable")%m
    rem=sizes.copy(); q=out.copy()
    sign=np.zeros(m,np.int8)
    queue=deque(np.flatnonzero((q==0)|(q==rem)))
    while queue:
        i=queue.popleft()
        if not rem[i]:continue
        outward=bool(q[i])
        assert q[i]==0 or q[i]==rem[i]
        es=order[ptr[i]:ptr[i+1]]; es=es[sign[es]==0]
        others=np.where(l[es]==i,r[es],l[es])
        sign[es]=np.where((l[es]==i)==outward,1,-1)
        q[i]=0;rem[i]=0;rem[others]-=1
        if not outward:q[others]-=1
        queue.extend(others[(rem[others]>0)&((q[others]==0)|(q[others]==rem[others]))])
    still=np.flatnonzero(sign==0); active=np.flatnonzero(rem)
    if len(still):
        a=np.searchsorted(active,l[still]);b=np.searchsorted(active,r[still])
        es=len(active)+np.arange(len(a));s=len(active)+len(a);t=s+1
        aa=np.r_[np.full(len(a),s),es,es,np.arange(len(active))]
        bb=np.r_[es,a,b,np.full(len(active),t)]
        cap=sp.csr_matrix((np.r_[np.ones(3*len(es),np.int32),q[active].astype(np.int32)],(aa,bb)),shape=(t+1,t+1))
        flow=maximum_flow(cap,s,t)
        assert flow.flow_value==len(es)
        sign[still]=np.where(np.asarray(flow.flow[es,a]).ravel()==1,1,-1)
    u=np.where(sign==1,l,r);v=np.where(sign==1,r,l)
    assert np.array_equal(np.bincount(u,minlength=n),out)
    _,comp=connected_components(matrix(n,u,v),directed=True,connection="strong")
    dom=np.where(comp[l]==comp[r],3,np.where(sign==1,1,2)).astype(np.uint8)
    return dom,sign


class Channel:
    def __init__(self,n,l,r,dom,out,reverse=False):
        cf=(dom&2)==0; cr=(dom&1)==0
        pf=(dom&5)!=0; pr=(dom&6)!=0
        if reverse: cf,cr,pf,pr=cr,cf,pr,pf
        self.fixed=matrix(n,np.r_[l[cf],r[cr]],np.r_[r[cf],l[cr]])
        of=pf&~cf; ore=pr&~cr
        self.optional=matrix(n,np.r_[l[of],r[ore]],np.r_[r[of],l[ore]])
        self.degree=out
        self.take=out-np.diff(self.fixed.indptr)
        count=np.diff(self.optional.indptr)
        assert np.all((0<=self.take)&(self.take<=count))
        self.needed=np.flatnonzero(self.take)
        self.norm=np.maximum(1,out)
        self.unresolved=(self.take>0)&(self.take<count)
    def interval(self,lo,hi):
        lower=self.fixed@lo; upper=self.fixed@hi
        for row in self.needed:
            k=self.take[row]
            cols=self.optional.indices[self.optional.indptr[row]:self.optional.indptr[row+1]]
            if k==len(cols):
                lower[row]+=lo[cols].sum(0);upper[row]+=hi[cols].sum(0)
            else:
                lower[row]+=np.partition(lo[cols],k-1,axis=0)[:k].sum(0)
                upper[row]+=np.partition(hi[cols],len(cols)-k,axis=0)[-k:].sum(0)
        lower/=self.norm[:,None]; upper/=self.norm[:,None]
        # Binary64 allowance for CSR accumulation, an optional sum, their addition and division.
        maxval=max(np.abs(lo).max(),np.abs(hi).max(),1.)
        slack=(16*np.finfo(float).eps*maxval*(self.degree+4))[:,None]
        return lower-slack,upper+slack


def project(lo,hi,w):
    positive=np.maximum(w,0); negative=np.minimum(w,0)
    low=lo@positive+hi@negative
    high=hi@positive+lo@negative
    bound=max(np.abs(lo).max(),np.abs(hi).max(),1.)*abs(w).sum(0)
    slack=16*np.finfo(float).eps*(w.shape[0]+4)*np.maximum(bound,1.)
    return low-slack,high+slack


def positive_scale(lo, hi, factor):
    """Outward-rounded products with a nonnegative reciprocal square-root factor."""
    low = lo * factor[:, None]
    high = hi * factor[:, None]
    pad = 16 * np.finfo(float).eps * np.maximum(1., np.maximum(np.abs(low), np.abs(high)))
    return low - pad, high + pad


def inverse_root(degree):
    result = np.zeros(len(degree))
    pos = degree > 0
    result[pos] = 1. / np.sqrt(degree[pos])
    return result


def marked_channels(public):
    """Build outgoing and incoming bounds using only released contacts and counts."""
    n = int(public["n"])
    left, right = public["left"], public["right"]
    ml, mr = public["mutual_left"], public["mutual_right"]
    mutual = np.bincount(np.r_[ml, mr], minlength=n)
    do = public["out"] + mutual
    di = np.bincount(np.r_[left, right], minlength=n) - public["out"] + mutual
    l, r = np.r_[left, ml], np.r_[right, mr]
    order = np.argsort(l.astype(np.int64) * n + r)
    domain, _ = witness(n, left, right, public["out"])
    roles = np.r_[domain, np.full(len(ml), 4, np.uint8)][order]
    out = Channel(n, l[order], r[order], roles, do)
    inc = Channel(n, l[order], r[order], roles, di, reverse=True)
    return (("out", out, inverse_root(di), np.sqrt(do)),
            ("in", inc, inverse_root(do), np.sqrt(di)))


def lower_margins(x, test, channels, weights, key):
    """Run the three frozen layers and return nominated winners and margin bounds."""
    depth = 3
    lo, hi = x, x
    for layer in range(depth):
        added = []
        for channel, bounds, neighbor_scale, target_scale in channels:
            prefix = f"{key}_{layer}_{channel}"
            w = weights[prefix+"_w"].astype(float).T
            b = weights[prefix+"_b"].astype(float)
            vmin, vmax = project(lo,hi,w)
            vmin, vmax = positive_scale(vmin,vmax,neighbor_scale)
            vmin, vmax = bounds.interval(vmin,vmax)
            vmin, vmax = positive_scale(vmin,vmax,target_scale)
            added.append((vmin+b,vmax+b))
        lo = .5*added[0][0] + .5*added[1][0]
        hi = .5*added[0][1] + .5*added[1][1]
        # Allow rounding in adding branch biases and averaging.
        scale = max(1.,*(np.abs(value).max() for pair in added for value in pair))
        pad = 32*np.finfo(float).eps*scale
        lo -= pad; hi += pad
        if layer+1 < depth:
            np.maximum(lo,0,out=lo); np.maximum(hi,0,out=hi)
    low = lo[test]; high = hi[test].copy()
    winner = low.argmax(1)
    idx = np.arange(len(test))
    high[idx,winner] = -np.inf
    margin = low[idx,winner] - high.max(1)
    return winner, margin


def replay(archive, evidence, seeds):
    expected = "49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276"
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("The supplied file does not match the official ogbn-arxiv ZIP.")
    with ZipFile(archive) as z, z.open("arxiv/raw/node-feat.csv.gz") as raw:
        with gzip.GzipFile(fileobj=raw) as features:
            x = np.loadtxt(features, delimiter=",", dtype=np.float32).astype(float)

    with ZipFile(evidence) as z:
        with np.load(BytesIO(z.read("ogb/public_graph.npz"))) as public:
            channels = marked_channels(public)
            test = public["test"]
        with np.load(BytesIO(z.read("dirgnn/weights.npz"))) as weights, np.load(
                BytesIO(z.read("dirgnn/bounds.npz"))) as reference:
            for seed in seeds:
                key = f"d3s{seed}"
                winner, margin = lower_margins(x, test, channels, weights, key)
                certified = margin > 1e-9
                archived = reference[f"marked_{key}_margin"] > 1e-9
                reference_winners = reference[f"marked_{key}_candidate"]
                if (not np.array_equal(certified, archived)
                        or not np.array_equal(winner[certified], reference_winners[archived])):
                    raise RuntimeError(f"Certificate mismatch for {key}")
                print(f"{key}: {certified.sum():,}/{len(test):,} certified "
                      f"({certified.mean():.2%})")


def example():
    """Both orientations of the unit-degree triangle have the same winner."""
    edges = np.array([[0, 1], [0, 2], [1, 2]])
    empty = np.array([], dtype=int)
    public = dict(n=3, left=edges[:, 0], right=edges[:, 1], out=np.ones(3, int),
                  mutual_left=empty, mutual_right=empty)
    x = np.array([[1.0], [2.0], [3.0]])
    weights = {}
    for layer in range(3):
        for channel in ("in", "out"):
            prefix = f"triangle_{layer}_{channel}"
            weights[prefix + "_w"] = np.array([[1.], [-1.]]) if layer == 2 else np.ones((1, 1))
            weights[prefix + "_b"] = np.zeros(len(weights[prefix + "_w"]))
    winner, margin = lower_margins(x, np.arange(3), marked_channels(public), weights, "triangle")
    if not ((winner == 0).all() and (margin > 1e-9).all()):
        raise RuntimeError("Unexpected triangle verdict")
    print("Three-layer example: 3/3 triangle vertices certified as class 0.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arxiv", type=Path, help="Official OGB arxiv.zip")
    parser.add_argument("--evidence", type=Path, help="Graph_Reproducibility_Evidence.zip")
    parser.add_argument("--seed", type=int, nargs="+", choices=(124, 125, 126), default=(124, 125, 126))
    args = parser.parse_args()
    if args.arxiv is None and args.evidence is None:
        example()
    elif args.arxiv is not None and args.evidence is not None:
        replay(args.arxiv, args.evidence, args.seed)
    else:
        parser.error("For the benchmark, pass both --arxiv and --evidence.")
