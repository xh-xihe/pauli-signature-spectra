"""Explicit frames for selected rows of Table IV. All inputs t are squared scores."""
import math
import numpy as np
from .verify_asym52_K3_family import numeric_family
from symmetry import operator_word

def ket(s):
    return np.eye(1 << len(s),dtype=complex)[:,int(s,2)]

def analytical_frame(case,mode,t):
    if t is None or mode!="unconstrained":
        return None
    if case.name=="5_3_r2" and 0<=t<=2/9:
        a = math.acos(math.sqrt(min(1.,9*t/2)))/2
        return numeric_family(a,a)
    if case.name=="5_2_r3" and t==1:
        p=np.eye(32,dtype=complex)
        for gen in ("ZIYZX","XZXZI","IXZZY","ZIYIX"):
            p=p @ ((np.eye(32)+operator_word(tuple(gen)))/2)
        values,basis=np.linalg.eigh(p)
        return basis[:,values>.5]
    if case.n==5 and case.family=="d2" and case.k<=4 and 0<=t<=1:
        source = np.column_stack([(ket(w)+ket(format(15-int(w,2),"04b")))/math.sqrt(2)
                                  for w in ("0000","0011","0101","0110")[:case.k]])
        w = np.array([[1,0],[0,0],[0,math.sqrt(t)],[0,math.sqrt(1-t)]])
        return np.kron(w,np.eye(8)) @ source
    if case.name=="5_2_r2" and 2<=t<=3:
        # Appendix E gives s=1+2(1-4u)^2+2(4u)^2, 0<=u<=1/4.
        u=(1-math.sqrt(t-2))/8
        words=("00110","01001","01100","10001","10100","11011")
        coeff=(.5,math.sqrt(u),math.sqrt(.25-u),math.sqrt(.25-u),math.sqrt(u),.5)
        v=sum(c*ket(w) for c,w in zip(coeff,words))
        w=v[::-1].copy()
        w[1::2]*=-1
        return np.column_stack([v,w])
    return None
