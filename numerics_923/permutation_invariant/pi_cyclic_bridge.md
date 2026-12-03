# An explicit nine-qubit code and its deformation

Write $D_w$ for the normalized nine-qubit Dicke state of weight $w$. Put
$$
r=(4+9\sqrt{11})/25,\qquad
(a,b,c)=\frac{(1,\sqrt{8r/5},r)}{\sqrt{1+8r/5+r^2}}.
$$
The orthonormal codewords
$$
u=aD_1+bD_4+cD_7,\qquad v=-cD_2+bD_5-aD_8
$$
give a permutation-invariant code with squared signature $s=A_1+A_2=987/8-33\sqrt{11}$.

Let $\Theta$ be the nine-qubit spin flip, the antiunitary operator that sends a computational string of weight $w$ to its complement with sign $(-1)^w$. Then $v=\Theta u$ and $\Theta^2=-I$. In the basis $u,\Theta u$ the spin flip changes the sign of each traceless logical Pauli. A Hermitian operator commuting with $\Theta$ therefore compresses to a scalar on this plane. This handles every weight-two Pauli.

For the one-body Paulis, permutation symmetry reduces the equations to the collective spin components. The diagonal $Z$ expectation vanishes because $7a^2+b^2-5c^2=0$. The only surviving logical transition changes weight by one, and its amplitude is proportional to $-8ac+5b^2=0$. These identities follow from $b^2=8ac/5$ and $25r^2-8r-35=0$. Mixed pair correlations vanish. Support in the symmetric two-qubit sector and invariance under a collective rotation by $2\pi/3$ give the diagonal pair correlations
$$
t=\langle Z_iZ_j\rangle=\tfrac54-\tfrac13\sqrt{11},\qquad
\langle X_iX_j\rangle=\langle Y_iY_j\rangle=(1-t)/2.
$$
Thus $s=36[t^2+(1-t)^2/2]=987/8-33\sqrt{11}\approx13.92638191827$.

## A continuous interval below this value

Label the nine sites cyclically and encode subsets by their binary masks. Mark the cyclic shifts of masks $15,51,75,85$, giving 36 marked weight-four strings. Let $z=e^{i\theta}$, $0\le\theta\le\pi$, and let $m(S)$ equal one when $S$ is marked and zero otherwise. Among the 630 ordered pairs $(S,T)$ of disjoint four-subsets, respectively 324, 252 and 54 have zero, one and two marked members. Their mean phase is
$$
g=\frac{18+14z+3z^2}{35},\qquad \Re g\ge1/35.
$$
Set $q=8/(5|g|)$ and $r=(q+\sqrt{q^2+140})/10$. Use $(a,b,c)=(1,\sqrt{qr},r)/\sqrt{1+qr+r^2}$. Within the weight-four component of $u$, multiply the amplitude of $S$ by $z^{m(S)}e^{-i\arg(g)/2}$. The positive real part of $g$ ensures continuity of its phase. Set $v=\Theta u$.

Cyclic permutation symmetry makes the one-body constraints identical at every site. The weight classes modulo three eliminate the diagonal $X,Y$ and off-diagonal $Z$ terms and one orientation of the logical raising/lowering transition. In the surviving collective transition, the weight-one/seven contributions sum to $-8ac$. The weight-four/four contribution sums over disjoint four-subsets whose union omits the flipped qubit. Multiplication by the common phase turns their mean into $|g|$, so this contribution equals $5|g|b^2$. These terms cancel. The diagonal identity $7a^2+b^2-5c^2=0$ still holds. Spin flip continues to give scalar compression for every weight-two Pauli. Hence every code in the family detects all errors of weight at most two.

At $\theta=\pi$, the signed exchange sums for the four cyclic site separations are $(m_1,m_2,m_3,m_4)=(3,3,-1,3)$. For separation $j$, this sum runs over the 35 four-subsets $S$ containing site zero and omitting site $j$. Each summand is $(-1)^{m(S)+m(T)}$, where $T$ is obtained by exchanging those two sites. The exchange coherence between $|01\rangle$ and $|10\rangle$ for separation $j$ is
$$
h_j=a^2/9+7c^2/36+m_j b^2/126.
$$
Every pair has $ZZ$ coefficient $t=(49a^2+b^2+25c^2-9)/72$. Each separation accounts for nine unordered pairs, and its $XX$ and $YY$ coefficients are both $2h_j$. Substitution gives
$$
s(\pi)=36t^2+72\sum_{j=1}^4 h_j^2
=\frac{299333}{113400}-\frac{3299\sqrt{51}}{14175}
\approx0.97756984933.
$$
Continuity supplies every squared signature between $s(\pi)$ and $987/8-33\sqrt{11}$. This interval overlaps any established interval containing $[0,1]$. Whether a different code has a larger squared signature remains open.

## Verification and search

The first command enumerates the disjoint-pair and signed exchange counts, checks both endpoint formulas symbolically, exports the endpoint frames, and evaluates all 351 weight-one and weight-two Pauli compressions at 17 sample angles. The second command makes 164 independent random starts in the normalized Dicke basis and attempts both optimization directions at each start. Run both from the numerics_923 directory.

~~~sh
python permutation_invariant/pi_cyclic_bridge.py --out results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python permutation_invariant/pi_extrema.py --out results --starts 164 --seed 9237819
~~~

The search accepted 164 maxima and 121 minima at a reduced constraint tolerance of $2\times10^{-10}$. Of the accepted maxima, 163 reached the exact high value to six decimal places. Of the accepted minima, 89 reached $99/8=12.375$. These minimum searches concern permutation-invariant codes. The cyclic deformation leaves that sector, and unrestricted codes also achieve zero. The JSON records retain unsuccessful trials.
