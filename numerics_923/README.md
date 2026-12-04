# Nine-qubit distance-three signature range

Let $s=A_1+A_2=(\lambda^*)^2$, summed over all 27 weight-one and 324 weight-two Paulis. Nine-qubit rank-two codes of distance exactly three attain every value in

$$
[0,S],\qquad S=\frac{987}{8}-33\sqrt{11}=13.9263819182718\ldots .
$$

The largest value found in the unrestricted search agrees with $S$. A separate certificate bounds the true global maximum above by $15.680236$, leaving a gap. [Physical endpoint code](results/high_endpoint.npz) · [Code at a prescribed signature](interval.py) · [Upper-bound proof](results/bounds_proof.md)

## Three Dicke terms per logical word

Write $D_w$ for a normalized nine-qubit Dicke state. Define

$$
r=\frac{4+9\sqrt{11}}{25},\quad a=(1+8r/5+r^2)^{-1/2},\quad
b=a\sqrt{8r/5},\quad c=ar.
$$

An explicit endpoint code is

$$
|0_L\rangle=a|D_1\rangle+b|D_4\rangle+c|D_7\rangle,\qquad
|1_L\rangle=-c|D_2\rangle+b|D_5\rangle-a|D_8\rangle .
$$

The codewords form a time-reversal pair. For nine spins the antiunitary spin flip $\Theta=(iY)^{\otimes9}K$ squares to $-I$, where $K$ denotes complex conjugation. A Hermitian operator commuting with $\Theta$ compresses to a scalar on any pair $(u,\Theta u)$. Its diagonal elements agree by time reversal, and the off-diagonal element vanishes by the skew symmetry of the form $\langle v,\Theta w\rangle$. Every weight-two Pauli commutes with $\Theta$.

Permutation symmetry lets us check the collective spin for all weight-one conditions. The supports modulo three reduce those conditions to
$7a^2+b^2-5c^2=0$ and $-8ac+5b^2=0$. The first is the vanishing axial moment. The second is the sole potentially nonzero transverse logical transition. Our coefficients solve both. All one-body expectations vanish.

On each pair the common correlation tensor is diagonal with entries $((1-z)/2,(1-z)/2,z)$ and $z=5/4-\sqrt{11}/3$. The axial value follows by averaging $Z_i Z_j$ on each occupied weight. The transverse values agree by invariance under an axial rotation of $2\pi/3$, and their sum with $z$ is one because each physical swap is the identity on the symmetric sector. Summing over all 36 pairs gives $S=36[z^2+(1-z)^2/2]$. The logical expectations of $Z_iZ_jZ_k$ for three distinct sites are opposite and nonzero, equal to $\pm(131/252-\sqrt{11}/7)$. Thus the distance is exactly three.

## Two elementary families covering the scalar interval

**From zero to ten.** Take the pure five-qubit code and four flag qubits. Prepare each flag in $\sqrt{(1+x)/2}|0\rangle+\sqrt{(1-x)/2}|1\rangle$ for $0\le x\le1$. Apply CZ on flag pairs $(1,2)$ and $(3,4)$, then four disjoint CNOTs from the four flags to four distinct core qubits. Conjugating any physical Pauli of weight at most two through the CNOTs gives a core Pauli of weight at most two. Every nonidentity such core Pauli compresses to zero. The surviving signatures are four flag $Z$ expectations $x$, six flag $ZZ$ expectations $x^2$, and four matched flag/core $XX$ expectations $x\sqrt{1-x^2}$. Therefore

$$
s=4x^2+6x^4+4x^2(1-x^2)=8x^2+2x^4.
$$

This gives every value in $[0,10]$. In the implementation's zero-based numbering, the core logical operator $X_0X_3Y_4$ commutes with all four CNOTs, so the distance stays exactly three. [Five-qubit construction and generator](interval.py)

**From $10/3$ to $S$.** Partition the qubits into three triples. Let $\omega=e^{2\pi i/3}$ and $\chi=(|001\rangle+\omega|010\rangle+\omega^2|100\rangle)/\sqrt3$. Set $U=\chi^{\otimes3}$ and $u=(U+X^{\otimes9}U)/\sqrt2$. The frame $C=(u,-\Theta' u)$ uses the spin-flip convention $\Theta' u[i]=(-1)^{\operatorname{wt}(i)}\overline{u[511-i]}$. Its one-body diagonal expectations vanish because the two weight layers are complements. In the off-diagonal logical expectations, an untouched triple gives $\langle\chi,\overline\chi\rangle=0$ whenever the total weights allow a transition. All two-body operators compress scalarly by time reversal. Within a triple the common pair correlation tensor is $-I_3/3$. Between triples only the $ZZ$ coefficient survives, with value $1/9$. There are nine within-triple and 27 between-triple pairs, giving $s(C)=10/3$.

Write $H$ for the symmetric endpoint frame above. The state of each triple in $C$ lies in the orthogonal complement of the symmetric three-qubit sector. Any weight-at-most-two Pauli $E$ leaves one triple untouched, and every vector in $H$ is symmetric on that triple. Consequently $H^\dagger E C=0$, including for $E=I$. This gives the explicit frame

$$
V(t)=\sqrt{1-t}\,C+\sqrt t\,H,\qquad 0\le t\le1 .
$$

Each scalar compression is the corresponding convex combination. If $d=-3+3z$ is the inner product of the two endpoint signature vectors, the exact squared signature is

$$
s(V(t))=(1-t)^2\frac{10}{3}+2t(1-t)d+t^2 S .
$$

By continuity this attains every value between $10/3$ and $S$. For $t>0$, $ZZZ$ on one triple has unequal diagonal logical expectations, since the chiral frame has zero compression there and the cross terms again vanish. The generator uses this second family only for $s>10$. The two scalar intervals overlap. This proves attainability of every scalar in $[0,S]$ without requiring the two chosen frames at $s=10$ to coincide.

A separate construction stays permutation invariant from the nine-qubit GNU code at $s=99/8$ to a code at $S$. It is implemented by the function named kramers_family. Both its endpoint identity and its detection equations follow by substitution in the stated formulas. A cyclic phase deformation provides another bridge away from the symmetric sector. [Permutation-invariant family](families.py) · [Cyclic deformation](permutation_invariant/pi_cyclic_bridge.py)

## Numerical search

The unrestricted solver operates on complex $512\times2$ frames. Twenty independent Haar starts and twelve perturbations of the explicit endpoint were optimized with a target penalty followed by correction of all Knill–Laflamme equations. All saved frames were rechecked with an independent partial-trace implementation. In a blind target sweep the first twelve targets, from zero through 13.925, passed. The four trials at 13.93, 14, 15 and 15.7 failed the joint constraints. Failed target trials are retained in the archive. [Blind starts](results/blind/runs.json) · [Perturbed starts](results/perturbed/runs.json) · [Target sweep](results/targets/runs.json) · [Independent Dicke-basis search](results/pi_extrema_923.json)

## Reproduce

Run the following commands from the numerics_923 directory in a Python 3.12 environment. Each frame has two computational-basis codewords as columns. The requested score is in squared units. The three archive checks recompute the physical metrics and the acceptance decision for every saved trial, including missed targets.

~~~sh
python -m pip install -r ../appendix-f-requirements.txt
python interval.py --verify
python interval.py --s 13.5 --out example.npz
python bounds.py --verify
python search.py --check --out results/blind
python search.py --check --out results/perturbed
python search.py --check --out results/targets
python search.py --out rerun/blind --starts 20 --jobs 5
python search.py --out rerun/perturbed --seed 9237400 --starts 12 --jobs 4 --anchor results/high_endpoint.npz
python search.py --out rerun/targets --seed 9236400 --jobs 4 --targets 0 0.5 1 3 6 9 11 12.375 13 13.8 13.9 13.925 13.93 14 15 15.7
~~~

The unrestricted runs use the shared Pauli routines in the neighboring numerics_823 directory. The search uses spawned workers on Windows and forked workers on Linux and macOS. [Zero code](results/low_endpoint.npz) · [Example at 13.5](results/code_s_13_5.npz) · [Machine-readable results](results/summary.json)
