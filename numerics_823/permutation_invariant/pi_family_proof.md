# A one-parameter family of eight-qubit Dicke codes

Let $s=A_1+A_2$, the squared signature norm for all weight-one and weight-two Pauli operators. There is a real-analytic family of permutation-invariant rank-two codes of distance three connecting the Aydin–Alekseyev–Barg (AAB) code at $s=68/7$ to the real parity code with certified squared signature $s_\star\in[9.863213184099290,9.863213184099300]$. It follows that every $s\in[68/7,s_\star]$ is attained by a Dicke code. Combining this with the constructions on the lower interval gives $[0,s_\star]\subseteq\{A_1+A_2\}$ for eight-qubit codes. Global optimality of $s_\star$ remains open. [AAB construction](https://doi.org/10.22331/q-2024-04-30-1321) · [Lower-interval constructions](../families.py) · [Upper-point certificate](pi_certificate.py)

## The family

Let $D_w$ denote the normalized Dicke state of weight $w$. Write the two logical states as

$$
|p_L(t)\rangle=
\sum_{\substack{0\le w\le 8\\ w\equiv p\pmod 2}}
\sqrt{\binom8w}\,z_w(t)|D_w\rangle,\qquad p=0,1 .
$$

Here $z_w$ is the amplitude of each individual computational string of weight $w$. Fix $z_0,z_1,z_2$ real and let $t=-\operatorname{Im}z_7$. The requested path is traversed from the AAB code to the high-scoring code by decreasing $t$ from $T=157\sqrt{19}/3610$ to zero.

The following fourteen quadratic polynomials specify the differential equation for the coefficients. For $0\le a,b\le2$, define

$$
R^{pq}_{ab}(z)=\sum_{\substack{0\le k\le6\\ a+k\equiv p,\ b+k\equiv q\pmod2}}
\binom6k\,\overline{z_{a+k}}\,z_{b+k},\qquad
\Delta_{ab}=R^{00}_{ab}-R^{11}_{ab}.
$$

Set $F=0$ by imposing

$$
\begin{aligned}
 &\Delta_{00}=\Delta_{11}=\Delta_{22}=0,\qquad \Delta_{02}=0,\\
 &R^{01}_{01}=R^{01}_{10}=R^{01}_{12}=R^{01}_{21}=0,\\
 &\sum_{w\,\mathrm{even}}\binom8w|z_w|^2=1 .
\end{aligned}
$$

The three diagonal differences and the last equation are real. Each remaining equality contributes a real and an imaginary equation. These are the entries of the logical two-qubit reduced operators, indexed by the weights $a,b$ of the chosen pair's computational basis strings. Parity and Hermitian conjugation account for all other entries. Equality of traces gives the second codeword's normalization. The parity splitting gives orthogonality. Permutation symmetry then gives the Knill–Laflamme equations on every pair of physical qubits.

In the real coordinate vector $x=(\operatorname{Re}z_0,\ldots,\operatorname{Re}z_8,\operatorname{Im}z_3,\ldots,\operatorname{Im}z_8)$, write $j=13$ with zero-based indexing, so $x_j=-t$. Let $y$ consist of the other fourteen entries in order. With $J=DF$, an explicit rational differential equation for the family is

$$
\frac{dy}{dt}=(J_y(x))^{-1}J_j(x),\qquad x_j=-t.
$$

Both matrices on the right are linear in $x$. Differentiating $F(x(t))$ gives zero. The initial condition below and the proof of regularity determine a unique solution on the entire interval. The evaluator also provides a convergent fixed-point formula for the same coefficients. [Family evaluator and verifier](pi_family.py)

## Exact initial condition at the AAB end

The standard AAB logical words are $(|D_0\rangle+\sqrt2|D_6\rangle)/\sqrt3$ and $(\sqrt2|D_2\rangle-|D_8\rangle)/\sqrt3$. Set $K_2(w)=((8-2w)^2-8)/2$ and

$$
b_w=\frac{1+i(-1)^{w+1}K_2(w)/\sqrt{14}}{8\sqrt6},\quad
g_p=\frac{\overline b_p}{|b_p|},\quad
h=\frac{\overline b_2 b_0}{|b_2||b_0|}.
$$

The initial value is $z_w(T)=b_w g_{w\bmod2} h^{\lfloor w/2\rfloor}$. To obtain $b_w$, choose the two logical eigenstates of the equatorial half-turn at angle $\pi/12$, then apply $H\operatorname{diag}(1,e^{-i\pi/12})$ to each physical qubit. The weight-six Dicke transform uses $K_6(w)=(-1)^w K_2(w)$. The factors $g_p,h$ implement logical phases and a collective axial rotation. In particular $z_0,z_1,z_2$ are positive, and direct evaluation gives $-\operatorname{Im}z_7=157\sqrt{19}/3610$. The anchor verifier checks all two-body reductions and the value $68/7$ symbolically. [Exact anchor formulas](pi_family_anchors.py)

## Uniform proof of existence and continuity

The certificate uses the integer Hessians $H_k$ of the equations, written $F_k(x)=x^T H_kx/2-c_k$. Its data consist of 191 rational vectors of denominator $10^{14}$ at $t=i/1000$ for $0\le i\le190$. These vectors only specify the centers of the proof boxes. Each calculation that proves existence uses exact integers or rational numbers. [Rational nodes](../results/pi_family_nodes.json)

On a cell with nodes $a,b$, let $p(t)$ linearly interpolate the two nodes. The coordinate $p_j(t)=-t$ is exact. Let $P=J_y((a+b)/2)^{-1}$ and $r=10^{-4}$. For fixed $t$ iterate

$$
y_0=p_y(t),\qquad y_{n+1}=y_n-PF(x_n),\qquad (x_{n,y},x_{n,j})=(y_n,-t).
$$

The following explicit bounds prove convergence uniformly. Put $d=b-a$ and $M_k=\sum_l P_{kl} H_l$. The defect of the center is bounded by

$$
\eta=\max_{v\in\{a,b\}}\|PF(v)\|_\infty+
\frac18\max_k|d^TM_kd|.
$$

Indeed, the deviation of any quadratic on a chord from its linear interpolation is bounded by one eighth of its second derivative. A Lipschitz bound for the iteration in the cube $\|y-p_y(t)\|_\infty\le r$ is

$$
L=\max_{v\in\{a,b\}}\|I-PJ_y(v)\|_\infty+
r\max_k\sum_{u,v\ne j}|(M_k)_{uv}|.
$$

Here the matrix infinity norm is the maximum absolute row sum. The first term suffices on the chord because $J$ is affine. The second bounds every free-coordinate perturbation in the cube. The verifier inverts each rational midpoint Jacobian exactly and checks, on each of the 190 cells,

$$
\eta<4\cdot10^{-5},\qquad L<1/3,\qquad \eta+Lr<8\cdot10^{-5}<r.
$$

Thus each map sends its closed cube strictly inside itself and has a unique fixed point there. These fixed points give an explicit convergent construction of $y(t)$. Uniform contraction gives continuity on each closed cell. At a shared endpoint the two cubes coincide, and the fixed-point equations on both sides are exactly $F=0$. Uniqueness in that cube joins the solutions. The bound $\|I-PJ_y\|_\infty<1$ also makes $J_y$ invertible at every root. The real-analytic implicit function theorem therefore applies across the grid points as well.

The exact AAB anchor lies in cell 189 within $3\cdot10^{-5}$ of the interpolant. At $t=0$ the exact high-scoring anchor from the rational point certificate lies within $6\cdot10^{-15}$ of the first node. Both distances are below $r$. Uniqueness identifies both endpoints with the family. For completeness, a further rational bound on each cell gives

$$
\operatorname{Re}\sum_{k=0,2,4}\binom5k\overline{z_k}\,z_{k+3}<-1/10 .
$$

This is a logical cross entry of the three-qubit reduction, so some weight-three error fails detection while all weight-one and weight-two errors are detected. The distance is exactly three.

Finally, $s$ is a continuous polynomial in the real and imaginary amplitudes. The intermediate value theorem gives every value between $68/7$ and $s_\star$, independently of whether the signature is monotone along the path. The lower-interval constructions may use distinct code representatives at their overlaps. The conclusion for the full interval concerns the scalar signature.

## Verification and example

Run from the numerics_823 directory. The first command verifies the continuum and both endpoints. The second writes the two logical words in physical and Dicke coordinates for one interior parameter value. The third finds a code for a prescribed squared signature by bracketing.

```sh
python permutation_invariant/pi_family.py --verify
python permutation_invariant/pi_family.py --t 0.1 --out example.npz
python permutation_invariant/pi_family.py --s 9.812345 --out target.npz
```

The verifier needs NumPy and SymPy. The physical Pauli check used by the evaluator also uses NumPy. The prescribed-score lookup also uses SciPy. [Recorded verification output](../results/pi_family_certificate.txt)
