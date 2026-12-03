# Upper bound for the nine-qubit squared signature

Every nine-qubit rank-two subspace detecting all weight-one and weight-two Pauli operators satisfies

\[
 A_1+A_2 \le \frac{78401178007519064980429}{5000000000000000000000}
 < 15.680236 .
\]

The certificate consists of 27 linear equalities and a nonnegative rational combination of 81 inequalities. The final verification uses integer arithmetic for all moment coefficients, multipliers, and matrix tests. From the `numerics_923` directory, run `python bounds.py --verify`. The construction below specifies the necessary conditions and the certificate normalization. [Verifier](../bounds.py) · [Dual multipliers and test vectors](bounds_dual.json)

## Pauli moments

Set \(D=2^9\), \(K=2\), and \(\rho=P/K\). For the phase-free Hermitian Pauli labels \(a,b\), write \(E_a E_b\) for their operator product, and write \(a+b\) for its label modulo phase. Set \(\alpha_a=\operatorname{Tr}(\rho E_a)\) and

\[
 X_{ab}=\alpha_a\alpha_b\operatorname{Re}\operatorname{Tr}(\rho E_a E_b).
\]

The matrix \(X\) is positive semidefinite. Indeed the inner products of \(E_a\sqrt\rho\) form a Gram matrix \(G\), and \(X=\operatorname{diag}(\alpha)\operatorname{Re}(G)\operatorname{diag}(\alpha)\). The Pauli matrices divided by \(\sqrt D\) form an orthonormal Hilbert–Schmidt basis, and right multiplication by \(\sqrt\rho\) has norm at most \(1/\sqrt K\). This gives a second positive semidefinite matrix

\[
 (D/K)\operatorname{diag}(X_{aa})-X\succeq 0 .
\]

Average over qubit permutations and over the six permutations of the three Pauli labels at each site. Local Cliffords implement these label permutations up to signs, and all signs cancel in \(X_{ab}\). The average of an entry depends only on the five counts

\[
 t=(t_{00},t_{01},t_{10},t_{11},t_{12}),
\]

where 11 means equal nonidentity labels and 12 means different nonidentity labels. For odd \(t_{12}\), the product is anti-Hermitian and the real entry vanishes. For even \(t_{12}\), the real moment is symmetric in \((a,b,a+b)\), so the counts \((t_{01},t_{10},t_{11})\) can be sorted. This leaves 109 orbit variables \(x_t\). Each satisfies \(|x_t|\le1\) and \(x_{9,0,0,0,0}=1\). The weight enumerator coefficients are \(A_j=\binom9j3^j x_{9-j,0,0,j,0}\).

## Linear equalities and scalar inequalities

Write \(\chi(p,a)=1\) when \(E_p,E_a\) commute and \(-1\) otherwise, and \(F_{pa}=\chi(p,a)/D\). Expanding \(E_p\rho E_p\) in the Pauli basis gives

\[
 (K^2 FXF)_{pq}=K^{-1}\operatorname{Re}\operatorname{Tr}
       (P E_p P E_p E_q P E_q).
\]

If at least two of \(p,q,p+q\) have weight at most two, their compressions are scalar and the right side is \(X_{pq}\). If \(p,q\) anticommute and any one of the three labels has weight at most two, the right side vanishes. For example, after a single scalar compression the remaining trace is purely imaginary: it is a real scalar times the trace of a product of a Hermitian and an anti-Hermitian matrix, or an imaginary scalar times the trace of two Hermitian matrices. The verifier constructs these equalities by multiplying one-site signed counting polynomials. It also uses the normalized MacWilliams equations \(B_j=A_j\) for \(j=0,1,2\) and the scalar inequalities \(A_j\ge0\), \(B_j-A_j\ge0\) and the Rains shadow inequalities \(S_j\ge0\). [Rains, Quantum shadow enumerators](https://arxiv.org/abs/quant-ph/9611001)

## Integer positive-semidefinite cuts

The five one-site orbit matrices have a two-dimensional invariant subspace spanned by the identity label and the normalized uniform sum of the three nonidentity labels. On its two-dimensional orthogonal complement they act by scalars. For formal indeterminates \((a,b,c,d,e)\) in orbit order, the generating matrix restricts to

\[
 T=\begin{pmatrix}a&\sqrt3\,b\\ \sqrt3\,c&d+2e\end{pmatrix},
 \qquad r=d-e
\]

on these two spaces. In the tensor product, take \(k\) scalar factors, \(j\) antisymmetric pairs of two-dimensional factors, and the symmetric subspace of the remaining \(m=9-k-2j\) factors. The resulting block of the orbit generating matrix is \(r^k\det(T)^j\operatorname{Sym}^m(T)\). Coefficient extraction yields a block of the averaged \(X\) by linearity. The same construction applies to \((D/K)\operatorname{diag}(X_{aa})-X\). These restrictions give necessary positivity inequalities. A complete block decomposition is unnecessary for this upper bound. [Anglès Munné, Nemec and Huber, SDP bounds on quantum codes](https://arxiv.org/abs/2408.10323)

For integer arithmetic, take a diagonal congruence of each symmetric-power block with entries \(\sqrt{\binom{m}{u}3^{m-u}}\) for row index \(u\). For a row \(u\) and column \(v\), the resulting symmetric-power entry is

\[
 \sum_{h}\binom{m}{v}\binom{v}{h}\binom{m-v}{u-h}
 3^{m-h}a^{m-u-v+h} b^{v-h}c^{u-h}(d+2e)^h .
\]

Every stored test vector \(z\) is integral, so a quadratic test \(z^T M(x)z\ge0\) gives an integer row in the moment coordinates.

## The rational dual check

Start with the row for \(A_1+A_2\). Add the stored signed multiples of the equality rows, and the nonnegative multiples of the scalar and quadratic-test rows. Divide the integer multipliers by the stored common denominator \(10^{22}\). For every code, the resulting linear form \(c\cdot x\) is at least \(A_1+A_2\). The verifier bounds it above by

\[
 c_{9,0,0,0,0}+\sum_{t\ne(9,0,0,0,0)} |c_t| .
\]

The linear-program solver and eigensolver select useful tests and weights. Replaying the certificate requires neither solver. The resulting upper bound does not require convergence of a cutting-plane algorithm or a floating-point feasibility tolerance.

## Benchmark using the weight enumerators alone

The ordinary weight-enumerator LP with shadow inequalities has optimum 24. On its feasible set, let \(D_j=B_j-A_j\) and normalize \(S_j\) using the same factor \(K/2^9\) as in the MacWilliams transform for \(B_j\). Direct substitution of the transforms and \(D_0=D_1=D_2=0\) gives

\[
24-(A_1+A_2)=\tfrac{47}{400}A_3+\tfrac7{100}A_5+\tfrac2{25}A_6+
\tfrac{37}{1200}A_7+\tfrac7{1800}D_8+\tfrac3{25}S_6\ge0 .
\]

The enumerator vector \((1,0,24,0,42,0,0,0,189,0)\) is feasible for that LP and attains 24. The additional moment inequalities above give the stricter upper bound for codes.
