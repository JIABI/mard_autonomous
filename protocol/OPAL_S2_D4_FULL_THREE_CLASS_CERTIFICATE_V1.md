# OPAL-S2/D4 full three-class likelihood certificate (V1)

## Scope

This is a read-only analytic certification of the already frozen Study 2 decision
rule. It neither regenerates nor re-reduces the 22,861,824-row internal-validation
ledger. It evaluates the complete registered observation experiment and decision
map implemented in `src/opal/s2_d4_exact.py`.

The certificate is deliberately narrower and stronger than the binary-count
corollary used previously:

- campaign size \(N=16\);
- latent and observed alphabets \(\{0,1,2\}\);
- pilot sizes \(q\in\{2,4,6,8,10,12,14\}\);
- registered identity-mixture channel parameters
  \(p\in\{0.70,0.80,0.92\}\), where
  \[
  \Pr(S=s\mid k^\star=j,p)
  =p\,1(s=j)+(1-p)/3;
  \]
- the frozen five-composition prior support;
- the exact probability-ordering screen for the campaign composition \(M\);
- the exact conditional prediction set for the pilot composition \(H\);
- the registered Bayes action, opportunity-state classifier, information bill,
  and fallback rule.

The channel parameter \(p\) is an identity-mixture weight, not the marginal
classification accuracy; the diagonal probability is \((1+2p)/3\).

## Least-favourable composition

For a realised signal-count vector \(S=(S_0,S_1,S_2)\), let
\(\mathcal C_{q,p}(S)\) be the exact confidence set of pairs \((M,H)\) returned by
the registered algorithm. Let \(a_{q,p}(S)\) be its registered Bayes action and
\(R=M-H\) the deployment-complement composition. Define

\[
(M^\dagger,H^\dagger)_{q,p,S}
\in \arg\min_{(M,H)\in\mathcal C_{q,p}(S)}
\left\{V_R\!\left(a_{q,p}(S)\right)-V_R(K_0)\right\},
\]

with lexicographic tie-breaking only to make the certificate deterministic.
This pair is the least-favourable composition for certification under the
complete three-class likelihood.

The full-observation certification envelope is

\[
B_{q,p}=
\max_{\substack{S_0+S_1+S_2=q\\S_j\ge0}}
\min_{(M,H)\in\mathcal C_{q,p}(S)}
\left\{V_{M-H}\!\left(a_{q,p}(S)\right)-V_{M-H}(K_0)\right\}.
\]

The costed deployment envelope is

\[
B^\Delta_{q,p}=
\max_S\left[
\frac{N-q}{N}
\min_{(M,H)\in\mathcal C_{q,p}(S)}
\{V_{M-H}(a_{q,p}(S))-V_{M-H}(K_0)\}
-\frac{0.1+0.5q}{N}
\right].
\]

## Registered decision

The exhaustive certificate must report, for every \((q,p,S)\):

1. the selected action and the deployed action;
2. the complete state label;
3. the least-favourable \((M^\dagger,H^\dagger,R^\dagger)\);
4. the lower and upper bounds for \(G_A\), \(G_M\), \(\eta\), and net value;
5. the number of exact confidence pairs and complement compositions.

The implementation-level proposition is supported only if all of the following
hold on the complete registered finite support:

- no row has state `ACTIONABLE_OPPORTUNITY`;
- no row has `active=True`;
- \(\max_{q,p} B_{q,p}\le0\);
- \(\max_{q,p} B^\Delta_{q,p}<0\);
- the independent validator reconstructs every registered signal composition
  and every least-favourable pair.

This result applies to the frozen Study 2 likelihood, finite campaign size,
confidence construction, utility contract and information bill. It is not a
universal statement that every possible three-class diagnostic is incapable of
certification.

## Governance

Outputs are written only to
`reports/s2_d4_full_three_class_certificate_v1/`. The frozen Study 2 raw,
summaries, manifests and protocol files are read-only inputs. A failure of any
validation condition must be reported as a failed analytic certificate; no
threshold, channel, pilot size, cost, fixture or decision rule may be changed.
