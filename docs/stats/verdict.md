### Verdict (pre-registered rule, HANDOFF.md section 4)

| dataset | test | B - A | boot 95% | t 95% | boot p | t p | Holm p | guard (repeated) | B - A_long | B - A_long boot 95% | B - A_long t 95% | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tgbl-wiki-v2 | H-new (new) | -0.0109 | [-0.0180, -0.0043] | [-0.0236, +0.0019] | 0.0002 | 0.0773 | 0.3092 | met (boot lo +0.0468, t lo +0.0494) | +0.0084 | [+0.0040, +0.0129] | [-0.0015, +0.0183] | inconclusive |
| tgbl-wiki-v2 | H-low (low_history) | +0.0233 | [+0.0125, +0.0342] | [+0.0073, +0.0394] | 0.0002 | 0.0155 | 0.0932 | met (boot lo +0.0468, t lo +0.0494) | +0.0124 | [+0.0039, +0.0213] | [+0.0084, +0.0163] | inconclusive |
| tgbl-uci | H-new (new) | +0.0004 | [-0.0023, +0.0031] | [-0.0087, +0.0095] | 0.7689 | 0.9056 | 1.0000 | not met (boot lo -0.0084, t lo -0.0208) | +0.0020 | [-0.0003, +0.0045] | [-0.0092, +0.0132] | no effect |
| tgbl-uci | H-low (low_history) | -0.0075 | [-0.0123, -0.0028] | [-0.0166, +0.0015] | 0.0026 | 0.0817 | 0.3092 | not met (boot lo -0.0084, t lo -0.0208) | -0.0059 | [-0.0106, -0.0010] | [-0.0162, +0.0043] | inconclusive |
| GoogleLocal | H-new (new) | -0.0212 | [-0.0235, -0.0189] | [-0.0378, -0.0046] | 0.0002 | 0.0240 | 0.1199 | n/a (no repeated pairs) | not run | - | - | worse |
| GoogleLocal | H-low (low_history) | -0.0025 | [-0.0068, +0.0020] | [-0.0328, +0.0279] | 0.2772 | 0.8337 | 1.0000 | n/a (no repeated pairs) | not run | - | - | inconclusive |

- **H-new** (GoogleLocal new pairs): **worse**. Weak evidence: tgbl-wiki-v2: inconclusive, tgbl-uci: no effect.
- **H-low**: **not supported** (supported on no dataset; labels: tgbl-wiki-v2: inconclusive, tgbl-uci: inconclusive, GoogleLocal: inconclusive).
- **Research hypothesis: not supported.**
