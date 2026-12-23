# Paired tests between rows (same 200 benchmark images)

Made by `scripts/paired_rows.py` from the stored per-image answers; no model call.
For two rows on the same images: how many images only the first got right, how many only the
second, and the exact two-sided sign test on those images. An image with no label counts as wrong.
Every row's total was recounted and equals the checked table. Totals only.

57 comparisons are listed, so one or two p values under 0.05 are expected by chance alone.

| Comparison (first -> second) | Right, first | Right, second | Only first right | Only second right | Sign test p | Second minus first, approx. 95% range |
|---|---|---|---|---|---|---|
| GenAI, gemini: plain question -> graph v0.1 (reading 1) | 162 | 173 | 9 | 20 | 0.0614 | 0.6 to 21.4 |
| MNIST, gemini: plain question -> graph v0.1 (reading 1) | 187 | 185 | 4 | 2 | 0.6875 | -6.8 to 2.8 |
| GenAI, gemini: plain question -> graph v0.1 (reading 2) | 162 | 174 | 8 | 20 | 0.0357 | 1.8 to 22.2 |
| MNIST, gemini: plain question -> graph v0.1 (reading 2) | 187 | 185 | 4 | 2 | 0.6875 | -6.8 to 2.8 |
| GenAI, gemini: plain question -> graph v0.1 (reading 3) | 162 | 173 | 9 | 20 | 0.0614 | 0.6 to 21.4 |
| MNIST, gemini: plain question -> graph v0.1 (reading 3) | 187 | 185 | 4 | 2 | 0.6875 | -6.8 to 2.8 |
| GenAI, luna: plain question -> graph v0.1 (reading 1) | 167 | 150 | 27 | 10 | 0.0076 | -28.7 to -5.3 |
| MNIST, luna: plain question -> graph v0.1 (reading 1) | 194 | 194 | 2 | 2 | 1.0 | -3.9 to 3.9 |
| GenAI, luna: plain question -> graph v0.1 (reading 2) | 167 | 144 | 27 | 4 | under 0.0001 | -33.4 to -12.6 |
| MNIST, luna: plain question -> graph v0.1 (reading 2) | 194 | 194 | 3 | 3 | 1.0 | -4.8 to 4.8 |
| GenAI, luna: plain question -> graph v0.1 (reading 3) | 167 | 137 | 32 | 2 | under 0.0001 | -40.6 to -19.4 |
| MNIST, luna: plain question -> graph v0.1 (reading 3) | 194 | 192 | 4 | 2 | 0.6875 | -6.8 to 2.8 |
| GenAI, gemini: graph v0.1 reading 1 -> reading 2 (repeat, noise) | 173 | 174 | 0 | 1 | 1.0 | -1.0 to 3.0 |
| GenAI, gemini: graph v0.1 reading 1 -> reading 3 (repeat, noise) | 173 | 173 | 0 | 0 | 1.0 | 0.0 to 0.0 |
| GenAI, gemini: graph v0.1 reading 2 -> reading 3 (repeat, noise) | 174 | 173 | 1 | 0 | 1.0 | -3.0 to 1.0 |
| GenAI, luna: graph v0.1 reading 1 -> reading 2 (repeat, noise) | 150 | 144 | 15 | 9 | 0.3075 | -15.6 to 3.6 |
| GenAI, luna: graph v0.1 reading 1 -> reading 3 (repeat, noise) | 150 | 137 | 19 | 6 | 0.0146 | -22.6 to -3.4 |
| GenAI, luna: graph v0.1 reading 2 -> reading 3 (repeat, noise) | 144 | 137 | 12 | 5 | 0.1435 | -15.0 to 1.0 |
| MNIST, gemini: graph v0.1 reading 1 -> reading 2 (repeat, noise) | 185 | 185 | 0 | 0 | 1.0 | 0.0 to 0.0 |
| MNIST, gemini: graph v0.1 reading 1 -> reading 3 (repeat, noise) | 185 | 185 | 0 | 0 | 1.0 | 0.0 to 0.0 |
| MNIST, gemini: graph v0.1 reading 2 -> reading 3 (repeat, noise) | 185 | 185 | 0 | 0 | 1.0 | 0.0 to 0.0 |
| MNIST, luna: graph v0.1 reading 1 -> reading 2 (repeat, noise) | 194 | 194 | 1 | 1 | 1.0 | -2.8 to 2.8 |
| MNIST, luna: graph v0.1 reading 1 -> reading 3 (repeat, noise) | 194 | 192 | 3 | 1 | 0.625 | -5.9 to 1.9 |
| MNIST, luna: graph v0.1 reading 2 -> reading 3 (repeat, noise) | 194 | 192 | 2 | 0 | 0.5 | -4.8 to 0.8 |
| GenAI: Google Decisions plain question -> gemini graph v0.1 (reading 1) | 172 | 173 | 15 | 16 | 1.0 | -9.9 to 11.9 |
| GenAI: OpenAI Decisions plain question -> gemini graph v0.1 (reading 1) | 174 | 173 | 19 | 18 | 1.0 | -12.9 to 10.9 |
| GenAI: OpenAI Decisions plain question at the validation cut -> gemini graph v0.1 (reading 1) | 186 | 173 | 24 | 11 | 0.041 | -24.5 to -1.5 |
| MNIST: Google Decisions plain question -> luna graph v0.1 (reading 1) | 185 | 194 | 4 | 13 | 0.049 | 1.0 to 17.0 |
| GenAI: Google Decisions plain question -> gemini graph v0.1 (reading 2) | 172 | 174 | 15 | 17 | 0.8601 | -9.1 to 13.1 |
| GenAI: OpenAI Decisions plain question -> gemini graph v0.1 (reading 2) | 174 | 174 | 18 | 18 | 1.0 | -11.8 to 11.8 |
| GenAI: OpenAI Decisions plain question at the validation cut -> gemini graph v0.1 (reading 2) | 186 | 174 | 23 | 11 | 0.0576 | -23.3 to -0.7 |
| MNIST: Google Decisions plain question -> luna graph v0.1 (reading 2) | 185 | 194 | 4 | 13 | 0.049 | 1.0 to 17.0 |
| GenAI: Google Decisions plain question -> gemini graph v0.1 (reading 3) | 172 | 173 | 15 | 16 | 1.0 | -9.9 to 11.9 |
| GenAI: OpenAI Decisions plain question -> gemini graph v0.1 (reading 3) | 174 | 173 | 19 | 18 | 1.0 | -12.9 to 10.9 |
| GenAI: OpenAI Decisions plain question at the validation cut -> gemini graph v0.1 (reading 3) | 186 | 173 | 24 | 11 | 0.041 | -24.5 to -1.5 |
| MNIST: Google Decisions plain question -> luna graph v0.1 (reading 3) | 185 | 192 | 4 | 11 | 0.1185 | -0.5 to 14.5 |
| GenAI: OpenAI Decisions plain question -> the same at the validation cut | 174 | 186 | 13 | 25 | 0.073 | 0.0 to 24.0 |
| GenAI: luna plain question (chat) -> OpenAI Decisions plain question (same model family, other API) | 167 | 174 | 10 | 17 | 0.2478 | -3.1 to 17.1 |
| GenAI: gemini plain question (chat) -> Google Decisions plain question | 162 | 172 | 12 | 22 | 0.1214 | -1.3 to 21.3 |
| GenAI: gemini plain question (chat) -> luna plain question (chat) | 162 | 167 | 23 | 28 | 0.5758 | -9.0 to 19.0 |
| GenAI, gemini: seed tree t0 -> plain question | 157 | 162 | 23 | 28 | 0.5758 | -9.0 to 19.0 |
| GenAI, gemini: seed tree t0 -> graph v0.1 (reading 1) | 157 | 173 | 8 | 24 | 0.007 | 5.1 to 26.9 |
| GenAI, gemini: seed tree t0 -> graph v0.1 (reading 2) | 157 | 174 | 8 | 25 | 0.0046 | 6.0 to 28.0 |
| GenAI, gemini: seed tree t0 -> graph v0.1 (reading 3) | 157 | 173 | 8 | 24 | 0.007 | 5.1 to 26.9 |
| GenAI: gemini seed tree t0 -> Google Decisions plain question | 157 | 172 | 9 | 24 | 0.0135 | 3.9 to 26.1 |
| GenAI: gemini seed tree t0 -> OpenAI Decisions plain question | 157 | 174 | 9 | 26 | 0.006 | 5.6 to 28.4 |
| GenAI: gemini seed tree t0 -> luna plain question (chat) | 157 | 167 | 19 | 29 | 0.1934 | -3.5 to 23.5 |
| GenAI, gemini: seed tree t0 -> grown tree t2 | 157 | 151 | 33 | 27 | 0.519 | -21.2 to 9.2 |
| GenAI, luna: seed tree t0 -> grown tree t2 | 108 | 119 | 21 | 32 | 0.169 | -3.2 to 25.2 |
| GenAI, luna: seed tree t0 -> plain question | 108 | 167 | 4 | 63 | under 0.0001 | 45.2 to 72.8 |
| GenAI: Google Decisions seed tree t0 -> Google Decisions plain question | 114 | 172 | 6 | 64 | under 0.0001 | 43.7 to 72.3 |
| MNIST: Google Decisions direct-question chain (9 yes/no steps) -> Google Decisions plain question (one call) | 177 | 185 | 3 | 11 | 0.0574 | 0.8 to 15.2 |
| MNIST: Google Decisions merged tree -> Google Decisions plain question | 120 | 185 | 2 | 67 | under 0.0001 | 51.4 to 78.6 |
| MNIST: OpenAI Decisions plain question -> Google Decisions plain question | 169 | 185 | 10 | 26 | 0.0113 | 4.5 to 27.5 |
| MNIST: OpenAI Decisions merged tree -> OpenAI Decisions plain question | 34 | 169 | 6 | 141 | under 0.0001 | 120.3 to 149.7 |
| MNIST: Google Decisions plain question -> luna plain question (chat) | 185 | 194 | 2 | 11 | 0.0225 | 2.0 to 16.0 |
| MNIST: gemini plain question (chat) -> luna plain question (chat) | 187 | 194 | 3 | 10 | 0.0923 | 0.0 to 14.0 |
