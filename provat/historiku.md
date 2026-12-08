# Historiku i provave

Në këtë folder janë zgjidhjet kryesore të çdo hapi. Të gjitha janë të vlefshme sipas pykep.
Më poshtë është lista e të gjitha provave, edhe e atyre që nuk dhanë përmirësim.

## Small (49 domate)

| Metoda | Rezultati | Përmirësim? |
|---|---|---|
| Greedy "earliest arrival" | 135.76 | – |
| Kalimi special i 5-të (kërcim mes rrafsheve) | 120.01 | po |
| Kërkim lokal | 118.93 | po |
| GRASP + DP Balas–Simonetti | 111.758 | po |
| Numërimi i të gjitha strukturave të mundshme (1134) | 111.758 | jo, konfirmoi strukturën |
| Lëvizje blloqesh, DP me dritare 7–8 | 111.758 | jo |
| Rezervë sigurie 0.005 m/s | 111.756 | pak |
| "Lugina" të ngushta afër vijës së nyjeve | 99.02 | **u refuzua**: kalon kontrollin me pykep, por integrimi numerik tregon që anija nuk e arrin domaten |

## Medium (181 domate)

| Metoda | Rezultati | Përmirësim? |
|---|---|---|
| Greedy "earliest arrival" | 192.38 | – |
| Kalimi special i 5-të | 186.64 | po |
| Skeleti i rrugës + GRASP | 169.72 | po |
| DP Balas–Simonetti (k=5) | 164.48 | po |
| Rirenditja e segmenteve ↔ DP | 158.99 | po |
| Model surrogat i fazës + SA (vendi i kalimit special) | 156.76 | po |
| Zhvendosje e domateve mes segmenteve | 156.76 | jo |
| Nisje nga 8 rrugë të tjera fillestare | 157.9–162.7 | jo |
| Lëvizje blloqesh + DP | 147.49 | po (fitimi më i madh) |
| Iterated Local Search | 147.49 | jo |
| Rezervë sigurie 0.05 m/s | 147.25 | pak |
| Kalimi special në gjysmën e parë të ladder-it | 149.39 | jo |

## Large (1051 domate)

| Metoda | Rezultati | Përmirësim? |
|---|---|---|
| Greedy "earliest arrival" | 404.31 | – |
| Multi-start | 357.88 | po |
| Skeleti i rrugës + GRASP + DP | 325.11 | po |
| Ekzekutim i gjatë në Kaggle | – | jo (nuk u ekzekutua) |
| Rirenditja e segmenteve ↔ DP | 303.67 | po |
| Model surrogat i fazës + SA | – | jo (modeli jo mjaft i saktë për grupe të dendura) |
| DP me kalimin special të lirë | 300.36 | po |
| Struktura "dy korsi" | 392 | jo |
| Lëvizje blloqesh + DP | 295.54 | po |
| Blloqe të mëdha (deri 60 domate) | 295.54 | jo |
| Rezervë sigurie 0.02 m/s + alternim i metodave | 290.42 | po |
| Raund final (rirenditje + DP) | **289.49** | po |

## Verifikimi

Çdo zgjidhje u kontrollua me Lambert solver-in origjinal të pykep (C++) dhe me integrim numerik të orbitave.
