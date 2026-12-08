# SpOC 4 – Keplerian Tomato Traveling Salesperson

Projekt semestral – Dizajni dhe Analiza e Algoritmeve
Arlinda Lulaj

## Problemi

- Domate në orbitë rreth Hënës duhet të mblidhen të gjitha, në kohën më të shkurtër.
- Çdo kalim nga një domate te tjetra llogaritet me problemin e Lambert-it dhe duhet ΔV ≤ 100 m/s.
- Lejohen 5 kalime "speciale" me ΔV ≤ 600 m/s.

## Çka kemi bërë

- **Analiza e të dhënave:** domatet janë në dy shtresa orbitash dhe në disa rrafshe; ndërrimi i shtresës bëhet vetëm me kalim special.
- **Skeleti i rrugës:** rruga kalon rrafshet me radhë dhe shtresat e ulëta vizitohen me kalimet speciale.
- **Greedy "earliest arrival":** në çdo hap shkojmë te domatja që arrihet më herët.
- **Koha optimale:** meqë lejohet pritja, të arrish sa më herët është gjithmonë më mirë (vetia FIFO).
- **Programim dinamik (Balas–Simonetti):** gjen renditjen më të mirë kur secila domate lëviz deri në k pozicione.
- **Kalimi special i 5-të:** përdoret për një kërcim mes rrafsheve që e shkurton rrugën.
- **GRASP:** shumë ndërtime të rastësishme, pastaj përmirësim me DP.
- **Rirenditja e segmenteve:** rruga mes dy kalimeve speciale rirenditet dhe kontrollohet saktë me Lambert; alternohet me DP.
- **Modeli surrogat i fazës + Simulated Annealing:** koha e kalimit varet kryesisht nga diferenca e fazës; me këtë model SA zgjedh edhe ku përdoret kalimi special.
- **Lëvizje blloqesh:** copa të rrugës kalohen në anën tjetër të një blloku të ulët, dhe kalimi special zhvendoset bashkë me to.
- **Iterated Local Search:** rruga prishet pak qëllimisht dhe rregullohet përsëri.
- **Verifikimi:** çdo zgjidhje kontrollohet me Lambert solver-in origjinal të pykep dhe me integrim numerik.
- Të gjitha zgjidhjet janë kontrolluar edhe me integrim numerik të orbitave, që të jemi të sigurt se çdo kalim e arrin vërtet domaten (gabimi maksimal i pozicionit: disa centimetra).

## Skedarët kryesorë

- `astro.py` – orbitat dhe Lambert solver-i
- `solver.py` – greedy
- `bsdp.py` – programimi dinamik
- `skel.py`, `skel_grasp.py` – skeleti i rrugës dhe GRASP
- `segtsp.py` – rirenditja e segmenteve
- `phasetsp.py`, `phasetsp2.py`, `sa_phase*.cpp` – modeli i fazës dhe SA
- `xblock.py` – lëvizje blloqesh
- `check.py`, `pykep_check.py` – verifikimi
- `solutions/` – zgjidhjet dhe skedarët për dorëzim

## Si ekzekutohet

```bash
pip install numpy scipy
python solver.py problems/easy.kttsp zgjidhja.json 6 rev
python check.py problems/easy.kttsp zgjidhja.json
```
