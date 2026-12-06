# Zhlukovanie slovenských spravodajských dokumentov: porovnanie lexikálnych a sémantických reprezentácií

**Predmet:** Manažment znalostí  
**Téma:** Zhlukovanie dokumentov (*Document Clustering*)  
**Autori:** Kristián Ragančík, Jaroslav Kupec, Dávid Vincler  
**Dátum:** 6. december 2026  

---

## 1. Popis problému

### 1.1 Definícia problému a cieľ zhlukovania dokumentov

Zhlukovanie textových dokumentov (*document clustering*) je úloha strojového učenia bez učiteľa (*unsupervised learning*), ktorej cieľom je rozdeliť kolekciu neoznačených textových dokumentov $D = \{d_1, d_2, \dots, d_n\}$ do množiny zhlukov $C = \{C_1, C_2, \dots, C_k\}$ (prípadne s vyčlenením šumových alebo nejednoznačných dokumentov do triedy $C_{-1}$) tak, aby:

1. dokumenty v rámci jedného zhluku boli tematicky a sémanticky čo najpodobnejšie (**vysoká vnútrozhluková kohezívnosť**),
2. dokumenty patriace do rôznych zhlukov boli navzájom čo najodlišnejšie (**vysoká medzizhluková separácia**).

Na rozdiel od klasifikácie textu zhlukovanie nevyžaduje vopred anotované trénovacie dáta ani fixnú taxonómiu kategórií. V praxi však nestačí dokumenty len rozdeliť na číselné skupiny — rovnako kľúčové je **automaticky extrahovať ľudsky čitateľný popis zhlukov** (kľúčové slová, reprezentatívne dokumenty, prípadne tematické názvy) a výsledky **prehľadne vizualizovať** tak, aby im používateľ dokázal porozumieť a ďalej s nimi pracovať.

### 1.2 Význam v kontexte manažmentu znalostí

V organizáciách, redakciách, výskumných inštitúciách či zákazníckej podpore vzniká drvivá väčšina poznatkov v neštruktúrovanej textovej podobe (články, správy, hlásenia, tikety, interné zápisnice). V kontexte **manažmentu znalostí** (*Knowledge Management*) plní zhlukovanie dokumentov niekoľko kľúčových úloh:

- **Objavovanie skrytých tém a štruktúrovanie znalostnej bázy:** Umožňuje automaticky identifikovať hlavné tematické okruhy v korpuse bez nákladného manuálneho tagovania.
- **Podpora vyhľadávania a navigácie:** Tematické zhluky a ich popisy slúžia ako dynamická mapa domény (exploratívne vyhľadávanie, zoskupovanie výsledkov vyhľadávania, prelinkovanie súvisiacich dokumentov).
- **Sledovanie vývoja tém a detekcia anomálií:** Pomáha odhaľovať vznikajúce udalosti alebo okrajové dokumenty, ktoré nezapadajú do existujúcich kategórií.
- **Priebežné zaraďovanie nových znalostí:** Natrénovaný model zhlukovania dokáže priraďovať novo prichádzajúce dokumenty do objavených tém bez nutnosti zakaždým prebudovať celú štruktúru.

### 1.3 Špecifiká slovenských krátkych správ a výskumné otázky

Zhlukovanie slovenských spravodajských textov je náročnejšie než spracovanie dlhých anglických dokumentov z dvoch dôvodov: (1) **bohatá flexia slovenčiny** (skloňovanie, časovanie), ktorá bez lematizácie rozptyľuje frekvencie rovnakých pojmov v lexikálnych modeloch, a (2) **krátkosť vstupných záznamov** (titulok a perex článku majú v našom datasete medián iba 19 slov), kde je lexikálny prekryv medzi sémanticky blízkymi článkami často nízky.

V práci si preto kladieme tri výskumné otázky:

- **VO1 (Reprezentácia textu):** Do akej miery nahrádzajú husté transformátorové embeddingy (*e5-sk-small*, *multilingual-e5-large-instruct*) klasickú lexikálnu reprezentáciu *TF-IDF + LSA* na krátkych slovenských spravodajských textoch?
- **VO2 (Algoritmus zhlukovania a hyperparametre):** Aký je kompromis medzi partičným zhlukovaním (*K-Means*) a hustotným zhlukovaním (*UMAP + HDBSCAN* vo variantoch *EOM* a *Leaf*) z hľadiska kvality zosúladenia s rubrikami, stability naprieč náhodnými inicializáciami a priradenia nových (*holdout*) dokumentov?
- **VO3 (Interpretovateľnosť):** Poskytuje metóda *c-TF-IDF* v kombinácii s reprezentatívnymi titulkami koherentné a ľudsky interpretovateľné popisy zhlukov?

---

## 2. Popis existujúcich metód

Kompletný systém na zhlukovanie textových dokumentov pozostáva z piatich nadväzujúcich fáz: predspracovanie textu, numerická reprezentácia, redukcia dimenzionality a zhlukovanie, extrakcia popisu zhlukov a vyhodnotenie kvality.

### 2.1 Predspracovanie textu

Predspracovanie transformuje surový text do podoby vhodnej pre konkrétny typ reprezentácie:

- **Čistenie a normalizácia:** Odstránenie prebytočných bielych znakov, prázdnych záznamov, extrémne krátkych textov a duplikátov; pri lexikálnych metódach aj konverzia na malé písmená (*lowercasing*) a odstránenie interpunkcie či číslic.
- **Tokenizácia:** Rozdelenie textu na základné jednotky — slová (*word tokens*) pre štatistické metódy alebo podslová (*subword tokens*, napr. WordPiece/SentencePiece) pre neurónové jazykové modely.
- **Redukcia tvarov slov — stemming vs. lematizácia:** *Stemming* heuristicky odrezáva prípony (rýchle, no často vytvára neplatné kmene slov), zatiaľ čo *lematizácia* využíva morfologickú a syntaktickú analýzu (napr. knižnica *Stanza*, Qi et al., 2020) na prevod slova na základný slovníkový tvar (*lemu*). Pre vysoko flektívnu slovenčinu je lematizácia výrazne presnejšia než jednoduchý stemming.
- **Filtrovanie stop-slov a slovných druhov (POS):** Odstránenie gramatických a obsahovo prázdnych slov (spojky, predložky, zámená, pomocné slovesá). Pri využití POS značkovania (*Universal POS tags*) možno ponechať len plnovýznamové slovné druhy (podstatné mená `NOUN`, vlastné mená `PROPN`, prídavné mená `ADJ`, prípadne slovesá `VERB`).

Dôležitým metodickým poznatkom je, že **agresívne predspracovanie (lematizácia, odstraňovanie stop-slov a interpunkcie) pomáha frekvenčným modelom (BoW, TF-IDF), ale škodí predtrénovaným transformátorovým modelom**, ktoré očakávajú prirodzený slovosled, kontext a interpunkciu.

### 2.2 Reprezentácia textu

Aby bolo možné dokumenty zhlukovať, musia sa previesť na numerické vektory v priestore $\mathbb{R}^m$:

1. **Bag-of-Words (BoW):** Reprezentuje dokument ako riedky vektor početností výskytu slov (prípadne $n$-gramov) zo slovníka korpusu. Ignoruje poradie slov a všetky slová váži rovnako, takže časté všeobecné výrazy dominujú.
2. **TF-IDF (*Term Frequency – Inverse Document Frequency*):** Koriguje váhu termu $t$ v dokumente $d$ podľa toho, v koľkých dokumentoch korpusu sa vyskytuje:
   $$\text{tfidf}(t, d, D) = \text{tf}(t, d) \cdot \log\frac{N}{\text{df}(t)}$$
   kde $N = |D|$ je počet dokumentov a $\text{df}(t)$ počet dokumentov obsahujúcich term $t$. Pri *sublineárnom TF* sa surová frekvencia nahrádza hodnotou $1 + \log(\text{tf}(t,d))$, čo tlmí vplyv mnohonásobného opakovania toho istého slova v jednom dokumente.
3. **LSA (*Latent Semantic Analysis* / TruncatedSVD):** Aplikuje singulárny rozklad (SVD) priamo na riedku TF-IDF maticu a redukuje ju na husté vektory nižšej dimenzie (napr. $m = 100$). Dokáže čiastočne zachytiť synonymiu a spoluvýskyt slov (*co-occurrence*), no stále ide o lineárnu metódu citlivú na výber slov.
4. **Statické vs. kontextové embeddingy (*Sentence Embeddings*):** Kým statické embeddingy (Word2Vec, FastText) priraďujú každému slovu jeden pevný vektor bez ohľadu na kontext, moderné **bi-encodery založené na architektúre Transformer** (napr. Sentence-BERT, Reimers & Gurevych, 2019; rodina modelov **E5** — *EmbEddings from bidirEctional Encoder rEpresentations*, Wang et al., 2024) mapujú celý dokument priamo na hustý normalizovaný vektor fixnej dimenzie (typicky 384 až 1024). Podobnosť dokumentov sa meria kosínusovou podobnosťou $\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$, ktorá sa na jednotkovo normalizovaných vektoroch redukuje na skalárny súčin. Modely rodiny E5 často využívajú úlohové prefixy (napr. `query: ` alebo inštrukčný prompt `Instruct: ...`), ktoré usmerňujú reprezentáciu podľa typu úlohy.

| Prístup | Rozmernosť | Zachytávanie sémantiky | Citlivosť na flexiu | Výpočtová náročnosť |
|---|---|---|---|---|
| **BoW / TF-IDF** | Vysoká ($10^4$–$10^5$, riedke) | Slabá (len lexikálny prekryv) | Vysoká (nutná lematizácia) | Veľmi nízka (CPU, milisekundy) |
| **TF-IDF + LSA (SVD)** | Stredná ($10^2$, husté) | Čiastočná (lineárne korelácie) | Vysoká (nutná lematizácia) | Nízka (CPU, zlomky sekundy) |
| **Transformátorové embeddingy (E5)** | Stredná–vysoká (384–1024, husté) | Vysoká (kontextová, aj parafrázy) | Nízka (podslovné tokeny) | Stredná–vysoká (GPU/MPS, sekundy–minúty) |

### 2.3 Metódy zhlukovania a redukcie dimenzionality

- **K-Means:** Partičný algoritmus, ktorý rozdelí dokumenty do vopred zadaného počtu $k$ zhlukov minimalizáciou vnútrozhlukového súčtu štvorcov vzdialeností k centroidom $\boldsymbol{\mu}_j$:
  $$J = \sum_{j=1}^{k} \sum_{\mathbf{x}_i \in C_j} \|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$$
  Pre jednotkovo normalizované vektory platí $\|\mathbf{x}-\boldsymbol{\mu}\|_2^2 = 1 - 2\mathbf{x}\cdot\boldsymbol{\mu} + \|\boldsymbol{\mu}\|_2^2$. Ak by sa aj centroidy normalizovali na jednotkovú dĺžku (**sférický K-Means**, Dhillon & Modha, 2001), minimalizácia euklidovskej vzdialenosti by bola presne maximalizáciou kosínusovej podobnosti. Štandardný K-Means (aj ten v `scikit-learn`, ktorý používame) centroidy nenormalizuje, preto na normalizovaných embeddingoch ide len o dobrú aproximáciu kosínusového zhlukovania, nie o presnú ekvivalenciu. Inicializácia `k-means++` (Arthur & Vassilvitskii, 2007) zlepšuje štartovacie centroidy. Výhodou K-Means je rýchlosť, deterministické priradenie každého bodu a jednoduchá predikcia pre nové dokumenty; nevýhodou je nutnosť zadať $k$ vopred (určuje sa napr. metódou lakťa *Elbow* alebo maximalizáciou *Silhouette* skóre), citlivosť na inicializáciu (zmierňuje sa `k-means++` a viacerými behmi `n_init`) a predpoklad konvexných, približne rovnako veľkých zhlukov.
- **Hierarchické zhlukovanie (aglomeratívne/divízne):** Vytvára stromovú hierarchiu zhlukov (*dendrogram*) postupným spájaním najbližších zhlukov (napr. Wardovo, úplné alebo priemerné spájanie). Nevyžaduje vopred počet $k$, ale má kvadratickú až kubickú zložitosť $\mathcal{O}(n^2)$–$\mathcal{O}(n^3)$ voči počtu dokumentov.
- **DBSCAN** (Ester et al., 1996): Hustotný algoritmus, ktorý identifikuje zhluky ako súvislé oblasti s vysokou hustotou bodov (aspoň `minPts` susedov v polomere $\varepsilon$) a odľahlé body označuje ako **šum** (`-1`). Zvláda ľubovoľné tvary zhlukov bez zadania $k$, no zlyháva pri zhlukoch s premenlivou hustotou a je citlivý na globálne $\varepsilon$.
- **HDBSCAN (*Hierarchical Density-Based Spatial Clustering of Applications with Noise*, Campello et al., 2013):** Rozširuje DBSCAN o hierarchickú extrakciu zhlukov pri rôznych úrovniach hustoty. Hlavným parametrom je minimálna veľkosť zhluku `min_cluster_size`. Ponúka dve stratégie výberu zhlukov zo stromu kondenzovanej hierarchie:
  - **EOM (*Excess of Mass*):** Vyberá zhluky s najväčšou celkovou perzistenciou naprieč hustotnými hladinami — má tendenciu uprednostňovať väčšie, dominantné zhluky (až po zlúčenie do niekoľkých makrozhlukov).
  - **Leaf:** Vyberá koncové (listové) zhluky hierarchie — prináša jemnejšiu tematickú granularitu, no často za cenu vyššieho podielu šumu.
  Pomocou funkcie `approximate_predict` z implementácie McInnes et al. (2017) možno do existujúcich HDBSCAN zhlukov zaraďovať aj nové dokumenty (neznáme témy dostanú `-1`).
- **Redukcia dimenzionality (PCA, t-SNE, UMAP):** Vysokorozmerné embeddingy (384–1024 dimenzií) trpia *prekliatím dimenzionality*, pri ktorom hustotné algoritmy nedokážu spoľahlivo odhadnúť lokálnu hustotu. Zatiaľ čo **PCA** je lineárna projekcia zachovávajúca globálnu varianciu a **t-SNE** je nelineárna metóda určená primárne pre 2D vizualizáciu (bez podpory transformácie nových bodov), **UMAP (*Uniform Manifold Approximation and Projection*, McInnes et al., 2018)** modeluje lokálnu topologickú štruktúru dát na Riemannovej variete, je rýchlejší než t-SNE, dokáže redukovať dáta do ľubovoľného nízkeho počtu dimenzií (napr. 5D pre HDBSCAN a 2D pre vizualizáciu) a podporuje projekciu nových bodov (`transform`), čo je kľúčové pre produkčné nasadenie v kombinácii UMAP + HDBSCAN (známej aj z architektúry **BERTopic**, Grootendorst, 2022).

### 2.4 Extrakcia popisu zhlukov

Samotné priradenie čísla zhluku nestačí na interpretáciu tém. Používajú sa tieto prístupy:

- **Centroidné kľúčové slová:** Pri TF-IDF + K-Means možno vziať slová s najvyššími zložkami centroidu zhluku. Tento postup však nie je priamo použiteľný pri hustých neurónových embeddingoch, kde súradnice nemajú priamy lexikálny význam.
- **c-TF-IDF (*Class-based TF-IDF*, Grootendorst 2022):** Univerzálna metóda nezávislá od zhlukovacieho algoritmu. Všetky dokumenty patriace do zhluku $c$ sa spoja do jedného „super-dokumentu“. Váha termu $t$ v zhluku $c$ je definovaná ako:
  $$W_{t,c} = \text{tf}_{t,c} \cdot \log\left(1 + \frac{A}{f_t}\right)$$
  kde $\text{tf}_{t,c}$ je normalizovaná frekvencia termu $t$ v zhluku $c$, $f_t$ je jeho celková frekvencia naprieč všetkými zhlukmi a $A$ je priemerný počet slov na zhluk. Oproti klasickému TF-IDF tak identifikuje slová, ktoré sú špecifické práve pre daný zhluk oproti ostatným zhlukom.
- **Reprezentatívne dokumenty:** Výber $m$ dokumentov najbližších k centroidu zhluku v priestore použitej reprezentácie (podľa kosínusovej podobnosti), ktoré slúžia na rýchle overenie obsahu témy.
- **Pomenovanie zhlukov a hodnotenie koherencie:** Top kľúčové slová a reprezentatívne titulky možno zhrnúť ľudským anotátorom alebo veľkým jazykovým modelom (LLM) do krátkeho názvu témy. Kvalitu vyextrahovaných kľúčových slov možno kvantifikovať prostredníctvom *word intrusion testu* (Chang et al., 2009; hodnotiteľ hľadá medzi top slovami zhluku jedno „vniknuté“ slovo z iného zhluku). Automatickou náhradou ľudského hodnotenia je **koherencia NPMI** (Bouma, 2009; Röder et al., 2015): pre každú dvojicu top slov $w_i, w_j$ sa počíta $\text{NPMI} = \log\frac{P(w_i, w_j)}{P(w_i)P(w_j)} \big/ \left(-\log P(w_i, w_j)\right) \in [-1, 1]$ z ich spoločného výskytu v dokumentoch; vyššia hodnota znamená, že slová sa v textoch naozaj vyskytujú spolu.

### 2.5 Metriky vyhodnotenia

V úlohe zhlukovania rozlišujeme interné metriky (bez znalosti skutočných tried), externé metriky (porovnanie s referenčnými štítkami) a metriky stability:

- **Silhouette skóre** (Rousseeuw, 1987; $s \in [-1, 1]$, vyššie je lepšie): Pre každý bod porovnáva priemernú vnútrozhlukovú vzdialenosť $a(i)$ so vzdialenosťou k najbližšiemu cudziemu zhluku $b(i)$: $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$. **Dôležité obmedzenie:** Silhouette závisí od geometrie a dimenzionality priestoru, preto je vhodné na výber $k$ v rámci *tej istej* reprezentácie, no nemožno ním priamo porovnávať kvalitu zhlukovania naprieč rôznymi priestormi (napr. 100D LSA vs. 384D vs. 1024D embeddingy).
- **Davies-Bouldin index** (Davies & Bouldin, 1979; $\text{DB} \ge 0$, nižšie je lepšie): Pomer priemerného vnútrozhlukového rozptylu k vzdialenosti medzi centroidmi zhlukov.
- **V-measure, Homogeneity a Completeness (Rosenberg & Hirschberg, 2007)** ($\in [0, 1]$, vyššie je lepšie): *Homogeneity* ($h$) meria, či každý zhluk obsahuje len dokumenty jednej referenčnej kategórie; *Completeness* ($c$) meria, či všetky dokumenty jednej kategórie skončili v jednom zhluku. *V-measure* je ich harmonický priemer $V = \frac{2hc}{h+c}$. Treba poznamenať, že v knižnici `scikit-learn` používa metrika NMI predvolene aritmetický priemer (`average_method='arithmetic'`), čím je matematicky totožná s *V-measure*; rozklad na *Homogeneity* a *Completeness* preto poskytuje podstatne viac diagnostickej informácie. **Dôležité obmedzenie:** V-measure ani homogenita nie sú korigované na náhodu. S rastúcim počtom zhlukov homogenita rastie sama od seba (v extrémnom prípade, keď je každý dokument samostatný zhluk, je $h = 1$), preto nie je férové porovnávať metódu s 12 zhlukmi a metódu so 100 zhlukmi len podľa homogenity alebo V-measure.
- **AMI (*Adjusted Mutual Information*, Vinh et al., 2010)** ($\le 1$, 0 zodpovedá náhodnému rozdeleniu): Vzájomná informácia s korekciou na očakávanú hodnotu pri náhodnom rozdelení s rovnakými veľkosťami zhlukov. Na rozdiel od V-measure netrestá ani neodmeňuje samotný počet zhlukov, preto je vhodnejšia na porovnanie K-Means s pevným $k$ a HDBSCAN s desiatkami zhlukov.
- **ARI (*Adjusted Rand Index*, Hubert & Arabie, 1985)** ($\in [-1, 1]$, 0 zodpovedá náhodnému rozdeleniu, 1 dokonalej zhode): Meria párovú zhodu zaradenia dvojíc dokumentov s korekciou na náhodu. Používa sa tak na porovnanie s referenčnými kategóriami, ako aj na meranie **stability zhlukovania** (priemerné párové ARI medzi rôznymi náhodnými seedmi).

### 2.6 Súvisiace práce a existujúce riešenia

- **Pravdepodobnostné tematické modely:** Klasickým prístupom k objavovaniu tém je **LDA** (*Latent Dirichlet Allocation*, Blei et al., 2003), ktorá modeluje dokument ako zmes tém a tému ako rozdelenie nad slovami. Na krátkych textoch (titulky, perexy, tweety) však LDA trpí riedkosťou spoluvýskytov slov, keďže krátky dokument obsahuje príliš málo slov na spoľahlivý odhad zmesi tém. Práve to je motivácia pre prístupy nad hustými embeddingmi.
- **Tematické modely nad embeddingmi:** **Top2Vec** (Angelov, 2020) a **BERTopic** (Grootendorst, 2022) nahrádzajú pravdepodobnostný model postupnosťou embedding → UMAP → HDBSCAN → popis témy (BERTopic cez c-TF-IDF). Náš návrh preberá architektúru BERTopic, no hodnotí ju oproti K-Means a lexikálnemu baselinu na slovenských dátach so známymi rubrikami.
- **Benchmarky textových embeddingov:** **MTEB** (Muennighoff et al., 2023) zaviedol jednotný protokol hodnotenia embeddingov, pri zhlukovaní sa embeddingy zhlukujú K-Means s počtom zhlukov rovným počtu kategórií a výsledok sa hodnotí metrikou V-measure. Slovenský **SkMTEB** (Šuppa et al., 2026) obsahuje päť zhlukovacích úloh vrátane `SMESumCategoryClustering`, ktorú používame. Zhlukovanie je v SkMTEB najťažšia rodina úloh (V-measure modelov sa pohybuje približne od 17 do 50). V priemere cez päť zhlukovacích úloh dosiahol `multilingual-e5-large-instruct` najvyššie skóre zo všetkých modelov (49,69), malý slovenský `e5-sk-small` (45 M parametrov) 40,95. Výsledky po jednotlivých úlohách článok neuvádza, preto naše čísla na SMESum môžeme s SkMTEB porovnať len rádovo a v poradí modelov.
- **Slovenské NLP nástroje:** Pre lematizáciu a POS značkovanie slovenčiny používame **Stanza** (Qi et al., 2020), ktorá je trénovaná na slovenskom Universal Dependencies korpuse. Slovenský embeddingový model `e5-sk-small` pochádza od tej istej skupiny (`slovak-nlp`) ako SkMTEB a je v benchmarku hodnotený (Šuppa et al., 2026).

---

## 3. Návrh metódy a výber testovacích dát

### 3.1 Výber a charakteristika testovacích datasetov

Pre experimentálne overenie boli zvolené dva datasety — hlavný slovenský korpus a anglický kontrolný benchmark:

1. **Hlavný dataset — `NaiveNeuron/SMESum` (slovenské správy):**
   - **Zdroj a protokol:** Verejný benchmark dostupný na HuggingFace (revízia `c5a6521a4ddce3450fb04ba218623681a9189c6d`), hodnotený podľa štandardizovaného protokolu zo slovenského benchmarku **SkMTEB** (`SMESumCategoryClustering`), t. j. na testovacom splite s použitím polí `title + introduction` ako vstupného textu a `category` ako referenčnej rubriky (po odfiltrovaní nezaradenej triedy `"none"`). Licencia: obsah © Petit Press (akademické použitie), dataset split pod MIT.
   - **Rozsah a dĺžka textov:** Po vyčistení tvorí dataset **7 233 dokumentov** rozdelených do **12 redakčných kategórií**. Dokumenty sú veľmi krátke — priemerná dĺžka je **20,0 slov**, medián **19 slov**.
   - **Silná triedna nevyváženosť:** Najväčšie rubriky tvoria väčšinu korpusu (*svet*: 2 738 / 37,9 %; *domov*: 1 315 / 18,2 %; *ekonomika*: 1 276 / 17,6 %; *sport*: 878 / 12,1 %), zatiaľ čo menšinové rubriky sú zastúpené len desiatkami článkov (*bratislava*: 296; *tech*: 250; *auto*: 117; *kultura*: 110; *zena*: 88; *komentare*: 88; *primar*: 51; *cestovanie*: 26). Táto štruktúra verne odráža reálne spravodajské archívy, kde majú rubriky neostrú hranicu (napr. články o automobilkách v *ekonomika* vs. *auto*).

2. **Kontrolný dataset — `20 Newsgroups` (anglické diskusné príspevky):**
   - **Zdroj a účel:** Klasický benchmark z knižnice `scikit-learn` (`fetch_20newsgroups`, `subset="all"`). Slúži na validáciu správnosti celej pipeline na inom jazyku s vyváženejšími a tematicky ostrejšími triedami.
   - **Prevencia úniku informácií (*data leakage*):** Pri načítaní boli povinne odstránené hlavičky, päty a citácie (`remove=("headers", "footers", "quotes")`), keďže e-mailové hlavičky priamo obsahujú názov diskusnej skupiny (`Newsgroups: ...`), čo by umelo nadhodnocovalo výsledky.

### 3.2 Architektúra riešenia a experimentálny pipeline

Celý experiment je konfigurovaný deklaratívne v súbore `config.yaml` (fixný `seed: 42`, presné revízie modelov na HuggingFace, ukladanie behov a artefaktov v **MLflow**). Pipeline má nasledujúce fázy:

1. **Spoločné čistenie a vetvené predspracovanie (`src/preprocess.py`):**
   - Spoločne sa normalizujú biele znaky, vyradia sa prázdne dokumenty, dokumenty kratšie ako `min_words: 3` a presné textové duplikáty (na `sme` vyradených 0 z 7 233 dokumentov).
   - **TF-IDF vetva:** Pre slovenčinu sa aplikuje neurónová lematizácia a POS značkovanie cez knižnicu **Stanza** (`tokenize,pos,lemma`), pričom sa ponechajú len plnovýznamové slovné druhy `keep_upos: [NOUN, PROPN, ADJ, VERB]`, prevedú sa na malé písmená a odstráni sa interpunkcia, číslice a jednopísmenové tokeny (pre kontrolný anglický `20ng` sa použije konverzia na malé písmená a `ENGLISH_STOP_WORDS`).
   - **Embeddingová vetva:** Ponecháva prirodzený text bez lematizácie a odstraňovania stop-slov, s orezaním dĺžky na `embed_max_chars: 2000`.
   - *Príklad z datasetu SMESum:*
     - **Pôvodný text:** *„Fico: Je úspech, že na summite EÚ odznela aj téma dvojitej kvality potravín Podľa neho je dvojitá kvalita potravín príkladom rozdeľovania Európanov na občanov prvej a druhej kategórie.“*
     - **TF-IDF vetva:** *„fico úspech summita eú odznieť téma dvojitý kvalita potravina dvojitý kvalita potravina príklad rozdeľovanie európan občan prvý druhý kategória“*
     - **Embeddingová vetva:** zachovaný pôvodný text (len s príslušným prefixom modelu).

2. **Reprezentácie dokumentov (`src/embed.py`):**
   - **Baseline (`tfidf`):** `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True)` nasledovaný `TruncatedSVD(n_components=100)` a L2 normalizáciou (`Normalizer`).
   - **Slovenský model (`e5-sk-small`):** `slovak-nlp/e5-sk-small` (384 dimenzií, `max_seq_length=512`, podľa model card pre zhlukovanie bez prefixu `""`). Navyše sme uskutočnili **abláciu prefixu** oproti variantu `e5-sk-small-query` s prefixom `"query: "`, keďže v SkMTEB prefix pomohol menšiemu modelu.
   - **Viacjazyčný inštrukčný model (`me5-large-instruct`):** `intfloat/multilingual-e5-large-instruct` (1 024 dimenzií, s MTEB promptom `"Instruct: Identify the topic or theme of the given text.\nQuery: "`). Všetky embeddingy sú L2 normalizované.

3. **Zhlukovacie algoritmy (`src/cluster.py`):**
   - **K-Means (`n_init=10`):** Testovaný vždy v dvoch režimoch: (a) so známym počtom rubrík $k = k_{\text{true}}$ ($k=12$ pre SME) a (b) s automaticky zvoleným $k = k_{\text{sil}}$ maximalizujúcim kosínusové Silhouette skóre v intervale $k \in [2, 30]$.
   - **UMAP + HDBSCAN (pre embeddingové reprezentácie):** Najprv redukcia do **5D** pomocou UMAP (`n_components=5, n_neighbors=15, min_dist=0.0, metric="cosine"`), následne HDBSCAN (`min_cluster_size=15, prediction_data=True`) v **oboch stratégiách výberu zhlukov**: `eom` aj `leaf`. Pre samotnú **2D vizualizáciu** sa počíta nezávislá 2D UMAP projekcia (`n_components=2, min_dist=0.1`).

4. **Extrakcia popisu zhlukov (`src/describe.py`):**
   - Používame **c-TF-IDF** nad lematizovanými textami (unigramy aj bigramy `ngram_range=(1, 2)`), pričom sa pred výpočtom **odfiltrujú šumové dokumenty** (`label != -1`) a frekventované obsahovo prázdne slovesá/všeobecné slová (`_DESC_STOPWORDS`, napr. *mať, byť, môcť, chcieť, ísť, rok, nový, ďalší*), aby neprekrývali tému zhluku.
   - Pre každý zhluk sa vyberie top 10 c-TF-IDF termov, 3 najbližšie reprezentatívne titulky ku kosínusovému centroidu zhluku a vygeneruje sa hárok aj kľúč pre **test vniknutého slova** (*word intrusion test* — 5 top slov zhluku + 1 slovo z iného zhluku).

5. **Protokol hodnotenia (`src/evaluate.py`, `src/run.py`):**
   - Externé metriky (*V-measure, Homogeneity, Completeness, ARI*; pri HDBSCAN počítané tak so šumom ako aj bez šumu `*_no_noise`), interné metriky (*Silhouette*, *Davies-Bouldin*), **stabilita naprieč 10 seedmi** (`seeds = 0..9`), **holdout simulácia produkcie** (trénovanie na 80 % dát a priradenie zvyšných 20 % bez pretrénovania; pre `tfidf` sa `TfidfVectorizer + SVD` fituje striktne iba na trénovacích 80 %, aby nedošlo k úniku dát) a **analýza citlivosti UMAP + HDBSCAN** na `e5-sk-small` pre $3 \times 3 \times 2 = 18$ kombinácií (`n_neighbors` $\in \{5, 15, 50\}$, `min_cluster_size` $\in \{15, 40, 100\}$, `selection` $\in \{\text{eom}, \text{leaf}\}$).

6. **Doplnkové analýzy (`src/extra.py`):** Používajú rovnaké funkcie, seed aj cache ako hlavný beh, takže reprodukujú presne tie isté zhluky (overené zhodou V-measure na 6 desatinných miest; jedinou výnimkou je triviálny variant 20NG K-Means s k = 2, kde je rozdiel 0,0003). Obsahujú:
   - **AMI** pre všetky varianty,
   - **koherenciu NPMI** top 10 c-TF-IDF slov, počítanú zo spoločného výskytu v lematizovaných dokumentoch korpusu,
   - **férové porovnanie** K-Means a HDBSCAN pri rovnakom počte zhlukov a na rovnakej podmnožine dokumentov,
   - **počet zhlukov HDBSCAN pre každý seed** (42 aj 0..9),
   - **Silhouette krivku TF-IDF** na rozšírenom rozsahu $k \in [2, 60]$.
   
   Výsledky sú v `outputs/<dataset>/extra/`. Ľudský test vniknutého slova sa vyhodnocuje skriptom `src/intruder_score.py` (presnosť podľa Chang et al., 2009, a zhoda hodnotiteľov).

---

## 4. Experimentovanie a vyhodnotenie

### 4.1 Kvantitatívne výsledky na datasete SMESum (7 233 dokumentov)

Kompletné výsledky všetkých 10 porovnávaných variantov na hlavnom slovenskom datasete sumarizuje nasledujúca tabuľka (čísla pochádzajú priamo z `outputs/sme/metrics.csv`; varianty HDBSCAN sú jeden beh so seedom 42):

| Metrika | TF-IDF KMeans (k=12) | TF-IDF KMeans (k=30, sil.) | e5-sk KMeans (k=12) | e5-sk KMeans (k=3, sil.) | e5-sk HDBSCAN (eom) | e5-sk HDBSCAN (leaf) | me5-large KMeans (k=12) | me5-large KMeans (k=2, sil.) | me5-large HDBSCAN (eom) | me5-large HDBSCAN (leaf) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Počet zhlukov** | 12 | 30 | 12 | 3 | 56 | 70 | 12 | 2 | 109 | 118 |
| **Podiel šumu** | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 42,6 % | 54,4 % | 0,0 % | 0,0 % | 27,2 % | 31,2 % |
| **V-measure** | 0,157 | 0,164 | 0,350 | 0,313 | 0,363 | 0,294 | **0,426** | 0,313 | 0,317 | 0,311 |
| **V-measure (bez šumu)** | — | — | — | — | 0,487 | 0,469 | — | — | 0,388 | 0,392 |
| **Homogeneity** | 0,174 | 0,227 | 0,414 | 0,241 | 0,455 | 0,355 | 0,502 | 0,189 | 0,503 | 0,487 |
| **Homogeneity (bez šumu)** | — | — | — | — | 0,701 | 0,754 | — | — | 0,684 | 0,699 |
| **Completeness** | 0,142 | 0,128 | 0,303 | 0,445 | 0,302 | 0,251 | 0,369 | 0,907 | 0,231 | 0,229 |
| **AMI** | 0,153 | 0,156 | 0,347 | 0,312 | 0,351 | 0,276 | **0,423** | 0,313 | 0,296 | 0,289 |
| **AMI (bez šumu)** | — | — | — | — | 0,472 | 0,447 | — | — | 0,366 | 0,366 |
| **ARI** | 0,100 | 0,042 | 0,200 | 0,235 | 0,132 | 0,027 | **0,261** | 0,143 | 0,027 | 0,023 |
| **ARI (bez šumu)** | — | — | — | — | 0,278 | 0,093 | — | — | 0,050 | 0,048 |
| **Silhouette (vlastný priestor)** | 0,092 | 0,144 | 0,046 | 0,054 | 0,050 | 0,068 | 0,137 | 0,261 | 0,166 | 0,159 |
| **Davies-Bouldin (vlastný priestor)** | 4,128 | 3,209 | 4,977 | 5,461 | 3,601 | 3,469 | 2,786 | 1,786 | 2,265 | 2,252 |
| **V-measure (10 seedov, priemer)** | 0,150 | 0,163 | 0,359 | 0,313 | 0,294 | 0,288 | **0,420** | 0,313 | 0,320 | 0,312 |
| **Stabilita (párové ARI)** | 0,538 | 0,468 | 0,701 | 0,961¹ | 0,989² | 0,662 | 0,703 | 1,000¹ | 0,651 | 0,622 |
| **Holdout: podiel priradených** | 100,0 % | 100,0 % | 100,0 % | 100,0 % | 100,0 %² | 30,5 % | 100,0 % | 100,0 % | 68,2 % | 63,0 % |
| **Holdout: ARI** | 0,067 | 0,036 | 0,191 | 0,200 | 0,128 | 0,007 | **0,253** | 0,142 | 0,089 | 0,035 |
| **Koherencia NPMI top slov (priemer)** | −0,078 | −0,070 | **0,060** | 0,015 | 0,051 | 0,041 | −0,002 | 0,037 | −0,038 | −0,046 |
| **Čas reprezentácie (s)** | 0,285 | 0,285 | 11,086 | 11,086 | 11,086 | 11,086 | 323,125 | 323,125 | 323,125 | 323,125 |
| **Čas zhlukovania (s)** | 0,341 | 0,442 | 0,822 | 0,262 | 6,724 | 6,669 | 2,272 | 0,422 | 6,845 | 6,860 |

*Tučne je najlepšia hodnota v riadku pre hlavné metriky. Pri degenerovaných riešeniach sa nevyznačuje:* ¹ *riešenie s 2–3 zhlukmi (šport vs. zvyšok) je triviálne stabilné aj úplné;* ² *pri seedoch 0..9 aj v holdoute (trénovanie na 80 % dát) sa e5-sk HDBSCAN (eom) zrútil na 2 zhluky, takže stabilita a 100 % priradených dokumentov sa týkajú iného riešenia než 56 zhlukov zo seedu 42 (pozri 4.2). Riadky AMI a NPMI pochádzajú z `outputs/sme/extra/ami_npmi.csv`.*

#### Zistenia a odpovede na výskumné otázky:

1. **Embeddingy výrazne prekonávajú TF-IDF + LSA (odpoveď na VO1):** Pri rovnakom počte zhlukov $k = 12$ dosahuje lexikálny baseline `tfidf + KMeans` len `V-measure = 0,157` a `ARI = 0,100` (a na holdoute klesá až na `ARI = 0,067`). Naopak `e5-sk-small` viac než zdvojnásobuje kvalitu (`V-measure = 0,350`, `ARI = 0,200`) a inštrukčný model `me5-large-instruct` dosahuje najlepší súlad s rubrikami zo všetkých testovaných metód (**`V-measure = 0,426`, `Homogeneity = 0,502`, `ARI = 0,261`, `holdout ARI = 0,253`**). Daňou za túto kvalitu je výpočtový čas reprezentácie: 0,29 s (TF-IDF) vs. 11,1 s (`e5-sk-small`) vs. 323,1 s (`me5-large-instruct` na MPS). Rovnaké poradie ukazuje aj na náhodu korigovaná metrika AMI (0,153 vs. 0,347 vs. 0,423). Poradie oboch embeddingových modelov zodpovedá SkMTEB, kde `multilingual-e5-large-instruct` dosahuje najvyšší priemer zo zhlukovacích úloh (49,69) a `e5-sk-small` 40,95 (Šuppa et al., 2026). Naše hodnoty na SMESum (35,0 a 42,6 bodu V-measure) ležia v rozsahu, ktorý SkMTEB uvádza pre zhlukovanie (približne 17–50). Priamo porovnať ich nemožno, lebo článok neuvádza výsledok pre samotnú úlohu SMESum a hodnotí jedným behom MTEB.
2. **Prečo zlyháva automatická voľba $k$ cez Silhouette na embeddingoch:** Krivky Silhouette (`silhouette_me5-large-instruct.png`, `silhouette_e5-sk-small.png`, `silhouette_tfidf.png` v priečinku `outputs/sme/figures/`) ukazujú, že v hustých embeddingových priestoroch dosahuje Silhouette globálne maximum pri minimálnych hodnotách $k = 2$ (`me5-large-instruct`, `0,261`) a $k = 3$ (`e5-sk-small`, `0,054`). V týchto prípadoch algoritmus oddelí najmä extrémne kompaktnú skupinu *šport* (97 % čistota pri $k=2$) od zvyšku celého spravodajstva (`Completeness = 0,907`, no `Homogeneity = 0,189`). Naopak pri 100D LSA reprezentácii Silhouette rastie až k hornej hranici $k = 30$, kde však vzniká jeden megazhluk (1 426 článkov) popri množstve drobných zhlukov (`ARI = 0,042`). Keďže maximum leží na hranici prehľadávaného rozsahu, rozsah sme v doplnkovej analýze rozšírili na $k \in [2, 60]$ (`outputs/sme/extra/silhouette_tfidf_k2_60.csv`). Silhouette rastie takmer monotónne až po $k = 59$ (0,195), takže pre TF-IDF + LSA **nemá zmysluplné maximum**. Pri oboch typoch reprezentácie je teda Silhouette na týchto dátach nepoužiteľné na voľbu $k$: v embeddingoch uprednostní triviálne rozdelenie „šport vs. zvyšok“, v LSA čo najviac malých zhlukov.
3. **K-Means vs. UMAP + HDBSCAN (odpoveď na VO2):** HDBSCAN nepozná hranicu 12 redakčných rubrík a rozkladá spravodajstvo na jemnejšie **mikrotémy** (56 až 118 zhlukov). Po odfiltrovaní šumu dosahuje vysokú homogenitu (`0,754` pre `e5-sk-small + HDBSCAN (leaf)`, `0,701` pre `eom`). Toto číslo však **nemožno priamo porovnávať s K-Means pri k = 12**, a to z dvoch dôvodov: homogenita rastie s počtom zhlukov a „bez šumu“ znamená hodnotenie len na ľahších dokumentoch, ktoré HDBSCAN dokázal zaradiť. Férové porovnanie (`outputs/sme/extra/fair_comparison.csv`) ukazuje:
   - Samotný výber dokumentov mimo šumu zlepší aj K-Means: `e5-sk-small + KMeans (k=12)` má na tých istých 4 152 dokumentoch, ktoré eom nezaradil do šumu, `V-measure = 0,436` (na celom korpuse 0,350) a `ARI = 0,335`, teda vyššie ARI než samotný HDBSCAN (`0,278`).
   - Pri rovnakom počte zhlukov a na rovnakých dokumentoch má `e5-sk-small + HDBSCAN` mierny náskok pred K-Means: homogenita 0,701 vs. 0,658 (eom, k = 56) a 0,754 vs. 0,694 (leaf, k = 70), AMI 0,472 vs. 0,406 a 0,447 vs. 0,401.
   - Pri `me5-large-instruct` náskok úplne mizne: HDBSCAN (eom) 0,684 vs. K-Means s k = 109 0,687 (homogenita), AMI 0,366 vs. 0,364.
   
   Záver pre VO2: výhoda HDBSCAN nie je v lepšej zhode s rubrikami. HDBSCAN dokáže **odmietnuť nejednoznačné dokumenty** (šum) a sám nájsť počet tém. Za to platí 27–54 % nezaradených dokumentov a, ako ukazuje časť 4.2, nestabilitou voľby `eom`.
4. **Generalizácia na nové dokumenty (Holdout 80/20):** K-Means priraďuje 100 % nových dokumentov a pri `me5-large-instruct (k=12)` si takmer bezo zvyšku udržiava kvalitu (`holdout ARI = 0,253`, `holdout V-measure = 0,436`). Naopak HDBSCAN je pri `approximate_predict` v 5D UMAP priestore výrazne citlivejší na konzervatívnosť hraníc zhlukov: pri `e5-sk-small (leaf)` priradil iba **30,5 %** nových dokumentov (zvyšok označil ako `-1`), čo zrazilo `holdout ARI` na `0,007`. Zdanlivo dobrý výsledok `e5-sk-small (eom)` (100 % priradených, `holdout ARI = 0,128`) **neznamená dobrú generalizáciu 56 mikrotém**. Model natrénovaný na 80 % dát sa zrútil na 2 zhluky (`outputs/sme/extra/hdbscan_seeds.csv`) a nové dokumenty len rozdeľoval na „šport“ a „zvyšok“. Pri `me5-large-instruct (eom)` model z holdoutu našiel 94 zhlukov (na celých dátach 109) a priradil 68,2 % nových dokumentov.

![Krivka Silhouette skóre pre model me5-large-instruct](outputs/sme/figures/silhouette_me5-large-instruct.png)

### 4.2 Stabilita naprieč 10 seedmi, citlivosť hyperparametrov a ablácia prefixu

#### Stabilita (10 náhodných seedov `0..9`)

Rozdelenie metrík stability zobrazuje obrázok nižšie (`outputs/sme/figures/stabilita.png`).

![Stabilita zhlukovania naprieč 10 seedmi](outputs/sme/figures/stabilita.png)

- Pri `k = 12` sú oba embeddingové K-Means modely výrazne stabilnejšie (`párové ARI = 0,701 ± 0,068` pre `e5-sk-small`, `0,703 ± 0,106` pre `me5-large-instruct`) než `tfidf + KMeans` (`0,538 ± 0,099`). `V-measure` pre `me5-large-instruct (k=12)` má pritom veľmi nízky rozptyl (`0,420 ± 0,005`).
- **HDBSCAN (`eom`) pri `e5-sk-small` je nestabilný.** Doplnková analýza (`outputs/sme/extra/hdbscan_seeds.csv`) zaznamenala počet zhlukov pre každý seed. Pri `seed = 42` našiel `eom` 56 mikrotém (`V-measure = 0,363`), no **pri všetkých 10 seedoch 0..9 aj v holdoute sa zrútil na 2 zhluky** (šport vs. ostatné, `V-measure` 0,290–0,296). Párové ARI `0,989` teda neznamená stabilitu metódy, ale opakované triviálne riešenie. Výsledok so seedom 42 je výnimka (1 z 11 behov) a hlavné výsledky HDBSCAN (eom) pre `e5-sk-small` v časti 4.1 a mikrotémy v časti 4.4 treba čítať s touto výhradou. Parameter `min_cluster_size = 15` leží pri `eom` na hranici medzi riešením s 2 makrozhlukmi a desiatkami mikrozhlukov. Ostatné varianty HDBSCAN sú v počte zhlukov stabilné: `e5-sk-small (leaf)` 67–76 zhlukov, `me5-large-instruct` 104–109 (eom) a 116–124 (leaf).

#### Analýza citlivosti UMAP + HDBSCAN (`e5-sk-small`)

Tabuľka uvádza všetkých 18 kombinácií z `outputs/sme/sensitivity.csv` (seed 42):

| `n_neighbors` | `selection` | `min_cluster_size` | Počet zhlukov | Podiel šumu | V-measure | ARI | V-measure (bez šumu) | ARI (bez šumu) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 5 | eom | 15 | 86 | 35,5 % | 0,333 | 0,109 | 0,421 | 0,232 |
| 5 | eom | 40 | 2 | 0,0 % | 0,285 | 0,130 | 0,285 | 0,130 |
| 5 | eom | 100 | 2 | 0,0 % | 0,285 | 0,130 | 0,285 | 0,130 |
| 15 | eom | 15 | 56 | 42,6 % | 0,363 | 0,132 | 0,487 | 0,278 |
| 15 | eom | 40 | 2 | 0,0 % | 0,294 | 0,132 | 0,294 | 0,132 |
| 15 | eom | 100 | 2 | 0,0 % | 0,294 | 0,132 | 0,294 | 0,132 |
| 50 | eom | 15 | 2 | 0,0 % | 0,296 | 0,131 | 0,296 | 0,131 |
| 50 | eom | 40 | 2 | 0,0 % | 0,296 | 0,131 | 0,296 | 0,131 |
| 50 | eom | 100 | 2 | 0,0 % | 0,296 | 0,131 | 0,296 | 0,131 |
| 5 | leaf | 15 | 102 | 45,3 % | 0,273 | 0,015 | 0,390 | 0,053 |
| 5 | leaf | 40 | 34 | 49,2 % | 0,275 | 0,062 | 0,426 | 0,136 |
| 5 | leaf | 100 | 11 | 48,3 % | 0,249 | 0,082 | 0,409 | 0,275 |
| 15 | leaf | 15 | 70 | 54,4 % | 0,294 | 0,027 | 0,469 | 0,093 |
| 15 | leaf | 40 | 28 | 52,1 % | 0,295 | 0,067 | 0,472 | 0,168 |
| 15 | leaf | 100 | 12 | 57,1 % | 0,375 | 0,208 | 0,582 | 0,581 |
| 50 | leaf | 15 | 56 | 62,5 % | 0,269 | 0,010 | 0,488 | 0,113 |
| 50 | leaf | 40 | 25 | 57,9 % | 0,302 | 0,093 | 0,515 | 0,237 |
| 50 | leaf | 100 | 10 | 53,4 % | 0,379 | 0,185 | 0,604 | 0,564 |

**Záver z citlivosti (všetkých 18 kombinácií):** Metóda `eom` dáva viac než 2 zhluky iba pri `min_cluster_size = 15` a `n_neighbors` ≤ 15. Vo všetkých ostatných 7 kombináciách z 9 sa zrúti na **2 zhluky**: šport ako izolovaný ostrov v 5D UMAP priestore a celý zvyšok korpusu. Metóda `leaf` pri `min_cluster_size = 100` dáva 10–12 zhlukov a pri `n_neighbors` ∈ {15, 50} dosahuje najlepšie výsledky celej analýzy (`V-measure` 0,375–0,379 a `ARI` 0,185–0,208; na dokumentoch mimo šumu až `V-measure = 0,604` a `ARI = 0,581`). Toto nastavenie však **nie je robustné**: pri `n_neighbors = 5` tá istá kombinácia klesne na `V-measure = 0,249` a `ARI = 0,082`. Navyše vo všetkých variantoch `leaf` ostáva 45–62 % článkov nezaradených ako šum. Na krátkych slovenských správach teda UMAP + HDBSCAN vyžaduje starostlivé ladenie a žiadne nastavenie nie je zároveň stabilné, jemnozrnné aj s nízkym podielom šumu.

#### Ablácia prefixu pre `e5-sk-small`

V SkMTEB pridanie promptu mierne zlepšilo celkový priemer `e5-sk-small` naprieč všetkými úlohami (70,56 → 71,07; Šuppa et al., 2026). Pri zhlukovaní SMESum sme pozorovali opačný, no malý efekt: s prefixom `"query: "` je `V-measure = 0,3503 ± 0,0053`, bez prefixu `0,3590 ± 0,0085` (K-Means, k = 12, 10 seedov). Rozdiel je približne o veľkosti jednej smerodajnej odchýlky, takže na SMESum ho nepovažujeme za presvedčivý. Jednoznačnejší je na kontrolnom 20 Newsgroups: `0,4970 ± 0,0080` s prefixom vs. `0,5320 ± 0,0039` bez neho. Oba výsledky sú v súlade s odporúčaním z dokumentácie modelu používať pre zhlukovanie text bez prefixu.

### 4.3 Vizualizácie štruktúry zhlukov

Nasledujúce grafy ilustrujú geometrické oddelenie tém a ich vzťah k redakčným kategóriám pre najúspešnejší partičný model (`me5-large-instruct + KMeans, k=12`) a jemnozrnný hustotný model (`e5-sk-small + UMAP + HDBSCAN, eom`):

![2D UMAP mapa dokumentov pre me5-large-instruct + KMeans (k=12)](outputs/sme/figures/mapa_me5-large-instruct_kmeans_k12.png)

Na 2D UMAP mape modelu `me5-large-instruct` je viditeľný výrazne izolovaný „ostrov“ vpravo hore tvorený dvoma športovými zhlukmi (zhluk 3 — kolektívne športy, zhluk 10 — individuálne športy), zatiaľ čo hlavný kontinent spravodajstva plynule prechádza od ekonomiky (zhluk 0 vľavo) cez technológie (zhluk 8 hore) a domácu politiku/verejnú správu (zhluk 5 žltou a zhluk 11 zelenou) až po zahraničnú politiku (zhluk 9 dole) a konflikty/kriminalitu (zhluky 1 a 6).

![Kontingenčná heatmapa zhlukov a skutočných kategórií pre me5-large-instruct + KMeans (k=12)](outputs/sme/figures/heatmapa_me5-large-instruct_kmeans_k12.png)

Matica zámen (heatmapa) potvrdzuje príčinu rozdielov v externých metrikách:

- Kategórie **sport** (515 + 335 = 850 z 878 článkov, t. j. **96,8 %**) a **ekonomika** (640 článkov v zhluku 0 + 168 v doprave + 227 vo verejných politikách) tvoria ostré jadrá.
- Rozsiahla rubrika **svet** (2 738 článkov) sa prirodzene štiepi podľa obsahu do viacerých sémantických tém: diplomacia a USA/EÚ (1 009 článkov v zhluku 9), vojnové konflikty (661 v zhluku 1), súdy/kriminalita v zahraničí (342 v zhluku 6) a prírodné katastrofy (218 v zhluku 2).
- Malé rubriky ako *cestovanie* (26), *primar* (51), *komentare* (88) a *zena* (88) pri $k=12$ nedokážu obsadiť samostatný globálny centroid K-Means a rozpúšťajú sa najmä v zhluku 4 (*kultúra a životný štýl*) alebo v politických zhlukoch (*komentare*).

![2D UMAP mapa pre e5-sk-small + UMAP + HDBSCAN (eom)](outputs/sme/figures/mapa_e5-sk-small_hdbscan_eom.png)

Na mape HDBSCAN (`eom`) sivé body reprezentujú šum (42,6 % článkov na pomedzí tém), kým farebné zhluky predstavujú husté ostrovčeky mikrotém. Ide o beh so seedom 42; pri ostatných seedoch sa `eom` zrúti na 2 zhluky (pozri 4.2), takže mapa ukazuje, čo HDBSCAN *dokáže* nájsť, nie typický výsledok.

### 4.4 Kvalitatívna interpretácia zhlukov a extrakcia popisu (VO3)

Nasledujúca tabuľka uvádza všetkých **12 zhlukov** najlepšieho modelu **`me5-large-instruct + KMeans (k=12)`**, doplnených o manuálne interpretované názvy tém, c-TF-IDF kľúčové slová, dominantnú redakčnú rubriku a príklad reprezentatívneho titulku najbližšieho k centroidu (`outputs/sme/clusters_me5-large-instruct_kmeans_k12.csv`):

| Zhluk | Veľkosť | Priradený názov témy | Top c-TF-IDF slová | Dominantná kategória | Ukážka reprezentatívneho titulku |
|---:|---:|---|---|---|---|
| **0** | 666 | Makroekonomika, banky a trhy | *banka, percent, ekonomika, klesnúť, cena, rast, firma, trh, zisk, americký* | ekonomika (96 %) | *Nemecký priemysel klesol už štvrtý mesiac po sebe* |
| **1** | 718 | Ozbrojené konflikty a terorizmus | *útok, človek, zahynúť, islamský, vojak, štát, výbuch, islamský štát, lietadlo, vyžiadať* | svet (92 %) | *Pri útoku ozbrojencov v Mali zahynuli dvaja vojaci OSN* |
| **2** | 422 | Počasie, prírodné katastrofy a požiare | *požiar, človek, búrka, voda, silný, zasiahnuť, zemetrasenie, stupeň, slovensko, meteorológ* | svet (52 %) | *Orkán Friederike napáchal v Nemecku škody za miliardu eur* |
| **3** | 521 | Kolektívne športy (futbal a hokej) | *liga, zápas, gól, hráč, slovák, slovan, klub, prehrať, streliť, zdolať* | sport (99 %) | *Slováci odvrátili prehru Chicaga. Pánik asistoval pri góle Hossu* |
| **4** | 594 | Kultúra, spoločnosť a životný štýl | *zomrieť, dieťa, človek, film, svet, žena, slovensko, deň, cena, slovenský* | svet (21 %) | *Bill Gates navštívil Slovensko, dcéru podporil na jazdeckých pretekoch* |
| **5** | 790 | Domáca politika a voľby | *strana, voľba, vláda, prezident, poslanec, kandidát, minúta, kisko, fico, komentár* | domov (58 %) | *Jurinová a Viskupič už nie sú poslanci parlamentu* |
| **6** | 630 | Kriminalita, polícia a súdnictvo | *polícia, súd, muž, vražda, väzenie, prípad, trest, kauza, trestný, policajt* | svet (54 %) | *Prokurátor prepustil obvinených exsiskárov, ktorých zadržala NAKA* |
| **7** | 460 | Automobilizmus a bratislavská doprava | *auto, bratislava, doprava, mesto, dopravný, diaľnica, vozidlo, bratislavský, model, cesta* | ekonomika (37 %) | *Érsek posunul odhad dokončenia obchvatu Bratislavy o jeden rok* |
| **8** | 298 | Technológie, internet a vesmír | *podcast, hacker, google, vedec, internet, facebook, smartfón, dát, vesmír, vesmírny* | tech (57 %) | *NATO varovalo Nemecko pred zavedením 5G siete s účasťou Huawei* |
| **9** | 1 184 | Zahraničná politika a diplomacia | *trump, prezident, únia, krajina, migrant, dohoda, usa, vláda, americký, irán* | svet (85 %) | *USA: Trump ohlásil dohodu s Mexikom o migrácii, clá odložil na neurčito* |
| **10** | 350 | Individuálne športy (cyklistika, tenis, lyžovanie) | *sagan, etap, vyhrať, slovenský, skončiť, získať, postúpiť, kolo, turnaj, finál* | sport (96 %) | *Čepelová deklasovala nasadenú trojku, vo finále kvalifikácie sú aj ďalší dvaja Slováci* |
| **11** | 600 | Verejné politiky (školstvo, zdravotníctvo) | *ministerstvo, zákon, škola, návrh, eur, dieťa, slovensko, učiteľ, školstvo, zdravotníctvo* | domov (47 %) | *Sociálne štipendium pre vysokoškolákov bude vyššie* |

![Top slová c-TF-IDF pre me5-large-instruct + KMeans (k=12)](outputs/sme/figures/slova_me5-large-instruct_kmeans_k12.png)

#### Porovnanie s jemnozrnnými mikrotémami HDBSCAN a lexikálnym baselineom

- **Vyššia čistota mikrotém v HDBSCAN (beh so seedom 42, nereprodukuje sa pri iných seedoch, pozri 4.2):** Kým K-Means pri $k=12$ spája rôznorodé technologické alebo ekonomické správy do širších celkov, `e5-sk-small + UMAP + HDBSCAN (eom)` v tomto behu vyčlenil mimoriadne špecifické a takmer 100 % čisté mikrozhluky, ako napríklad: zhluk **8** (*Cirkev a sexuálne zneužívanie*: *pápež, kňaz, františek, cirkev*, 100 % *svet*), zhluk **13** (*Katalánske referendum*: *katalánsky, puigdemont, španielsky*, 97 % *svet*), zhluk **15** (*Ekonomický dopad brexitu*: 100 % *ekonomika* — oddelený od politického brexitu v zhluku **14**!), zhluk **21** (*Vesmír a NASA*: 84 % *tech*), zhluk **24** (*Automobilový priemysel*: 75 % *auto*), zhluk **25** (*Smartfóny Apple/Samsung*: 77 % *tech*) či zhluk **33** (*Centrálne banky a úrokové sadzby*: 100 % *ekonomika*).
- **Slabina lexikálneho `tfidf + KMeans (k=12)`:** Ako ukazuje `outputs/sme/clusters_tfidf_kmeans_k12.csv`, bez sémantických embeddingov vznikol jeden nevyvážený megazhluk (zhluk 5 s **2 448** dokumentmi miešajúci USA, útoky, ceny a dohody) a viaceré zhluky obsahujú tematicky nesúrodé titulky (napr. v zhluku 0 sa pri politických kľúčových slovách ocitli články o futbalistoch Škriniarovi a Ronaldovi; v zhluku 1 o ministerstvách a zákonoch titulok o parazitickej hube a chrobákoch).

#### Protokol hodnotenia koherencie (*Word Intrusion Test*)

Pre každú metódu boli automaticky vygenerované hodnotiace hárky a kľúče v `outputs/sme/intruder/`. Princíp overenia ilustrujú vybrané položky z `outputs/sme/intruder/me5-large-instruct_kmeans_k12_hodnotitel.csv`:

- Zhluk 0 (Ekonomika): `{klesnúť, cena, zápas, percent, ekonomika, banka}` → vniknuté slovo podľa kľúča: **`zápas`** (ľahko identifikovateľné).
- Zhluk 3 (Kolektívne športy): `{gól, zápas, liga, hráč, slovák, strana}` → vniknuté slovo: **`strana`**.
- Zhluk 6 (Kriminalita a súdy): `{väzenie, zahynúť, súd, muž, polícia, vražda}` → vniknuté slovo: **`zahynúť`** (náročnejšie, keďže ide o sémanticky susedné zhluky kriminality a útokov).
- Zhluk 8 (Technológie): `{hacker, podcast, vedec, google, internet, polícia}` → vniknuté slovo: **`polícia`**.

**Stav:** Hárky sú pripravené pre nezávislých hodnotiteľov a vyhodnotenie zabezpečuje `src/intruder_score.py`, ktorý počíta presnosť (*model precision*) a zhodu hodnotiteľov. Výsledky ľudského hodnotenia v tejto verzii ešte nie sú. Autori ich hodnotiť nemôžu, lebo popisy zhlukov poznajú. Pri príprave hárkov sme si všimli dve slabiny generovania vniknutých slov, ktoré treba pri interpretácii zohľadniť:
- Niektoré vniknuté slová sú všeobecné a vyskytujú sa vo viacerých zhlukoch (*človek*, *percent*, *prezident*), takže ich odhalenie je ťažšie, než by zodpovedalo kvalite zhluku.
- Do hárkov sa dostávajú aj chybné lemy (*etap*).

Lepší postup podľa Chang et al. (2009) je vyberať vniknuté slovo, ktoré má v danom zhluku nízku a v inom zhluku vysokú váhu c-TF-IDF.

#### Automatizovaný hodnotiteľ (LLM) ako dočasná náhrada

Kým nie sú odpovede ľudí, hárky vyplnil jazykový model (Claude Opus 5.5) v úlohe hodnotiteľa, podobne ako Stammbach et al. (2023), ktorí ukázali, že hodnotenia LLM v teste vniknutého slova dobre korelujú s ľudskými. Model videl len hárky `*_hodnotitel.csv`, kľúče `*_kluc.csv` až po vyplnení. Odpovede sú v `outputs/sme/intruder/answers_llm/claude-opus-5-5/`, vyhodnotenie (`uv run python -m src.intruder_score --dataset sme --answers answers_llm`) v `outputs/sme/intruder/scores_answers_llm.csv`.

| Metóda | TF-IDF | e5-sk-small | me5-large-instruct |
|---|---:|---:|---:|
| KMeans (k = 12, známe) | 11/12 (0,917) | 12/12 (1,000) | 12/12 (1,000) |
| KMeans (k podľa silhouette) | 25/30 (0,833) | 3/3 (1,000) | 1/2 (0,500)¹ |
| UMAP + HDBSCAN (eom) | – | 56/56 (1,000) | 108/109 (0,991) |
| UMAP + HDBSCAN (leaf) | – | 69/70 (0,986) | 118/118 (1,000) |

¹ Pri dvoch zhlukoch nesú obe sady všeobecné slová (*slovensko, vláda, človek, slovenský*), vniknuté slovo *slovenský* sa nedá odlíšiť.

- **Embeddingové zhluky majú takmer dokonalú presnosť (0,99–1,00), TF-IDF nižšiu (0,92 a 0,83).** Päť chýb pri TF-IDF (k = 30) a jedna pri k = 12 vznikli v zhlukoch s nesúrodými top slovami (napr. *obchod, varovať, podcast, nájsť, dieťa, malý*), kde žiadne slovo nevytŕča. To súhlasí s NPMI aj s kvalitatívnym rozborom.
- **Test nerozlišuje medzi embeddingovými metódami (strop).** Vniknuté slovo sa vyberá z top 3 slov iného zhluku, takže je to typicky silné slovo inej témy (*vojac* medzi slovami o lietadlách, *františek* medzi slovami o počasí). Pre jemnejšie porovnanie treba ťažšie vniknuté slová (pozri vyššie).
- **Obmedzenia:** LLM nie je ľudský hodnotiteľ, ide o jedného hodnotiteľa (bez zhody medzi hodnotiteľmi) a model pred testom pracoval s výstupmi projektu (tabuľky zhlukov), takže nie je úplne nezávislý. Výsledok preto chápeme ako horný odhad, ktorý ľudské hodnotenie nenahrádza.

#### Automatická koherencia popisov (NPMI)

Ako náhradu, kým nie je ľudské hodnotenie, uvádzame koherenciu NPMI top 10 c-TF-IDF slov (`outputs/sme/extra/ami_npmi.csv`, priemer cez zhluky; posledný riadok tabuľky v časti 4.1):
- **Embeddingy dávajú koherentnejšie popisy než TF-IDF.** TF-IDF + K-Means má zápornú priemernú NPMI (−0,078 pri k = 12, −0,070 pri k = 30). Jeho top slová sa v dokumentoch spolu vyskytujú menej často, než by zodpovedalo náhode, čo zodpovedá miešaným megazhlukom opísaným vyššie. `e5-sk-small + KMeans (k=12)` dosahuje najvyššiu priemernú NPMI (0,060), HDBSCAN (eom) má najvyšší medián (0,079).
- **Najlepšia zhoda s rubrikami nezaručuje najkoherentnejšie popisy.** `me5-large-instruct + KMeans (k=12)` má síce najvyššiu zhodu s rubrikami, ale NPMI len −0,002. Jeho zhluky sú tematicky široké (napr. zhluk 4 „Kultúra, spoločnosť a životný štýl“ s 21 % dominantnej rubriky), takže ich top slová spolu v jednotlivých krátkych dokumentoch zriedka koexistujú.
- **Varianty HDBSCAN pri me5-large majú zápornú NPMI.** Ide o viac než 100 malých zhlukov.
- **Obmedzenie:** NPMI počítame na tom istom korpuse s veľmi krátkymi dokumentmi (medián 19 slov). Veľa dvojíc slov sa spolu nevyskytne ani raz a dostane hodnotu −1, preto sú absolútne hodnoty nízke a zmysluplné je len poradie metód.

**Odpoveď na VO3 (čiastočná):** Kvalitatívne poskytuje c-TF-IDF spolu s reprezentatívnymi titulkami pre embeddingové zhluky dobre pomenovateľné témy (tabuľka vyššie), kým popisy zhlukov TF-IDF sú nesúrodé. NPMI tento rozdiel potvrdzuje aj kvantitatívne a automatizovaný test vniknutého slova tiež (presnosť 0,99–1,00 pre embeddingy, 0,83–0,92 pre TF-IDF). Ľudské overenie zostáva otvorené.

### 4.5 Kontrolný experiment na 20 Newsgroups

Na overenie korektnosti pipeline na inom jazyku a v podmienkach dlhších textov s vyváženejšími triedami bol spustený kontrolný experiment na korpuse **20 Newsgroups** (po odstránení hlavičiek, piat a citácií a po vyradení 515 prázdnych, 91 príliš krátkych a 66 duplicitných príspevkov zostalo **18 174 dokumentov** v **20 kategóriách** s priemernou dĺžkou **187,6 slov** a mediánom **86 slov**).

| Metrika | TF-IDF KMeans (k=20) | TF-IDF KMeans (k=28, sil.) | e5-sk-small KMeans (k=20) | e5-sk-small KMeans (k=2, sil.) | e5-sk-small HDBSCAN (eom) | e5-sk-small HDBSCAN (leaf) |
|---|---:|---:|---:|---:|---:|---:|
| **Počet zhlukov** | 20 | 28 | 20 | 2 | 91 | 148 |
| **Podiel šumu** | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 36,3 % | 63,5 % |
| **V-measure** | 0,410 | 0,411 | **0,533** | 0,224 | 0,504 | 0,331 |
| **V-measure (bez šumu)** | — | — | — | — | 0,675 | 0,624 |
| **Homogeneity** | 0,399 | 0,423 | **0,531** | 0,138 | 0,494 | 0,297 |
| **Completeness** | 0,422 | 0,400 | 0,535 | 0,598¹ | 0,515 | 0,373 |
| **AMI** | 0,408 | 0,408 | **0,531** | 0,224 | 0,495 | 0,308 |
| **AMI (bez šumu)** | — | — | — | — | 0,666 | 0,599 |
| **ARI** | 0,209 | 0,210 | **0,385** | 0,065 | 0,154 | 0,006 |
| **ARI (bez šumu)** | — | — | — | — | 0,553 | 0,243 |
| **Silhouette (vlastný priestor)** | 0,095 | 0,108 | 0,042 | 0,084 | 0,018 | 0,067 |
| **Davies-Bouldin (vlastný priestor)** | 3,699 | 3,390 | 5,015 | 4,632 | 3,596 | 3,489 |
| **Stabilita (párové ARI, 10 seedov)** | 0,581 | 0,557 | **0,770** | 0,999¹ | 0,611 | 0,576 |
| **Holdout: podiel priradených** | 100,0 % | 100,0 % | 100,0 % | 100,0 % | 61,9 % | 28,4 % |
| **Holdout: ARI** | 0,225 | 0,213 | **0,382** | 0,065 | 0,145 | 0,003 |
| **Koherencia NPMI top slov (priemer)** | 0,340 | **0,356** | 0,239 | 0,024 | 0,327 | 0,328 |

*¹ Degenerované riešenie s 2 zhlukmi, preto sa nevyznačuje. AMI a NPMI pochádzajú z `outputs/20ng/extra/ami_npmi.csv`.*

![2D UMAP mapa pre kontrolný dataset 20 Newsgroups (e5-sk-small + KMeans, k=20)](outputs/20ng/figures/mapa_e5-sk-small_kmeans_k20.png)

![Kontingenčná heatmapa pre 20 Newsgroups (e5-sk-small + KMeans, k=20)](outputs/20ng/figures/heatmapa_e5-sk-small_kmeans_k20.png)

**Porovnanie so SMESum a čo kontrolný beh overuje:** Kontrolný beh ukazuje, že pipeline funguje aj na inom jazyku a type textov a dáva rozumné výsledky. Kým lexikálny `tfidf + KMeans (k=20)` na 4,5-násobne dlhších anglických príspevkoch dosiahol podstatne lepšie výsledky než na SMESum (`V-measure = 0,410`, `ARI = 0,209`), neurónový model `e5-sk-small` ho stále výrazne prekonal (`V-measure = 0,533`, `ARI = 0,385`, `holdout ARI = 0,382`). Kontingenčná heatmapa navyše ukazuje logické zlučovanie príbuzných skupín (napr. `rec.autos` a `rec.motorcycles` v zhluku 6, resp. náboženských skupín `soc.religion.christian`, `alt.atheism` a `talk.religion.misc` v zhluku 11), pričom športové skupiny (`rec.sport.hockey`, `rec.sport.baseball`) sa na 2D UMAP mape opäť oddeľujú ako samostatný ostrov podobne ako v korpuse SMESum. Rozdiel v ARI medzi `20 Newsgroups` (`0,385`) a `SMESum` (`0,200` pre rovnaký model) je v súlade s hypotézou, že dlhšie dokumenty a vyváženejšie triedy zhlukovanie uľahčujú. **Nedokazuje ju však**, lebo medzi datasetmi sa mení naraz jazyk, doména, počet tried aj predspracovanie TF-IDF vetvy (20NG bez lematizácie). Navyše na anglických textoch používame slovenský model `e5-sk-small`, ktorý na to nie je určený, a viacjazyčný `me5-large-instruct` sme na 20NG nespúšťali.

Na 20NG je opačné aj poradie koherencie popisov: TF-IDF + K-Means má vyššiu NPMI (0,340–0,356) než `e5-sk-small + KMeans` (0,239). Na dlhších dokumentoch zhlukovanie TF-IDF priamo optimalizuje spoluvýskyt slov, a teda aj to, čo NPMI meria. NPMI tak systematicky zvýhodňuje lexikálne metódy, preto je výsledok na SMESum, kde embeddingy aj napriek tomu vyhrávajú, o to presvedčivejší. Zároveň to znamená, že NPMI nemôže nahradiť ľudské hodnotenie.

Dôležitý rozdiel oproti SMESum ukazuje analýza citlivosti (`outputs/20ng/sensitivity.csv`): na 20NG sa HDBSCAN (`eom`) **nezrúti na 2 zhluky ani pri jednej z 9 kombinácií** (13–155 zhlukov, pri `min_cluster_size = 40` napr. 32 zhlukov s `V-measure = 0,541` a len 29 % šumu). Stabilný je `eom` na 20NG aj naprieč seedmi: 82–97 zhlukov a ani jeden kolaps v 11 behoch (`outputs/20ng/extra/hdbscan_seeds.csv`). Kolaps `eom` na SMESum je teda vlastnosťou dát, nie chybou implementácie. Šport je v SMESum taký oddelený od zvyšku spravodajstva, že EOM uprednostní rozdelenie „šport vs. zvyšok“ pred jemnejšími témami.

### 4.6 Kritická diskusia obmedzení a návrhy na vylepšenie

1. **Krátkosť textov (`title + introduction`, medián 19 slov):** Kratučké perexy obsahujú obmedzený kontext, čo zhoršuje najmä lexikálny TF-IDF+LSA prístup a vnáša šum do c-TF-IDF (napr. redakčné štítky článkov ako *minúta, podcast, stĺpček, onlin* v názvoch alebo upútavkách v `SMESum`). **Vylepšenie:** zapojenie plného tela článkov (alebo vážený priemer embeddingu titulku a prvých odsekov) a odfiltrovanie redakčných boilerplate fráz (*Online prenos, Fotogaléria, Video, Stĺpček*).
2. **Rozdiel medzi redakčnou rubrikou a sémantickou témou:** Externé metriky (ARI, V-measure) merajú zhodu s 12 redakčnými rubrikami SME, ktoré nie sú čistými témami. Napríklad článok o clách na autá patrí sémanticky k *automobilizmu* aj *ekonomike*, pričom redakcia ho zaradila len do jednej rubriky. Navyše silná nevyváženosť (*svet* = 37,9 % vs. *cestovanie* = 0,4 %) spôsobuje, že malé rubriky sa v globálnom $k=12$ K-Means strácajú.
3. **Chybovosť a šum pri HDBSCAN:** HDBSCAN v 5D UMAP priestore produkuje na krátkych správach buď 2 megazhluky (`eom` pri `min_cluster_size >= 40`), alebo veľmi vysoký podiel šumu (`27 % – 54 %`), pričom v *holdout* režime pri `leaf` nezaradil takmer 70 % nových dokumentov. **Vylepšenie:** testovanie mäkkého priradenia cez pravdepodobnosti HDBSCAN (`all_points_membership_vectors`) alebo hybridný krok, ktorý body zo šumu dodatočne priradí k najbližšiemu centroidu existujúcich zhlukov pri prekročení prahu kosínusovej podobnosti.
4. **Lematizačné artefakty a zvyškový slovník v c-TF-IDF:** Hoci pridanie zoznamu všeobecných slovies a prídavných mien (`_DESC_STOPWORDS`) výrazne zlepšilo čitateľnosť popisov, pri zriedkavých alebo prebraných slovách produkuje Stanza občasné chyby základného tvaru (napr. *etap, góla, zatkel, stipček, lietaľlo*). **Vylepšenie:** doplnenie slovenskej lemmatizácie o normalizáciu redakčných značiek a využitie automatického zhrnutia kľúčových slov a reprezentatívnych titulkov pomocou LLM (`describe.llm_name`).
5. **Neporovnateľnosť Silhouette naprieč rôznymi priestormi:** Hodnoty Silhouette skóre (napr. `0,092` pre 100D TF-IDF+LSA vs. `0,046` pre 384D `e5-sk-small` vs. `0,137` pre 1024D `me5-large-instruct`) nemožno brať ako priame porovnanie kvality medzi rôznymi reprezentáciami, pretože distribúcia kosínusových vzdialeností závisí od dimenzionality a koncentrácie vektorov na hyperguli (*anisotropy*).
6. **Chýbajúce ľudské hodnotenie a jeden holdout split:** VO3 je zatiaľ zodpovedaná len kvalitatívne, automatickou metrikou NPMI, ktorá na krátkych textoch dáva nízke absolútne hodnoty, a testom vniknutého slova s jedným automatizovaným hodnotiteľom (LLM), ktorý pri embeddingoch naráža na strop. Holdout používa jedno stratifikované rozdelenie 80/20 so seedom 42, takže nevieme odhadnúť rozptyl výsledkov na nových dokumentoch. **Vylepšenie:** zber odpovedí aspoň od troch nezávislých hodnotiteľov (`src/intruder_score.py`) a opakovaný holdout cez viac rozdelení.
7. **Výsledky HDBSCAN závisia od jedného behu:** Hlavné výsledky HDBSCAN pochádzajú z jedného behu UMAP (seed 42). Pri `e5-sk-small (eom)` sa tento beh ukázal ako výnimka (časť 4.2). **Vylepšenie:** pri hustotných metódach vždy uvádzať rozdelenie počtu zhlukov naprieč seedmi a hyperparametre voliť podľa stability, nie podľa jedného behu.

---

## 5. Záver

Porovnali sme lexikálnu reprezentáciu TF-IDF + LSA s dvoma transformátorovými embeddingami a dva typy zhlukovania (K-Means, UMAP + HDBSCAN) na 7 233 krátkych slovenských správach zo SMESum. Kontrolný experiment sme spustili na 20 Newsgroups.

- **VO1 (reprezentácia):** Embeddingy jasne prekonávajú TF-IDF + LSA. Pri $k = 12$ stúpne AMI z 0,153 (TF-IDF) na 0,347 (`e5-sk-small`) a 0,423 (`me5-large-instruct`) a ARI z 0,100 na 0,200 a 0,261. Popisy zhlukov sú na SMESum koherentnejšie: priemerná NPMI je pri TF-IDF záporná (−0,078), pri `e5-sk-small` kladná (0,060) a pri `me5-large-instruct` približne nulová (−0,002). Na 20NG je poradie NPMI opačné (časť 4.5). Výhoda pretrváva na nových dokumentoch (holdout ARI 0,067 vs. 0,253) aj na dlhších anglických textoch 20NG. Väčší viacjazyčný inštrukčný model je najpresnejší, no reprezentáciu počíta asi 30× dlhšie než malý slovenský model (323 s vs. 11 s). Poradie modelov zodpovedá benchmarku SkMTEB.
- **VO2 (algoritmus):** Pre úlohu zhody s rubrikami a priebežné zaraďovanie nových dokumentov je najlepšou voľbou **K-Means so známym $k$ nad embeddingami**: najvyššie AMI aj ARI, 100 % priradených nových dokumentov a stabilita párového ARI okolo 0,70. UMAP + HDBSCAN po odfiltrovaní šumu vytvára veľmi čisté mikrotémy, no pri rovnakom počte zhlukov a na rovnakých dokumentoch je jeho náskok pred K-Means malý (`e5-sk-small`) alebo žiadny (`me5-large-instruct`). Platí zaň 27–54 % nezaradených dokumentov a nižšou úspešnosťou priradenia nových dokumentov (30–68 %). Varianta `eom` je na SMESum nestabilná: pri 10 z 11 seedov a v 7 z 9 kombinácií hyperparametrov sa zrúti na 2 zhluky. Na 20NG sa to nedeje, ide teda o vlastnosť dát. Automatická voľba $k$ cez Silhouette na týchto dátach zlyháva pri všetkých reprezentáciách.
- **VO3 (interpretovateľnosť):** c-TF-IDF spolu s reprezentatívnymi titulkami dáva pri embeddingových zhlukoch ľahko pomenovateľné témy (12 tém v časti 4.4), pri TF-IDF nesúrodé megazhluky. Na SMESum to potvrdzuje aj NPMI, no táto metrika lexikálne metódy systematicky zvýhodňuje (na 20NG vychádza lepšie TF-IDF). Test vniknutého slova s automatizovaným hodnotiteľom (LLM) dáva embeddingovým zhlukom presnosť 0,99–1,00 a TF-IDF 0,83–0,92. Ľudský test je pripravený, no zatiaľ nebol vyhodnotený, preto VO3 považujeme za zodpovedanú len čiastočne.

**Odporúčanie pre manažment znalostí:** Na tematické štruktúrovanie a zaraďovanie nových dokumentov v slovenskom spravodajskom archíve odporúčame `me5-large-instruct` (prípadne `e5-sk-small`, ak záleží na výpočtovom čase) + K-Means s počtom tém určeným doménovo, nie cez Silhouette, a popis zhlukov c-TF-IDF s reprezentatívnymi titulkami. UMAP + HDBSCAN (`leaf`) má zmysel ako doplnkový nástroj na objavovanie úzkych mikrotém a odľahlých dokumentov. Jeho výsledky treba overiť na viacerých seedoch.

---

## Použitá literatúra

1. Angelov, D. (2020). *Top2Vec: Distributed Representations of Topics*. arXiv preprint arXiv:2008.09470.
2. Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The Advantages of Careful Seeding*. Proceedings of SODA 2007, 1027–1035.
3. Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). *Latent Dirichlet Allocation*. Journal of Machine Learning Research, 3, 993–1022.
4. Bouma, G. (2009). *Normalized (Pointwise) Mutual Information in Collocation Extraction*. Proceedings of GSCL 2009, 31–40.
5. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates*. PAKDD 2013, LNCS 7819, 160–172.
6. Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C., & Blei, D. M. (2009). *Reading Tea Leaves: How Humans Interpret Topic Models*. NeurIPS 2009.
7. Davies, D. L., & Bouldin, D. W. (1979). *A Cluster Separation Measure*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1(2), 224–227.
8. Dhillon, I. S., & Modha, D. S. (2001). *Concept Decompositions for Large Sparse Text Data Using Clustering*. Machine Learning, 42(1–2), 143–175.
9. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise*. KDD 1996, 226–231.
10. Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*. arXiv preprint arXiv:2203.05794.
11. Hubert, L., & Arabie, P. (1985). *Comparing partitions*. Journal of Classification, 2(1), 193–218.
12. McInnes, L., Healy, J., & Astels, S. (2017). *hdbscan: Hierarchical density based clustering*. Journal of Open Source Software, 2(11), 205.
13. McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*. arXiv preprint arXiv:1802.03426.
14. Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2023). *MTEB: Massive Text Embedding Benchmark*. Proceedings of EACL 2023, 2014–2037.
15. Qi, P., Zhang, Y., Zhang, Y., Bolton, J., & Manning, C. D. (2020). *Stanza: A Python Natural Language Processing Toolkit for Many Human Languages*. ACL 2020: System Demonstrations.
16. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP-IJCNLP 2019.
17. Röder, M., Both, A., & Hinneburg, A. (2015). *Exploring the Space of Topic Coherence Measures*. Proceedings of WSDM 2015, 399–408.
18. Rosenberg, A., & Hirschberg, J. (2007). *V-Measure: A Conditional Entropy-Based External Cluster Evaluation Measure*. EMNLP-CoNLL 2007.
19. Rousseeuw, P. J. (1987). *Silhouettes: A graphical aid to the interpretation and validation of cluster analysis*. Journal of Computational and Applied Mathematics, 20, 53–65.
20. Stammbach, D., Zouhar, V., Hoyle, A., Sachan, M., & Ash, E. (2023). *Revisiting Automated Topic Model Evaluation with Large Language Models*. Proceedings of EMNLP 2023.
21. Šuppa, M., Ridzik, A., Hládek, D., Kňažeková, N., & Ondrejová, V. (2026). *SkMTEB: Slovak Massive Text Embedding Benchmark and Model Adaptation*. Proceedings of ACL 2026 (Long Papers). arXiv:2606.13647.
22. Vinh, N. X., Epps, J., & Bailey, J. (2010). *Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance*. Journal of Machine Learning Research, 11, 2837–2854.
23. Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv preprint arXiv:2402.05672.

**Dáta a modely:** `NaiveNeuron/SMESum` (HuggingFace Hub, revízia `c5a6521a4ddce3450fb04ba218623681a9189c6d`); `slovak-nlp/e5-sk-small` (revízia `46b768ac`); `intfloat/multilingual-e5-large-instruct` (revízia `274baa43`); 20 Newsgroups (`sklearn.datasets.fetch_20newsgroups`).
