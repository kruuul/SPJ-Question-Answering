# SPJ – Slovak Extractive Question Answering

## Obsah riešenia
- Dataset: `slovak-nlp/sklep` / `question-answering`
- Základný model: `deepset/xlm-roberta-base-squad2`
- Fine-tuning: 1500 tréningových príkladov, 1 epoch
- DEV: 1000 príkladov
- HOLDOUT: 8583 príkladov
- Oficiálny TEST použitý: False

## Metóda
1. Pôvodný XLM-R baseline.
2. Full Fine-Tuning XLM-R na slovenskom extractive QA; všetky parametre modelu sú trénovateľné.
3. Pamäťová optimalizácia tréningu: bitsandbytes AdamW8bit, FP16 autocast, gradient checkpointing, micro-batch 1 a gradient accumulation 4 (efektívny batch size 4).
4. Výber no-answer threshold výhradne na DEV.
5. Porovnanie na oddelenom validation HOLDOUT.
6. Verifier a margin-only verifier ako doplnkové ablačné experimenty.

Pamäťové optimalizácie nemenia dataset ani split. FP16 môže spôsobiť malé numerické rozdiely oproti čisto FP32 tréningu; táto konfigurácia musí byť uvedená v metodike.

## Spustenie
1. Otvorte `SPJ_QA_full_finetune_8bit.ipynb` v Jupyter/Colab Local Runtime.
2. Použite lokálny CUDA runtime. Notebook nainštaluje `bitsandbytes`, `sentencepiece==0.2.3` a `protobuf>=7.36.1,<8`; PyTorch sa inštaluje samostatne podľa CUDA a notebook ho neprepisuje.
3. Najprv spustite GPU preflight cell. Pokračujte iba vtedy, ak vypíše `Full Fine-Tuning preflight: PASSED`.
4. Potom spustite notebook zhora nadol až po vyhodnotenie HOLDOUT.
5. `RUN_OFFICIAL_TEST` je predvolene `False`. Zapnite ho až po kontrole HOLDOUT a zmrazení metodiky; oficiálny TEST sa má spustiť iba raz.
6. Notebook načíta dataset a základný model z Hugging Face.
7. Na konci vytvorí `SPJ_submission.zip`.

Google Drive sa nepoužíva. Počas behu je potrebné internetové pripojenie.
Do experimentu sa najskôr vrátia TRAIN a VALIDATION. Dataset builder môže pri príprave lokálnej cache technicky vygenerovať aj cache súbory ďalších splitov (vrátane TEST); tieto príklady sa však v tejto fáze neposielajú do modelu, nepoužívajú sa na tréning ani ladenie prahov. Oficiálny TEST sa do inference/evaluácie zapojí až po výslovnom zapnutí `RUN_OFFICIAL_TEST=True` a zmrazení metodiky.
Ak `official_test_used` je `false`, výsledky sa týkajú validation HOLDOUT, nie oficiálneho TEST splitu.

## Hlavné súbory
- `fine_tuned_model/` – váhy a tokenizer dotrénovaného modelu
- `holdout_comparison.csv` – porovnanie metód na HOLDOUT
- `holdout_predictions_and_errors.csv` – predikcie a kontexty
- `error_category_summary.csv` – automatická kategorizácia chýb
- `holdout_metrics.png` – graf EM/F1
- `metadata.json` – konfigurácia a revízie zdrojov
- `split_ids.json` – ID použitých podmnožín
- `environment.json` – verzie knižníc
- `official_test_protocol.json` – zmrazená metodika pred načítaním TEST (ak bol TEST spustený)

## Obmedzenia
- Fine-tuning používa prvú referenčnú odpoveď pri tvorbe tréningových labelov.
- Automatické kategórie chýb sú založené na textovom prekryve; nenahrádzajú sémantickú ľudskú kontrolu.
- Bootstrap po otázkach nezohľadňuje zhlukovanie otázok podľa kontextu.
- Úplná deterministickosť GPU nie je zaručená.

## Doplnkové metriky
- ROUGE-2 F1: prekryv slovných bigramov (dvojíc po sebe idúcich slov).
- ROUGE-L F1: F1 založené na najdlhšej spoločnej podsekvencii slov.
- HasAns ROUGE metriky sa uvádzajú samostatne; pri dvoch prázdnych odpovediach je skóre 1.0.
- Threshold sa naďalej vyberá výhradne podľa token F1 na DEV.
