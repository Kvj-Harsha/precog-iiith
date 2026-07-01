# Final Dataset Card

Total paragraphs: **3259**

## Class distribution

| class_label   |   count |
|:--------------|--------:|
| C1_doyle      |     679 |
| C1_strang     |     580 |
| C2_doyle      |     500 |
| C2_strang     |     500 |
| C3s_doyle     |     250 |
| C3w_doyle     |     250 |
| C3s_strang    |     250 |
| C3w_strang    |     250 |

## Split distribution

| split   |   label3 |   n |
|:--------|---------:|----:|
| test    |        0 | 189 |
| test    |        1 | 150 |
| test    |        2 | 150 |
| train   |        0 | 881 |
| train   |        1 | 700 |
| train   |        2 | 700 |
| val     |        0 | 189 |
| val     |        1 | 150 |
| val     |        2 | 150 |

## Column descriptions

| Column | Description |
|---|---|
| `id` | Sequential row index |
| `text` | Raw paragraph text |
| `text_masked` | NER-masked text (HUMAN only; None for AI) |
| `author` | Author name |
| `label_class` | HUMAN / class2 / class3_weak / class3_strong |
| `class_label` | Compact label: C1_doyle, C2_strang, etc. |
| `label3` | 3-class target (0=human, 1=generic AI, 2=imitated AI) |
| `label4` | 4-class ablation target (splits C3 weak vs strong) |
| `source_title` | Book title (HUMAN only) |
| `word_count` | Word count of paragraph |
| `dialogue_ratio` | Fraction of words inside quotes (HUMAN only) |
| `topic_id` | BERTopic cluster id (AI only) |
| `topic_label` | Human-readable topic label (AI only) |
| `model` | Generation model id (AI only) |
| `generation_backend` | local_ollama / gemini_api (AI only) |
| `temperature` | Sampling temperature used (AI only) |
| `split` | train / val / test (stratified on label3) |
