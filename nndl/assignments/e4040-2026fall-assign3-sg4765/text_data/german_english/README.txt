Multi30k classroom data: German to English

Derived from Multi30k Task 1, commit a3d2e0d26b56f3846f66a952536ffed4e401d05a.
Desmond Elliott, Stella Frank, Khalil Sima'an, and Lucia Specia (2016).
Multi30K: Multilingual English-German Image Descriptions, pp. 70-74.
Paper: https://aclanthology.org/W16-3210/
Source: https://github.com/multi30k/dataset

License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International.
The official WMT16 task page states this data license:
https://www.statmt.org/wmt16/multimodal-task.html (License section).
License terms: https://creativecommons.org/licenses/by-nc-sa/4.0/
No images are included. This classroom derivative remains under the same license.

Changes: selected a fixed 10,000-pair subset of the official training split
using seed 4040 after excluding training pairs over 25 word/punctuation tokens
in either language. The official validation and 2016 Flickr test splits remain
complete and unchanged. TSV columns retain the original text and case.
The loader applies SacreBLEU 2.5.1 tokenizer 13a, preserving case.
Vocabularies use only the selected training pairs, frequency >=2, at most
4,000 entries per language including PAD/SOS/EOS/UNK. Inputs and targets are
padded to 40 slots; no included sentence is truncated.
Use development for comparisons. Test sources and references are instructor-only.
