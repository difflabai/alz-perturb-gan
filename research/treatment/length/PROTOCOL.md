# Does truncation drive the drug scores?

**12 December 2026.** This sensitivity analysis follows the original drug ranking and a one-batch pilot. It does not provide new biological validation. Use the same profile, prompts, order, model revision, tokenizer, sampling parameters and seeds. Increase the cap from 320 to 8,192 generated tokens following [the model card](https://huggingface.co/google/cellgemma-e4b). Record which texts preserve the entire original prefix. Do not call capped outputs complete responses.

Repeat all six microglia batches. The first AD_a, seed 61 batch stopped naturally even with a longer allowance. Verify whether all the short outputs are exactly reproduced. A brief response that terminates on its own supplies little information even when a larger output budget is available.

Apply the same decoder, references, two-blank subtraction and identity check. Record the fraction of signed genes in each direction, actual distinct genes, preserved signs and rank association within each matched batch. The six or nine batches contain repeated prompts, not additional donors. Do not choose a cap to optimize agreement with the desired drug ordering.
