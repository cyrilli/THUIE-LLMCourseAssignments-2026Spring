# Assignment 1: Implement a BPE Tokenizer

In this assignment, you will implement the core algorithm of a Byte Pair Encoding tokenizer and connect it to the Hugging Face `transformers` API.

Before running tests or training the tokenizer, make sure you have installed the full course environment, including the dependency group that contains `transformers`:

```bash
uv sync --dev --python 3.11
uv sync --group bonus
```

You only need to write code in `bpe.py`.

The other files are provided for you:
- `tokenizer.py` wraps your code in a `PreTrainedTokenizer`.
- `test_tokenizer.py` checks your implementation.
- `train_bpe.py` trains your tokenizer and saves `vocab.json` and `merges.txt`.

## What you are building
By the end of the assignment, your tokenizer should be able to:

1. learn BPE merge rules from a training corpus,
2. encode text into token ids,
3. decode token ids back into text,
4. save and reload itself in a Hugging Face compatible format,
5. produce model-ready inputs through `tokenizer(text)`.

We will reuse this tokenizer in later assignments for language-model training, so correctness here matters.

## Files you should look at first
1. `bpe.py`
2. `test_tokenizer.py`
3. `tokenizer.py`

The lecture slides in this folder can also help if you want a conceptual refresher.

## What you need to implement
Open `bpe.py`. There are eight functions with TODOs.

Implement them in this order:

1. `pre_tokenize`
   Turn raw text into a list of words.
2. `_word_to_symbols`
   Turn one word into character symbols plus `END_OF_WORD`.
3. `_get_pair_counts`
   Count adjacent symbol pairs, weighted by word frequency.
4. `_merge_pair`
   Replace a chosen pair with its merged symbol.
5. `learn_bpe`
   Implement the full training loop.
6. `apply_bpe`
   Apply learned merges to one word.
7. `encode_text`
   Convert text into token ids.
8. `decode_ids`
   Convert token ids back into text.

## How the whole pipeline works
The files connect like this:

1. `train_bpe.py` reads a corpus line by line.
2. `BPETokenizer.train_from_iterator(...)` in `tokenizer.py` calls your `learn_bpe(...)` function.
3. Your `learn_bpe(...)` function returns:
   - a vocabulary dictionary `token -> id`
   - an ordered list of merge rules
4. When text is encoded, `tokenizer.py` calls your `encode_text(...)` function.
5. `encode_text(...)` calls your `apply_bpe(...)` function on each word.
6. When ids are decoded, `tokenizer.py` calls your `decode_ids(...)` function.

If you understand this flow, the assignment becomes much easier.

## Important conventions
- Use `END_OF_WORD = "</w>"` exactly as provided.
- Do not add special tokens such as `<unk>` or `<pad>` inside `learn_bpe`.
- `vocab_size` refers only to the BPE vocabulary learned in `bpe.py`.
- The wrapper in `tokenizer.py` will add special tokens after training.
- To keep the assignment focused, pre-tokenization is whitespace-based.
- If multiple symbol pairs have the same count during training, break ties lexicographically so your result is deterministic.
- Training and inference use different selection rules:
   - during training, pick the pair with the highest count, then break ties lexicographically;
   - during inference in `apply_bpe`, pick the currently available pair with the smallest learned merge rank.

## Step-by-step workflow
1. Read the docstring of `pre_tokenize` and implement it.
2. Run the tests.
3. Read the docstring of `_word_to_symbols` and implement it.
4. Run the tests again.
5. Continue in the recommended order until all helper-function tests pass.
6. Implement `learn_bpe`.
7. Implement `apply_bpe`, `encode_text`, and `decode_ids`.
8. Run the full test suite until all tests pass.
9. Train tokenizer artifacts on the provided corpus.
10. Reload the saved tokenizer and do a small sanity check.

## Run the tests
From the repository root:

Make sure you installed the dependencies first:

```bash
uv sync --dev --python 3.11
uv sync --group bonus
```

Then run:

```bash
uv run python -m pytest assignment_01_bpe_tokenizer/test_tokenizer.py
```

These tests import `tokenizer.py` for the end-to-end checks. If `transformers` is not installed, pytest may fail before your `bpe.py` implementation is even checked. If that happens, install the environment with:

```bash
uv sync --dev --python 3.11
uv sync --group bonus
```

In particular, tests `09` to `12` depend on the Transformers wrapper and will fail if that dependency is missing, even if your core BPE helper functions are correct.

If a test says a function is not implemented, go back to that function in `bpe.py` and follow its docstring carefully.

## Train the tokenizer on Wikitext-2
After your tests pass, train a tokenizer on the Wikitext-2 dataset under `dataset` folder:

Important note:
- The Wikitext-2 corpus in this repository contains more than 1000 distinct characters after pre-tokenization.
- If you choose a `vocab_size` smaller than or equal to the initial symbol inventory, your tokenizer will learn zero BPE merges and remain effectively character-level.
- In that case, `learn_bpe(...)` should return the full initial symbol vocabulary even if it is already larger than the requested `vocab_size`; do not trim it.
- For this dataset, use a larger vocabulary size such as `4000` so that BPE merges are actually learned.

```bash
uv run python assignment_01_bpe_tokenizer/train_bpe.py \
   --corpus dataset/wikitext2_raw_txt/train.txt \
   --vocab-size 4000 \
   --output assignment_01_bpe_tokenizer/artifacts
```

## Sanity-check the saved tokenizer
```python
from assignment_01_bpe_tokenizer.tokenizer import BPETokenizer

tokenizer = BPETokenizer.from_pretrained("assignment_01_bpe_tokenizer/artifacts")

raw_ids = tokenizer.encode("hello world", add_special_tokens=False)
print(raw_ids)
print(tokenizer.decode(raw_ids))

model_inputs = tokenizer("hello world")
print(model_inputs)
```

## How the tests are graded conceptually
The tests are split into two parts:

1. helper-function tests,
2. end-to-end tokenizer tests.

If all tests pass, your implementation should satisfy the required contract for this assignment.

## Grading breakdown
The full score for this assignment is 100%.

Your grade will be determined as follows:

1. Core helper functions: 35%
   This part is assessed by the following tests in `test_tokenizer.py`:
   - `test_01_pre_tokenize`: 5%
   - `test_02_word_to_symbols`: 5%
   - `test_03_get_pair_counts`: 10%
   - `test_04_merge_pair`: 15%
2. BPE training loop: 25%
   This part is assessed by:
   - `test_05_learn_bpe`: 25%
3. Encoding and decoding: 20%
   This part is assessed by:
   - `test_06_apply_bpe`: 8%
   - `test_07_encode_text`: 6%
   - `test_08_decode_ids`: 6%
4. Transformers integration and artifact behavior: 15%
   This part is assessed by:
   - `test_09_tokenizer_round_trip`: 4%
   - `test_10_tokenizer_model_inputs`: 4%
   - `test_11_batch_padding`: 3%
   - `test_12_save_and_load_round_trip`: 4%
5. Code quality and assignment compliance: 5%
   This part is not determined directly by the test script. It depends on whether you follow the assignment rules, keep your changes inside `bpe.py`, preserve the required API, and submit clean readable code, as well as AI usage report (if you used AI coding tools).

## Common mistakes
- forgetting to append `END_OF_WORD`,
- counting pairs without multiplying by word frequency,
- merging only once instead of repeatedly,
- adding special tokens inside `learn_bpe`,
- decoding without removing `END_OF_WORD`,
- ignoring the `<unk>` fallback in `encode_text`,
- using a non-deterministic tie-break rule in `learn_bpe`.

## Debugging tips
If a specific test fails, the following hints may help:

- `test_01_pre_tokenize`
   Your whitespace splitting is likely incorrect.
- `test_02_word_to_symbols`
   You probably forgot to append `END_OF_WORD` or return a tuple.
- `test_03_get_pair_counts`
   You may be counting adjacent pairs correctly but forgetting to multiply by the word frequency.
- `test_04_merge_pair`
   Check your left-to-right merge logic carefully. A common mistake is to merge one pair and then advance by only one position instead of two.
- `test_05_learn_bpe`
   Check the overall loop logic: pair counting, best-pair selection, deterministic tie-breaking, stop conditions, and whether you accidentally added special tokens inside `learn_bpe`.
- `test_06_apply_bpe`
   Make sure you repeatedly apply merges until no ranked pair remains, and always choose the available pair with the smallest merge rank.
   Do not reuse the training rule here: inference is based on merge rank, not pair frequency.
- `test_07_encode_text`
   Check that you call `apply_bpe` on each word and use the `<unk>` id for missing pieces.
- `test_08_decode_ids`
   Check your id-to-token mapping, `END_OF_WORD` replacement, and unknown-id fallback behavior.
- `test_09` to `test_12`
   These failures usually mean one of the core functions in `bpe.py` is still incorrect, even if the earlier helper tests already pass.

## Submission checklist
Before submitting, make sure all of the following are true:

- You only modified `bpe.py`.
- `uv run python -m pytest assignment_01_bpe_tokenizer/test_tokenizer.py` passes.
- You trained and saved artifacts under `assignment_01_bpe_tokenizer/artifacts`.
- You can reload the saved tokenizer with `BPETokenizer.from_pretrained(...)`.
- You submit a single zip file containing the entire `assignment_01_bpe_tokenizer` folder.
- Your zip file includes both your code and the trained artifacts in `assignment_01_bpe_tokenizer/artifacts`.

If you used any AI coding tool for this assignment:

- AI coding tools are allowed, but not recommended.
- You must make sure the tool did not modify anything other than `bpe.py`.
- You must include a separate report documenting:
   - which AI tool or tools you used,
   - how you used them,
   - the prompts you gave,
   - the full conversation or interaction history.

If you did not use any AI coding tool, no AI usage report is needed.