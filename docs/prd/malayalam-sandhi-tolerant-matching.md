# Malayalam Sandhi in speech alignment and the dictionary

## Live reading

FastAPI relays 100 ms chunks of mono 16 kHz WAV to [Saaras v3 streaming](https://docs.sarvam.ai/api-reference/legacy/speech-to-text/transcribe/ws) in Malayalam transcription mode. Akshara supplies no passage or vocabulary hints. Six consecutive silent frames take about 192 ms at this rate. The previous two-frame setting sometimes ended an utterance inside a word. See [Sarvam's VAD parameters](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/streaming-api).

The legacy socket normally returns one final per utterance. If a client receives explicit interim results, they can preview a continuation or correction. They cannot move the confirmed pointer, mark a word red or change the report. Segment IDs and speech timestamps identify corrections. The browser orders timestamped finals, ignores duplicates and stale revisions, and rebuilds the alignment when the confirmed token prefix changes. An interim update uses a separate path. Silence cannot mark an omission.

### Shared scoring rules

The [browser](../../static/reading-evaluation.js) scores locally. [Python alignment](../../backend/malayalam_sandhi.py) and [comparison rules](../../backend/reading_match.py) implement the same specification for `POST /api/compare_reading`. The API accepts `expected`, `spoken` and an optional `similarity_threshold` in (0, 1]. Both passages are limited to 600 tokens and 16,000 characters each.

1. Convert legacy chillus, normalize to NFC and tokenize letters, combining marks and numbers. Keep the original display and dictionary tokens. Only comparison keys use the [Malayalam spelling conventions in Unicode §12.9](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-12/), including traditional AU, dot reph, stacked `ന്റ` / `ൻ്റ` and final half-u. Preserve the ambiguous side-by-side `ൻറ` and distinguish `അവൻ` from `അവന്`.
2. Accept exact keys, including the restricted [spelling variants](https://thottingal.in/blog/2018/09/08/malayalam-spellchecker-a-morphology-analyser-based-approach/) `ർത്ഥ` / `ർഥ` and initial `അദ്ധ്യാപ` / `അധ്യാപ`. The [പോവുക verb variant](https://en.wiktionary.org/wiki/പോവുക) retains its following inflection. Other ക / വ differences remain meaningful.
3. Test joined and separated pairs using exact [Sandhi boundary transformations](https://morph.smc.org.in/phon/). These include vowel joins, യ and വ glides, hard consonant doubling and selected negative verb contractions. For example, `മേശപ്പുറത്ത് ഉണ്ട്` matches `മേശപ്പുറത്തുണ്ട്` in either direction. A transformed join spanning one or two omissions requires two or more clusters in each surviving part. Directional endings `-ോട്ട്` and `-േക്ക്` can take a short ഉ before the same matched consonant-initial word. A lone final vowel remains significant.
4. For remaining differences compute normalized Indel similarity on both Unicode code points and Malayalam clusters. A cluster includes dependent signs and virama-linked consonants. The base character threshold is 0.70 and the minimum whole-cluster overlap is 0.40. If both tokens have at most three clusters and the initial letter differs, require at least 0.85 character similarity. If both have more than four clusters and share the first four, test `0.9 × similarity + 0.1` against the base threshold. These experimental thresholds affect partial credit only.
5. Align to a passage prefix by dynamic programming. Prefer the earliest equivalent position on ties. A substitution costs 100, a skip costs 33 and an approximate match costs at least 68. A single approximate word cannot justify a jump. A close attempt immediately followed by the correct form may consume both tokens at a cost of 95. This gives an intended repeat priority over a retry. A recovered attempt has spoken status `retry` and contributes neither a second score nor an extra word.

| Expected state | Live feedback | Credit |
| --- | --- | --- |
| `correct` | Green | 1 |
| `partial` | Yellow with dotted underline | 0.5 |
| `incorrect` | Red with wavy underline | 0 |
| `skipped` | Red with dashed underline | 0 |
| `unread` | Neutral | 0 |

The outline marks the next word independently. The report and API round `100 × (correct + 0.5 × partial) / total expected words` to the nearest integer, rounding halves up. Stopping early leaves the unread suffix in the denominator and out of the practice list. Extra spoken tokens are reported separately. Speed divides attempted passage words (correct, partial and incorrect) by active reading minutes, excluding pauses and the final processing delay.

The API returns `expected_status`, `spoken_status`, the zero-based `current_index` (passage length on completion), state counts and accuracy. Use `incorrect_count`, `skipped_count`, `unread_count` and `extra_count` for separate totals. The older `wrong_count` and `missing_count` fields now count only substitutions and confirmed omissions respectively.

### Investigating a disputed highlight

On localhost, run `sessionStorage.setItem('akshara-evaluation-debug', 'true')` in the browser console before starting a session. Inspect the console tables for the expected and recognized tokens, normalized forms, comparison keys, similarity scores, linguistic rules, earlier attempts and provisional or final decision. A joined token can appear in two rows with the same spoken index. The console will contain reading text, so use a test passage. Run `sessionStorage.removeItem('akshara-evaluation-debug')` before the next session to disable it. This switch has no effect on public origins. For the comparison API only, enable `READING_DEBUG=true` on the server and explicitly request `"diagnostics": true`. Neither path saves audio or writes the comparison to the database.

### Offline benchmark

Run `python evaluate_reading.py`. Use `--baseline path/to/trusted/previous/malayalam_sandhi.py` to compare a previous implementation. This option runs that Python file. The pre-change evaluator in this repository is at commit `ef248b0`.

The [shared reading cases](../../tests/reading_cases.json) are labelled text regression cases used in development. False partial, incorrect, skipped and rejection rates use expected-correct words as their denominator. Rejection includes every expected-correct word that did not receive green. False acceptance uses labelled partial, incorrect and skipped words. Word-state accuracy includes unattempted words. The full sequence check requires both expected and spoken statuses to match. Latency measures the Python evaluator without network or microphone delay.

The [saved Sarvam transcripts](../../tests/sarvam_reading_samples.json) come from two Bulbul v3 syntheses of four scripts, streamed to Saaras v3. Each set used identical audio for the two-frame and six-frame comparisons. The standard preset was checked on the first set and four frames on the second. Strict word error rate compares Unicode-normalized tokens against the synthesis script before any equivalence rules. It counts word-boundary and spelling differences. The sample is too small to estimate human pronunciation accuracy.

## Dictionary fallback

A missing Malayalam headword triggers a search for plausible roots, inflectional stems and Sandhi components. The existing suffix splitter also consults mlmorph when installed. Each candidate uses the same exact dictionary cache as a tap. A lookup checks at most four unique constituents and never recursively splits generated candidates.

For example, `സത്യമാണ്` can suggest `സത്യം` and `ആണ്`. Dictionary-listed parts and candidate splits may inform a single contextual OpenAI explanation for the complete selected form. A case ending may also have an unrelated standalone sense, so its gloss requires grammatical evidence. Partial matches are labeled in the popup and excluded from tutor definitions. Reading scores remain independent of dictionary results.
