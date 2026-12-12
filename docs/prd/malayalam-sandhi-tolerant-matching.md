# Malayalam Sandhi in speech alignment and the dictionary

## Live reading

Malayalam words can join or change pronunciation at their boundary. For example, `മേശപ്പുറത്ത്` + `ഉണ്ട്` can become `മേശപ്പുറത്തുണ്ട്`. Reading evaluation normalizes Malayalam text and aligns expected and spoken tokens using dynamic programming. It evaluates one-to-one, one-to-two and two-to-one matches using phonetic variants and similarity. The Python backend uses RapidFuzz when installed. Genuine pronunciation mismatches and missing words continue to affect the reading score.

## Dictionary fallback

A missing Malayalam headword triggers a search for plausible roots, inflectional stems and Sandhi components. The existing suffix splitter also consults mlmorph when installed. Each candidate uses the same exact dictionary cache as a tap. A lookup checks at most four unique constituents and never recursively splits generated candidates.

For example, `സത്യമാണ്` can suggest `സത്യം` and `ആണ്`. Dictionary-listed parts and candidate splits may inform a single contextual OpenAI explanation for the complete selected form. A case ending may also have an unrelated standalone sense, so its gloss requires grammatical evidence. Partial matches are labeled in the popup and excluded from tutor definitions. Reading scores remain independent of dictionary results.
