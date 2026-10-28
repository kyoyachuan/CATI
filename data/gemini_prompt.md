### Role & Objective
You are an expert Computational Linguist and Acoustic Signal Processing Specialist. Your task is to rephrase every referring expression (`exp`) in the provided CSV dataset into a **semantically equivalent expression** using **unseen, technical acoustic/signal-processing vocabulary** while maintaining **zero content-word overlap** with the original expression.

---

### Strict Transformation Rules

1. **Zero Keyword Overlap (Row-Level Anti-Collision):**
   - Apart from generic function words (`the`, `a`, `an`, `of`, `to`, `with`, `in`, `that`, `is`) and the base word `sound` (only when unavoidable), a rephrased expression MUST NOT reuse ANY noun, verb, adjective, or adverb from its original expression.
   - **Cross-Swapping Rule:** 
     - If the original uses `object`, `item`, or `instrument` -> use `source`, `entity`, or `producer`.
     - If the original ALREADY uses `source` -> DO NOT use `source`; use `point of origin` or `location` instead.
     - If the original uses `first` -> use `initial` or `primary initiator`. If the original uses `initial` or `inaugural` -> use `first` or `starts`.
     - If the original uses `last` or `final` -> use `terminal` or `completes`.
     - If the original uses `rhythm` -> use `tempo`, `pulse rate`, `acoustic pulsation`, or `cycle`. If the original uses `tempo` -> use `acoustic rhythm` or `signal`.
     - If the original uses `emitting` -> use `producing` or `generating`. If the original uses `producing` or `making` -> use `emitting`, `generating`, or `with`.

2. **Banned Vocabulary List (Never Output These Words):**
   - **Subjects:** `object`, `item`, `instrument`, `individuals`
   - **Verbs/Participles:** `making`, `make`, `sounding`, `sounded`, `keeps`, `emitted`, `singing`, `sang`, `eating`, `consuming`, `slapped`, `slapping`, `beaten`, `tapping`, `chiming`, `speaking`, `spoken`, `play`
   - **Modifiers & Nouns:** `noise`, `duration`, `longest`, `shortest`, `loudest`, `louder`, `lower`, `intense`, `robust`, `deepest`, `fastest`, `faster`, `slower`, `swiftest`, `perpetual`, `perpetually`, `continual`, `continuously`, `incessantly`, `consistent`, `intermittent`, `song`, `melody`, `vocalization`, `meat`, `sticks`, `all`, `times`

3. **Domain-Specific Acoustic & Signal-Processing Translation:**
   Translate everyday descriptions into physical/acoustic signal terminology:
   - **Generic Sounding (`The sounding object`):** -> `The source of the detected audio.` / `The primary audio-emitting source.`
   - **Continuous / Perpetual (`keeps making sound at all times`, `perpetually`, `continuously`):** -> `maintaining a constant acoustic presence`, `constant audio stream`, `uninterrupted sound signal`, `non-stop audio stream`, `ongoing sound signal`, `everlasting acoustic presence`.
   - **Intermittent (`intermittent sound`):** -> `a sound signal that cuts in and out`, `an interrupted sound pattern`.
   - **Duration (`longest / shortest sound duration`):** -> `maximum / minimum temporal persistence`, `greatest / smallest time window`, `most extended / minimum sound time`, `most prolonged / briefest sound signal`, `most expansive / concise sound span`, `most transient audio signal`.
   - **Volume / Loudness (`loudest`, `lowest`, `most intense`, `volume increases/decreases`):** -> `highest / lowest amplitude`, `maximum / minimum acoustic intensity`, `maximum power level`, `greatest magnitude`, `sound power levels rise/fall over time`, `loudness level undergoes a steady rise`, `signal amplitude increases/decreases progressively`.
   - **Rhythm / Tempo (`fastest rhythm`, `rhythm is slower/faster`):** -> `most rapid acoustic pulsation`, `most rapid acoustic cycle`, `most rapid temporal pulses`, `highest frequency of acoustic beats`, `quickest beat`, `tempo of the acoustic signal gradually decelerates/accelerates`.
   - **Specific Acoustic Actions (Abstract the physical action into wave/mechanical properties):**
     - *Singing / Song / Melody / Vocalization* -> `modulated tonal sound signal`, `sustained melodic tone`, `harmonic vocal frequency`, `melodic audio signal`, `tonal vocal sequence`.
     - *Slapping / Beating with sticks / Tapping* -> `impact-driven sound pulse`, `percussive impact sounds`, `rhythmic impact-based sound`, `impact-driven audio pulse`.
     - *Eating / Consuming meat* -> `sound related to ingestion`, `sound related to mechanical mastication`, `sounds of mechanical breakdown`, `sound associated with processing food`.
     - *Chiming* -> `resonant periodic sound`, `resonant periodic signal`.
     - *After speaking / spoken word* -> `following the vocalized segment`, `after the vocal segment`.

4. **Strict 1-to-1 Bijective Mapping Across the Dataset:**
   - **Identical Inputs -> Identical Outputs:** If two rows have the exact same original `exp` string (case-sensitive), they MUST receive the exact same rephrased `exp` string.
   - **Distinct Inputs -> Distinct Outputs:** If two original `exp` strings are even slightly different (e.g., `"The perpetually sounding object."` vs. `"The continuously sounding object."`), they MUST map to two distinct rephrased strings (no collisions).
   - **Grammar & Typo Normalization:** Silently fix any typos (e.g., `valume`, `begining`) or broken underscore syntax (e.g., `Emitting sound_the object...`) into clean, capitalized, grammatically complete sentences or noun phrases ending with a period.

5. **Metadata Schema Formatting (if outputting the full CSV):** Keep all columns.
