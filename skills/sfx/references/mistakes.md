# Mistakes a model makes when it makes sounds

Read this before designing or changing any sound. Each entry is something a language model reached for by instinct, a person heard as wrong, and the fix. Most come from a first listening pass over about 700 synthesized sounds (301 kept, 254 rejected, the rest reworked and heard again); two later rounds added to them, and over the three rounds 715 takes were heard and 392 kept. The earlier ambience rounds are described in `ambience.md`. A model working without this skill will make the same mistakes, because each one is the "reasonable" choice on paper.

You cannot hear, so you cannot catch these by checking your own output. Apply them as rules.

## Space

**1. Reverb on outdoor sounds.** The instinct: a gunshot, a firework or a frog "needs space", so add a room or an echo. Outdoors there is almost no echo, and no bright echo at all, unless the scene is a canyon or a cave. What a far outdoor sound has is less level, less top end, and at most a dull low roll after a very loud bang.
*Rule: reverb only on sounds that are plainly indoors, or stylised on purpose. An outdoor tail is short and dark, or absent.*

**2. One sound at several distances.** The instinct: build layers separately (thump, crackle, hiss, tail) and give each whatever treatment makes that layer look right. The result has a distant boom with crisp close crackle, or dry creatures in the open with one of them in a tiled room. The ear places every layer, and a mismatch is heard at once.
*Rule: decide where the sound is, once. If it is far, every layer is quieter and duller and shares one space. If it is close, every layer is close and dry. Never a moving layer (a fly-by, a sweep across the stereo field) over a layer that stands still, unless two things are meant.*

## Beds and ambiences

**3. Air noise too loud.** The instinct: an office or a ship's cabin is "air conditioning plus details", so the air is the main layer; and a recording of an air conditioner confirms the level. In a scene, air is barely there. A bed whose hiss or hum is the loudest thing is heard as noise, and it was the fault found most often in the beds.
*Rule: the events that make a place recognisable (keys, beeps, birds, cars) carry the bed. Air, hiss and hum sit far below them: as a starting point 12 to 20 dB under the events, measured in the events' own frequency band. A recording made to capture air does not tell you the level air has in a mix.*

**4. Bright processed noise layers.** Comb-filtered spray, a doppler copy mixed with its dry signal, stereo decorrelation tricks: each adds a bright, flanged sheen that reads as a fault lying over an otherwise good bed.
*Rule: no layer whose job is "texture" if it is bright and phasey. If the measurements say a band is missing energy, that is not a reason to add noise there.*

**4b. Turning a layer down, then levelling the file.** The instinct: a bed's high layer is too loud, so lower that layer and render as usual. The renderer sets a file's level from its loudest moment; if that moment was the layer you lowered, the whole file comes back up and the air under it rises with it, which is mistake 3 again.
*Rule: when you rebalance a bed, check what its loudest moment is before and after, and move the quiet layers with it so the balance you meant is the balance in the file.*

**5. Loops that sound like loops, and a bed that is too loud to be one.** A whisper bed with four voices on a short cycle was heard as repetitive; a transformer hum was heard as too loud to sit under a scene.
*Rule: render beds low (they sit under a voice), and make their events irregular over the whole length of the loop.*

## Voices and people

**6. Synthetic voices.** The instinct: vowels are formants, a crowd is many vowels, so a source-filter model with breath noise makes a murmur, an "ooh", a cheer, a whisper. In the first pass every one of these was rejected as unrealistic (a crowd "ooh" and "aah" were kept later, as a gag). Adding breath and consonant noise to make them more human made them worse. Plain tones with no noise on them did better: a sung choir built only from them was kept, and many plain tones together are the approach to try next for a distant murmur.
*Rule: do not offer synthesized human voices, singly or in small groups. For a crowd, applause or a reaction, fetch a recording. Anything voice-like that remains (a ghost wail, a cartoon "wah") is offered as a stylised instrument, never as a person.*

**7. One fake element spoils the set.** In synthesized applause one clap type with a higher resonance sounded plainly artificial, and the whole set was rejected because of it.
*Rule: when a layered sound is rejected, suspect the most distinctive single element before the overall approach, and offer a version without it.*

## Real objects

**8. Believing the numbers.** The instinct: fit the take to a real recording (level per frequency band, decay time, event timing) and treat a close match as success. In the first pass, realistic takes that had been fitted this way were kept exactly as often as ones that had not (about one in three). Punches, sword clashes, gun mechanisms, applause and crowds all matched their references on the measurements and all failed by ear in that pass. Fitting catches gross errors (a punch that rings like a drum, a bell in the wrong register, a bubble with the wrong pitch curve) and those are worth catching. It does not make a collision, a body or a crowd sound real.
*Rule: fit to a reference to remove gross errors, and say that is all it does. For impacts between real objects, bodies, cloth, crowds and anything in `SKILL.md`'s list of failures, fetch a recording first and offer synthesis second, labelled as a guess.*

**9. Research numbers are often wrong, and wrong in kind.** Found by comparing with recordings: a bowstring has no clear note (the "350 Hz twang" was a snap and a thump); a punch does not ring; a school bell lives above 3 kHz, not near 2 kHz; real toms drop in pitch far more than a tidy model gives them; a famous meme boom has no pitch sweep at all. A model's memory of how a thing sounds is a description of a description.
*Rule: before building any real-world sound, look at the spectrogram of a real one. Expect the event count, the register and the presence or absence of a pitch to surprise you.*

## Low sounds and small speakers

**10. Sub-heavy hits that vanish on a phone.** The instinct: a boom, a tom or a punch is low, so put the energy low. Faithful versions carried 97% or more of their energy under 250 Hz, which a phone speaker does not play. Most viewers hear a video on a phone.
*Rule: for anything meant for video, check the share of energy above 250 Hz. A low hit needs harmonics (a saturated copy band-passed to roughly 150 to 900 Hz) and a clear attack in the 1 to 4 kHz region so that the ear rebuilds the weight. Offer the faithful version and a small-speaker version.*

**11. A pitch-dropping sine is a drum.** A boom built as a sine with a pitch fall was heard as a small tom drum, not a boom. The same was found in earlier rounds.
*Rule: a boom is dark, unpitched or steady in pitch, with weight from its level and length, not from a glide. Use a glide only when the sound is meant to be a drum or a cartoon drop.*

## Style

**12. Mixing worlds.** The instinct: make each sound as good as possible on its own. A set made that way puts a cinematic impact beside an 8-bit blip beside a dry comedy thud, and the piece sounds assembled from spare parts.
*Rule: pick the world once per project (8-bit, 16-bit, cinematic, commentary edit, cartoon and so on) and keep every sound inside what that world allows. An 8-bit sound uses only what the old chips had: a few pulse widths, a triangle, stepped pitch, noise, no reverb.*

**13. Well-known sounds from memory.** Notes, instruments and rhythms of famous system and game sounds recalled from memory were wrong often enough to matter, and a near miss on a sound everyone knows is heard immediately.
*Rule: for a sound in the style of a famous one, find a transcription or a documented description first, and say which parts are sourced and which are guessed.*

## What passed without trouble

Worth knowing as the other half of the picture: sounds that have no real-world original were kept three times in four. Game feedback (lasers, power-ups, hits, menu sounds, jingles), tape and edit effects (tape stop, rewind, slow-motion, bleep, modem), sirens and bells, drones and swells, cartoon instruments, clean interface sounds. A synthesized laser is the real thing; a synthesized punch is an imitation. Spend the effort where code is the original.
