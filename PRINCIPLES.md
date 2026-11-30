# Principles

What sfx is for, and where its edges are. When a change is in doubt, these decide it.

**1. Save the maker's time.** A person making a video or a game should be able to say what is happening on screen and get a sound worth using, placed on the right frame, without having to become a sound designer first. Every feature answers to that.

**2. No audio files.** Every sound is made by code at the moment it is asked for. The repository holds recipes and measured numbers, never recordings. Nothing has to be licensed, downloaded or kept up to date, and no sound in it belongs to anyone else. Fetching a free recording from the web for one user, when code can't make the sound, is fine; shipping one is not.

**3. A head start, not a catalogue.** sfx does not try to make every sound in the world. It makes the ones code makes well and offers them as starting points that the user shapes to fit their piece. Where a recording will serve better, it says so plainly and finds one.

**4. The ear decides.** An agent can't hear, and measurements find faults without proving that anything sounds right. A sound joins the skill because a person listened and kept it. Anything not yet heard is offered as a guess and called one.

**5. Failures are written down.** A rejected sound is knowledge. The skill records the mistakes a model makes by instinct (reverb outdoors, a bed buried in air noise, a boom that is really a drum) and the sounds that have been tried and could not be made, so the next agent starts where the last one stopped.

**6. Timing is part of the sound.** A sound on the wrong frame is a wrong sound. Every sound knows the moment it belongs to, and that moment is worked out from its settings, never estimated by ear or by eye.

**7. One world per piece.** A video sounds designed when its sounds come from the same world: an 8-bit game, a film trailer, a commentary edit, a cartoon. The skill files every sound by the job it does and the world it belongs to, and keeps a project inside its world.

**8. The same request makes the same sound, within a release.** In one release of sfx, a recipe, its settings and a seed always give the same samples, so any sound can be remade from one line of text and the version number, shared, and adjusted later. Releases are numbered and tagged on GitHub. A new release may change how any sound is made, and nothing promises that an old request sounds the same in a newer one: to get an old sound back, use the release it was made with (every file's sidecar records it). Nothing that has been made is ever overwritten.

**9. Small enough to trust.** Python with numpy and scipy, and nothing else (ffmpeg is optional, to read files that are not WAV): no keys, no accounts, no models, and no network except to fetch a recording the user asked for. Anyone can read the whole of it.
