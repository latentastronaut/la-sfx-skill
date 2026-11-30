"""Bfxr's generator buttons, three presses each, and one plain note on each wave that sfxr does not have, as presets of
the `chip` recipe (sfx_bfxr).

Each press is kept as the text Bfxr's Copy button gives for it, so the same sound can be pasted into Bfxr (or into
`make chip paste=...`). It plays exactly as Bfxr plays it, abrupt edges included, with only the DC offset removed.
The seed reaches only the noise waves (white, pink and holo here); the other presets are the same at every seed.
"""
import sfx_bfxr as bfxr
from sfx_presets import preset, sound

# name: (take, use, the Bfxr Copy text). The words that tell the presses of one button apart come from their
# parameters and from measuring them: pitch over time, length, brightness, how each ends.
PRESSES = {
    "chip_pickup_s1": ("short high ping", "Picking up a coin; one short, high ping",
                       "2,0.5,,0.095,0.5845,0.1576,0.3,0.6559,,,,,,,,,0.6,0.5846,,,,,,,,1,,,,,,,masterVolume"),
    "chip_pickup_s2": ("long single ding", "Picking up a coin; one lower ding that rings longer",
                       "2,0.5,,0.0298,0.3275,0.4256,0.3,0.5308,,,,,,,,,,,,,,,,,,1,,,,,,,masterVolume"),
    "chip_pickup_s3": ("two-note coin", "Picking up a coin; two notes stepping up, the classic",
                       "2,0.5,,0.0236,0.4746,0.4205,0.3,0.4428,,,,,,,,,0.5714,0.5866,,,,,,,,1,,,,,,,masterVolume"),
    "chip_laser_s1": ("raspy falling pew", "The player shoots; lower, raspier pew that falls further",
                      "1,0.5,,0.1055,,0.3014,0.3,0.572,0.2,-0.2123,,,,,,,,,,,0.6045,-0.3847,,0.1576,-0.0606,1,,,0.0402,,,,masterVolume"),
    "chip_laser_s2": ("high zap, cut short", "The player shoots; high hollow zap that stops dead",
                      "0,0.5,,0.2314,0.1297,0.2249,0.3,0.9071,0.6519,-0.27,,,,,,,,,,,0.0275,0.0549,,,,1,,,0.1899,,,,masterVolume"),
    "chip_laser_s3": ("short bright zap", "Rapid fire; shortest, brightest shot, barely drops in pitch",
                      "0,0.5,,0.1227,,0.1564,0.3,0.9006,0.3513,-0.1688,,,,,,,,,,,0.0798,0.1469,,,,1,,,,,,,masterVolume"),
    "chip_explosion_s1": ("deep rumbling boom", "Something explodes; deep rumbling boom, the longest",
                          "9,0.5,,0.3483,0.5297,0.2045,0.3,0.0905,,-0.3897,,,,,,,0.3148,0.8365,,,,,,0.3781,-0.1614,1,,,,,,,masterVolume"),
    "chip_explosion_s2": ("tiny noise pop", "An enemy pops or a bubble bursts; very short",
                          "3,0.5,,0.1563,0.3649,0.0275,0.3,0.1812,,-0.0632,,,,,,,,,,,,,,,,1,,,,,,,masterVolume"),
    "chip_explosion_s3": ("short crunchy blast", "A small explosion; short, crunchy burst of noise",
                          "3,0.5,,0.2437,0.6407,0.0798,0.3,0.1768,,,,,,,,,,,,,,,,0.0521,-0.155,1,,,,,,,masterVolume"),
    "chip_powerup_s1": ("repeating rising chirps", "Collecting a power-up; quick rising chirps repeating, the longest",
                        "2,0.5,,0.331,,0.2636,0.3,0.4845,,0.2247,,,,,,,,,,,0.5702,,0.5693,,,1,,,,,,,masterVolume"),
    "chip_powerup_s2": ("buzzy trill", "Getting a bonus; a buzzy trill that hardly rises",
                        "1,0.5,,0.2914,,0.1751,0.3,0.4442,,0.1367,,,,,,,,,,,,,0.64,,,1,,,,,,,masterVolume"),
    "chip_powerup_s3": ("two fast sweeps up", "Collecting a power-up; two fast sweeps up, the brightest",
                        "1,0.5,,0.1732,,0.2916,0.3,0.4403,,0.3328,,,,,,,,,,,,,0.4376,,,1,,,,,,,masterVolume"),
    "chip_hit_s1": ("bright hiss crack", "A character gets hit; bright, hissy crack of noise",
                    "3,0.5,,0.0948,,0.1623,0.3,0.7702,,-0.3576,,,,,,,,,,,,,,,,1,,,0.2483,,,,masterVolume"),
    "chip_hit_s2": ("deep thump", "The player takes a hit; deep, dull low thump",
                    "1,0.5,,0.0091,,0.22,0.3,0.379,,-0.6256,,,,,,,,,,,,,,,,1,,,,,,,masterVolume"),
    "chip_hit_s3": ("short falling blip", "An enemy takes a hit; short blip dropping in pitch",
                    "0,0.5,,0.0094,,0.1866,0.3,0.6807,,-0.5328,,,,,,,,,,,0.142,,,,,1,,,0.0479,,,,masterVolume"),
    "chip_jump_s1": ("long floaty rise", "The player jumps; high, slow, floaty rise, the longest",
                     "0,0.5,,0.3845,,0.1623,0.3,0.5851,,0.1288,,,,,,,,,,,0.307,,,,,0.6702,,,0.2483,,,,masterVolume"),
    "chip_jump_s2": ("quick small hop", "The player jumps; a quick small hop, the shortest",
                     "0,0.5,,0.1275,,0.22,0.3,0.3895,,0.2628,,,,,,,,,,,0.1569,,,,,0.9669,,,,,,,masterVolume"),
    "chip_jump_s3": ("big springy jump", "The player jumps high; climbs furthest, springy",
                     "0,0.5,,0.2746,,0.1188,0.3,0.371,,0.2602,,,,,,,,,,,0.0513,,,,,0.5592,,,0.1437,,,,masterVolume"),
    "chip_blip_s1": ("raspy blip", "Moving the menu cursor; raspier and a little longer",
                     "1,0.5,,0.1144,,0.1897,0.3,0.5801,,,,,,,,,,,,,,,,,,1,,,0.1,,,,masterVolume"),
    "chip_blip_s2": ("short soft blip", "Moving the menu cursor; short square blip that fades",
                     "0,0.5,,0.1091,,0.12,0.3,0.5256,,,,,,,,,,,,,0.179,,,,,1,,,0.1,,,,masterVolume"),
    "chip_blip_s3": ("short hard blip", "Moving the menu cursor; short blip with a hard stop",
                     "0,0.5,,0.1582,,0.0188,0.3,0.5205,,,,,,,,,,,,,0.142,,,,,1,,,0.1,,,,masterVolume"),
}
BUTTONS = {"pickup": "Pickup/Coin", "laser": "Laser/Shoot", "explosion": "Explosion", "powerup": "Powerup", "hit": "Hit/Hurt",
           "jump": "Jump", "blip": "Blip/Select"}

# The same plain note on each of the waves Bfxr added to sfxr's four, then on Bfxr2's three sampled waves (which only the
# bfxr2 engine has), so the only difference is the tone. wave: (take, use).
NOTE = {"frequency": 0.35, "sustain": 0.25, "punch": 0.3, "decay": 0.35}
NOTE2 = {"engine": "bfxr2", "frequency": 0.25, "sustain": 0.25, "punch": 0.3, "decay": 0.35}
WAVES = {
    "triangle": ("soft triangle note", "Chiptune bass or a gentle melody; soft, clear tone"),
    "breaker": ("smooth breaker note", "Chiptune melody; like the triangle, a little smoother"),
    "tan": ("harsh tan note", "A harsh, distorted lead, alarm or boss sound"),
    "whistle": ("whistle note", "A pure whistle or chime with a faint high shimmer"),
    "pink": ("soft noise puff", "A soft puff of noise: wind, breath, a soft drum"),
    "bitnoise": ("1-bit noise", "Gritty console noise: chip drums, crashes, static"),
    "buzz": ("metallic buzz", "A metallic, clanging digital buzz: robots, machines, a chip snare"),
    "holo": ("dense holo note", "A dense, bright, glassy note for sci-fi or magic"),
}
WAVES2 = {
    "voice": ("vowel voice note", "Character speech blips or a sung chip note; vowel-like"),
    "fmsyn": ("mellow FM note", "A soft, round note for mellow bass lines"),
    "rasp": ("raspy note", "A nasal, raspy note: a buzzy lead or a growl"),
}


def _register(name, sid, take, use, params):
    def fn(rng):
        return bfxr.dc_free(bfxr.sound(rng, **params))
    fn.__name__ = fn.__qualname__ = name
    preset(sid, take, "8-bit", "feedback", use=use, level=-22.0, heard="kept")(fn)


for _button, _label in BUTTONS.items():
    sound(f"chip_{_button}", f"Chip: {_label}")
sound("chip_wave", "Chip: Bfxr's own waves")
for _name, (_take, _use, _text) in PRESSES.items():
    _register(_name, _name.rsplit("_", 1)[0], _take, _use, bfxr.from_bfxr(_text))
for _wave, (_take, _use) in WAVES.items():
    _register(f"chip_wave_{_wave}", "chip_wave", _take, _use, {"wave": _wave, **NOTE})
for _wave, (_take, _use) in WAVES2.items():
    _register(f"chip_wave2_{_wave}", "chip_wave", _take, _use, {"wave": _wave, **NOTE2})
