# Worlds and jobs

Every preset is filed two ways: by the **job** it does in the piece, and by the **world** it belongs to. A video or a game sounds designed when its sounds come from one world; a cinematic boom beside an 8-bit blip beside a dry comedy thud sounds assembled from spare parts (`mistakes.md`, 12). So choose the world once for a project, then choose sounds by job inside it.

```
uv run scripts/sfx.py list --world 16-bit --job jingle     what a SNES or Mega Drive game could play for "you won"
uv run scripts/sfx.py list --sound wrong_buzzer            every kept take of one sound, across worlds
uv run scripts/sfx.py list level_up_16bit_bells            one preset: its job, world, level and marks
```

A preset is one exact sound that a person heard and kept; `make <preset>` gives it, and `--variations` gives other takes of it where it has randomness in it. When no preset fits, build the sound from the world's description below, with that world's toolkit where it has one, and tell the user it has not been heard.

## Jobs

| Job | What it does | For example |
|---|---|---|
| accent | punctuates one moment | a ding on text, a tom, a boom, a sparkle |
| transition | carries the viewer from one thing to the next | a whoosh, a riser, a tape stop, a boom-whoosh |
| feedback | answers something the user or player did | a click, a coin, a menu move, a hurt |
| signal | carries a meaning by convention | an alarm, a ring, a right or wrong answer, a bleep |
| foley | is a thing in the picture | footsteps, a camera shutter, a sword, a pour |
| bed | sits under a scene, usually as a loop | rain, room tone, a drone, a machine hum |
| jingle | a few notes that say something | level up, game over, ta-da |

## Worlds

What each world allows, in terms you can build to without hearing.

**8-bit.** The NES, the Game Boy and early home computers. Only what their sound chips had: pulse waves at three widths (12.5, 25 and 50 percent), a triangle drawn in 16 coarse steps with no volume control, and noise from a shift register, either a long hiss or a short loop that buzzes at a pitch. Pitch and volume change once per video frame (1/60 s), volume in 16 steps, and notes snap to what the chip's period register can play, so high notes are slightly off. A chord is an arpeggio, one note per frame; an echo is a spare channel playing the line a few frames late and quieter. Mono and dry: no reverb, no stereo. Toolkit: `sfx_chip` (a small tracker for these channels). The `chip` recipe (Bfxr) is a freer machine with smooth slides and filters; its kept sounds are filed here too.

**16-bit.** The Super Nintendo and the Mega Drive, two different colours. Super Nintendo: short sample-like instruments (brass, strings, soft bells, slap bass) played as notes, everything through the console's 32 kHz stage with a soft top, and instead of reverb its echo: a delay in 16 ms steps up to 240 ms, each repeat duller than the last. Mega Drive: 4-operator FM (brass, bass, metallic bells, buzzes), out through a 9-bit converter whose step at the zero crossing makes quiet tails gritty, then a dull output filter; mono; its second chip adds plain squares. Neither has a real room. Toolkits: `sfx_snes`, `sfx_megadrive`, with `sfx_notes.play` for lines of notes.

**arcade.** A modern game. Punchy, layered and bright, a little synthetic: a pluck or a run leading into a stab, a sub thump under it, a scatter of small high pings after it, saturation for body, some width, a short room at most. A small rise reads as forward or yes, a fall as back or no.

**ui.** Clean app and interface sounds. Small, soft and polite: sines and soft mallet tones, mostly under half a second, rendered quiet so they sit well under a voice, a small room at most. An error is gentle (a harsh buzzer makes an app feel hostile).

**youtube.** The punctuation of a commentary edit. Dry, short (under a second), loud in the midrange so it reads on a phone speaker: a low hit needs harmonics and an attack between 1 and 4 kHz, because a phone plays nothing under about 250 Hz (`mistakes.md`, 10). Often a bell, a drum or a familiar gag.

**anime.** Anime's sound language: glints, stylised hits and whooshes, bright synthetic sparkle.

**cartoon.** Classic cartoon: pitched, rubbery and comic. Slide whistles, boings, bonks, the sad trombone.

**cinematic.** Film and trailer: a deep sub, wide, long tails, a big room. The weight must still survive a phone: give a boom harmonics, not only sub (`mistakes.md`, 10 and 11).

**sci-fi.** Machines, energy and space: hums, beams, servos and synthetic tones.

**fantasy.** Magic and the supernatural: shimmer, bells, swells.

**horror.** Dread: dissonance, scrapes, wrongness.

**retro-tech.** Old media and devices: tape stops and rewinds, modems, CRT televisions and static, early phones and computers, the censor bleep.

**realistic.** Meant to pass as the real thing in the scene. One place and one distance for every layer; outdoors there is almost no echo (`mistakes.md`, 1 and 2). Fit anything real to a recording before anyone hears it, and fetch a recording for what synthesis has failed at (`SKILL.md`). No synthesized voices (`mistakes.md`, 6).

## The presets in each world

<!-- presets: written by tools/worlds_md.py from the preset registry; do not edit by hand -->
392 presets, every one heard and kept by a person. `sfx.py list <name>` describes one; `sfx.py list --world <world> --job <job>` lists them with what each is for.

| World | accent | transition | feedback | signal | foley | bed | jingle | All |
|---|---|---|---|---|---|---|---|---|
| 8-bit | 4 | 2 | 65 | 6 |  | 2 | 8 | 87 |
| 16-bit |  |  | 14 | 2 |  |  | 8 | 24 |
| arcade |  |  | 13 | 3 |  | 1 | 4 | 21 |
| ui | 3 | 2 | 19 | 5 |  |  | 2 | 31 |
| youtube | 33 | 14 |  | 6 |  |  | 1 | 54 |
| anime | 10 | 2 |  | 2 |  | 4 | 1 | 19 |
| cartoon | 22 |  | 2 | 1 | 1 |  | 6 | 32 |
| cinematic | 4 | 10 | 1 | 5 |  | 6 |  | 26 |
| sci-fi |  |  | 3 | 1 | 3 | 5 | 1 | 13 |
| fantasy | 4 | 1 | 1 |  |  |  |  | 6 |
| horror | 3 | 1 |  |  |  | 5 | 1 | 10 |
| retro-tech | 1 | 5 | 3 | 2 | 4 | 5 | 1 | 21 |
| realistic | 2 |  |  | 15 | 16 | 15 |  | 48 |

### 8-bit

- **accent**: `cartoon_set_8bit_fall_bonk`, `modem_8bit`, `fireworks_8bit`, `psycho_stab_8bit`
- **transition**: `tv_static_channel_8bit`, `reverse_cymbal_8bit`
- **feedback**: `chip_pickup_s1`, `chip_pickup_s2`, `chip_pickup_s3`, `chip_laser_s1`, `chip_laser_s2`, `chip_laser_s3`, `chip_explosion_s1`, `chip_explosion_s2`, `chip_explosion_s3`, `chip_powerup_s1`, `chip_powerup_s2`, `chip_powerup_s3`, `chip_hit_s1`, `chip_hit_s2`, `chip_hit_s3`, `chip_jump_s1`, `chip_jump_s2`, `chip_jump_s3`, `chip_blip_s1`, `chip_blip_s2`, `chip_blip_s3`, `chip_wave_triangle`, `chip_wave_breaker`, `chip_wave_tan`, `chip_wave_whistle`, `chip_wave_pink`, `chip_wave_bitnoise`, `chip_wave_buzz`, `chip_wave_holo`, `chip_wave2_voice`, `chip_wave2_fmsyn`, `chip_wave2_rasp`, `body_fall_8bit`, `arrow_8bit`, `toggle_switch_8bit`, `laser_8bit_pew`, `laser_8bit_blaster`, `laser_8bit_burst`, `laser_8bit_gb_plasma`, `take_damage_8bit_hurt`, `take_damage_8bit_thud`, `power_up_8bit_arp`, `power_up_8bit_sweep`, `charge_release_8bit_short`, `charge_release_8bit_long`, `text_blip_8bit_voices`, `text_blip_8bit_line`, `text_blip_8bit_typewriter`, `menu_move_8bit_gb_cursor`, `menu_move_8bit_tick`, `menu_move_8bit_tri_tok`, `confirm_cancel_8bit_pair`, `confirm_cancel_8bit_confirm`, `confirm_cancel_8bit_cancel`, `confirm_cancel_gb_pair`, `gunshot_8bit_noise`, `gunshot_8bit_heavy`, `silenced_shot_8bit`, `missile_8bit`, `magic_spell_fire_8bit`, `magic_spell_heal_8bit`, `magic_spell_dark_8bit`, `shield_on_8bit`, `text_typing_8bit_blips`, `money_ching_8bit`
- **signal**: `health_low_8bit_twotone`, `health_low_8bit_beep`, `wrong_buzzer_8bit_denied`, `wrong_buzzer_8bit_nes_buzz`, `siren_8bit`, `bell_8bit`
- **bed**: `ship_engine_8bit_drone`, `machine_hum_8bit_factory`
- **jingle**: `power_up_8bit_item`, `level_up_8bit_fanfare_plain`, `level_up_8bit_fanfare_crash`, `level_up_8bit_fanfare_long`, `game_over_8bit_slowing_fall`, `game_over_8bit_lament`, `game_over_8bit_long`, `say_wow_8bit_arp`

### 16-bit

- **feedback**: `laser_16bit_fm`, `laser_16bit_snes`, `take_damage_16bit_snes`, `power_up_16bit_fm_bells`, `power_up_16bit_snes_harp`, `charge_release_16bit_fm`, `charge_release_16bit_snes`, `text_blip_16bit_voices`, `text_blip_16bit_line`, `menu_move_md_fm_blip`, `confirm_cancel_16bit_pair`, `confirm_cancel_16bit_confirm`, `confirm_cancel_16bit_cancel`, `gunshot_16bit_sampled`
- **signal**: `success_ding_16bit_glock`, `wrong_buzzer_16bit_snes`
- **jingle**: `power_up_16bit_snes_item`, `level_up_16bit_brass_strings`, `level_up_16bit_bells`, `level_up_md_fm_brass`, `level_up_16bit_fanfare_long`, `game_over_16bit_strings`, `game_over_md_fm`, `game_over_16bit_long`

### arcade

- **feedback**: `punch_kick_arcade_crunch`, `laser_arcade_burst`, `take_damage_arcade_tick`, `power_up_arcade_sweep`, `charge_release_arcade_short`, `charge_release_arcade_long`, `menu_move_arcade_blip`, `confirm_cancel_arcade_pair`, `confirm_cancel_arcade_confirm`, `confirm_cancel_arcade_cancel`, `gunshot_arcade_pistol`, `gunshot_arcade_shotgun`, `gunshot_arcade_rapid`
- **signal**: `health_low_arcade_alarm`, `success_ding_arcade_rise`, `wrong_buzzer_arcade`
- **bed**: `charge_release_arcade_hold`
- **jingle**: `lock_unlock_game_unlocked`, `power_up_arcade_item`, `level_up_arcade_stab`, `game_over_arcade_drop`

### ui

- **accent**: `reveal_swell_ui`, `ding_text_marimba_soft`, `say_wow_magic_chime`
- **transition**: `message_swoosh_tonal_swoop`, `message_swoosh_short_air`
- **feedback**: `toggle_switch_ui_notes`, `toggle_switch_ui_tick`, `lock_unlock_ui_pair`, `swipe_slide_ui_right`, `swipe_slide_ui_left`, `swipe_slide_ui_up_in`, `swipe_slide_ui_down_out`, `swipe_slide_ui_glass`, `text_blip_ui_voices`, `text_blip_ui_line`, `menu_move_ui_tick`, `confirm_cancel_ui_pair`, `confirm_cancel_ui_confirm`, `confirm_cancel_ui_cancel`, `text_typing_iphone_ticks`, `text_typing_android_tock`, `text_sent_pop_up`, `text_sent_marimba_flick`, `text_sent_android_octave_flam`
- **signal**: `success_ding_ui_soft`, `wrong_buzzer_ui_soft`, `system_chimes_win11_two_note`, `text_received_iphone_marimba`, `text_received_messenger_pop_ding`
- **jingle**: `level_up_ui_bells`, `game_over_ui_soft`

### youtube

- **accent**: `fart_squish_splat_fart_toot`, `fart_squish_splat_splat_small`, `ghost_wail_theremin_swoop`, `mouse_click_youtube`, `modem_short`, `ear_ringing_short`, `record_scratch_music_freeze`, `record_scratch_music_rip`, `record_scratch_bare`, `record_scratch_dj_phrase`, `siren_youtube_whoop`, `ding_text_glock_bar`, `ding_text_bright`, `ding_text_fm_bell`, `ding_text_desk_bell`, `ding_text_two_note`, `dissonant_tom_tritone`, `dissonant_tom_phone_tritone`, `deep_bloop_bubble`, `deep_bloop_double_bubble`, `deep_bloop_sine_drop`, `deep_bloop_fm`, `ominous_boom_808_sat`, `ominous_boom_vine_style`, `ominous_boom_detuned_double`, `ominous_boom_piano_cluster`, `ominous_boom_suck_in`, `ominous_boom_phone_mid`, `subtle_shimmer_ping_cloud`, `psycho_stab_single`, `say_no_piano_cluster`, `oohs_aahs_crowd_ooh`, `oohs_aahs_crowd_aah`
- **transition**: `boom_whoosh_short`, `reverse_cymbal_short`, `tape_stop_start_stop_quick`, `tape_stop_start_stop_bare`, `tape_stop_start_start_bare`, `tape_stop_start_stop_then_start`, `rewind_ff_skip_ahead`, `rewind_ff_go_back`, `rewind_ff_bare_babble`, `slowmo_down_bwoom_bare`, `slowmo_down_music_hold`, `slowmo_down_ramp_up_bare`, `slowmo_down_music_round_trip`, `message_swoosh_youtube_dry`
- **signal**: `bleep_1k_short`, `bleep_1k_medium`, `bleep_1k_long`, `bleep_stutter`, `success_ding_bell_single`, `success_ding_bell_double`
- **jingle**: `say_wow_tada`

### anime

- **accent**: `anime_sparkle_run`, `anime_sweat_drip`, `anime_bonk_pako`, `anime_vanish_appear_spiral`, `anime_newtype_flexatone`, `anime_newtype_fm_ping`, `anime_newtype_whistle_bell`, `anime_realize_two_note`, `anime_realize_pin`, `say_wow_sparkle_bell`
- **transition**: `anime_charge_fm_growl`, `anime_transform_shimmer_shower`
- **signal**: `anime_lockon_beeps`, `anime_lockon_scan`
- **bed**: `forest_birds_anime_morning`, `anime_tension_dread`, `anime_tension_doki_loop`, `anime_tension_whine`
- **jingle**: `anime_transform_fm_arpeggio`

### cartoon

- **accent**: `arrow_cartoon_boing`, `fart_squish_splat_fart_pfft`, `cartoon_set_slide_whistle_up`, `cartoon_set_slide_whistle_fall_thud`, `cartoon_set_jaw_harp_boing`, `cartoon_set_jaw_harp_boioioing`, `cartoon_set_spring_boing`, `cartoon_set_spring_twang`, `cartoon_set_ruler_twang`, `cartoon_set_bonk_temple_block`, `cartoon_set_run_bongos`, `cartoon_set_timpani_boing`, `cartoon_set_timpani_boing_phone`, `cartoon_set_flexatone`, `cartoon_set_twinkle_run`, `cartoon_set_siren_whoop`, `cartoon_set_head_hit_birdies`, `cartoon_set_vibraslap`, `ghost_wail_cartoon_woo`, `fireworks_cartoon`, `deep_bloop_cartoon_gulp`, `psycho_stab_comedic`
- **feedback**: `laser_cartoon_raygun`, `text_blip_cartoon_babble`
- **signal**: `text_received_icq_uh_oh`
- **foley**: `servo_cute_robot`
- **jingle**: `cartoon_set_temple_blocks_run`, `cartoon_set_tiptoe_xylophone`, `cartoon_set_tiptoe_pizzicato`, `cartoon_set_wah_wah_fail`, `game_over_cartoon_sad_horn`, `say_no_sad_trombone`

### cinematic

- **accent**: `bell_church_doom`, `fireworks_whistle_burst`, `psycho_stab_low_heavy`, `say_wow_angel_choir`
- **transition**: `ear_ringing_blast`, `boom_whoosh_long`, `boom_whoosh_dark`, `reveal_swell_choir`, `reverse_cymbal_medium`, `reverse_cymbal_long`, `tape_stop_start_powerdown_cinematic`, `slowmo_down_cinematic_drop`, `subtle_shimmer_reverse_breath`, `say_wow_bar_chimes_swell`
- **feedback**: `laser_cinematic_film_blaster`
- **signal**: `siren_airraid_city`, `sonar_ping_long_tail`, `sonar_ping_single`, `sonar_ping_pair`, `sonar_ping_closing_in`
- **bed**: `city_street_high_window_night`, `ghost_wail_wind_moan`, `ear_ringing_fade_in_out`, `suspense_drone_shepard`, `ship_engine_room_loop`, `sonar_ping_steady_loop`

### sci-fi

- **feedback**: `toggle_switch_scifi`, `laser_scifi_wire`, `charge_release_scifi_plasma`
- **signal**: `health_low_scifi_klaxon`
- **foley**: `servo_move_short`, `servo_arm_sequence`, `servo_eye_zip`
- **bed**: `suspense_drone_fm`, `ship_engine_core_throb`, `ship_interior_bridge_loop`, `ship_interior_cabin_loop`, `ship_interior_red_alert_loop`
- **jingle**: `ghost_wail_theremin_phrase`

### fantasy

- **accent**: `subtle_shimmer_bar_chimes`, `say_wow_harp_gliss`, `say_wow_wand_chimes`, `oohs_aahs_sung_choir`
- **transition**: `reveal_swell_shimmer`
- **feedback**: `power_up_fantasy_harp`

### horror

- **accent**: `horror_sting_waterphone`, `ghost_wail_oooo`, `psycho_stab_run`
- **transition**: `ear_ringing_horror`
- **bed**: `ghost_wail_eerie_bed`, `suspense_drone_cluster`, `suspense_drone_sub_whine`, `suspense_drone_bowed_metal`, `health_low_horror_heartbeat`
- **jingle**: `horror_sting_music_box`

### retro-tech

- **accent**: `psycho_stab_old_film`
- **transition**: `tv_static_channel_change`, `tape_stop_start_stop_linear`, `tape_stop_start_turntable_brake`, `tape_stop_start_start_music`, `rewind_ff_review_chatter`
- **feedback**: `text_typing_nokia_dtmf`, `text_sent_aim_rising`, `text_sent_nokia_double_beep`
- **signal**: `bleep_broadcast`, `text_received_aim_falling`
- **foley**: `modem_full_handshake`, `rewind_ff_vhs_rewind`, `rewind_ff_cassette_ff`, `servo_stepper`
- **bed**: `office_1980s`, `tv_static_channel_bed_loop`, `modem_data_loop`, `modem_fsk_chatter_loop`, `ship_interior_bridge_retro_loop`
- **jingle**: `system_chimes_descending`

### realistic

- **accent**: `fart_squish_splat_fart_ripper`, `ghost_wail_singing_saw`
- **signal**: `siren_us_wail`, `siren_us_yelp`, `siren_hilo`, `siren_us_phaser`, `siren_eu_two_tone`, `siren_airraid_single`, `bell_church_single`, `bell_church_toll`, `bell_hand_swung`, `bell_bike_ding_ding`, `bell_bike_rotary`, `bell_boxing`, `bell_desk`, `bell_school`, `sonar_ping_active_real`
- **foley**: `arrow_hit_wood`, `camera_click_slr_full`, `camera_click_slr_slow`, `camera_click_leaf`, `mouse_click_single`, `mouse_click_double`, `mouse_click_office`, `mouse_click_trackpad`, `keyboard_click_key`, `light_switch_soft_button`, `toggle_switch_metal_pair`, `siren_us_wail_passby`, `siren_eu_two_tone_passby`, `fireworks_shell_real`, `fireworks_finale`, `fireworks_crackle_close`
- **bed**: `city_street_busy_horns_siren`, `city_street_wet_rain`, `applause_theatre_low`, `forest_birds_day`, `forest_birds_sparse`, `forest_birds_dawn_chorus`, `forest_birds_summer_insects`, `night_woods_horned_owls`, `night_woods_tawny_owl`, `machine_hum_transformer`, `machine_hum_air_handler`, `machine_hum_server_room`, `machine_hum_generator`, `siren_distant_city`, `fireworks_display_distant`
<!-- end of presets -->
