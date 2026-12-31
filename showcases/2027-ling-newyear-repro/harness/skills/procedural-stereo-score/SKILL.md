---
name: procedural-stereo-score
description: Guide for composing a deterministic 48kHz stereo procedural soundtrack synchronized to the 46-second New Year 3D Grand Tour without external audio files.
---

# Procedural Stereo Soundtrack Composition and Loudness Balance

## Narrative Musical Progression
- Synthesize a deterministic 48kHz two-channel stereo waveform purely in TypeScript so the showcase plays seamlessly in WebAudio and exports cleanly without external copyrighted music files.
- Anchor the score in a warm, consonant pentatonic or major tonality over a gentle continuous harmonic pad so transitions across zones feel unified:
  - Indoor Study and Window Exit (0 to 9 seconds): delicate mechanical clock escapement ticks paired with an intimate music-box or celesta melody, opening up with airy shimmer as the camera glides out into the night.
  - Winter Street and Golden Bell (9 to 18 seconds): light sleigh-chime rhythm punctuated around the fourteen-and-a-half-second mark by a resonant metallic golden bell strike with wide stereo decay.
  - Jiangnan Lantern Canal and Pagoda (18 to 30 seconds): expressive plucked string phrases reminiscent of guzheng harmonics layered with subtle high-frequency crackle textures near the bridge spark fountains and serene water reflections.
  - Viaduct Express and Brand Firework (30 to 37.5 seconds): warm rhythmic rail momentum beneath soaring strings, highlighted around thirty-three to thirty-four seconds by a bright crystalline harmonic chord as the brand emblem firework blossoms overhead.
  - Midnight Ascent and 2027 Finale (37.5 to 46 seconds): deep festive firework booms and three ceremonial bronze New Year bell tolls culminating around the forty-one-second transition into 2027, resolving into a warm sustained major chord that fades smoothly to silence before the end of the buffer.

## Signal Quality and Mixing Hygiene
- Shape smooth fade-in and fade-out envelopes so playback never clicks at start or loop boundaries, create genuine left-right stereo width through gentle panning and decorrelated early reflections, and pass the master bus through a soft limiter so peak loudness sits comfortably below digital clipping with healthy integrated loudness and zero NaN or infinite samples.
