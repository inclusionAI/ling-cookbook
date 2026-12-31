---
name: smooth-one-shot-camera-direction
description: Guide for directing a continuous, acceleration-smooth 46-second single-take 3D camera tour with a starlight orb guide and subtle foreground parallax snow.
---

# Continuous Single-Take Camera Direction and Motion Smoothness

## Continuous Acceleration-Smooth Motion at 60fps
- A 46-second continuous long take feels cinematic only when camera position, aim point, field of view, and gentle turn banking evolve with continuous velocity and acceleration across every waypoint.
- Avoid naive uniform-index spline lookups across unevenly spaced timestamps or per-segment ease-in/ease-out stops, which create sudden speed snaps and angular jerk at keyframe boundaries. Instead, parameterize tracks strictly by real time in seconds and apply smooth temporal filtering across position, look target, field of view, and banking roll so 60fps playback registers zero abrupt acceleration spikes and settles cleanly into a calm ending hold.

## Narrative Journey Across the Six Acts
- Opening Study Close-Up (first four to five seconds): begin close to the warm candle-lit wooden desk framing the glowing 2026 centerpiece, synchronized tabletop alarm clock, porcelain tea set, and open window beyond.
- Window Glide (around five to nine seconds): tilt and glide smoothly straight through the center of the unobstructed window opening out into the winter night, revealing the clock tower, cobblestone street, and distant illuminated pagoda.
- Aurora Winter Street (around nine to eighteen seconds): sweep smoothly down the cobblestone street above road level, passing right beside the visibly swinging roadside golden bell around the mid-fourteen-second mark before arriving at the open waterside terrace.
- Jiangnan Canal and Leifeng Pagoda (around eighteen to thirty seconds): skim low over the lantern-lit canal through the central arch of the main stone bridge, arc smoothly around the five-story octagonal pagoda without backtracking, and pivot near thirty seconds to compose both the full moon in the sky and its rippled reflection on the lake surface.
- Viaduct Train and Brand Firework (around thirty to thirty-seven seconds): fly in an aerial three-quarter pursuit alongside the steam-trailing festive train crossing the curved stone viaduct while framing the full three-dimensional brand emblem firework blooming in the sky above.
- Ascent and 2027 Valley Panorama (final nine seconds): pull up and back smoothly—distributing the pullback evenly so camera travel speed stays gentle—into a wide south-lake overlook as 2026 transforms into 2027 amid staggered multi-layered fireworks, framing the warm study cabin complex on the left bluff, the Three Pools and 2027 reflection in the center, the five-story pagoda on the right shore, and the viaduct entering mountain tunnel portals at both ends.

## Luminous Starlight Guide and Foreground Parallax Snow
- Lead the viewer's eye with a compact, soft-edged starlight orb and gentle trailing ribbon—strictly an abstract light presence with no fairy wings or humanoid figure. As the orb exits the study window, route it low toward the lower-right window corner so it never overlaps or obscures the outdoor clock tower dial, and let it fade quietly away as the finale panorama settles.
- Add a sparse layer of slightly larger, soft-edged translucent snowflakes drifting through the air corridor on either side of the moving camera to create natural depth parallax during outdoor flight, easing their opacity down gently once the camera comes to rest on the 2027 ending tableau.
