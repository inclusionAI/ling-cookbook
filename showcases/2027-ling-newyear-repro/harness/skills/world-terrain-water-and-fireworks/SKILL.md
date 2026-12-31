---
name: world-terrain-water-and-fireworks
description: Guide for designing a continuous snow-mountain lake valley terrain, nocturnal post-processing with ambient occlusion, softly rippled moonlit lake reflections, and festive New Year fireworks.
---

# Alpine Lake Valley, Nocturnal Atmosphere, Rippled Water, and New Year Fireworks

## Valley Topography and Physically Based Terrain
- Export a deterministic continuous height query function alongside the terrain mesh so downstream village and water-town builders can ground roads, foundations, piers, and tunnel portals accurately on the same landscape.
- Shape the central lake basin deep enough below water level for stone bridges and viaduct piers, form irregular coves and rocky headlands along the far and side banks so the shoreline never looks like a compass-drawn circle, slope a walkable elevated bluff on the southwest for the opening study and winter street descending gently toward the south waterside terrace and east pagoda peninsula, and raise surrounding alpine snow peaks beyond the outer viaduct arc.
- Shade the valley terrain with physically based snow and alpine rock textures from the workspace texture pack. Blend cliff rock across steep mountain faces using multi-axis world-space projection so steep slopes show crisp rock strata rather than vertically stretched stripes, and keep nocturnal moonlight balanced so glowing sky lanterns and fireworks stand out clearly against the peaks.

## Seamless Night Sky, Full Moon, and Dreamy Lake Reflections
- Render a seamless panoramic night sky dome with stars and subtle aurora curtains free of polar or azimuthal UV seams, accompanied by a luminous full moon over the northern mountains whose soft atmospheric halo stays concentric with the moon disc itself (without any separate offset glow patch elsewhere in the sky).
- Build a dreamy, softly rippled lake surface at water level rather than a harsh perfect mirror. Perturb planar reflections with continuous multi-directional wave normals from the water normal map, modulate reflectivity gently by viewing angle into a soft midrange intensity, roll off harsh bright particle highlights in the reflection so water shimmers without white blotches, and scatter snow-dusted coastal boulders right along the water's edge.

## Post-Processing Hygiene
- Combine soft directional moonlight shadows, screen-space ambient occlusion, restrained high-threshold bloom, and subtle close-range glossy tabletop reflections.
- Ensure opaque terrain and architecture remain visible inside the ambient-occlusion depth and normal pass while excluding sky domes, water reflectors, particle points, sprites, and translucent glass—avoid hiding parent scene groups that contain the terrain mesh, which would cause buried foundations to cast ghost outlines through snow hills. Limit any screen-space reflection blend to close indoor tabletop range so distant matte snow slopes never mirror buildings above them.

## Celebratory Fireworks and Year Transition
- Choreograph deterministic multi-layered fireworks across the final third of the tour, including a tilted three-dimensional burst shaped from the pre-staged brand silhouette point cloud during the viaduct train sequence and an echo in the finale.
- Stage a bold particle numeral transformation from 2026 into 2027 high in the night sky well above the northern viaduct horizon so that from the elevated finale viewpoint the digits read against the dark night sky above the mountain-and-bridge silhouette rather than sitting down inside the lake basin, and keep 3 to 5 staggered multi-layered golden, violet-blue, and silver-white firework shells actively blooming in the sky around it right through the final seconds of the tour.
