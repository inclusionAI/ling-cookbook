# Pre-Staged CC0 3D Assets, PBR Textures & HDRIs

All assets live under `public/assets/` (served at `./assets/...` at runtime) and can also be accessed via the read-only `AssetBundle` passed into your module (`assets.spawnProp(id)`, `assets.loadTexture(url, options)`, `assets.indoorEnvMap`, `assets.outdoorEnvMap`).

## 1. Normalized CC0 3D Models (`./assets/models/<id>.glb`)
Every `.glb` uses Three.js Y-up meters with its pivot grounded at bottom-center `(0, 0, 0)`:
- `alarm_clock_01` (`0.165 m` tall) — vintage brass desk alarm clock; includes transparent dial cover (`alarm_clock_01_Glass`) and three independent 3D hand submeshes (`houd_hand`, `minute_hand`, `second_hand`) pivoting around local `(0, 0.0628, *)` facing `+Z`.
- `brass_candleholders` (`0.240 m` tall) — brass tabletop candelabrum with emissive flame submeshes.
- `vintage_oil_lamp` (`0.340 m` tall) — porcelain and brass kerosene desk lamp with glass chimney.
- `tea_set_01` (`0.145 m` tall) — glazed porcelain teapot, teacups, and saucers.
- `book_encyclopedia_set_01` (`0.210 m` tall) — bound book stack for the study desk.
- `chinese_chandelier` (`0.920 m` tall) — carved wooden palace lantern for eaves and waterfront pavilions.
- `street_lamp_01` (`3.850 m` tall) — cast-iron streetlamp for the winter road and canal promenade.
- `snow_pine_tree_01` (`5.800 m` tall) — layered conifer with upper snow pillows for winter hillsides and streets.
- `plum_blossom_tree_01` (`4.500 m` tall) — gnarled winter plum tree with five-petal pink blossoms for canal banks and bridges.
- `boulder_01` (`1.450 m` tall) & `rock_07` (`1.150 m` tall) — scanned natural rock outcrops for lake shorelines, embankments, and mountain portals.

## 2. 1K Equirectangular HDRIs (`./assets/hdri/<id>.hdr`)
- `christmas_photo_studio_04_1k.hdr` — warm indoor environment lighting (`assets.indoorEnvMap`).
- `blaubeuren_night_1k.hdr` — nocturnal outdoor alpine valley lighting (`assets.outdoorEnvMap`).

## 3. Seamless 1K PBR Ground & Water Textures (`./assets/textures/<file>`)
- Cobblestone street: `cobblestone_floor_01_diff_1k.jpg`, `cobblestone_floor_01_nor_gl_1k.jpg`, `cobblestone_floor_01_rough_1k.jpg`
- Stone plaza & quays: `brick_pavement_02_diff_1k.jpg`, `brick_pavement_02_nor_gl_1k.jpg`, `brick_pavement_02_rough_1k.jpg`
- Snow ground: `snow_02_diff_1k.jpg`, `snow_02_nor_gl_1k.jpg`, `snow_02_rough_1k.jpg`
- Alpine cliff rock: `rock_face_03_diff_1k.jpg`, `rock_face_03_nor_gl_1k.jpg`, `rock_face_03_rough_1k.jpg`
- Lake ripple normal map: `waternormals.jpg`

## 4. Brand Firework Silhouette
- Visual PNG reference (viewable with `read`): `public/assets/brand/ling-logo-original.png`
- Normalized point cloud (`stride = 4`: `[nx, ny, tone, isEdge]`): `src/contracts/lingLogoPoints.ts`
