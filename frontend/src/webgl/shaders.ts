export const BACKDROP_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export const BACKDROP_FRAGMENT = /* glsl */ `
  precision highp float;

  varying vec2 vUv;

  uniform float uProgress;
  uniform float uTime;
  uniform vec2 uMouse;
  uniform float uVelocity;
  uniform vec2 uResolution;

  uniform sampler2D uTex0; // Stage 1: Whole Uncut Five-Spice Braised Beef Shank
  uniform sampler2D uTex1; // Stage 2: Sliced Braised Beef Shank + 3 Fanned Slices + Star Anise
  uniform sampler2D uTex2; // Stage 3: Plated Gourmet Ceramic Dish (Beef + Duck Necks + Chili Oil)

  uniform float uTexAspect0;
  uniform float uTexAspect1;
  uniform float uTexAspect2;

  uniform vec3 uEdgeColor0;
  uniform vec3 uEdgeColor1;
  uniform vec3 uEdgeColor2;

  uniform float uLoaded0;
  uniform float uLoaded1;
  uniform float uLoaded2;
  uniform float uIsVideo0;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p = m * p * 2.02;
      a *= 0.5;
    }
    return v;
  }

  vec2 fitImageUV(
    vec2 screenUv,
    float screenAspect,
    float texAspect,
    float scale,
    vec2 offset,
    float rot
  ) {
    vec2 p = screenUv - vec2(0.5, 0.5) - offset;

    if (screenAspect > texAspect) {
      p.x *= screenAspect / texAspect;
    } else {
      p.y *= texAspect / screenAspect;
    }

    float cs = cos(rot);
    float sn = sin(rot);
    p = mat2(cs, -sn, sn, cs) * p;

    p /= scale;
    return p + vec2(0.5, 0.5);
  }

  vec4 sampleCulinaryPlate(
    sampler2D tex,
    vec2 uv,
    vec3 edgeColor,
    float loaded,
    vec2 subjectCenter
  ) {
    if (loaded < 0.5) return vec4(0.0);

    vec2 clamped = clamp(uv, 0.0, 1.0);
    float edgeDistX = min(uv.x, 1.0 - uv.x);
    float edgeDistY = min(uv.y, 1.0 - uv.y);
    float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
    float borderMask = smoothstep(0.0, 0.10, min(edgeDistX, edgeDistY)) * inside;

    vec3 col = texture2D(tex, clamped).rgb;
    float colorDist = length(col - edgeColor);
    float matteMask = smoothstep(0.014, 0.064, colorDist);

    float subDist = length((uv - subjectCenter) * vec2(1.12, 1.22));
    float coreProtect = 1.0 - smoothstep(0.18, 0.44, subDist);
    float alpha = borderMask * mix(matteMask, 1.0, coreProtect * 0.72);

    return vec4(col, alpha);
  }

  // Real-time studio cyclorama keyer for user's 360-degree levitating braised beef video
  vec4 sampleVideoBeef(sampler2D tex, vec2 uv, float loaded) {
    if (loaded < 0.5) return vec4(0.0);
    // Clip cleanly above the video's bottom floor shadow (uv.y < 0.23 in GLSL Y-up) and inside frame
    float inside = step(0.02, uv.x) * step(uv.x, 0.98) * step(0.24, uv.y) * step(uv.y, 0.84);
    if (inside < 0.5) return vec4(0.0);

    vec3 col = texture2D(tex, clamp(uv, 0.0, 1.0)).rgb;
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    float warmth = col.r - col.b;

    // Bright neutral grey/white studio backdrop has high luma (> 0.62) and near-zero warmth (< 0.03);
    // Real dark soy-braised beef has low-mid luma and strong warm brown pigment
    float darkMask = 1.0 - smoothstep(0.47, 0.64, luma);
    float warmMask = smoothstep(0.032, 0.082, warmth) * (1.0 - smoothstep(0.68, 0.80, luma));
    float alpha = clamp(max(darkMask, warmMask), 0.0, 1.0);

    float edgeX = smoothstep(0.02, 0.08, min(uv.x, 1.0 - uv.x));
    float edgeY = smoothstep(0.24, 0.30, uv.y) * smoothstep(0.84, 0.78, uv.y);
    alpha *= edgeX * edgeY;

    // Subtle defringe on outer anti-aliased edge against bright studio wall
    vec3 cleanCol = mix(col * 0.88, col, smoothstep(0.18, 0.86, alpha));
    return vec4(cleanCol, alpha);
  }

  void main() {
    vec2 uv = vUv;
    float screenAspect = uResolution.x / max(uResolution.y, 1.0);
    float p = clamp(uProgress, 0.0, 1.0);

    // Seamless editorial studio backdrop ramp:
    // Stage 1: Warm oatmeal (#DBD1C5) -> Stage 2: Rich spice taupe -> Stage 3: Warm studio stone (#BEB9B2)
    vec3 c0 = uEdgeColor0;
    vec3 c1 = mix(uEdgeColor1 * vec3(0.92, 0.88, 0.85), vec3(0.74, 0.67, 0.62), 0.38);
    vec3 c2 = uEdgeColor2;

    vec3 baseCol;
    if (p < 0.52) {
      baseCol = mix(c0, c1, smoothstep(0.14, 0.44, p));
    } else {
      baseCol = mix(c1, c2, smoothstep(0.58, 0.80, p));
    }

    vec2 focal = vec2(0.65 + uMouse.x * 0.025, 0.50 + uMouse.y * 0.02);
    float fDist = length((uv - focal) * vec2(1.1, 1.3));
    vec3 bg = mix(baseCol * 1.022, baseCol * 0.948, smoothstep(0.0, 1.12, fDist));

    // Gentle levitation & 2.5D pointer parallax
    float bobY = sin(uTime * 0.85) * 0.008;
    float bobX = cos(uTime * 0.52) * 0.004;
    vec2 parallax = uMouse * 0.017;

    float desktopMix = smoothstep(0.75, 1.15, screenAspect);
    float shiftX = mix(-0.14, 0.02, desktopMix);

    // Transition windows (0.00 frosted -> 0.14 crystal clear whole -> 0.48 sliced -> 0.80 plated):
    //   0.00 - 0.24 : Stage 1 — Pure WHOLE uncut braised beef (frosted glass clears 0.01->0.13, crystal clear 0.14->0.24)
    //   0.24 - 0.48 : Slice Open — Transitions cleanly into sliced braised beef + marbled tendon slices
    //   0.48 - 0.58 : Stage 2 — Pure SLICED braised beef + marbled tendon slices + star anise
    //   0.58 - 0.80 : Plate Settle — Smooth organic transition into matte white ceramic platter
    //   0.80 - 1.00 : Stage 3 — Pure PLATED braised beef, duck necks & red chili oil dipping bowl (0% ghosting)
    float sliceOpen = smoothstep(0.24, 0.48, p);
    float trans12 = sin(clamp((p - 0.24) / 0.24, 0.0, 1.0) * 3.14159265);

    float toPlatter = smoothstep(0.58, 0.80, p);
    float trans23 = sin(clamp((p - 0.58) / 0.22, 0.0, 1.0) * 3.14159265);

    float n = fbm(uv * 3.6 + vec2(uTime * 0.07, -p * 1.3));
    float velWarp = clamp(abs(uVelocity) * 1.3, 0.0, 0.028);

    // Stage 2 sliced beef uses its own native 16:9 aspect ratio (uTexAspect1), never the portrait video aspect (uTexAspect0)!
    float shankScale = 1.02 + sliceOpen * 0.03 + toPlatter * 0.08;
    vec2 shankOffset = vec2(shiftX + 0.04 + bobX, bobY) - parallax;
    float shankRot = -sliceOpen * 0.015 + toPlatter * 0.05;

    vec2 uvSliced = fitImageUV(
      uv + vec2(n - 0.5) * (trans23 * 0.024 + velWarp * 0.10),
      screenAspect,
      uTexAspect1,
      shankScale,
      shankOffset,
      shankRot
    );

    // Subtle physical slice slide-out displacement on the lower-left slice zone during Stage 1 -> 2
    float diag = (uvSliced.x - 0.68) * 0.85 + (uvSliced.y - 0.52) * 0.52;
    float sliceZoneMask = smoothstep(0.04, -0.14, diag);
    vec2 sliceSlideOffset = vec2(0.055, 0.042) * (1.0 - sliceOpen) * sliceZoneMask;

    vec4 sWhole;
    float videoShadow = 0.0;
    if (uIsVideo0 > 0.5) {
      // Position portrait 360-degree rotating beef video cleanly on the right-center of the hero
      vec2 videoOffset = vec2(mix(0.02, 0.19, desktopMix) + bobX, -0.02 + bobY) - parallax;
      float videoScale = mix(0.88, 1.02, desktopMix) + sliceOpen * 0.08;
      vec2 uvVideo = fitImageUV(
        uv + vec2(n - 0.5) * (velWarp * 0.08),
        screenAspect,
        uTexAspect0,
        videoScale,
        videoOffset,
        0.0
      );
      sWhole = sampleVideoBeef(uTex0, uvVideo, uLoaded0);

      // Soft studio grounding shadow floating directly beneath the levitating rotating beef
      vec2 shCenter = vec2(mix(0.52, 0.69, desktopMix) + bobX * 0.5 - parallax.x * 0.6, 0.25 + bobY * 0.3);
      vec2 shDelta = (uv - shCenter) * vec2(screenAspect * 1.15, 5.2);
      videoShadow = exp(-dot(shDelta, shDelta) * 5.8) * 0.15 * uLoaded0;
    } else {
      vec2 uvWholeStatic = fitImageUV(
        uv + vec2(n - 0.5) * (velWarp * 0.10),
        screenAspect,
        uTexAspect0,
        shankScale,
        shankOffset,
        shankRot
      );
      sWhole = sampleCulinaryPlate(uTex0, uvWholeStatic, uEdgeColor0, uLoaded0, vec2(0.68, 0.53));
    }
    vec4 sSliced = sampleCulinaryPlate(uTex1, uvSliced + sliceSlideOffset, uEdgeColor1, uLoaded1, vec2(0.65, 0.50));

    // Directional diagonal slice-reveal wipe moving from rear cut face outward to the front slices
    float wipePos = mix(0.12, -0.38, sliceOpen);
    float wipeReveal = smoothstep(wipePos - 0.12, wipePos + 0.08, diag);
    float sliceBlend = clamp(mix(sliceOpen, sliceOpen * (0.35 + 0.65 * wipeReveal), sliceZoneMask), 0.0, 1.0);
    sliceBlend = mix(0.0, 1.0, smoothstep(0.02, 0.96, sliceBlend));

    vec3 bgWithShadow = bg * (1.0 - videoShadow);
    vec3 layerWhole = mix(bgWithShadow, sWhole.rgb, sWhole.a);
    vec3 layerSliced = mix(bg, sSliced.rgb, sSliced.a);
    vec3 beefStage = mix(layerWhole, layerSliced, sliceBlend);

    // Subtle warm golden knife-gleam ribbon passing cleanly along the diagonal cut plane during Stage 1 -> 2
    float cutLineDist = abs(diag - mix(0.06, -0.10, sliceOpen));
    float gleam = exp(-cutLineDist * 38.0) * trans12 * smoothstep(0.28, 0.04, length((uvSliced - vec2(0.64, 0.48)) * vec2(1.2, 1.1)));
    beefStage += vec3(1.0, 0.93, 0.78) * gleam * 0.34;

    // Stage 3: Gourmet Ceramic Platter (Fanned Beef + Duck Necks + Chili Oil Bowl)
    vec2 platterCenter = vec2(0.66 + shiftX * 0.5 - parallax.x * 0.7, 0.50 + bobY - parallax.y * 0.7);
    vec2 cDelta = uv - platterCenter;
    float cDist = length(cDelta * vec2(screenAspect, 1.0));
    float swirl = trans23 * 0.24 * exp(-cDist * 2.2);
    float sc = cos(swirl);
    float ss = sin(swirl);
    vec2 swirledUv = platterCenter + mat2(sc, -ss, ss, sc) * cDelta;

    float platterScale = 1.04 + (1.0 - toPlatter) * 0.12 + sin(uTime * 0.7) * 0.006;
    vec2 platterOffset = vec2(shiftX + bobX * 0.6, bobY * 0.7) - parallax * 0.85;

    vec2 uvPlatter = fitImageUV(
      swirledUv,
      screenAspect,
      uTexAspect2,
      platterScale,
      platterOffset,
      (1.0 - toPlatter) * 0.09
    );
    vec4 sPlatter = sampleCulinaryPlate(uTex2, uvPlatter, uEdgeColor2, uLoaded2, vec2(0.65, 0.49));
    vec3 layerPlatter = mix(bg, sPlatter.rgb, sPlatter.a);

    // Smooth organic transition from Sliced Beef -> Plated Ceramic Dish
    float plateMix = clamp(toPlatter + (n - 0.5) * 0.18 * trans23, 0.0, 1.0);
    vec3 color = mix(beefStage, layerPlatter, plateMix);

    // Subtle warm golden braising rim during Stage 2 sliced showcase (kept ultra-clean, zero haze)
    float stage2Peak = sin(clamp((p - 0.26) / 0.50, 0.0, 1.0) * 3.14159265);
    float glowDist = length((uv - vec2(0.65 - parallax.x * 0.8, 0.50 - parallax.y * 0.8)) * vec2(screenAspect, 1.0));
    color += vec3(0.95, 0.72, 0.42) * exp(-glowDist * 3.6) * stage2Peak * 0.04;

    // Minimal clean studio vignette & ultra-subtle film texture (crystal-clear sharpness!)
    float vig = smoothstep(0.68, 1.48, length((uv - vec2(0.5)) * vec2(1.08, 1.18)));
    color *= 1.0 - vig * 0.025;
    float grain = (hash21(uv * uResolution + fract(uTime) * 97.0) - 0.5) * 0.003;
    color += grain;

    gl_FragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
  }
`;

export const PARTICLE_VERTEX = /* glsl */ `
  attribute float aSize;
  attribute float aKind;
  attribute float aSeed;
  attribute vec3 aVelocity;

  uniform float uTime;
  uniform float uProgress;
  uniform vec2 uMouse;
  uniform float uPixelRatio;

  varying float vKind;
  varying float vAlpha;

  void main() {
    float p = clamp(uProgress, 0.0, 1.0);
    vKind = aKind;

    vec3 pos = position;

    if (aKind < 0.5) {
      float drift = smoothstep(0.08, 0.72, p);
      pos += aVelocity * drift * 0.95;
      pos.x += sin(uTime * 0.65 + aSeed * 19.0) * 0.045;
      pos.y += cos(uTime * 0.55 + aSeed * 13.0) * 0.04;
      float midBoost = sin(clamp((p - 0.10) / 0.75, 0.0, 1.0) * 3.14159265);
      vAlpha = (0.12 + midBoost * 0.34) * (0.45 + 0.4 * sin(aSeed * 31.0));
    } else {
      float flow = smoothstep(0.06, 0.85, p);
      pos += aVelocity * flow * 0.85;
      pos.y += mod(uTime * (0.04 + aSeed * 0.06) + aSeed, 1.2) - 0.6;
      pos.x += sin(uTime * 0.5 + aSeed * 25.0) * 0.05;
      float twinkle = 0.65 + 0.35 * sin(uTime * (1.8 + aSeed * 2.4) + aSeed * 40.0);
      vAlpha = (0.22 + sin(p * 3.14159265) * 0.30) * twinkle;
    }

    pos.x += uMouse.x * (0.06 + aSeed * 0.06);
    pos.y += uMouse.y * (0.05 + aSeed * 0.05);

    vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * mvPos;

    float distScale = 1.0 / max(-mvPos.z, 1.0);
    gl_PointSize = aSize * uPixelRatio * distScale * 15.0 * (0.65 + 0.55 * vAlpha);
  }
`;

export const PARTICLE_FRAGMENT = /* glsl */ `
  precision highp float;

  varying float vKind;
  varying float vAlpha;

  void main() {
    if (vAlpha < 0.01) discard;
    vec2 cxy = 2.0 * gl_PointCoord - 1.0;
    float r = dot(cxy, cxy);
    if (r > 1.0) discard;

    float soft = pow(1.0 - r, vKind < 0.5 ? 1.7 : 2.3);
    vec3 roastedSpice = vec3(0.32, 0.17, 0.10);
    vec3 goldenAmber  = mix(vec3(0.88, 0.52, 0.24), vec3(1.0, 0.94, 0.74), smoothstep(0.0, 0.65, 1.0 - r));

    gl_FragColor = vec4(mix(roastedSpice, goldenAmber, vKind), vAlpha * soft);
  }
`;
