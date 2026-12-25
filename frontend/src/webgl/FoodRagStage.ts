import * as THREE from 'three';
import {
  BACKDROP_FRAGMENT,
  BACKDROP_VERTEX,
  PARTICLE_FRAGMENT,
  PARTICLE_VERTEX,
} from './shaders';

const STAGE1_VIDEO_PATH = '/assets/stage1_whole_beef.mp4?v=1';

const CULINARY_KEYFRAMES = [
  { key: '0', path: '/assets/stage1_whole_beef.jpg?v=6', fallback: '#dbd1c5' },
  { key: '1', path: '/assets/stage2_sliced_beef.jpg?v=6', fallback: '#dbd1c5' },
  { key: '2', path: '/assets/stage3_platter.jpg?v=6', fallback: '#beb9b2' },
] as const;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-4)));
  return t * t * (3 - 2 * t);
}

function createSolidTexture(color: THREE.Color): THREE.DataTexture {
  const data = new Uint8Array([
    Math.round(color.r * 255),
    Math.round(color.g * 255),
    Math.round(color.b * 255),
    255,
  ]);
  const tex = new THREE.DataTexture(data, 1, 1);
  tex.needsUpdate = true;
  return tex;
}

function sampleCornerEdgeColor(image: HTMLImageElement, fallback: THREE.Color): THREE.Color {
  try {
    const sampleCanvas = document.createElement('canvas');
    const size = 32;
    sampleCanvas.width = size;
    sampleCanvas.height = size;
    const ctx = sampleCanvas.getContext('2d');
    if (!ctx) return fallback;

    ctx.drawImage(image, 0, 0, size, size);
    const points = [
      [1, 1],
      [2, 4],
      [1, size - 2],
      [3, Math.floor(size * 0.5)],
      [size - 2, 1],
      [size - 2, size - 2],
    ];

    let r = 0;
    let g = 0;
    let b = 0;
    for (const [x, y] of points) {
      const pixel = ctx.getImageData(x, y, 1, 1).data;
      r += pixel[0];
      g += pixel[1];
      b += pixel[2];
    }
    const n = points.length;
    return new THREE.Color(r / (n * 255), g / (n * 255), b / (n * 255));
  } catch {
    return fallback;
  }
}

export class FoodRagStage {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private backdropMaterial: THREE.ShaderMaterial | null = null;
  private particleMaterial: THREE.ShaderMaterial | null = null;
  private textures: THREE.Texture[] = [];
  private stage1Video: HTMLVideoElement | null = null;
  private stage1VideoReady = false;
  private isHeroVisible = true;

  // Graceful 2D Canvas fallback when WebGL/GPU is unavailable (e.g. headless or low-GPU classroom PCs)
  private ctx2d: CanvasRenderingContext2D | null = null;
  private fallbackImages: Array<HTMLImageElement | null> = [null, null, null];
  private key2dCanvas: HTMLCanvasElement | null = null;
  private key2dCtx: CanvasRenderingContext2D | null = null;

  private width = window.innerWidth;
  private height = window.innerHeight;
  private disposed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;

    // Probe WebGL silently first so environments without GPU/WebGL fall back with zero console errors
    let gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
    try {
      const attrs: WebGLContextAttributes = {
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      };
      gl =
        (canvas.getContext('webgl2', attrs) as WebGL2RenderingContext | null) ||
        (canvas.getContext('webgl', attrs) as WebGLRenderingContext | null);
    } catch {
      gl = null;
    }

    if (gl) {
      try {
        this.initWebGL(canvas, gl);
        return;
      } catch {
        this.renderer = null;
      }
    }

    this.initFallback2D(canvas);
  }

  private initWebGL(
    canvas: HTMLCanvasElement,
    context: WebGLRenderingContext | WebGL2RenderingContext,
  ): void {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      context,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(this.width, this.height, false);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, this.width / Math.max(this.height, 1), 0.1, 30);
    this.camera.position.set(0, 0, 4.6);

    const fb0 = new THREE.Color(CULINARY_KEYFRAMES[0].fallback);
    const fb1 = new THREE.Color(CULINARY_KEYFRAMES[1].fallback);
    const fb2 = new THREE.Color(CULINARY_KEYFRAMES[2].fallback);

    this.backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: BACKDROP_VERTEX,
      fragmentShader: BACKDROP_FRAGMENT,
      depthWrite: false,
      depthTest: false,
      uniforms: {
        uProgress: { value: 0 },
        uTime: { value: 0 },
        uMouse: { value: new THREE.Vector2(0, 0) },
        uVelocity: { value: 0 },
        uResolution: { value: new THREE.Vector2(this.width, this.height) },
        uTex0: { value: createSolidTexture(fb0) },
        uTex1: { value: createSolidTexture(fb1) },
        uTex2: { value: createSolidTexture(fb2) },
        uTexAspect0: { value: 16 / 9 },
        uTexAspect1: { value: 16 / 9 },
        uTexAspect2: { value: 16 / 9 },
        uEdgeColor0: { value: fb0.clone() },
        uEdgeColor1: { value: fb1.clone() },
        uEdgeColor2: { value: fb2.clone() },
        uLoaded0: { value: 0 },
        uLoaded1: { value: 0 },
        uLoaded2: { value: 0 },
        uIsVideo0: { value: 0 },
      },
    });

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.backdropMaterial);
    quad.frustumCulled = false;
    quad.renderOrder = -10;
    this.scene.add(quad);

    const { points, material } = this.createSpiceParticles();
    this.particleMaterial = material;
    this.scene.add(points);

    this.loadCulinaryKeyframes();
    this.initStage1Video();
  }

  private initStage1Video(): void {
    try {
      const video = document.createElement('video');
      video.src = STAGE1_VIDEO_PATH;
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.autoplay = true;
      video.preload = 'auto';
      video.playbackRate = 0.85;
      video.setAttribute('muted', '');
      video.setAttribute('playsinline', '');
      this.stage1Video = video;

      const onReady = () => {
        if (this.disposed || this.stage1VideoReady || !video.videoWidth || !video.videoHeight) return;
        this.stage1VideoReady = true;
        if (this.isHeroVisible) {
          video.play().catch(() => {});
        }
        if (this.backdropMaterial) {
          const vtex = new THREE.VideoTexture(video);
          vtex.colorSpace = THREE.NoColorSpace;
          vtex.minFilter = THREE.LinearFilter;
          vtex.magFilter = THREE.LinearFilter;
          vtex.wrapS = THREE.ClampToEdgeWrapping;
          vtex.wrapT = THREE.ClampToEdgeWrapping;
          this.textures.push(vtex);

          this.backdropMaterial.uniforms.uTex0.value = vtex;
          this.backdropMaterial.uniforms.uTexAspect0.value = video.videoWidth / video.videoHeight;
          this.backdropMaterial.uniforms.uIsVideo0.value = 1;
          this.backdropMaterial.uniforms.uLoaded0.value = 1;
        }
      };

      video.addEventListener('loadeddata', onReady, { once: true });
      video.addEventListener('canplay', onReady, { once: true });
      video.load();
      video.play().catch(() => {});
    } catch {
      // Keep static Stage 1 image fallback gracefully
    }
  }

  public setVisible(visible: boolean): void {
    this.isHeroVisible = visible;
    const v = this.stage1Video;
    if (!v || !this.stage1VideoReady) return;
    if (visible) {
      v.play().catch(() => {});
    } else if (!v.paused) {
      v.pause();
    }
  }

  private initFallback2D(canvas: HTMLCanvasElement): void {
    this.ctx2d = canvas.getContext('2d');
    this.resizeFallback2D();
    CULINARY_KEYFRAMES.forEach(({ path }, idx) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        if (!this.disposed) this.fallbackImages[idx] = img;
      };
      img.src = path;
    });
    this.initStage1Video();
  }

  private resizeFallback2D(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(1, Math.round(this.width * dpr));
    this.canvas.height = Math.max(1, Math.round(this.height * dpr));
  }

  private drawCoverImage(
    ctx: CanvasRenderingContext2D,
    img: HTMLImageElement,
    w: number,
    h: number,
    alpha: number,
    scale: number,
    offsetX: number,
    offsetY: number,
  ): void {
    if (alpha <= 0.002) return;
    const imgAspect = img.naturalWidth / Math.max(img.naturalHeight, 1);
    const canvasAspect = w / Math.max(h, 1);
    let drawW: number;
    let drawH: number;
    if (canvasAspect > imgAspect) {
      drawW = w * scale;
      drawH = drawW / imgAspect;
    } else {
      drawH = h * scale;
      drawW = drawH * imgAspect;
    }
    const x = (w - drawW) * 0.5 + offsetX * w;
    const y = (h - drawH) * 0.5 + offsetY * h;
    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.drawImage(img, x, y, drawW, drawH);
    ctx.restore();
  }

  private renderFallback2D(p: number, time: number, mouseX: number, mouseY: number): void {
    const ctx = this.ctx2d;
    if (!ctx) return;

    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.fillStyle = p > 0.65 ? '#beb9b2' : '#dbd1c5';
    ctx.fillRect(0, 0, w, h);

    const sliceOpen = smoothstep(0.24, 0.48, p);
    const toPlatter = smoothstep(0.58, 0.80, p);

    const bobY = Math.sin(time * 0.85) * 0.006;
    const shiftX = -mouseX * 0.012;
    const shiftY = mouseY * 0.012 + bobY;

    const img0 = this.fallbackImages[0];
    const img1 = this.fallbackImages[1];
    const img2 = this.fallbackImages[2];

    const wWhole = (1 - sliceOpen) * (1 - toPlatter);
    const wSliced = sliceOpen * (1 - toPlatter);
    const wPlatter = toPlatter;

    if (wWhole > 0.002 && this.stage1Video && this.stage1VideoReady && this.stage1Video.readyState >= 2) {
      this.drawKeyedVideo2D(ctx, this.stage1Video, w, h, wWhole, shiftX, shiftY);
    } else if (img0) {
      this.drawCoverImage(ctx, img0, w, h, wWhole, 1.04, shiftX, shiftY);
    }
    if (img1) this.drawCoverImage(ctx, img1, w, h, wSliced, 1.06, shiftX, shiftY);
    if (img2) this.drawCoverImage(ctx, img2, w, h, wPlatter, 1.04, shiftX * 0.8, shiftY * 0.8);
  }

  private drawKeyedVideo2D(
    ctx: CanvasRenderingContext2D,
    video: HTMLVideoElement,
    w: number,
    h: number,
    alpha: number,
    shiftX: number,
    shiftY: number,
  ): void {
    const kw = 280;
    const kh = Math.max(1, Math.round((kw * video.videoHeight) / Math.max(video.videoWidth, 1)));
    if (!this.key2dCanvas) {
      this.key2dCanvas = document.createElement('canvas');
      this.key2dCtx = this.key2dCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (this.key2dCanvas.width !== kw || this.key2dCanvas.height !== kh) {
      this.key2dCanvas.width = kw;
      this.key2dCanvas.height = kh;
    }
    const kctx = this.key2dCtx;
    if (!kctx) return;

    kctx.drawImage(video, 0, 0, kw, kh);
    const frame = kctx.getImageData(0, 0, kw, kh);
    const d = frame.data;
    const yCut = Math.floor(kh * 0.76);
    for (let y = 0; y < kh; y++) {
      const rowOff = y * kw * 4;
      for (let x = 0; x < kw; x++) {
        const i = rowOff + x * 4;
        if (y >= yCut) {
          d[i + 3] = 0;
          continue;
        }
        const r = d[i] / 255;
        const g = d[i + 1] / 255;
        const b = d[i + 2] / 255;
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        const warmth = r - b;
        const darkMask = 1 - smoothstep(0.47, 0.64, luma);
        const warmMask = smoothstep(0.032, 0.082, warmth) * (1 - smoothstep(0.68, 0.80, luma));
        const a = Math.max(0, Math.min(1, Math.max(darkMask, warmMask)));
        d[i + 3] = Math.round(a * 255);
      }
    }
    kctx.putImageData(frame, 0, 0);

    // Draw soft studio shadow under floating beef
    const cx = w * (w > h ? 0.69 : 0.52) + shiftX * w * 0.5;
    const cy = h * 0.52 + shiftY * h;
    ctx.save();
    ctx.globalAlpha = alpha * 0.16;
    const shR = Math.min(w, h) * 0.22;
    const grad = ctx.createRadialGradient(cx, h * 0.74, shR * 0.08, cx, h * 0.74, shR);
    grad.addColorStop(0, 'rgba(38, 26, 18, 1)');
    grad.addColorStop(1, 'rgba(38, 26, 18, 0)');
    ctx.fillStyle = grad;
    ctx.save();
    ctx.translate(cx, h * 0.74);
    ctx.scale(1.2, 0.24);
    ctx.beginPath();
    ctx.arc(0, 0, shR, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Draw keyed rotating beef cleanly centered on right half
    const drawH = h * 0.96;
    const drawW = (drawH * kw) / kh;
    ctx.globalAlpha = alpha;
    ctx.drawImage(this.key2dCanvas, cx - drawW * 0.5, cy - drawH * 0.5, drawW, drawH);
    ctx.restore();
  }

  private createSpiceParticles(): { points: THREE.Points; material: THREE.ShaderMaterial } {
    const spiceCount = 300;
    const amberCount = 480;
    const total = spiceCount + amberCount;

    const positions = new Float32Array(total * 3);
    const velocities = new Float32Array(total * 3);
    const sizes = new Float32Array(total);
    const kinds = new Float32Array(total);
    const seeds = new Float32Array(total);

    let s = 7331;
    const rand = () => {
      s = (s * 16807) % 2147483647;
      return (s - 1) / 2147483646;
    };

    for (let i = 0; i < total; i++) {
      const i3 = i * 3;
      const isAmber = i >= spiceCount;
      seeds[i] = rand();
      kinds[i] = isAmber ? 1.0 : 0.0;

      const theta = rand() * Math.PI * 2;
      const radius = 0.25 + rand() * 0.95;
      positions[i3 + 0] = 0.72 + Math.cos(theta) * radius * 0.85;
      positions[i3 + 1] = -0.05 + Math.sin(theta) * radius * 0.85;
      positions[i3 + 2] = -0.35 + rand() * 0.85;

      velocities[i3 + 0] = (rand() - 0.45) * 0.55;
      velocities[i3 + 1] = 0.12 + (rand() - 0.35) * 0.55;
      velocities[i3 + 2] = (rand() - 0.5) * 0.55;

      sizes[i] = isAmber ? 0.75 + rand() * 1.45 : 0.65 + rand() * 1.1;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('aVelocity', new THREE.BufferAttribute(velocities, 3));
    geometry.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geometry.setAttribute('aKind', new THREE.BufferAttribute(kinds, 1));
    geometry.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));

    const material = new THREE.ShaderMaterial({
      vertexShader: PARTICLE_VERTEX,
      fragmentShader: PARTICLE_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uTime: { value: 0 },
        uProgress: { value: 0 },
        uMouse: { value: new THREE.Vector2(0, 0) },
        uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      },
    });

    const points = new THREE.Points(geometry, material);
    points.renderOrder = 3;
    return { points, material };
  }

  private loadCulinaryKeyframes(): void {
    const loader = new THREE.TextureLoader();

    CULINARY_KEYFRAMES.forEach(({ key, path, fallback }) => {
      const fbColor = new THREE.Color(fallback);
      loader.load(
        path,
        (tex) => {
          if (this.disposed || !this.backdropMaterial) {
            tex.dispose();
            return;
          }
          tex.colorSpace = THREE.NoColorSpace;
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.wrapS = THREE.ClampToEdgeWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.needsUpdate = true;
          this.textures.push(tex);

          const img = tex.image as HTMLImageElement;
          const aspect = img.naturalWidth && img.naturalHeight ? img.naturalWidth / img.naturalHeight : 16 / 9;
          const edgeColor = sampleCornerEdgeColor(img, fbColor);

          if (key === '0' && this.stage1VideoReady) {
            return;
          }
          this.backdropMaterial.uniforms[`uTex${key}`].value = tex;
          this.backdropMaterial.uniforms[`uTexAspect${key}`].value = aspect;
          this.backdropMaterial.uniforms[`uEdgeColor${key}`].value.copy(edgeColor);
          this.backdropMaterial.uniforms[`uLoaded${key}`].value = 1;
        },
        undefined,
        () => {
          // Keep solid studio backdrop gracefully if an asset fails
        },
      );
    });
  }

  public update(progress: number, time: number, mouseX: number, mouseY: number, velocity: number): void {
    if (this.disposed) return;

    const p = Math.max(0, Math.min(1, progress));

    if (this.renderer && this.scene && this.camera && this.backdropMaterial && this.particleMaterial) {
      this.backdropMaterial.uniforms.uProgress.value = p;
      this.backdropMaterial.uniforms.uTime.value = time;
      this.backdropMaterial.uniforms.uMouse.value.set(mouseX, mouseY);
      this.backdropMaterial.uniforms.uVelocity.value = velocity;

      this.particleMaterial.uniforms.uProgress.value = p;
      this.particleMaterial.uniforms.uTime.value = time;
      this.particleMaterial.uniforms.uMouse.value.set(mouseX, mouseY);

      this.renderer.render(this.scene, this.camera);
    } else {
      this.renderFallback2D(p, time, mouseX, mouseY);
    }
  }

  public resize(): void {
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (this.renderer && this.camera && this.backdropMaterial && this.particleMaterial) {
      this.camera.aspect = this.width / Math.max(this.height, 1);
      this.camera.updateProjectionMatrix();
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(this.width, this.height, false);
      this.backdropMaterial.uniforms.uResolution.value.set(this.width, this.height);
      this.particleMaterial.uniforms.uPixelRatio.value = dpr;
    } else {
      this.resizeFallback2D();
    }
  }

  public dispose(): void {
    this.disposed = true;
    if (this.stage1Video) {
      this.stage1Video.pause();
      this.stage1Video.src = '';
      this.stage1Video = null;
    }
    this.textures.forEach((t) => t.dispose());
    this.renderer?.dispose();
  }
}
