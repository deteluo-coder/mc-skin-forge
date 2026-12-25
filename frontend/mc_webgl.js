/**
 * MC Skin Forge 纯 WebGL 3D 渲染与 3D 表面射线拾取引擎（零外部库）
 *
 * 能力：
 * 1. 12 部件标准 Minecraft 骨骼（支持 Classic 4px / Slim 3px 双体型）
 * 2. 三通道精细外层渲染（基础实心 + 外层不透明裁切 + 外层半透明镜片反光，零深度穿模）
 * 3. 360° 自由轨道相机（拖拽旋转、右键/Shift 平移、滚轮/双指缩放、阻尼视角预设、键盘微调）
 * 4. 3D 表面精确射线拾取（Ray-OBB Intersection），支持直接在 3D 模型表面用像素画笔/吸管/橡皮擦精修
 * 5. 一键导出单视角高清 PNG 与「四视图+UV 展示海报」
 */

(function (global) {
  'use strict';

  const M4 = {
    ident() { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); },
    mul(a, b) {
      const o = new Float32Array(16);
      for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
          o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
        }
      }
      return o;
    },
    translate(x, y, z) { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1]); },
    rotX(a) { const c=Math.cos(a), s=Math.sin(a); return new Float32Array([1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]); },
    rotY(a) { const c=Math.cos(a), s=Math.sin(a); return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]); },
    rotZ(a) { const c=Math.cos(a), s=Math.sin(a); return new Float32Array([c,s,0,0, -s,c,0,0, 0,0,1,0, 0,0,0,1]); },
    perspective(fovy, aspect, near, far) {
      const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
      return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
    },
    lookAt(eye, ctr, up) {
      let zx=eye[0]-ctr[0], zy=eye[1]-ctr[1], zz=eye[2]-ctr[2];
      let zl=Math.hypot(zx,zy,zz)||1; zx/=zl; zy/=zl; zz/=zl;
      let xx=up[1]*zz-up[2]*zy, xy=up[2]*zx-up[0]*zz, xz=up[0]*zy-up[1]*zx;
      let xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xy/=xl; xz/=xl;
      let yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
      return new Float32Array([
        xx, yx, zx, 0,
        xy, yy, zy, 0,
        xz, yz, zz, 0,
        -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
        -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
        -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
        1
      ]);
    },
    invert(m) {
      const o = new Float32Array(16);
      const a00=m[0],a01=m[1],a02=m[2],a03=m[3], a10=m[4],a11=m[5],a12=m[6],a13=m[7];
      const a20=m[8],a21=m[9],a22=m[10],a23=m[11], a30=m[12],a31=m[13],a32=m[14],a33=m[15];
      const b00=a00*a11-a01*a10, b01=a00*a12-a02*a10, b02=a00*a13-a03*a10;
      const b03=a01*a12-a02*a11, b04=a01*a13-a03*a11, b05=a02*a13-a03*a12;
      const b06=a20*a31-a21*a30, b07=a20*a32-a22*a30, b08=a20*a33-a23*a30;
      const b09=a21*a32-a22*a31, b10=a21*a33-a23*a31, b11=a22*a33-a23*a32;
      let det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
      if (!det) return null;
      det = 1.0 / det;
      o[0]  = (a11*b11 - a12*b10 + a13*b09) * det;
      o[1]  = (a02*b10 - a01*b11 - a03*b09) * det;
      o[2]  = (a31*b05 - a32*b04 + a33*b03) * det;
      o[3]  = (a22*b04 - a21*b05 - a23*b03) * det;
      o[4]  = (a12*b08 - a10*b11 - a13*b07) * det;
      o[5]  = (a00*b11 - a02*b08 + a03*b07) * det;
      o[6]  = (a32*b02 - a30*b05 - a33*b01) * det;
      o[7]  = (a20*b05 - a22*b02 + a23*b01) * det;
      o[8]  = (a10*b10 - a11*b08 + a13*b06) * det;
      o[9]  = (a01*b08 - a00*b10 - a03*b06) * det;
      o[10] = (a30*b04 - a31*b02 + a33*b00) * det;
      o[11] = (a21*b02 - a20*b04 - a23*b00) * det;
      o[12] = (a11*b07 - a10*b09 - a12*b06) * det;
      o[13] = (a00*b09 - a01*b07 + a02*b06) * det;
      o[14] = (a31*b01 - a30*b03 - a32*b00) * det;
      o[15] = (a20*b03 - a21*b01 + a22*b00) * det;
      return o;
    },
    transformPoint(m, p) {
      const x=p[0], y=p[1], z=p[2];
      const w = m[3]*x + m[7]*y + m[11]*z + m[15] || 1;
      return [(m[0]*x+m[4]*y+m[8]*z+m[12])/w, (m[1]*x+m[5]*y+m[9]*z+m[13])/w, (m[2]*x+m[6]*y+m[10]*z+m[14])/w];
    },
    transformDir(m, d) {
      const x=d[0], y=d[1], z=d[2];
      return [m[0]*x+m[4]*y+m[8]*z, m[1]*x+m[5]*y+m[9]*z, m[2]*x+m[6]*y+m[10]*z];
    }
  };

  function buildMcBox(x0, y0, z0, x1, y1, z1, u, v, w, h, d) {
    const S = 64, eps = 0.00045;
    const pos = [], nor = [], uv = [];
    function quad(p0, p1, p2, p3, n, u0, v0, u1, v1) {
      const U0 = u0/S + eps, V0 = v0/S + eps, U1 = u1/S - eps, V1 = v1/S - eps;
      const pts = [p0, p1, p2, p0, p2, p3];
      const tcs = [[U0,V0],[U0,V1],[U1,V1],[U0,V0],[U1,V1],[U1,V0]];
      for (let i = 0; i < 6; i++) { pos.push(...pts[i]); nor.push(...n); uv.push(...tcs[i]); }
    }
    quad([x0,y1,z1],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1], [0,0,1],  u+d, v+d, u+d+w, v+d+h);
    quad([x1,y1,z0],[x1,y0,z0],[x0,y0,z0],[x0,y1,z0], [0,0,-1], u+2*d+w, v+d, u+2*d+2*w, v+d+h);
    quad([x0,y1,z0],[x0,y0,z0],[x0,y0,z1],[x0,y1,z1], [-1,0,0], u, v+d, u+d, v+d+h);
    quad([x1,y1,z1],[x1,y0,z1],[x1,y0,z0],[x1,y1,z0], [1,0,0],  u+d+w, v+d, u+2*d+w, v+d+h);
    quad([x0,y1,z0],[x0,y1,z1],[x1,y1,z1],[x1,y1,z0], [0,1,0],  u+d, v, u+d+w, v+d);
    quad([x0,y0,z1],[x0,y0,z0],[x1,y0,z0],[x1,y0,z1], [0,-1,0], u+d+w, v, u+d+2*w, v+d);
    return {
      pos: new Float32Array(pos),
      nor: new Float32Array(nor),
      uv: new Float32Array(uv),
      count: 36,
      bounds: { x0, y0, z0, x1, y1, z1, u, v, w, h, d }
    };
  }

  class MinecraftWebGLViewer {
    constructor(canvas, callbacks = {}) {
      this.canvas = canvas;
      this.cb = callbacks;
      this.gl = canvas.getContext('webgl', { alpha: true, antialias: true, preserveDrawingBuffer: true });
      if (!this.gl) throw new Error('浏览器未启用 WebGL');

      this.skinCanvas = document.createElement('canvas');
      this.skinCanvas.width = 128;
      this.skinCanvas.height = 128;
      this.tex = this.gl.createTexture();
      this.texReady = false;

      this.armModel = 'classic';
      this.pose = 'idle';
      this.showOverlay = true;
      this.showFloor = true;
      this.autoSpin = false;
      this.lightDeg = 38;
      this.fov = 38;

      this.cam = { yaw: 28*Math.PI/180, pitch: 10*Math.PI/180, dist: 58, targetY: 16.2, targetX: 0, targetZ: 0 };
      this.goal = { ...this.cam };

      this.toolMode = 'orbit';       // orbit | paint | pick | erase
      this.paintLayer = 'overlay';   // overlay | base
      this.paintColor = '#785f48';
      this.gridCol = [0.58, 0.65, 0.78];
      this.shadowCol = [0.02, 0.03, 0.05];

      this.lastProj = M4.ident();
      this.lastView = M4.ident();
      this.lastTransforms = {};
      this.undoStack = [];

      this._initShaders();
      this._initMeshes();
      this._initEvents();

      this._lastTime = performance.now();
      const tick = (now) => {
        this.render(now);
        this._raf = requestAnimationFrame(tick);
      };
      this._raf = requestAnimationFrame(tick);
    }

    _compile(type, src) {
      const s = this.gl.createShader(type);
      this.gl.shaderSource(s, src);
      this.gl.compileShader(s);
      return s;
    }

    _link(vs, fs) {
      const p = this.gl.createProgram();
      this.gl.attachShader(p, this._compile(this.gl.VERTEX_SHADER, vs));
      this.gl.attachShader(p, this._compile(this.gl.FRAGMENT_SHADER, fs));
      this.gl.linkProgram(p);
      return p;
    }

    _initShaders() {
      const gl = this.gl;
      this.skinProg = this._link(`
        attribute vec3 aPos; attribute vec3 aNor; attribute vec2 aUv;
        uniform mat4 uProj; uniform mat4 uView; uniform mat4 uModel;
        varying vec3 vNor; varying vec2 vUv;
        void main() {
          vec4 wp = uModel * vec4(aPos, 1.0);
          vNor = mat3(uModel) * aNor;
          vUv = aUv;
          gl_Position = uProj * uView * wp;
        }
      `, `
        precision mediump float;
        varying vec3 vNor; varying vec2 vUv;
        uniform sampler2D uTex; uniform vec3 uLightDir; uniform int uPass;
        void main() {
          vec4 col = texture2D(uTex, vUv);
          if (uPass == 1 && col.a <= 0.85) discard;
          if (uPass == 2 && (col.a <= 0.02 || col.a > 0.85)) discard;
          vec3 n = normalize(vNor);
          if (!gl_FrontFacing) n = -n;
          vec3 L = normalize(uLightDir);
          float diff = max(dot(n, L), 0.0);
          float fill = max(dot(n, normalize(vec3(-L.x, 0.35, -L.z))), 0.0);
          float hemi = n.y * 0.5 + 0.5;
          float shade = 0.57 + 0.37 * diff + 0.10 * fill + 0.06 * hemi;
          gl_FragColor = vec4(col.rgb * min(shade, 1.06), uPass == 0 ? 1.0 : col.a);
        }
      `);

      this.floorProg = this._link(`
        attribute vec3 aPos; uniform mat4 uProj; uniform mat4 uView; varying vec2 vXZ;
        void main() { vXZ = aPos.xz; gl_Position = uProj * uView * vec4(aPos, 1.0); }
      `, `
        precision mediump float; varying vec2 vXZ; uniform vec3 uGridCol; uniform vec3 uShadowCol;
        void main() {
          float r = length(vXZ);
          float fade = smoothstep(23.0, 5.0, r);
          vec2 g1 = abs(fract(vXZ / 4.0 - 0.5) - 0.5) / 0.032;
          float minor = 1.0 - min(min(g1.x, g1.y), 1.0);
          vec2 g2 = abs(fract(vXZ / 16.0 - 0.5) - 0.5) / 0.018;
          float major = 1.0 - min(min(g2.x, g2.y), 1.0);
          float shadow = exp(-dot(vXZ * vec2(1.0, 1.25), vXZ * vec2(1.0, 1.25)) * 0.036);
          vec3 col = mix(uGridCol, uShadowCol, clamp(shadow * 1.35, 0.0, 1.0));
          float alpha = clamp((minor * 0.14 + major * 0.22) * fade + shadow * 0.30, 0.0, 0.50);
          if (alpha < 0.005) discard;
          gl_FragColor = vec4(col, alpha);
        }
      `);

      this.loc = {
        aPos: gl.getAttribLocation(this.skinProg, 'aPos'),
        aNor: gl.getAttribLocation(this.skinProg, 'aNor'),
        aUv:  gl.getAttribLocation(this.skinProg, 'aUv'),
        uProj: gl.getUniformLocation(this.skinProg, 'uProj'),
        uView: gl.getUniformLocation(this.skinProg, 'uView'),
        uModel: gl.getUniformLocation(this.skinProg, 'uModel'),
        uLightDir: gl.getUniformLocation(this.skinProg, 'uLightDir'),
        uPass: gl.getUniformLocation(this.skinProg, 'uPass'),
        fPos: gl.getAttribLocation(this.floorProg, 'aPos'),
        fProj: gl.getUniformLocation(this.floorProg, 'uProj'),
        fView: gl.getUniformLocation(this.floorProg, 'uView'),
        fGrid: gl.getUniformLocation(this.floorProg, 'uGridCol'),
        fShad: gl.getUniformLocation(this.floorProg, 'uShadowCol'),
      };
    }

    _mkMesh(box) {
      const gl = this.gl;
      const buf = (arr) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW); return b; };
      return { pBuf: buf(box.pos), nBuf: buf(box.nor), uBuf: buf(box.uv), count: box.count, bounds: box.bounds };
    }

    _initMeshes() {
      const gl = this.gl;
      this.floorBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.floorBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-25,0,-25, -25,0,25, 25,0,25, -25,0,-25, 25,0,25, 25,0,-25]), gl.STATIC_DRAW);

      this.parts = {
        headBase:        this._mkMesh(buildMcBox(-4,0,-4, 4,8,4, 0,0, 8,8,8)),
        headHat:         this._mkMesh(buildMcBox(-4.5,-0.5,-4.5, 4.5,8.5,4.5, 32,0, 8,8,8)),
        bodyBase:        this._mkMesh(buildMcBox(-4,0,-2, 4,12,2, 16,16, 8,12,4)),
        bodyHat:         this._mkMesh(buildMcBox(-4.28,-0.28,-2.28, 4.28,12.28,2.28, 16,32, 8,12,4)),
        rArmClassicBase: this._mkMesh(buildMcBox(-2,-10,-2, 2,2,2, 40,16, 4,12,4)),
        rArmClassicHat:  this._mkMesh(buildMcBox(-2.28,-10.28,-2.28, 2.28,2.28,2.28, 40,32, 4,12,4)),
        lArmClassicBase: this._mkMesh(buildMcBox(-2,-10,-2, 2,2,2, 32,48, 4,12,4)),
        lArmClassicHat:  this._mkMesh(buildMcBox(-2.28,-10.28,-2.28, 2.28,2.28,2.28, 48,48, 4,12,4)),
        rArmSlimBase:    this._mkMesh(buildMcBox(-1.5,-10,-2, 1.5,2,2, 40,16, 3,12,4)),
        rArmSlimHat:     this._mkMesh(buildMcBox(-1.78,-10.28,-2.28, 1.78,2.28,2.28, 40,32, 3,12,4)),
        lArmSlimBase:    this._mkMesh(buildMcBox(-1.5,-10,-2, 1.5,2,2, 32,48, 3,12,4)),
        lArmSlimHat:     this._mkMesh(buildMcBox(-1.78,-10.28,-2.28, 1.78,2.28,2.28, 48,48, 3,12,4)),
        rLegBase:        this._mkMesh(buildMcBox(-2,-12,-2, 2,0,2, 0,16, 4,12,4)),
        rLegHat:         this._mkMesh(buildMcBox(-2.28,-12.28,-2.28, 2.28,0.28,2.28, 0,32, 4,12,4)),
        lLegBase:        this._mkMesh(buildMcBox(-2,-12,-2, 2,0,2, 16,48, 4,12,4)),
        lLegHat:         this._mkMesh(buildMcBox(-2.28,-12.28,-2.28, 2.28,0.28,2.28, 0,48, 4,12,4)),
      };
    }

    setTheme(isLight) {
      this.gridCol = isLight ? [0.35, 0.40, 0.48] : [0.58, 0.65, 0.78];
      this.shadowCol = isLight ? [0.12, 0.14, 0.18] : [0.02, 0.03, 0.05];
    }

    loadSkinDataUrl(dataUrl) {
      return new Promise((resolve) => {
        const im = new Image();
        im.onload = () => {
          this.skinCanvas.width = im.width;
          this.skinCanvas.height = im.height;
          const ctx = this.skinCanvas.getContext('2d');
          ctx.imageSmoothingEnabled = false;
          ctx.clearRect(0, 0, im.width, im.height);
          ctx.drawImage(im, 0, 0);
          this.undoStack = [];
          this.uploadTexture();
          resolve();
        };
        im.src = dataUrl;
      });
    }

    uploadTexture() {
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.skinCanvas);
      this.texReady = true;
      if (this.cb.onTextureChange) this.cb.onTextureChange(this.skinCanvas);
    }

    pushUndo() {
      const ctx = this.skinCanvas.getContext('2d');
      this.undoStack.push(ctx.getImageData(0, 0, this.skinCanvas.width, this.skinCanvas.height));
      if (this.undoStack.length > 40) this.undoStack.shift();
    }

    undo() {
      if (!this.undoStack.length) return false;
      const prev = this.undoStack.pop();
      const ctx = this.skinCanvas.getContext('2d');
      ctx.putImageData(prev, 0, 0);
      this.uploadTexture();
      return true;
    }

    // ---- 3D 表面射线拾取，直接将屏幕坐标映射到皮肤 PNG 的精确像素 (px, py) ----
    pickSkinPixel(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
      const vp = M4.mul(this.lastProj, this.lastView);
      const invVP = M4.invert(vp);
      if (!invVP) return null;

      const pNear = M4.transformPoint(invVP, [ndcX, ndcY, -1]);
      const pFar  = M4.transformPoint(invVP, [ndcX, ndcY,  1]);
      let rdx = pFar[0]-pNear[0], rdy = pFar[1]-pNear[1], rdz = pFar[2]-pNear[2];
      const rl = Math.hypot(rdx, rdy, rdz) || 1;
      const ro = pNear;
      const rd = [rdx/rl, rdy/rl, rdz/rl];

      const isSlim = this.armModel === 'slim';
      const baseList = [
        [this.parts.headBase, this.lastTransforms.head],
        [this.parts.bodyBase, this.lastTransforms.body],
        [isSlim ? this.parts.rArmSlimBase : this.parts.rArmClassicBase, this.lastTransforms.rArm],
        [isSlim ? this.parts.lArmSlimBase : this.parts.lArmClassicBase, this.lastTransforms.lArm],
        [this.parts.rLegBase, this.lastTransforms.rLeg],
        [this.parts.lLegBase, this.lastTransforms.lLeg],
      ];
      const hatList = [
        [this.parts.headHat, this.lastTransforms.head],
        [this.parts.bodyHat, this.lastTransforms.body],
        [isSlim ? this.parts.rArmSlimHat : this.parts.rArmClassicHat, this.lastTransforms.rArm],
        [isSlim ? this.parts.lArmSlimHat : this.parts.lArmClassicHat, this.lastTransforms.lArm],
        [this.parts.rLegHat, this.lastTransforms.rLeg],
        [this.parts.lLegHat, this.lastTransforms.lLeg],
      ];

      const targets = (this.paintLayer === 'overlay' && this.showOverlay) ? hatList : baseList;
      let best = null;
      const S = this.skinCanvas.width;

      for (const [mesh, mat] of targets) {
        if (!mat) continue;
        const invM = M4.invert(mat);
        if (!invM) continue;
        const lo = M4.transformPoint(invM, ro);
        const ld = M4.transformDir(invM, rd);
        const b = mesh.bounds;
        const mn = [b.x0, b.y0, b.z0], mx = [b.x1, b.y1, b.z1];

        let tmin = -1e9, tmax = 1e9, hitAxis = -1, hitSign = 0;
        let miss = false;
        for (let i = 0; i < 3; i++) {
          if (Math.abs(ld[i]) < 1e-7) {
            if (lo[i] < mn[i] || lo[i] > mx[i]) { miss = true; break; }
          } else {
            let t1 = (mn[i] - lo[i]) / ld[i];
            let t2 = (mx[i] - lo[i]) / ld[i];
            let s1 = -1;
            if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; s1 = 1; }
            if (t1 > tmin) { tmin = t1; hitAxis = i; hitSign = s1; }
            if (t2 < tmax) tmax = t2;
            if (tmin > tmax) { miss = true; break; }
          }
        }
        if (miss || tmin < 0 || hitAxis < 0) continue;
        if (best && tmin >= best.t) continue;

        const hx = lo[0] + ld[0] * tmin;
        const hy = lo[1] + ld[1] * tmin;
        const hz = lo[2] + ld[2] * tmin;
        const nx = (hx - b.x0) / (b.x1 - b.x0);
        const ny = (hy - b.y0) / (b.y1 - b.y0);
        const nz = (hz - b.z0) / (b.z1 - b.z0);

        let u0, v0, u1, v1, fu, fv;
        if (hitAxis === 2 && hitSign > 0) {        // Front +Z
          u0 = b.u+b.d; v0 = b.v+b.d; u1 = u0+b.w; v1 = v0+b.h; fu = nx; fv = 1 - ny;
        } else if (hitAxis === 2 && hitSign < 0) { // Back -Z
          u0 = b.u+2*b.d+b.w; v0 = b.v+b.d; u1 = u0+b.w; v1 = v0+b.h; fu = 1 - nx; fv = 1 - ny;
        } else if (hitAxis === 0 && hitSign < 0) { // Right -X
          u0 = b.u; v0 = b.v+b.d; u1 = u0+b.d; v1 = v0+b.h; fu = nz; fv = 1 - ny;
        } else if (hitAxis === 0 && hitSign > 0) { // Left +X
          u0 = b.u+b.d+b.w; v0 = b.v+b.d; u1 = u0+b.d; v1 = v0+b.h; fu = 1 - nz; fv = 1 - ny;
        } else if (hitAxis === 1 && hitSign > 0) { // Top +Y
          u0 = b.u+b.d; v0 = b.v; u1 = u0+b.w; v1 = v0+b.d; fu = nx; fv = nz;
        } else {                                   // Bottom -Y
          u0 = b.u+b.d+b.w; v0 = b.v; u1 = u0+b.w; v1 = v0+b.d; fu = nx; fv = 1 - nz;
        }

        const uvX = u0 + Math.max(0, Math.min(0.9999, fu)) * (u1 - u0);
        const uvY = v0 + Math.max(0, Math.min(0.9999, fv)) * (v1 - v0);
        const px = Math.max(0, Math.min(S - 1, Math.floor(uvX / 64 * S)));
        const py = Math.max(0, Math.min(S - 1, Math.floor(uvY / 64 * S)));
        best = { t: tmin, px, py };
      }
      return best;
    }

    _applyToolAt(clientX, clientY, isStart) {
      const hit = this.pickSkinPixel(clientX, clientY);
      if (!hit) return;
      const ctx = this.skinCanvas.getContext('2d');
      if (this.toolMode === 'pick') {
        const d = ctx.getImageData(hit.px, hit.py, 1, 1).data;
        if (d[3] > 0) {
          const hex = '#' + [d[0], d[1], d[2]].map(v => v.toString(16).padStart(2, '0')).join('');
          this.paintColor = hex;
          if (this.cb.onColorPicked) this.cb.onColorPicked(hex);
        }
        return;
      }
      if (isStart) this.pushUndo();
      if (this.toolMode === 'erase') {
        if (this.paintLayer === 'overlay') {
          ctx.clearRect(hit.px, hit.py, 1, 1);
          this.uploadTexture();
        }
      } else if (this.toolMode === 'paint') {
        ctx.fillStyle = this.paintColor;
        ctx.fillRect(hit.px, hit.py, 1, 1);
        this.uploadTexture();
      }
    }

    _initEvents() {
      const c = this.canvas;
      const pointers = new Map();
      let dragging = false, panning = false, painting = false, lx = 0, ly = 0, prevPinch = 0;

      c.addEventListener('contextmenu', e => e.preventDefault());
      c.addEventListener('pointerdown', (e) => {
        c.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

        // 右键始终允许平移/旋转，左键在非 orbit 模式触发 3D 表面画笔
        if (this.toolMode !== 'orbit' && e.button === 0 && !e.shiftKey && pointers.size === 1) {
          painting = true;
          this._applyToolAt(e.clientX, e.clientY, true);
          return;
        }
        if (pointers.size === 1) {
          dragging = true;
          panning = (e.button === 2 || e.shiftKey);
          lx = e.clientX; ly = e.clientY;
          this.autoSpin = false;
          if (this.cb.onUserOrbit) this.cb.onUserOrbit();
        } else if (pointers.size === 2) {
          const pts = [...pointers.values()];
          prevPinch = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        }
      });

      c.addEventListener('pointermove', (e) => {
        if (!pointers.has(e.pointerId)) return;
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (painting) {
          this._applyToolAt(e.clientX, e.clientY, false);
          return;
        }
        if (pointers.size === 2) {
          const pts = [...pointers.values()];
          const cur = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
          if (prevPinch > 0) {
            this.goal.dist = Math.max(15, Math.min(92, this.goal.dist * (prevPinch / Math.max(10, cur))));
            if (this.cb.onCameraUpdate) this.cb.onCameraUpdate();
          }
          prevPinch = cur;
          return;
        }
        if (!dragging) return;
        const dx = e.clientX - lx, dy = e.clientY - ly;
        lx = e.clientX; ly = e.clientY;
        if (panning) {
          this.goal.targetY = Math.max(6, Math.min(30, this.goal.targetY + dy * this.goal.dist * 0.0014));
          const rx = Math.cos(this.goal.yaw), rz = -Math.sin(this.goal.yaw);
          this.goal.targetX = Math.max(-12, Math.min(12, this.goal.targetX - dx * rx * this.goal.dist * 0.0012));
          this.goal.targetZ = Math.max(-12, Math.min(12, this.goal.targetZ - dx * rz * this.goal.dist * 0.0012));
        } else {
          this.goal.yaw -= dx * 0.0085;
          this.goal.pitch = Math.max(-80*Math.PI/180, Math.min(80*Math.PI/180, this.goal.pitch + dy * 0.0085));
        }
        if (this.cb.onCameraUpdate) this.cb.onCameraUpdate();
      });

      const endPtr = (e) => {
        pointers.delete(e.pointerId);
        if (pointers.size === 0) { dragging = false; painting = false; }
        if (pointers.size < 2) prevPinch = 0;
      };
      c.addEventListener('pointerup', endPtr);
      c.addEventListener('pointercancel', endPtr);
      c.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.goal.dist = Math.max(15, Math.min(92, this.goal.dist * (1 + e.deltaY * 0.0011)));
        if (this.cb.onCameraUpdate) this.cb.onCameraUpdate();
      }, { passive: false });
    }

    _drawMesh(mesh, mat) {
      const gl = this.gl;
      gl.uniformMatrix4fv(this.loc.uModel, false, mat);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.pBuf);
      gl.vertexAttribPointer(this.loc.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.nBuf);
      gl.vertexAttribPointer(this.loc.aNor, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.uBuf);
      gl.vertexAttribPointer(this.loc.aUv, 2, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
    }

    render(now, overrideCam = null) {
      const gl = this.gl;
      const dt = Math.min(0.05, (now - this._lastTime) / 1000);
      if (!overrideCam) this._lastTime = now;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.floor(this.canvas.clientWidth * dpr);
      const h = Math.floor(this.canvas.clientHeight * dpr);
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w; this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      if (!overrideCam) {
        if (this.autoSpin) {
          this.goal.yaw += dt * 0.65;
          if (this.cb.onCameraUpdate) this.cb.onCameraUpdate();
        }
        const damp = 1 - Math.exp(-12 * dt);
        this.cam.yaw     += (this.goal.yaw     - this.cam.yaw) * damp;
        this.cam.pitch   += (this.goal.pitch   - this.cam.pitch) * damp;
        this.cam.dist    += (this.goal.dist    - this.cam.dist) * damp;
        this.cam.targetY += (this.goal.targetY - this.cam.targetY) * damp;
        this.cam.targetX += (this.goal.targetX - this.cam.targetX) * damp;
        this.cam.targetZ += (this.goal.targetZ - this.cam.targetZ) * damp;
      }

      const c = overrideCam || this.cam;
      const fov = overrideCam && overrideCam.fov ? overrideCam.fov : this.fov;
      const proj = M4.perspective(fov * Math.PI / 180, w / Math.max(1, h), 1, 320);
      const eye = [
        c.targetX + c.dist * Math.cos(c.pitch) * Math.sin(c.yaw),
        c.targetY + c.dist * Math.sin(c.pitch),
        c.targetZ + c.dist * Math.cos(c.pitch) * Math.cos(c.yaw),
      ];
      const view = M4.lookAt(eye, [c.targetX, c.targetY, c.targetZ], [0, 1, 0]);
      if (!overrideCam) {
        this.lastProj = proj;
        this.lastView = view;
      }

      gl.enable(gl.DEPTH_TEST);

      if (this.showFloor) {
        gl.useProgram(this.floorProg);
        gl.disable(gl.CULL_FACE);
        gl.depthMask(false);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniformMatrix4fv(this.loc.fProj, false, proj);
        gl.uniformMatrix4fv(this.loc.fView, false, view);
        gl.uniform3fv(this.loc.fGrid, this.gridCol);
        gl.uniform3fv(this.loc.fShad, this.shadowCol);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.floorBuf);
        gl.enableVertexAttribArray(this.loc.fPos);
        gl.vertexAttribPointer(this.loc.fPos, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      if (this.texReady) {
        const s = overrideCam ? 0 : now * 0.001;
        let headYaw = 0, headPitch = 0, rArmX = 0, lArmX = 0, rArmZ = -0.04, lArmZ = 0.04, rLegX = 0, lLegX = 0, bobY = 0;
        const p = overrideCam ? 'static' : this.pose;
        if (p === 'idle') {
          const br = Math.sin(s * 1.8) * 0.032;
          headYaw = Math.sin(s * 0.7) * 0.07;
          headPitch = Math.sin(s * 1.1) * 0.028;
          rArmZ = -0.04 - br; lArmZ = 0.04 + br;
          rArmX = Math.sin(s * 1.4) * 0.04; lArmX = -rArmX;
        } else if (p === 'walk') {
          const sw = Math.sin(s * 4.2);
          rArmX = sw * 0.62; lArmX = -sw * 0.62;
          rLegX = -sw * 0.68; lLegX = sw * 0.68;
          bobY = Math.abs(Math.cos(s * 4.2)) * 0.48;
          headYaw = Math.sin(s * 2.1) * 0.06;
        } else if (p === 'run') {
          const sw = Math.sin(s * 7.6);
          rArmX = sw * 1.05; lArmX = -sw * 1.05;
          rLegX = -sw * 1.08; lLegX = sw * 1.08;
          bobY = Math.abs(Math.cos(s * 7.6)) * 0.9;
          headPitch = 0.08;
        } else if (p === 'wave') {
          headYaw = -0.10 + Math.sin(s * 2.0) * 0.05;
          rArmX = -2.45;
          rArmZ = -0.35 + Math.sin(s * 6.5) * 0.28;
          lArmZ = 0.08;
        }

        const isSlim = this.armModel === 'slim';
        const armOff = isSlim ? 5.5 : 6.0;
        const rArmB = isSlim ? this.parts.rArmSlimBase : this.parts.rArmClassicBase;
        const rArmH = isSlim ? this.parts.rArmSlimHat  : this.parts.rArmClassicHat;
        const lArmB = isSlim ? this.parts.lArmSlimBase : this.parts.lArmClassicBase;
        const lArmH = isSlim ? this.parts.lArmSlimHat  : this.parts.lArmClassicHat;

        const mBody = M4.translate(0, 12 + bobY, 0);
        const mHead = M4.mul(M4.translate(0, 24 + bobY, 0), M4.mul(M4.rotY(headYaw), M4.rotX(headPitch)));
        const mRArm = M4.mul(M4.translate(-armOff, 22 + bobY, 0), M4.mul(M4.rotZ(rArmZ), M4.rotX(rArmX)));
        const mLArm = M4.mul(M4.translate( armOff, 22 + bobY, 0), M4.mul(M4.rotZ(lArmZ), M4.rotX(lArmX)));
        const mRLeg = M4.mul(M4.translate(-2, 12 + bobY, 0), M4.rotX(rLegX));
        const mLLeg = M4.mul(M4.translate( 2, 12 + bobY, 0), M4.rotX(lLegX));

        if (!overrideCam) {
          this.lastTransforms = { head: mHead, body: mBody, rArm: mRArm, lArm: mLArm, rLeg: mRLeg, lLeg: mLLeg };
        }

        const lr = this.lightDeg * Math.PI / 180;
        gl.useProgram(this.skinProg);
        gl.uniformMatrix4fv(this.loc.uProj, false, proj);
        gl.uniformMatrix4fv(this.loc.uView, false, view);
        gl.uniform3f(this.loc.uLightDir, Math.sin(lr), 0.78, Math.cos(lr));
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.tex);
        gl.enableVertexAttribArray(this.loc.aPos);
        gl.enableVertexAttribArray(this.loc.aNor);
        gl.enableVertexAttribArray(this.loc.aUv);

        // Pass 0: 基础身体
        gl.uniform1i(this.loc.uPass, 0);
        gl.enable(gl.CULL_FACE);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        this._drawMesh(this.parts.headBase, mHead);
        this._drawMesh(this.parts.bodyBase, mBody);
        this._drawMesh(rArmB, mRArm);
        this._drawMesh(lArmB, mLArm);
        this._drawMesh(this.parts.rLegBase, mRLeg);
        this._drawMesh(this.parts.lLegBase, mLLeg);

        if (this.showOverlay) {
          // Pass 1: 外层实心像素（眼镜框、镜腿、发丝、衣领、耳机）
          gl.uniform1i(this.loc.uPass, 1);
          gl.disable(gl.CULL_FACE);
          gl.depthMask(true);
          gl.disable(gl.BLEND);
          this._drawMesh(this.parts.headHat, mHead);
          this._drawMesh(this.parts.bodyHat, mBody);
          this._drawMesh(rArmH, mRArm);
          this._drawMesh(lArmH, mLArm);
          this._drawMesh(this.parts.rLegHat, mRLeg);
          this._drawMesh(this.parts.lLegHat, mLLeg);

          // Pass 2: 外层半透明像素（镜片反光）
          gl.uniform1i(this.loc.uPass, 2);
          gl.depthMask(false);
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          this._drawMesh(this.parts.headHat, mHead);
        }
        gl.depthMask(true);
      }

      if (!overrideCam && this.cb.onFrameHud) this.cb.onFrameHud(this.cam, this.fov);
    }

    /** 导出四视图展示海报 PNG（3/4 视角 + 正面 + 侧面 + 背面 + 2D UV 图） */
    exportTurnaroundPoster() {
      const views = [
        { title: '经典 3/4', cam: { yaw: 28*Math.PI/180,  pitch: 10*Math.PI/180, dist: 58, targetY: 16.2, targetX: 0, targetZ: 0, fov: 36 } },
        { title: '面部特写', cam: { yaw: 12*Math.PI/180,  pitch: 4*Math.PI/180,  dist: 24, targetY: 27.2, targetX: 0, targetZ: 0, fov: 34 } },
        { title: '侧面立体', cam: { yaw: 88*Math.PI/180,  pitch: 6*Math.PI/180,  dist: 58, targetY: 16.2, targetX: 0, targetZ: 0, fov: 36 } },
        { title: '背面全览', cam: { yaw: 180*Math.PI/180, pitch: 10*Math.PI/180, dist: 58, targetY: 16.2, targetX: 0, targetZ: 0, fov: 36 } },
      ];
      const cellW = 340, cellH = 420;
      const out = document.createElement('canvas');
      out.width = cellW * 4 + 280;
      out.height = cellH + 74;
      const ctx = out.getContext('2d');
      ctx.fillStyle = '#12151c';
      ctx.fillRect(0, 0, out.width, out.height);

      ctx.fillStyle = '#eef2f7';
      ctx.font = 'bold 20px "Segoe UI", "Microsoft YaHei", sans-serif';
      ctx.fillText('MC Skin Forge · 3D 多视角皮肤展示海报', 24, 36);
      ctx.fillStyle = '#8b96ab';
      ctx.font = '13px ui-monospace, Consolas, monospace';
      ctx.fillText(`${this.skinCanvas.width}×${this.skinCanvas.height} · ${this.armModel === 'slim' ? 'Slim 3px' : 'Classic 4px'} · Pure Local Engine`, 24, 58);

      views.forEach((v, i) => {
        this.render(0, v.cam);
        const x = i * cellW + 14;
        const y = 72;
        ctx.fillStyle = '#191d27';
        ctx.fillRect(x, y, cellW - 12, cellH - 16);
        // 居中按比例绘入当前 WebGL 画面
        const cw = this.canvas.width, ch = this.canvas.height;
        const scale = Math.min((cellW - 24) / cw, (cellH - 56) / ch);
        const dw = cw * scale, dh = ch * scale;
        ctx.drawImage(this.canvas, x + (cellW - 12 - dw) / 2, y + 32 + (cellH - 56 - dh) / 2, dw, dh);
        ctx.fillStyle = '#a5b0c5';
        ctx.font = '13px "Segoe UI", "Microsoft YaHei", sans-serif';
        ctx.fillText(v.title, x + 12, y + 22);
      });

      // 右侧绘制 2D UV 展开图
      const ux = views.length * cellW + 20;
      ctx.fillStyle = '#191d27';
      ctx.fillRect(ux, 72, 246, cellH - 16);
      ctx.fillStyle = '#a5b0c5';
      ctx.font = '13px "Segoe UI", "Microsoft YaHei", sans-serif';
      ctx.fillText('2D 皮肤贴图 (UV)', ux + 14, 94);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.skinCanvas, ux + 15, 128, 216, 216);

      // 恢复正常渲染
      this.render(performance.now());
      return out.toDataURL('image/png');
    }

    /** 导出 1080×1920 抖音 9:16 竖屏「原图 vs 3D 皮肤」对比封面海报 */
    exportDouyinCompareCard(photoImg, badgeText = '纯本地零AI · 44ms直出') {
      const W = 1080, H = 1920;
      const out = document.createElement('canvas');
      out.width = W; out.height = H;
      const ctx = out.getContext('2d');

      // 高级暗色工坊渐变背景（预留顶部14%、底部20%抖音UI安全区）
      const bg = ctx.createLinearGradient(0, 0, 0, H);
      bg.addColorStop(0, '#0d111a');
      bg.addColorStop(0.5, '#131926');
      bg.addColorStop(1, '#0b0e15');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      // 微妙像素网格背景装饰
      ctx.strokeStyle = 'rgba(120, 150, 210, 0.06)';
      ctx.lineWidth = 1;
      for (let x = 0; x < W; x += 60) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
      for (let y = 0; y < H; y += 60) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

      // 顶部标题区（位于安全区 250px 以下）
      ctx.fillStyle = '#3b82f6';
      ctx.fillRect(88, 250, 10, 82);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 52px "Microsoft YaHei", "PingFang SC", sans-serif';
      ctx.fillText('照片一键变 MC 皮肤', 116, 300);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '26px "Microsoft YaHei", sans-serif';
      ctx.fillText(`MC Skin Forge · ${badgeText}`, 116, 342);

      // 中央 3D 主视角渲染（大尺寸居中）
      this.render(0, { yaw: 24*Math.PI/180, pitch: 8*Math.PI/180, dist: 50, targetY: 16.5, targetX: 0, targetZ: 0, fov: 36 });
      const stageX = 88, stageY = 390, stageW = 904, stageH = 1040;
      ctx.fillStyle = '#171d2b';
      ctx.strokeStyle = 'rgba(99, 134, 214, 0.28)';
      ctx.lineWidth = 3;
      ctx.fillRect(stageX, stageY, stageW, stageH);
      ctx.strokeRect(stageX, stageY, stageW, stageH);

      const cw = this.canvas.width, ch = this.canvas.height;
      const sc = Math.min((stageW - 60) / cw, (stageH - 60) / ch);
      const dw = cw * sc, dh = ch * sc;
      ctx.drawImage(this.canvas, stageX + (stageW - dw) / 2, stageY + (stageH - dh) / 2 + 20, dw, dh);

      // 左上角原图画中画卡片（BEFORE）
      if (photoImg) {
        const px = stageX + 26, py = stageY + 26, ps = 230;
        ctx.fillStyle = '#0f131c';
        ctx.fillRect(px - 6, py - 6, ps + 12, ps + 48);
        ctx.strokeStyle = '#22c55e';
        ctx.lineWidth = 3;
        ctx.strokeRect(px - 6, py - 6, ps + 12, ps + 48);
        // 居中裁方绘制原图
        const side = Math.min(photoImg.width, photoImg.height);
        const sx = (photoImg.width - side) / 2, sy = (photoImg.height - side) / 2;
        ctx.drawImage(photoImg, sx, sy, side, side, px, py, ps, ps);
        ctx.fillStyle = '#22c55e';
        ctx.font = 'bold 22px "Microsoft YaHei", sans-serif';
        ctx.fillText('原图 BEFORE', px + 44, py + ps + 30);
      }

      // 右下角 2D 皮肤贴图卡片
      const ux = stageX + stageW - 226, uy = stageY + stageH - 252, us = 200;
      ctx.fillStyle = 'rgba(14, 18, 26, 0.90)';
      ctx.fillRect(ux - 8, uy - 8, us + 16, us + 44);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 2;
      ctx.strokeRect(ux - 8, uy - 8, us + 16, us + 44);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.skinCanvas, ux, uy, us, us);
      ctx.imageSmoothingEnabled = true;
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '20px ui-monospace, Consolas, monospace';
      ctx.fillText(`${this.skinCanvas.width}×${this.skinCanvas.height} PNG`, ux + 30, uy + us + 26);

      // 底部标签（位于抖音底部 20% 遮挡区之上）
      ctx.fillStyle = '#e2e8f0';
      ctx.font = 'bold 30px "Microsoft YaHei", sans-serif';
      ctx.fillText('支持 Java 版 / 手机基岩版 / 网易版 · 免费开源', 148, 1495);

      this.render(performance.now());
      return out.toDataURL('image/png');
    }

    /** 一键录制 6 秒 9:16 抖音竖屏 360° 炫酷展示视频 (.webm) */
    recordDouyinShowcaseVideo(photoImg, onProgress) {
      return new Promise((resolve, reject) => {
        if (typeof MediaRecorder === 'undefined') {
          reject(new Error('当前浏览器不支持 MediaRecorder 录制'));
          return;
        }
        const W = 720, H = 1280, FPS = 30, DURATION_MS = 6000;
        const recCanvas = document.createElement('canvas');
        recCanvas.width = W; recCanvas.height = H;
        const ctx = recCanvas.getContext('2d');

        const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
          ? 'video/webm;codecs=vp9'
          : (MediaRecorder.isTypeSupported('video/webm;codecs=vp8') ? 'video/webm;codecs=vp8' : 'video/webm');
        const stream = recCanvas.captureStream(FPS);
        const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4500000 });
        const chunks = [];
        recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };
        recorder.onstop = () => {
          this.render(performance.now());
          resolve(new Blob(chunks, { type: mime }));
        };
        recorder.onerror = (e) => reject(e.error || new Error('录制失败'));

        const savedPose = this.pose;
        const start = performance.now();
        recorder.start(200);

        const drawFrame = () => {
          const elapsed = performance.now() - start;
          const t = Math.min(1, elapsed / DURATION_MS);
          if (onProgress) onProgress(Math.round(t * 100));

          // 分段镜头运镜：0~0.3 面部特写推近；0.3~0.85 拉远 360° 炫酷环绕行走；0.85~1.0 正面3/4定格
          let yaw, pitch, dist, targetY, fov;
          if (t < 0.30) {
            const k = t / 0.30;
            const ease = k * k * (3 - 2 * k);
            yaw = (-14 + 34 * ease) * Math.PI / 180;
            pitch = (3 + 4 * ease) * Math.PI / 180;
            dist = 24 + 4 * ease;
            targetY = 27.0;
            fov = 34;
          } else if (t < 0.85) {
            const k = (t - 0.30) / 0.55;
            const ease = k * k * (3 - 2 * k);
            yaw = (20 + 360 * ease) * Math.PI / 180;
            pitch = (7 + 5 * Math.sin(k * Math.PI)) * Math.PI / 180;
            dist = 28 + 30 * Math.min(1, k * 2.2);
            targetY = 27.0 - 10.8 * Math.min(1, k * 2.2);
            fov = 36;
          } else {
            const k = (t - 0.85) / 0.15;
            yaw = (380 + 8 * k) * Math.PI / 180;
            pitch = 10 * Math.PI / 180;
            dist = 56 - 4 * k;
            targetY = 16.5;
            fov = 36;
          }

          // 临时切换动态走路姿态渲染 WebGL 帧
          this.pose = (t >= 0.32 && t < 0.85) ? 'walk' : (t >= 0.85 ? 'wave' : 'idle');
          const fakeNow = elapsed;
          // 借助 overrideCam 但保留动画时间
          const prevCam = { ...this.cam };
          const prevGoal = { ...this.goal };
          const prevFov = this.fov;
          this.cam = { yaw, pitch, dist, targetY, targetX: 0, targetZ: 0 };
          this.goal = { ...this.cam };
          this.fov = fov;
          this.render(fakeNow);
          this.cam = prevCam; this.goal = prevGoal; this.fov = prevFov;

          // 绘制 9:16 抖音竖屏画布
          const bg = ctx.createLinearGradient(0, 0, 0, H);
          bg.addColorStop(0, '#0e131e'); bg.addColorStop(1, '#161e2e');
          ctx.fillStyle = bg;
          ctx.fillRect(0, 0, W, H);

          // 居中绘入 3D 视口
          const cw = this.canvas.width, ch = this.canvas.height;
          const sc = Math.min((W - 36) / cw, (H - 360) / ch);
          const dw = cw * sc, dh = ch * sc;
          ctx.drawImage(this.canvas, (W - dw) / 2, (H - dh) / 2 + 10, dw, dh);

          // 顶部标题与左下角原图画中画（避开抖音上下安全区）
          ctx.fillStyle = '#f8fafc';
          ctx.font = 'bold 34px "Microsoft YaHei", sans-serif';
          ctx.fillText('把自己的脸做成我的世界皮肤', 46, 200);
          ctx.fillStyle = '#60a5fa';
          ctx.font = '20px ui-monospace, Consolas, monospace';
          ctx.fillText(`MC Skin Forge · ${this.skinCanvas.width}×${this.skinCanvas.height} · 零AI纯本地`, 46, 234);

          if (photoImg) {
            const ps = 128, px = 46, py = 264;
            ctx.fillStyle = '#111622';
            ctx.fillRect(px - 4, py - 4, ps + 8, ps + 8);
            ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.5;
            ctx.strokeRect(px - 4, py - 4, ps + 8, ps + 8);
            const side = Math.min(photoImg.width, photoImg.height);
            ctx.drawImage(photoImg, (photoImg.width - side)/2, (photoImg.height - side)/2, side, side, px, py, ps, ps);
          }

          if (elapsed < DURATION_MS) {
            requestAnimationFrame(drawFrame);
          } else {
            this.pose = savedPose;
            recorder.stop();
          }
        };

        requestAnimationFrame(drawFrame);
      });
    }
  }

  global.MinecraftWebGLViewer = MinecraftWebGLViewer;
})(window);
