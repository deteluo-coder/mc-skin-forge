/**
 * MC Skin Forge 前端工作台主控制器
 * 连接纯本地 FastAPI CV 解析/渲染接口与纯 WebGL 3D 工作室。
 */

(function () {
  'use strict';

  const PRESETS = {
    threeQuarter: { yaw: 28,  pitch: 10, dist: 58, targetY: 16.2, fov: 38 },
    face:         { yaw: 8,   pitch: 3,  dist: 24, targetY: 27.2, fov: 34 },
    glasses:      { yaw: 42,  pitch: 6,  dist: 25, targetY: 27.2, fov: 32 },
    front:        { yaw: 0,   pitch: 4,  dist: 60, targetY: 16.0, fov: 36 },
    right:        { yaw: -90, pitch: 6,  dist: 58, targetY: 16.2, fov: 38 },
    left:         { yaw: 90,  pitch: 6,  dist: 58, targetY: 16.2, fov: 38 },
    back:         { yaw: 180, pitch: 10, dist: 58, targetY: 16.2, fov: 38 },
    top:          { yaw: 25,  pitch: 66, dist: 56, targetY: 17.0, fov: 40 },
    low:          { yaw: 26,  pitch: -20,dist: 56, targetY: 17.5, fov: 42 },
  };

  let sessionId = null;
  let skinSpec = null;
  let photoImg = null;
  let renderTimer = null;
  let toastTimer = null;

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2600);
  }

  // ---- 初始化 3D WebGL 引擎 ----
  const viewer = new window.MinecraftWebGLViewer($('glCanvas'), {
    onFrameHud(cam, fov) {
      const yd = Math.round((((cam.yaw * 180 / Math.PI) % 360) + 540) % 360 - 180);
      const pd = Math.round(cam.pitch * 180 / Math.PI);
      $('hudCam').textContent = `Yaw ${yd}° · Pitch ${pd}° · Dist ${Math.round(cam.dist)} · FOV ${fov}°`;
    },
    onCameraUpdate() {
      syncCameraSliders();
      document.querySelectorAll('[data-preset]').forEach(b => b.dataset.active = 'false');
    },
    onUserOrbit() {
      $('btnAutoSpin').dataset.active = 'false';
    },
    onTextureChange(skinCanvas) {
      drawUvPreview(skinCanvas);
    },
    onColorPicked(hex) {
      $('paintColor').value = hex;
      showToast(`已吸取颜色 ${hex}`);
    },
  });

  // ---- 2D UV 展开图绘制与部位提示 ----
  function drawUvPreview(srcCanvas) {
    const uvc = $('uvCanvas');
    const ctx = uvc.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, uvc.width, uvc.height);
    ctx.drawImage(srcCanvas, 0, 0, uvc.width, uvc.height);
  }

  function describeUvRegion(x64, y64) {
    if (y64 < 16) {
      if (x64 >= 8 && x64 < 16 && y64 >= 8) return '头部正面（面部）';
      if (x64 >= 40 && x64 < 48 && y64 >= 8) return '头部 3D 外层正面（眼镜/刘海）';
      if (x64 < 32) return '头部基础层（顶/底/侧/背）';
      return '头部 3D 外层（镜腿/发丝/配饰）';
    }
    if (y64 < 32) {
      if (x64 < 16) return '右腿基础层';
      if (x64 < 40) return '躯干基础层';
      return '右臂基础层';
    }
    if (y64 < 48) {
      if (x64 < 16) return '右腿 3D 外层';
      if (x64 < 40) return '躯干 3D 外层（夹克/围巾）';
      return '右臂 3D 外层';
    }
    if (x64 < 16) return '左腿 3D 外层';
    if (x64 < 32) return '左腿基础层';
    if (x64 < 48) return '左臂基础层';
    return '左臂 3D 外层';
  }

  $('uvCanvas').addEventListener('mousemove', (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x64 = Math.floor(((e.clientX - r.left) / r.width) * 64);
    const y64 = Math.floor(((e.clientY - r.top) / r.height) * 64);
    $('uvHoverInfo').textContent = `(${x64}, ${y64}) · ${describeUvRegion(x64, y64)}`;
  });

  // ---- 人脸裁切框预览绘制与交互 ----
  function drawCropPreview() {
    if (!photoImg || !skinSpec) return;
    const cc = $('cropCanvas');
    const maxW = 260;
    const ratio = photoImg.height / photoImg.width;
    cc.width = maxW;
    cc.height = Math.max(120, Math.min(320, Math.round(maxW * ratio)));
    const ctx = cc.getContext('2d');
    ctx.clearRect(0, 0, cc.width, cc.height);
    ctx.drawImage(photoImg, 0, 0, cc.width, cc.height);

    const [nx, ny, nw, nh] = skinSpec.crop_box || [0, 0, 1, 1];
    const rx = nx * cc.width, ry = ny * cc.height, rw = nw * cc.width, rh = nh * cc.height;

    // 外部暗幕
    ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
    ctx.fillRect(0, 0, cc.width, ry);
    ctx.fillRect(0, ry + rh, cc.width, cc.height - (ry + rh));
    ctx.fillRect(0, ry, rx, rh);
    ctx.fillRect(rx + rw, ry, cc.width - (rx + rw), rh);

    // 绿色人脸框 + 网格辅助线
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2;
    ctx.strokeRect(rx + 1, ry + 1, Math.max(4, rw - 2), Math.max(4, rh - 2));
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(rx, ry + rh * 0.35); ctx.lineTo(rx + rw, ry + rh * 0.35);
    ctx.moveTo(rx + rw * 0.5, ry); ctx.lineTo(rx + rw * 0.5, ry + rh);
    ctx.stroke();

    $('cropX').value = Math.round(nx * 100);
    $('cropY').value = Math.round(ny * 100);
    $('cropS').value = Math.round(nw * 100);
  }

  // 在裁切预览图上直接拖动画新框
  (function bindCropDrag() {
    const cc = $('cropCanvas');
    let drawing = false, sx = 0, sy = 0;
    cc.addEventListener('pointerdown', (e) => {
      if (!photoImg || !skinSpec) return;
      cc.setPointerCapture(e.pointerId);
      const r = cc.getBoundingClientRect();
      sx = (e.clientX - r.left) / r.width;
      sy = (e.clientY - r.top) / r.height;
      drawing = true;
    });
    cc.addEventListener('pointermove', (e) => {
      if (!drawing) return;
      const r = cc.getBoundingClientRect();
      const cx = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      const cy = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
      const x0 = Math.min(sx, cx), y0 = Math.min(sy, cy);
      const side = Math.max(0.15, Math.min(1 - x0, 1 - y0, Math.max(Math.abs(cx - sx), Math.abs(cy - sy))));
      skinSpec.crop_box = [Number(x0.toFixed(4)), Number(y0.toFixed(4)), Number(side.toFixed(4)), Number(side.toFixed(4))];
      drawCropPreview();
    });
    cc.addEventListener('pointerup', () => { drawing = false; });
  })();

  ['cropX', 'cropY', 'cropS'].forEach(id => {
    $(id).addEventListener('input', () => {
      if (!skinSpec) return;
      const s = Math.max(0.2, Number($('cropS').value) / 100);
      const x = Math.min(1 - s, Number($('cropX').value) / 100);
      const y = Math.min(1 - s, Number($('cropY').value) / 100);
      skinSpec.crop_box = [Number(x.toFixed(4)), Number(y.toFixed(4)), Number(s.toFixed(4)), Number(s.toFixed(4))];
      drawCropPreview();
    });
  });

  // ---- 同步 SkinSpec -> 界面控件 ----
  function syncUiFromSpec() {
    if (!skinSpec) return;
    const key = `${skinSpec.resolution}:${skinSpec.face_mode}`;
    document.querySelectorAll('[data-resmode]').forEach(b => b.dataset.active = String(b.dataset.resmode === key));
    document.querySelectorAll('[data-arm]').forEach(b => b.dataset.active = String(b.dataset.arm === skinSpec.arm_model));
    document.querySelectorAll('[data-glasses]').forEach(b => b.dataset.active = String(b.dataset.glasses === skinSpec.glasses.style));
    document.querySelectorAll('[data-hair]').forEach(b => b.dataset.active = String(b.dataset.hair === skinSpec.hair.style));
    document.querySelectorAll('[data-expr]').forEach(b => b.dataset.active = String(b.dataset.expr === skinSpec.face_features.expression));
    document.querySelectorAll('[data-outfit]').forEach(b => b.dataset.active = String(b.dataset.outfit === skinSpec.outfit.style));
    document.querySelectorAll('[data-acc]').forEach(b => b.dataset.active = String(b.dataset.acc === skinSpec.outfit.accessory));

    $('togLensTint').dataset.active = String(!!skinSpec.glasses.lens_tint);
    $('togNose').dataset.active = String(!!skinSpec.face_features.nose_highlight);
    $('togStubble').dataset.active = String(!!skinSpec.face_features.stubble);
    $('togBlush').dataset.active = String(!!skinSpec.face_features.blush);

    document.querySelectorAll('[data-pal]').forEach(inp => {
      const k = inp.dataset.pal;
      if (skinSpec.palette[k]) inp.value = skinSpec.palette[k];
    });
    viewer.armModel = skinSpec.arm_model;
  }

  function renderValidation(val) {
    if (!val) return;
    $('qaScoreBadge').textContent = `${val.score} / 100`;
    const html = val.checks.map(c => `
      <div class="qa-item">
        <div style="display:flex;gap:7px;align-items:flex-start;">
          <span class="qa-dot ${c.passed ? 'ok' : 'warn'}"></span>
          <div>
            <div style="font-weight:600;">${c.name}</div>
            <div style="color:var(--fg-muted);">${c.detail}</div>
          </div>
        </div>
      </div>
    `).join('');
    $('qaListQuick').innerHTML = val.checks.slice(0, 3).map(c => `
      <div class="qa-item">
        <div style="display:flex;gap:7px;align-items:flex-start;">
          <span class="qa-dot ${c.passed ? 'ok' : 'warn'}"></span>
          <div><span style="font-weight:600;">${c.name}</span> · <span style="color:var(--fg-muted);">${c.detail}</span></div>
        </div>
      </div>
    `).join('');
    $('qaListFull').innerHTML = html;
  }

  // ---- 后端 API 交互 ----
  async function loadDefault() {
    try {
      const res = await fetch('/api/default');
      const data = await res.json();
      sessionId = null;
      photoImg = null;
      $('cropWrap').classList.remove('visible');
      $('cropTools').style.display = 'none';
      skinSpec = data.skin_spec;
      syncUiFromSpec();
      await viewer.loadSkinDataUrl(data.skin_data_url);
      renderValidation(data.validation);
      $('diagBox').textContent = data.meta.summary;
    } catch (e) {
      $('diagBox').textContent = '后端未响应，请确认通过 start.bat 启动本地服务。';
    }
  }

  async function uploadAndAnalyze(file) {
    if (!file) return;
    $('diagBox').textContent = '正在执行纯本地视觉解析与特征提取...';
    const fd = new FormData();
    fd.append('file', file);
    if (skinSpec) {
      fd.append('resolution', skinSpec.resolution);
      fd.append('face_mode', skinSpec.face_mode);
    }
    try {
      const res = await fetch('/api/analyze', { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: '解析失败' }));
        throw new Error(err.detail || '解析失败');
      }
      const data = await res.json();
      sessionId = data.session_id;
      skinSpec = data.skin_spec;
      syncUiFromSpec();
      await viewer.loadSkinDataUrl(data.skin_data_url);
      renderValidation(data.validation);
      $('renderMs').textContent = `${data.meta.elapsed_ms} ms`;
      $('diagBox').textContent = `${data.meta.summary}（耗时 ${data.meta.elapsed_ms}ms）`;

      // 加载裁切预览图
      const im = new Image();
      im.onload = () => {
        photoImg = im;
        $('cropWrap').classList.add('visible');
        $('cropTools').style.display = 'flex';
        drawCropPreview();
      };
      im.src = data.photo_preview_url;
      showToast('人像解析与 3D 皮肤建模完成');
    } catch (err) {
      $('diagBox').textContent = `解析出错：${err.message}`;
      showToast(err.message);
    }
  }

  function scheduleRender() {
    clearTimeout(renderTimer);
    renderTimer = setTimeout(async () => {
      if (!skinSpec) return;
      try {
        const res = await fetch('/api/render', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, skin_spec: skinSpec }),
        });
        const data = await res.json();
        await viewer.loadSkinDataUrl(data.skin_data_url);
        renderValidation(data.validation);
        $('renderMs').textContent = `${data.elapsed_ms} ms`;
      } catch (e) {
        showToast('实时重绘失败');
      }
    }, 45);
  }

  // ---- 绑定上传、粘贴与按框重新解析 ----
  const dz = $('dropzone');
  const fi = $('fileInput');
  dz.addEventListener('click', () => fi.click());
  dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') fi.click(); });
  fi.addEventListener('change', () => { if (fi.files[0]) uploadAndAnalyze(fi.files[0]); fi.value = ''; });
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault(); dz.classList.remove('dragover');
    if (e.dataTransfer.files[0]) uploadAndAnalyze(e.dataTransfer.files[0]);
  });
  window.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const it of items) {
      if (it.type.startsWith('image/')) {
        uploadAndAnalyze(it.getAsFile());
        break;
      }
    }
  });

  $('btnResetDemo').addEventListener('click', loadDefault);
  $('btnReanalyze').addEventListener('click', async () => {
    if (!sessionId || !skinSpec) return;
    $('diagBox').textContent = '按新裁切框重新解析人像特征...';
    const res = await fetch('/api/reanalyze_crop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, skin_spec: skinSpec }),
    });
    if (!res.ok) { showToast('原图会话已过期，请重新上传'); return; }
    const data = await res.json();
    skinSpec = data.skin_spec;
    syncUiFromSpec();
    await viewer.loadSkinDataUrl(data.skin_data_url);
    renderValidation(data.validation);
    $('diagBox').textContent = `${data.meta.summary}（耗时 ${data.meta.elapsed_ms}ms）`;
    showToast('已按新裁切框更新建模');
  });

  // ---- 绑定外观定制按钮 ----
  document.querySelectorAll('[data-resmode]').forEach(btn => {
    btn.addEventListener('click', () => {
      if (!skinSpec) return;
      const [res, mode] = btn.dataset.resmode.split(':');
      if (mode === 'photo' && !sessionId) {
        showToast('请先在左侧上传照片再切换「原图贴脸」模式');
        return;
      }
      skinSpec.resolution = res;
      skinSpec.face_mode = mode;
      syncUiFromSpec();
      scheduleRender();
    });
  });

  document.querySelectorAll('[data-arm]').forEach(b => b.addEventListener('click', () => {
    if (!skinSpec) return;
    skinSpec.arm_model = b.dataset.arm;
    viewer.armModel = b.dataset.arm;
    syncUiFromSpec();
  }));
  document.querySelectorAll('[data-glasses]').forEach(b => b.addEventListener('click', () => {
    if (!skinSpec) return;
    skinSpec.glasses.style = b.dataset.glasses;
    skinSpec.glasses.temple_arms = b.dataset.glasses !== 'none';
    syncUiFromSpec();
    scheduleRender();
  }));
  document.querySelectorAll('[data-hair]').forEach(b => b.addEventListener('click', () => {
    if (!skinSpec) return;
    skinSpec.hair.style = b.dataset.hair;
    syncUiFromSpec();
    scheduleRender();
  }));
  document.querySelectorAll('[data-expr]').forEach(b => b.addEventListener('click', () => {
    if (!skinSpec) return;
    skinSpec.face_features.expression = b.dataset.expr;
    syncUiFromSpec();
    scheduleRender();
  }));
  document.querySelectorAll('[data-outfit]').forEach(b => b.addEventListener('click', () => {
    if (!skinSpec) return;
    skinSpec.outfit.style = b.dataset.outfit;
    syncUiFromSpec();
    scheduleRender();
  }));
  document.querySelectorAll('[data-acc]').forEach(b => b.addEventListener('click', () => {
    if (!skinSpec) return;
    skinSpec.outfit.accessory = b.dataset.acc;
    syncUiFromSpec();
    scheduleRender();
  }));

  $('togLensTint').addEventListener('click', () => { skinSpec.glasses.lens_tint = !skinSpec.glasses.lens_tint; syncUiFromSpec(); scheduleRender(); });
  $('togNose').addEventListener('click', () => { skinSpec.face_features.nose_highlight = !skinSpec.face_features.nose_highlight; syncUiFromSpec(); scheduleRender(); });
  $('togStubble').addEventListener('click', () => { skinSpec.face_features.stubble = !skinSpec.face_features.stubble; syncUiFromSpec(); scheduleRender(); });
  $('togBlush').addEventListener('click', () => { skinSpec.face_features.blush = !skinSpec.face_features.blush; syncUiFromSpec(); scheduleRender(); });

  // 颜色微调（修改主肤色/发色时同步联动明暗色阶！）
  function shiftHex(hex, mul) {
    const r = Math.min(255, Math.max(0, Math.round(parseInt(hex.slice(1,3), 16) * mul)));
    const g = Math.min(255, Math.max(0, Math.round(parseInt(hex.slice(3,5), 16) * mul)));
    const b = Math.min(255, Math.max(0, Math.round(parseInt(hex.slice(5,7), 16) * mul)));
    return '#' + [r,g,b].map(v => v.toString(16).padStart(2,'0')).join('');
  }

  document.querySelectorAll('[data-pal]').forEach(inp => {
    inp.addEventListener('input', () => {
      if (!skinSpec) return;
      const k = inp.dataset.pal, v = inp.value;
      skinSpec.palette[k] = v;
      if (k === 'skin_base') {
        skinSpec.palette.skin_hi = shiftHex(v, 1.15);
        skinSpec.palette.skin_light = shiftHex(v, 1.07);
        skinSpec.palette.skin_warm = shiftHex(v, 0.96);
        skinSpec.palette.skin_mid = shiftHex(v, 0.90);
        skinSpec.palette.skin_shade = shiftHex(v, 0.79);
        skinSpec.palette.skin_deep = shiftHex(v, 0.66);
      } else if (k === 'hair_dark') {
        skinSpec.palette.hair_deep = shiftHex(v, 0.68);
        skinSpec.palette.hair_mid = shiftHex(v, 1.32);
        skinSpec.palette.hair_hi = shiftHex(v, 1.65);
        skinSpec.palette.brow_dark = shiftHex(v, 1.18);
        skinSpec.palette.brow_mid = shiftHex(v, 1.48);
      }
      scheduleRender();
    });
  });

  // ---- 标签页 & 3D 工具栏 & 视角预设 ----
  document.querySelectorAll('[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-tab]').forEach(b => b.dataset.active = String(b === btn));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      $('tab-' + btn.dataset.tab).classList.add('active');
    });
  });

  document.querySelectorAll('[data-tool]').forEach(btn => {
    btn.addEventListener('click', () => {
      viewer.toolMode = btn.dataset.tool;
      document.querySelectorAll('[data-tool]').forEach(b => b.dataset.active = String(b === btn));
      $('glCanvas').classList.toggle('paint-cursor', viewer.toolMode !== 'orbit');
      const hints = {
        orbit: '左键拖拽旋转 · 滚轮/双指缩放 · 右键/Shift平移 · 方向键微调视角',
        paint: '3D 像素画笔模式：左键直接在模型表面涂绘像素 · 右键可随时平移视角 · Ctrl+Z 撤销',
        pick:  '吸管模式：左键点击模型任意像素提取颜色到画笔',
        erase: '外层橡皮擦模式：左键擦除 3D 外层像素（眼镜/发丝/配饰）',
      };
      $('hudHint').textContent = hints[viewer.toolMode];
    });
  });

  $('paintColor').addEventListener('input', (e) => { viewer.paintColor = e.target.value; });
  $('paintLayer').addEventListener('change', (e) => { viewer.paintLayer = e.target.value; });
  $('btnUndo').addEventListener('click', () => { if (!viewer.undo()) showToast('没有可撤销的画笔操作'); });
  window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault(); viewer.undo(); return;
    }
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    const step = 6 * Math.PI / 180;
    if (e.key === 'ArrowLeft')  { viewer.goal.yaw -= step; syncCameraSliders(); }
    if (e.key === 'ArrowRight') { viewer.goal.yaw += step; syncCameraSliders(); }
    if (e.key === 'ArrowUp')    { viewer.goal.pitch = Math.min(80*Math.PI/180, viewer.goal.pitch + step); syncCameraSliders(); }
    if (e.key === 'ArrowDown')  { viewer.goal.pitch = Math.max(-80*Math.PI/180, viewer.goal.pitch - step); syncCameraSliders(); }
  });

  function syncCameraSliders() {
    const yd = Math.round((((viewer.goal.yaw * 180 / Math.PI) % 360) + 540) % 360 - 180);
    const pd = Math.round(viewer.goal.pitch * 180 / Math.PI);
    $('slYaw').value = yd; $('vYaw').textContent = yd + '°';
    $('slPitch').value = pd; $('vPitch').textContent = pd + '°';
    $('slDist').value = Math.round(viewer.goal.dist); $('vDist').textContent = Math.round(viewer.goal.dist);
    $('slTY').value = viewer.goal.targetY.toFixed(1); $('vTY').textContent = viewer.goal.targetY.toFixed(1);
    $('slFov').value = viewer.fov; $('vFov').textContent = viewer.fov + '°';
    $('slLight').value = viewer.lightDeg; $('vLight').textContent = viewer.lightDeg + '°';
  }

  function applyPreset(name) {
    const p = PRESETS[name];
    viewer.goal = { yaw: p.yaw*Math.PI/180, pitch: p.pitch*Math.PI/180, dist: p.dist, targetY: p.targetY, targetX: 0, targetZ: 0 };
    viewer.fov = p.fov;
    viewer.autoSpin = false;
    $('btnAutoSpin').dataset.active = 'false';
    document.querySelectorAll('[data-preset]').forEach(b => b.dataset.active = String(b.dataset.preset === name));
    syncCameraSliders();
  }

  document.querySelectorAll('[data-preset]').forEach(b => b.addEventListener('click', () => applyPreset(b.dataset.preset)));
  document.querySelectorAll('[data-pose]').forEach(b => b.addEventListener('click', () => {
    viewer.pose = b.dataset.pose;
    document.querySelectorAll('[data-pose]').forEach(x => x.dataset.active = String(x === b));
  }));

  $('btnAutoSpin').addEventListener('click', (e) => {
    viewer.autoSpin = !viewer.autoSpin;
    e.currentTarget.dataset.active = String(viewer.autoSpin);
  });
  $('togOverlay').addEventListener('click', (e) => {
    viewer.showOverlay = !viewer.showOverlay;
    e.currentTarget.dataset.active = String(viewer.showOverlay);
  });
  $('togFloor').addEventListener('click', (e) => {
    viewer.showFloor = !viewer.showFloor;
    e.currentTarget.dataset.active = String(viewer.showFloor);
  });

  $('slYaw').addEventListener('input', (e) => { viewer.autoSpin = false; $('btnAutoSpin').dataset.active = 'false'; viewer.goal.yaw = Number(e.target.value)*Math.PI/180; syncCameraSliders(); });
  $('slPitch').addEventListener('input', (e) => { viewer.goal.pitch = Number(e.target.value)*Math.PI/180; syncCameraSliders(); });
  $('slDist').addEventListener('input', (e) => { viewer.goal.dist = Number(e.target.value); syncCameraSliders(); });
  $('slTY').addEventListener('input', (e) => { viewer.goal.targetY = Number(e.target.value); syncCameraSliders(); });
  $('slFov').addEventListener('input', (e) => { viewer.fov = Number(e.target.value); syncCameraSliders(); });
  $('slLight').addEventListener('input', (e) => { viewer.lightDeg = Number(e.target.value); syncCameraSliders(); });

  // 深浅主题切换
  $('btnTheme').addEventListener('click', () => {
    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    if (isLight) {
      document.documentElement.removeAttribute('data-theme');
      $('btnTheme').textContent = '切换浅色主题';
      viewer.setTheme(false);
    } else {
      document.documentElement.setAttribute('data-theme', 'light');
      $('btnTheme').textContent = '切换深色主题';
      viewer.setTheme(true);
    }
  });

  // ---- 导出功能 ----
  function downloadSkinPng() {
    const a = document.createElement('a');
    const mode = skinSpec ? `${skinSpec.face_mode}_${skinSpec.resolution}x${skinSpec.resolution}` : 'skin';
    a.download = `mc_skin_${mode}.png`;
    a.href = viewer.skinCanvas.toDataURL('image/png');
    a.click();
    showToast(`已导出 ${a.download}`);
  }

  async function downloadBundleZip() {
    if (!skinSpec) return;
    showToast('正在打包三分辨率皮肤包...');
    const res = await fetch('/api/export_bundle', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, skin_spec: skinSpec }),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.download = 'mc_skin_forge_bundle.zip';
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast('三分辨率皮肤包 ZIP 已导出');
  }

  $('btnDownloadPng').addEventListener('click', downloadSkinPng);
  $('btnExportPng2').addEventListener('click', downloadSkinPng);
  $('btnBundleZip').addEventListener('click', downloadBundleZip);
  $('btnExportZip2').addEventListener('click', downloadBundleZip);

  $('btnSnap3d').addEventListener('click', () => {
    viewer.render(performance.now());
    const a = document.createElement('a');
    a.download = 'mc_skin_3d_view.png';
    a.href = $('glCanvas').toDataURL('image/png');
    a.click();
    showToast('已保存当前 3D 视角截图');
  });

  $('btnPoster').addEventListener('click', () => {
    const a = document.createElement('a');
    a.download = 'mc_skin_turnaround_poster.png';
    a.href = viewer.exportTurnaroundPoster();
    a.click();
    showToast('已导出四视图 + UV 展示海报');
  });

  // 抖音 9:16 对比图海报
  $('btnDouyinCard').addEventListener('click', () => {
    const a = document.createElement('a');
    a.download = 'mc_skin_douyin_compare_9x16.png';
    a.href = viewer.exportDouyinCompareCard(photoImg, `${viewer.skinCanvas.width}×${viewer.skinCanvas.height} 纯本地直出`);
    a.click();
    showToast('已导出 1080×1920 抖音 9:16 对比图');
  });

  // 抖音 9:16 360° 炫酷展示视频录制
  let isRecording = false;
  $('btnDouyinVideo').addEventListener('click', async () => {
    if (isRecording) return;
    isRecording = true;
    const btn = $('btnDouyinVideo');
    btn.classList.add('recording');
    btn.disabled = true;
    try {
      const blob = await viewer.recordDouyinShowcaseVideo(photoImg, (pct) => {
        btn.textContent = `● 录制中 ${pct}%`;
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.download = 'mc_skin_douyin_9x16.webm';
      a.href = url;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      showToast('6 秒 9:16 抖音展示视频已保存！可直接拖入剪映/抖音发布');
    } catch (e) {
      showToast(`录制失败：${e.message}`);
    } finally {
      isRecording = false;
      btn.classList.remove('recording');
      btn.disabled = false;
      btn.textContent = '🎬 录抖音 9:16 视频';
    }
  });

  // 🎲 随机盲盒穿搭（适合抖音录屏演示趣味变装）
  $('btnRandomStyle').addEventListener('click', () => {
    if (!skinSpec) return;
    const outfits = ['preppy', 'hoodie', 'suit', 'jacket', 'armor', 'hanfu', 'cyber', 'steve'];
    const accs = ['none', 'headphones', 'scarf', 'cap', 'crown'];
    const exprs = ['calm', 'smile', 'cool', 'happy'];
    const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
    skinSpec.outfit.style = pick(outfits);
    skinSpec.outfit.accessory = pick(accs);
    skinSpec.face_features.expression = pick(exprs);
    syncUiFromSpec();
    scheduleRender();
    showToast('🎲 已切换盲盒穿搭！');
  });

  // 📖 新手导入教程弹窗（支持点击遮罩关闭）
  const guideModal = $('guideModal');
  $('btnGuide').addEventListener('click', () => guideModal.showModal());
  $('btnCloseGuide').addEventListener('click', () => guideModal.close());
  guideModal.addEventListener('click', (e) => {
    if (e.target === guideModal) guideModal.close();
  });

  // 拉取局域网访问地址显示在教程弹窗内
  fetch('/api/health').then(r => r.json()).then(d => {
    if (d && d.lan_url) $('lanUrlText').textContent = d.lan_url;
  }).catch(() => {});

  $('btnSaveSpec').addEventListener('click', () => {
    if (!skinSpec) return;
    const blob = new Blob([JSON.stringify(skinSpec, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.download = 'skin_spec.json';
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  $('btnLoadSpec').addEventListener('click', () => $('specInput').click());
  $('specInput').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      skinSpec = JSON.parse(await f.text());
      syncUiFromSpec();
      scheduleRender();
      showToast('已导入 SkinSpec 配置');
    } catch {
      showToast('JSON 格式无效');
    }
    e.target.value = '';
  });

  syncCameraSliders();
  loadDefault();
})();
