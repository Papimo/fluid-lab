'use strict';

// Small WebGL2 helpers: programs with typed uniform lookup, render targets, ping-pong pairs.
// Also keeps simple statistics for the performance dashboard (texture memory, draw calls).
const GLU = (() => {
  const stats = { textureBytes: 0, drawCalls: 0 };
  const texBytes = new WeakMap();
  function compile(gl, type, src, name) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error(`Shader "${name}" compileert niet:\n${log}`);
    }
    return s;
  }

  function program(gl, vsSrc, fsSrc, name) {
    const p = gl.createProgram();
    const vs = compile(gl, gl.VERTEX_SHADER, vsSrc, name + '.vs');
    const fs = compile(gl, gl.FRAGMENT_SHADER, fsSrc, name + '.fs');
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(`Programma "${name}" linkt niet:\n${gl.getProgramInfoLog(p)}`);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    // Every sampler gets a fixed texture unit, set once here.
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    let unit = 0;
    gl.useProgram(p);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i);
      const key = info.name.replace(/\[0\]$/, '');
      const entry = u[key] = { loc: gl.getUniformLocation(p, key), type: info.type, last: null };
      if (info.type === gl.SAMPLER_2D) {
        entry.unit = unit;
        gl.uniform1i(entry.loc, unit++);
      }
    }
    return { program: p, u, name };
  }

  // Chrome sends every GL call through its GPU process: the uniform and texture calls that
  // repeat the last value (~1400 of ~1900 calls per frame, measured) cost real time on any GPU.
  // So uniforms are only uploaded when their value changed (per program, the GL keeps them),
  // and texture bindings per unit are remembered. Code that binds textures itself calls
  // invalidate().
  let bound = [], activeUnit = -1;
  function invalidate() { bound = []; activeUnit = -1; }

  // True if v equals the last upload of this uniform; otherwise remembers v.
  function unchanged(info, v) {
    if (typeof v !== 'object') {
      if (info.last === v) return true;
      info.last = v;
      return false;
    }
    const last = info.last;
    if (last && last.length === v.length) {
      let i = 0;
      while (i < v.length && last[i] === v[i]) i++;
      if (i === v.length) return true;
      for (; i < v.length; i++) last[i] = v[i];
      return false;
    }
    info.last = Array.from(v);
    return false;
  }

  // Sets uniforms by their declared GLSL type. Sampler values are textures (bound to the
  // sampler's fixed unit). Uniforms the compiler removed are skipped.
  function setUniforms(gl, prog, values) {
    for (const name in values) {
      const info = prog.u[name];
      if (!info) continue;
      const v = values[name];
      if (info.type === gl.SAMPLER_2D) {
        const unit = info.unit;
        if (bound[unit] !== v) {
          if (activeUnit !== unit) { gl.activeTexture(gl.TEXTURE0 + unit); activeUnit = unit; }
          gl.bindTexture(gl.TEXTURE_2D, v);
          bound[unit] = v;
        }
        continue;
      }
      if (unchanged(info, v)) continue;
      switch (info.type) {
        case gl.FLOAT: gl.uniform1f(info.loc, v); break;
        case gl.FLOAT_VEC2: gl.uniform2fv(info.loc, v); break;
        case gl.FLOAT_VEC3: gl.uniform3fv(info.loc, v); break;
        case gl.FLOAT_VEC4: gl.uniform4fv(info.loc, v); break;
        case gl.INT:
        case gl.BOOL: gl.uniform1i(info.loc, v); break;
        case gl.INT_VEC2: gl.uniform2iv(info.loc, v); break;
        case gl.FLOAT_MAT3: gl.uniformMatrix3fv(info.loc, false, v); break;
        case gl.FLOAT_MAT4: gl.uniformMatrix4fv(info.loc, false, v); break;
        default:
          throw new Error(`Uniform-type niet ondersteund: ${name}`);
      }
    }
  }

  // bpp = bytes per pixel (for the memory statistics).
  function formats(gl) {
    return {
      F32: { internal: gl.RGBA32F, format: gl.RGBA, type: gl.FLOAT, bpp: 16 },
      F16: { internal: gl.RGBA16F, format: gl.RGBA, type: gl.HALF_FLOAT, bpp: 8 },
      U8: { internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE, bpp: 4 },
      RG32F: { internal: gl.RG32F, format: gl.RG, type: gl.FLOAT, bpp: 8 },
      RG16F: { internal: gl.RG16F, format: gl.RG, type: gl.HALF_FLOAT, bpp: 4 },
      R32F: { internal: gl.R32F, format: gl.RED, type: gl.FLOAT, bpp: 4 },
      R16F: { internal: gl.R16F, format: gl.RED, type: gl.HALF_FLOAT, bpp: 2 },
      R8: { internal: gl.R8, format: gl.RED, type: gl.UNSIGNED_BYTE, bpp: 1 },
    };
  }

  function texture(gl, w, h, fmt, filter, data = null) {
    const t = gl.createTexture();
    const bytes = w * h * (fmt.bpp || 4);
    texBytes.set(t, bytes);
    stats.textureBytes += bytes;
    invalidate();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, fmt.internal, w, h, 0, fmt.format, fmt.type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  function target(gl, w, h, fmt, filter) {
    const tex = texture(gl, w, h, fmt, filter);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error(`Framebuffer ${w}x${h} onvolledig (status 0x${status.toString(16)})`);
    }
    return { tex, fbo, w, h, fmt };
  }

  function doubleTarget(gl, w, h, fmt, filter) {
    let a = target(gl, w, h, fmt, filter);
    let b = target(gl, w, h, fmt, filter);
    return {
      w, h,
      get read() { return a; },
      get write() { return b; },
      swap() { const t = a; a = b; b = t; },
      destroy() { destroyTarget(gl, a); destroyTarget(gl, b); },
    };
  }

  function deleteTexture(gl, tex) {
    stats.textureBytes -= texBytes.get(tex) || 0;
    gl.deleteTexture(tex);
  }

  function destroyTarget(gl, t) {
    if (t.texs) t.texs.forEach(x => deleteTexture(gl, x));
    else deleteTexture(gl, t.tex);
    gl.deleteFramebuffer(t.fbo);
  }

  // Framebuffer with several colour attachments (multiple render targets). `fmt` is one format
  // for all attachments, or an array with one format per attachment.
  function mrtTarget(gl, w, h, fmt, filter, count) {
    const fmts = Array.isArray(fmt) ? fmt : new Array(count).fill(fmt);
    const texs = [];
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const attachments = [];
    for (let i = 0; i < fmts.length; i++) {
      const tex = texture(gl, w, h, fmts[i], filter);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, tex, 0);
      texs.push(tex);
      attachments.push(gl.COLOR_ATTACHMENT0 + i);
    }
    gl.drawBuffers(attachments);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error(`MRT-framebuffer ${w}x${h} onvolledig (status 0x${status.toString(16)})`);
    }
    return { texs, fbo, w, h, fmt: fmts };
  }

  function doubleMrtTarget(gl, w, h, fmt, filter, count) {
    let a = mrtTarget(gl, w, h, fmt, filter, count);
    let b = mrtTarget(gl, w, h, fmt, filter, count);
    return {
      w, h,
      get read() { return a; },
      get write() { return b; },
      swap() { const t = a; a = b; b = t; },
      destroy() { destroyTarget(gl, a); destroyTarget(gl, b); },
    };
  }

  // Same idea for the state the passes switch all the time: skip framebuffer, viewport and
  // program binds that change nothing. Wraps the context's own methods, once.
  function dedupe(gl) {
    if (gl.__deduped) return;
    gl.__deduped = true;
    const bindFb = gl.bindFramebuffer.bind(gl), view = gl.viewport.bind(gl), use = gl.useProgram.bind(gl);
    let read = null, drawFb = null, prog = null;
    const vp = [0, 0, -1, -1];
    gl.bindFramebuffer = (target, fb) => {
      if (target === gl.FRAMEBUFFER) {
        if (read === fb && drawFb === fb) return;
        read = drawFb = fb;
      } else if (target === gl.READ_FRAMEBUFFER) {
        if (read === fb) return;
        read = fb;
      } else {
        if (drawFb === fb) return;
        drawFb = fb;
      }
      bindFb(target, fb);
    };
    gl.viewport = (x, y, w, h) => {
      if (vp[0] === x && vp[1] === y && vp[2] === w && vp[3] === h) return;
      vp[0] = x; vp[1] = y; vp[2] = w; vp[3] = h;
      view(x, y, w, h);
    };
    gl.useProgram = p => {
      if (prog === p) return;
      prog = p;
      use(p);
    };
    // A deleted framebuffer/program may come back as the same binding slot: forget it.
    const delFb = gl.deleteFramebuffer.bind(gl), delProg = gl.deleteProgram.bind(gl);
    gl.deleteFramebuffer = fb => { if (read === fb) read = undefined; if (drawFb === fb) drawFb = undefined; delFb(fb); };
    gl.deleteProgram = p => { if (prog === p) prog = undefined; delProg(p); };
  }

  // drawArrays that counts calls for the dashboard.
  function draw(gl, mode, count) {
    stats.drawCalls++;
    gl.drawArrays(mode, 0, count);
  }

  function clear(gl, t) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
    gl.viewport(0, 0, t.w, t.h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  return {
    program, setUniforms, invalidate, dedupe, formats, texture, target, doubleTarget, destroyTarget, clear,
    mrtTarget, doubleMrtTarget, draw, stats,
  };
})();
